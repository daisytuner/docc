#include "docc/target/axelera/passes/program_fusion.h"
#include "docc/target/axelera/analysis/declarations.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <sdfg/analysis/assumptions_analysis.h>
#include <sdfg/code_motion/movable.h>
#include <sdfg/code_motion/transformations/move_child.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/stdlib/free.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/exceptions.h>
#include <sdfg/memory/accesses.h>
#include <sdfg/passes/dataflow/dead_data_elimination.h>
#include <sdfg/passes/structured_control_flow/dead_cfg_elimination.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/tiles/transformations/tile_forwarding.h>
#include <sdfg/tiles/transformations/tile_fusion.h>
#include <sdfg/types/array.h>
#include <sdfg/types/utils.h>
#include <sdfg/visitor/for_each.h>
#include <unordered_map>
#include <vector>
#include "docc/target/axelera/analysis/core_plan.h"
#include "docc/target/axelera/analysis/programs.h"
#include "docc/target/axelera/analysis/staging_copy.h"
#include "docc/target/axelera/machine.h"
#include "docc/target/axelera/plugin.h"
#include "docc/target/axelera/tiles/tile_forwarding.h"
#include "docc/target/axelera/transformations/utils.h"

namespace docc::target::axelera::passes {

using namespace sdfg;

namespace {

struct Accesses {
    std::set<std::string> reads;
    std::set<std::string> writes;
};

/// The containers @p node reads and writes; library nodes may read and write through the pointers they take.
Accesses accesses_of(structured_control_flow::ControlFlowNode& node) {
    Accesses result;
    visitor::for_each_block(node, [&](structured_control_flow::Block& block) {
        for (auto& memlet : block.dataflow().edges()) {
            auto dst = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
            if (dst && !dynamic_cast<const data_flow::ConstantNode*>(dst)) {
                result.writes.insert(dst->data());
            }
            auto src = dynamic_cast<const data_flow::AccessNode*>(&memlet.src());
            if (!src || dynamic_cast<const data_flow::ConstantNode*>(src)) {
                continue;
            }
            auto library_node = dynamic_cast<const data_flow::LibraryNode*>(&memlet.dst());
            if (!library_node || !memlet.subset().empty()) {
                result.reads.insert(src->data());
                continue;
            }
            auto meta = library_node->pointer_access_type(memlet);
            if (!meta || meta->may_contain_reads()) {
                result.reads.insert(src->data());
            }
            if (!meta || meta->may_contain_writes()) {
                result.writes.insert(src->data());
            }
        }
    });
    return result;
}

/// The containers outside L1 and the IMC that the datapaths of @p program stream from and to.
Accesses streamed_of(const StructuredSDFG& sdfg, structured_control_flow::Map& program) {
    Accesses result;
    visitor::for_each_block(program.root(), [&](structured_control_flow::Block& block) {
        bool streamed =
            std::ranges::any_of(structured_control_flow::ControlFlowNode::parent_chain(block), [](auto* ancestor) {
                auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(ancestor);
                return loop && loop->schedule_type().value() == ScheduleType_Axelera::value() &&
                       !ScheduleType_Axelera::is(loop->schedule_type(), Level::Core);
            });
        if (!streamed) {
            return;
        }
        auto accesses = accesses_of(block);
        auto outside = [&](const std::string& name) {
            auto storage = sdfg.type(name).storage_type();
            return storage != StorageType_L1() && storage != StorageType_IMC();
        };
        std::ranges::copy_if(accesses.reads, std::inserter(result.reads, result.reads.end()), outside);
        std::ranges::copy_if(accesses.writes, std::inserter(result.writes, result.writes.end()), outside);
    });
    return result;
}

/// A step of a program's body, or of a loop in it that runs once, which a merge inlines (see
/// inline_single_iterations), with that loop's counter at its value.
struct Step {
    structured_control_flow::ControlFlowNode* node;
    sdfg::symbolic::ExpressionMapping fixed;
};

std::vector<Step> steps_of(structured_control_flow::Sequence& body) {
    std::vector<Step> steps;
    for (size_t i = 0; i < body.size(); ++i) {
        auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&body.at(i));
        if (!loop || loop->schedule_type().value() == ScheduleType_Axelera::value() ||
            !sdfg::symbolic::eq(sdfg::symbolic::expand(loop->num_iterations()), sdfg::symbolic::one())) {
            steps.push_back({&body.at(i), {}});
            continue;
        }
        for (size_t j = 0; j < loop->root().size(); ++j) {
            steps.push_back({&loop->root().at(j), {{loop->indvar(), loop->init()}}});
        }
    }
    return steps;
}

/// The L1 buffers into which @p second copies a tile that @p first leaves in L1 as well: merged, the programs share
/// it (see forward_tiles).
std::set<std::string>
shared_tiles(const StructuredSDFG& sdfg, structured_control_flow::Map& first, structured_control_flow::Map& second) {
    // Each program's tiles, on a core counted from zero, as the merged program takes them.
    auto core = sdfg::symbolic::symbol("__axelera_core");
    auto value_at =
        [&](structured_control_flow::Map& program, const Step& step, const sdfg::symbolic::Expression& expression) {
            auto counter = sdfg::symbolic::add(program.init(), sdfg::symbolic::mul(program.stride(), core));
            return sdfg::symbolic::expand(sdfg::symbolic::subs(sdfg::symbolic::subs(expression, step.fixed), program.indvar(), counter));
        };
    auto region =
        [&](structured_control_flow::Map& program, const Step& step, const math::tensor::TensorLayout& layout) {
            auto at = [&](const sdfg::symbolic::Expression& expression) {
                return value_at(program, step, expression);
            };
            std::vector<sdfg::symbolic::Expression> result{at(layout.offset())};
            for (int d = 0; d < layout.dims(); ++d) {
                result.push_back(at(layout.get_dim(d)));
                result.push_back(at(layout.get_stride(d)));
            }
            return result;
        };
    auto same = [](const std::vector<sdfg::symbolic::Expression>& a, const std::vector<sdfg::symbolic::Expression>& b) {
        return a.size() == b.size() && std::ranges::equal(a, b, [](auto& x, auto& y) {
                   return sdfg::symbolic::eq(x, y);
               });
    };
    auto before = steps_of(first.root());
    auto after = steps_of(second.root());
    std::set<std::string> shared;
    std::set<std::string> written_since;
    for (auto& step : after) {
        auto in = analysis::staging_copy(*step.node);
        if (in && in->node->direction() == sdfg::tiles::CopyDirection::In && !written_since.contains(in->global)) {
            for (size_t i = before.size(); i-- > 0;) {
                auto earlier = analysis::staging_copy(*before[i].node);
                if (earlier && earlier->global == in->global) {
                    bool kept = !written_since.contains(earlier->local);
                    for (size_t k = i + 1; k < before.size() && kept; ++k) {
                        kept = !accesses_of(*before[k].node).writes.contains(earlier->local);
                    }
                    auto& plan = earlier->node->plan();
                    if (kept && same(region(first, before[i], plan.src), region(second, step, in->node->plan().src)) &&
                        same(region(first, before[i], plan.dst), region(second, step, in->node->plan().dst)) &&
                        analysis::declaration(sdfg, earlier->local)->print() ==
                            analysis::declaration(sdfg, in->local)->print()) {
                        shared.insert(in->local);
                    }
                    break;
                }
                if (accesses_of(*before[i].node).writes.contains(in->global)) {
                    break;
                }
            }
        }
        auto writes = accesses_of(*step.node).writes;
        written_since.insert(writes.begin(), writes.end());
    }
    // Copies in the bodies of loops of the same iterations, such as the MVMs' panels of K, which a merge fuses (see
    // fuse_iterations): an iteration of the second loop copies in a tile the same iteration of the first left in L1.
    for (auto& step : after) {
        auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(step.node);
        if (!loop || loop->schedule_type().value() == ScheduleType_Axelera::value()) {
            continue;
        }
        for (auto& earlier_step : before) {
            auto earlier = dynamic_cast<structured_control_flow::StructuredLoop*>(earlier_step.node);
            auto same_value = [&](const sdfg::symbolic::Expression& a, const sdfg::symbolic::Expression& b) {
                return sdfg::symbolic::eq(value_at(first, earlier_step, a), value_at(second, step, b));
            };
            if (!earlier || earlier->schedule_type().value() == ScheduleType_Axelera::value() ||
                !same_value(earlier->init(), loop->init()) || !same_value(earlier->stride(), loop->stride()) ||
                !same_value(earlier->num_iterations(), loop->num_iterations())) {
                continue;
            }
            auto& body = loop->root();
            auto& earlier_body = earlier->root();
            std::set<std::string> written;
            for (size_t k = 0; k < body.size(); ++k) {
                auto in = analysis::staging_copy(body.at(k));
                if (in && in->node->direction() == sdfg::tiles::CopyDirection::In && !written.contains(in->global)) {
                    Step at{&body.at(k), step.fixed};
                    at.fixed[loop->indvar()] = earlier->indvar();
                    for (size_t e = 0; e < earlier_body.size(); ++e) {
                        auto copy = analysis::staging_copy(earlier_body.at(e));
                        if (!copy || copy->global != in->global) {
                            continue;
                        }
                        bool kept = true;
                        for (size_t later = e + 1; later < earlier_body.size() && kept; ++later) {
                            kept = !accesses_of(earlier_body.at(later)).writes.contains(copy->local);
                        }
                        Step from{&earlier_body.at(e), earlier_step.fixed};
                        auto& plan = copy->node->plan();
                        if (kept && same(region(first, from, plan.src), region(second, at, in->node->plan().src)) &&
                            same(region(first, from, plan.dst), region(second, at, in->node->plan().dst)) &&
                            analysis::declaration(sdfg, copy->local)->print() ==
                                analysis::declaration(sdfg, in->local)->print()) {
                            shared.insert(in->local);
                        }
                    }
                }
                auto writes = accesses_of(body.at(k)).writes;
                written.insert(writes.begin(), writes.end());
            }
            break;
        }
    }
    return shared;
}

/// Whether the L1 buffers of @p first and @p second, which a program allocates all at once, and each of their IMC
/// arrays fit a core.
bool fits_core(
    const Arch& target,
    const StructuredSDFG& sdfg,
    structured_control_flow::Map& first,
    structured_control_flow::Map& second
) {
    std::set<std::string> used;
    auto shared = shared_tiles(sdfg, first, second);
    for (auto* program : {&first, &second}) {
        visitor::for_each_block(program->root(), [&](structured_control_flow::Block& block) {
            for (auto* access : block.dataflow().data_nodes()) {
                if (!dynamic_cast<const data_flow::ConstantNode*>(access) && !shared.contains(access->data())) {
                    used.insert(access->data());
                }
            }
        });
    }
    int64_t l1 = 0, imc = 0;
    for (auto& name : used) {
        auto type_declaration = analysis::declaration(sdfg, name);
        const auto& type = *type_declaration;
        auto storage = type.storage_type();
        if (storage != StorageType_L1() && storage != StorageType_IMC()) {
            continue;
        }
        auto size = sdfg::symbolic::expand(types::get_type_size(type, false));
        if (!SymEngine::is_a<SymEngine::Integer>(*size)) {
            return false;
        }
        auto bytes = SymEngine::down_cast<const SymEngine::Integer&>(*size).as_int();
        // The MVM holds one array of weights at a time, each IMC load taking the place of the last.
        if (storage == StorageType_L1()) {
            l1 += bytes;
        } else {
            imc = std::max(imc, bytes);
        }
    }
    return l1 <= target.l1_bytes() && imc <= target.imc_bytes();
}

/// Replaces loops in @p body that run once by their bodies.
void inline_single_iterations(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Sequence& body
) {
    for (size_t k = 0; k < body.size(); ++k) {
        auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&body.at(k));
        if (!loop || loop->schedule_type().value() == ScheduleType_Axelera::value() ||
            !sdfg::symbolic::eq(sdfg::symbolic::expand(loop->num_iterations()), sdfg::symbolic::one())) {
            continue;
        }
        loop->root().replace(loop->indvar(), loop->init());
        auto count = loop->root().size();
        builder.move_children(loop->root(), body, k + 1);
        builder.remove_child(body, k);
        k += count;
        --k;
        analysis_manager.invalidate_all();
    }
}

/**
 * Lets the loops of @p body that copy rows of a tile into L1 per iteration, such as a softmax per attention head of
 * the scores of all heads, read them from the tile in L1 an earlier step of @p body copied in or out (scatter); and
 * lets a later step's copy into L1 take the rows such loops copied out of L1, if together they cover its tile
 * (gather): docc's SubtileForwarding, on the nearest copies of the same array.
 */
bool forward_subtiles(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Sequence& body
) {
    bool changed = false;
    auto forward = [&](structured_control_flow::Block& whole,
                       structured_control_flow::StructuredLoop& loop,
                       structured_control_flow::Block& part) {
        sdfg::transformations::SubtileForwarding forwarding(whole, loop, part);
        if (!forwarding.can_be_applied(builder, analysis_manager)) {
            return false;
        }
        forwarding.apply(builder, analysis_manager);
        changed = true;
        return true;
    };
    for (size_t j = 0; j < body.size(); ++j) {
        auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&body.at(j));
        if (!loop || loop->schedule_type().value() == ScheduleType_Axelera::value()) {
            continue;
        }
        // Scatter: a copy in, in the loop's body, of rows of a tile an earlier step holds.
        for (size_t k = 0; k < loop->root().size(); ++k) {
            auto in = analysis::staging_copy(loop->root().at(k));
            if (!in || in->node->direction() != sdfg::tiles::CopyDirection::In) {
                continue;
            }
            for (size_t i = j; i-- > 0;) {
                auto earlier = analysis::staging_copy(body.at(i));
                if (earlier && earlier->global == in->global) {
                    if (forward(
                            static_cast<structured_control_flow::Block&>(body.at(i)),
                            *loop,
                            static_cast<structured_control_flow::Block&>(loop->root().at(k))
                        )) {
                        --k;
                    }
                    break;
                }
                if (accesses_of(body.at(i)).writes.contains(in->global)) {
                    break;
                }
            }
        }
        // Gather: a copy out, in the loop's body, of rows that make up a later tile.
        for (size_t k = 0; k < loop->root().size(); ++k) {
            auto out = analysis::staging_copy(loop->root().at(k));
            if (!out || out->node->direction() != sdfg::tiles::CopyDirection::Out) {
                continue;
            }
            for (size_t i = j + 1; i < body.size(); ++i) {
                auto later = analysis::staging_copy(body.at(i));
                if (later && later->global == out->global &&
                    later->node->direction() == sdfg::tiles::CopyDirection::In) {
                    // Gathered in place, the rows stay in the loop's buffer for the copies in after this one too.
                    if (!forward(
                            static_cast<structured_control_flow::Block&>(body.at(i)),
                            *loop,
                            static_cast<structured_control_flow::Block&>(loop->root().at(k))
                        )) {
                        break;
                    }
                    --i;
                    continue;
                }
                if (accesses_of(body.at(i)).writes.contains(out->global)) {
                    break;
                }
            }
        }
    }
    return changed;
}

/// Fuses consecutive loops of @p body, the body of @p program, that run the same iterations, such as the steps of a
/// batch of matrices each step loops over, as docc's TileFusion lets them: each iteration then runs all steps, which
/// hand each other its tiles in L1 (see forward_tiles). The program's own maps over cores stay apart.
bool fuse_iterations(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Map& program
) {
    auto& body = program.root();
    bool fused = false;
    auto sequential = [](structured_control_flow::ControlFlowNode& node) {
        auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node);
        return loop && loop->schedule_type().value() != ScheduleType_Axelera::value() ? loop : nullptr;
    };
    for (size_t k = 0; k + 1 < body.size();) {
        auto first = sequential(body.at(k));
        if (!first) {
            ++k;
            continue;
        }
        // The next loop moves up to this one if the steps between, such as the copy out of this one's results,
        // neither access what it writes nor write what it accesses.
        std::optional<size_t> next;
        Accesses between;
        for (size_t m = k + 1; m < body.size() && !next; ++m) {
            if (auto second = sequential(body.at(m))) {
                auto accesses = accesses_of(*second);
                auto overlaps = [](const std::set<std::string>& a, const std::set<std::string>& b) {
                    return std::ranges::any_of(a, [&](auto& name) {
                        return b.contains(name);
                    });
                };
                if (m == k + 1 ||
                    (!overlaps(accesses.writes, between.reads) && !overlaps(accesses.writes, between.writes) &&
                     !overlaps(accesses.reads, between.writes))) {
                    next = m;
                }
                break;
            }
            auto accesses = accesses_of(body.at(m));
            between.reads.insert(accesses.reads.begin(), accesses.reads.end());
            between.writes.insert(accesses.writes.begin(), accesses.writes.end());
        }
        if (!next) {
            ++k;
            continue;
        }
        auto& second = *sequential(body.at(*next));
        if (*next != k + 1) {
            builder.move_child(body, *next, body, k + 1);
            analysis_manager.invalidate_all();
        }
        sdfg::transformations::TileFusion fusion(*first, second);
        if (!fusion.can_be_applied(builder, analysis_manager) || fusion.radius() != 0) {
            if (*next != k + 1) {
                builder.move_child(body, k + 1, body, *next);
                analysis_manager.invalidate_all();
            }
            ++k;
            continue;
        }
        fusion.apply(builder, analysis_manager);
        fused = true;
    }
    return fused;
}

/// Removes the data nothing reads, as intermediates only copied out of L1, with what writes, allocates and frees it.
/// @return whether it removed any
bool remove_dead_data(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    if (!sdfg::passes::DeadDataElimination(false).run(builder, analysis_manager)) {
        return false;
    }
    sdfg::passes::DeadCFGElimination().run(builder, analysis_manager);
    return true;
}

} // namespace

bool ProgramFusionPass::
    run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    auto intermediates = analysis::planned_intermediates(sdfg);
    auto& target = arch(analysis_manager.options());
    // Programs merge at the top level and in the bodies of sequential loops, such as a work list's trips.
    auto fuse_in = [&](structured_control_flow::Sequence& root) {
        std::set<structured_control_flow::Map*> merged;
        // Whether a step is a program does not change as programs absorb others, so it is found once per step.
        std::unordered_map<structured_control_flow::ControlFlowNode*, structured_control_flow::Map*> programs;
        auto program_in = [&](size_t index) {
            auto [entry, added] = programs.try_emplace(&root.at(index));
            if (added) {
                entry->second = analysis::program_at(root, index);
            }
            return entry->second;
        };
        // The elements each step accesses, while the SDFG does not change.
        std::unordered_map<structured_control_flow::ControlFlowNode*, memory::Accesses> footprints;
        // A step's accesses only change when a program absorbs another, so they are scanned once per step.
        std::unordered_map<structured_control_flow::ControlFlowNode*, Accesses> accesses;
        auto accesses_at = [&](structured_control_flow::ControlFlowNode& node) -> const Accesses& {
            auto found = accesses.find(&node);
            if (found == accesses.end()) {
                found = accesses.emplace(&node, accesses_of(node)).first;
            }
            return found->second;
        };
        // The bytes of the tiles a program leaves in L1 that a later one copies in, if both fit a core and their
        // datapaths hand each other nothing through memory, while neither changes.
        std::map<std::pair<structured_control_flow::Map*, structured_control_flow::Map*>, int64_t> shared_bytes_of;
        std::set<std::pair<structured_control_flow::Map*, structured_control_flow::Map*>> unmergeable;
        auto shared_bytes = [&](structured_control_flow::Map& first, structured_control_flow::Map& second) -> int64_t {
            auto key = std::make_pair(&first, &second);
            if (unmergeable.contains(key) || ScheduleType_Axelera::num_cores(first.schedule_type()) !=
                                                 ScheduleType_Axelera::num_cores(second.schedule_type())) {
                return 0;
            }
            auto [entry, added] = shared_bytes_of.try_emplace(key, 0);
            auto& before = accesses_at(first);
            auto& after = accesses_at(second);
            auto overlap = [](const std::set<std::string>& a, const std::set<std::string>& b) {
                return std::ranges::any_of(a, [&](auto& name) {
                    return b.contains(name);
                });
            };
            // No datapath of either may stream a buffer in DDR or L2 the other writes, or write one the other
            // accesses: within a program, nothing orders datapaths through memory. Copies hand values on in order.
            auto conflicts = [&](const Accesses& streamed, const Accesses& other) {
                return overlap(streamed.reads, other.writes) || overlap(streamed.writes, other.reads) ||
                       overlap(streamed.writes, other.writes);
            };
            if (added && overlap(after.reads, before.reads) && !conflicts(streamed_of(sdfg, first), after) &&
                !conflicts(streamed_of(sdfg, second), before)) {
                for (auto& local : shared_tiles(sdfg, first, second)) {
                    entry->second += sdfg::symbolic::constant(types::get_type_size(sdfg.type(local), false)).value_or(0);
                }
                // Programs that cannot run on a core together share nothing.
                if (entry->second > 0 && !fits_core(target, sdfg, first, second)) {
                    entry->second = 0;
                }
            }
            return entry->second;
        };
        // Whether the programs at @p i and @p j share tiles, and neither shares more with another program.
        auto best_partners = [&](size_t i, size_t j) {
            auto bytes = shared_bytes(*program_in(i), *program_in(j));
            if (bytes == 0) {
                return false;
            }
            for (size_t at : {i, j}) {
                auto& program = *program_in(at);
                for (size_t k = 0; k < root.size(); ++k) {
                    auto other = k == i || k == j ? nullptr : program_in(k);
                    if (other && (k < at ? shared_bytes(*other, program) : shared_bytes(program, *other)) > bytes) {
                        return false;
                    }
                }
            }
            return true;
        };
        // A merged program is cleaned up as the module will run it: steps of the same iterations fused, tiles
        // forwarded, intermediates no longer read removed and rows fused. Each step stages tiles of its own until then,
        // so if the next program seems not to fit beside a merged one, the merged one is cleaned up first, and what it
        // keeps in L1 decides; the others are cleaned up once all merges are done.
        std::set<structured_control_flow::Map*> clean_programs;
        auto tidy = [&](structured_control_flow::Map& program) {
            inline_single_iterations(builder, analysis_manager, program.root());
            fuse_iterations(builder, analysis_manager, program);
            for (size_t k = 0; k < program.root().size(); ++k) {
                if (auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&program.root().at(k));
                    loop && loop->schedule_type().value() != ScheduleType_Axelera::value()) {
                    inline_single_iterations(builder, analysis_manager, loop->root());
                    tiles::forward_tiles(builder, analysis_manager, loop->root());
                }
            }
            forward_subtiles(builder, analysis_manager, program.root());
            tiles::forward_tiles(builder, analysis_manager, program.root());
        };
        auto clean = [&](structured_control_flow::Map& program) {
            clean_programs.insert(&program);
            footprints.clear();
            shared_bytes_of.clear();
            tidy(program);
            // Intermediates removed may have been copied out by other programs too.
            if (remove_dead_data(builder, analysis_manager)) {
                accesses.clear();
            }
            if (fuse_rows_) {
                transformations::fuse_rows(builder, analysis_manager, program);
            }
            accesses.erase(&program);
        };
        // Programs moved ahead of a merged one may hand it intermediates too.
        for (bool again = true; again;) {
            again = false;
            for (size_t i = 0; i < root.size(); ++i) {
                auto first = program_in(i);
                if (!first) {
                    continue;
                }
                auto cores = ScheduleType_Axelera::num_cores(first->schedule_type());
                std::set<structured_control_flow::Map*> rejected;
                while (true) {
                    // The next program reading an intermediate this one writes, else the next one copying in tiles this
                    // one leaves in L1, such as MVMs of the same weights, if neither shares more with another program.
                    auto& writes = accesses_at(*first).writes;
                    std::optional<size_t> next;
                    for (size_t j = i + 1; j < root.size() && !next; ++j) {
                        auto second = program_in(j);
                        if (second && !rejected.contains(second) &&
                            std::ranges::any_of(accesses_at(*second).reads, [&](auto& name) {
                                return intermediates.contains(name) && writes.contains(name);
                            })) {
                            next = j;
                        }
                    }
                    for (size_t j = i + 1; j < root.size() && !next; ++j) {
                        auto second = program_in(j);
                        if (second && !rejected.contains(second) && best_partners(i, j)) {
                            next = j;
                        }
                    }
                    if (!next) {
                        break;
                    }
                    auto& second = *program_in(*next);
                    if (merged.contains(first) && !clean_programs.contains(first) &&
                        !fits_core(target, sdfg, *first, second)) {
                        clean(*first);
                        // Removing intermediates may have removed their allocations ahead of it, and what it writes may
                        // have changed: the next program is found again.
                        i = root.index(*first);
                        continue;
                    }
                    if (ScheduleType_Axelera::num_cores(second.schedule_type()) != cores ||
                        !sdfg::symbolic::eq(first->num_iterations(), second.num_iterations()) ||
                        !fits_core(target, sdfg, *first, second)) {
                        rejected.insert(&second);
                        unmergeable.emplace(first, &second);
                        continue;
                    }
                    // The steps in between that depend neither on the first program nor on a step staying after it run
                    // before the first program instead; the second runs right after it, if it depends on none of those
                    // staying. These are MoveChild's conditions, decided on the accesses of each step, computed once,
                    // before moving anything. Undone unless the programs merge.
                    auto& scope = analysis_manager.get<sdfg::analysis::AssumptionsAnalysis>().get(root, true);
                    auto accessed = [&](structured_control_flow::ControlFlowNode& step) -> const memory::Accesses& {
                        auto found = footprints.find(&step);
                        if (found == footprints.end()) {
                            found = footprints
                                        .emplace(&step, analysis_manager.get<memory::AccessAnalysis>().accesses(step))
                                        .first;
                        }
                        return found->second;
                    };
                    auto independent = [&](structured_control_flow::ControlFlowNode& step,
                                           const std::vector<structured_control_flow::ControlFlowNode*>& others) {
                        return code_motion::movable(sdfg, step) && std::ranges::none_of(others, [&](auto* other) {
                                   return !code_motion::movable(sdfg, *other) ||
                                          memory::may_conflict(accessed(step), accessed(*other), scope);
                               });
                    };
                    std::vector<structured_control_flow::ControlFlowNode*> ahead;
                    std::vector<structured_control_flow::ControlFlowNode*> staying{first};
                    for (size_t k = i + 1; k < *next; ++k) {
                        auto& step = root.at(k);
                        (independent(step, staying) ? ahead : staying).push_back(&step);
                    }
                    if (!independent(second, {staying.begin() + 1, staying.end()})) {
                        rejected.insert(&second);
                        unmergeable.emplace(first, &second);
                        continue;
                    }
                    size_t start = i;
                    std::vector<structured_control_flow::ControlFlowNode*> order;
                    for (size_t k = i; k <= *next; ++k) {
                        order.push_back(&root.at(k));
                    }
                    for (auto* step : ahead) {
                        code_motion::transformations::MoveChild(*step, i).apply(builder, analysis_manager);
                        ++i;
                    }
                    if (root.index(second) != i + 1) {
                        code_motion::transformations::MoveChild(second, i + 1).apply(builder, analysis_manager);
                    }
                    auto* absorbed = &second;
                    bool fused = false;
                    if (cores == 1) {
                        // Single iterations: both bodies run once, in order.
                        second.root().replace(second.indvar(), second.init());
                        first->root().replace(first->indvar(), first->init());
                        builder.move_children(second.root(), first->root());
                        builder.remove_child(root, i + 1);
                        fused = true;
                    } else {
                        // Each core runs its iteration of the first program, then the same-numbered of the second.
                        auto fusable = [&]() {
                            sdfg::transformations::TileFusion fusion(*first, second);
                            return fusion.can_be_applied(builder, analysis_manager) && !fusion.sequential() &&
                                   fusion.radius() == 0;
                        };
                        if (fusable()) {
                            // A merged program counts its cores from zero in steps of one.
                            if (!sdfg::symbolic::eq(first->init(), sdfg::symbolic::zero()) ||
                                !sdfg::symbolic::eq(first->stride(), sdfg::symbolic::one())) {
                                auto core = sdfg::symbolic::symbol(builder.find_new_name("core"));
                                builder.add_container(core->get_name(), sdfg.type(first->indvar()->get_name()));
                                first->root().replace(
                                    first->indvar(), sdfg::symbolic::add(first->init(), sdfg::symbolic::mul(first->stride(), core))
                                );
                                builder.update_loop(
                                    *first,
                                    core,
                                    sdfg::symbolic::Lt(core, sdfg::symbolic::integer(cores)),
                                    sdfg::symbolic::zero(),
                                    sdfg::symbolic::add(core, sdfg::symbolic::one())
                                );
                                analysis_manager.invalidate_all();
                            }
                            sdfg::transformations::TileFusion fusion(*first, second);
                            if (!fusion.can_be_applied(builder, analysis_manager)) {
                                throw InvalidSDFGException(
                                    "ProgramFusionPass: renumbering the cores kept two programs apart"
                                );
                            }
                            fusion.apply(builder, analysis_manager);
                            fused = true;
                        }
                    }
                    if (!fused) {
                        for (size_t k = 0; k < order.size(); ++k) {
                            builder.move_child(root, root.index(*order[k]), root, start + k);
                        }
                        analysis_manager.invalidate_all();
                        i = start;
                        rejected.insert(&second);
                        unmergeable.emplace(first, &second);
                        continue;
                    }
                    footprints.erase(first);
                    footprints.erase(absorbed);
                    accesses.erase(first);
                    accesses.erase(absorbed);
                    programs.erase(absorbed);
                    merged.erase(absorbed);
                    shared_bytes_of.clear();
                    std::erase_if(unmergeable, [&](auto& pair) {
                        return pair.first == absorbed || pair.second == absorbed;
                    });
                    analysis_manager.invalidate_all();
                    merged.insert(first);
                    clean_programs.erase(first);
                    again = true;
                }
            }
        }
        for (auto* program : merged) {
            if (!clean_programs.contains(program)) {
                tidy(*program);
            }
        }
        remove_dead_data(builder, analysis_manager);
        return !merged.empty();
    };
    bool changed = fuse_in(sdfg.root());
    std::vector<structured_control_flow::Sequence*> bodies;
    std::function<void(structured_control_flow::Sequence&)> collect = [&](structured_control_flow::Sequence& sequence) {
        for (size_t i = 0; i < sequence.size(); ++i) {
            auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&sequence.at(i));
            if (loop && !dynamic_cast<structured_control_flow::Map*>(loop)) {
                bodies.push_back(&loop->root());
                collect(loop->root());
            }
        }
    };
    collect(sdfg.root());
    for (auto* body : bodies) {
        changed |= fuse_in(*body);
    }
    return changed;
}

} // namespace docc::target::axelera::passes
