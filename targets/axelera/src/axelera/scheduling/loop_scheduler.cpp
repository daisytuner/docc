#include "docc/target/axelera/scheduling/loop_scheduler.h"
#include <cstdlib>
#include <functional>
#include <sdfg/loops/passes/trivial_loop_elimination_pass.h>
#include <sdfg/loops/transformations/loop_shift.h>
#include <sdfg/reordering/transformations/loop_interchange.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <sdfg/types/array.h>
#include <sdfg/visitor/for_each.h>
#include "docc/target/axelera/legality/datapath.h"
#include "docc/target/axelera/options.h"

#include <set>
#include <vector>

#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/math/cmath/cmath_node.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/loops/transformations/loop_tiling.h>
#include <sdfg/passes/dataflow/dead_data_elimination.h>
#include <sdfg/passes/scalar_promotion_pass.h>
#include <sdfg/passes/structured_control_flow/dead_cfg_elimination.h>
#include <sdfg/passes/symbolic/symbol_propagation.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/if_else.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/reduce.h>

#include "docc/target/axelera/analysis/datapath_nest.h"
#include "docc/target/axelera/analysis/programs.h"
#include "docc/target/axelera/analysis/stencils.h"
#include "docc/target/axelera/einsum/mvm_einsum.h"
#include "docc/target/axelera/legality/stencil.h"
#include "docc/target/axelera/machine.h"
#include "docc/target/axelera/passes/initialization_folding.h"
#include "docc/target/axelera/passes/l2_placement.h"
#include "docc/target/axelera/passes/program_fusion.h"
#include "docc/target/axelera/passes/reduction_store.h"
#include "docc/target/axelera/passes/row_epilogue_fusion.h"
#include "docc/target/axelera/passes/row_fusion.h"
#include "docc/target/axelera/plugin.h"
#include "docc/target/axelera/tiles/stencil_tiling.h"
#include "docc/target/axelera/transformations/axelera_transform.h"
#include "docc/target/axelera/transformations/utils.h"

namespace docc::target::axelera::scheduling {

namespace {

/// Whether @p loop runs in an AI-core program, as the scheduler's realize lays the steps of a staged tile out.
bool in_program(structured_control_flow::ControlFlowNode& loop) {
    for (auto* ancestor : structured_control_flow::ControlFlowNode::parent_chain(loop)) {
        auto* map = dynamic_cast<structured_control_flow::Map*>(ancestor);
        if (map && map != &loop && ScheduleType_Axelera::is(map->schedule_type(), Level::Core)) {
            return true;
        }
    }
    return false;
}

/// Whether tiles are copied in @p loop, a loop over tiles rather than a step.
bool copies_tiles(structured_control_flow::StructuredLoop& loop) {
    bool copies = false;
    visitor::for_each_block(loop.root(), [&](structured_control_flow::Block& block) {
        for (auto* node : block.dataflow().library_nodes()) {
            copies |= dynamic_cast<sdfg::tiles::TileCopyNode*>(node) != nullptr;
        }
    });
    return copies;
}

/// Whether @p loop runs several steps in each iteration, such as a tile loop around steps fused in their tiles.
bool holds_steps(structured_control_flow::StructuredLoop& loop) {
    size_t steps = 0;
    for (size_t k = 0; k < loop.root().size(); ++k) {
        steps += dynamic_cast<structured_control_flow::StructuredLoop*>(&loop.root().at(k)) != nullptr;
    }
    return steps > 1;
}

/// The most rows of an L1 tile, a nested array of rows of PWORDs, one iteration of @p loop moves any of its accesses
/// by; -1 if one moves by a varying amount.
int64_t l1_row_stride(StructuredSDFG& sdfg, structured_control_flow::StructuredLoop& loop) {
    int64_t widest = 0;
    auto next = symbolic::add(loop.indvar(), loop.stride());
    visitor::for_each_block(loop.root(), [&](structured_control_flow::Block& block) {
        for (auto& memlet : block.dataflow().edges()) {
            for (auto* node : {&memlet.src(), &memlet.dst()}) {
                auto access = dynamic_cast<const data_flow::AccessNode*>(node);
                if (!access || dynamic_cast<const data_flow::ConstantNode*>(access) ||
                    sdfg.type(access->data()).storage_type() != StorageType_L1()) {
                    continue;
                }
                std::vector<int64_t> extents;
                for (auto* type = &sdfg.type(access->data()); auto array = dynamic_cast<const types::Array*>(type);
                     type = &array->element_type()) {
                    if (!SymEngine::is_a<SymEngine::Integer>(*array->num_elements())) {
                        extents.clear();
                        break;
                    }
                    extents.push_back(SymEngine::down_cast<const SymEngine::Integer&>(*array->num_elements()).as_int());
                }
                auto& subset = memlet.subset();
                if (extents.size() < 2 || subset.size() != extents.size()) {
                    continue;
                }
                int64_t rows = 0, weight = 1;
                for (size_t d = extents.size() - 1; d-- > 0;) {
                    auto step =
                        symbolic::expand(symbolic::sub(symbolic::subs(subset[d], loop.indvar(), next), subset[d]));
                    if (!SymEngine::is_a<SymEngine::Integer>(*step)) {
                        widest = -1;
                        return;
                    }
                    rows += SymEngine::down_cast<const SymEngine::Integer&>(*step).as_int() * weight;
                    weight *= extents[d];
                }
                if (widest >= 0) {
                    widest = std::max(widest, std::abs(rows));
                }
            }
        }
    });
    return widest;
}

/**
 * Runs the datapaths of programs that compute elementwise from results per row, a PWORD each (see
 * analysis::row_results), over those PWORDs: one element per PWORD, all lanes alike, as the results per row they
 * store too. Such as a norm per head, `rms[h] + eps` after the reduction per head, over fewer heads than cores could
 * split into whole PWORDs: within one PWORD its lanes would each read another result's PWORD.
 * @return whether it changed the SDFG
 */
bool spread_over_row_results(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    auto results = analysis::row_results(sdfg, analysis_manager);
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    std::vector<std::pair<structured_control_flow::Map*, structured_control_flow::Map*>> found;
    std::function<void(structured_control_flow::ControlFlowNode&)> visit = [&](auto& node) {
        if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
            for (size_t k = 0; k < sequence->size(); ++k) {
                visit(sequence->at(k));
            }
            return;
        }
        auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node);
        if (!loop) {
            return;
        }
        auto* stream = dynamic_cast<structured_control_flow::Map*>(loop);
        auto* lane = stream && stream->root().size() == 1
                         ? dynamic_cast<structured_control_flow::Map*>(&stream->root().at(0))
                         : nullptr;
        if (!lane || !ScheduleType_Axelera::is(stream->schedule_type(), Level::Stream) ||
            !ScheduleType_Axelera::is(lane->schedule_type(), Level::Lane) || !in_program(*stream) ||
            symbolic::constant(stream->num_iterations()) != 1) {
            visit(loop->root());
            return;
        }
        // The lane loop's bound may also hold the stream loop's, `i < 16 && i < 64 + t`: at its only iteration.
        auto lane_count = [&] {
            return symbolic::
                constant(symbolic::expand(symbolic::subs(lane->num_iterations(), stream->indvar(), stream->init())));
        };
        auto elements = lane_count();
        // Its blocks access arrays only at the element the lane counts, reading results per row, constants and what
        // they computed before.
        bool reads_results = false;
        bool elementwise = elements && *elements <= lanes;
        std::set<std::string> computed;
        for (size_t k = 0; elementwise && k < lane->root().size(); ++k) {
            auto* block = dynamic_cast<structured_control_flow::Block*>(&lane->root().at(k));
            if (!block || std::ranges::any_of(block->dataflow().library_nodes(), [](auto* node) {
                    return !dynamic_cast<const math::cmath::CMathNode*>(node);
                })) {
                elementwise = false;
                break;
            }
            for (auto& memlet : block->dataflow().edges()) {
                for (bool write : {false, true}) {
                    auto* access = dynamic_cast<const data_flow::AccessNode*>(write ? &memlet.dst() : &memlet.src());
                    if (!access || dynamic_cast<const data_flow::ConstantNode*>(access) ||
                        dynamic_cast<const types::Scalar*>(&sdfg.type(access->data()))) {
                        continue;
                    }
                    auto& subset = memlet.subset();
                    bool result = results.contains(access->data());
                    elementwise &= subset.size() == 1 && symbolic::eq(subset[0], lane->indvar()) &&
                                   (write ? sdfg.is_transient(access->data())
                                          : result || computed.contains(access->data()));
                    reads_results |= !write && result;
                }
            }
            for (auto* access : block->dataflow().data_nodes()) {
                if (block->dataflow().in_degree(*access) > 0) {
                    computed.insert(access->data());
                }
            }
        }
        if (elementwise && reads_results) {
            found.emplace_back(stream, lane);
        }
    };
    visit(sdfg.root());
    for (auto [stream, lane] : found) {
        auto count =
            *symbolic::constant(symbolic::expand(symbolic::subs(lane->num_iterations(), stream->indvar(), stream->init())));
        // The stream loop steps over n PWORDs, the lane loop over each one's lanes: the element the lane counts is
        // the position in the arrays of results per row, which hold each result in a PWORD of its own.
        auto block = stream->indvar();
        auto element = lane->indvar();
        builder.update_loop(
            *stream,
            block,
            symbolic::Lt(block, symbolic::integer(count * lanes)),
            symbolic::zero(),
            symbolic::add(block, symbolic::integer(lanes))
        );
        builder.update_loop(
            *lane,
            element,
            symbolic::Lt(element, symbolic::add(block, symbolic::integer(lanes))),
            block,
            symbolic::add(element, symbolic::one())
        );
        // Whole PWORDs now: no partial last one.
        builder.update_schedule_type(*stream, ScheduleType_Axelera::create(Level::Stream));
    }
    if (!found.empty()) {
        analysis_manager.invalidate_all();
    }
    return !found.empty();
}

} // namespace

sdfg::passes::scheduler::SchedulerAction LoopScheduler::find(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& loop,
    bool offload_unknown_sizes
) {
    // The steps of the programs the scheduler's realize staged run as datapaths within their tiles, and so do the steps
    // it fused in tiles it does not stage.
    if (ScheduleType_Axelera::is(loop.schedule_type(), Level::Core) || copies_tiles(loop) ||
        (in_program(loop) && holds_steps(loop))) {
        return sdfg::passes::scheduler::CHILDREN;
    }
    // Loops scheduled for Axelera already, such as the MVM's that MvmEinsumTransform maps, keep their schedule.
    if (loop.schedule_type().value() == ScheduleType_Axelera::value()) {
        return sdfg::passes::scheduler::NEXT;
    }
    if (dyn_cast<structured_control_flow::Map*>(&loop) || dyn_cast<structured_control_flow::Reduce*>(&loop)) {
        return sdfg::passes::scheduler::APPLY;
    }
    return sdfg::passes::scheduler::CHILDREN;
}

sdfg::passes::scheduler::SchedulerAction LoopScheduler::find(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::While& loop,
    bool offload_unknown_sizes
) {
    return sdfg::passes::scheduler::NEXT;
}

void LoopScheduler::pre_schedule(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    std::vector<structured_control_flow::StructuredLoop*>& applicable_loops
) {
    // The loops of the steps of staged programs count their tile's iterations from zero, as datapaths and the MVM's
    // sums over a tile of K do. LoopShift
    // assigns each body the old counter, which symbol propagation substitutes and dead data and control flow
    // elimination remove.
    bool shifted = false;
    // The counters of the loops around the one shifted, which its body cannot change.
    std::set<std::string> outer;
    std::function<void(structured_control_flow::StructuredLoop&)> shift = [&](auto& loop) {
        {
            auto offset = loop.init();
            sdfg::loops::transformations::LoopShift to_zero(loop);
            if (to_zero.can_be_applied(builder, analysis_manager)) {
                to_zero.apply(builder, analysis_manager);
                shifted = true;
                // An offset of the outer loops' counters is the same throughout the body: the old counter, which the
                // shift assigns first in the body, substitutes directly. Symbol propagation does not always, such as
                // into the loops of steps fused in a tile.
                bool invariant = std::ranges::all_of(symbolic::atoms(offset), [&](auto& atom) {
                    return outer.contains(atom->get_name());
                });
                auto& body = loop.root();
                auto* assigned = body.size() > 0 ? dynamic_cast<structured_control_flow::AssignmentBlock*>(&body.at(0))
                                                 : nullptr;
                auto old_counter = symbolic::symbol(to_zero.shifted_container_name());
                if (invariant && assigned && assigned->assignments().size() == 1 &&
                    assigned->assignments().count(old_counter)) {
                    auto value = assigned->assignments().at(old_counter);
                    builder.remove_child(body, 0);
                    body.replace(old_counter, value);
                }
                // The shift keeps the old bound around the counter, `i + t < T + t`; analyses such as docc's einsum
                // detection read bounds of the form `i < T`.
                if (auto bound = loop.canonical_bound(); !bound.is_null()) {
                    builder
                        .update_loop(loop, loop.indvar(), symbolic::Lt(loop.indvar(), bound), loop.init(), loop.update());
                }
            }
        }
        outer.insert(loop.indvar()->get_name());
        for (size_t k = 0; k < loop.root().size(); ++k) {
            if (auto* inner = dynamic_cast<structured_control_flow::StructuredLoop*>(&loop.root().at(k))) {
                shift(*inner);
            }
        }
        outer.erase(loop.indvar()->get_name());
    };
    for (auto* step : applicable_loops) {
        if (in_program(*step)) {
            outer.clear();
            for (auto* ancestor : structured_control_flow::ControlFlowNode::parent_chain(*step)) {
                if (auto* around = dynamic_cast<structured_control_flow::StructuredLoop*>(ancestor)) {
                    outer.insert(around->indvar()->get_name());
                }
            }
            shift(*step);
        }
    }
    if (shifted) {
        analysis_manager.invalidate_all();
        sdfg::passes::SymbolPropagation().run(builder, analysis_manager);
        sdfg::passes::DeadDataElimination().run(builder, analysis_manager);
        sdfg::passes::DeadCFGElimination().run(builder, analysis_manager);
    }
    // A matmul of one row of tiles, `for i < 1: for j: for k: ...`, runs without its row loop, which docc's einsum
    // detection does not take in (see einsum::MvmEinsumTransform).
    std::vector<structured_control_flow::Map*> single_rows;
    for (auto* step : applicable_loops) {
        auto* map = dynamic_cast<structured_control_flow::Map*>(step);
        auto* inner = map && map->root().size() == 1 ? dynamic_cast<structured_control_flow::Map*>(&map->root().at(0))
                                                     : nullptr;
        if (in_program(*step) && inner && symbolic::constant(map->num_iterations()) == 1 && inner->root().size() == 1 &&
            dynamic_cast<structured_control_flow::For*>(&inner->root().at(0))) {
            single_rows.push_back(map);
        }
    }
    if (!single_rows.empty()) {
        std::map<structured_control_flow::StructuredLoop*, structured_control_flow::StructuredLoop*> rows;
        for (auto* map : single_rows) {
            rows[map] = static_cast<structured_control_flow::StructuredLoop*>(&map->root().at(0));
        }
        sdfg::loops::TrivialLoopEliminationPass(single_rows).run(builder, analysis_manager);
        for (auto*& step : applicable_loops) {
            if (auto found = rows.find(step);
                found != rows.end() && std::ranges::find(single_rows, step) == single_rows.end()) {
                step = found->second;
            }
        }
        analysis_manager.invalidate_all();
    }
    for (auto*& step : applicable_loops) {
        if (!in_program(*step)) {
            continue;
        }
        // The IFDs and the ODR step between the rows of a datapath at most IFD_ODR_MAX_INNER_STRIDE rows apart: if
        // the rows of a batched step lie further apart in its tiles, the batch's innermost map takes their place.
        auto batched = analysis::batched_nest(*step);
        if (batched.batch.empty()) {
            continue;
        }
        auto* batch = batched.batch.back();
        auto rows = l1_row_stride(builder.subject(), *batched.nest);
        auto batch_rows = l1_row_stride(builder.subject(), *batch);
        if (rows >= 0 && rows <= IFD_ODR_MAX_INNER_STRIDE) {
            continue;
        }
        if (batch_rows < 0 || batch_rows > IFD_ODR_MAX_INNER_STRIDE) {
            continue;
        }
        reordering::transformations::LoopInterchange interchange(*batch, *batched.nest);
        if (interchange.can_be_applied(builder, analysis_manager)) {
            interchange.apply(builder, analysis_manager);
            if (step == batch) {
                step = interchange.new_outer_loop();
            }
        }
    }
    // The MVM sums in floats (see einsum::MvmEinsumTransform): the contractions of the programs run on it first,
    // so that the steps that fill and convert their sums see floats too.
    auto contract = [&](structured_control_flow::StructuredLoop& loop) {
        if (!einsum::MvmEinsumTransform(loop).can_be_applied(builder, analysis_manager)) {
            return false;
        }
        if (recorder_) {
            recorder_->apply<einsum::MvmEinsumTransform>(builder, analysis_manager, false, loop);
        } else {
            einsum::MvmEinsumTransform(loop).apply(builder, analysis_manager);
        }
        return true;
    };
    std::function<void(structured_control_flow::Sequence&)> contract_in = [&](structured_control_flow::Sequence& body) {
        for (size_t k = 0; k < body.size(); ++k) {
            if (auto* inner = dynamic_cast<structured_control_flow::StructuredLoop*>(&body.at(k));
                inner && !contract(*inner)) {
                contract_in(inner->root());
            }
        }
    };
    // A contraction takes in the steps that zero and copy its sums (see einsum::MvmEinsumTransform): the steps
    // that remain are found again by their element ids.
    std::vector<size_t> steps;
    for (auto* step : applicable_loops) {
        steps.push_back(step->element_id());
    }
    for (auto id : steps) {
        auto* step = dynamic_cast<structured_control_flow::StructuredLoop*>(builder.find_element_by_id(id));
        if (step && in_program(*step) && !contract(*step)) {
            contract_in(step->root());
        }
    }
    applicable_loops.clear();
    for (auto id : steps) {
        if (auto* step = dynamic_cast<structured_control_flow::StructuredLoop*>(builder.find_element_by_id(id))) {
            applicable_loops.push_back(step);
        }
    }
    // The steps were split before the scheduler planned them (see SDFGScheduler::normalize): only those outside the
    // programs it realized remain.
    std::vector<structured_control_flow::StructuredLoop*> programs, others;
    for (auto* loop : applicable_loops) {
        (in_program(*loop) ? programs : others).push_back(loop);
    }
    split_steps(builder, analysis_manager, others);
    applicable_loops = std::move(programs);
    applicable_loops.insert(applicable_loops.end(), others.begin(), others.end());
}

void LoopScheduler::split_steps(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    std::vector<structured_control_flow::StructuredLoop*>& applicable_loops
) {
    if (sdfg::passes::ScalarPromotionPass().run_pass(builder, analysis_manager)) {
        passes::InitializationFoldingPass folding;
        folding.run_pass(builder, analysis_manager);
        auto& removed = folding.removed();
        std::erase_if(applicable_loops, [&](auto* loop) {
            return removed.contains(loop);
        });
    }
    // Promotion turns a one-row reduction's result into the accumulator itself, which datapaths store from a register.
    passes::ReductionStorePass().run_pass(builder, analysis_manager);
    std::vector<structured_control_flow::StructuredLoop*> steps;
    std::set<structured_control_flow::StructuredLoop*> stencils;
    for (auto* loop : applicable_loops) {
        auto map = dynamic_cast<structured_control_flow::Map*>(loop);
        if (map && legality::stencil_obstacle(builder.subject(), analysis_manager, *map).empty()) {
            steps.push_back(loop);
            stencils.insert(loop);
            continue;
        }
        if (!map) {
            steps.push_back(loop);
            continue;
        }
        // Independent computations have nests of their own already (see passes::NormalFormPass).
        auto distributed = transformations::distribute_rows(builder, analysis_manager, *map);
        steps.insert(steps.end(), distributed.begin(), distributed.end());
    }
    passes::RowEpilogueFusionPass epilogues;
    epilogues.run_pass(builder, analysis_manager);
    auto& fused = epilogues.fused();
    std::erase_if(steps, [&](auto* step) {
        return fused.contains(step);
    });
    std::vector<structured_control_flow::StructuredLoop*> loops;
    for (auto* step : steps) {
        auto map = dynamic_cast<structured_control_flow::Map*>(step);
        if (stencils.contains(step)) {
            loops.push_back(step);
            continue;
        }
        if (!map) {
            loops.push_back(step);
            continue;
        }
        for (auto* nest : transformations::split_streams(builder, analysis_manager, *map, false)) {
            // Deeper nests run their outer maps serially, so they flatten into one map if they can; a batch's nests
            // keep their rows.
            if (legality::datapath_obstacle(builder.subject(), analysis_manager, *analysis::batched_nest(*nest).nest, 1)
                    .empty()) {
                loops.push_back(nest);
                continue;
            }
            auto* flat = transformations::flatten_dense_nest(builder, analysis_manager, *nest);
            loops.push_back(flat ? flat : nest);
        }
    }
    applicable_loops = std::move(loops);
}

bool LoopScheduler::can_apply_schedule(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& loop,
    bool offload_unknown_sizes
) {
    // A step of a staged program runs on its core: a matmul of its tiles on the MVM, else a datapath around the maps
    // of its batch.
    if (in_program(loop)) {
        return einsum::MvmEinsumTransform(loop).can_be_applied(builder, analysis_manager) ||
               transformations::AxeleraTransform(*analysis::batched_nest(loop).nest, 1)
                   .can_be_applied(builder, analysis_manager);
    }
    auto cores =
        legality::datapath_cores(builder.subject(), analysis_manager, loop, num_cores(analysis_manager.options()));
    return transformations::AxeleraTransform(loop, cores).can_be_applied(builder, analysis_manager);
}

void LoopScheduler::apply_schedule(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& loop,
    bool offload_unknown_sizes
) {
    if (in_program(loop) && einsum::MvmEinsumTransform(loop).can_be_applied(builder, analysis_manager)) {
        if (recorder_) {
            recorder_->apply<einsum::MvmEinsumTransform>(builder, analysis_manager, false, loop);
        } else {
            einsum::MvmEinsumTransform(loop).apply(builder, analysis_manager);
        }
        return;
    }
    auto* target = &loop;
    int64_t cores = 1;
    // A stencil runs its own schedule (see AxeleraTransform), not a staged datapath program.
    auto* map = dynamic_cast<structured_control_flow::Map*>(&loop);
    bool stencil = map && legality::stencil_obstacle(builder.subject(), analysis_manager, *map).empty();
    if (in_program(loop) && !stencil) {
        target = analysis::batched_nest(loop).nest;
    } else if (!stencil) {
        cores =
            legality::datapath_cores(builder.subject(), analysis_manager, loop, num_cores(analysis_manager.options()));
    }
    if (recorder_) {
        recorder_->apply<transformations::AxeleraTransform>(builder, analysis_manager, false, *target, cores);
    } else {
        transformations::AxeleraTransform(*target, cores).apply(builder, analysis_manager);
    }
}

bool LoopScheduler::post_schedule(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    std::vector<structured_control_flow::StructuredLoop*>& scheduled_loops
) {
    // Realizes the rest of the plan, each once and in this order: the steps it fuses share a program, a program's
    // passes over the same rows run as one datapath per row, and what programs hand each other moves to L2.
    bool changed = spread_over_row_results(builder, analysis_manager);
    changed |= stages_.fuse_programs && passes::ProgramFusionPass(stages_.fuse_rows).run(builder, analysis_manager);
    if (stages_.fuse_rows) {
        changed |= passes::RowFusionPass().run(builder, analysis_manager);
    }
    if (stages_.l2_handoffs) {
        changed |= passes::L2PlacementPass().run(builder, analysis_manager);
    }
    return changed;
}

std::unordered_set<structured_control_flow::ScheduleTypeCategory> LoopScheduler::compatible_types() {
    // Axelera's own schedules are compatible, so that a sequential loop around an MVM lowered before scheduling still
    // has the rest of its body scheduled; find() skips the loops they schedule.
    return {
        structured_control_flow::ScheduleTypeCategory::None,
        structured_control_flow::ScheduleTypeCategory::Offloader,
    };
}

} // namespace docc::target::axelera::scheduling
