#include "docc/target/axelera/scheduling/loop_scheduler.h"
#include <cstdlib>
#include <functional>
#include <sdfg/loops/passes/trivial_loop_elimination_pass.h>
#include <sdfg/loops/transformations/loop_shift.h>
#include <sdfg/loops/transformations/loop_split.h>
#include <sdfg/parallelization/analysis/parallel_patterns.h>
#include <sdfg/reordering/transformations/loop_distribute.h>
#include <sdfg/reordering/transformations/loop_interchange.h>
#include <sdfg/symbolic/polynomials.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <sdfg/types/array.h>
#include <sdfg/visitor/for_each.h>
#include "docc/target/axelera/legality/datapath.h"
#include "docc/target/axelera/legality/legality.h"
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
    auto next = sdfg::symbolic::add(loop.indvar(), loop.stride());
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
                        sdfg::symbolic::expand(sdfg::symbolic::sub(sdfg::symbolic::subs(subset[d], loop.indvar(), next), subset[d]));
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
            sdfg::symbolic::constant(stream->num_iterations()) != 1) {
            visit(loop->root());
            return;
        }
        // The lane loop's bound may also hold the stream loop's, `i < 16 && i < 64 + t`: at its only iteration.
        auto lane_count = [&] {
            return sdfg::symbolic::
                constant(sdfg::symbolic::expand(sdfg::symbolic::subs(lane->num_iterations(), stream->indvar(), stream->init())));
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
                    elementwise &= subset.size() == 1 && sdfg::symbolic::eq(subset[0], lane->indvar()) &&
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
            *sdfg::symbolic::constant(sdfg::symbolic::expand(sdfg::symbolic::subs(lane->num_iterations(), stream->indvar(), stream->init())));
        // The stream loop steps over n PWORDs, the lane loop over each one's lanes: the element the lane counts is
        // the position in the arrays of results per row, which hold each result in a PWORD of its own.
        auto block = stream->indvar();
        auto element = lane->indvar();
        builder.update_loop(
            *stream,
            block,
            sdfg::symbolic::Lt(block, sdfg::symbolic::integer(count * lanes)),
            sdfg::symbolic::zero(),
            sdfg::symbolic::add(block, sdfg::symbolic::integer(lanes))
        );
        builder.update_loop(
            *lane,
            element,
            sdfg::symbolic::Lt(element, sdfg::symbolic::add(block, sdfg::symbolic::integer(lanes))),
            block,
            sdfg::symbolic::add(element, sdfg::symbolic::one())
        );
        // Whole PWORDs now: no partial last one.
        builder.update_schedule_type(*stream, ScheduleType_Axelera::create(Level::Stream));
    }
    if (!found.empty()) {
        analysis_manager.invalidate_all();
    }
    return !found.empty();
}

/**
 * A neighborhood that fusion filled with the steps of several outputs, such as the sums of a 3-D stencil's temporaries,
 * distributed into one nest per step, innermost loop first: each a neighborhood of one output (see
 * legality::stencil_obstacle). The steps run one after the other, as their nests do.
 * @return the nests in order, or just @p map if it is no such neighborhood or does not distribute
 */
std::vector<structured_control_flow::StructuredLoop*> distribute_neighborhood(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Map& map
) {
    auto& pattern = analysis_manager.get<parallelization::ParallelPatterns>().stencil(map);
    if (!pattern || pattern->axes.empty() || pattern->outputs.size() < 2) {
        return {&map};
    }
    std::vector<structured_control_flow::StructuredLoop*> nest{&map};
    while (nest.back()->root().size() == 1) {
        auto* inner = dynamic_cast<structured_control_flow::StructuredLoop*>(&nest.back()->root().at(0));
        if (!inner) {
            break;
        }
        nest.push_back(inner);
    }
    auto& parent = static_cast<structured_control_flow::Sequence&>(*map.get_parent());
    auto first = parent.index(map);
    for (auto level = nest.size(); level-- > 0;) {
        auto& body = nest[level]->root();
        // Every loop of the level, the pieces the levels inside left in its body each.
        std::vector<structured_control_flow::StructuredLoop*> loops;
        auto& scope = level == 0 ? parent : nest[level - 1]->root();
        for (size_t k = 0; k < scope.size(); ++k) {
            if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&scope.at(k))) {
                loops.push_back(loop);
            }
        }
        (void) body;
        for (auto* loop : loops) {
            while (loop && loop->root().size() > 1) {
                reordering::transformations::LoopDistribute distribute(*loop);
                if (!distribute.can_be_applied(builder, analysis_manager)) {
                    return {&map};
                }
                distribute.apply(builder, analysis_manager);
                analysis_manager.invalidate_all();
                auto next = scope.index(*loop) + 1;
                loop = next < scope.size() ? dynamic_cast<structured_control_flow::StructuredLoop*>(&scope.at(next))
                                           : nullptr;
            }
        }
    }
    std::vector<structured_control_flow::StructuredLoop*> pieces;
    for (size_t k = first; k < parent.size(); ++k) {
        auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&parent.at(k));
        if (!loop) {
            break;
        }
        pieces.push_back(loop);
    }
    return pieces;
}

/**
 * A map of a staged program over a ragged last tile, `v < min(edge, extent - tile)`, that accesses only L1 buffers
 * runs the whole tile: the buffers hold whole tiles and the clipped copies take only the tile's elements, so what it
 * computes past them goes nowhere. Datapaths then run a fixed number of lanes.
 *
 * A reduction over a ragged number of elements, no multiple of 64, whose L1 buffers hold whole blocks of 64 along it
 * (see TileTarget::padding) runs the whole blocks too, as the MVM does: the nest around it first zeroes the buffers'
 * padding along it, so the padding adds nothing, whatever an earlier step left there. A buffer of the program's own
 * short of the blocks along its outermost dimension grows to them. A ragged tile of a tiled reduction,
 * `k < min(edge, extent - tile)`, runs the whole tile if the tile's guarded copies refill those operands: they write
 * zeros past the reduction's end (see TileCopyNode).
 */
std::vector<structured_control_flow::StructuredLoop*>
run_whole_staged_tiles(builder::StructuredSDFGBuilder& builder, structured_control_flow::StructuredLoop& loop) {
    std::vector<structured_control_flow::StructuredLoop*> fills;
    auto& sdfg = builder.subject();
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    // Per reduction's nest, the buffers and dimension to zero past the elements: from, to.
    struct Padding {
        structured_control_flow::ControlFlowNode* nest;
        std::string container;
        size_t dimension;
        int64_t from;
        int64_t to;
    };
    std::vector<Padding> paddings;
    std::function<void(structured_control_flow::ControlFlowNode&)> visit = [&](auto& node) {
        if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
            for (size_t i = 0; i < sequence->size(); ++i) {
                visit(sequence->at(i));
            }
            return;
        }
        auto* map = dynamic_cast<structured_control_flow::Map*>(&node);
        if (auto* inner = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
            visit(inner->root());
        }
        if (auto* reduction = dynamic_cast<structured_control_flow::For*>(&node);
            reduction && sdfg::symbolic::eq(reduction->init(), sdfg::symbolic::zero()) &&
            sdfg::symbolic::eq(reduction->stride(), sdfg::symbolic::one())) {
            auto count = sdfg::symbolic::constant(sdfg::symbolic::expand(reduction->num_iterations()));
            // A ragged tile of a tiled reduction, `k < min(edge, extent - tile)`, runs the whole tile.
            std::optional<int64_t> edge;
            if (!count) {
                auto bound = reduction->canonical_bound();
                if (!bound.is_null() && SymEngine::is_a<SymEngine::Min>(*bound)) {
                    for (auto& argument : bound->get_args()) {
                        if (auto value = sdfg::symbolic::constant(argument)) {
                            edge = edge ? std::min(*edge, *value) : *value;
                        }
                    }
                }
                if (!edge || *edge <= 0) {
                    return;
                }
            } else if (*count % lanes == 0) {
                return;
            }
            auto padded = ((count ? *count : *edge) + lanes - 1) / lanes * lanes;
            auto counter = reduction->indvar();
            std::map<std::string, size_t> along;
            bool whole = true;
            visitor::for_each_block(reduction->root(), [&](structured_control_flow::Block& block) {
                for (auto& memlet : block.dataflow().edges()) {
                    for (auto* end : {&memlet.src(), &memlet.dst()}) {
                        auto* access = dynamic_cast<const data_flow::AccessNode*>(end);
                        if (!access || dynamic_cast<const data_flow::ConstantNode*>(access) ||
                            !sdfg.exists(access->data())) {
                            continue;
                        }
                        auto& type = sdfg.type(access->data());
                        if (dynamic_cast<const types::Scalar*>(&type)) {
                            continue;
                        }
                        if (type.storage_type() != StorageType_L1()) {
                            whole = false;
                            continue;
                        }
                        // The buffer's extent along each dimension the counter indexes holds the whole blocks.
                        const types::IType* level = &type;
                        for (size_t d = 0; d < memlet.subset().size(); ++d) {
                            auto& index = memlet.subset()[d];
                            auto* array = dynamic_cast<const types::Array*>(level);
                            if (!array) {
                                break;
                            }
                            if (sdfg::symbolic::uses(index, counter)) {
                                auto extent = sdfg::symbolic::constant(array->num_elements());
                                // A buffer of the program's own may grow its outermost dimension: rows past its last.
                                bool grows = d == 0 && extent && sdfg.is_transient(access->data());
                                if (!sdfg::symbolic::eq(index, counter) || !extent || (*extent < padded && !grows)) {
                                    whole = false;
                                }
                                along[access->data()] = d;
                            }
                            level = &array->element_type();
                        }
                    }
                }
            });
            // Zeroing the padding of one operand outside its innermost dimension, whole rows, suffices for integers,
            // every product with zero is zero; floats would need every operand's, which may start inside a PWORD.
            std::map<std::string, size_t> zeroing;
            bool integers = true;
            for (auto& [container, dimension] : along) {
                const types::IType* level = &sdfg.type(container);
                size_t depth = 0;
                while (auto* array = dynamic_cast<const types::Array*>(level)) {
                    level = &array->element_type();
                    ++depth;
                }
                auto* element = dynamic_cast<const types::Scalar*>(level);
                integers &= element && types::is_integer(element->primitive_type());
                if (dimension + 1 < depth) {
                    zeroing[container] = dimension;
                }
            }
            if (!whole || along.empty() || !integers || zeroing.empty()) {
                return;
            }
            // In a ragged tile, the operands it zeroes must be refilled in the tile by guarded copies, which write
            // zeros past the tile's end (see TileCopyNode): their padding then holds zeros, not the last tile's data.
            if (edge) {
                auto* tile_body = dynamic_cast<structured_control_flow::Sequence*>(reduction->get_parent());
                structured_control_flow::ControlFlowNode* step = reduction;
                // The body of the tile loop around the step, which the step may lie in.
                while (tile_body && tile_body->get_parent() &&
                       !dynamic_cast<structured_control_flow::For*>(tile_body->get_parent())) {
                    step = tile_body->get_parent();
                    tile_body = dynamic_cast<structured_control_flow::Sequence*>(step->get_parent());
                }
                if (!tile_body || !dynamic_cast<structured_control_flow::For*>(tile_body->get_parent())) {
                    return;
                }
                for (auto& [container, dimension] : zeroing) {
                    bool refilled = false;
                    for (size_t k = 0; k < tile_body->size() && &tile_body->at(k) != step; ++k) {
                        auto* block = dynamic_cast<structured_control_flow::Block*>(&tile_body->at(k));
                        if (!block) {
                            continue;
                        }
                        for (auto* node : block->dataflow().library_nodes()) {
                            auto* copy = dynamic_cast<sdfg::tiles::TileCopyNode*>(node);
                            refilled |= copy && copy->direction() == sdfg::tiles::CopyDirection::In &&
                                        !copy->guard().trivial() && analysis::operand(*block, *copy, "_dst") == container;
                        }
                    }
                    if (!refilled) {
                        return;
                    }
                }
            }
            for (auto& [container, dimension] : along) {
                auto* rows = dynamic_cast<const types::Array*>(&sdfg.type(container));
                auto extent = rows ? sdfg::symbolic::constant(rows->num_elements()) : std::nullopt;
                if (dimension != 0 || !extent || *extent >= padded) {
                    continue;
                }
                types::Array grown(
                    rows->storage_type(),
                    rows->alignment(),
                    rows->initializer(),
                    rows->element_type(),
                    sdfg::symbolic::integer(padded)
                );
                builder.change_type(container, grown);
                visitor::for_each_block(sdfg.root(), [&](structured_control_flow::Block& block) {
                    for (auto& memlet : block.dataflow().edges()) {
                        for (auto* end : {&memlet.src(), &memlet.dst()}) {
                            auto* access = dynamic_cast<const data_flow::AccessNode*>(end);
                            if (access && access->data() == container &&
                                dynamic_cast<const types::Array*>(&memlet.base_type())) {
                                memlet.set_base_type(grown);
                            }
                        }
                    }
                });
            }
            builder.update_loop(
                *reduction,
                counter,
                sdfg::symbolic::Lt(counter, sdfg::symbolic::integer(padded)),
                reduction->init(),
                reduction->update()
            );
            // The perfect nest around the reduction, which its zeroing goes before.
            structured_control_flow::ControlFlowNode* nest = reduction;
            while (auto* parent = dynamic_cast<structured_control_flow::Sequence*>(nest->get_parent())) {
                auto* owner = dynamic_cast<structured_control_flow::Map*>(parent->get_parent());
                if (!owner || parent->size() != 1 || owner == &loop) {
                    if (owner == &loop && parent->size() == 1) {
                        nest = owner;
                    }
                    break;
                }
                nest = owner;
            }
            for (auto& [container, dimension] : zeroing) {
                if (count) {
                    paddings.push_back({nest, container, dimension, *count, padded});
                }
            }
            return;
        }
        if (!map || !sdfg::symbolic::eq(map->init(), sdfg::symbolic::zero()) || !sdfg::symbolic::eq(map->stride(), sdfg::symbolic::one())) {
            return;
        }
        auto bound = map->canonical_bound();
        if (bound.is_null() || !SymEngine::is_a<SymEngine::Min>(*bound)) {
            return;
        }
        std::optional<int64_t> edge;
        for (auto& argument : bound->get_args()) {
            if (auto value = sdfg::symbolic::constant(argument)) {
                edge = edge ? std::min(*edge, *value) : *value;
            }
        }
        if (!edge || *edge <= 0) {
            return;
        }
        bool staged = true;
        visitor::for_each_block(map->root(), [&](structured_control_flow::Block& block) {
            for (auto* access : block.dataflow().data_nodes()) {
                if (dynamic_cast<const data_flow::ConstantNode*>(access) || !sdfg.exists(access->data())) {
                    continue;
                }
                auto& type = sdfg.type(access->data());
                if (dynamic_cast<const types::Scalar*>(&type) == nullptr && type.storage_type() != StorageType_L1()) {
                    staged = false;
                }
            }
        });
        if (!staged) {
            return;
        }
        builder.update_loop(
            *map, map->indvar(), sdfg::symbolic::Lt(map->indvar(), sdfg::symbolic::integer(*edge)), map->init(), map->update()
        );
    };
    visit(loop);
    for (auto& padding : paddings) {
        auto& type = sdfg.type(padding.container);
        std::vector<int64_t> extents;
        const types::IType* level = &type;
        while (auto* array = dynamic_cast<const types::Array*>(level)) {
            auto extent = sdfg::symbolic::constant(array->num_elements());
            if (!extent) {
                break;
            }
            extents.push_back(*extent);
            level = &array->element_type();
        }
        auto* element = dynamic_cast<const types::Scalar*>(level);
        if (!element || extents.size() <= padding.dimension) {
            continue;
        }
        auto& parent = static_cast<structured_control_flow::Sequence&>(*padding.nest->get_parent());
        structured_control_flow::Sequence* scope = nullptr;
        data_flow::Subset subset;
        for (size_t d = 0; d < extents.size(); ++d) {
            // Counting from 0, the padding's dimension from the elements' end on.
            auto count = d == padding.dimension ? padding.to - padding.from : extents[d];
            auto counter = builder.find_new_name("_zero");
            builder.add_container(counter, types::Scalar(types::PrimitiveType::Int64));
            auto symbol = sdfg::symbolic::symbol(counter);
            auto condition = sdfg::symbolic::Lt(symbol, sdfg::symbolic::integer(count));
            auto update = sdfg::symbolic::add(symbol, sdfg::symbolic::one());
            auto schedule = structured_control_flow::ScheduleType_Sequential::create();
            auto& fill =
                scope
                    ? builder.add_map(*scope, symbol, condition, sdfg::symbolic::zero(), update, schedule)
                    : builder
                          .add_map_before(parent, *padding.nest, symbol, condition, sdfg::symbolic::zero(), update, schedule);
            if (!scope) {
                fills.push_back(&fill);
            }
            subset.push_back(
                d == padding.dimension ? sdfg::symbolic::add(sdfg::symbolic::integer(padding.from), symbol)
                                       : sdfg::symbolic::Expression(symbol)
            );
            scope = &fill.root();
        }
        auto& block = builder.add_block(*scope);
        auto& zero = builder.add_constant(block, "0", *element);
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_memlet(block, zero, "void", tasklet, "_in", {}, *element, DebugInfo());
        builder
            .add_computational_memlet(block, tasklet, "_out", builder.add_access(block, padding.container), subset, type);
    }
    return fills;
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
                bool invariant = std::ranges::all_of(sdfg::symbolic::atoms(offset), [&](auto& atom) {
                    return outer.contains(atom->get_name());
                });
                auto& body = loop.root();
                auto* assigned = body.size() > 0 ? dynamic_cast<structured_control_flow::AssignmentBlock*>(&body.at(0))
                                                 : nullptr;
                auto old_counter = sdfg::symbolic::symbol(to_zero.shifted_container_name());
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
                        .update_loop(loop, loop.indvar(), sdfg::symbolic::Lt(loop.indvar(), bound), loop.init(), loop.update());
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
        if (in_program(*step) && inner && sdfg::symbolic::constant(map->num_iterations()) == 1 && inner->root().size() == 1 &&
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
    // Ragged tiles of the programs run whole before their steps contract, fold and split (see run_whole_staged_tiles):
    // a ragged tile of a reduction becomes one the MVM runs.
    std::vector<size_t> fill_ids;
    for (auto* loop : applicable_loops) {
        if (in_program(*loop)) {
            for (auto* fill : run_whole_staged_tiles(builder, *loop)) {
                fill_ids.push_back(fill->element_id());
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
    std::vector<structured_control_flow::StructuredLoop*> fills;
    for (auto id : fill_ids) {
        if (auto* fill = dynamic_cast<structured_control_flow::StructuredLoop*>(builder.find_element_by_id(id))) {
            fills.push_back(fill);
        }
    }
    programs.insert(programs.begin(), fills.begin(), fills.end());
    split_steps(builder, analysis_manager, others);
    // A step of a program that fusion filled with a neighborhood of several outputs runs one stencil per output.
    std::vector<structured_control_flow::StructuredLoop*> program_steps;
    for (auto* loop : programs) {
        auto* map = dynamic_cast<structured_control_flow::Map*>(loop);
        if (!map || legality::stencil_obstacle(builder.subject(), analysis_manager, *map).empty()) {
            program_steps.push_back(loop);
            continue;
        }
        auto pieces = distribute_neighborhood(builder, analysis_manager, *map);
        program_steps.insert(program_steps.end(), pieces.begin(), pieces.end());
    }
    programs = std::move(program_steps);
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
        // Independent computations have nests of their own already (see passes::NormalFormPass). A neighborhood among
        // them that fusion filled with several outputs runs as one stencil per output.
        auto distributed = transformations::distribute_rows(builder, analysis_manager, *map);
        for (auto* step : distributed) {
            auto pieces = distribute_neighborhood(builder, analysis_manager, *step);
            for (auto* piece : pieces) {
                auto* piece_map = dynamic_cast<structured_control_flow::Map*>(piece);
                steps.push_back(piece);
                if (pieces.size() > 1 && piece_map &&
                    legality::stencil_obstacle(builder.subject(), analysis_manager, *piece_map).empty()) {
                    stencils.insert(piece);
                }
            }
        }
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
        // A neighborhood on the arrays the program stages runs its halo schedule in place (see AxeleraTransform).
        auto* map = dynamic_cast<structured_control_flow::Map*>(&loop);
        if (map && legality::stencil_obstacle(builder.subject(), analysis_manager, *map).empty()) {
            return true;
        }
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
    if (stages_.replay_tiles) {
        changed |= schedule_replays(builder, analysis_manager);
    }
    return changed;
}

namespace {

/// The guard dimensions of tile copies in @p loop's body that move with its counter.
std::vector<std::pair<const sdfg::tiles::TileCopyNode*, sdfg::tiles::TileGuard::Dim>>
counted_guards(structured_control_flow::StructuredLoop& loop) {
    std::vector<std::pair<const sdfg::tiles::TileCopyNode*, sdfg::tiles::TileGuard::Dim>> guards;
    visitor::for_each_block(loop.root(), [&](structured_control_flow::Block& block) {
        for (auto* node : block.dataflow().library_nodes()) {
            auto* copy = dynamic_cast<const sdfg::tiles::TileCopyNode*>(node);
            if (!copy) {
                continue;
            }
            for (auto& dim : copy->guard().dims) {
                if (sdfg::symbolic::uses(dim.base, loop.indvar()) || sdfg::symbolic::uses(dim.max, loop.indvar())) {
                    guards.emplace_back(copy, dim);
                }
            }
        }
    });
    return guards;
}

/// The iterations of @p loop, @p count of them, in which a copy's tile is ragged, provably; none if that is unknown
/// when the program is scheduled.
std::optional<std::vector<int64_t>> ragged_iterations(structured_control_flow::StructuredLoop& loop, int64_t count) {
    std::vector<int64_t> ragged;
    auto guards = counted_guards(loop);
    for (int64_t k = 0; k < count; ++k) {
        auto at = sdfg::symbolic::
            add(loop.init(), sdfg::symbolic::mul(loop.stride(), sdfg::symbolic::integer(k)));
        for (auto& [copy, dim] : guards) {
            auto valid = sdfg::symbolic::constant(sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::expand(
                sdfg::symbolic::subs(sdfg::symbolic::add(sdfg::symbolic::sub(dim.max, dim.base), sdfg::symbolic::one()), loop.indvar(), at)
            )));
            auto size = sdfg::symbolic::constant(copy->plan().src.get_dim(dim.axis));
            if (!valid || !size) {
                return std::nullopt;
            }
            if (*valid < *size) {
                ragged.push_back(k);
                break;
            }
        }
    }
    return ragged;
}

/// Whether the counter of @p loop reaches nothing in its body but the global side of tile copies, affinely, and their
/// guards (see ragged_iterations); and whether some copy moves with it.
bool replayable(structured_control_flow::StructuredLoop& loop) {
    auto counter = loop.indvar();
    bool legal = true;
    bool moves = false;
    auto uses = [&](const sdfg::symbolic::Expression& expression) {
        return !expression.is_null() && sdfg::symbolic::uses(expression, counter);
    };
    std::function<void(structured_control_flow::ControlFlowNode&)> visit = [&](auto& node) {
        if (!legal) {
            return;
        }
        if (auto* inner = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
            legal &= !uses(inner->init()) && !uses(inner->condition()) && !uses(inner->update());
            visit(inner->root());
        } else if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
            for (size_t k = 0; k < sequence->size(); ++k) {
                visit(sequence->at(k));
            }
        } else if (auto* branches = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
            for (size_t k = 0; k < branches->size(); ++k) {
                legal &= !uses(branches->at(k).second);
                visit(branches->at(k).first);
            }
        } else if (auto* assignments = dynamic_cast<structured_control_flow::AssignmentBlock*>(&node)) {
            for (auto& [symbol, value] : assignments->assignments()) {
                legal &= !uses(value);
            }
        } else if (auto* block = dynamic_cast<structured_control_flow::Block*>(&node)) {
            for (auto& memlet : block->dataflow().edges()) {
                for (auto& index : memlet.subset()) {
                    legal &= !uses(index);
                }
            }
            for (auto* library : block->dataflow().library_nodes()) {
                auto* copy = dynamic_cast<sdfg::tiles::TileCopyNode*>(library);
                if (!copy) {
                    legal &= !library->symbols().contains(counter);
                    continue;
                }
                // Guards that move with the counter are ragged_iterations'.
                legal &= !uses(copy->plan().dst.offset());
                auto offset = sdfg::symbolic::expand(copy->plan().src.offset());
                if (uses(offset)) {
                    // The cores' RISC-V copies it, as rows of a matrix or a vector (see emit_tile_copy).
                    legal &= sdfg::symbolic::constant(sdfg::symbolic::affine_decomposition(offset, counter, true).coeff)
                                 .has_value() &&
                             legality::replayed_rows(copy->plan()).has_value();
                    moves = true;
                }
            }
        } else {
            legal = false;
        }
    };
    visit(loop.root());
    return legal && moves;
}

} // namespace

bool LoopScheduler::
    schedule_replays(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    // Inner loops first: peeling an outer loop copies the inner ones of its regular iterations, as scheduled.
    std::vector<std::pair<structured_control_flow::StructuredLoop*, int64_t>> candidates;
    std::function<void(structured_control_flow::ControlFlowNode&, bool)> visit = [&](auto& node, bool program) {
        if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
            auto& schedule = loop->schedule_type();
            bool axelera = schedule.value() == ScheduleType_Axelera::value();
            // Datapaths' loops are the datapaths'.
            if (axelera && !ScheduleType_Axelera::is(schedule, Level::Core)) {
                return;
            }
            visit(loop->root(), program || ScheduleType_Axelera::is(schedule, Level::Core));
            if (program && !axelera && !ScheduleType_AxeleraReplay::is(schedule)) {
                auto count = sdfg::symbolic::constant(sdfg::symbolic::expand(loop->num_iterations()));
                bool sequential = dynamic_cast<structured_control_flow::For*>(loop) ||
                                  schedule.value() == structured_control_flow::ScheduleType_Sequential::value();
                if (sequential && count && *count > 1) {
                    candidates.emplace_back(loop, *count);
                }
            }
        } else if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
            for (size_t k = 0; k < sequence->size(); ++k) {
                visit(sequence->at(k), program);
            }
        } else if (auto* branches = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
            for (size_t k = 0; k < branches->size(); ++k) {
                visit(branches->at(k).first, program);
            }
        }
    };
    visit(builder.subject().root(), false);
    bool changed = false;
    for (auto [loop, count] : candidates) {
        if (!replayable(*loop)) {
            continue;
        }
        auto ragged = ragged_iterations(*loop, count);
        if (!ragged) {
            continue;
        }
        auto* replayed = loop;
        if (!ragged->empty()) {
            // A ragged last tile is peeled: the loop before it replays the whole ones.
            if (*ragged != std::vector<int64_t>{count - 1} || count - 1 < 2) {
                continue;
            }
            auto* parent = dynamic_cast<structured_control_flow::Sequence*>(loop->get_parent());
            auto split_at = sdfg::symbolic::expand(
                sdfg::symbolic::add(loop->init(), sdfg::symbolic::mul(loop->stride(), sdfg::symbolic::integer(count - 1)))
            );
            sdfg::loops::transformations::LoopSplit split(*loop, split_at);
            if (!parent || !split.can_be_applied(builder, analysis_manager)) {
                continue;
            }
            split.apply(builder, analysis_manager);
            changed = true;
            replayed = dynamic_cast<structured_control_flow::StructuredLoop*>(&parent->at(parent->index(*loop) - 1));
            if (!replayed) {
                continue;
            }
            // The split point lies before the original bound, which the split conjoins: it alone bounds the loop.
            builder.update_loop(
                *replayed,
                replayed->indvar(),
                sdfg::symbolic::Lt(replayed->indvar(), split_at),
                replayed->init(),
                replayed->update()
            );
            auto whole = ragged_iterations(*replayed, count - 1);
            if (sdfg::symbolic::constant(sdfg::symbolic::expand(replayed->num_iterations())) != count - 1 || !whole ||
                !whole->empty()) {
                continue;
            }
        }
        builder.update_schedule_type(*replayed, ScheduleType_AxeleraReplay::create());
        changed = true;
    }
    if (changed) {
        analysis_manager.invalidate_all();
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
