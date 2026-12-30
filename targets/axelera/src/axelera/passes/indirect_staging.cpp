#include "docc/target/axelera/passes/indirect_staging.h"
#include "docc/target/axelera/analysis/declarations.h"

#include <cmath>
#include <map>
#include <optional>
#include <ranges>
#include <sdfg/analysis/loop_analysis.h>
#include <sdfg/analysis/users.h>
#include <sdfg/code_motion/transformations/block_fission.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_node.h>
#include <sdfg/data_flow/library_nodes/math/blas/gemm_node.h>
#include <sdfg/data_flow/library_nodes/math/cmath/cmath_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/copy_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/matmul_node.h>
#include <sdfg/data_flow/library_nodes/stdlib/free.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/loops/passes/loop_branches.h>
#include <sdfg/loops/passes/map_delinearization.h>
#include <sdfg/loops/passes/trivial_loop_elimination_pass.h>
#include <sdfg/loops/transformations/trivial_loop_elimination.h>
#include <sdfg/parallelization/analysis/parallel_patterns.h>
#include <sdfg/passes/dataflow/constant_propagation.h>
#include <sdfg/passes/dataflow/dead_data_elimination.h>
#include <sdfg/passes/dataflow/tasklet_fusion.h>
#include <sdfg/passes/redundant_load_elimination_pass.h>
#include <sdfg/passes/structured_control_flow/block_fusion.h>
#include <sdfg/reordering/passes/component_distribution.h>
#include <sdfg/reordering/passes/perfect_loop_distribution.h>
#include <sdfg/reordering/transformations/loop_distribute.h>
#include <sdfg/structured_control_flow/for.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <sdfg/tiles/transformations/local_storage.h>
#include <sdfg/types/array.h>
#include <sdfg/types/pointer.h>
#include <sdfg/visitor/for_each.h>
#include <set>
#include <unordered_map>
#include "docc/target/axelera/analysis/block_copies.h"

namespace docc::target::axelera::passes {

using namespace sdfg;

namespace {

/// The buffers docc's local storage stages tiles in (see IndirectStagingPass).
constexpr std::string_view STAGE_PREFIX = "__daisy_local_storage_";

/// @p layout as one dimension, if it addresses contiguous elements in row-major order.
math::tensor::TensorLayout flattened(const math::tensor::TensorLayout& layout) {
    sdfg::symbolic::Expression expected = sdfg::symbolic::one();
    for (size_t d = layout.dims(); d-- > 0;) {
        if (!sdfg::symbolic::eq(layout.get_stride(d), expected)) {
            return layout;
        }
        expected = sdfg::symbolic::expand(sdfg::symbolic::mul(expected, layout.get_dim(d)));
    }
    return math::tensor::TensorLayout({expected}, {sdfg::symbolic::one()}, layout.offset());
}

/// Replaces the tile copy into @p buffer that local storage put before @p nest by a copy node with its layouts, as
/// the target's other copies between arrays in memory are.
void to_tensor_copy(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Sequence& parent,
    structured_control_flow::ControlFlowNode& nest,
    const std::string& buffer
) {
    for (auto i = parent.index(nest); i-- > 0;) {
        auto* block = dynamic_cast<structured_control_flow::Block*>(&parent.at(i));
        auto nodes = block ? block->dataflow().library_nodes() : decltype(block->dataflow().library_nodes()){};
        auto* tile = nodes.size() == 1 ? dynamic_cast<sdfg::tiles::TileCopyNode*>(*nodes.begin()) : nullptr;
        if (!tile) {
            continue;
        }
        // Both operands are pointers it takes: _src the array, _dst the buffer it writes through.
        std::string source, target;
        for (auto& edge : block->dataflow().in_edges(*tile)) {
            (edge.dst_conn() == "_src" ? source
                                       : target) = static_cast<const data_flow::AccessNode&>(edge.src()).data();
        }
        if (target != buffer) {
            continue;
        }
        auto element = types::Scalar(analysis::declaration(builder.subject(), buffer)->primitive_type());
        auto from = flattened(tile->plan().src);
        auto to = flattened(tile->plan().dst);
        auto debug_info = tile->debug_info();
        auto& replacement = builder.add_block_before(parent, *block, debug_info);
        auto& copy = builder.add_library_node<math::tensor::TensorCopyNode>(replacement, debug_info, from, to);
        types::Pointer flat(element);
        builder.add_computational_memlet(replacement, builder.add_access(replacement, source), copy, "X", {}, flat);
        builder.add_computational_memlet(replacement, builder.add_access(replacement, target), copy, "Y", {}, flat);
        builder.remove_child(parent, parent.index(*block));
        return;
    }
    throw InvalidSDFGException("AxeleraIndirectStaging: no tile copy into " + buffer + " before the nest");
}

} // namespace

bool IndirectStagingPass::
    run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    sdfg::symbolic::SymbolSet loaded;
    visitor::for_each_block(sdfg.root(), [&](structured_control_flow::Block& block) {
        for (auto& scalar : analysis::loaded_scalars(sdfg, block)) {
            loaded.insert(sdfg::symbolic::symbol(scalar));
        }
    });
    sdfg::symbolic::SymbolSet selectors;
    auto data_dependent = [&](const sdfg::symbolic::Expression& expr) {
        for (auto& symbol : SymEngine::free_symbols(*expr)) {
            if (selectors.contains(SymEngine::rcp_static_cast<const SymEngine::Symbol>(symbol))) {
                return true;
            }
        }
        return false;
    };
    bool applied = false;
    for (bool staged = true; staged;) {
        staged = false;
        // The nests in program order, so that a later nest finds the copy an earlier one staged of the same block.
        std::vector<structured_control_flow::ControlFlowNode*> nests;
        visitor::for_each_block(sdfg.root(), [&](structured_control_flow::Block& block) {
            structured_control_flow::Map* top = nullptr;
            for (auto* ancestor : structured_control_flow::ControlFlowNode::parent_chain(block)) {
                if (auto outer = dynamic_cast<structured_control_flow::Map*>(ancestor)) {
                    top = outer;
                }
            }
            if (top && std::ranges::find(nests, top) == nests.end()) {
                nests.push_back(top);
            }
        });
        for (auto* node : nests) {
            auto map = dynamic_cast<structured_control_flow::Map*>(node);
            auto chain = map ? structured_control_flow::ControlFlowNode::parent_chain(*map)
                             : std::vector<structured_control_flow::ControlFlowNode*>{};
            if (!map || std::ranges::any_of(chain, [](auto* ancestor) {
                    return dynamic_cast<structured_control_flow::Map*>(ancestor) != nullptr;
                })) {
                continue;
            }
            // Elements select loaded scalars and the counters of the sequential loops around the nest that run a
            // number of times only known at run time, which the AI cores replay rather than unroll.
            selectors = loaded;
            for (auto* ancestor : chain) {
                auto loop = dynamic_cast<structured_control_flow::For*>(ancestor);
                if (loop && !sdfg::symbolic::constant(sdfg::symbolic::expand(loop->num_iterations()))) {
                    selectors.insert(loop->indvar());
                }
            }
            if (selectors.empty()) {
                continue;
            }
            // The first read in the nest at a data-dependent element, and the loops around it up to the nest's top:
            // maps and sequential loops (e.g. a reduction's) alike, as the staged block spans all their counters.
            data_flow::Memlet* read = nullptr;
            std::vector<structured_control_flow::StructuredLoop*> maps;
            visitor::for_each_block(map->root(), [&](structured_control_flow::Block& block) {
                if (read) {
                    return;
                }
                for (auto& edge : block.dataflow().edges()) {
                    auto source = dynamic_cast<data_flow::AccessNode*>(&edge.src());
                    if (source && !dynamic_cast<data_flow::ConstantNode*>(source) && edge.subset().size() == 1 &&
                        data_dependent(edge.subset()[0])) {
                        read = &edge;
                        for (auto* ancestor : structured_control_flow::ControlFlowNode::parent_chain(block)) {
                            if (auto inner = dynamic_cast<structured_control_flow::StructuredLoop*>(ancestor)) {
                                maps.push_back(inner);
                            }
                            if (ancestor == map) {
                                break;
                            }
                        }
                        return;
                    }
                }
            });
            if (!read) {
                continue;
            }
            auto& access = static_cast<data_flow::AccessNode&>(read->src());
            auto container = access.data();
            auto index = sdfg::symbolic::expand(read->subset()[0]);
            // index = data part + the part the maps' counters move; the block spans the latter over the maps.
            sdfg::symbolic::ExpressionMapping zero_data;
            for (auto& symbol : selectors) {
                zero_data[symbol] = sdfg::symbolic::zero();
            }
            auto moving = sdfg::symbolic::expand(sdfg::symbolic::subs(index, zero_data));
            auto data = sdfg::symbolic::expand(sdfg::symbolic::sub(index, moving));
            sdfg::symbolic::ExpressionMapping low, high;
            bool box = true;
            for (auto* inner : maps) {
                auto init = sdfg::symbolic::constant(inner->init());
                auto count = sdfg::symbolic::constant(inner->num_iterations());
                if (!init || !count || *count < 1 || !sdfg::symbolic::eq(inner->stride(), sdfg::symbolic::one())) {
                    box = false;
                    break;
                }
                auto at = [&](int64_t value) {
                    return sdfg::symbolic::subs(moving, inner->indvar(), sdfg::symbolic::integer(value));
                };
                auto step = sdfg::symbolic::constant(sdfg::symbolic::expand(sdfg::symbolic::sub(at(*init + 1), at(*init))));
                if (!step) {
                    box = false;
                    break;
                }
                auto first = sdfg::symbolic::integer(*init), last = sdfg::symbolic::integer(*init + *count - 1);
                low[inner->indvar()] = *step >= 0 ? first : last;
                high[inner->indvar()] = *step >= 0 ? last : first;
            }
            // The block must span every counter the moving part uses; a counter of a loop outside the nest would
            // move the block per iteration, which one copy before the nest cannot stage.
            for (auto& symbol : SymEngine::free_symbols(*moving)) {
                auto counter = SymEngine::rcp_static_cast<const SymEngine::Symbol>(symbol);
                box &= low.find(counter) != low.end();
            }
            if (!box || data_dependent(moving)) {
                continue;
            }
            // The copy before the nest reads what the nest's reads would only if (1) the selected part depends on
            // nothing but the selectors, (2) the nest writes neither a selector nor the array, nor reaches either
            // through a view, so both hold the values they have on entry, and nothing runs between copy and nest.
            auto& users = analysis_manager.get<sdfg::analysis::Users>();
            sdfg::analysis::UsersView inside(users, *map);
            auto changed = [&](const std::string& name) {
                return !inside.writes(name).empty() || !inside.views(name).empty() || !inside.moves(name).empty();
            };
            bool invariant = !changed(container);
            for (auto& symbol : SymEngine::free_symbols(*data)) {
                auto selector = SymEngine::rcp_static_cast<const SymEngine::Symbol>(symbol);
                invariant &= selectors.contains(selector) && !changed(selector->get_name());
            }
            if (!invariant) {
                continue;
            }
            auto lo = sdfg::symbolic::expand(sdfg::symbolic::subs(moving, low));
            auto extent = sdfg::symbolic::constant(
                sdfg::symbolic::expand(sdfg::symbolic::add(sdfg::symbolic::sub(sdfg::symbolic::subs(moving, high), lo), sdfg::symbolic::one()))
            );
            auto declared = analysis::declaration(sdfg, container);
            auto* pointer = dynamic_cast<const types::Pointer*>(declared.get());
            auto* element = pointer && pointer->has_pointee_type()
                                ? dynamic_cast<const types::Scalar*>(&pointer->pointee_type())
                                : nullptr;
            if (!extent || !element) {
                continue;
            }
            // Every read of the node must be of the same block, which it then reads in the staging buffer.
            auto& dataflow = access.get_parent();
            bool same = true;
            for (auto& edge : dataflow.out_edges(access)) {
                same &=
                    edge.subset().size() == 1 &&
                    sdfg::symbolic::eq(
                        sdfg::symbolic::expand(sdfg::symbolic::sub(edge.subset()[0], sdfg::symbolic::subs(edge.subset()[0], zero_data))),
                        data
                    );
            }
            if (!same) {
                continue;
            }
            auto offset = sdfg::symbolic::expand(sdfg::symbolic::add(data, lo));
            auto& parent = static_cast<structured_control_flow::Sequence&>(*map->get_parent());
            // A nest that only copies the block, in order, to the start of an array of its type becomes one copy
            // straight there: no stage, and no datapath rounding the elements to float18 on the way.
            if (auto target = analysis::
                    copied_block(sdfg, analysis_manager, *map, container, offset, *extent, element->primitive_type())) {
                auto& block = builder.add_block_before(parent, *map, map->debug_info());
                math::tensor::TensorLayout from({sdfg::symbolic::integer(*extent)}, {sdfg::symbolic::one()}, offset);
                math::tensor::TensorLayout to({sdfg::symbolic::integer(*extent)});
                auto& copy = builder.add_library_node<math::tensor::TensorCopyNode>(block, map->debug_info(), from, to);
                types::Pointer flat(types::Scalar(element->primitive_type()));
                builder.add_computational_memlet(block, builder.add_access(block, container), copy, "X", {}, flat);
                builder.add_computational_memlet(block, builder.add_access(block, *target), copy, "Y", {}, flat);
                builder.remove_child(parent, parent.index(*map));
                analysis_manager.invalidate_all();
                applied = staged = true;
                break;
            }
            // An earlier copy of the same block before the nest holds what this one would if nothing between them
            // writes, views or moves the array, its stage or a selector; the nest then reads that stage instead.
            std::string stage;
            for (int k = parent.index(*map) - 1; k >= 0 && stage.empty(); --k) {
                auto& node = parent.at(k);
                if (auto earlier = dynamic_cast<structured_control_flow::Block*>(&node)) {
                    auto nodes = earlier->dataflow().library_nodes();
                    auto* copy = nodes.size() == 1 ? dynamic_cast<math::tensor::TensorCopyNode*>(*nodes.begin())
                                                   : nullptr;
                    if (copy && copy->layout_x().shape().size() == 1 &&
                        sdfg::symbolic::eq(copy->layout_x().shape()[0], sdfg::symbolic::integer(*extent)) &&
                        sdfg::symbolic::eq(sdfg::symbolic::expand(copy->layout_x().offset()), offset)) {
                        std::string from, to;
                        // The copy reads both operands' pointers: X the source, Y the target.
                        for (auto& edge : earlier->dataflow().in_edges(*copy)) {
                            auto& operand = static_cast<const data_flow::AccessNode&>(edge.src()).data();
                            (edge.dst_conn() == "X" ? from : to) = operand;
                        }
                        if (from == container && to.starts_with(STAGE_PREFIX)) {
                            stage = to;
                            break;
                        }
                    }
                }
                sdfg::analysis::UsersView between(users, node);
                auto touched = [&](const std::string& name) {
                    return !between.writes(name).empty() || !between.views(name).empty() ||
                           !between.moves(name).empty();
                };
                bool clean = !touched(container);
                for (auto& symbol : SymEngine::free_symbols(*offset)) {
                    clean &= !touched(SymEngine::rcp_static_cast<const SymEngine::Symbol>(symbol)->get_name());
                }
                if (!clean) {
                    break;
                }
            }
            if (!stage.empty()) {
                for (auto& edge : dataflow.out_edges(access)) {
                    auto local = sdfg::symbolic::expand(sdfg::symbolic::sub(sdfg::symbolic::subs(edge.subset()[0], zero_data), lo));
                    edge.set_subset({local});
                    edge.set_base_type(*analysis::declaration(sdfg, stage));
                }
                access.data(stage);
            } else {
                // docc's local storage stages the tile the nest reads before it, at the offset the selectors give.
                sdfg::transformations::LocalStorage local(*map, access);
                if (!local.can_be_applied(builder, analysis_manager)) {
                    continue;
                }
                local.apply(builder, analysis_manager);
                to_tensor_copy(builder, parent, *map, local.local_container());
            }
            analysis_manager.invalidate_all();
            applied = staged = true;
            break;
        }
    }
    return applied;
}

} // namespace docc::target::axelera::passes
