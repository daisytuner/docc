#include "docc/target/axelera/passes/load_split.h"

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

namespace docc::target::axelera::passes {

using namespace sdfg;

bool LoadSplitPass::run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    std::vector<structured_control_flow::Block*> blocks;
    visitor::for_each_block(sdfg.root(), [&](structured_control_flow::Block& block) {
        blocks.push_back(&block);
    });
    bool applied = false;
    for (auto* block : blocks) {
        auto parent = dynamic_cast<structured_control_flow::Sequence*>(block->get_parent());
        auto& graph = block->dataflow();
        // Inside a map or a reduction, loading an element and computing with it is what a datapath does per lane.
        auto chain = structured_control_flow::ControlFlowNode::parent_chain(*block);
        if (!parent || std::ranges::any_of(chain, [](auto* ancestor) {
                return dynamic_cast<structured_control_flow::Map*>(ancestor) != nullptr ||
                       dynamic_cast<structured_control_flow::Reduce*>(ancestor) != nullptr;
            })) {
            continue;
        }
        // Array elements that computations read directly become loads into scalars of their own first.
        bool math_only = std::ranges::all_of(graph.library_nodes(), [](auto* node) {
            return dynamic_cast<math::cmath::CMathNode*>(node) != nullptr;
        });
        bool computes = !graph.library_nodes().empty() || std::ranges::any_of(graph.tasklets(), [](auto* tasklet) {
            return tasklet->code() != data_flow::TaskletCode::assign;
        });
        if (math_only) {
            // Array elements that computations read directly, and elements that data selects copied into arrays
            // (`t[0] = s[i]` for a loaded `i`, as a gather of the top k leaves).
            auto selected = [&](const data_flow::Memlet& edge) {
                return std::ranges::any_of(edge.subset(), [&](auto& dimension) {
                    return std::ranges::any_of(sdfg::symbolic::atoms(dimension), [&](auto& atom) {
                        auto name = atom->get_name();
                        return sdfg.exists(name) && sdfg.is_transient(name) &&
                               dynamic_cast<const types::Scalar*>(&sdfg.type(name));
                    });
                });
            };
            std::vector<const data_flow::Memlet*> operands;
            for (auto& edge : graph.edges()) {
                auto source = dynamic_cast<const data_flow::AccessNode*>(&edge.src());
                auto code = dynamic_cast<const data_flow::CodeNode*>(&edge.dst());
                auto tasklet = dynamic_cast<const data_flow::Tasklet*>(code);
                if (!source || !code || dynamic_cast<const data_flow::ConstantNode*>(source) ||
                    dynamic_cast<const types::Scalar*>(&sdfg.type(source->data()))) {
                    continue;
                }
                bool assign = tasklet && tasklet->code() == data_flow::TaskletCode::assign;
                bool copies_selected = false;
                if (assign && !computes && selected(edge)) {
                    auto& out = *graph.out_edges(*tasklet).begin();
                    auto target = dynamic_cast<const data_flow::AccessNode*>(&out.dst());
                    copies_selected = target && !dynamic_cast<const types::Scalar*>(&sdfg.type(target->data()));
                }
                if ((computes && !assign) || copies_selected) {
                    operands.push_back(&edge);
                }
            }
            for (auto* edge : operands) {
                auto& source = static_cast<data_flow::AccessNode&>(const_cast<data_flow::DataFlowNode&>(edge->src()));
                auto& code = static_cast<data_flow::CodeNode&>(const_cast<data_flow::DataFlowNode&>(edge->dst()));
                auto connector = edge->dst_conn();
                types::Scalar element(edge->base_type().primitive_type());
                auto scalar = builder.find_new_name("_operand");
                builder.add_container(scalar, element);
                auto& assign =
                    builder.add_tasklet(*block, data_flow::TaskletCode::assign, "_out", {"_in"}, block->debug_info());
                auto subset = edge->subset();
                auto base = edge->base_type().clone();
                builder.add_computational_memlet(*block, source, assign, "_in", subset, *base);
                auto& loaded = builder.add_access(*block, scalar);
                builder.add_computational_memlet(*block, assign, "_out", loaded, {}, element);
                builder.remove_memlet(*block, *edge);
                builder
                    .add_computational_memlet(*block, builder.add_access(*block, scalar), code, connector, {}, element);
            }
        }
        std::vector<data_flow::Tasklet*> loads;
        for (auto* tasklet : graph.tasklets()) {
            if (tasklet->code() != data_flow::TaskletCode::assign || graph.in_degree(*tasklet) != 1 ||
                graph.out_degree(*tasklet) != 1) {
                continue;
            }
            auto& in = *graph.in_edges(*tasklet).begin();
            auto& out = *graph.out_edges(*tasklet).begin();
            auto source = dynamic_cast<data_flow::AccessNode*>(&in.src());
            auto target = dynamic_cast<data_flow::AccessNode*>(&out.dst());
            if (source && target && !dynamic_cast<data_flow::ConstantNode*>(source) && graph.in_degree(*source) == 0 &&
                !dynamic_cast<const types::Scalar*>(&sdfg.type(source->data())) &&
                dynamic_cast<const types::Scalar*>(&sdfg.type(target->data())) && sdfg.is_transient(target->data())) {
                loads.push_back(tasklet);
            }
        }
        // Only blocks that also compute: loads alone are a load step already.
        if (loads.empty() || graph.nodes().size() == 3 * loads.size()) {
            continue;
        }
        auto& moved = builder.add_block_before(*parent, *block, block->debug_info());
        for (auto* tasklet : loads) {
            auto& in = *graph.in_edges(*tasklet).begin();
            auto& out = *graph.out_edges(*tasklet).begin();
            auto& source = static_cast<data_flow::AccessNode&>(in.src());
            auto& target = static_cast<data_flow::AccessNode&>(out.dst());
            auto& copy =
                builder.add_tasklet(moved, data_flow::TaskletCode::assign, "_out", {"_in"}, tasklet->debug_info());
            builder.add_computational_memlet(
                moved, builder.add_access(moved, source.data()), copy, "_in", in.subset(), in.base_type()
            );
            builder.add_computational_memlet(
                moved, copy, "_out", builder.add_access(moved, target.data()), out.subset(), out.base_type()
            );
            // The block reads the loaded scalar instead.
            builder.remove_memlet(*block, in);
            builder.remove_memlet(*block, out);
            builder.remove_node(*block, *tasklet);
            if (graph.in_degree(source) == 0 && graph.out_degree(source) == 0) {
                builder.remove_node(*block, source);
            }
            if (graph.in_degree(target) == 0 && graph.out_degree(target) == 0) {
                builder.remove_node(*block, target);
            }
        }
        applied = true;
    }
    if (applied) {
        analysis_manager.invalidate_all();
    }
    return applied;
}

} // namespace docc::target::axelera::passes
