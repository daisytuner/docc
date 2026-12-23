#include "docc/target/axelera/passes/reduction_init_split.h"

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

bool ReductionInitSplitPass::
    run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    std::vector<structured_control_flow::Reduce*> reductions;
    std::function<void(structured_control_flow::ControlFlowNode&)> find = [&](auto& node) {
        if (auto reduce = dynamic_cast<structured_control_flow::Reduce*>(&node)) {
            reductions.push_back(reduce);
        }
        if (auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
            find(loop->root());
        } else if (auto sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
            for (size_t k = 0; k < sequence->size(); ++k) {
                find(sequence->at(k));
            }
        } else if (auto branches = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
            for (size_t k = 0; k < branches->size(); ++k) {
                find(branches->at(k).first);
            }
        } else if (auto loop = dynamic_cast<structured_control_flow::While*>(&node)) {
            find(loop->root());
        }
    };
    find(builder.subject().root());
    bool applied = false;
    for (auto* reduce : reductions) {
        auto parent = dynamic_cast<structured_control_flow::Sequence*>(reduce->get_parent());
        if (!parent || reduce->reductions().size() != 1) {
            continue;
        }
        auto& accumulator = reduce->reductions().front().container;
        // The nearest block before that touches the accumulator, past blocks that do not, such as allocations.
        structured_control_flow::Block* block = nullptr;
        for (auto k = parent->index(*reduce); k-- > 0;) {
            auto candidate = dynamic_cast<structured_control_flow::Block*>(&parent->at(k));
            if (!candidate) {
                break;
            }
            if (std::ranges::any_of(candidate->dataflow().data_nodes(), [&](auto* node) {
                    return node->data() == accumulator;
                })) {
                block = candidate;
                break;
            }
        }
        if (!block) {
            continue;
        }
        auto& graph = block->dataflow();
        bool adjacent = parent->index(*block) + 1 == parent->index(*reduce);
        if (adjacent && graph.nodes().size() <= 3) {
            continue;
        }
        // The one access to the accumulator in the block: written by `acc = constant`, read by nothing else.
        data_flow::Tasklet* init = nullptr;
        data_flow::AccessNode* target = nullptr;
        int accesses = 0;
        for (auto* node : graph.data_nodes()) {
            if (node->data() != accumulator) {
                continue;
            }
            ++accesses;
            target = node;
        }
        if (accesses != 1 || graph.in_degree(*target) != 1 || graph.out_degree(*target) != 0) {
            continue;
        }
        auto& write = *graph.in_edges(*target).begin();
        init = dynamic_cast<data_flow::Tasklet*>(&write.src());
        if (!init || init->code() != data_flow::TaskletCode::assign || graph.in_degree(*init) != 1) {
            continue;
        }
        auto& read = *graph.in_edges(*init).begin();
        auto constant = dynamic_cast<data_flow::ConstantNode*>(&read.src());
        if (!constant || graph.out_degree(*constant) != 1) {
            continue;
        }
        auto& moved = builder.add_block_before(*parent, *reduce, block->debug_info());
        auto& copy = builder.add_tasklet(moved, data_flow::TaskletCode::assign, "_out", {"_in"}, init->debug_info());
        auto& value = builder.add_constant(moved, constant->data(), constant->type(), constant->debug_info());
        builder.add_computational_memlet(moved, value, copy, "_in", read.subset(), read.base_type());
        builder.add_computational_memlet(
            moved, copy, "_out", builder.add_access(moved, accumulator), write.subset(), write.base_type()
        );
        builder.remove_memlet(*block, read);
        builder.remove_memlet(*block, write);
        builder.remove_node(*block, *init);
        builder.remove_node(*block, *constant);
        builder.remove_node(*block, *target);
        if (graph.nodes().empty()) {
            builder.remove_child(*parent, parent->index(*block));
        }
        applied = true;
    }
    if (applied) {
        analysis_manager.invalidate_all();
    }
    return applied;
}

} // namespace docc::target::axelera::passes
