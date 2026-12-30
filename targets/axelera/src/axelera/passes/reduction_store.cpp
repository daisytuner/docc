#include "docc/target/axelera/passes/reduction_store.h"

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

bool ReductionStorePass::
    run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    std::vector<structured_control_flow::Reduce*> loops;
    for (auto* node : analysis_manager.get<sdfg::analysis::LoopAnalysis>().loops()) {
        if (auto reduce = dynamic_cast<structured_control_flow::Reduce*>(node)) {
            loops.push_back(reduce);
        }
    }
    bool applied = false;
    for (auto* loop : loops) {
        auto parent = dynamic_cast<structured_control_flow::Sequence*>(loop->get_parent());
        // Row programs end a reduction in a map at the next phase instead (see codegen::match_reduction).
        auto chain = structured_control_flow::ControlFlowNode::parent_chain(*loop);
        if (!parent || loop->reductions().size() != 1 || std::ranges::any_of(chain, [](auto* ancestor) {
                return dynamic_cast<structured_control_flow::Map*>(ancestor) != nullptr;
            })) {
            continue;
        }
        auto position = static_cast<size_t>(parent->index(*loop));
        auto result = loop->reductions().front().container;
        // A store reads the result in the block right after; another reduction's initialization does not.
        auto next = position + 1 < parent->size()
                        ? dynamic_cast<structured_control_flow::Block*>(&parent->at(position + 1))
                        : nullptr;
        if (next && std::ranges::any_of(next->dataflow().data_nodes(), [&](auto* access) {
                return access->data() == result && next->dataflow().out_degree(*access) > 0;
            })) {
            continue;
        }
        auto init = position > 0 ? dynamic_cast<structured_control_flow::Block*>(&parent->at(position - 1)) : nullptr;
        auto* scalar = dynamic_cast<const types::Scalar*>(&sdfg.type(result));
        if (!init || !scalar || !sdfg.is_transient(result)) {
            continue;
        }
        auto accumulator = builder.find_new_name(result + "_acc");
        builder.add_container(accumulator, *scalar);
        auto from = sdfg::symbolic::symbol(result), to = sdfg::symbolic::symbol(accumulator);
        init->replace(from, to);
        loop->replace(from, to);
        auto& store = builder.add_block_after(*parent, *loop, loop->debug_info());
        auto& tasklet = builder.add_tasklet(store, data_flow::TaskletCode::assign, "_out", {"_in"}, loop->debug_info());
        builder.add_computational_memlet(store, builder.add_access(store, accumulator), tasklet, "_in", {}, *scalar);
        builder.add_computational_memlet(store, tasklet, "_out", builder.add_access(store, result), {}, *scalar);
        applied = true;
    }
    if (applied) {
        analysis_manager.invalidate_all();
    }
    return applied;
}

} // namespace docc::target::axelera::passes
