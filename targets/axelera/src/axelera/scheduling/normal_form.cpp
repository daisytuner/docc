#include "docc/target/axelera/scheduling/normal_form.h"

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
#include "docc/target/axelera/passes/indexed_store.h"
#include "docc/target/axelera/passes/indirect_staging.h"
#include "docc/target/axelera/passes/load_split.h"
#include "docc/target/axelera/passes/placed_copy.h"
#include "docc/target/axelera/passes/reduction_init_split.h"
#include "docc/target/axelera/passes/row_collapse.h"

namespace docc::target::axelera::scheduling {

using namespace sdfg;

sdfg::passes::Pipeline NormalFormPass::rewrites() {
    sdfg::passes::Pipeline pipeline("AxeleraNormalFormRewrites");
    pipeline.register_pass<passes::PlacedCopyPass>();
    // docc's loop distribution, as in reordering::loop_normalization without its stride minimization, whose loop order
    // for caches does not keep the accesses a datapath streams contiguous: nests of loops and blocks become perfect
    // nests, and independent computations in a nest, such as an expert's Ozaki slices or a KV cache's keys and values,
    // get a nest each, a datapath of its own, or a block copy straight to its target (see passes::IndirectStagingPass).
    pipeline.register_pass<reordering::PerfectLoopDistributionPass>();
    pipeline.register_pass<reordering::ComponentDistributionPass>();
    pipeline.register_pass<passes::IndirectStagingPass>();
    pipeline.register_pass<passes::IndexedStorePass>();
    pipeline.register_pass<loops::TrivialLoopEliminationPass>();
    pipeline.register_pass<loops::MapDelinearizationPass>();
    pipeline.register_pass<passes::RowCollapsePass>();
    // Loops split where branches on their position change, such as the halves of a concatenation.
    pipeline.register_pass<loops::BranchLoopSplitPass>();
    return pipeline;
}

sdfg::passes::Pipeline NormalFormPass::cleanup() {
    sdfg::passes::Pipeline pipeline("AxeleraNormalFormCleanup");
    pipeline.register_pass<sdfg::passes::BlockFusionPass>();
    pipeline.register_pass<sdfg::passes::RedundantLoadEliminationPass>();
    pipeline.register_pass<sdfg::passes::DeadDataElimination>();
    pipeline.register_pass<sdfg::passes::TaskletFusionPass>();
    return pipeline;
}

bool NormalFormPass::run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    // Loads split from computing blocks before the pipeline, so that passes::IndirectStagingPass sees them as
    // selectors, and after it, as its block fusion merges them back: inside the pipeline the two would alternate
    // forever.
    bool changed = passes::LoadSplitPass().run_pass(builder, analysis_manager);
    auto normal_form = rewrites();
    changed |= normal_form.run(builder, analysis_manager);
    // Fuses the blocks the rewrites leave apart, once they are done: inside the pipeline, block fusion would merge the
    // components the distribution splits, and the two would alternate forever.
    auto fusion = cleanup();
    changed |= fusion.run(builder, analysis_manager);
    // The clean-up leaves dead code behind, as after loop fusion.
    auto dead_code_elimination = sdfg::passes::Pipeline::dead_code_elimination();
    changed |= dead_code_elimination.run(builder, analysis_manager);
    changed |= passes::LoadSplitPass().run_pass(builder, analysis_manager);
    // Also after the pipeline's block fusion, which may merge an initialization into the block before it.
    changed |= passes::ReductionInitSplitPass().run_pass(builder, analysis_manager);
    return changed;
}

} // namespace docc::target::axelera::scheduling
