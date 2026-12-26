#include "sdfg/scheduling/sdfg/gpu_normalization.h"

#include "sdfg/loops/passes/loop_branches.h"
#include "sdfg/passes/statistics.h"
#include "sdfg/reordering/reordering.h"

namespace sdfg {
namespace scheduling {
namespace sdfg {

bool GPUNormalization::schedule(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    passes::CompileStatistics::enter_stage_if_enabled("normalize");

    // Step 1: Canonicalize ordering of loops and reduce control dependencies
    passes::Pipeline pipeline("GPUNormalization");
    pipeline.register_pass<loops::LoopBranchFoldingPass>();
    pipeline.register_pass<loops::BranchLoopSplitPass>();
    pipeline.register_pass<reordering::StrideMinimization>();
    pipeline.run(builder, analysis_manager);

    // Cleanup
    passes::SymbolPropagation symbol_propagation;
    symbol_propagation.run(builder, analysis_manager);
    passes::DeadDataElimination dead_data_elimination;
    dead_data_elimination.run(builder, analysis_manager);
    auto dead_code_elimination = passes::Pipeline::dead_code_elimination();
    dead_code_elimination.run(builder, analysis_manager);

    // Step 2: Fusion
    passes::Pipeline dce = passes::Pipeline::dead_code_elimination();
    passes::DeadDataElimination dde;

    // New Map Fusion, simpler than previous, but what it can do should be cheaper to do
    reordering::loop_fusion::LoopFusionPass loop_fusion_pass({.allow_init_hoist = true});
    loop_fusion_pass.run(builder, analysis_manager);

    // Cleanup of artifacts of MapFusion
    dde.run(builder, analysis_manager);
    dce.run(builder, analysis_manager);
    passes::Pipeline block_fusion("BlockFusion");
    block_fusion.register_pass<passes::BlockFusionPass>();
    block_fusion.run(builder, analysis_manager);

    passes::RedundantLoadEliminationPass rle;
    rle.run(builder, analysis_manager);
    dde.run(builder, analysis_manager);
    passes::TaskletFusionPass task_fuse_pass;
    task_fuse_pass.run(builder, analysis_manager);

    // Fuse maps (final run: allow init-into-reduction hoisting now that distribution is done)
    auto map_fusion_hoist = reordering::map_fusion(true, false);
    map_fusion_hoist.run(builder, analysis_manager);

    passes::CompileStatistics::exit_stage_if_enabled();
    return true;
}

} // namespace sdfg
} // namespace scheduling
} // namespace sdfg
