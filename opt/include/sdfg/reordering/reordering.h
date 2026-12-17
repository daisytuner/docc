#pragma once

#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/passes/dataflow/dead_data_elimination.h>
#include <sdfg/passes/dataflow/tasklet_fusion.h>
#include <sdfg/passes/debug_dump_pass.h>
#include <sdfg/passes/pipeline.h>
#include <sdfg/passes/redundant_load_elimination_pass.h>
#include <sdfg/passes/structured_control_flow/block_fusion.h>
#include <sdfg/passes/structured_control_flow/dead_cfg_elimination.h>
#include <sdfg/structured_sdfg.h>

#include "sdfg/loops/passes/loop_branches.h"
#include "sdfg/plugins/plugins.h"
#include "sdfg/reordering/passes/component_distribution.h"
#include "sdfg/reordering/passes/loop_fusion/loop_fusion_pass.h"
#include "sdfg/reordering/passes/map_fusion.h"
#include "sdfg/reordering/passes/perfect_loop_distribution.h"
#include "sdfg/reordering/passes/stride_minimization.h"
#include "sdfg/reordering/transformations/loop_distribute.h"
#include "sdfg/reordering/transformations/loop_interchange.h"
#include "sdfg/reordering/transformations/map_fission.h"
#include "sdfg/reordering/transformations/scalar_expansion.h"

namespace sdfg {
namespace reordering {

inline void register_reordering_plugin(plugins::Context& context) {
    auto& registry = context.transformation_registry();
    registry.add<transformations::LoopDistribute>("LoopDistribute");
    registry.add<transformations::LoopInterchange>("LoopInterchange");
    registry.add<transformations::MapFission>("MapFission");
    registry.add<transformations::ScalarExpansion>("ScalarExpansion");
}

/// Distributes loops as far as legal, nests mixing blocks and loops as well as independent computations within a nest
/// (ComponentDistributionPass), and minimizes the strides of the nests.
inline passes::Pipeline loop_normalization() {
    passes::Pipeline pipeline("Loop Normalization");

    pipeline.register_pass<PerfectLoopDistributionPass>();
    pipeline.register_pass<ComponentDistributionPass>();
    pipeline.register_pass<StrideMinimization>();

    return pipeline;
}

inline passes::Pipeline stride_minimization() {
    passes::Pipeline pipeline("Stride Minimization");

    pipeline.register_pass<StrideMinimization>();

    return pipeline;
}

inline passes::Pipeline map_fusion(bool allow_init_hoist = true, bool allow_prod_into_cons = true) {
    passes::Pipeline p("MapFusion");

    p.register_pass<MapFusionPass>(allow_init_hoist, allow_prod_into_cons);
    p.register_pass<passes::BlockFusionPass>();
    p.register_pass<passes::DeadDataElimination>(true);
    p.register_pass<passes::DeadCFGElimination>(true);

    return p;
}

/**
 * Folds branches that loops' ranges decide and splits loops where branches on their position change, such as the
 * halves of a concatenation, so that the parts are branch-free. Last, so that fused nests split rather than the parts
 * blocking their fusion.
 */
inline void split_loops_at_branches(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    loops::LoopBranchFoldingPass loop_branch_folding;
    loop_branch_folding.run(builder, analysis_manager);
    loops::BranchLoopSplitPass branch_loop_split;
    branch_loop_split.run(builder, analysis_manager);
}

/**
 * Fuses loop nests again after distribution and stride minimization: loop fusion with init-into-reduction hoisting,
 * the clean-up of its artifacts, and map fusion.
 */
inline void fuse_loop_nests(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    passes::Pipeline dce = passes::Pipeline::dead_code_elimination();
    passes::DeadDataElimination dde;

    loop_fusion::LoopFusionPass loop_fusion_pass({.allow_init_hoist = true});
    loop_fusion_pass.run(builder, analysis_manager);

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

    auto map_fusion_hoist = map_fusion(true, false);
    map_fusion_hoist.run(builder, analysis_manager);
}

} // namespace reordering
} // namespace sdfg
