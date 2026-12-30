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

inline passes::Pipeline map_fusion(bool allow_init_hoist = true, bool allow_prod_into_cons = true) {
    passes::Pipeline p("MapFusion");

    p.register_pass<MapFusionPass>(allow_init_hoist, allow_prod_into_cons);
    p.register_pass<passes::BlockFusionPass>();
    p.register_pass<passes::DeadDataElimination>(true);
    p.register_pass<passes::DeadCFGElimination>(true);

    return p;
}

} // namespace reordering
} // namespace sdfg
