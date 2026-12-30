#pragma once

#include "sdfg/loops/transformations/loop_peeling.h"
#include "sdfg/loops/transformations/loop_shift.h"
#include "sdfg/loops/transformations/loop_skewing.h"
#include "sdfg/loops/transformations/loop_split.h"
#include "sdfg/loops/transformations/loop_tiling.h"
#include "sdfg/loops/transformations/loop_unroll.h"
#include "sdfg/loops/transformations/map_collapse.h"
#include "sdfg/loops/transformations/map_delinearize.h"
#include "sdfg/loops/transformations/map_pieces.h"
#include "sdfg/loops/transformations/multi_level_tiling.h"
#include "sdfg/loops/transformations/trivial_loop_elimination.h"
#include "sdfg/loops/transformations/unroll_transform.h"
#include "sdfg/loops/transformations/vectorize_transform.h"
#include "sdfg/plugins/plugins.h"

namespace sdfg::loops {

inline void register_loops_plugin(plugins::Context& context) {
    auto& registry = context.transformation_registry();
    registry.add<transformations::LoopTiling>("LoopTiling");
    registry.add<transformations::LoopUnroll>("LoopUnroll");
    registry.add<transformations::MapCollapse>("MapCollapse");
    registry.add<transformations::MapDelinearize>("MapDelinearize");
    registry.add<transformations::MultiLevelTiling>("MultiLevelTiling");
    registry.add<transformations::LoopSkewing>("LoopSkewing");
    registry.add<transformations::LoopShift>("LoopShift");
    registry.add<transformations::LoopSplit>("LoopSplit");
    registry.add<transformations::MapPieces>("MapPieces");
    registry.add<transformations::LoopPeeling>("LoopPeeling");
    registry.add<transformations::TrivialLoopElimination>("TrivialLoopElimination");
    registry.add<transformations::VectorizeTransform>("VectorizeTransform");
    registry.add<transformations::UnrollTransform>("UnrollTransform");
}

} // namespace sdfg::loops
