#pragma once

#include "sdfg/code_motion/transformations/block_fission.h"
#include "sdfg/code_motion/transformations/block_split.h"
#include "sdfg/code_motion/transformations/hoist_allocation.h"
#include "sdfg/code_motion/transformations/hoist_child.h"
#include "sdfg/code_motion/transformations/move_child.h"
#include "sdfg/plugins/plugins.h"

namespace sdfg::code_motion {

inline void register_code_motion_plugin(plugins::Context& context) {
    auto& registry = context.transformation_registry();
    registry.add<transformations::MoveChild>("MoveChild");
    registry.add<transformations::BlockFission>("BlockFission");
    registry.add<transformations::BlockSplit>("BlockSplit");
    registry.add<transformations::HoistAllocation>("HoistAllocation");
    registry.add<transformations::HoistChild>("HoistChild");
}

} // namespace sdfg::code_motion
