#pragma once

#include <optional>

#include "sdfg/tiles/tile_target_registry.h"

namespace docc::target::omp {

class OMPTileTarget : public sdfg::tiles::TileTarget {
public:
    std::optional<sdfg::tiles::AxisSchedule>
    classify(const sdfg::structured_control_flow::ScheduleType& sched) const override {
        if (sched.category() == sdfg::structured_control_flow::ScheduleTypeCategory::None) {
            return std::nullopt;
        }
        return sdfg::tiles::AxisSchedule(sdfg::tiles::Level::Device, space(sdfg::tiles::Level::Device), has_scratchpad());
    }

    sdfg::types::StorageType storage_type(sdfg::tiles::Space space) const override {
        return space == sdfg::tiles::Space::Register ? sdfg::types::StorageType::CPU_Stack()
                                                     : sdfg::types::StorageType::CPU_Heap();
    }

    /// A host thread pool has no on-chip scratchpad: every level cooperates through
    /// global memory.
    sdfg::tiles::Space space(sdfg::tiles::Level) const override {
        return sdfg::tiles::Space::Global;
    }

    bool supports_cooperative_staging(const sdfg::structured_control_flow::ScheduleType&) const override {
        return false;
    }

    unsigned lane_width() const override {
        return 1;
    }

    /// A host thread pool has no cp.async / vector-copy / pipeline library nodes.
    sdfg::data_flow::ImplementationType implementation_type() const override {
        return sdfg::data_flow::ImplementationType_NONE;
    }
};

} // namespace docc::target::omp
