#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "sdfg/data_flow/library_node.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/tiles/bank_conflicts.h"
#include "sdfg/tiles/tile.h"
#include "sdfg/types/type.h"

namespace sdfg {
namespace tiles {

/**
 * @file tile_target.h
 * @brief The complete target-specific contract of the tile algebra.
 *
 * Everything else in the tiles API is target-neutral: @ref Layout, @ref Tile,
 * @ref LocalityPlan, @ref PackedBuffer, @ref TiledCopy, and the @ref Level /
 * @ref Space lattices. A backend (CUDA, ROCm, OpenMP, Tenstorrent, ...) makes its
 * schedules and memory legible to that neutral core by implementing a handful of
 * per-target facts:
 *
 *   1. how its loop schedules cooperate         \-> @ref classify (a schedule -> @ref AxisSchedule),
 *   2. which memory tier backs each cooperation level \-> @ref space (a @ref Level -> @ref Space),
 *   3. whether a schedule can drive a cooperative staging copy \-> @ref supports_cooperative_staging,
 *   4. which concrete buffer realizes a memory tier \-> @ref storage_type (a @ref Space -> StorageType),
 *   5. its SIMD lane width for bank-conflict avoidance \-> @ref lane_width,
 *   6. the banks of a banked memory tier (optional) \-> @ref bank_model.
 *
 * (@ref has_scratchpad is derived from @ref space, not implemented.) These are the
 * *only* places the tile algebra needs to know a target exists. A @ref TileTarget
 * replaces the hard-coded `"CUDA_Offload"` / `"ROCM_Offload"` / `NV_Shared` /
 * `gpu_warp_size` checks that would otherwise scatter through `AxisSchedule::classify`
 * and `LocalStorage`. New targets (including externally linked ones) plug in by
 * implementing this interface and registering it; no edit to the tiles core is
 * required.
 */
class TileTarget {
public:
    virtual ~TileTarget() = default;

    /// Classify one loop's @p sched into target-neutral cooperation facts
    /// (@ref AxisSchedule: level, spatial axis, parallel size, sync), or
    /// `std::nullopt` when the schedule does not shape storage (a sequential loop).
    /// Replaces the target-string switch inside `AxisSchedule::classify`.
    virtual std::optional<AxisSchedule> classify(const structured_control_flow::ScheduleType& sched) const = 0;

    /// The memory @ref Space backing cooperation at each @ref Level on this target:
    /// a GPU maps `Group -> Shared`, `Subgroup -> Register`; a flat CPU maps every
    /// level to `Global`; an exotic scratchpad target maps whichever levels it
    /// materializes on-chip. `classify` stamps each axis with `space(its
    /// level)`. This is the single per-level, per-target memory fact the tile
    /// algebra reads.
    virtual Space space(Level level) const = 0;

    /// Whether this target exposes any on-chip cooperative tier below global memory
    /// (a scratchpad hierarchy), derived from @ref space. `classify` stamps
    /// it onto every axis so the tile algebra can tell a device-wide axis that sits
    /// atop a scratchpad (GPU grid) from a flat host axis, without naming any target.
    bool has_scratchpad() const {
        return space(Level::Group) != Space::Global || space(Level::Subgroup) != Space::Global;
    }

    /// Whether @p sched can host a block-cooperative shared-memory staging copy
    /// driven by its own parallel threads (i.e. a genuine offload schedule), as
    /// opposed to a legacy fused whole-kernel schedule that cooperates at group
    /// level but cannot carry a separate copy Map. Distinguishes the two where
    /// `classify` alone maps both to @ref Level::Group.
    virtual bool supports_cooperative_staging(const structured_control_flow::ScheduleType& sched) const = 0;

    /// The concrete buffer that realizes an abstract cooperation @ref Space on this
    /// target: e.g. `Shared -> NV_Shared` / `TT_L1`, `Global -> NV_Global`,
    /// `Register -> ` a thread-private stack/register block. Replaces the
    /// `Space`-to-`StorageType` switch in `LocalStorage`.
    virtual types::StorageType storage_type(Space space) const = 0;

    /// The buffer for scratchpad tier @p tier (e.g. "l1", or "imc" for a contraction unit's operands), for targets
    /// that place tiles by tier rather than by the schedule's space; nullopt if the target has none.
    virtual std::optional<types::StorageType> tier_storage(const std::string& tier) const {
        return std::nullopt;
    }

    /// Elements stored before the first and after the last of each dim of a dense, row-major tile staged in
    /// @p storage (see PackedBuffer::before).
    struct Padding {
        std::vector<int64_t> before;
        std::vector<int64_t> after;
    };

    /**
     * The padding of a tile of @p extents staged in @p storage, whose first element is at @p origin of the container
     * it stages, whose writes start at @p first_write within it if it is written, and which its loop accesses at
     * neighboring elements if @p neighbors, as a stencil does: such as rows of whole vectors that start the writes at
     * a vector boundary of the container. None by default.
     */
    virtual Padding padding(
        const types::StorageType& storage,
        const std::vector<int64_t>& extents,
        const std::vector<symbolic::Expression>& origin,
        const std::optional<std::vector<int64_t>>& first_write,
        bool neighbors
    ) const {
        return {};
    }

    /// Whether each iteration of a map scheduled @p sched has its own instance of the containers in @p storage, the
    /// same in every map so scheduled: accesses to them in iterations of different numbers never touch the same
    /// memory, and those in iterations of the same number do, as an AI core's local memory persists across the
    /// programs it runs. False unless the target says so.
    virtual bool
    iteration_private(const structured_control_flow::ScheduleType& sched, const types::StorageType& storage) const {
        return false;
    }

    /// The SIMD lane / subgroup width, used only to keep a subgroup's cooperative
    /// stores bank-conflict-free (32 on NVIDIA, 64 on CDNA, 1 where there is no
    /// SIMD cooperation). Replaces `gpu::gpu_warp_size` in the padding heuristic.
    virtual unsigned lane_width() const = 0;

    /// The banks of the memory realizing @p space, if it is banked (GPU shared memory). Drives
    /// the bank-conflict policy of buffers staged there; unbanked memory returns nullopt.
    virtual std::optional<BankModel> bank_model(Space space) const {
        return std::nullopt;
    }

    /// Whether staging buffers of @p storage can be multi-buffered so that a loop prefetches its
    /// next tile asynchronously while computing on the current one (SoftwarePipelining). Defaults
    /// to the on-chip shared tier of a scratchpad target.
    virtual bool supports_async_staging(const types::StorageType& storage) const {
        return has_scratchpad() && storage == storage_type(Space::Shared);
    }

    /// The narrowest per-lane async (CpAsync) transfer in bytes; narrower copies stay synchronous.
    virtual size_t min_async_bytes() const {
        return 4;
    }

    /// The most elements a staging buffer local to one of this target's loops may hold.
    virtual size_t max_tile_elements() const {
        return size_t{1} << 16;
    }

    /// The implementation selector this target stamps onto its tile codegen library
    /// nodes (cp.async / vector copy / pipeline commit+wait) so the owning target's
    /// dispatcher is chosen at codegen. CUDA returns `"CUDA"`, ROCm `"ROCM"`; a
    /// target without these nodes returns @ref data_flow::ImplementationType_NONE.
    /// This is the seam the pipelining/vectorization transformations reach through
    /// instead of hard-coding a backend.
    virtual data_flow::ImplementationType implementation_type() const = 0;
};

} // namespace tiles
} // namespace sdfg
