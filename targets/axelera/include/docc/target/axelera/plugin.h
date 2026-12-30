#pragma once

/**
 * @file plugin.h
 * @brief The Axelera target's vocabulary: its storage types, the schedule types of AXELERA loops, the implementation
 *        types of the library nodes it runs itself, and its TileTarget for docc's tile transformations.
 */

#include <algorithm>
#include <optional>
#include <stdexcept>

#include <sdfg/data_flow/library_node.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <sdfg/tiles/tile_target.h>
#include <sdfg/types/type.h>

#include "docc/target/axelera/machine.h"

namespace docc::target::axelera {

using namespace sdfg;

/// AI-core-local memory: the only memory the IFDs and the ODR stream from and to.
inline types::StorageType StorageType_L1() {
    return types::StorageType("AX_L1");
}

/// Memory shared by all AI cores.
inline types::StorageType StorageType_L2() {
    return types::StorageType("AX_L2");
}

/// The in-memory-compute array of an AI core, holding the matmul weights resident.
inline types::StorageType StorageType_IMC() {
    return types::StorageType("AX_IMC");
}

inline data_flow::ImplementationType ImplementationType_Axelera{"AXELERA"};
/// A one-dimensional copy into a vector of results per row (a PWORD per element, every lane holding the element),
/// which the RISC-V spreads (see analysis::row_spread).
inline data_flow::ImplementationType ImplementationType_AxeleraRowSpread{"AXELERA_ROW_SPREAD"};

inline constexpr auto INPUT_PACKING = "axelera.input_packing";
inline constexpr auto ARGUMENT_SNAPSHOTS = "axelera.argument_snapshots";

/**
 * Hardware level an AXELERA loop maps to, outermost first: a Core loop distributes contiguous chunks over AI
 * cores, a Row loop walks the rows of a two-dimensional datapath, a Stream loop streams PWORD blocks through one
 * datapath, and a Lane loop covers the lanes of one PWORD.
 */
enum class Level { Core, Row, Stream, Lane };

inline std::string to_string(Level level) {
    switch (level) {
        case Level::Core:
            return "core";
        case Level::Row:
            return "row";
        case Level::Stream:
            return "stream";
        case Level::Lane:
            return "lane";
    }
    throw std::invalid_argument("Invalid Axelera level");
}

class ScheduleType_Axelera {
public:
    static const std::string value() {
        return "AXELERA";
    }

    /// @param cores AI cores a Core loop is split across; ignored for the other levels.
    static structured_control_flow::ScheduleType create(Level level, int64_t cores = 1) {
        structured_control_flow::ScheduleType
            schedule(value(), structured_control_flow::ScheduleTypeCategory::Offloader);
        schedule.set_property("level", to_string(level));
        if (level == Level::Core) {
            schedule.set_property("num_cores", std::to_string(cores));
        }
        return schedule;
    }

    static bool is(const structured_control_flow::ScheduleType& schedule, Level level) {
        if (schedule.value() != value()) {
            return false;
        }
        auto it = schedule.properties().find("level");
        return it != schedule.properties().end() && it->second == to_string(level);
    }

    static int64_t num_cores(const structured_control_flow::ScheduleType& schedule) {
        return std::stoll(schedule.properties().at("num_cores"));
    }

    /// A Stream loop over @p pwords whose last PWORD holds only @p valid_lanes lanes: its lane loop runs padded to
    /// whole PWORDs, and the lanes past @p valid_lanes compute values nothing reads (see
    /// transformations::AxeleraTransform).
    static structured_control_flow::ScheduleType create_partial_stream(int64_t valid_lanes) {
        auto schedule = create(Level::Stream);
        schedule.set_property("valid_lanes", std::to_string(valid_lanes));
        return schedule;
    }

    /// The lanes a Stream loop computes, if its last PWORD is partial.
    static std::optional<int64_t> valid_lanes(const structured_control_flow::ScheduleType& schedule) {
        auto it = schedule.properties().find("valid_lanes");
        if (it == schedule.properties().end()) {
            return std::nullopt;
        }
        return std::stoll(it->second);
    }
};

/**
 * A sequential loop inside a program whose body the AI cores' RISC-V replays: the body is emitted once, between markers
 * of the loop (see codegen::LOOP_SOURCE), and each core runs it as often as the loop iterates. Its iterations differ
 * only in the offsets of the tiles their copies move between DDR or L2 and L1, which the cores' RISC-V issues at the
 * offsets of the current trips (see scheduling::LoopScheduler::schedule_replays).
 */
class ScheduleType_AxeleraReplay {
public:
    static const std::string value() {
        return "AXELERA_REPLAY";
    }

    static structured_control_flow::ScheduleType create() {
        return structured_control_flow::ScheduleType(value(), structured_control_flow::ScheduleTypeCategory::None);
    }

    static bool is(const structured_control_flow::ScheduleType& schedule) {
        return schedule.value() == value();
    }
};

/// Whether @p node is a loop scheduled for Axelera at @p level.
inline bool is_level(const structured_control_flow::ControlFlowNode& node, Level level) {
    auto loop = dynamic_cast<const structured_control_flow::StructuredLoop*>(&node);
    return loop && ScheduleType_Axelera::is(loop->schedule_type(), level);
}

/**
 * Makes AXELERA loops legible to the tile algebra. An AI core runs its region alone, so no AXELERA loop cooperates
 * on a tile: every tile staged inside a core is core-private and lives in its L1.
 */
class TileTarget : public sdfg::tiles::TileTarget {
public:
    std::optional<sdfg::tiles::AxisSchedule> classify(const structured_control_flow::ScheduleType&) const override {
        return std::nullopt;
    }

    sdfg::tiles::Space space(sdfg::tiles::Level level) const override {
        switch (level) {
            case sdfg::tiles::Level::Device:
                return sdfg::tiles::Space::Global;
            case sdfg::tiles::Level::Group:
                return sdfg::tiles::Space::Shared;
            default:
                return sdfg::tiles::Space::Register;
        }
    }

    bool supports_cooperative_staging(const structured_control_flow::ScheduleType&) const override {
        return false;
    }

    types::StorageType storage_type(sdfg::tiles::Space space) const override {
        switch (space) {
            case sdfg::tiles::Space::Register:
                return StorageType_L1();
            case sdfg::tiles::Space::Shared:
                return StorageType_L2();
            default:
                return types::StorageType::CPU_Heap();
        }
    }

    /// The memories of the processor models' scratchpad tiers: the AI core's L1 and IMC, and the shared L2.
    std::optional<types::StorageType> tier_storage(const std::string& tier) const override {
        if (tier == "l1") {
            return StorageType_L1();
        }
        if (tier == "l2") {
            return StorageType_L2();
        }
        if (tier == "imc") {
            return StorageType_IMC();
        }
        return std::nullopt;
    }

    /**
     * A tile whose writes start inside a PWORD keeps rows of whole PWORDs in L1 that start them at a PWORD's first
     * lane, so that they store whole PWORDs; so does a tile its loop reads at neighboring elements, as a
     * neighborhood's halo schedule does, which reads and computes in whole 64x64 tiles from within: its rows and
     * columns hold a PWORD past their extents rounded up to whole ones. A tile whose @p origin starts inside a PWORD of
     * its container, which its copies realign, keeps rows of whole PWORDs too. A neighborhood's tile whose rows are
     * whole PWORDs but not whole tiles of rows only rounds its rows up. Other tiles whose rows span more than one
     * PWORD and end in a partial one pad them to whole PWORDs, which datapaths stream whole.
     */
    Padding padding(
        const types::StorageType& storage,
        const std::vector<int64_t>& extents,
        const std::vector<sdfg::symbolic::Expression>& origin,
        const std::optional<std::vector<int64_t>>& first_write,
        bool neighbors
    ) const override {
        auto lanes = static_cast<int64_t>(PWORD_LANES);
        if (storage != StorageType_L1() || extents.empty()) {
            return {};
        }
        auto n = extents.size();
        auto whole = [&](int64_t elements) {
            return (elements + lanes - 1) / lanes * lanes;
        };
        // The lane of its container's PWORDs the tile starts at, unless it differs from block to block.
        std::optional<int64_t> phase;
        if (origin.size() == n) {
            phase = 0;
            for (auto& term : sdfg::symbolic::summands(sdfg::symbolic::expand(origin.back()))) {
                if (auto value = sdfg::symbolic::constant(term)) {
                    *phase += *value;
                } else if (sdfg::symbolic::integer_coefficient(term) % lanes != 0) {
                    phase.reset();
                    break;
                }
            }
        }
        bool misaligned = phase && ((*phase % lanes) + lanes) % lanes != 0;
        int64_t before = first_write ? (lanes - (*first_write)[n - 1] % lanes) % lanes : 0;
        bool partial = extents[n - 1] % lanes != 0;
        // Rows of more than one PWORD that end in a partial one stream whole: the tile pads them to whole PWORDs.
        // Vectors and rows within one PWORD keep their elements, a partial PWORD stored at their end.
        if (before == 0 && partial && !neighbors && !misaligned && n >= 2 && extents[n - 1] > lanes) {
            Padding rows{std::vector<int64_t>(n, 0), std::vector<int64_t>(n, 0)};
            rows.after[n - 1] = whole(extents[n - 1]) - extents[n - 1];
            return rows;
        }
        // The halo schedule reads whole tiles of 64 rows: a neighborhood's tile of fewer rows takes the rest as
        // padding, its rows as they are if they are whole PWORDs.
        if (before == 0 && !partial && neighbors && n >= 2 && extents[n - 2] % lanes != 0) {
            Padding rows{std::vector<int64_t>(n, 0), std::vector<int64_t>(n, 0)};
            rows.after[n - 2] = whole(extents[n - 2]) - extents[n - 2];
            return rows;
        }
        if (before == 0 && !((neighbors || misaligned) && partial)) {
            return {};
        }
        Padding padding{std::vector<int64_t>(n, 0), std::vector<int64_t>(n, 0)};
        padding.before[n - 1] = before;
        padding.after[n - 1] = whole(before + extents[n - 1]) + lanes - before - extents[n - 1];
        if (n >= 2) {
            padding.after[n - 2] = whole(extents[n - 2]) + lanes - extents[n - 2];
        }
        return padding;
    }

    unsigned lane_width() const override {
        return 1;
    }

    data_flow::ImplementationType implementation_type() const override {
        return ImplementationType_Axelera;
    }

    /// Each AI core has its own L1 and IMC array, which keep their contents across the programs the core runs: core
    /// i runs iteration i of every core-level map, which runs one iteration per core (see codegen core_chunks).
    bool iteration_private(
        const structured_control_flow::ScheduleType& sched, const types::StorageType& storage
    ) const override {
        return ScheduleType_Axelera::is(sched, Level::Core) &&
               (storage == StorageType_L1() || storage == StorageType_IMC());
    }

    /// The core's DMA fills L1 tiles while its datapaths run, so L1 staging buffers can be multi-buffered.
    bool supports_async_staging(const types::StorageType& storage) const override {
        return storage == StorageType_L1();
    }

    /// A tile in L1 may take all of it, as int8. The target is registered once for every generation; each stages its
    /// tiles within its own L1 budgets (see Arch::staging_budget), so this bounds them by the largest L1.
    size_t max_tile_elements() const override {
        int64_t largest = 0;
        for (auto* arch : arches()) {
            largest = std::max(largest, arch->l1_bytes());
        }
        return static_cast<size_t>(largest);
    }
};

} // namespace docc::target::axelera
