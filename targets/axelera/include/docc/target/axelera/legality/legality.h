#pragma once

#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <sdfg/analysis/analysis.h>
#include <sdfg/data_flow/memlet.h>
#include <sdfg/structured_control_flow/for.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/structured_sdfg.h>
#include <sdfg/symbolic/symbolic.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <sdfg/types/scalar.h>

namespace docc::target::axelera::legality {

using namespace sdfg;

/// The iterations of a datapath loop: @ref rows rows of @ref lanes iterations each.
struct LaneSpace {
    int64_t rows = 1;
    int64_t lanes = 0;
    /// The containers the loop writes and the first element it writes of each, if that is a constant.
    std::vector<std::pair<std::string, std::optional<int64_t>>> writes = {};
    /// The containers whose accesses are not PWORD-aligned but which the loop reads and writes through tiles staged
    /// in rows of whole PWORDs that start them at a PWORD (see TileTarget::padding).
    std::set<std::string> realigned = {};
    /// Whether every container it streams has rows of whole PWORDs past the lanes it accesses, which the datapath may
    /// stream whole: such a tile, or a buffer in L1 whose rows are so.
    bool whole_rows = true;
};

/**
 * Why the iterations of the outermost @p depth loops of @p loop may not run in any order, checked on its SCoP: it must
 * be a static control part accessing exactly known elements, and no iteration may access an element another writes,
 * except scalars the body writes (registers or a reduction's accumulator). This is the semantic legality every
 * schedule of independent iterations needs, however it then moves data; lane_obstacle and reduction_nest_obstacle
 * check it as well.
 * @return empty if they may
 */
std::string independence_obstacle(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& loop,
    size_t depth
);

/**
 * Why the iterations of @p loop cannot be the lanes of a datapath, checked on its SCoP. With @p depth 1, @p loop is
 * the innermost loop; with @p depth 2, it walks rows and its body is the innermost loop. The iterations must form a
 * box counting from zero in unit steps, be independent except through scalars they write (registers or a
 * reduction's accumulator), and access arrays at consecutive elements along the innermost loop, every row starting
 * at a PWORD boundary. A local array may also be read at one element for all lanes, as reductions per row store it.
 * @return empty if they can, with their shape in @p space
 */
std::string lane_obstacle(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& loop,
    size_t depth,
    LaneSpace& space,
    const std::set<std::string>& staged = {}
);

/// How a map around a reduction runs on datapaths: per row, the reduction runs along the lanes and reduces them into
/// one result per row; per column, the map runs along the lanes and the reduction folds rows into them.
enum class ReductionNest { Row, Column };

/**
 * Why @p map, around a reduction (see nested_reduction), cannot run as datapaths storing one result per iteration of
 * @p map, checked on its SCoP. Its iterations must form a box counting from zero in unit steps, be independent
 * except through the accumulator, and stream arrays at consecutive elements along the reduction (per row) or along
 * the map (per column), every row starting at a PWORD boundary.
 * @return empty if it can, with its shape in @p nest and @p space: as many rows as the map runs (per row) or as the
 * reduction folds (per column)
 */
std::string reduction_nest_obstacle(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Map& map,
    ReductionNest& nest,
    LaneSpace& space,
    const std::set<std::string>& staged = {}
);

/// Whether one iteration of the outermost @p depth loops of @p map may access an array element another writes, as its
/// SCoP shows; true if it has no SCoP.
bool shares_arrays_across_iterations(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Map& map,
    size_t depth = 1
);

/**
 * The first access in @p node at an element that a scalar the program computes selects (a loaded index, `x[idx[i]]`),
 * as "container[subset]"; empty if none. Such a scalar is a parameter of the SCoP of any region that does not write it,
 * so such accesses may be legal; but a datapath addresses its operands at offsets fixed when it is compiled, so only
 * the AI cores' RISC-V reads them, in the scalar loads and block copies the normal form stages them into.
 */
std::string data_selected_access(const StructuredSDFG& sdfg, structured_control_flow::ControlFlowNode& node);

/// The iterations of a sequential loop: @ref offset + @ref scale times the integer scalar @ref parameter, or just
/// @ref offset without one. The parameter is an argument, or, if @ref loaded, a transient the program loads from an
/// array element before the loop (which the code generator checks), as a count computed on the device.
struct TripCount {
    int64_t offset = 0;
    int64_t scale = 0;
    /// The count is (offset + scale * parameter) / divisor, rounded down, as a loop of a constant stride over it runs.
    int64_t divisor = 1;
    /// A loop in the body of the replayed loop counting @p outer, whose stride is @p cap, runs at most @p cap times: it
    /// counts the rest, from the outer loop's current iteration on, of the count above, as the last band of a time
    /// loop in bands of @p cap steps does. 0 if it counts all.
    int64_t cap = 0;
    std::string outer;
    std::string parameter;
    bool loaded = false;
};

/// A loop that runs min(cap, total - the counter of an enclosing loop of stride cap) times (see TripCount::cap).
struct Clamp {
    int64_t cap;
    std::string outer;
    /// Its count in the enclosing loop's first iteration, without the cap.
    sdfg::symbolic::Expression total;
};

/// The clamp of @p loop's count, if it is one.
std::optional<Clamp> clamped(structured_control_flow::For& loop);

/**
 * Why @p loop cannot run in order on the AI cores by replaying its body, emitted once. Its iterations run one after
 * another, so they may depend on each other; but every iteration must be the same tasks, and the body runs at least
 * once. So its counter must step from a constant start by a constant stride, its body must not use the counter, and
 * its trip count must be a constant of at least one or affine, with a positive factor, in one integer scalar argument
 * or transient (which must be at least one at run time; see TripCount). The counter may only select the elements the
 * body's scalar loads and block copies read, which the AI cores' RISC-V reads at each iteration's counter. Whether the
 * body's steps can run on Axelera is checked step by step, as at the top level.
 * @return empty if it can, with its trip count in @p trips
 */
std::string sequential_loop_obstacle(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::For& loop,
    TripCount& trips
);

/// The rows a tile copy in a replayed loop moves, the cores' RISC-V copying them (see ScheduleType_AxeleraReplay).
struct ReplayedRows {
    int64_t rows = 1;
    int64_t width = 0;
    int64_t global_stride = 0;
    int64_t local_stride = 0;
};

/// The rows @p plan moves, from or to its source, the global side, with @p bindings for symbols: rows of a matrix or
/// a vector, contiguous on both sides, of extents and strides known when the program is scheduled; none otherwise.
std::optional<ReplayedRows> replayed_rows(
    const sdfg::tiles::TiledCopy& plan, const sdfg::symbolic::ExpressionMapping& bindings = {}
);

} // namespace docc::target::axelera::legality
