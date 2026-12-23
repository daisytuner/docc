#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/structured_sdfg.h>

#include <sdfg/scheduling/sdfg/sdfg_schedule.h>
#include "docc/target/axelera/analysis/mvm.h"

namespace docc::target::axelera::analysis {

using namespace sdfg;
using sdfg::scheduling::SDFGSchedule;

/// One subgraph of the plan's partition: statements that run together on a grid of AI cores.
struct PlannedProgram {
    /// The arrays its statements write that other programs, or the caller, read.
    std::set<std::string> outputs;
    /// The transients only its statements access, which stay in the cores' L1.
    std::set<std::string> intermediates;
    /// The cores each iteration variable splits over; variables not split are left out.
    std::map<std::string, int64_t> splits;
    /// Bytes all its cores move between their L1 and DDR or L2.
    int64_t bytes = 0;
};

/// The plan in the form the module declares it (`_docc_plan`): the schedule's subgraphs as programs at the level of
/// the cores' L1s, and the grid of cores over each matrix they write (see core_plan).
struct CorePlan {
    /// The AI cores planned for.
    int64_t cores = 1;
    /// The programs, in program order.
    std::vector<PlannedProgram> programs;
    /// Bytes all cores move between their L1 and DDR or L2 over all programs: the traffic the emitted module must
    /// match, its DMA traffic from and to DDR and L2 (see instrumentation::dma_traffic).
    int64_t bytes = 0;
    /// The grid of cores over the rows and columns of each matrix a subgraph writes, by its container: each core
    /// writes one block. Matrices a subgraph splits over no core, or writes on several cores alike, have none.
    std::unordered_map<std::string, MvmGrid> grids;
    /// The I/O lower bounds on the bytes any schedule of the planned program moves, per level of the schedule with all
    /// memory from it inwards as fast memory (see SDFGSchedule::bounds): with L2, at DDR and then at the cores' L1s.
    std::vector<int64_t> bounds;

    /// The plan as JSON: `{"cores": 8, "bytes": ..., "bounds": [...], "programs": [{"outputs": [...], "intermediates":
    /// [...], "splits": {...}, "bytes": ...}, ...], "grids": {"c": [2, 4], ...}}`.
    std::string to_json() const;
    static CorePlan from_json(const std::string& json);
};


/// @p schedule as the module declares it: per subgraph its program at the level of the cores' L1s, and the grid of
/// cores over each matrix that a subgraph splits over all of its cores.
CorePlan core_plan(const SDFGSchedule& schedule);

/// The plan of the schedule @ref record_schedule recorded, if it plans the cores.
std::optional<CorePlan> recorded_plan(const StructuredSDFG& sdfg);

/// Whether a subgraph of the recorded schedule outputs @p container.
bool planned_output(const StructuredSDFG& sdfg, const std::string& container);

/// The grid of cores the recorded schedule distributes the matrix @p container over (see core_plan).
std::optional<MvmGrid> planned_grid(const StructuredSDFG& sdfg, const std::string& container);

/// The tile of the container @p container in the cores' L1s that the recorded schedule plans, rows first (see
/// SDFGSchedule::tile).
std::optional<std::vector<int64_t>> planned_tile(const StructuredSDFG& sdfg, const std::string& container);

/// The cores the recorded schedule splits each dimension of the container @p container over (see
/// SDFGSchedule::split).
std::optional<std::vector<int64_t>> planned_split(const StructuredSDFG& sdfg, const std::string& container);

/// Records @p container as an alias of @p original, so that it takes the grid and the tiles planned for @p original,
/// if the schedule plans either for @p original and neither for @p container: for a value a step hands on to the rest
/// of the step it is split from (see transformations::split_streams), so that both parts split the same elements over
/// the cores alike.
void plan_alias(StructuredSDFG& sdfg, const std::string& container, const std::string& original);

/// The intermediates the recorded schedule places in L1 (see SDFGSchedule::placement), valid until a schedule is
/// recorded again.
const std::set<std::string>& planned_intermediates(const StructuredSDFG& sdfg);

/// Places @p container, which takes over from the planned intermediate @p original, in L1 too.
void plan_like(StructuredSDFG& sdfg, const std::string& container, const std::string& original);

/// Places @p container, a value handed on in computing @p computed, in L1 if the schedule keeps @p computed there: if
/// @p computed is a planned intermediate or a planned program's output.
void plan_within(StructuredSDFG& sdfg, const std::string& container, const std::string& computed);


} // namespace docc::target::axelera::analysis
