#pragma once

/**
 * @file sdfg_schedule.h
 * @brief A schedule of a whole SDFG over a hierarchy of fast memories and the processors that own them: which
 *        top-level steps run together as a subgraph, and per level of the hierarchy, how each subgraph distributes the
 *        containers it writes over the level's processors, how it tiles them, and what it keeps in the level's memory.
 *
 * The levels follow from the machine model: one per scratchpad tier, outermost first, each with the
 * concurrency tier whose units own a copy of it. Distributions and tiles are given per container dimension,
 * not per loop, so that they survive the rewrites that realize them: the subgraph computes what it writes where the
 * distribution places it (owner computes).
 *
 * A planning service makes it (see PlanningRequest), and RemoteSDFGScheduler realizes it with
 * docc's transformations. It is recorded as JSON in the SDFG's metadata, for the targets that read it later in their
 * pipeline, such as their loop schedulers and code generators. The JSON format is versioned (see SDFGSchedule::VERSION)
 * and described by opt/schema/sdfg_schedule.schema.json.
 */

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "sdfg/scheduling/machine_model/machine_model.h"
#include "sdfg/structured_sdfg.h"

namespace sdfg {
namespace scheduling {

/// A level of the hierarchy: a fast memory, and the processors that each own a copy of it.
struct ScheduleLevel {
    /// The machine model's scratchpad tier, e.g. "l1".
    std::string tier;
    /// The concurrency tier whose units each own a copy, e.g. "device"; empty if all processors share one.
    std::string owner;
    /// The units that own a copy: the product of the concurrency tiers' widths down to the owner; 1 if shared.
    int64_t processors = 1;
    /// Bytes of one copy.
    int64_t bytes = 0;
};

/// What a subgraph does at one level of the hierarchy.
struct SubgraphLevel {
    /// Index into SDFGSchedule::levels.
    size_t level = 0;
    /// Per container the subgraph writes, the processors of the level each of its dimensions splits over.
    std::map<std::string, std::vector<int64_t>> splits;
    /// Per container, the extent of the tile a processor works on at a time in each dimension, within the tile of the
    /// enclosing level.
    std::map<std::string, std::vector<int64_t>> tiles;
    /// The containers kept in the level's memory for the whole subgraph.
    std::set<std::string> resident;
    /// Loop-level instructions for realizing the subgraph: the keys RemoteSDFGScheduler reads are described in
    /// sdfg_schedule.schema.json; planners and targets may add their own.
    nlohmann::json properties = nlohmann::json::object();
    /// Bytes the level's processors move between their memory and the levels outside it.
    int64_t bytes = 0;
};

/// An operand of a contraction a machine's contraction unit runs: where the unit keeps it.
struct ContractionOperand {
    std::string container;
    /// The machine model's scratchpad tier, e.g. "l1" or "imc".
    std::string tier;
    /// Whether it stays in the tier while the unit streams the others through, as the MVM keeps its weights.
    bool stationary = false;

    bool operator==(const ContractionOperand&) const = default;
};

/// A contraction a subgraph runs on a contraction unit of the machine model (see performance::ContractionUnit).
struct Contraction {
    /// The unit's name, e.g. "mvm".
    std::string unit;
    /// Its operands, inputs in the unit's order, then the output.
    std::vector<ContractionOperand> operands;

    bool operator==(const Contraction&) const = default;
};

/// Top-level steps that run together, as one program.
struct Subgraph {
    /// Element ids of the SDFG's top-level nodes the subgraph runs.
    std::vector<size_t> nodes;
    /// The containers the subgraph writes that other subgraphs, or the caller, read.
    std::set<std::string> outputs;
    /// What the subgraph does at each level it uses.
    std::vector<SubgraphLevel> levels;
    /// The contractions it runs on contraction units, whole.
    std::vector<Contraction> contractions;

    /// The subgraph's part at level @p level, if it uses it.
    const SubgraphLevel* at(size_t level) const;
    SubgraphLevel* at(size_t level);
};

struct SDFGSchedule {
    /// The version of the JSON format this docc writes; from_json rejects newer ones.
    static constexpr int VERSION = 1;

    /// The planner that made it.
    std::string scheduler;
    /// The machine model's processor it is made for.
    std::string processor;
    /// The hierarchy, outermost first.
    std::vector<ScheduleLevel> levels;
    /// The subgraphs, in program order.
    std::vector<Subgraph> subgraphs;
    /// Per transient kept in a fast memory instead of main memory, the tier: one the steps that produce and consume it
    /// hand on there, within a subgraph or from one subgraph to the next. Schedulers may refine it once the steps are
    /// lowered as they run.
    std::map<std::string, std::string> placement;
    /// Per container that takes over from another, such as a value split off a step, the container whose
    /// distribution it shares.
    std::map<std::string, std::string> aliases;
    /// Bytes all processors move over all subgraphs.
    int64_t bytes = 0;
    /// Per level, a lower bound on the bytes any schedule of the planned program moves into and out of that level's
    /// memory and those within it, which are its fast memory, if the planner computes one; empty otherwise.
    std::vector<int64_t> bounds;

    /// The level work distributes over: the outermost that processors own copies of, else the outermost.
    std::optional<size_t> distributed() const;

    /// The distribution of @p container at level @p level: of the first subgraph that writes it, or of the container
    /// it is an alias of.
    std::optional<std::vector<int64_t>> split(const std::string& container, size_t level) const;

    /// The tile of @p container at level @p level: of the first subgraph that writes it, else of the first that
    /// accesses it, or of the container it is an alias of.
    std::optional<std::vector<int64_t>> tile(const std::string& container, size_t level) const;

    std::string to_json() const;
    static SDFGSchedule from_json(const std::string& json);
};

/// The levels of @p model's memory hierarchy, one per scratchpad tier not dedicated to a contraction unit, largest
/// first, each with the concurrency tier whose units own a copy of it and as many processors as the concurrency tiers
/// down to it fan out to.
std::vector<ScheduleLevel> levels_of(const machine_model::MachineModel& model);

/// The SDFG metadata the schedule is recorded in, as JSON.
inline constexpr const char* SCHEDULE_METADATA = "schedule";

/// Records @p schedule in the metadata of @p sdfg.
void record_schedule(StructuredSDFG& sdfg, const SDFGSchedule& schedule);

/// The schedule @ref record_schedule recorded in @p sdfg, if any; valid until a schedule is recorded again.
const SDFGSchedule* recorded_schedule(const StructuredSDFG& sdfg);

} // namespace scheduling
} // namespace sdfg
