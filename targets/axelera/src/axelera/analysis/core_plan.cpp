#include "docc/target/axelera/analysis/core_plan.h"

#include <algorithm>
#include <map>
#include <optional>
#include <string>

#include "docc/target/axelera/analysis/mvm.h"
#include "docc/target/axelera/options.h"

namespace docc::target::axelera::analysis {

std::string CorePlan::to_json() const {
    nlohmann::json j;
    j["cores"] = cores;
    j["bytes"] = bytes;
    j["bounds"] = bounds;
    j["programs"] = nlohmann::json::array();
    for (auto& program : programs) {
        j["programs"].push_back({
            {"outputs", program.outputs},
            {"intermediates", program.intermediates},
            {"splits", program.splits},
            {"bytes", program.bytes},
        });
    }
    j["grids"] = nlohmann::json::object();
    for (auto& [name, grid] : grids) {
        j["grids"][name] = {grid.row_cores, grid.column_cores};
    }
    return j.dump();
}

CorePlan CorePlan::from_json(const std::string& json) {
    auto j = nlohmann::json::parse(json);
    CorePlan plan;
    plan.cores = j.at("cores").get<int64_t>();
    plan.bytes = j.at("bytes").get<int64_t>();
    if (j.contains("bounds")) {
        plan.bounds = j.at("bounds").get<std::vector<int64_t>>();
    }
    for (auto& program : j.at("programs")) {
        plan.programs.push_back({
            program.at("outputs").get<std::set<std::string>>(),
            program.at("intermediates").get<std::set<std::string>>(),
            program.at("splits").get<std::map<std::string, int64_t>>(),
            program.at("bytes").get<int64_t>(),
        });
    }
    for (auto& [name, grid] : j.at("grids").items()) {
        plan.grids[name] = MvmGrid{grid.at(0).get<int64_t>(), grid.at(1).get<int64_t>(), false};
    }
    return plan;
}


CorePlan core_plan(const SDFGSchedule& schedule) {
    CorePlan plan;
    plan.bytes = schedule.bytes;
    plan.bounds = schedule.bounds;
    auto level = schedule.distributed();
    if (!level) {
        return plan;
    }
    plan.cores = schedule.levels.at(*level).processors;
    for (auto& subgraph : schedule.subgraphs) {
        auto* part = subgraph.at(*level);
        PlannedProgram program{subgraph.outputs};
        if (part) {
            program.intermediates = part->resident;
            program.splits = part->properties.value("variables", std::map<std::string, int64_t>{});
            program.bytes = part->bytes;
        }
        int64_t processors = 1;
        for (auto& [variable, split] : program.splits) {
            processors *= split;
        }
        plan.programs.push_back(std::move(program));
        if (!part) {
            continue;
        }
        // A matrix has a grid if the subgraph splits it over all of the subgraph's cores.
        for (auto& [name, splits] : part->splits) {
            if (splits.size() == 2 && processors > 1 && splits[0] * splits[1] == processors) {
                plan.grids.try_emplace(name, MvmGrid{splits[0], splits[1], false});
            }
        }
    }
    for (auto& [alias, original] : schedule.aliases) {
        auto source = original;
        for (size_t hops = 0; hops < schedule.aliases.size() && schedule.aliases.contains(source); ++hops) {
            source = schedule.aliases.at(source);
        }
        if (auto grid = plan.grids.find(source); grid != plan.grids.end()) {
            plan.grids.try_emplace(alias, grid->second);
        }
    }
    return plan;
}

namespace {

/// The plan of the recorded schedule, made once per recorded text: staging asks for the grid of every matrix it
/// stages.
const CorePlan* parsed_plan(const StructuredSDFG& sdfg) {
    auto* recorded = sdfg.metadata_if_exists(sdfg::scheduling::SCHEDULE_METADATA);
    auto* schedule = sdfg::scheduling::recorded_schedule(sdfg);
    if (!recorded || !schedule || schedule->levels.empty()) {
        return nullptr;
    }
    thread_local std::string text;
    thread_local std::optional<CorePlan> plan;
    if (!plan || text != *recorded) {
        plan = core_plan(*schedule);
        text = *recorded;
    }
    return &*plan;
}

} // namespace

std::optional<CorePlan> recorded_plan(const StructuredSDFG& sdfg) {
    auto* plan = parsed_plan(sdfg);
    if (!plan) {
        return std::nullopt;
    }
    return *plan;
}

bool planned_output(const StructuredSDFG& sdfg, const std::string& container) {
    auto* schedule = sdfg::scheduling::recorded_schedule(sdfg);
    return schedule && std::ranges::any_of(schedule->subgraphs, [&](auto& subgraph) {
               return subgraph.outputs.contains(container);
           });
}

std::optional<MvmGrid> planned_grid(const StructuredSDFG& sdfg, const std::string& container) {
    auto* plan = parsed_plan(sdfg);
    if (!plan) {
        return std::nullopt;
    }
    auto grid = plan->grids.find(container);
    if (grid == plan->grids.end()) {
        return std::nullopt;
    }
    return grid->second;
}

std::optional<std::vector<int64_t>> planned_tile(const StructuredSDFG& sdfg, const std::string& container) {
    auto* schedule = sdfg::scheduling::recorded_schedule(sdfg);
    auto level = schedule ? schedule->distributed() : std::nullopt;
    if (!level) {
        return std::nullopt;
    }
    return schedule->tile(container, *level);
}

std::optional<std::vector<int64_t>> planned_split(const StructuredSDFG& sdfg, const std::string& container) {
    auto* schedule = sdfg::scheduling::recorded_schedule(sdfg);
    auto level = schedule ? schedule->distributed() : std::nullopt;
    if (!level) {
        return std::nullopt;
    }
    return schedule->split(container, *level);
}

void plan_alias(StructuredSDFG& sdfg, const std::string& container, const std::string& original) {
    auto planned = [&](const std::string& name) {
        return planned_grid(sdfg, name) || planned_tile(sdfg, name);
    };
    if (!planned(original) || planned(container)) {
        return;
    }
    auto extended = *sdfg::scheduling::recorded_schedule(sdfg);
    extended.aliases[container] = original;
    sdfg::scheduling::record_schedule(sdfg, extended);
}

namespace {

/// The tier of the AI cores' L1s in the processor models (see Arch::processor).
constexpr char L1[] = "l1";

/// Records @p schedule, or a schedule of the placement alone if there is none, with @p container placed in L1.
void place(StructuredSDFG& sdfg, const SDFGSchedule* schedule, const std::string& container) {
    auto placed = schedule ? *schedule : SDFGSchedule{};
    placed.placement[container] = L1;
    sdfg::scheduling::record_schedule(sdfg, placed);
}

} // namespace

const std::set<std::string>& planned_intermediates(const StructuredSDFG& sdfg) {
    // Every split asks for them, and collecting them each time grows with the program.
    static const std::set<std::string> none;
    auto* recorded = sdfg.metadata_if_exists(sdfg::scheduling::SCHEDULE_METADATA);
    auto* schedule = sdfg::scheduling::recorded_schedule(sdfg);
    if (!recorded || !schedule) {
        return none;
    }
    thread_local std::string text;
    thread_local std::set<std::string> intermediates;
    if (text != *recorded) {
        intermediates.clear();
        for (auto& [container, tier] : schedule->placement) {
            if (tier == L1) {
                intermediates.insert(container);
            }
        }
        text = *recorded;
    }
    return intermediates;
}

void plan_like(StructuredSDFG& sdfg, const std::string& container, const std::string& original) {
    if (planned_intermediates(sdfg).contains(original)) {
        place(sdfg, sdfg::scheduling::recorded_schedule(sdfg), container);
    }
}

void plan_within(StructuredSDFG& sdfg, const std::string& container, const std::string& computed) {
    if (planned_intermediates(sdfg).contains(computed) || planned_output(sdfg, computed)) {
        place(sdfg, sdfg::scheduling::recorded_schedule(sdfg), container);
    }
}


} // namespace docc::target::axelera::analysis
