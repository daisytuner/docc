#include "sdfg/scheduling/sdfg/sdfg_schedule.h"

#include <algorithm>
#include <functional>
#include <stdexcept>

namespace sdfg {
namespace scheduling {

const SubgraphLevel* Subgraph::at(size_t level) const {
    auto found = std::ranges::find(levels, level, &SubgraphLevel::level);
    return found == levels.end() ? nullptr : &*found;
}

SubgraphLevel* Subgraph::at(size_t level) {
    auto found = std::ranges::find(levels, level, &SubgraphLevel::level);
    return found == levels.end() ? nullptr : &*found;
}

std::optional<size_t> SDFGSchedule::distributed() const {
    for (size_t i = 0; i < levels.size(); ++i) {
        if (!levels[i].owner.empty()) {
            return i;
        }
    }
    return levels.empty() ? std::nullopt : std::optional<size_t>(0);
}

std::optional<std::vector<int64_t>> SDFGSchedule::split(const std::string& container, size_t level) const {
    for (auto& subgraph : subgraphs) {
        if (auto* part = subgraph.at(level)) {
            if (auto found = part->splits.find(container); found != part->splits.end()) {
                return found->second;
            }
        }
    }
    if (auto alias = aliases.find(container); alias != aliases.end() && alias->second != container) {
        return split(alias->second, level);
    }
    return std::nullopt;
}

std::optional<std::vector<int64_t>> SDFGSchedule::tile(const std::string& container, size_t level) const {
    const std::vector<int64_t>* accessed = nullptr;
    for (auto& subgraph : subgraphs) {
        auto* part = subgraph.at(level);
        if (!part || !part->tiles.contains(container)) {
            continue;
        }
        if (part->splits.contains(container)) {
            return part->tiles.at(container);
        }
        if (!accessed) {
            accessed = &part->tiles.at(container);
        }
    }
    if (accessed) {
        return *accessed;
    }
    if (auto alias = aliases.find(container); alias != aliases.end() && alias->second != container) {
        return tile(alias->second, level);
    }
    return std::nullopt;
}

std::string SDFGSchedule::to_json() const {
    nlohmann::json j;
    j["version"] = VERSION;
    j["scheduler"] = scheduler;
    j["processor"] = processor;
    j["bytes"] = bytes;
    j["bounds"] = bounds;
    j["levels"] = nlohmann::json::array();
    for (auto& level : levels) {
        j["levels"].push_back(
            {{"tier", level.tier}, {"owner", level.owner}, {"processors", level.processors}, {"bytes", level.bytes}}
        );
    }
    j["subgraphs"] = nlohmann::json::array();
    for (auto& subgraph : subgraphs) {
        nlohmann::json parts = nlohmann::json::array();
        for (auto& part : subgraph.levels) {
            parts.push_back({
                {"level", part.level},
                {"splits", part.splits},
                {"tiles", part.tiles},
                {"resident", part.resident},
                {"properties", part.properties},
                {"bytes", part.bytes},
            });
        }
        nlohmann::json contractions = nlohmann::json::array();
        for (auto& contraction : subgraph.contractions) {
            nlohmann::json operands = nlohmann::json::array();
            for (auto& operand : contraction.operands) {
                operands.push_back(
                    {{"container", operand.container}, {"tier", operand.tier}, {"stationary", operand.stationary}}
                );
            }
            contractions.push_back({{"unit", contraction.unit}, {"operands", operands}});
        }
        j["subgraphs"].push_back(
            {{"nodes", subgraph.nodes}, {"outputs", subgraph.outputs}, {"levels", parts}, {"contractions", contractions}}
        );
    }
    j["placement"] = placement;
    j["aliases"] = aliases;
    return j.dump();
}

SDFGSchedule SDFGSchedule::from_json(const std::string& json) {
    auto j = nlohmann::json::parse(json);
    // Plans without a version predate versioning and are version 1.
    if (auto version = j.value("version", 1); version > VERSION) {
        throw std::invalid_argument(
            "SDFGSchedule: plan format version " + std::to_string(version) + " is newer than this docc's " +
            std::to_string(VERSION)
        );
    }
    SDFGSchedule schedule;
    schedule.scheduler = j.at("scheduler").get<std::string>();
    schedule.processor = j.at("processor").get<std::string>();
    schedule.bytes = j.at("bytes").get<int64_t>();
    if (j.contains("bounds")) {
        schedule.bounds = j.at("bounds").get<std::vector<int64_t>>();
    }
    for (auto& level : j.at("levels")) {
        schedule.levels.push_back({
            level.at("tier").get<std::string>(),
            level.at("owner").get<std::string>(),
            level.at("processors").get<int64_t>(),
            level.at("bytes").get<int64_t>(),
        });
    }
    for (auto& subgraph : j.at("subgraphs")) {
        Subgraph parsed;
        parsed.nodes = subgraph.at("nodes").get<std::vector<size_t>>();
        parsed.outputs = subgraph.at("outputs").get<std::set<std::string>>();
        for (auto& part : subgraph.at("levels")) {
            parsed.levels.push_back({
                part.at("level").get<size_t>(),
                part.at("splits").get<std::map<std::string, std::vector<int64_t>>>(),
                part.at("tiles").get<std::map<std::string, std::vector<int64_t>>>(),
                part.at("resident").get<std::set<std::string>>(),
                part.value("properties", nlohmann::json::object()),
                part.at("bytes").get<int64_t>(),
            });
        }
        for (auto& contraction : subgraph.value("contractions", nlohmann::json::array())) {
            Contraction parsed_contraction{contraction.at("unit").get<std::string>(), {}};
            for (auto& operand : contraction.at("operands")) {
                parsed_contraction.operands.push_back({
                    operand.at("container").get<std::string>(),
                    operand.at("tier").get<std::string>(),
                    operand.value("stationary", false),
                });
            }
            parsed.contractions.push_back(std::move(parsed_contraction));
        }
        schedule.subgraphs.push_back(std::move(parsed));
    }
    schedule.placement = j.at("placement").get<std::map<std::string, std::string>>();
    schedule.aliases = j.at("aliases").get<std::map<std::string, std::string>>();
    return schedule;
}

std::vector<ScheduleLevel> levels_of(const machine_model::MachineModel& model) {
    std::vector<ScheduleLevel> levels;
    for (auto* memory : model.scratchpads()) {
        auto& tier = *memory;
        // A unit's dedicated tier holds only its operands, not the tiles of any statement.
        if (!tier.dedicated.empty()) {
            continue;
        }
        ScheduleLevel level{tier.name, tier.owner, 1, static_cast<std::int64_t>(tier.size_bytes)};
        if (!tier.owner.empty()) {
            for (auto& concurrency : model.concurrency) {
                level.processors *= static_cast<std::int64_t>(concurrency.width);
                if (concurrency.name == tier.owner) {
                    break;
                }
            }
        }
        levels.push_back(std::move(level));
    }
    std::ranges::stable_sort(levels, std::greater<>(), &ScheduleLevel::bytes);
    return levels;
}

void record_schedule(StructuredSDFG& sdfg, const SDFGSchedule& schedule) {
    sdfg.add_metadata(SCHEDULE_METADATA, schedule.to_json());
}

const SDFGSchedule* recorded_schedule(const StructuredSDFG& sdfg) {
    // Parsed once per recorded text: staging asks for the distribution of every matrix it stages, and parsing the whole
    // schedule each time grows with the program.
    auto* recorded = sdfg.metadata_if_exists(SCHEDULE_METADATA);
    if (!recorded) {
        return nullptr;
    }
    thread_local std::string text;
    thread_local std::optional<SDFGSchedule> schedule;
    if (!schedule || text != *recorded) {
        schedule = SDFGSchedule::from_json(*recorded);
        text = *recorded;
    }
    return &*schedule;
}

} // namespace scheduling
} // namespace sdfg
