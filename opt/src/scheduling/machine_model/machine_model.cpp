#include "sdfg/scheduling/machine_model/machine_model.h"

#include <algorithm>
#include <stdexcept>

namespace sdfg {
namespace scheduling {
namespace machine_model {

using json = nlohmann::json;

std::vector<const Memory*> MachineModel::scratchpads() const {
    std::vector<const Memory*> result;
    for (const auto& memory : this->memories) {
        if (memory.scratchpad) {
            result.push_back(&memory);
        }
    }
    return result;
}

const Memory* MachineModel::scratchpad(const std::string& name) const {
    for (const auto& memory : this->memories) {
        if (memory.scratchpad && memory.name == name) {
            return &memory;
        }
    }
    return nullptr;
}

const ConcurrencyTier* MachineModel::concurrency_tier(const std::string& name) const {
    for (const auto& tier : this->concurrency) {
        if (tier.name == name) {
            return &tier;
        }
    }
    return nullptr;
}

size_t MachineModel::width(const std::string& name) const {
    auto* tier = this->concurrency_tier(name);
    return tier ? tier->width : 1;
}

size_t MachineModel::simd_lanes() const {
    return this->width("simd");
}

size_t MachineModel::simd_alignment() const {
    auto* tier = this->concurrency_tier("simd");
    return tier && tier->aligned ? tier->width : 1;
}

const ContractionUnit* MachineModel::contraction_unit(const std::string& name) const {
    for (const auto& unit : this->contraction_units) {
        if (unit.name == name) {
            return &unit;
        }
    }
    return nullptr;
}

void MachineModel::validate() const {
    for (const auto& memory : this->memories) {
        if (!memory.owner.empty() && this->concurrency_tier(memory.owner) == nullptr) {
            throw std::runtime_error(
                "Machine model '" + this->name + "': memory '" + memory.name +
                "' is owned by the unknown concurrency tier '" + memory.owner + "'"
            );
        }
        if (!memory.dedicated.empty() && this->contraction_unit(memory.dedicated) == nullptr) {
            throw std::runtime_error(
                "Machine model '" + this->name + "': memory '" + memory.name +
                "' is dedicated to the unknown contraction unit '" + memory.dedicated + "'"
            );
        }
    }
    for (const auto& unit : this->contraction_units) {
        auto fail = [&](const std::string& what) {
            throw std::runtime_error("Machine model '" + this->name + "': contraction unit '" + unit.name + "' " + what);
        };
        if (unit.owner.empty() || this->concurrency_tier(unit.owner) == nullptr) {
            fail("is owned by the unknown concurrency tier '" + unit.owner + "'");
        }
        auto inputs = unit.inputs();
        auto output = unit.output();
        std::string indices;
        for (auto& input : inputs) {
            indices += input;
        }
        bool letters = unit.einsum.find("->") != std::string::npos && !inputs.empty() &&
                       std::ranges::all_of(indices + output, [](char c) {
                           return c >= 'a' && c <= 'z';
                       });
        if (!letters || !std::ranges::all_of(output, [&](char c) {
                return indices.find(c) != std::string::npos;
            })) {
            fail("has the einsum '" + unit.einsum + "', not inputs of lowercase letters -> an output of theirs");
        }
        if (unit.precisions.empty() || unit.shapes.empty()) {
            fail("declares no precisions or no shapes");
        }
        for (const auto& shape : unit.shapes) {
            for (const auto& [index, extent] : shape) {
                if (indices.find(index) == std::string::npos || extent == 0) {
                    fail("shapes '" + std::string(1, index) + "', no index of '" + unit.einsum + "', or to 0");
                }
            }
        }
        if (unit.operands.size() != inputs.size() + 1) {
            fail("places " + std::to_string(unit.operands.size()) + " operands of '" + unit.einsum + "'");
        }
        for (const auto& operand : unit.operands) {
            auto* memory = this->scratchpad(operand.tier);
            if (!memory) {
                fail("keeps an operand in the unknown scratchpad '" + operand.tier + "'");
            }
            if (!memory->dedicated.empty() && memory->dedicated != unit.name) {
                fail("keeps an operand in '" + memory->name + "', dedicated to '" + memory->dedicated + "'");
            }
        }
    }
}

MachineModel MachineModel::from_json(const std::string& json_text) {
    auto j = json::parse(json_text);
    MachineModel model;
    model.name = j.value("name", std::string{});
    model.target = j.value("target", std::string{});
    if (!j.contains("topology")) {
        throw std::runtime_error("Machine model '" + model.name + "' has no topology: only v2 files are read");
    }
    const auto& tj = j.at("topology");
    for (const auto& cj : tj.value("concurrency", json::array())) {
        ConcurrencyTier tier;
        tier.name = cj.value("name", std::string{});
        tier.width = cj.value("width", static_cast<size_t>(1));
        tier.threads = cj.value("threads", static_cast<size_t>(0));
        tier.resident = cj.value("resident", static_cast<size_t>(0));
        tier.registers = cj.value("registers", static_cast<size_t>(0));
        tier.registers_per_thread = cj.value("registers_per_thread", static_cast<size_t>(0));
        tier.shared_bytes = cj.value("shared_bytes", static_cast<size_t>(0));
        tier.aligned = cj.value("aligned", false);
        model.concurrency.push_back(std::move(tier));
    }
    for (const auto& mj : tj.value("memories", json::array())) {
        Memory memory;
        memory.name = mj.value("name", std::string{});
        memory.size_bytes = mj.value("size_bytes", static_cast<size_t>(0));
        memory.owner = mj.value("owner", std::string{});
        memory.level = mj.value("level", false);
        memory.scratchpad = mj.value("scratchpad", false);
        memory.dedicated = mj.value("dedicated", std::string{});
        memory.transfer_overhead_bytes = mj.value("transfer_overhead_bytes", static_cast<size_t>(0));
        model.memories.push_back(std::move(memory));
    }
    model.cache_line_bytes = tj.value("cache_line_bytes", static_cast<size_t>(0));
    for (const auto& uj : tj.value("contraction_units", json::array())) {
        model.contraction_units.push_back(ContractionUnit::from_json(uj, model.name));
    }
    model.validate();
    return model;
}

std::string MachineModel::to_json() const {
    json j;
    j["version"] = 2;
    j["name"] = this->name;
    j["target"] = this->target;
    json concurrency = json::array();
    for (const auto& tier : this->concurrency) {
        json t{{"name", tier.name}, {"width", tier.width}};
        for (auto [key, value] :
             {std::pair{"threads", tier.threads},
              {"resident", tier.resident},
              {"registers", tier.registers},
              {"registers_per_thread", tier.registers_per_thread},
              {"shared_bytes", tier.shared_bytes}}) {
            if (value > 0) {
                t[key] = value;
            }
        }
        if (tier.aligned) {
            t["aligned"] = true;
        }
        concurrency.push_back(std::move(t));
    }
    json memories = json::array();
    for (const auto& memory : this->memories) {
        json m{{"name", memory.name}};
        if (memory.size_bytes > 0) {
            m["size_bytes"] = memory.size_bytes;
        }
        if (!memory.owner.empty()) {
            m["owner"] = memory.owner;
        }
        if (memory.level) {
            m["level"] = true;
        }
        if (memory.scratchpad) {
            m["scratchpad"] = true;
        }
        if (!memory.dedicated.empty()) {
            m["dedicated"] = memory.dedicated;
        }
        if (memory.transfer_overhead_bytes > 0) {
            m["transfer_overhead_bytes"] = memory.transfer_overhead_bytes;
        }
        memories.push_back(std::move(m));
    }
    json units = json::array();
    for (const auto& unit : this->contraction_units) {
        json u{{"name", unit.name}, {"owner", unit.owner}, {"pipe", unit.pipe}, {"einsum", unit.einsum}};
        u["precisions"] = json::array();
        for (const auto& precision : unit.precisions) {
            u["precisions"].push_back(
                {{"input", precision.input}, {"accumulator", precision.accumulator}, {"output", precision.output}}
            );
        }
        u["shapes"] = json::array();
        for (const auto& shape : unit.shapes) {
            json s = json::object();
            for (const auto& [index, extent] : shape) {
                s[std::string(1, index)] = extent;
            }
            u["shapes"].push_back(std::move(s));
        }
        u["operands"] = json::array();
        for (const auto& operand : unit.operands) {
            json o{{"tier", operand.tier}};
            if (operand.stationary) {
                o["stationary"] = true;
            }
            u["operands"].push_back(std::move(o));
        }
        units.push_back(std::move(u));
    }
    j["topology"] = {
        {"concurrency", concurrency},
        {"memories", memories},
        {"cache_line_bytes", this->cache_line_bytes},
        {"contraction_units", units},
    };
    return j.dump(4);
}

} // namespace machine_model
} // namespace scheduling
} // namespace sdfg
