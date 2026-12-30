#include "sdfg/scheduling/machine_model/contraction_unit.h"

#include <sstream>
#include <stdexcept>

namespace sdfg {
namespace scheduling {
namespace machine_model {

using json = nlohmann::json;

std::vector<std::string> ContractionUnit::inputs() const {
    std::vector<std::string> result;
    auto arrow = this->einsum.find("->");
    std::stringstream operands(this->einsum.substr(0, arrow));
    for (std::string operand; std::getline(operands, operand, ',');) {
        result.push_back(operand);
    }
    return result;
}

std::string ContractionUnit::output() const {
    auto arrow = this->einsum.find("->");
    return arrow == std::string::npos ? std::string{} : this->einsum.substr(arrow + 2);
}

ContractionUnit ContractionUnit::from_json(const json& uj, const std::string& machine) {
    ContractionUnit unit;
    unit.name = uj.value("name", std::string{});
    unit.owner = uj.value("owner", std::string{});
    unit.pipe = uj.value("pipe", std::string{});
    unit.einsum = uj.value("einsum", std::string{});
    for (const auto& pj : uj.value("precisions", json::array())) {
        unit.precisions.push_back(
            {pj.value("input", std::string{}), pj.value("accumulator", std::string{}), pj.value("output", std::string{})}
        );
    }
    for (const auto& sj : uj.value("shapes", json::array())) {
        std::map<char, size_t> shape;
        for (const auto& [index, extent] : sj.items()) {
            if (index.size() != 1) {
                throw std::runtime_error(
                    "Machine model '" + machine + "': contraction unit '" + unit.name + "' shapes the index '" + index +
                    "', not a single letter"
                );
            }
            shape[index[0]] = extent.get<size_t>();
        }
        unit.shapes.push_back(std::move(shape));
    }
    for (const auto& oj : uj.value("operands", json::array())) {
        unit.operands.push_back({oj.value("tier", std::string{}), oj.value("stationary", false)});
    }
    return unit;
}

} // namespace machine_model
} // namespace scheduling
} // namespace sdfg
