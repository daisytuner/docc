#include "sdfg/code_motion/transformations/hoist_allocation.h"

#include <map>
#include <string>

#include "sdfg/analysis/assumptions_analysis.h"
#include "sdfg/analysis/users.h"
#include "sdfg/code_motion/movable.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/memory/accesses.h"
#include "sdfg/memory/lifetime.h"
#include "sdfg/memory/pointer.h"
#include "sdfg/serializer/json_serializer.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/symbolic/extreme_values.h"
#include "sdfg/types/pointer.h"

namespace sdfg::code_motion::transformations {

HoistAllocation::HoistAllocation(
    structured_control_flow::For& loop,
    structured_control_flow::Block& allocation,
    structured_control_flow::Block& release
)
    : loop_(loop), allocation_(allocation), release_(release) {
}

std::string HoistAllocation::name() const {
    return "HoistAllocation";
}

bool HoistAllocation::can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    auto& body = loop_.root();
    if (allocation_.get_parent() != &body || release_.get_parent() != &body ||
        !dynamic_cast<structured_control_flow::Sequence*>(loop_.get_parent())) {
        return false;
    }
    size_t first = body.index(allocation_), last = body.index(release_);
    auto container = stdlib::MallocNode::allocated(allocation_.dataflow());
    if (first >= last || container.empty() || stdlib::FreeNode::released(release_.dataflow()) != container ||
        !sdfg.is_transient(container) || sdfg.type(container).type_id() != types::TypeID::Pointer) {
        return false;
    }

    auto iterations = loop_.num_iterations();
    if (iterations.is_null()) {
        return false;
    }
    auto& assumptions = analysis_manager.get<analysis::AssumptionsAnalysis>();
    auto least = symbolic::minimum(iterations, {}, assumptions.get(loop_, true), false);
    if (least.is_null() || !SymEngine::is_a<SymEngine::Integer>(*least) ||
        SymEngine::down_cast<const SymEngine::Integer&>(*least).as_int() < 1 || !movable(sdfg, body)) {
        return false;
    }

    auto header = symbolic::atoms(loop_.init());
    auto condition = symbolic::atoms(loop_.condition());
    auto update = symbolic::atoms(loop_.update());
    header.insert(condition.begin(), condition.end());
    header.insert(update.begin(), update.end());
    for (auto& symbol : header) {
        if (symbol->get_name() == container) {
            return false;
        }
    }

    auto& malloc = static_cast<stdlib::MallocNode&>(**allocation_.dataflow().library_nodes().begin());
    auto loop_accesses = analysis_manager.get<memory::AccessAnalysis>().accesses(loop_);
    auto size_symbols = symbolic::atoms(malloc.size());
    // AccessAnalysis compares names, so an escaped size symbol may be written through another name.
    auto uses = size_symbols.empty() ? std::map<std::string, memory::PointerUse>{} : memory::uses(sdfg, sdfg.root());
    for (auto& symbol : size_symbols) {
        auto name = symbol->get_name();
        if (symbolic::eq(symbol, loop_.indvar()) || (loop_accesses.contains(name) && loop_accesses.at(name).writes)) {
            return false;
        }
        auto found = uses.find(name);
        if (found != uses.end() && (found->second.escapes || found->second.captured)) {
            return false;
        }
    }

    auto* allocated = memory::allocated(allocation_.dataflow(), malloc);
    auto& free = **release_.dataflow().library_nodes().begin();
    auto* released = memory::released(release_.dataflow(), free);
    if (!allocated || !released) {
        return false;
    }
    auto& users = analysis_manager.get<analysis::Users>();
    auto lifetime = memory::lifetime(users, *allocated, *released);
    analysis::UsersView body_users(users, body);
    if (!lifetime || !memory::confined(*lifetime, users, body) ||
        users.uses(container).size() != body_users.uses(container).size()) {
        return false;
    }
    for (size_t k = first + 1; k < last; ++k) {
        if (memory::uses(sdfg, body.at(k), container).aliased()) {
            return false;
        }
    }
    return true;
}

void HoistAllocation::apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& body = loop_.root();
    auto& parent = static_cast<structured_control_flow::Sequence&>(*loop_.get_parent());
    builder.move_child(body, body.index(release_), parent, parent.index(loop_) + 1);
    builder.move_child(body, body.index(allocation_), parent, parent.index(loop_));
    analysis_manager.invalidate_all(parent);
}

void HoistAllocation::to_json(nlohmann::json& j) const {
    j["transformation_type"] = name();
    j["parameters"] = nlohmann::json::object();
    serializer::JSONSerializer serializer(false);
    j["subgraph"] = nlohmann::json::object();
    for (auto [key, node] :
         {std::pair<const char*, const structured_control_flow::ControlFlowNode*>{"0", &loop_},
          {"1", &allocation_},
          {"2", &release_}}) {
        j["subgraph"][key] = nlohmann::json::object();
        serializer.serialize_node(j["subgraph"][key], *node);
    }
}

HoistAllocation HoistAllocation::from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& j) {
    auto id = [&](const char* key) {
        return j["subgraph"][key]["element_id"].get<size_t>();
    };
    auto* loop = dynamic_cast<structured_control_flow::For*>(builder.find_element_by_id(id("0")));
    auto* allocation = dynamic_cast<structured_control_flow::Block*>(builder.find_element_by_id(id("1")));
    auto* release = dynamic_cast<structured_control_flow::Block*>(builder.find_element_by_id(id("2")));
    if (!loop || !allocation || !release) {
        throw ::sdfg::transformations::InvalidTransformationDescriptionException(
            "Elements with IDs " + std::to_string(id("0")) + ", " + std::to_string(id("1")) + " and " +
            std::to_string(id("2")) + " are no for loop and blocks."
        );
    }
    return HoistAllocation(*loop, *allocation, *release);
}

} // namespace sdfg::code_motion::transformations
