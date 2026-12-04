#include "sdfg/code_motion/transformations/hoist_allocation.h"

#include "sdfg/analysis/users.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/memory/accesses.h"
#include "sdfg/memory/lifetime.h"
#include "sdfg/memory/pointer.h"
#include "sdfg/serializer/json_serializer.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/types/pointer.h"

namespace sdfg {
namespace code_motion {
namespace transformations {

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

    // One size serves every iteration.
    auto& malloc = static_cast<stdlib::MallocNode&>(**allocation_.dataflow().library_nodes().begin());
    auto loop_accesses = analysis_manager.get<memory::AccessAnalysis>().accesses(loop_);
    for (auto& symbol : symbolic::atoms(malloc.size())) {
        auto name = symbol->get_name();
        if (symbolic::eq(symbol, loop_.indvar()) || (loop_accesses.contains(name) && loop_accesses.at(name).writes)) {
            return false;
        }
    }

    // Each iteration uses the buffer only while it lives, and through no pointer but its own.
    auto& users = analysis_manager.get<analysis::Users>();
    auto& free = **release_.dataflow().library_nodes().begin();
    auto lifetime = memory::lifetime(
        users, *memory::allocated(allocation_.dataflow(), malloc), *memory::released(release_.dataflow(), free)
    );
    if (!lifetime || !memory::confined(*lifetime, users, body)) {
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
    // The blocks left the loop for the sequence around it.
    analysis_manager.invalidate_all(parent);
}

void HoistAllocation::to_json(nlohmann::json& j) const {
    j["transformation_type"] = this->name();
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
    if (loop == nullptr || allocation == nullptr || release == nullptr) {
        throw ::sdfg::transformations::InvalidTransformationDescriptionException(
            "Elements with IDs " + std::to_string(id("0")) + ", " + std::to_string(id("1")) + " and " +
            std::to_string(id("2")) + " are no for loop and blocks."
        );
    }
    return HoistAllocation(*loop, *allocation, *release);
}

} // namespace transformations
} // namespace code_motion
} // namespace sdfg
