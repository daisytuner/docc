#include "sdfg/reordering/transformations/scalar_expansion.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <ranges>

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/memory/liveness.h"
#include "sdfg/reordering/analysis/loop_carried_dependency_analysis.h"
#include "sdfg/serializer/json_serializer.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/types/array.h"
#include "sdfg/types/scalar.h"
#include "sdfg/users/users.h"
#include "sdfg/visitor/for_each.h"

namespace sdfg {
namespace reordering {
namespace transformations {

namespace {

/// The structured loops from @p loop down to @p node, outermost first.
std::vector<structured_control_flow::StructuredLoop*>
loops_around(structured_control_flow::StructuredLoop& loop, structured_control_flow::ControlFlowNode& node) {
    std::vector<structured_control_flow::StructuredLoop*> loops;
    for (auto* current = &node; current; current = current->get_parent()) {
        if (auto* around = dynamic_cast<structured_control_flow::StructuredLoop*>(current)) {
            loops.push_back(around);
        }
        if (current == &loop) {
            break;
        }
    }
    std::ranges::reverse(loops);
    return loops;
}

/// The constant bound on @p loop's iteration count, if it has one.
std::optional<int64_t> iterations(structured_control_flow::StructuredLoop& loop) {
    auto count = loop.num_iterations_approx();
    if (count.is_null()) {
        return std::nullopt;
    }
    return symbolic::constant(symbolic::expand(count));
}

} // namespace

ScalarExpansion::ScalarExpansion(structured_control_flow::StructuredLoop& loop, const data_flow::AccessNode& access)
    : loop_(loop), access_(access) {
}

std::string ScalarExpansion::name() const {
    return "ScalarExpansion";
}

bool ScalarExpansion::can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    loops_.clear();
    auto& sdfg = builder.subject();
    auto& scalar = access_.data();
    if (dynamic_cast<const data_flow::ConstantNode*>(&access_) || !sdfg.exists(scalar) || !sdfg.is_transient(scalar) ||
        !dynamic_cast<const types::Scalar*>(&sdfg.type(scalar))) {
        return false;
    }
    auto& users = analysis_manager.get<users::Users>();
    if (!users.views(scalar).empty() || !users.moves(scalar).empty()) {
        return false;
    }

    // Only access nodes use the scalar in the loop, its header included: they are what gets redirected. The expanded
    // loops are those around all of them.
    bool found = false;
    bool first = true;
    users::UsersView in_loop(users, loop_);
    for (auto* use : in_loop.uses(scalar)) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(use->element());
        if (!access) {
            return false;
        }
        found |= access == &access_;
        auto around = loops_around(loop_, *users::Users::scope(use));
        if (first) {
            loops_ = around;
            first = false;
        } else {
            auto [end, _] = std::ranges::mismatch(loops_, around);
            loops_.erase(end, loops_.end());
        }
    }
    if (!found || loops_.empty() || loops_.front() != &loop_) {
        loops_.clear();
        return false;
    }

    // Each iteration reads only what it writes itself, so it can have an element of its own.
    auto& dependences = analysis_manager.get<LoopCarriedDependencyAnalysis>();
    for (auto* loop : loops_) {
        auto count = iterations(*loop);
        if (!loop->is_contiguous() || !count || *count < 1 || !dependences.available(*loop)) {
            loops_.clear();
            return false;
        }
        auto& carried = dependences.dependencies(*loop);
        auto dependence = carried.find(scalar);
        if (dependence != carried.end() && dependence->second.type != LOOP_CARRIED_DEPENDENCY_WRITE_WRITE) {
            loops_.clear();
            return false;
        }
    }

    // Nothing reads the value the last iteration leaves.
    if (analysis_manager.get<memory::Liveness>().live_after(loop_, scalar)) {
        loops_.clear();
        return false;
    }
    return true;
}

void ScalarExpansion::apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    auto scalar = access_.data();

    std::unique_ptr<types::IType> type = sdfg.type(scalar).clone();
    data_flow::Subset index;
    for (auto* loop : loops_) {
        index.push_back(symbolic::sub(loop->indvar(), loop->init()));
    }
    for (auto* loop : std::views::reverse(loops_)) {
        type = std::make_unique<types::Array>(*type, symbolic::integer(*iterations(*loop)));
    }
    expanded_ = builder.find_new_name(scalar + "_expanded");
    builder.add_container(expanded_, *type);

    visitor::for_each_block(
        loop_.root(),
        [&](structured_control_flow::Block& block) {
            auto& dataflow = block.dataflow();
            for (auto* access : dataflow.data_nodes()) {
                if (access->data() != scalar) {
                    continue;
                }
                for (auto& memlet : dataflow.in_edges(*access)) {
                    memlet.set_subset(index);
                    memlet.set_base_type(*type);
                }
                for (auto& memlet : dataflow.out_edges(*access)) {
                    memlet.set_subset(index);
                    memlet.set_base_type(*type);
                }
            }
        },
        true
    );
    // Renames the access nodes and the accumulators of reductions.
    loop_.root().replace(symbolic::symbol(scalar), symbolic::symbol(expanded_));
    analysis_manager.invalidate_all();
}

void ScalarExpansion::to_json(nlohmann::json& j) const {
    j["transformation_type"] = this->name();
    j["parameters"] = nlohmann::json::object();
    serializer::JSONSerializer serializer(false);
    j["subgraph"] = nlohmann::json::object();
    j["subgraph"]["0"] = nlohmann::json::object();
    serializer.serialize_node(j["subgraph"]["0"], loop_);
    j["subgraph"]["1"] = {{"element_id", access_.element_id()}, {"type", "access_node"}};
}

ScalarExpansion ScalarExpansion::from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) {
    auto loop_id = desc.at("subgraph").at("0").at("element_id").get<size_t>();
    auto access_id = desc.at("subgraph").at("1").at("element_id").get<size_t>();
    auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(builder.find_element_by_id(loop_id));
    auto* access = dynamic_cast<data_flow::AccessNode*>(builder.find_element_by_id(access_id));
    if (!loop || !access) {
        throw ::sdfg::transformations::InvalidTransformationDescriptionException(
            "ScalarExpansion: no loop " + std::to_string(loop_id) + " or access node " + std::to_string(access_id) + "."
        );
    }
    return ScalarExpansion(*loop, *access);
}

} // namespace transformations
} // namespace reordering
} // namespace sdfg
