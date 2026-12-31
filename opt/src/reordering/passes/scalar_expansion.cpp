#include "sdfg/reordering/passes/scalar_expansion.h"

#include <map>

#include "sdfg/memory/reaching_definitions.h"
#include "sdfg/reordering/transformations/scalar_expansion.h"
#include "sdfg/structured_control_flow/if_else.h"
#include "sdfg/structured_control_flow/while.h"
#include "sdfg/types/scalar.h"
#include "sdfg/users/users.h"

namespace sdfg {
namespace reordering {

namespace {

void collect_loops(
    structured_control_flow::ControlFlowNode& node, std::vector<structured_control_flow::StructuredLoop*>& loops
) {
    if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t i = 0; i < sequence->size(); ++i) {
            collect_loops(sequence->at(i), loops);
        }
    } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
        loops.push_back(loop);
        collect_loops(loop->root(), loops);
    } else if (auto* loop = dynamic_cast<structured_control_flow::While*>(&node)) {
        collect_loops(loop->root(), loops);
    } else if (auto* if_else = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
        for (size_t i = 0; i < if_else->size(); ++i) {
            collect_loops(if_else->at(i).first, loops);
        }
    }
}

} // namespace

std::optional<std::vector<std::pair<std::string, std::string>>> ScalarExpansionPass::expand(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& loop,
    const std::set<size_t>& pieces
) {
    auto& sdfg = builder.subject();
    auto& body = loop.root();
    // The piece of the body a user is in, if any.
    auto piece_of = [&](users::User& user) -> std::optional<size_t> {
        if (!user.element()) {
            return std::nullopt;
        }
        structured_control_flow::ControlFlowNode* child = users::Users::scope(&user);
        while (child && child->get_parent() != &body) {
            child = child->get_parent();
        }
        if (!child) {
            return std::nullopt;
        }
        size_t index = body.index(*child);
        if (pieces.empty()) {
            return index;
        }
        return std::distance(pieces.begin(), pieces.upper_bound(index));
    };

    // The transient scalars a read in one piece takes from a write in another, each with an access node in the loop.
    auto& users = analysis_manager.get<users::Users>();
    auto& definitions = analysis_manager.get<memory::ReachingDefinitions>();
    users::UsersView in_body(users, body);
    std::map<std::string, data_flow::AccessNode*> handed;
    for (auto* read : in_body.reads()) {
        auto& container = read->container();
        if (handed.contains(container) || !sdfg.is_transient(container) ||
            !dynamic_cast<const types::Scalar*>(&sdfg.type(container))) {
            continue;
        }
        auto piece = piece_of(*read);
        for (auto* write : definitions.defined_by(*read)) {
            if (!in_body.contains(*write) || piece_of(*write) == piece) {
                continue;
            }
            auto* access = dynamic_cast<data_flow::AccessNode*>(read->element());
            if (!access) {
                access = dynamic_cast<data_flow::AccessNode*>(write->element());
            }
            if (!access) {
                return std::nullopt;
            }
            handed[container] = access;
            break;
        }
    }

    std::vector<transformations::ScalarExpansion> expansions;
    expansions.reserve(handed.size());
    for (auto& [container, access] : handed) {
        expansions.emplace_back(loop, *access);
        if (!expansions.back().can_be_applied(builder, analysis_manager)) {
            return std::nullopt;
        }
    }
    // Expanding one scalar changes nothing another one's expansion relies on: its loops and access nodes stay.
    std::vector<std::pair<std::string, std::string>> expanded;
    auto it = handed.begin();
    for (auto& expansion : expansions) {
        expansion.apply(builder, analysis_manager);
        expanded.emplace_back(it->first, expansion.expanded_container());
        ++it;
    }
    return expanded;
}

bool ScalarExpansionPass::run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    std::vector<structured_control_flow::StructuredLoop*> loops;
    collect_loops(builder.subject().root(), loops);
    bool changed = false;
    for (auto* loop : loops) {
        if (loop->root().size() < 2) {
            continue;
        }
        auto expanded = expand(builder, analysis_manager, *loop);
        changed |= expanded && !expanded->empty();
    }
    return changed;
}

} // namespace reordering
} // namespace sdfg
