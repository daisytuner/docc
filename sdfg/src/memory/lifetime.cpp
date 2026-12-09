#include "sdfg/memory/lifetime.h"

#include "sdfg/data_flow/library_nodes/stdlib/alloca.h"
#include "sdfg/data_flow/library_nodes/stdlib/calloc.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/targets/offloading/data_offloading_node.h"

namespace sdfg {
namespace memory {

namespace {

/// The access node @p node writes in @p graph, or null.
const data_flow::AccessNode* written(const data_flow::DataFlowGraph& graph, const data_flow::LibraryNode& node) {
    for (auto& memlet : graph.out_edges(node)) {
        if (auto* access = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst())) {
            return access;
        }
    }
    return nullptr;
}

/// The access node @p node reads in @p graph, or null.
const data_flow::AccessNode* read(const data_flow::DataFlowGraph& graph, const data_flow::LibraryNode& node) {
    for (auto& memlet : graph.in_edges(node)) {
        if (auto* access = dynamic_cast<const data_flow::AccessNode*>(&memlet.src())) {
            return access;
        }
    }
    return nullptr;
}

/// The user Users records at @p access.
analysis::User* user_at(analysis::Users& users, const data_flow::AccessNode& access) {
    for (auto* user : users.uses(access.data())) {
        if (user->element() == &access) {
            return user;
        }
    }
    return nullptr;
}

} // namespace

const data_flow::AccessNode* allocated(const data_flow::DataFlowGraph& graph, const data_flow::LibraryNode& node) {
    if (dynamic_cast<const stdlib::MallocNode*>(&node) || dynamic_cast<const stdlib::CallocNode*>(&node) ||
        dynamic_cast<const stdlib::AllocaNode*>(&node)) {
        return written(graph, node);
    }
    if (auto* offloading = dynamic_cast<const offloading::DataOffloadingNode*>(&node);
        offloading && offloading->is_alloc()) {
        return written(graph, node);
    }
    return nullptr;
}

const data_flow::AccessNode* released(const data_flow::DataFlowGraph& graph, const data_flow::LibraryNode& node) {
    if (dynamic_cast<const stdlib::FreeNode*>(&node)) {
        return read(graph, node);
    }
    if (auto* offloading = dynamic_cast<const offloading::DataOffloadingNode*>(&node);
        offloading && offloading->is_free()) {
        return read(graph, node);
    }
    return nullptr;
}

std::optional<Lifetime>
lifetime(analysis::Users& users, const data_flow::AccessNode& allocation, const data_flow::AccessNode& release) {
    Lifetime result{allocation.data(), user_at(users, allocation), user_at(users, release)};
    if (!result.allocation || !result.release || release.data() != allocation.data()) {
        return std::nullopt;
    }
    return result;
}

bool before(const Lifetime& first, const Lifetime& second, analysis::Users& users) {
    return users.dominates(*first.release, *second.allocation);
}

bool interferes(const Lifetime& first, const Lifetime& second, analysis::Users& users) {
    return !before(first, second, users) && !before(second, first, users);
}

bool spans(const Lifetime& lifetime, analysis::User& use, analysis::Users& users) {
    return users.dominates(*lifetime.allocation, use) && users.post_dominates(*lifetime.release, use);
}

bool confined(const Lifetime& lifetime, analysis::Users& users, structured_control_flow::ControlFlowNode& scope) {
    analysis::UsersView view(users, scope);
    for (auto* use : view.uses(lifetime.container)) {
        if (use == lifetime.allocation || use == lifetime.release) {
            continue;
        }
        if (!users.dominates(*lifetime.allocation, *use) || users.dominates(*lifetime.release, *use)) {
            return false;
        }
    }
    return true;
}

} // namespace memory
} // namespace sdfg
