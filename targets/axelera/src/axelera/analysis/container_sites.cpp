#include "docc/target/axelera/analysis/container_sites.h"

#include <algorithm>

#include <sdfg/data_flow/data_flow_graph.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/if_else.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/structured_control_flow/return.h>
#include <sdfg/structured_control_flow/sequence.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <sdfg/structured_control_flow/while.h>

namespace docc::target::axelera::analysis {

ContainerSites::ContainerSites(StructuredSDFG& sdfg) : Analysis(sdfg) {
}

std::string ContainerSites::name() const {
    return "AxeleraContainerSites";
}

const std::vector<ContainerSites::Site>& ContainerSites::of(const std::string& container) const {
    static const std::vector<Site> none;
    auto found = sites_.find(container);
    return found == sites_.end() ? none : found->second;
}

void ContainerSites::run(sdfg::analysis::AnalysisManager&) {
    sites_.clear();
    walked_.clear();
    visit(sdfg_.root(), nullptr, false, false);
}

void ContainerSites::add(const std::string& container, const Site& site) {
    auto entry = sites_.try_emplace(container).first;
    entry->second.push_back(site);
    walked_.at(site.node).holds.push_back(&entry->first);
}

void ContainerSites::forget(const Node* node) {
    std::vector<const Node*> stack{node};
    while (!stack.empty()) {
        auto* current = stack.back();
        stack.pop_back();
        auto found = walked_.find(current);
        if (found == walked_.end()) {
            continue;
        }
        // A node moved elsewhere since is listed under its old parent too; it belongs to the parent it last had.
        for (auto* child : found->second.children) {
            if (auto entry = walked_.find(child); entry != walked_.end() && entry->second.parent == current) {
                stack.push_back(child);
            }
        }
        for (auto* container : found->second.holds) {
            std::erase_if(sites_.at(*container), [&](const Site& site) {
                return site.node == current;
            });
        }
        walked_.erase(found);
    }
}

void ContainerSites::visit(const Node& node, const Node* parent, bool after_return, bool in_while) {
    // A node walked before, as one that a change moved here, holds the sites of its last walk.
    if (walked_.contains(&node)) {
        forget(&node);
    }
    walked_[&node].parent = parent;
    if (parent) {
        walked_.at(parent).children.push_back(&node);
    }
    if (auto block = dynamic_cast<const structured_control_flow::Block*>(&node)) {
        for (auto* access : block->dataflow().data_nodes()) {
            if (!dynamic_cast<const data_flow::ConstantNode*>(access)) {
                add(access->data(), {&node, access, after_return, in_while});
            }
        }
    } else if (auto sequence = dynamic_cast<const structured_control_flow::Sequence*>(&node)) {
        bool returned = false;
        for (size_t k = 0; k < sequence->size(); ++k) {
            visit(sequence->at(k), &node, after_return || returned, in_while);
            returned |= dynamic_cast<const structured_control_flow::Return*>(&sequence->at(k)) != nullptr;
        }
        walked_.at(&node).returning = returned;
    } else if (auto branches = dynamic_cast<const structured_control_flow::IfElse*>(&node)) {
        for (size_t k = 0; k < branches->size(); ++k) {
            visit(branches->at(k).first, &node, after_return, in_while);
        }
    } else if (auto loop = dynamic_cast<const structured_control_flow::StructuredLoop*>(&node)) {
        if (auto reduce = dynamic_cast<const structured_control_flow::Reduce*>(loop)) {
            for (auto& entry : reduce->reductions()) {
                if (!entry.original_index.is_null()) {
                    add(entry.container, {&node, nullptr, after_return, in_while});
                }
            }
        }
        visit(loop->root(), &node, after_return, in_while);
    } else if (auto loop = dynamic_cast<const structured_control_flow::While*>(&node)) {
        visit(loop->root(), &node, after_return, true);
    } else if (auto ret = dynamic_cast<const structured_control_flow::Return*>(&node)) {
        if (ret->is_data()) {
            add(ret->data(), {&node, nullptr, after_return, in_while});
        }
    }
}

bool ContainerSites::invalidate(structured_control_flow::ControlFlowNode& changed) {
    // A return decides which of its siblings Users sees, which lie outside the change.
    if (dynamic_cast<structured_control_flow::Return*>(&changed)) {
        return false;
    }
    auto* parent = changed.get_parent();
    if (&changed == &sdfg_.root() || !parent || !walked_.contains(parent)) {
        return false;
    }
    // Where the subtree lies now: after a return, or in a while loop.
    bool after_return = false;
    bool in_while = false;
    for (const Node* node = &changed; node->get_parent(); node = node->get_parent()) {
        auto* above = node->get_parent();
        in_while |= dynamic_cast<const structured_control_flow::While*>(above) != nullptr;
        // Only a sequence with a return among its children, which a change elsewhere cannot add, needs looking at.
        auto entry = walked_.find(above);
        if (auto sequence = dynamic_cast<const structured_control_flow::Sequence*>(above);
            sequence && entry != walked_.end() && entry->second.returning) {
            for (size_t k = 0; k < sequence->size() && &sequence->at(k) != node; ++k) {
                after_return |= dynamic_cast<const structured_control_flow::Return*>(&sequence->at(k)) != nullptr;
            }
        }
    }
    visit(changed, parent, after_return, in_while);

    return true;
}

bool outside(
    const structured_control_flow::ControlFlowNode* node,
    const std::vector<const structured_control_flow::ControlFlowNode*>& excluded
) {
    for (; node; node = node->get_parent()) {
        if (std::ranges::find(excluded, node) != excluded.end()) {
            return false;
        }
    }
    return true;
}

} // namespace docc::target::axelera::analysis
