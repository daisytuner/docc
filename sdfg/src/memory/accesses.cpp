#include "sdfg/memory/accesses.h"

#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "sdfg/analysis/users.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/memory/layout.h"
#include "sdfg/memory/pointer.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/if_else.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/structured_control_flow/while.h"

namespace sdfg {
namespace memory {

namespace {

void collect_blocks(structured_control_flow::ControlFlowNode& node, std::vector<structured_control_flow::Block*>& blocks) {
    if (auto* block = dynamic_cast<structured_control_flow::Block*>(&node)) {
        blocks.push_back(block);
    } else if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t i = 0; i < sequence->size(); ++i) {
            collect_blocks(sequence->at(i), blocks);
        }
    } else if (auto* branches = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
        for (size_t i = 0; i < branches->size(); ++i) {
            collect_blocks(branches->at(i).first, blocks);
        }
    } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
        collect_blocks(loop->root(), blocks);
    } else if (auto* loop = dynamic_cast<structured_control_flow::While*>(&node)) {
        collect_blocks(loop->root(), blocks);
    }
}

std::vector<Box> boxes_of(const Access& tile) {
    return {Box{tile.layout, tile.min_subset, tile.upper_subset()}};
}

/// The boxes LayoutAnalysis bounds @p container's accesses in @p node, through @p memlets, by; none if a memlet
/// has no tile.
std::optional<std::vector<Box>> boxes(
    LayoutAnalysis& layouts,
    structured_control_flow::ControlFlowNode& node,
    const std::string& container,
    const std::vector<const data_flow::Memlet*>& memlets
) {
    std::vector<Box> result;
    if (dynamic_cast<structured_control_flow::Block*>(&node)) {
        for (auto* memlet : memlets) {
            auto* tile = layouts.access(*memlet);
            if (!tile) {
                return std::nullopt;
            }
            auto box = boxes_of(*tile);
            result.insert(result.end(), box.begin(), box.end());
        }
        return result;
    }
    auto* groups = layouts.tile_groups(node, container);
    if (!groups) {
        return memlets.empty() ? std::optional<std::vector<Box>>(result) : std::nullopt;
    }
    std::set<const data_flow::Memlet*> covered;
    for (auto& group : *groups) {
        covered.insert(group.memlets.begin(), group.memlets.end());
        auto box = boxes_of(group.tile);
        result.insert(result.end(), box.begin(), box.end());
    }
    for (auto* memlet : memlets) {
        if (!covered.contains(memlet)) {
            return std::nullopt;
        }
    }
    return result;
}

} // namespace

AccessAnalysis::AccessAnalysis(StructuredSDFG& sdfg) : analysis::Analysis(sdfg) {
}

void AccessAnalysis::run(analysis::AnalysisManager& analysis_manager) {
    analysis_manager_ = &analysis_manager;
    accesses_.clear();
}

bool AccessAnalysis::invalidate(structured_control_flow::ControlFlowNode&) {
    accesses_.clear();
    return true;
}

namespace {

/// Whether @p first and @p second are the same boxes.
bool same(const std::optional<std::vector<Box>>& first, const std::optional<std::vector<Box>>& second) {
    if (first.has_value() != second.has_value()) {
        return false;
    }
    if (!first) {
        return true;
    }
    if (first->size() != second->size()) {
        return false;
    }
    auto equal = [](const data_flow::Subset& a, const data_flow::Subset& b) {
        if (a.size() != b.size()) {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i) {
            if (!symbolic::eq(a.at(i), b.at(i))) {
                return false;
            }
        }
        return true;
    };
    for (size_t i = 0; i < first->size(); ++i) {
        auto& a = first->at(i);
        auto& b = second->at(i);
        if (!equal(a.lower, b.lower) || !equal(a.upper, b.upper) || !equal(a.layout.shape(), b.layout.shape()) ||
            !equal(a.layout.strides(), b.layout.strides()) || !symbolic::eq(a.layout.offset(), b.layout.offset())) {
            return false;
        }
    }
    return true;
}

} // namespace

const Accesses& AccessAnalysis::accesses(structured_control_flow::ControlFlowNode& node) {
    auto found = accesses_.find(&node);
    if (found == accesses_.end()) {
        return accesses_.emplace(&node, compute(node)).first->second;
    }
#ifndef NDEBUG
    // A transformation that changed the program without invalidating the analyses leaves stale entries.
    auto fresh = compute(node);
    bool stale = fresh.size() != found->second.size();
    for (auto& [container, use] : fresh) {
        auto cached = found->second.find(container);
        stale = stale || cached == found->second.end() || cached->second.reads != use.reads ||
                cached->second.writes != use.writes || !same(cached->second.boxes, use.boxes);
    }
    if (stale) {
        throw std::logic_error("AccessAnalysis: stale accesses of element " + std::to_string(node.element_id()));
    }
#endif
    return found->second;
}

Accesses AccessAnalysis::compute(structured_control_flow::ControlFlowNode& node) const {
    auto& sdfg = static_cast<StructuredSDFG&>(sdfg_);
    auto& users = analysis_manager_->get<analysis::Users>();
    auto& layouts = analysis_manager_->get<LayoutAnalysis>();
    analysis::UsersView view(users, node);
    Accesses uses;
    for (auto* user : view.uses()) {
        auto [entry, added] = uses.try_emplace(user->container());
        auto& use = entry->second;
        // A symbol, in a subset, condition, header or assignment, is one element: the whole container. Views and
        // moves of pointers are the pointer facts' to judge, below.
        bool element = dynamic_cast<data_flow::AccessNode*>(user->element()) != nullptr;
        use.reads |= user->use() == analysis::READ;
        use.writes |= user->use() == analysis::WRITE;
        if (added) {
            use.boxes = std::vector<Box>{};
        }
        if (!element) {
            use.boxes = std::nullopt;
        }
    }
    std::vector<structured_control_flow::Block*> blocks;
    collect_blocks(node, blocks);
    std::map<std::string, std::vector<const data_flow::Memlet*>> memlets;
    for (auto* block : blocks) {
        for (auto& memlet : block->dataflow().edges()) {
            for (auto* end : {&memlet.src(), &memlet.dst()}) {
                auto* access = dynamic_cast<const data_flow::AccessNode*>(end);
                if (access && !dynamic_cast<const data_flow::ConstantNode*>(end)) {
                    auto& list = memlets[access->data()];
                    if (list.empty() || list.back() != &memlet) {
                        list.push_back(&memlet);
                    }
                }
            }
            // A pointer a library node invalidates is written all over.
            auto* access = dynamic_cast<const data_flow::AccessNode*>(&memlet.src());
            auto* library = dynamic_cast<const data_flow::LibraryNode*>(&memlet.dst());
            if (access && library) {
                auto meta = library->pointer_access_type(memlet);
                if (meta && meta->invalidated_after()) {
                    auto& use = uses[access->data()];
                    use.writes = true;
                    use.boxes = std::nullopt;
                }
            }
        }
    }
    // Library nodes write through pointers they also read; their metadata tells.
    auto summaries = memory::uses(sdfg, node);
    static const std::vector<const data_flow::Memlet*> none;
    for (auto& [container, use] : uses) {
        if (auto found = summaries.find(container); found != summaries.end()) {
            use.reads |= found->second.reads;
            use.writes |= found->second.writes;
            // Memory another name reaches is read and written anywhere; a pointer assigned names other memory.
            auto& pointer = found->second;
            use.reads |= pointer.escapes || pointer.captured;
            use.writes |= pointer.escapes || pointer.captured || pointer.overwritten;
            if (pointer.aliased()) {
                use.boxes = std::nullopt;
            }
        }
        if (use.boxes && mixed_widths(sdfg_, *analysis_manager_, container)) {
            use.boxes = std::nullopt;
        }
        if (use.boxes) {
            auto found = memlets.find(container);
            use.boxes = boxes(layouts, node, container, found == memlets.end() ? none : found->second);
        }
    }
    return uses;
}

bool may_conflict(const Accesses& first, const Accesses& second, const symbolic::Assumptions& scope, Dependences kinds) {
    for (auto& [container, first_use] : first) {
        auto found = second.find(container);
        if (found == second.end()) {
            continue;
        }
        auto& second_use = found->second;
        bool related = (kinds.flow && first_use.writes && second_use.reads) ||
                       (kinds.anti && first_use.reads && second_use.writes) ||
                       (kinds.output && first_use.writes && second_use.writes);
        if (!related) {
            continue;
        }
        if (!first_use.boxes || !second_use.boxes) {
            return true;
        }
        for (auto& first_box : *first_use.boxes) {
            for (auto& second_box : *second_use.boxes) {
                if (may_overlap(first_box, second_box, scope)) {
                    return true;
                }
            }
        }
    }
    return false;
}

bool may_conflict(
    analysis::AnalysisManager& analysis_manager,
    structured_control_flow::ControlFlowNode& first,
    structured_control_flow::ControlFlowNode& second,
    const symbolic::Assumptions& scope,
    Dependences kinds
) {
    auto& accesses = analysis_manager.get<AccessAnalysis>();
    // Copied: the second query may rehash the cache.
    auto first_accesses = accesses.accesses(first);
    return may_conflict(first_accesses, accesses.accesses(second), scope, kinds);
}

bool reads_what_it_writes(const Accesses& accesses) {
    for (auto& [container, use] : accesses) {
        if (use.reads && use.writes) {
            return true;
        }
    }
    return false;
}

} // namespace memory
} // namespace sdfg
