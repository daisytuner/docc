#include "sdfg/memory/pointer.h"

#include <map>
#include <optional>
#include <string>

#include "sdfg/analysis/base_user_visitor.h"
#include "sdfg/data_flow/data_flow_graph.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/memory/pointer_analyzers.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/structured_sdfg.h"

namespace sdfg {
namespace memory {

namespace {

/// Escape/overwrite/read/write policy per container, or for one, fed by the shared pointer analyzers.
struct ContainerAccessPolicy {
    std::optional<std::string> only;
    std::map<std::string, PointerUse> summaries;

    /// The summary of @p c, if tracked.
    PointerUse* of(const std::string& c) {
        if (only && c != *only) {
            return nullptr;
        }
        return &summaries[c];
    }

    void on_escape(const std::string& c, const structured_control_flow::ControlFlowNode*, const Element*) {
        if (auto* summary = of(c)) {
            summary->escapes = true;
        }
    }
    void on_overwrite(const std::string& c, const structured_control_flow::ControlFlowNode*, const Element*) {
        if (auto* summary = of(c)) {
            summary->overwritten = true;
        }
    }
    void on_read_via(const std::string& c, const structured_control_flow::ControlFlowNode*, const data_flow::Memlet*) {
        if (auto* summary = of(c)) {
            summary->reads = true;
        }
    }
    void on_write_via(const std::string& c, const structured_control_flow::ControlFlowNode*, const data_flow::Memlet*) {
        if (auto* summary = of(c)) {
            summary->writes = true;
        }
    }
};

/// Composes the shared PointerEscape/Overwrite/Used analyzers over a subtree.
/// Adds one refinement memory::ReachingDefinitions
/// carries but the analyzers do not: a library node consuming the pointer with a
/// missing or non-`no_capture` `pointer_access_type` is treated as aliasing.
class ContainerAccessVisitor : public analysis::BaseUserVisitor,
                               public PointerEscapeAnalyzer<ContainerAccessPolicy>,
                               public PointerOverwriteAnalyzer<ContainerAccessPolicy>,
                               public PointerUsedAnalyzer<ContainerAccessPolicy> {
    ContainerAccessPolicy& policy_;
    const StructuredSDFG& sdfg_;

    void capture_check(const std::string& c, const data_flow::Memlet& edge, const data_flow::DataFlowNode& other) {
        // An element read or written through a subset, as by a math node, does not hand over the pointer.
        if (edge.type() == data_flow::Computational && !edge.subset().empty()) {
            return;
        }
        // A value, as a scalar a math node takes, is copied: only a pointer can be captured.
        auto type = edge.result_type(sdfg_);
        if (!type || type->type_id() != types::TypeID::Pointer) {
            return;
        }
        if (auto* lib = dynamic_cast<const data_flow::LibraryNode*>(&other)) {
            auto access = lib->pointer_access_type(edge);
            if (!access || !access->no_capture()) {
                if (auto* summary = policy_.of(c)) {
                    summary->captured = true;
                }
            }
        }
    }

public:
    ContainerAccessVisitor(const StructuredSDFG& sdfg, ContainerAccessPolicy& policy)
        : PointerEscapeAnalyzer<ContainerAccessPolicy>(sdfg, policy),
          PointerOverwriteAnalyzer<ContainerAccessPolicy>(sdfg, policy),
          PointerUsedAnalyzer<ContainerAccessPolicy>(sdfg, policy), policy_(policy), sdfg_(sdfg) {
    }

    void use_as_src_node(
        const std::string& c,
        const data_flow::AccessNode& n,
        const data_flow::Memlet& e,
        const structured_control_flow::Block& b
    ) override {
        // A bare base pointer consumed by a no_capture library node is a bounded
        // read/write described by pointer_access_type, not an address leak. Classify
        // it from the node and skip the escape analysis (which flags the empty-subset
        // pass as a leak).
        if (policy_.of(c)) {
            if (auto* lib = dynamic_cast<const data_flow::LibraryNode*>(&e.dst())) {
                auto access = lib->pointer_access_type(e);
                if (access && access->no_capture()) {
                    if (access->may_contain_reads()) {
                        policy_.on_read_via(c, &b, &e);
                    }
                    if (access->may_contain_writes()) {
                        policy_.on_write_via(c, &b, &e);
                    }
                    PointerUsedAnalyzer<ContainerAccessPolicy>::use_as_src_node(c, n, e, b);
                    return;
                }
            }
        }
        PointerEscapeAnalyzer<ContainerAccessPolicy>::use_as_src_node(c, n, e, b);
        PointerUsedAnalyzer<ContainerAccessPolicy>::use_as_src_node(c, n, e, b);
        if (policy_.of(c)) {
            capture_check(c, e, e.dst());
        }
    }
    void use_as_dst_node(
        const std::string& c,
        const data_flow::AccessNode& n,
        const data_flow::Memlet& e,
        const structured_control_flow::Block& b
    ) override {
        PointerOverwriteAnalyzer<ContainerAccessPolicy>::use_as_dst_node(c, n, e, b);
        PointerUsedAnalyzer<ContainerAccessPolicy>::use_as_dst_node(c, n, e, b);
        if (policy_.of(c)) {
            capture_check(c, e, e.src());
        }
    }
    void use_as_return_src(const std::string& c, const structured_control_flow::Return& r) override {
        PointerEscapeAnalyzer<ContainerAccessPolicy>::use_as_return_src(c, r);
    }
    void use_as_symbol_read(
        const std::string& c,
        const structured_control_flow::ControlFlowNode* n,
        const Element* u,
        SymbolReadLocation loc,
        int loc_index,
        symbolic::Expression expr
    ) override {
        PointerEscapeAnalyzer<ContainerAccessPolicy>::use_as_symbol_read(c, n, u, loc, loc_index, expr);
    }
    void use_as_symbol_write(
        const symbolic::Symbol& c,
        const structured_control_flow::ControlFlowNode* n,
        const Element* u,
        SymbolWriteLocation loc
    ) override {
        PointerOverwriteAnalyzer<ContainerAccessPolicy>::use_as_symbol_write(c, n, u, loc);
    }
};

} // namespace

PointerUse
body_uses(const StructuredSDFG& sdfg, structured_control_flow::StructuredLoop& loop, const std::string& container) {
    ContainerAccessPolicy policy{container, {}};
    ContainerAccessVisitor visitor(sdfg, policy);
    visitor.visit(loop.root());
    return policy.summaries[container];
}

PointerUse uses(const StructuredSDFG& sdfg, structured_control_flow::ControlFlowNode& node, const std::string& container) {
    ContainerAccessPolicy policy{container, {}};
    ContainerAccessVisitor visitor(sdfg, policy);
    visitor.dispatch(node);
    return policy.summaries[container];
}

std::map<std::string, PointerUse> uses(const StructuredSDFG& sdfg, structured_control_flow::ControlFlowNode& node) {
    ContainerAccessPolicy policy{std::nullopt, {}};
    ContainerAccessVisitor visitor(sdfg, policy);
    visitor.dispatch(node);
    return std::move(policy.summaries);
}

std::vector<analysis::User*> assignments(analysis::Users& users, const std::string& container) {
    std::vector<analysis::User*> result(users.moves(container).begin(), users.moves(container).end());
    for (auto* write : users.writes(container)) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(write->element());
        if (!access) {
            result.push_back(write);
            continue;
        }
        for (auto& memlet : access->get_parent().in_edges(*access)) {
            if (memlet.is_dst_write() && !memlet.is_dst_pointed_to_write()) {
                result.push_back(write);
                break;
            }
        }
    }
    return result;
}

} // namespace memory
} // namespace sdfg
