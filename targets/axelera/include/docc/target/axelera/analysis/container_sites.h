#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include <sdfg/analysis/analysis.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/structured_control_flow/control_flow_node.h>
#include <sdfg/structured_sdfg.h>

namespace docc::target::axelera::analysis {

using namespace sdfg;

/**
 * Where each container appears in the program: its access nodes (constants aside), the reductions that fold into it,
 * and the returns of it. Answers "is it used outside these subtrees" by a lookup instead of a walk per question.
 *
 * A change to a subtree replaces the subtree's sites: the analysis keeps the tree as it walked it, so that it finds
 * the old sites without touching nodes the change may have freed, and walks the subtree again.
 */
class ContainerSites : public sdfg::analysis::Analysis {
public:
    struct Site {
        /// The block of an access, the reduction, or the return.
        const structured_control_flow::ControlFlowNode* node;
        /// The access node, if the site is one.
        const data_flow::AccessNode* access = nullptr;
        /// Whether it follows a return in a sequence around it, where Users does not look.
        bool after_return = false;
        /// Whether it lies in a while loop, where visitor::for_each_block does not look.
        bool in_while = false;
    };

    explicit ContainerSites(StructuredSDFG& sdfg);

    std::string name() const override;

    /// The sites of @p container, in no particular order.
    const std::vector<Site>& of(const std::string& container) const;

    bool invalidate(structured_control_flow::ControlFlowNode& changed) override;

protected:
    void run(sdfg::analysis::AnalysisManager& analysis_manager) override;

private:
    using Node = structured_control_flow::ControlFlowNode;

    /// The sites of each container; a container keeps its entry, perhaps empty, so that nodes can point at its name.
    std::unordered_map<std::string, std::vector<Site>> sites_;

    /// A node of the tree as last walked: its parent and children, and the containers whose sites it holds.
    struct Walked {
        const Node* parent;
        std::vector<const Node*> children;
        std::vector<const std::string*> holds;
        /// Whether it is a sequence with a return among its children.
        bool returning = false;
    };

    std::unordered_map<const Node*, Walked> walked_;

    void visit(const Node& node, const Node* parent, bool after_return, bool in_while);
    void add(const std::string& container, const Site& site);
    /// Forgets @p node and what lies under it as last walked.
    void forget(const Node* node);
};

/// Whether @p node lies in none of the subtrees of @p excluded.
bool outside(
    const structured_control_flow::ControlFlowNode* node,
    const std::vector<const structured_control_flow::ControlFlowNode*>& excluded
);

} // namespace docc::target::axelera::analysis
