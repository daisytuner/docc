#include "sdfg/code_motion/passes/common_branch_code_motion.h"

#include <unordered_set>

#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/library_nodes/stdlib/alloca.h"
#include "sdfg/data_flow/library_nodes/stdlib/memcpy.h"
#include "sdfg/data_flow/library_nodes/stdlib/memmove.h"
#include "sdfg/data_flow/library_nodes/stdlib/memset.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/memory/accesses.h"
#include "sdfg/memory/pointer.h"
#include "sdfg/structured_control_flow/if_else.h"
#include "sdfg/visitor/structured_sdfg_visitor.h"

namespace sdfg::code_motion {
namespace {

bool same_node(const data_flow::DataFlowNode& a, const data_flow::DataFlowNode& b) {
    if (a.type_id() != b.type_id()) {
        return false;
    }
    if (auto* first = dynamic_cast<const data_flow::ConstantNode*>(&a)) {
        auto& second = static_cast<const data_flow::ConstantNode&>(b);
        return first->data() == second.data() && first->type() == second.type();
    }
    if (auto* first = dynamic_cast<const data_flow::AccessNode*>(&a)) {
        return first->data() == static_cast<const data_flow::AccessNode&>(b).data();
    }
    if (auto* first = dynamic_cast<const data_flow::Tasklet*>(&a)) {
        auto& second = static_cast<const data_flow::Tasklet&>(b);
        return first->code() == second.code() && first->inputs() == second.inputs() &&
               first->outputs() == second.outputs();
    }
    auto* first = dynamic_cast<const data_flow::LibraryNode*>(&a);
    auto* second = dynamic_cast<const data_flow::LibraryNode*>(&b);
    if (!first || !second || first->code().value() != second->code().value() ||
        first->implementation_type().value() != second->implementation_type().value() ||
        first->inputs() != second->inputs() || first->outputs() != second->outputs()) {
        return false;
    }
    if (auto* x = dynamic_cast<const stdlib::AllocaNode*>(first)) {
        auto* y = dynamic_cast<const stdlib::AllocaNode*>(second);
        return y && symbolic::eq(x->size(), y->size());
    }
    if (auto* x = dynamic_cast<const stdlib::MemcpyNode*>(first)) {
        auto* y = dynamic_cast<const stdlib::MemcpyNode*>(second);
        return y && symbolic::eq(x->count(), y->count());
    }
    if (auto* x = dynamic_cast<const stdlib::MemmoveNode*>(first)) {
        auto* y = dynamic_cast<const stdlib::MemmoveNode*>(second);
        return y && symbolic::eq(x->count(), y->count());
    }
    if (auto* x = dynamic_cast<const stdlib::MemsetNode*>(first)) {
        auto* y = dynamic_cast<const stdlib::MemsetNode*>(second);
        return y && symbolic::eq(x->value(), y->value()) && symbolic::eq(x->num(), y->num());
    }
    return false;
}

bool same_edge(const data_flow::Memlet& a, const data_flow::Memlet& b) {
    if (a.type() != b.type() || a.src_conn() != b.src_conn() || a.dst_conn() != b.dst_conn() ||
        !(a.base_type() == b.base_type()) || a.subset().size() != b.subset().size() || !same_node(a.src(), b.src()) ||
        !same_node(a.dst(), b.dst())) {
        return false;
    }
    for (size_t i = 0; i < a.subset().size(); ++i) {
        if (!symbolic::eq(a.subset().at(i), b.subset().at(i))) {
            return false;
        }
    }
    return true;
}

bool same_block(structured_control_flow::ControlFlowNode& a, structured_control_flow::ControlFlowNode& b) {
    if (auto* first = dynamic_cast<structured_control_flow::AssignmentBlock*>(&a)) {
        auto* second = dynamic_cast<structured_control_flow::AssignmentBlock*>(&b);
        if (!second || first->size() != second->size()) {
            return false;
        }
        for (auto& [target, value] : first->assignments()) {
            auto found = second->assignments().find(target);
            if (found == second->assignments().end() || !symbolic::eq(value, found->second)) {
                return false;
            }
        }
        return true;
    }
    auto* first = dynamic_cast<structured_control_flow::Block*>(&a);
    auto* second = dynamic_cast<structured_control_flow::Block*>(&b);
    if (!first || !second) {
        return false;
    }
    auto& x = first->dataflow();
    auto& y = second->dataflow();
    if (x.nodes().size() != y.nodes().size() || x.edges().size() != y.edges().size() || x.edges().empty() ||
        x.tasklets().size() + x.library_nodes().size() > 1 || y.tasklets().size() + y.library_nodes().size() > 1) {
        return false;
    }
    auto star = [](const data_flow::DataFlowGraph& graph) {
        bool has_code = !graph.tasklets().empty() || !graph.library_nodes().empty();
        if (!has_code && graph.edges().size() != 1) {
            return false;
        }
        for (auto& edge : graph.edges()) {
            bool src_access = dynamic_cast<const data_flow::AccessNode*>(&edge.src()) != nullptr;
            bool dst_access = dynamic_cast<const data_flow::AccessNode*>(&edge.dst()) != nullptr;
            if (has_code ? src_access == dst_access : !(src_access && dst_access)) {
                return false;
            }
        }
        return true;
    };
    if (!star(x) || !star(y)) {
        return false;
    }
    for (auto& node : x.nodes()) {
        if (x.in_degree(node) + x.out_degree(node) == 0) {
            return false;
        }
    }
    for (auto& node : y.nodes()) {
        if (y.in_degree(node) + y.out_degree(node) == 0) {
            return false;
        }
    }
    std::unordered_set<const data_flow::Memlet*> matched;
    for (auto& edge : x.edges()) {
        bool found = false;
        for (auto& other : y.edges()) {
            if (!matched.contains(&other) && same_edge(edge, other)) {
                matched.insert(&other);
                found = true;
                break;
            }
        }
        if (!found) {
            return false;
        }
    }
    return true;
}

class BranchVisitor : public visitor::StructuredSDFGVisitor {
public:
    using StructuredSDFGVisitor::StructuredSDFGVisitor;

    bool accept(structured_control_flow::IfElse& branch) override {
        if (branch.size() < 2 || !branch.is_complete()) {
            return false;
        }
        auto* parent = dynamic_cast<structured_control_flow::Sequence*>(branch.get_parent());
        if (!parent) {
            return false;
        }
        for (bool after : {false, true}) {
            auto& first = branch.at(0).first;
            if (first.size() == 0) {
                continue;
            }
            auto& candidate = first.at(after ? first.size() - 1 : 0);
            bool equal = true;
            for (size_t i = 1; i < branch.size(); ++i) {
                auto& body = branch.at(i).first;
                if (body.size() == 0 || !same_block(candidate, body.at(after ? body.size() - 1 : 0))) {
                    equal = false;
                    break;
                }
            }
            if (!equal) {
                continue;
            }
            if (!after) {
                auto accesses = analysis_manager_.get<memory::AccessAnalysis>().accesses(candidate);
                auto pointers = memory::uses(builder_.subject(), builder_.subject().root());
                bool writes = false;
                for (auto& [name, use] : accesses) {
                    writes |= use.writes;
                }
                for (size_t i = 0; i < branch.size() && equal; ++i) {
                    for (auto& symbol : symbolic::atoms(branch.at(i).second)) {
                        auto found = accesses.find(symbol->get_name());
                        auto pointer = pointers.find(symbol->get_name());
                        if ((found != accesses.end() && found->second.writes) ||
                            (writes && pointer != pointers.end() && pointer->second.aliased())) {
                            equal = false;
                            break;
                        }
                    }
                }
            }
            if (!equal) {
                continue;
            }
            size_t position = parent->index(branch) + (after ? 1 : 0);
            builder_.move_child(first, after ? first.size() - 1 : 0, *parent, position);
            for (size_t i = 1; i < branch.size(); ++i) {
                auto& body = branch.at(i).first;
                builder_.remove_child(body, after ? body.size() - 1 : 0);
            }
            analysis_manager_.invalidate_all(*parent);
            return true;
        }
        return false;
    }
};

} // namespace

bool CommonBranchCodeMotion::run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    bool changed = false;
    while (BranchVisitor(builder, analysis_manager).visit()) {
        changed = true;
    }
    return changed;
}

} // namespace sdfg::code_motion
