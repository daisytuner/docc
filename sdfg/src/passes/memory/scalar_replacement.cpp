#include "sdfg/passes/memory/scalar_replacement.h"
#include "sdfg/analysis/type_analysis.h"

#include <map>
#include <vector>

#include "sdfg/analysis/assumptions_analysis.h"
#include "sdfg/analysis/base_user_visitor.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/data_flow/library_nodes/stdlib/alloca.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/memory/pointer_analyzers.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/symbolic/extreme_values.h"
#include "sdfg/types/pointer.h"

namespace sdfg {
namespace passes {

namespace {

/// What the walk found out about a pointer that may become a scalar.
struct Candidate {
    bool replaceable = true;
    /// The allocations and frees of it, which go away, in their blocks.
    std::vector<std::pair<structured_control_flow::Block*, data_flow::LibraryNode*>> lifetime;
    /// The memlets that access its element 0.
    std::vector<data_flow::Memlet*> accesses;
};

/**
 * @brief The scalar a replacement of pointer @p container would take: the element of its memory if every access uses
 * that same element, else nullptr.
 *
 * A replacement retypes every access to the element, which would turn a same-width view (a float slot read as an
 * int) into a value conversion.
 */
const types::IType* element(const analysis::TypeAnalysis& type_analysis, const std::string& container) {
    auto& info = type_analysis.info(container);
    return info.cls == analysis::TypeClass::Homogeneous ? info.canonical : nullptr;
}

/// Classifies the transient pointers to scalars on the events of the pointer analyzers.
struct ReplacementPolicy {
    const StructuredSDFG& sdfg;
    analysis::AssumptionsAnalysis& assumptions;
    const analysis::TypeAnalysis& type_analysis;
    std::map<std::string, Candidate> candidates;

    /// The candidate @p container is, if it is a transient pointer to memory that every access uses as one scalar.
    Candidate* of(const std::string& container) {
        if (auto found = candidates.find(container); found != candidates.end()) {
            return &found->second;
        }
        if (!sdfg.is_transient(container) || sdfg.kind(container) != types::TypeID::Pointer ||
            !dynamic_cast<const types::Scalar*>(element(type_analysis, container))) {
            return nullptr;
        }
        return &candidates[container];
    }

    void reject(const std::string& container) {
        if (auto* candidate = of(container)) {
            candidate->replaceable = false;
        }
    }

    void on_escape(const std::string& container, const structured_control_flow::ControlFlowNode*, const Element*) {
        reject(container);
    }

    void on_ptr_returned(const std::string& container, const structured_control_flow::Return&) {
        reject(container);
    }

    void on_ptr_input_into_lib_node(
        const std::string& container,
        const structured_control_flow::ControlFlowNode* node,
        const data_flow::LibraryNode& library_node,
        const data_flow::PointerAccessType&
    ) {
        auto* candidate = of(container);
        if (!candidate) {
            return;
        }
        auto* block = dynamic_cast<const structured_control_flow::Block*>(node);
        if (!block || !dynamic_cast<const stdlib::FreeNode*>(&library_node)) {
            candidate->replaceable = false;
            return;
        }
        candidate->lifetime.emplace_back(
            const_cast<structured_control_flow::Block*>(block), const_cast<data_flow::LibraryNode*>(&library_node)
        );
    }

    void on_overwrite(
        const std::string& container, const structured_control_flow::ControlFlowNode* node, const Element* user
    ) {
        auto* candidate = of(container);
        if (!candidate) {
            return;
        }
        auto* memlet = dynamic_cast<const data_flow::Memlet*>(user);
        auto* block = dynamic_cast<const structured_control_flow::Block*>(node);
        auto* allocation = memlet ? dynamic_cast<const data_flow::LibraryNode*>(&memlet->src()) : nullptr;
        if (!block || !allocation ||
            (!dynamic_cast<const stdlib::MallocNode*>(allocation) &&
             !dynamic_cast<const stdlib::AllocaNode*>(allocation))) {
            candidate->replaceable = false;
            return;
        }
        candidate->lifetime.emplace_back(
            const_cast<structured_control_flow::Block*>(block), const_cast<data_flow::LibraryNode*>(allocation)
        );
    }

    /// Whether @p index is 0 in every iteration of the loops around @p node, such as the counter of a map of one.
    bool at_zero(const symbolic::Expression& index, const structured_control_flow::ControlFlowNode* node) {
        if (symbolic::eq(index, symbolic::zero())) {
            return true;
        }
        auto& scope = assumptions.get(const_cast<structured_control_flow::ControlFlowNode&>(*node), true);
        return symbolic::is_eq(index, symbolic::zero(), {}, scope);
    }

    void access(
        const std::string& container,
        const structured_control_flow::ControlFlowNode* node,
        const data_flow::Memlet* memlet
    ) {
        auto* candidate = of(container);
        if (!candidate) {
            return;
        }
        auto& subset = memlet->subset();
        if (memlet->type() != data_flow::Computational || !dynamic_cast<const types::Pointer*>(&memlet->base_type()) ||
            subset.size() != 1 || !at_zero(subset.front(), node)) {
            candidate->replaceable = false;
            return;
        }
        candidate->accesses.push_back(const_cast<data_flow::Memlet*>(memlet));
    }

    void on_read_via(
        const std::string& container,
        const structured_control_flow::ControlFlowNode* node,
        const data_flow::Memlet* memlet
    ) {
        access(container, node, memlet);
    }

    void on_write_via(
        const std::string& container,
        const structured_control_flow::ControlFlowNode* node,
        const data_flow::Memlet* memlet
    ) {
        access(container, node, memlet);
    }
};

/// Drives the escape, overwrite and indirect access analyzers over the SDFG in one walk.
class ReplacementVisitor : public analysis::BaseUserVisitor,
                           public memory::PointerEscapeAnalyzer<ReplacementPolicy>,
                           public memory::PointerOverwriteAnalyzer<ReplacementPolicy>,
                           public memory::PointerUsedAnalyzer<ReplacementPolicy> {
public:
    ReplacementVisitor(const StructuredSDFG& sdfg, ReplacementPolicy& policy)
        : memory::PointerEscapeAnalyzer<ReplacementPolicy>(sdfg, policy),
          memory::PointerOverwriteAnalyzer<ReplacementPolicy>(sdfg, policy),
          memory::PointerUsedAnalyzer<ReplacementPolicy>(sdfg, policy) {
    }

    void use_as_src_node(
        const std::string& c,
        const data_flow::AccessNode& n,
        const data_flow::Memlet& e,
        const structured_control_flow::Block& b
    ) override {
        memory::PointerEscapeAnalyzer<ReplacementPolicy>::use_as_src_node(c, n, e, b);
        memory::PointerUsedAnalyzer<ReplacementPolicy>::use_as_src_node(c, n, e, b);
    }
    void use_as_dst_node(
        const std::string& c,
        const data_flow::AccessNode& n,
        const data_flow::Memlet& e,
        const structured_control_flow::Block& b
    ) override {
        memory::PointerOverwriteAnalyzer<ReplacementPolicy>::use_as_dst_node(c, n, e, b);
        memory::PointerUsedAnalyzer<ReplacementPolicy>::use_as_dst_node(c, n, e, b);
    }
    void use_as_return_src(const std::string& c, const structured_control_flow::Return& r) override {
        memory::PointerEscapeAnalyzer<ReplacementPolicy>::use_as_return_src(c, r);
    }
    void use_as_symbol_read(
        const std::string& c,
        const structured_control_flow::ControlFlowNode* n,
        const Element* u,
        SymbolReadLocation loc,
        int loc_index,
        symbolic::Expression expr
    ) override {
        memory::PointerEscapeAnalyzer<ReplacementPolicy>::use_as_symbol_read(c, n, u, loc, loc_index, expr);
    }
    void use_as_symbol_write(
        const symbolic::Symbol& c,
        const structured_control_flow::ControlFlowNode* n,
        const Element* u,
        SymbolWriteLocation loc
    ) override {
        memory::PointerOverwriteAnalyzer<ReplacementPolicy>::use_as_symbol_write(c, n, u, loc);
    }
};

/// Removes @p node and the access nodes only it used from @p block, and the block if nothing is left.
void remove(builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& block, data_flow::LibraryNode& node) {
    auto& graph = block.dataflow();
    std::vector<data_flow::Memlet*> memlets;
    for (auto& memlet : graph.in_edges(node)) {
        memlets.push_back(&memlet);
    }
    for (auto& memlet : graph.out_edges(node)) {
        memlets.push_back(&memlet);
    }
    std::vector<data_flow::DataFlowNode*> ends;
    for (auto* memlet : memlets) {
        ends.push_back(&memlet->src() == &node ? &memlet->dst() : &memlet->src());
        builder.remove_memlet(block, *memlet);
    }
    builder.remove_node(block, node);
    for (auto* end : ends) {
        if (graph.in_degree(*end) == 0 && graph.out_degree(*end) == 0) {
            builder.remove_node(block, *end);
        }
    }
    if (graph.nodes().empty()) {
        auto& parent = static_cast<structured_control_flow::Sequence&>(*block.get_parent());
        builder.remove_child(parent, parent.index(block));
    }
}

} // namespace

bool ScalarReplacement::run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    auto& type_analysis = analysis_manager.get<analysis::TypeAnalysis>();
    ReplacementPolicy policy{sdfg, analysis_manager.get<analysis::AssumptionsAnalysis>(), type_analysis, {}};
    ReplacementVisitor visitor(sdfg, policy);
    visitor.dispatch(sdfg.root());

    // The elements point into declarations and memlets that the replacements change, so copy them first.
    std::map<std::string, std::unique_ptr<types::IType>> elements;
    for (auto& [container, candidate] : policy.candidates) {
        if (candidate.replaceable && !candidate.accesses.empty()) {
            elements[container] = element(type_analysis, container)->clone();
        }
    }

    bool applied = false;
    for (auto& [container, element] : elements) {
        auto& candidate = policy.candidates.at(container);
        for (auto& [block, node] : candidate.lifetime) {
            remove(builder, *block, *node);
        }
        builder.change_type(container, *element);
        for (auto* memlet : candidate.accesses) {
            memlet->set_subset({});
            memlet->set_base_type(*element);
        }
        applied = true;
    }
    if (applied) {
        analysis_manager.invalidate_all();
    }
    return applied;
}

} // namespace passes
} // namespace sdfg
