#pragma once

#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "sdfg/analysis/analysis.h"
#include "sdfg/data_flow/memlet.h"
#include "sdfg/structured_control_flow/control_flow_node.h"
#include "sdfg/structured_sdfg.h"

namespace sdfg {
namespace analysis {

/// @brief How uniformly the memory a container refers to is accessed.
enum class TypeClass {
    /// Every access uses the same type: the same leaf element in the same layout.
    Homogeneous,
    /// The accesses differ, but all leaf elements have the same storage width (types::width_compatible), e.g.
    /// signed and unsigned views, int and float of the same width, or one element seen through different layouts.
    PseudoHeterogeneous,
    /// Leaf elements of different widths, or a structure mixed with anything else.
    Heterogeneous,
    /// No access classifies the memory.
    Unknown,
};

/// @brief What TypeAnalysis knows about the memory a container refers to.
struct TypeInfo {
    TypeClass cls = TypeClass::Unknown;
    /// The leaf element to use for the memory; set only for Homogeneous and PseudoHeterogeneous.
    const types::IType* canonical = nullptr;
    /// Storage width of the leaf element in bits. For Heterogeneous memory: the gcd of all widths, if known.
    std::optional<size_t> element_bits;
    /// True if the memory reachable through pointers stored in this memory (at every further level) is Homogeneous
    /// or PseudoHeterogeneous; vacuously true if no pointer is loaded from or stored to it.
    bool nested_resolved = true;
    /// The pointee of a typed pointer declaration. Reported only; it never affects cls or canonical.
    const types::IType* declared_hint = nullptr;
};

/**
 * @brief Classifies the memory behind each container from how memlets access it.
 *
 * Memlets are the source of truth for pointer contents; declared pointees are only hints. Each memlet contributes
 * evidence for the container it touches:
 * - computational memlets (tasklets and library nodes, both directions) and dereference memlets (for the container
 *   holding the pointer slot) access memory and classify it;
 * - reference memlets only compute addresses and do not classify;
 * - memlets of type-agnostic library nodes (data_flow::LibraryNode::is_type_agnostic) do not classify;
 * - a tasklet reading or writing a pointer container with an empty subset uses the pointer value, not the memory;
 * - memlets with an opaque base type carry no type.
 *
 * Memory is tracked in classes of locations that may alias, built flow-insensitively from reference and dereference
 * memlets (unification, as in Steensgaard's analysis): a pointer copy or address computation `q = &p[s]` puts the
 * memory of `q` and `p` in one class, `q = &x` puts `q`'s memory in the class of `x`'s own storage, and loading or
 * storing a pointer `q` through `p` merges `q`'s memory with the memory the pointers in `p`'s memory point to. A
 * class is classified from the evidence of all its members. Reassigning a pointer merges its targets, which can only
 * make a class less uniform, never hide a conflict.
 *
 * Value containers (scalars, arrays, structures) are Homogeneous with their declared type, and their declaration is
 * evidence for every pointer into them.
 *
 * Rules for consumers:
 * 1. A transformation's legality check and its apply must use the same query.
 * 2. To rewrite existing accesses, use the memlet's own type (types::peel_to_innermost_element of its base type).
 *    Use info() only for decisions that span several memlets.
 * 3. Code that creates new memory (buffers, copies, transfers) uses TypeInfo::canonical and must bail out on
 *    Heterogeneous or Unknown memory unless it works at byte granularity.
 *
 * 4. A scoped query sees only the evidence inside the scope, but uses the aliases of the whole function.
 *
 * A TypeAnalysis constructed for a control-flow node sees only the memlets inside that node.
 */
class TypeAnalysis : public Analysis {
private:
    /// @brief One access to a memory class: a memlet, or the declaration of a value container.
    struct Evidence {
        /// The type the memory is accessed as: the base type's pointee, or the base type of a value container.
        const types::IType* access;
        /// The accessed leaf element (types::peel_to_innermost_element of the base type).
        const types::IType* leaf;
        bool write;
        /// The memlet's element id; 0 for a declaration.
        size_t element_id;
        /// The block of the memlet; nullptr for a declaration, which is visible in every scope.
        const structured_control_flow::ControlFlowNode* block;
    };

    std::unordered_map<std::string, std::set<const sdfg::types::IType*>> type_map_;
    structured_control_flow::ControlFlowNode* node_;

    /// Union-find over memory nodes; each class may have one pointee class.
    std::vector<size_t> parent_;
    std::vector<std::optional<size_t>> pointee_;
    /// The root of every node's class, fixed at the end of build(); no node is created or united afterwards.
    std::vector<size_t> roots_;
    /// The node of each container's own storage (level 0).
    std::unordered_map<std::string, size_t> storage_;
    /// The evidence of each class, keyed by its root.
    std::unordered_map<size_t, std::vector<Evidence>> evidence_;
    /// The info of each value container's own storage, from its declaration.
    std::unordered_map<std::string, TypeInfo> declared_info_;
    /// Results of info(), keyed by scope, container and level.
    mutable std::map<std::tuple<const structured_control_flow::ControlFlowNode*, std::string, size_t>, TypeInfo> cache_;

    size_t new_node();
    /// @brief The root of @p node's class, compressing the path; throws std::logic_error on a cycle.
    size_t find(size_t node);
    /// @brief The class of the memory that pointers stored in @p node point to, created if missing.
    size_t pointee(size_t node);
    /// @brief Merges two classes and, recursively, their pointee classes.
    void unite(size_t a, size_t b);
    /// @brief The node of the memory @p container points to (pointer) or provides (value container).
    size_t memory_of(const std::string& container);

    /// @brief Builds the alias classes and collects the evidence of the memlets under @p node.
    void build(structured_control_flow::ControlFlowNode& node);

    /// @brief The root of @p node's class as of the end of build() (for const queries).
    size_t root(size_t node) const;

    /// @brief Classifies a class from its evidence visible in @p scope (nullptr: everywhere).
    TypeInfo classify_class(size_t root, const structured_control_flow::ControlFlowNode* scope) const;

    /// @brief Classifies memory from its evidence (see TypeClass) and picks the canonical element.
    static TypeInfo classify(std::vector<Evidence> evidence);

    /// Union-find over memory nodes; each class may have one pointee class.
    std::vector<size_t> parent_;
    std::vector<std::optional<size_t>> pointee_;
    /// The root of every node's class, fixed at the end of build(); no node is created or united afterwards.
    std::vector<size_t> roots_;
    /// The node of each container's own storage (level 0).
    std::unordered_map<std::string, size_t> storage_;
    /// The evidence of each class, keyed by its root.
    std::unordered_map<size_t, std::vector<Evidence>> evidence_;
    /// The info of each value container's own storage, from its declaration.
    std::unordered_map<std::string, TypeInfo> declared_info_;
    /// Results of info(), keyed by scope, container and level.
    mutable std::map<std::tuple<const structured_control_flow::ControlFlowNode*, std::string, size_t>, TypeInfo> cache_;

    size_t new_node();
    /// @brief The root of @p node's class, compressing the path; throws std::logic_error on a cycle.
    size_t find(size_t node);
    /// @brief The class of the memory that pointers stored in @p node point to, created if missing.
    size_t pointee(size_t node);
    /// @brief Merges two classes and, recursively, their pointee classes.
    void unite(size_t a, size_t b);
    /// @brief The node of the memory @p container points to (pointer) or provides (value container).
    size_t memory_of(const std::string& container);

    /// @brief Builds the alias classes and collects the evidence of the memlets under @p node.
    void build(structured_control_flow::ControlFlowNode& node);

    /// @brief The root of @p node's class as of the end of build() (for const queries).
    size_t root(size_t node) const;

    /// @brief Classifies a class from its evidence visible in @p scope (nullptr: everywhere).
    TypeInfo classify_class(size_t root, const structured_control_flow::ControlFlowNode* scope) const;

    /// @brief Classifies memory from its evidence (see TypeClass) and picks the canonical element.
    static TypeInfo classify(std::vector<Evidence> evidence);

protected:
    void run(analysis::AnalysisManager& analysis_manager) override;

public:
    TypeAnalysis(StructuredSDFG& sdfg);
    TypeAnalysis(StructuredSDFG& sdfg, structured_control_flow::ControlFlowNode* node, AnalysisManager& analysis_manager);

    std::string name() const override {
        return "TypeAnalysis";
    }

    const sdfg::types::IType* get_outer_type(const std::string& container) const;

    /**
     * @brief What is known about the memory @p container refers to.
     *
     * @param container The container
     * @param scope Only evidence inside this node is used (aliases still come from the whole function); nullptr
     * for all evidence
     * @param level The number of pointer indirections from the container's own storage: 0 is the storage itself,
     * 1 the memory a pointer container points to, 2 the memory the pointers stored there point to. Defaults to 1
     * for pointer containers and 0 for value containers, whose level 0 is their declared type.
     * @throws InvalidSDFGException if @p container is not declared
     */
    const TypeInfo& info(
        const std::string& container,
        const structured_control_flow::ControlFlowNode* scope = nullptr,
        std::optional<size_t> level = std::nullopt
    ) const;

    /// @brief The canonical element of @p container's memory; nullptr unless it is Homogeneous or Pseudo.
    const types::IType*
    element_type(const std::string& container, const structured_control_flow::ControlFlowNode* scope = nullptr) const;

    /**
     * @brief element_type(), or for Unknown memory the innermost element of the declared pointee hint.
     *
     * Only for consumers that sized memory from declared pointees before memlet-based classification and must keep
     * those results (ArgumentsAnalysis, argument capture); new code uses element_type().
     */
    const types::IType* element_type_or_hint(
        const std::string& container, const structured_control_flow::ControlFlowNode* scope = nullptr
    ) const;

    /// @brief The size in bytes of element_type(); null if there is none.
    symbolic::Expression
    element_size(const std::string& container, const structured_control_flow::ControlFlowNode* scope = nullptr) const;
};

} // namespace analysis
} // namespace sdfg
