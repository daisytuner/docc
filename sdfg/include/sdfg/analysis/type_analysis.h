#pragma once

#include <optional>
#include <string>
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
 * Value containers (scalars, arrays, structures) are Homogeneous with their declared type.
 *
 * Rules for consumers:
 * 1. A transformation's legality check and its apply must use the same query.
 * 2. To rewrite existing accesses, use the memlet's own type (types::peel_to_innermost_element of its base type).
 *    Use info() only for decisions that span several memlets.
 * 3. Code that creates new memory (buffers, copies, transfers) uses TypeInfo::canonical and must bail out on
 *    Heterogeneous or Unknown memory unless it works at byte granularity.
 *
 * A TypeAnalysis constructed for a control-flow node sees only the evidence inside that node.
 */
class TypeAnalysis : public Analysis {
private:
    /// @brief One memlet's access to a container's memory.
    struct Evidence {
        /// The type the memory is accessed as: the base type's pointee, or the base type of a value container.
        const types::IType* access;
        /// The accessed leaf element (types::peel_to_innermost_element of the base type).
        const types::IType* leaf;
        bool write;
        size_t element_id;
    };

    std::unordered_map<std::string, std::set<const sdfg::types::IType*>> type_map_;
    structured_control_flow::ControlFlowNode* node_;
    std::unordered_map<std::string, TypeInfo> info_;

    /// @brief Collects the classifying evidence of every container from the memlets under @p node.
    std::unordered_map<std::string, std::vector<Evidence>>
    collect_evidence(structured_control_flow::ControlFlowNode& node) const;

    /// @brief Classifies memory from its evidence (see TypeClass) and picks the canonical element.
    static TypeInfo classify(std::vector<Evidence>& evidence);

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
     * @brief What is known about the memory @p container refers to: the memory a pointer points to, or the storage
     * of a value container.
     * @throws InvalidSDFGException if @p container is not declared
     */
    const TypeInfo& info(const std::string& container) const;

    /// @brief The canonical element of @p container's memory; nullptr unless it is Homogeneous or Pseudo.
    const types::IType* element_type(const std::string& container) const;

    /// @brief The size in bytes of element_type(); null if there is none.
    symbolic::Expression element_size(const std::string& container) const;
};

} // namespace analysis
} // namespace sdfg
