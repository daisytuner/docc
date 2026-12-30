#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/library_nodes/math/cmath/cmath_node.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/reduce.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/types/type.h"

namespace sdfg {
namespace fp_math {

/// A value in a block under construction: an access node with the subset and base type of the memlet reading it.
struct KernelValue {
    data_flow::AccessNode* node = nullptr;
    data_flow::Subset subset;
    std::shared_ptr<types::IType> base_type;
};

/**
 * @brief Builds the dataflow of one block from expressions.
 *
 * Every operation writes its result to a new transient scalar, so values combine freely, e.g.
 * `store(op(fp_mul, {read("x", {i}), constant(2.0, Double)}, Double), "y", {i})`.
 */
class BlockBuilder {
private:
    builder::StructuredSDFGBuilder& builder_;
    analysis::AnalysisManager& analysis_manager_;
    structured_control_flow::Block& block_;
    DebugInfo debug_info_;
    /// The declarations base_type_of restored, by container.
    std::unordered_map<std::string, std::unique_ptr<types::IType>> declarations_;

    KernelValue result(types::PrimitiveType type);
    void connect(const KernelValue& value, data_flow::CodeNode& node, const std::string& connector);
    /// The base type of a memlet accessing @p container by name: its value type, or its declaration for a pointer, as
    /// declared (FunctionBuilder::declared_type): no analysis runs on the block the builder is still changing.
    const types::IType& base_type_of(const std::string& container);

public:
    /// @param analysis_manager The analysis manager of @p builder's SDFG, whose TypeAnalysis types pointer accesses
    BlockBuilder(
        builder::StructuredSDFGBuilder& builder,
        analysis::AnalysisManager& analysis_manager,
        structured_control_flow::Block& block,
        DebugInfo debug_info
    );

    structured_control_flow::Block& block() {
        return block_;
    }

    /// Reads @p node at @p subset through a memlet of @p base_type.
    KernelValue read(data_flow::AccessNode& node, const data_flow::Subset& subset, const types::IType& base_type);

    /// Reads a scalar container, or the element at @p subset of a pointer container (typed by
    /// analysis::TypeAnalysis::declaration).
    KernelValue read(const std::string& container, const data_flow::Subset& subset = {});

    KernelValue constant(double value, types::PrimitiveType type);

    /// Converts @p value to @p type; a value already of that type is returned as is.
    KernelValue convert(const KernelValue& value, types::PrimitiveType type);

    KernelValue op(data_flow::TaskletCode code, const std::vector<KernelValue>& inputs, types::PrimitiveType type);

    KernelValue
    cmath(math::cmath::CMathFunction function, const std::vector<KernelValue>& inputs, types::PrimitiveType type);

    /// Assigns @p value, converted to the target's element type, to @p node at @p subset.
    void store(
        const KernelValue& value,
        data_flow::AccessNode& node,
        const data_flow::Subset& subset,
        const types::IType& base_type
    );

    /// Assigns @p value to a scalar container, or to the element at @p subset of a pointer container (typed by
    /// analysis::TypeAnalysis::declaration).
    void store(const KernelValue& value, const std::string& container, const data_flow::Subset& subset = {});
};

/**
 * @brief Builds loop nests over transient buffers into a sequence.
 *
 * Buffers are allocated where they are requested, in order, and freed by finish().
 */
class KernelBuilder {
private:
    builder::StructuredSDFGBuilder& builder_;
    analysis::AnalysisManager& analysis_manager_;
    structured_control_flow::Sequence& scope_;
    DebugInfo debug_info_;
    std::vector<std::string> buffers_;

public:
    /// @param analysis_manager The analysis manager of @p builder's SDFG, handed to the blocks
    KernelBuilder(
        builder::StructuredSDFGBuilder& builder,
        analysis::AnalysisManager& analysis_manager,
        structured_control_flow::Sequence& scope,
        DebugInfo debug_info
    );

    builder::StructuredSDFGBuilder& builder() {
        return builder_;
    }

    structured_control_flow::Sequence& scope() {
        return scope_;
    }

    const DebugInfo& debug_info() const {
        return debug_info_;
    }

    /// A new transient scalar.
    std::string scalar(const std::string& prefix, types::PrimitiveType type);

    /// A new transient buffer of @p count elements, allocated in the scope right away.
    std::string buffer(const std::string& prefix, types::PrimitiveType type, const symbolic::Expression& count);

    /// A sequential map counting from zero up to @p bound in @p scope.
    structured_control_flow::StructuredLoop&
    map(structured_control_flow::Sequence& scope, const std::string& prefix, const symbolic::Expression& bound);

    /// A for loop counting from zero up to @p bound in @p scope.
    structured_control_flow::StructuredLoop&
    for_loop(structured_control_flow::Sequence& scope, const std::string& prefix, const symbolic::Expression& bound);

    /// A reduction counting from zero up to @p bound in @p scope, combining into @p accumulator with @p operation.
    structured_control_flow::StructuredLoop& reduce(
        structured_control_flow::Sequence& scope,
        const std::string& prefix,
        const symbolic::Expression& bound,
        structured_control_flow::ReductionOperation operation,
        const std::string& accumulator
    );

    BlockBuilder block(structured_control_flow::Sequence& scope);

    /// Frees all buffers at the end of the scope.
    void finish();
};

} // namespace fp_math
} // namespace sdfg
