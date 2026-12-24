#pragma once

#include "sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h"
#include "sdfg/data_flow/library_nodes/math/tensor/tensor_node.h"

#include "sdfg/serializer/json_serializer.h"

namespace sdfg {
namespace math {
namespace tensor {

inline data_flow::LibraryNodeCode LibraryNodeType_DFT("ml::DFT");

/** @brief Batched forward discrete Fourier transform of complex data.
 *
 * Complex numbers are stored as interleaved (real, imaginary) pairs in the last
 * dimension, which therefore must have size 2. The transform runs along the
 * second-to-last dimension of length `L`; all leading dimensions are batch
 * dimensions. The transform is unnormalized:
 *
 *   Y[..., k, :] = sum_{j < L} X[..., j, :] * exp(-2 * pi * i * j * k / L)
 *
 * `L` must be a compile-time constant. The naive expansion computes the O(L^2)
 * sum directly; targets may map the node to dedicated DFT hardware instead.
 */
class DFTNode : public TensorNode {
private:
    TensorLayout y_layout_;
    TensorLayout x_layout_;

public:
    DFTNode(
        size_t element_id,
        const DebugInfo& debug_info,
        const graph::Vertex vertex,
        data_flow::DataFlowGraph& parent,
        const TensorLayout& y_layout,
        const TensorLayout& x_layout,
        const data_flow::ImplementationType& impl_type = data_flow::ImplementationType_NONE
    );

    static int constexpr Y_INPUT_IDX = 0;
    static int constexpr X_INPUT_IDX = 1;

    const TensorLayout& y_layout() const;
    const TensorLayout& x_layout() const;

    /// Length of each transform (second-to-last dimension).
    symbolic::Expression dft_size() const;

    /// Number of independent transforms (product of the batch dimensions).
    symbolic::Expression num_dfts() const;

    void validate(const Function& function) const override;

    symbolic::SymbolSet symbols() const override;

    void replace(const symbolic::Expression old_expression, const symbolic::Expression new_expression) override;

    void replace(const symbolic::ExpressionMapping& replacements) override;

    bool supports_integer_types() const override;

    passes::LibNodeExpander::ExpandOutcome
    expand(passes::LibNodeExpander::ExpandContext& context, structured_control_flow::Block& block) override;

    std::unique_ptr<data_flow::DataFlowNode>
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const override;

    data_flow::PointerAccessType pointer_access_type(int input_idx) const override;
};

class DFTNodeSerializer : public serializer::LibraryNodeSerializer {
public:
    nlohmann::json serialize(const data_flow::LibraryNode& library_node) override;

    data_flow::LibraryNode& deserialize(
        const nlohmann::json& j, builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& parent
    ) override;
};

} // namespace tensor
} // namespace math
} // namespace sdfg
