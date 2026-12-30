/**
 * @file relu_node.h
 * @brief ReLU activation node for QANT backend
 *
 * This file defines the QantReLUNode class which implements a ReLU activation
 * operation for the QANT accelerator.
 */

#pragma once

#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/relu_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h"
#include "sdfg/data_flow/library_nodes/math/tensor/tensor_node.h"

#include "sdfg/function.h"

namespace sdfg {
namespace math {
namespace tensor {

inline data_flow::LibraryNodeCode LibraryNodeType_QantReLU("ml::QantReLU");

/**
 * @class QantReLUNode
 * @brief ReLU activation node for QANT backend
 *
 * QantReLUNode represents a ReLU activation operation that is executed on
 * the QANT accelerator using the qant_native_computing_toolkit::ai::relu_fprop API.
 *
 * ## Input Requirements
 * - Input connector "Y": Output tensor with same shape as input
 * - Input connector "X": Input tensor of any shape
 *
 * The layouts of X and Y are kept on the node, as the memlets get linearized to pointers before dispatching.
 *
 * The operation computes: Y = max(0, X) element-wise
 */
class QantReLUNode : public ReLUNode {
    TensorLayout layout_x_;
    TensorLayout layout_y_;

public:
    /**
     * @brief Construct a QANT ReLU node
     * @param element_id Unique element identifier
     * @param debug_info Debug information
     * @param vertex Graph vertex
     * @param parent Parent dataflow graph
     * @param quantization Primitive type for computation (typically BFloat16)
     * @param shape Shape of the input/output tensor
     * @param layout_x Layout of the input tensor
     * @param layout_y Layout of the output tensor
     */
    QantReLUNode(
        size_t element_id,
        const DebugInfo& debug_info,
        const graph::Vertex vertex,
        data_flow::DataFlowGraph& parent,
        const types::PrimitiveType quantization,
        const std::vector<sdfg::symbolic::Expression>& shape,
        const TensorLayout& layout_x,
        const TensorLayout& layout_y
    );

    void validate(const Function& function) const override;
    std::string toStr() const override;

    const TensorLayout& layout_x() const { return layout_x_; }

    const TensorLayout& layout_y() const { return layout_y_; }

    sdfg::symbolic::Expression flop() const override;

    sdfg::symbolic::SymbolSet symbols() const override;

    void replace(const sdfg::symbolic::Expression old_expression, const sdfg::symbolic::Expression new_expression) override;

    void replace(const sdfg::symbolic::ExpressionMapping& replacements) override;

    std::unique_ptr<data_flow::DataFlowNode>
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const override;
};


} // namespace tensor
} // namespace math
} // namespace sdfg
