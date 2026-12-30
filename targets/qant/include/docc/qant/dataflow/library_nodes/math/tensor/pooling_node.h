#pragma once

#include "sdfg/data_flow/library_nodes/math/tensor/pooling_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h"
#include "sdfg/data_flow/library_nodes/math/tensor/tensor_node.h"

#include "sdfg/function.h"
#include "sdfg/serializer/json_serializer.h"
#include "sdfg/types/type.h"

namespace sdfg {
namespace math {
namespace tensor {

inline data_flow::LibraryNodeCode LibraryNodeType_QantPooling("ml::QantPooling");

/**
 * Keeps the layouts of X and Y, as the memlets get linearized to pointers before dispatching.
 */
class QantPoolingNode : public PoolingNode {
    TensorLayout layout_x_;
    TensorLayout layout_y_;

public:
    QantPoolingNode(
        size_t element_id,
        const DebugInfo& debug_info,
        const graph::Vertex vertex,
        data_flow::DataFlowGraph& parent,
        const types::PrimitiveType quantization,
        PoolingMode mode,
        const std::vector<sdfg::symbolic::Expression>& shape,
        const std::vector<sdfg::symbolic::Expression>& kernel_shape,
        const std::vector<sdfg::symbolic::Expression>& strides,
        const std::vector<sdfg::symbolic::Expression>& pads,
        const std::vector<sdfg::symbolic::Expression>& dilations,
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

class QantPoolingNodeSerializer : public SpatialTensorNodeBaseSerializer {
public:
    nlohmann::json serialize(const data_flow::LibraryNode& library_node) override;

    data_flow::LibraryNode& deserialize(
        const nlohmann::json& j, builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& parent
    ) override;
};

} // namespace tensor
} // namespace math
} // namespace sdfg
