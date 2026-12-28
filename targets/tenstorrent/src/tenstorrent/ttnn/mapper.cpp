#include "docc/target/tenstorrent/ttnn/mapper.h"

#include <utility>

#include <sdfg/data_flow/library_nodes/math/tensor/elementwise_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/matmul_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/reduce_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/reduce_ops/softmax_node.h>
#include <sdfg/symbolic/symbolic.h>
#include <sdfg/types/tensor.h>

#include "docc/target/tenstorrent/plugin.h"
#include "docc/target/tenstorrent/ttnn/dispatcher.h"

namespace docc::target::tenstorrent::ttnn {

using namespace sdfg;

namespace {

bool same_shape(const sdfg::symbolic::MultiExpression& a, const sdfg::symbolic::MultiExpression& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (!sdfg::symbolic::eq(a.at(i), b.at(i))) {
            return false;
        }
    }
    return true;
}

/// Whether the connector carries a dense row-major tensor of `shape` with elements of `type`, starting at the pointer
bool is_dense_operand(
    const data_flow::LibraryNode& node,
    const std::string& conn,
    const sdfg::symbolic::MultiExpression& shape,
    types::PrimitiveType type
) {
    auto* edge = node.get_parent().in_edge_for_connector(node, conn);
    if (!edge || edge->base_type().type_id() != types::TypeID::Tensor) {
        return false;
    }
    auto& tensor = static_cast<const types::Tensor&>(edge->base_type());
    return tensor.primitive_type() == type && tensor.layout().has_linear_accesses_no_padding() &&
           same_shape(tensor.shape(), shape);
}

bool can_map_elementwise(const math::tensor::ElementWiseDataflowTensorNode& node) {
    if (!elementwise_op(node) || node.shape().empty()) {
        return false;
    }
    auto* y = node.get_parent().in_edge_for_connector(node, node.inputs().at(0));
    if (!y) {
        return false;
    }
    auto type = y->base_type().primitive_type();
    if (!is_supported_type(type)) {
        return false;
    }
    for (auto& conn : node.inputs()) {
        if (!is_dense_operand(node, conn, node.shape(), type)) {
            return false;
        }
    }
    return true;
}

bool can_map_reduce(const math::tensor::ReduceNode& node) {
    using math::tensor::ReduceNode;
    if (!reduce_op(node) || node.shape().empty() || node.axes().empty()) {
        return false;
    }
    if (node.code() == math::tensor::LibraryNodeType_Softmax && node.axes().size() != 1) {
        return false;
    }
    auto* x = node.get_parent().in_edge_for_connector(node, node.inputs().at(ReduceNode::X_INPUT_IDX));
    if (!x) {
        return false;
    }
    auto type = x->base_type().primitive_type();
    // Softmax keeps the shape of its input
    auto y_shape = node.code() == math::tensor::LibraryNodeType_Softmax ? node.shape() : node.output_shape();
    return is_supported_type(type) &&
           is_dense_operand(node, node.inputs().at(ReduceNode::X_INPUT_IDX), node.shape(), type) &&
           is_dense_operand(node, node.inputs().at(ReduceNode::RESULT_PTR_IDX), y_shape, type);
}

bool is_row_major_or_transposed(const math::tensor::TensorLayout& layout) {
    return layout.dims() >= 2 &&
           (layout.has_linear_accesses_no_padding() || layout.has_transposed_strides_no_padding());
}

bool can_map_matmul(const math::tensor::MatMulNode& node) {
    if (!sdfg::symbolic::is_false(node.accumulate())) {
        return false;
    }
    auto type = node.uniform_quantization(node.get_parent());
    if (!type || !is_supported_type(*type)) {
        return false;
    }
    auto& a = node.layout_a();
    auto& b = node.layout_b();
    if (!is_row_major_or_transposed(a) || !is_row_major_or_transposed(b) ||
        !node.layout_y().has_linear_accesses_no_padding()) {
        return false;
    }
    // TT-NN broadcasts a 2D B over the batch of A, other batch dimensions have to match
    if (b.dims() == 2) {
        return true;
    }
    if (a.dims() != b.dims()) {
        return false;
    }
    for (int i = 0; i < a.dims() - 2; ++i) {
        if (!sdfg::symbolic::eq(a.get_dim(i), b.get_dim(i))) {
            return false;
        }
    }
    return true;
}

} // namespace

bool TTNNMapper::try_map(
    builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager, data_flow::LibraryNode& node
) const {
    if (std::as_const(node).implementation_type() != data_flow::ImplementationType_NONE) {
        return false;
    }

    bool mappable = false;
    if (auto* elementwise = dynamic_cast<math::tensor::ElementWiseDataflowTensorNode*>(&node)) {
        mappable = can_map_elementwise(*elementwise);
    } else if (auto* reduce = dynamic_cast<math::tensor::ReduceNode*>(&node)) {
        mappable = can_map_reduce(*reduce);
    } else if (auto* matmul = dynamic_cast<math::tensor::MatMulNode*>(&node)) {
        mappable = can_map_matmul(*matmul);
    }

    if (mappable) {
        node.set_implementation_type(sdfg::tenstorrent::ImplementationType_TTNN);
    }
    return mappable;
}

} // namespace docc::target::tenstorrent::ttnn
