#include "docc/target/tenstorrent/ttnn/mapper.h"

#include <utility>
#include "docc/target/tenstorrent/storage.h"
#include "docc/target/tenstorrent/tenstorrent_offloading_node.h"
#include "sdfg/types/structure.h"
#include "sdfg/types/utils.h"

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


// The result pointer is connector zero for all three tensor node families.
// Reductions keep singleton axes on device even when the host view drops them.
sdfg::symbolic::MultiExpression device_shape(const data_flow::LibraryNode& node, size_t i) {
    if (auto* op = dynamic_cast<const math::tensor::ElementWiseDataflowTensorNode*>(&node)) {
        return op->shape();
    }
    if (auto* op = dynamic_cast<const math::tensor::ReduceNode*>(&node)) {
        auto shape = op->shape();
        if (i == 0 && op->code() != math::tensor::LibraryNodeType_Softmax) {
            for (auto axis : op->normalized_axes()) {
                shape.at(axis) = sdfg::symbolic::one();
            }
        }
        return shape;
    }
    if (auto* gemm = dynamic_cast<const math::blas::GEMMNode*>(&node)) {
        if (i == math::blas::GEMMNode::A_INPUT_IDX) {
            return {gemm->m(), gemm->k()};
        }
        if (i == math::blas::GEMMNode::B_INPUT_IDX) {
            return {gemm->k(), gemm->n()};
        }
        return {gemm->m(), gemm->n()};
    }
    auto& op = static_cast<const math::tensor::MatMulNode&>(node);
    auto& layout = i == 0 ? op.layout_y() : i == 1 ? op.layout_a() : op.layout_b();
    auto shape = layout.shape();
    if (!layout.has_linear_accesses_no_padding()) {
        std::swap(shape[shape.size() - 1], shape[shape.size() - 2]);
    }
    return shape;
}

} // namespace

bool extract_transfers(builder::StructuredSDFGBuilder& builder, data_flow::LibraryNode& node) {
    using namespace offloading;
    auto& graph = node.get_parent();
    auto* block = dyn_cast<structured_control_flow::Block*>(graph.get_parent());
    auto* parent = block ? dyn_cast<structured_control_flow::Sequence*>(block->get_parent()) : nullptr;
    auto edges = graph.in_edges_by_connector(node);
    // Moving a transfer across another computation in the same block would change its ordering.
    // LLVM lifting can leave an unconnected access for GEMM's in-place output.
    if (!parent || graph.is_a_library_node<data_flow::LibraryNode>() != &node || graph.edges().size() != edges.size()) {
        return false;
    }
    for (auto* edge : edges) {
        if (!edge || !dynamic_cast<const data_flow::AccessNode*>(&edge->src()) || graph.out_degree(edge->src()) != 1 ||
            !edge->subset().empty()) {
            return false;
        }
    }
    auto* gemm = dynamic_cast<const math::blas::GEMMNode*>(&node);
    bool accumulate = false;
    sdfg::symbolic::Expression runtime_beta = SymEngine::null;
    if (gemm) {
        auto* beta = edges.at(math::blas::GEMMNode::BETA_INPUT_IDX);
        if (!dynamic_cast<const data_flow::ConstantNode*>(&beta->src())) {
            runtime_beta = sdfg::symbolic::symbol(static_cast<const data_flow::AccessNode&>(beta->src()).data());
        }
        accumulate = !beta->is_src_constant(0.0);
        edges.resize(3); // Alpha and beta remain host scalars.
    }
    for (size_t i = 0; i < edges.size(); ++i) {
        bool result = i == (gemm ? math::blas::GEMMNode::C_INPUT_IDX : 0);
        auto& access = const_cast<data_flow::AccessNode&>(static_cast<const data_flow::AccessNode&>(edges[i]->src()));
        auto shape = device_shape(node, i);
        sdfg::symbolic::Expression stride = SymEngine::null;
        if (gemm) {
            auto ld = i == 0 ? gemm->lda() : i == 1 ? gemm->ldb() : gemm->ldc();
            if (!sdfg::symbolic::eq(ld, shape.back())) {
                stride = ld;
            }
        }
        auto dtype = gemm ? gemm->scalar_primitive() : edges[i]->base_type().primitive_type();
        types::Pointer host{types::Scalar(dtype)};
        auto bytes = types::get_contiguous_element_size(host);
        for (auto& dim : shape) {
            bytes = sdfg::symbolic::mul(bytes, dim);
        }
        types::Pointer device{types::Structure("std::optional<::ttnn::Tensor>")};
        device.storage_type(types::StorageType(sdfg::tenstorrent::StorageType_Tenstorrent_DRAM.value(), bytes));
        auto name = builder.find_new_name("_ttnn_device");
        builder.add_container(name, device);
        auto& before = builder.add_block_before(*parent, *block, block->debug_info());
        auto& after = builder.add_block_after(*parent, *block, block->debug_info());
        add_offloading_node<sdfg::tenstorrent::TTDataOffloadingNode>(
            builder,
            before,
            access.data(),
            name,
            result && !accumulate ? DataTransferDirection::NONE : DataTransferDirection::H2D,
            BufferLifecycle::ALLOC,
            host,
            device,
            node.debug_info(),
            bytes,
            shape,
            dtype,
            stride,
            result ? runtime_beta : SymEngine::null
        );
        add_offloading_node<sdfg::tenstorrent::TTDataOffloadingNode>(
            builder,
            after,
            access.data(),
            name,
            result ? DataTransferDirection::D2H : DataTransferDirection::NONE,
            BufferLifecycle::FREE,
            host,
            device,
            node.debug_info(),
            bytes,
            shape,
            dtype,
            stride
        );
        access.data(name);
    }
    return true;
}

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

    if (mappable && extract_transfers(builder, node)) {
        node.set_implementation_type(sdfg::tenstorrent::ImplementationType_TTNN);
        return true;
    }
    return false;
}

} // namespace docc::target::tenstorrent::ttnn
