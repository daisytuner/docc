#include "docc/qant/passes/remapping_pass.h"
#include "docc/qant/dataflow/library_nodes/math/tensor/conv_node.h"
#include "docc/qant/dataflow/library_nodes/math/tensor/elementwise_ops/relu_node.h"
#include "docc/qant/dataflow/library_nodes/math/tensor/matmul_node.h"
#include "docc/qant/dataflow/library_nodes/math/tensor/pooling_node.h"
#include "docc/qant/passes/remapping_pass.h"
#include "docc/qant/qant.h"

#include "sdfg/analysis/analysis.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/data_flow/library_nodes/math/math.h"
#include "sdfg/data_flow/library_nodes/math/tensor/conv_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/relu_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/pooling_node.h"
#include "sdfg/types/tensor.h"

#include <optional>
#include <stdexcept>

#include "docc/qant/dataflow/library_nodes/math/tensor/elementwise_ops/sigmoid_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/batchnorm_node.h"

namespace sdfg {
namespace passes {

namespace {

/**
 * Layout of the tensor passed into @p conn, if it is a whole tensor that the QANT dispatchers can read as a dense
 * row-major buffer
 */
std::optional<math::tensor::TensorLayout> dense_input_layout(
    const data_flow::DataFlowGraph& dataflow, const data_flow::LibraryNode& node, const std::string& conn
) {
    auto* memlet = dataflow.in_edge_for_connector(node, conn);
    if (!memlet || !memlet->subset().empty() || memlet->base_type().type_id() != types::TypeID::Tensor) {
        return std::nullopt;
    }
    auto& layout = static_cast<const types::Tensor&>(memlet->base_type()).layout();
    if (!layout.has_linear_accesses_no_padding()) {
        return std::nullopt;
    }
    return layout;
}

} // namespace

QantRemapping::QantRemapping(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager)
    : visitor::NonStoppingStructuredSDFGVisitor(builder, analysis_manager) {}

bool QantRemapping::accept(structured_control_flow::Block& node) {
    auto& dataflow = node.dataflow();

    bool made_changes = false;

    for (auto* library_node : dataflow.library_nodes()) {
        data_flow::LibraryNode* new_node = nullptr;

        if (library_node->implementation_type() != data_flow::ImplementationType_NONE &&
            library_node->implementation_type() != math::blas::ImplementationType_BLAS) {
            continue;
        }

        auto& libNode_code = library_node->code();
        if (libNode_code == math::tensor::LibraryNodeType_MatMul.value()) {
            auto* matmul_node = dynamic_cast<math::tensor::MatMulNode*>(library_node);
            auto& layout_a = matmul_node->layout_a();
            auto& layout_b = matmul_node->layout_b();
            auto& layout_y = matmul_node->layout_y();
            if (!layout_a.has_linear_accesses_no_padding() && !layout_a.has_transposed_strides_no_padding() ||
                !layout_b.has_linear_accesses_no_padding() && !layout_b.has_transposed_strides_no_padding() ||
                !layout_y.has_linear_accesses()) {
                if (report_) {
                    report_->transform_impossible("QantMatmul", "non-trivial layout");
                }
                continue; // cannot handle layouts, which we cannot classify into transposed or !transposed
            }
            auto quantization = matmul_node->uniform_quantization(dataflow);
            if (!quantization) {
                if (report_) {
                    report_->transform_impossible("QantMatmul", "mixed types");
                }
                continue;
            }
            new_node = &builder_.add_library_node<math::tensor::QantMatMulNode>(
                node, matmul_node->debug_info(), *quantization, layout_a, layout_b, layout_y
            );
            new_node->implementation_type() = docc::qant::ImplementationType_QANT;
            if (report_) {
                report_->transform_applied("QantMatmul");
            }
        } else if (libNode_code == math::tensor::LibraryNodeType_Conv.value()) {
            auto* conv_node = dynamic_cast<math::tensor::ConvNode*>(library_node);

            // QANT conv_fprop does not support bias — skip if "B" is connected
            bool has_bias = false;
            for (auto& iedge : dataflow.in_edges(*conv_node)) {
                if (iedge.dst_conn() == "B") {
                    has_bias = true;
                    break;
                }
            }
            if (has_bias) {
                if (report_) {
                    report_->transform_impossible("QantConv", "has_bias");
                }
                continue;
            }

            auto layout_x = dense_input_layout(dataflow, *conv_node, "X");
            auto layout_w = dense_input_layout(dataflow, *conv_node, "W");
            auto layout_y = dense_input_layout(dataflow, *conv_node, "Y");
            if (!layout_x || !layout_w || !layout_y) {
                if (report_) {
                    report_->transform_impossible("QantConv", "non-dense tensors");
                }
                continue;
            }

            auto quantization = conv_node->quantization(dataflow);
            new_node = &builder_.add_library_node<math::tensor::QantConvNode>(
                node,
                conv_node->debug_info(),
                quantization,
                conv_node->shape(),
                conv_node->kernel_shape(),
                conv_node->strides(),
                conv_node->pads(),
                conv_node->dilations(),
                conv_node->output_channels(),
                conv_node->group(),
                *layout_x,
                *layout_w,
                *layout_y
            );
            new_node->implementation_type() = docc::qant::ImplementationType_QANT;
            if (report_) {
                report_->transform_applied("QantConv");
            }
        } else if (libNode_code == math::tensor::LibraryNodeType_Pooling.value()) {
            auto* pooling_node = dynamic_cast<math::tensor::PoolingNode*>(library_node);
            auto layout_x = dense_input_layout(dataflow, *pooling_node, "X");
            auto layout_y = dense_input_layout(dataflow, *pooling_node, "Y");
            if (!layout_x || !layout_y) {
                if (report_) {
                    report_->transform_impossible("QantPooling", "non-dense tensors");
                }
                continue;
            }
            auto quantization = pooling_node->quantization(dataflow);
            new_node = &builder_.add_library_node<math::tensor::QantPoolingNode>(
                node,
                pooling_node->debug_info(),
                quantization,
                pooling_node->mode(),
                pooling_node->shape(),
                pooling_node->kernel_shape(),
                pooling_node->strides(),
                pooling_node->pads(),
                pooling_node->dilations(),
                *layout_x,
                *layout_y
            );
            new_node->implementation_type() = docc::qant::ImplementationType_QANT;
            if (report_) {
                report_->transform_applied("QantPooling");
            }
        } else if (libNode_code == math::tensor::LibraryNodeType_ReLU.value()) {
            auto* relu_node = dynamic_cast<math::tensor::ReLUNode*>(library_node);
            auto layout_x = dense_input_layout(dataflow, *relu_node, "X");
            auto layout_y = dense_input_layout(dataflow, *relu_node, "Y");
            if (!layout_x || !layout_y) {
                if (report_) {
                    report_->transform_impossible("QantReLU", "non-dense tensors");
                }
                continue;
            }
            auto quantization = relu_node->quantization(dataflow);
            new_node = &builder_.add_library_node<math::tensor::QantReLUNode>(
                node, relu_node->debug_info(), quantization, relu_node->shape(), *layout_x, *layout_y
            );
            new_node->implementation_type() = docc::qant::ImplementationType_QANT;
            if (report_) {
                report_->transform_applied("QantReLU");
            }
        } else if (libNode_code == math::tensor::LibraryNodeType_Sigmoid.value()) {
            auto* sigmoid_node = dynamic_cast<math::tensor::SigmoidNode*>(library_node);
            auto layout_x = dense_input_layout(dataflow, *sigmoid_node, "X");
            auto layout_y = dense_input_layout(dataflow, *sigmoid_node, "Y");
            if (!layout_x || !layout_y) {
                if (report_) {
                    report_->transform_impossible("QantSigmoid", "non-dense tensors");
                }
                continue;
            }
            auto quantization = sigmoid_node->quantization(dataflow);
            new_node = &builder_.add_library_node<math::tensor::QantSigmoidNode>(
                node, sigmoid_node->debug_info(), quantization, sigmoid_node->shape(), *layout_x, *layout_y
            );
            new_node->implementation_type() = docc::qant::ImplementationType_QANT;
            if (report_) {
                report_->transform_applied("QantSigmoid");
            }
        } else if (libNode_code == sdfg::math::blas::LibraryNodeType_GEMM.value()) {
            auto* gemm_node = dynamic_cast<sdfg::math::blas::GEMMNode*>(library_node);

            gemm_node->implementation_type() = docc::qant::ImplementationType_QANT;
            made_changes = true;
            if (report_) {
                report_->transform_applied("QantGemm");
            }
        } else if (libNode_code == math::tensor::LibraryNodeType_BatchNorm.value()) {
            auto* batchnorm_node = dynamic_cast<math::tensor::BatchNormNode*>(library_node);
            auto quantization = batchnorm_node->primitive_type(dataflow);
            bool supported_type = quantization == types::Float || quantization == types::BFloat;
            // The dispatcher reads all tensors as dense row-major buffers; leave non-contiguous ones (e.g.
            // channels-last batches or strided parameters) to the host for now
            bool dense = batchnorm_node->batch_layout().has_linear_accesses_no_padding();
            for (auto* conn : {"Batch", "E", "Var", "Gamma", "Beta", "B_out"}) {
                dense = dense && dense_input_layout(dataflow, *batchnorm_node, conn).has_value();
            }
            if (!dense) {
                if (report_) {
                    report_->transform_impossible("QantBatchnorm", "non-dense tensors");
                }
                continue;
            }
            if (supported_type && batchnorm_node->batch_layout().dims() == 4) { // only batchnorm2d
                batchnorm_node->implementation_type() = docc::qant::ImplementationType_QANT;
                batchnorm_node->set_quantization(types::BFloat);
                made_changes = true;

                if (report_) {
                    report_->transform_applied("QantBatchnorm");
                }
            } else {
                if (report_) {
                    report_->transform_impossible("QantBatchnorm", "not 2d or not float/bf16");
                }
            }
        } else {
            continue;
        }

        if (!new_node) {
            continue;
        }

        // Collect old edges before modifying the graph
        std::vector<const data_flow::Memlet*> old_edges;
        for (auto& memlet : dataflow.in_edges(*library_node)) {
            old_edges.push_back(&memlet);
        }

        // Re-wire input edges (the tensor nodes have no outputs, Y is an input as well)
        for (auto& memlet : dataflow.in_edges(*library_node)) {
            auto& src = static_cast<data_flow::AccessNode&>(memlet.src());
            builder_.add_computational_memlet(
                node, src, *new_node, memlet.dst_conn(), memlet.subset(), memlet.base_type(), memlet.debug_info()
            );
        }

        // Remove old edges, then old node
        for (auto* edge : old_edges) {
            builder_.remove_memlet(node, *edge);
        }
        builder_.remove_node(node, *library_node);

        made_changes = true;
    }

    return made_changes;
}

} // namespace passes
} // namespace sdfg
