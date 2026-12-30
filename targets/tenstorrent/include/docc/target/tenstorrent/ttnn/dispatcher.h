#pragma once

#include <string>
#include <vector>

#include <sdfg/codegen/dispatchers/block_dispatcher.h>
#include <sdfg/data_flow/library_node.h>
#include <sdfg/symbolic/symbolic.h>
#include <sdfg/types/type.h>

namespace docc::target::tenstorrent::ttnn {

/// TT-NN function computing the elementwise tensor node, e.g. "::ttnn::add", or nullptr if TT-NN has none.
const char* elementwise_op(const sdfg::data_flow::LibraryNode& node);

/// TT-NN function computing the reduction (or softmax) node, e.g. "::ttnn::sum", or nullptr if TT-NN has none.
const char* reduce_op(const sdfg::data_flow::LibraryNode& node);

/// Whether TT-NN tensors hold elements of this type: Float as FLOAT32, BFloat as BFLOAT16.
bool is_supported_type(sdfg::types::PrimitiveType type);

/**
 * TT-NN compute dispatchers operate on device handles. Transfer nodes own the host copies and handle lifetimes.
 *
 * The generated code runs on the device the Metalium kernels of the process use (daisy_get_tt_device), which it makes
 * the TT-NN default device.
 */
class TTNNDispatcher : public sdfg::codegen::LibraryNodeDispatcher {
public:
    using LibraryNodeDispatcher::LibraryNodeDispatcher;

protected:
    /// Emits, once per generated file, the TT-NN includes and the device and transfer helpers.
    static void require_runtime(sdfg::codegen::CodegenOutput& out);

    /// Tensor lowering casts the handle to a pointer to its logical elements. Use the actual device container.
    std::string device_handle(const sdfg::codegen::DispatchInput& input) const;

    /// Host type of the elements TT-NN reads and writes for elements of `type`.
    static std::string host_type(sdfg::types::PrimitiveType type);

    /// Emits a device tensor `name` of shape `shape` holding the elements at host pointer `ptr`.
    void upload(
        sdfg::codegen::CodegenOutput& out,
        const std::string& name,
        const std::string& ptr,
        const sdfg::symbolic::MultiExpression& shape,
        sdfg::types::PrimitiveType type
    ) const;

    /// Emits copying all elements of device tensor `tensor` to host pointer `ptr`.
    void download(
        sdfg::codegen::CodegenOutput& out,
        const std::string& tensor,
        const std::string& ptr,
        sdfg::types::PrimitiveType type
    ) const;
};

/// Unary and binary elementwise tensor nodes, see elementwise_op.
class ElementwiseDispatcher : public TTNNDispatcher {
public:
    using TTNNDispatcher::TTNNDispatcher;

    void dispatch_code_with_edges(
        sdfg::codegen::CodegenOutput& out,
        std::vector<sdfg::codegen::DispatchInput>& inputs,
        std::vector<sdfg::codegen::DispatchOutput>& outputs
    ) override;
};

/// Reductions and softmax, see reduce_op.
class ReduceDispatcher : public TTNNDispatcher {
public:
    using TTNNDispatcher::TTNNDispatcher;

    void dispatch_code_with_edges(
        sdfg::codegen::CodegenOutput& out,
        std::vector<sdfg::codegen::DispatchInput>& inputs,
        std::vector<sdfg::codegen::DispatchOutput>& outputs
    ) override;
};

/// tensor::MatMul as ttnn::matmul, which also transposes operands with transposed layouts.
class MatMulDispatcher : public TTNNDispatcher {
public:
    using TTNNDispatcher::TTNNDispatcher;

    void dispatch_code_with_edges(
        sdfg::codegen::CodegenOutput& out,
        std::vector<sdfg::codegen::DispatchInput>& inputs,
        std::vector<sdfg::codegen::DispatchOutput>& outputs
    ) override;
};

} // namespace docc::target::tenstorrent::ttnn
