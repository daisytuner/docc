#include <utility>

#include <sdfg/data_flow/library_nodes/math/tensor/matmul_node.h>

#include "docc/target/tenstorrent/ttnn/dispatcher.h"

namespace docc::target::tenstorrent::ttnn {

using namespace sdfg;

void MatMulDispatcher::dispatch_code_with_edges(
    codegen::CodegenOutput& out,
    std::vector<codegen::DispatchInput>& inputs,
    std::vector<codegen::DispatchOutput>& outputs
) {
    using math::tensor::MatMulNode;
    auto& node = static_cast<const MatMulNode&>(node_);
    // The mapper only accepts row-major or transposed operands
    bool transpose_a = !node.layout_a().has_linear_accesses_no_padding();
    bool transpose_b = !node.layout_b().has_linear_accesses_no_padding();
    require_runtime(out);

    out.stream << "*" << device_handle(inputs.at(MatMulNode::Y_INPUT_IDX)) << " = ::ttnn::matmul(**"
               << device_handle(inputs.at(MatMulNode::A_INPUT_IDX)) << ", **"
               << device_handle(inputs.at(MatMulNode::B_INPUT_IDX)) << ", " << (transpose_a ? "true" : "false") << ", "
               << (transpose_b ? "true" : "false") << ");" << std::endl;
}

} // namespace docc::target::tenstorrent::ttnn
