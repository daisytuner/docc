#include <utility>

#include <sdfg/data_flow/library_nodes/math/tensor/matmul_node.h>

#include "docc/target/tenstorrent/ttnn/dispatcher.h"

namespace docc::target::tenstorrent::ttnn {

using namespace sdfg;

namespace {

/// The shape of the operand as it lies in memory: transposed operands store their last two dimensions swapped
sdfg::symbolic::MultiExpression stored_shape(const math::tensor::TensorLayout& layout, bool transposed) {
    auto shape = layout.shape();
    if (transposed) {
        std::swap(shape.at(shape.size() - 1), shape.at(shape.size() - 2));
    }
    return shape;
}

} // namespace

void MatMulDispatcher::dispatch_code_with_edges(
    codegen::CodegenOutput& out,
    std::vector<codegen::DispatchInput>& inputs,
    std::vector<codegen::DispatchOutput>& outputs
) {
    using math::tensor::MatMulNode;
    auto& node = static_cast<const MatMulNode&>(node_);
    auto type = node.input_type();
    // The mapper only accepts row-major or transposed operands
    bool transpose_a = !node.layout_a().has_linear_accesses_no_padding();
    bool transpose_b = !node.layout_b().has_linear_accesses_no_padding();
    require_runtime(out);

    upload(out, "__tt_a", inputs.at(MatMulNode::A_INPUT_IDX).expr, stored_shape(node.layout_a(), transpose_a), type);
    upload(out, "__tt_b", inputs.at(MatMulNode::B_INPUT_IDX).expr, stored_shape(node.layout_b(), transpose_b), type);
    out.stream << "auto __tt_y = ::ttnn::matmul(__tt_a, __tt_b, " << (transpose_a ? "true" : "false") << ", "
               << (transpose_b ? "true" : "false") << ");" << std::endl;
    download(out, "__tt_y", inputs.at(MatMulNode::Y_INPUT_IDX).expr, node.output_type());
}

} // namespace docc::target::tenstorrent::ttnn
