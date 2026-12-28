#include <string>
#include <unordered_map>

#include <sdfg/data_flow/library_nodes/math/tensor/elementwise_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/abs_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/add_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/div_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/erf_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/exp_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/gelu_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/logical_not_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/maximum_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/minimum_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/mul_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/pow_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/relu_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/rsqrt_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/sigmoid_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/sqrt_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/sub_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/tanh_node.h>

#include "docc/target/tenstorrent/ttnn/dispatcher.h"

namespace docc::target::tenstorrent::ttnn {

using namespace sdfg;

const char* elementwise_op(const data_flow::LibraryNode& node) {
    using namespace math::tensor;
    static const std::unordered_map<std::string, const char*> ops = {
        {LibraryNodeType_Abs.value(), "::ttnn::abs"},
        {LibraryNodeType_Exp.value(), "::ttnn::exp"},
        {LibraryNodeType_Erf.value(), "::ttnn::erf"},
        {LibraryNodeType_Sqrt.value(), "::ttnn::sqrt"},
        {LibraryNodeType_Rsqrt.value(), "::ttnn::rsqrt"},
        {LibraryNodeType_ReLU.value(), "::ttnn::relu"},
        {LibraryNodeType_Sigmoid.value(), "::ttnn::sigmoid"},
        {LibraryNodeType_Tanh.value(), "::ttnn::tanh"},
        {LibraryNodeType_GELU.value(), "::ttnn::gelu"},
        {LibraryNodeType_LogicalNot.value(), "::ttnn::logical_not"},
        {LibraryNodeType_Add.value(), "::ttnn::add"},
        {LibraryNodeType_Sub.value(), "::ttnn::subtract"},
        {LibraryNodeType_Mul.value(), "::ttnn::multiply"},
        {LibraryNodeType_Div.value(), "::ttnn::divide"},
        {LibraryNodeType_Pow.value(), "::ttnn::pow"},
        {LibraryNodeType_Maximum.value(), "::ttnn::maximum"},
        {LibraryNodeType_Minimum.value(), "::ttnn::minimum"},
    };
    auto op = ops.find(node.code().value());
    return op == ops.end() ? nullptr : op->second;
}

void ElementwiseDispatcher::dispatch_code_with_edges(
    codegen::CodegenOutput& out,
    std::vector<codegen::DispatchInput>& inputs,
    std::vector<codegen::DispatchOutput>& outputs
) {
    auto& node = static_cast<const math::tensor::ElementWiseDataflowTensorNode&>(node_);
    auto type = inputs.at(0).edge.base_type().primitive_type();
    require_runtime(out);

    // inputs.at(0) is the result Y, the others are the operands
    std::string args;
    for (size_t i = 1; i < inputs.size(); ++i) {
        auto name = "__tt_in" + std::to_string(i);
        upload(out, name, inputs.at(i).expr, node.shape(), type);
        args += (i > 1 ? ", " : "") + name;
    }
    if (auto* gelu = dynamic_cast<const math::tensor::GELUNode*>(&node)) {
        args += std::string(", ::ttnn::operations::unary::GeluVariant::") + (gelu->tanh_approx() ? "TANH" : "ACCURATE");
    }
    out.stream << "auto __tt_out = " << elementwise_op(node) << "(" << args << ");" << std::endl;
    download(out, "__tt_out", inputs.at(0).expr, type);
}

} // namespace docc::target::tenstorrent::ttnn
