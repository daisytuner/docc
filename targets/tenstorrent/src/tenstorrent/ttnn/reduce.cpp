#include <string>
#include <unordered_map>

#include <sdfg/data_flow/library_nodes/math/tensor/reduce_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/reduce_ops/max_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/reduce_ops/mean_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/reduce_ops/min_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/reduce_ops/softmax_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/reduce_ops/std_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/reduce_ops/sum_node.h>

#include "docc/target/tenstorrent/ttnn/dispatcher.h"

namespace docc::target::tenstorrent::ttnn {

using namespace sdfg;

const char* reduce_op(const data_flow::LibraryNode& node) {
    using namespace math::tensor;
    static const std::unordered_map<std::string, const char*> ops = {
        {LibraryNodeType_Sum.value(), "::ttnn::sum"},
        {LibraryNodeType_Mean.value(), "::ttnn::mean"},
        {LibraryNodeType_Max.value(), "::ttnn::max"},
        {LibraryNodeType_Min.value(), "::ttnn::min"},
        {LibraryNodeType_Std.value(), "::ttnn::std"},
        {LibraryNodeType_Softmax.value(), "::ttnn::softmax"},
    };
    auto op = ops.find(node.code().value());
    return op == ops.end() ? nullptr : op->second;
}

void ReduceDispatcher::dispatch_code_with_edges(
    codegen::CodegenOutput& out,
    std::vector<codegen::DispatchInput>& inputs,
    std::vector<codegen::DispatchOutput>& outputs
) {
    using math::tensor::ReduceNode;
    auto& node = static_cast<const ReduceNode&>(node_);
    auto& x = inputs.at(ReduceNode::X_INPUT_IDX);
    auto type = x.edge.base_type().primitive_type();
    auto axes = node.normalized_axes();
    require_runtime(out);

    upload(out, "__tt_x", x.expr, node.shape(), type);
    out.stream << "auto __tt_y = " << reduce_op(node) << "(__tt_x, ";
    if (node.code() == math::tensor::LibraryNodeType_Softmax) {
        out.stream << axes.at(0);
    } else {
        // Keeping the reduced dimensions does not change the order of the result's elements, but avoids rank 0 results
        out.stream << "ttsl::SmallVector<int>{";
        for (size_t i = 0; i < axes.size(); ++i) {
            out.stream << (i > 0 ? ", " : "") << axes.at(i);
        }
        out.stream << "}, true";
        if (node.code() == math::tensor::LibraryNodeType_Std) {
            // The population standard deviation, as StdNode computes it: no Bessel correction
            out.stream << ", std::nullopt, std::nullopt, 1.0f, false";
        }
    }
    out.stream << ");" << std::endl;
    download(out, "__tt_y", inputs.at(ReduceNode::RESULT_PTR_IDX).expr, type);
}

} // namespace docc::target::tenstorrent::ttnn
