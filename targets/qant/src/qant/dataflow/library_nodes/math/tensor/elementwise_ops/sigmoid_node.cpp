#include "docc/qant/dataflow/library_nodes/math/tensor/elementwise_ops/sigmoid_node.h"
#include <sstream>
#include <string>

#include "sdfg/types/type.h"

namespace sdfg {
namespace math {
namespace tensor {

QantSigmoidNode::QantSigmoidNode(
    size_t element_id,
    const DebugInfo& debug_info,
    const graph::Vertex vertex,
    data_flow::DataFlowGraph& parent,
    const types::PrimitiveType quantization,
    const std::vector<sdfg::symbolic::Expression>& shape,
    const TensorLayout& layout_x,
    const TensorLayout& layout_y
)
    : SigmoidNode(element_id, debug_info, vertex, parent, shape, quantization), layout_x_(layout_x),
      layout_y_(layout_y) {
    code_ = LibraryNodeType_QantSigmoid;
};

void QantSigmoidNode::validate(const Function& function) const {
    // Not calling the ElementWiseDataflowTensorNode validation, it requires the memlets to be tensors
    TensorNode::validate(function);

    auto& graph = this->get_parent();

    if (!graph.in_edge_for_connector(*this, "Y") || !graph.in_edge_for_connector(*this, "X")) {
        throw InvalidSDFGException("QantSigmoidNode: Inputs 'Y' and 'X' must be connected");
    }
    if (graph.in_degree(*this) != 2) {
        throw InvalidSDFGException("QantSigmoidNode: Expected exactly 2 inputs (Y, X)");
    }
    if (graph.out_degree(*this) != 0) {
        throw InvalidSDFGException("QantSigmoidNode: Expected no outputs");
    }

    validate_shape_matches(shape(), layout_y_, "Y");
    validate_shape_matches(shape(), layout_x_, "X");
}

std::string QantSigmoidNode::toStr() const {
    std::stringstream ss;
    ss << "QantSigmoid(";
    ss << types::primitive_type_to_string(fixed_quantization());
    ss << ", shape: [";
    for (size_t i = 0; i < shape().size(); ++i) {
        if (i > 0) ss << ", ";
        ss << shape()[i]->__str__();
    }
    ss << "], X: " << layout_x_ << ", Y: " << layout_y_ << ")";
    return ss.str();
}

sdfg::symbolic::SymbolSet QantSigmoidNode::symbols() const {
    auto syms = SigmoidNode::symbols();
    layout_x_.collect_symbols(syms);
    layout_y_.collect_symbols(syms);
    return syms;
}

void QantSigmoidNode::replace(const sdfg::symbolic::Expression old_expression, const sdfg::symbolic::Expression new_expression) {
    SigmoidNode::replace(old_expression, new_expression);
    layout_x_.replace_symbols(old_expression, new_expression);
    layout_y_.replace_symbols(old_expression, new_expression);
}

void QantSigmoidNode::replace(const sdfg::symbolic::ExpressionMapping& replacements) {
    SigmoidNode::replace(replacements);
    layout_x_.replace_symbols(replacements);
    layout_y_.replace_symbols(replacements);
}

sdfg::symbolic::Expression QantSigmoidNode::flop() const {
    auto total_elems = SymEngine::mul(shape());
    return sdfg::symbolic::mul(total_elems, sdfg::symbolic::integer(2)); // per elem: 1 div, 1 exp
}

std::unique_ptr<data_flow::DataFlowNode> QantSigmoidNode::
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const {
    auto node = std::unique_ptr<QantSigmoidNode>(new QantSigmoidNode(
        element_id, this->debug_info(), vertex, parent, fixed_quantization(), this->shape(), layout_x_, layout_y_
    ));
    node->implementation_type() = this->implementation_type();
    return node;
}


} // namespace tensor
} // namespace math
} // namespace sdfg
