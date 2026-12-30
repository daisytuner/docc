#include "docc/qant/dataflow/library_nodes/math/tensor/elementwise_ops/relu_node.h"
#include <sstream>
#include <string>

#include "sdfg/types/type.h"

namespace sdfg {
namespace math {
namespace tensor {

QantReLUNode::QantReLUNode(
    size_t element_id,
    const DebugInfo& debug_info,
    const graph::Vertex vertex,
    data_flow::DataFlowGraph& parent,
    const types::PrimitiveType quantization,
    const std::vector<sdfg::symbolic::Expression>& shape,
    const TensorLayout& layout_x,
    const TensorLayout& layout_y
)
    : ReLUNode(element_id, debug_info, vertex, parent, shape, quantization), layout_x_(layout_x), layout_y_(layout_y) {
    code_ = LibraryNodeType_QantReLU;
};

void QantReLUNode::validate(const Function& function) const {
    // Not calling the ElementWiseDataflowTensorNode validation, it requires the memlets to be tensors
    TensorNode::validate(function);

    auto& graph = this->get_parent();

    if (!graph.in_edge_for_connector(*this, "Y") || !graph.in_edge_for_connector(*this, "X")) {
        throw InvalidSDFGException("QantReLUNode: Inputs 'Y' and 'X' must be connected");
    }
    if (graph.in_degree(*this) != 2) {
        throw InvalidSDFGException("QantReLUNode: Expected exactly 2 inputs (Y, X)");
    }
    if (graph.out_degree(*this) != 0) {
        throw InvalidSDFGException("QantReLUNode: Expected no outputs");
    }

    validate_shape_matches(shape(), layout_y_, "Y");
    validate_shape_matches(shape(), layout_x_, "X");
}

std::string QantReLUNode::toStr() const {
    std::stringstream ss;
    ss << "QantReLU(";
    ss << types::primitive_type_to_string(fixed_quantization());
    ss << ", shape: [";
    for (size_t i = 0; i < shape().size(); ++i) {
        if (i > 0) ss << ", ";
        ss << shape()[i]->__str__();
    }
    ss << "], X: " << layout_x_ << ", Y: " << layout_y_ << ")";
    return ss.str();
}

sdfg::symbolic::SymbolSet QantReLUNode::symbols() const {
    auto syms = ReLUNode::symbols();
    layout_x_.collect_symbols(syms);
    layout_y_.collect_symbols(syms);
    return syms;
}

void QantReLUNode::replace(const sdfg::symbolic::Expression old_expression, const sdfg::symbolic::Expression new_expression) {
    ReLUNode::replace(old_expression, new_expression);
    layout_x_.replace_symbols(old_expression, new_expression);
    layout_y_.replace_symbols(old_expression, new_expression);
}

void QantReLUNode::replace(const sdfg::symbolic::ExpressionMapping& replacements) {
    ReLUNode::replace(replacements);
    layout_x_.replace_symbols(replacements);
    layout_y_.replace_symbols(replacements);
}

sdfg::symbolic::Expression QantReLUNode::flop() const {
    // ReLU performs one comparison operation per element: max(0, x)
    // FLOP count is the total number of elements
    sdfg::symbolic::Expression total_elems = sdfg::symbolic::one();
    for (const auto& dim : shape()) {
        total_elems = sdfg::symbolic::mul(total_elems, dim);
    }
    return total_elems;
}

std::unique_ptr<data_flow::DataFlowNode> QantReLUNode::
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const {
    auto node = std::unique_ptr<QantReLUNode>(new QantReLUNode(
        element_id, this->debug_info(), vertex, parent, fixed_quantization(), this->shape(), layout_x_, layout_y_
    ));
    node->implementation_type() = this->implementation_type();
    return node;
}


} // namespace tensor
} // namespace math
} // namespace sdfg
