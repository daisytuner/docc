#include "docc/qant/dataflow/library_nodes/math/tensor/conv_node.h"
#include <string>

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/symbolic/symbolic.h"

namespace sdfg {
namespace math {
namespace tensor {

QantConvNode::QantConvNode(
    size_t element_id,
    const DebugInfo& debug_info,
    const graph::Vertex vertex,
    data_flow::DataFlowGraph& parent,
    const types::PrimitiveType quantization,
    const std::vector<sdfg::symbolic::Expression>& shape,
    const std::vector<sdfg::symbolic::Expression>& kernel_shape,
    const std::vector<sdfg::symbolic::Expression>& strides,
    const std::vector<sdfg::symbolic::Expression>& pads,
    const std::vector<sdfg::symbolic::Expression>& dilations,
    sdfg::symbolic::Expression output_channels,
    sdfg::symbolic::Expression group,
    const TensorLayout& layout_x,
    const TensorLayout& layout_w,
    const TensorLayout& layout_y
)
    : ConvNode(
          element_id,
          debug_info,
          vertex,
          parent,
          shape,
          kernel_shape,
          strides,
          pads,
          dilations,
          output_channels,
          group,
          false,
          quantization
      ),
      layout_x_(layout_x), layout_w_(layout_w), layout_y_(layout_y) {
    code_ = LibraryNodeType_QantConv;
}

void QantConvNode::validate(const Function& function) const {
    ConvNode::validate(function);

    auto& graph = this->get_parent();

    if (!graph.in_edge_for_connector(*this, "Y")) {
        throw InvalidSDFGException("QantConvNode: Required input 'Y' is not connected");
    }
    if (graph.in_degree(*this) != 3) {
        throw InvalidSDFGException("QantConvNode: Expected exactly 3 inputs (Y, X, W)");
    }
    if (graph.out_degree(*this) != 0) {
        throw InvalidSDFGException("QantConvNode: Expected no outputs");
    }
}

std::string QantConvNode::toStr() const {
    std::stringstream ss;
    ss << "QantConv(";
    ss << "shape=[";
    for (size_t i = 0; i < shape_.size(); ++i) {
        if (i > 0) ss << ", ";
        ss << shape_[i]->__str__();
    }
    ss << "], kernel_shape=[";
    for (size_t i = 0; i < kernel_shape_.size(); ++i) {
        if (i > 0) ss << ", ";
        ss << kernel_shape_[i]->__str__();
    }
    ss << "], strides=[";
    for (size_t i = 0; i < strides_.size(); ++i) {
        if (i > 0) ss << ", ";
        ss << strides_[i]->__str__();
    }
    ss << "], pads=[";
    for (size_t i = 0; i < pads_.size(); ++i) {
        if (i > 0) ss << ", ";
        ss << pads_[i]->__str__();
    }
    ss << "], dilations=[";
    for (size_t i = 0; i < dilations_.size(); ++i) {
        if (i > 0) ss << ", ";
        ss << dilations_[i]->__str__();
    }
    ss << "], output_channels=" << output_channels_->__str__();
    ss << ", group=" << group_->__str__();
    ss << ", X: " << layout_x_ << ", W: " << layout_w_ << ", Y: " << layout_y_;
    ss << ")";
    return ss.str();
}

sdfg::symbolic::SymbolSet QantConvNode::symbols() const {
    auto syms = ConvNode::symbols();
    layout_x_.collect_symbols(syms);
    layout_w_.collect_symbols(syms);
    layout_y_.collect_symbols(syms);
    return syms;
}

void QantConvNode::replace(const sdfg::symbolic::Expression old_expression, const sdfg::symbolic::Expression new_expression) {
    ConvNode::replace(old_expression, new_expression);
    layout_x_.replace_symbols(old_expression, new_expression);
    layout_w_.replace_symbols(old_expression, new_expression);
    layout_y_.replace_symbols(old_expression, new_expression);
}

void QantConvNode::replace(const sdfg::symbolic::ExpressionMapping& replacements) {
    ConvNode::replace(replacements);
    layout_x_.replace_symbols(replacements);
    layout_w_.replace_symbols(replacements);
    layout_y_.replace_symbols(replacements);
}

std::unique_ptr<data_flow::DataFlowNode> QantConvNode::
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const {
    auto node = std::unique_ptr<QantConvNode>(new QantConvNode(
        element_id,
        this->debug_info(),
        vertex,
        parent,
        fixed_quantization_,
        shape_,
        kernel_shape_,
        strides_,
        pads_,
        dilations_,
        output_channels_,
        group_,
        layout_x_,
        layout_w_,
        layout_y_
    ));
    node->implementation_type() = this->implementation_type();
    return node;
}

nlohmann::json QantConvNodeSerializer::serialize(const data_flow::LibraryNode& library_node) {
    const QantConvNode& conv_node = static_cast<const QantConvNode&>(library_node);
    nlohmann::json j;

    fill_base_values(conv_node, j);

    serializer::JSONSerializer serializer;
    j["output_channels"] = serializer.expression(conv_node.output_channels());
    j["group"] = serializer.expression(conv_node.group());

    conv_node.layout_x().serialize_to_json(j["layout_x"]);
    conv_node.layout_w().serialize_to_json(j["layout_w"]);
    conv_node.layout_y().serialize_to_json(j["layout_y"]);

    return j;
}

data_flow::LibraryNode& QantConvNodeSerializer::deserialize(
    const nlohmann::json& j, builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& parent
) {
    auto base = deserialize_base_values(j);

    sdfg::symbolic::Expression output_channels = sdfg::symbolic::one();
    if (j.contains("output_channels")) {
        output_channels = sdfg::symbolic::parse(j["output_channels"].get<std::string>());
    }

    sdfg::symbolic::Expression group = sdfg::symbolic::one();
    if (j.contains("group")) {
        group = sdfg::symbolic::parse(j["group"].get<std::string>());
    }

    auto layout_x = TensorLayout::deserialize_from_json(j.at("layout_x"));
    auto layout_w = TensorLayout::deserialize_from_json(j.at("layout_w"));
    auto layout_y = TensorLayout::deserialize_from_json(j.at("layout_y"));

    return builder.add_library_node<QantConvNode>(
        parent,
        base.debug_info,
        base.quantization,
        base.shape,
        base.kernel_shape,
        base.strides,
        base.pads,
        base.dilations,
        output_channels,
        group,
        layout_x,
        layout_w,
        layout_y
    );
}

} // namespace tensor
} // namespace math
} // namespace sdfg
