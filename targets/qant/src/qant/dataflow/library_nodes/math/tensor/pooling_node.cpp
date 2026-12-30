#include "docc/qant/dataflow/library_nodes/math/tensor/pooling_node.h"
#include <string>

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/symbolic/symbolic.h"

namespace sdfg {
namespace math {
namespace tensor {

QantPoolingNode::QantPoolingNode(
    size_t element_id,
    const DebugInfo& debug_info,
    const graph::Vertex vertex,
    data_flow::DataFlowGraph& parent,
    const types::PrimitiveType quantization,
    PoolingMode mode,
    const std::vector<sdfg::symbolic::Expression>& shape,
    const std::vector<sdfg::symbolic::Expression>& kernel_shape,
    const std::vector<sdfg::symbolic::Expression>& strides,
    const std::vector<sdfg::symbolic::Expression>& pads,
    const std::vector<sdfg::symbolic::Expression>& dilations,
    const TensorLayout& layout_x,
    const TensorLayout& layout_y
)
    : PoolingNode(
          element_id, debug_info, vertex, parent, mode, shape, kernel_shape, strides, pads, dilations, quantization
      ),
      layout_x_(layout_x), layout_y_(layout_y) {
    code_ = LibraryNodeType_QantPooling;
}

void QantPoolingNode::validate(const Function& function) const {
    PoolingNode::validate(function);

    auto& graph = this->get_parent();

    if (!graph.in_edge_for_connector(*this, "Y") || !graph.in_edge_for_connector(*this, "X")) {
        throw InvalidSDFGException("QantPoolingNode: Inputs 'Y' and 'X' must be connected");
    }
    if (graph.in_degree(*this) != 2) {
        throw InvalidSDFGException("QantPoolingNode: Expected exactly 2 inputs (Y, X)");
    }
    if (graph.out_degree(*this) != 0) {
        throw InvalidSDFGException("QantPoolingNode: Expected no outputs");
    }

    if (kernel_shape_.empty()) {
        throw InvalidSDFGException("QantPoolingNode: kernel_shape cannot be empty");
    }

    if (kernel_shape_.size() != 2) {
        throw InvalidSDFGException("QantPoolingNode: only 2D pooling is supported");
    }

    if (shape_.size() != 4) {
        throw InvalidSDFGException("QantPoolingNode: requires 4D input shape [N, C, H, W]");
    }
}

std::string QantPoolingNode::toStr() const {
    std::stringstream ss;
    ss << "QantPooling(mode=" << PoolingNode::mode_to_string(mode_);
    ss << ", shape=[";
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
    ss << "], X: " << layout_x_ << ", Y: " << layout_y_ << ")";
    return ss.str();
}

sdfg::symbolic::SymbolSet QantPoolingNode::symbols() const {
    auto syms = PoolingNode::symbols();
    layout_x_.collect_symbols(syms);
    layout_y_.collect_symbols(syms);
    return syms;
}

void QantPoolingNode::replace(const sdfg::symbolic::Expression old_expression, const sdfg::symbolic::Expression new_expression) {
    PoolingNode::replace(old_expression, new_expression);
    layout_x_.replace_symbols(old_expression, new_expression);
    layout_y_.replace_symbols(old_expression, new_expression);
}

void QantPoolingNode::replace(const sdfg::symbolic::ExpressionMapping& replacements) {
    PoolingNode::replace(replacements);
    layout_x_.replace_symbols(replacements);
    layout_y_.replace_symbols(replacements);
}

sdfg::symbolic::Expression QantPoolingNode::flop() const {
    // Total output elements: N * C * prod(output_spatial_dim(i))
    auto output_elems = sdfg::symbolic::mul(sdfg::symbolic::mul(shape_[0], shape_[1]), output_spatial_volume());

    // Each output element reduces a full kernel window.
    auto kv = kernel_volume();

    switch (mode_) {
        case PoolingMode::Max:
            // max pooling: (kv - 1) comparisons per output element
            return sdfg::symbolic::mul(output_elems, sdfg::symbolic::sub(kv, sdfg::symbolic::one()));
        case PoolingMode::Sum:
            // sum pooling: (kv - 1) additions per output element
            return sdfg::symbolic::mul(output_elems, sdfg::symbolic::sub(kv, sdfg::symbolic::one()));
        case PoolingMode::Avg:
            // avg pooling: (kv - 1) additions + 1 division per output element
            return sdfg::symbolic::mul(output_elems, kv);
        default:
            return sdfg::symbolic::symbol("QantUnknownFlops_Pool_n" + std::to_string(element_id_));
    }
}

std::unique_ptr<data_flow::DataFlowNode> QantPoolingNode::
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const {
    auto node = std::unique_ptr<QantPoolingNode>(new QantPoolingNode(
        element_id,
        this->debug_info(),
        vertex,
        parent,
        fixed_quantization_,
        mode_,
        shape_,
        kernel_shape_,
        strides_,
        pads_,
        dilations_,
        layout_x_,
        layout_y_
    ));
    node->implementation_type() = this->implementation_type();
    return node;
}

nlohmann::json QantPoolingNodeSerializer::serialize(const data_flow::LibraryNode& library_node) {
    const QantPoolingNode& node = static_cast<const QantPoolingNode&>(library_node);
    nlohmann::json j;

    fill_base_values(node, j);
    j["mode"] = PoolingNode::mode_to_string(node.mode());

    node.layout_x().serialize_to_json(j["layout_x"]);
    node.layout_y().serialize_to_json(j["layout_y"]);

    return j;
}

data_flow::LibraryNode& QantPoolingNodeSerializer::deserialize(
    const nlohmann::json& j, builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& parent
) {
    assert(j.contains("mode"));

    auto base = deserialize_base_values(j);
    auto mode = PoolingNode::string_to_mode(j["mode"].get<std::string>());
    auto layout_x = TensorLayout::deserialize_from_json(j.at("layout_x"));
    auto layout_y = TensorLayout::deserialize_from_json(j.at("layout_y"));

    return builder.add_library_node<QantPoolingNode>(
        parent,
        base.debug_info,
        base.quantization,
        mode,
        base.shape,
        base.kernel_shape,
        base.strides,
        base.pads,
        base.dilations,
        layout_x,
        layout_y
    );
}

} // namespace tensor
} // namespace math
} // namespace sdfg
