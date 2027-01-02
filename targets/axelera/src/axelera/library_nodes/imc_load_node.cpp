#include "docc/target/axelera/library_nodes/imc_load_node.h"

#include <algorithm>
#include <sdfg/data_flow/data_flow_graph.h>
#include <sdfg/data_flow/pointer_metadata.h>
#include <sdfg/exceptions.h>
#include "operands.h"

namespace docc::target::axelera::library_nodes {

using namespace sdfg;

ImcLoadNode::ImcLoadNode(
    size_t element_id,
    const DebugInfo& debug_info,
    const graph::Vertex vertex,
    data_flow::DataFlowGraph& parent,
    const math::tensor::TensorLayout& layout
)
    : LibraryNode(
          element_id,
          debug_info,
          vertex,
          parent,
          LibraryNodeType_AxeleraImcLoad,
          {},
          {"_imc", "_src"},
          false,
          data_flow::ImplementationType_NONE
      ),
      layout_(layout) {
    if (layout.dims() != 2) {
        throw std::invalid_argument("AxeleraImcLoadNode: the matrix must be 2-dimensional");
    }
}

void ImcLoadNode::validate(const Function& function) const {
    expect_operand(*this, "_imc", types::PrimitiveType::Int8, "AxeleraImcLoadNode");
    expect_operand(*this, "_src", types::PrimitiveType::Int8, "AxeleraImcLoadNode");
}

sdfg::symbolic::SymbolSet ImcLoadNode::symbols() const {
    sdfg::symbolic::SymbolSet symbols;
    layout_.collect_symbols(symbols);
    return symbols;
}

void ImcLoadNode::replace(const sdfg::symbolic::Expression old_expression, const sdfg::symbolic::Expression new_expression) {
    layout_.replace_symbols(old_expression, new_expression);
}

void ImcLoadNode::replace(const sdfg::symbolic::ExpressionMapping& replacements) {
    layout_.replace_symbols(replacements);
}

std::unique_ptr<data_flow::DataFlowNode> ImcLoadNode::
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const {
    return std::make_unique<ImcLoadNode>(element_id, debug_info(), vertex, parent, layout_);
}

std::string ImcLoadNode::toStr() const {
    return "AxeleraImcLoad(" + layout_.toStr() + ")";
}

data_flow::PointerAccessType ImcLoadNode::pointer_access_type(int input_idx) const {
    switch (input_idx) {
        case IMC_INPUT_IDX:
            return data_flow::PointerAccessMeta::create_full_write_only(layout_.total_elements(), true);
        case SRC_INPUT_IDX:
            return data_flow::PointerAccessMeta::create_read_only(layout_, true);
        default:
            return nullptr;
    }
}

nlohmann::json ImcLoadNodeSerializer::serialize(const data_flow::LibraryNode& library_node) {
    auto& node = static_cast<const ImcLoadNode&>(library_node);
    nlohmann::json j;
    j["code"] = std::string(node.code().value());
    j["layout"] = layout_to_json(node.layout());
    return j;
}

data_flow::LibraryNode& ImcLoadNodeSerializer::deserialize(
    const nlohmann::json& j, builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& parent
) {
    return builder.add_library_node<ImcLoadNode>(
        parent,
        serializer::JSONSerializer().json_to_debug_info(j.at("debug_info")),
        math::tensor::TensorLayout::deserialize_from_json(j.at("layout"))
    );
}

} // namespace docc::target::axelera::library_nodes
