#include "docc/target/axelera/library_nodes/lane_gather_node.h"

#include <algorithm>
#include <sdfg/data_flow/data_flow_graph.h>
#include <sdfg/data_flow/pointer_metadata.h>
#include <sdfg/exceptions.h>
#include "operands.h"

namespace docc::target::axelera::library_nodes {

using namespace sdfg;

LaneGatherNode::LaneGatherNode(
    size_t element_id,
    const DebugInfo& debug_info,
    const graph::Vertex vertex,
    data_flow::DataFlowGraph& parent,
    int64_t rows,
    int64_t source_row,
    std::vector<int64_t> selection
)
    : LibraryNode(
          element_id,
          debug_info,
          vertex,
          parent,
          LibraryNodeType_AxeleraLaneGather,
          {},
          {"Y", "X"},
          false,
          data_flow::ImplementationType_NONE
      ),
      rows_(rows), source_row_(source_row), selection_(std::move(selection)) {
    if (rows_ <= 0 || source_row_ <= 0 || selection_.empty() || std::ranges::any_of(selection_, [&](auto lane) {
            return lane >= source_row_;
        })) {
        throw std::invalid_argument("AxeleraLaneGatherNode: the selection must pick lanes of the source rows");
    }
}

void LaneGatherNode::validate(const Function& function) const {
    expect_operand(*this, "Y", types::PrimitiveType::Float, "AxeleraLaneGatherNode");
    expect_operand(*this, "X", types::PrimitiveType::Float, "AxeleraLaneGatherNode");
}

sdfg::symbolic::SymbolSet LaneGatherNode::symbols() const {
    return {};
}

void LaneGatherNode::replace(const sdfg::symbolic::Expression old_expression, const sdfg::symbolic::Expression new_expression) {
}

void LaneGatherNode::replace(const sdfg::symbolic::ExpressionMapping& replacements) {
}

std::unique_ptr<data_flow::DataFlowNode> LaneGatherNode::
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const {
    return std::make_unique<LaneGatherNode>(element_id, debug_info(), vertex, parent, rows_, source_row_, selection_);
}

std::string LaneGatherNode::toStr() const {
    return "AxeleraLaneGather(" + std::to_string(rows_) + " rows of " + std::to_string(source_row_) + " -> " +
           std::to_string(target_row()) + ")";
}

data_flow::PointerAccessType LaneGatherNode::pointer_access_type(int input_idx) const {
    switch (input_idx) {
        case Y_INPUT_IDX:
            return data_flow::PointerAccessMeta::create_full_write_only(sdfg::symbolic::integer(rows_ * target_row()), true);
        case X_INPUT_IDX:
            return data_flow::PointerAccessMeta::create_read_only(sdfg::symbolic::integer(rows_ * source_row_), true);
        default:
            return nullptr;
    }
}

nlohmann::json LaneGatherNodeSerializer::serialize(const data_flow::LibraryNode& library_node) {
    auto& node = static_cast<const LaneGatherNode&>(library_node);
    nlohmann::json j;
    j["code"] = std::string(node.code().value());
    j["rows"] = node.rows();
    j["source_row"] = node.source_row();
    j["selection"] = node.selection();
    return j;
}

data_flow::LibraryNode& LaneGatherNodeSerializer::deserialize(
    const nlohmann::json& j, builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& parent
) {
    return builder.add_library_node<LaneGatherNode>(
        parent,
        serializer::JSONSerializer().json_to_debug_info(j.at("debug_info")),
        j.at("rows").get<int64_t>(),
        j.at("source_row").get<int64_t>(),
        j.at("selection").get<std::vector<int64_t>>()
    );
}

} // namespace docc::target::axelera::library_nodes
