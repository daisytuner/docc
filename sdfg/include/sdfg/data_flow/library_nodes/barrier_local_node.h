#pragma once

#include <vector>

#include "sdfg/data_flow/library_node.h"

#include "sdfg/codegen/dispatchers/block_dispatcher.h"
#include "sdfg/serializer/json_serializer.h"

namespace sdfg {

namespace data_flow {

inline LibraryNodeCode LibraryNodeType_BarrierLocal{"barrier_local"};

class BarrierLocalNode : public LibraryNode {
public:
    BarrierLocalNode(size_t element_id, const DebugInfo& debug_info, const graph::Vertex vertex, DataFlowGraph& parent);

    void validate(const Function& function) const override;

    symbolic::SymbolSet symbols() const override;

    /// Not described: nullptr (unknown)
    PointerAccessType pointer_access_type(int input_idx) const override {
        return nullptr;
    }

    std::unique_ptr<DataFlowNode> clone(size_t element_id, const graph::Vertex vertex, DataFlowGraph& parent) const override;

    void replace(const symbolic::Expression old_expression, const symbolic::Expression new_expression) override;

    void replace(const symbolic::ExpressionMapping& replacements) override;
};

class BarrierLocalNodeSerializer : public serializer::LibraryNodeSerializer {
public:
    nlohmann::json serialize(const sdfg::data_flow::LibraryNode& library_node) override;

    data_flow::LibraryNode& deserialize(
        const nlohmann::json& j,
        sdfg::builder::StructuredSDFGBuilder& builder,
        sdfg::structured_control_flow::Block& parent
    ) override;
};


} // namespace data_flow
} // namespace sdfg
