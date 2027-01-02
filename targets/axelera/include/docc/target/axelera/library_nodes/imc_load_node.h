#pragma once

#include <sdfg/data_flow/library_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h>
#include <sdfg/serializer/json_serializer.h>

namespace docc::target::axelera::library_nodes {

using namespace sdfg;

inline data_flow::LibraryNodeCode LibraryNodeType_AxeleraImcLoad("axelera.ImcLoad");

/// Makes the K x N int8 matrix at `_src` (in L1, addressed through @ref layout) resident in the IMC buffer `_imc`.
class ImcLoadNode : public data_flow::LibraryNode {
    math::tensor::TensorLayout layout_;

public:
    static constexpr int IMC_INPUT_IDX = 0;
    static constexpr int SRC_INPUT_IDX = 1;

    ImcLoadNode(
        size_t element_id,
        const DebugInfo& debug_info,
        const graph::Vertex vertex,
        data_flow::DataFlowGraph& parent,
        const math::tensor::TensorLayout& layout
    );

    const math::tensor::TensorLayout& layout() const {
        return layout_;
    }

    void validate(const Function& function) const override;
    sdfg::symbolic::SymbolSet symbols() const override;
    void replace(const sdfg::symbolic::Expression old_expression, const sdfg::symbolic::Expression new_expression) override;
    void replace(const sdfg::symbolic::ExpressionMapping& replacements) override;
    std::unique_ptr<data_flow::DataFlowNode>
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const override;
    std::string toStr() const override;

    data_flow::PointerAccessType pointer_access_type(int input_idx) const override;
};

class ImcLoadNodeSerializer : public serializer::LibraryNodeSerializer {
public:
    nlohmann::json serialize(const data_flow::LibraryNode& library_node) override;
    data_flow::LibraryNode& deserialize(
        const nlohmann::json& j, builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& parent
    ) override;
};

} // namespace docc::target::axelera::library_nodes
