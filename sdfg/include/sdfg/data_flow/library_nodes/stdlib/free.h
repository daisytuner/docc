#pragma once

#include "sdfg/data_flow/library_node.h"
#include "sdfg/data_flow/library_nodes/stdlib/stdlib_node.h"

#include "sdfg/codegen/dispatchers/block_dispatcher.h"
#include "sdfg/serializer/json_serializer.h"

namespace sdfg {
namespace stdlib {

inline data_flow::LibraryNodeCode LibraryNodeType_Free("Free");

class FreeNode : public StdlibNode {
public:
    FreeNode(size_t element_id, const DebugInfo& debug_info, const graph::Vertex vertex, data_flow::DataFlowGraph& parent);

    /// The container @p graph frees, if it holds nothing but a free of one; empty otherwise.
    static std::string released(const data_flow::DataFlowGraph& graph);

    void validate(const Function& function) const override;

    symbolic::SymbolSet symbols() const override;

    std::unique_ptr<DataFlowNode>
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const override;

    /// @brief Manages memory without interpreting its elements.
    bool is_type_agnostic() const override {
        return true;
    }

    void replace(const symbolic::Expression old_expression, const symbolic::Expression new_expression) override;

    void replace(const symbolic::ExpressionMapping& replacements) override;

    data_flow::PointerAccessType pointer_access_type(int input_idx) const override;
};

class FreeNodeSerializer : public serializer::LibraryNodeSerializer {
public:
    nlohmann::json serialize(const data_flow::LibraryNode& library_node) override;

    data_flow::LibraryNode& deserialize(
        const nlohmann::json& j, builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& parent
    ) override;
};

class FreeNodeDispatcher : public codegen::LibraryNodeDispatcher {
public:
    FreeNodeDispatcher(
        codegen::LanguageExtension& language_extension,
        const Function& function,
        analysis::AnalysisManager& analysis_manager,
        const data_flow::DataFlowGraph& data_flow_graph,
        const FreeNode& node
    );

    void dispatch_code_with_edges(
        codegen::CodegenOutput& out,
        std::vector<codegen::DispatchInput>& inputs,
        std::vector<codegen::DispatchOutput>& outputs
    ) override;
};

FreeNode& add_free_node(
    builder::StructuredSDFGBuilder& builder,
    Block& block,
    const std::string& ptr,
    const types::IType& ptr_type,
    DebugInfo debug_info = DebugInfo()
);

std::tuple<Block&, FreeNode&> add_free_block(
    builder::StructuredSDFGBuilder& builder,
    Sequence& parent,
    const std::string& ptr,
    const types::IType& ptr_type,
    DebugInfo debug_info = DebugInfo()
);

} // namespace stdlib
} // namespace sdfg
