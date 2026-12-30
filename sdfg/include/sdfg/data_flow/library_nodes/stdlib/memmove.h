#pragma once

#include "sdfg/data_flow/library_node.h"
#include "sdfg/data_flow/library_nodes/stdlib/stdlib_node.h"

#include "sdfg/codegen/dispatchers/block_dispatcher.h"
#include "sdfg/serializer/json_serializer.h"

namespace sdfg {
namespace stdlib {

inline data_flow::LibraryNodeCode LibraryNodeType_Memmove("Memmove");

class MemmoveNode : public StdlibNode {
private:
    symbolic::Expression count_;

public:
    MemmoveNode(
        size_t element_id,
        const DebugInfo& debug_info,
        const graph::Vertex vertex,
        data_flow::DataFlowGraph& parent,
        const symbolic::Expression count
    );

    const symbolic::Expression count() const;

    void validate(const Function& function) const override;

    symbolic::SymbolSet symbols() const override;

    void replace(const symbolic::Expression old_expression, const symbolic::Expression new_expression) override;

    void replace(const symbolic::ExpressionMapping& replacements) override;

    std::unique_ptr<DataFlowNode>
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const override;

    /// `count` bytes are read from `_src` and all `count` bytes of `_dst` are overwritten.
    data_flow::PointerAccessType pointer_access_type(int input_idx) const override;

    /// @brief Manages memory without interpreting its elements.
    bool is_type_agnostic() const override {
        return true;
    }
};

class MemmoveNodeSerializer : public serializer::LibraryNodeSerializer {
public:
    nlohmann::json serialize(const data_flow::LibraryNode& library_node) override;

    data_flow::LibraryNode& deserialize(
        const nlohmann::json& j, builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& parent
    ) override;
};

class MemmoveNodeDispatcher : public codegen::LibraryNodeDispatcher {
public:
    MemmoveNodeDispatcher(
        codegen::LanguageExtension& language_extension,
        const Function& function,
        analysis::AnalysisManager& analysis_manager,
        const data_flow::DataFlowGraph& data_flow_graph,
        const MemmoveNode& node
    );

    void dispatch_code_with_edges(
        codegen::CodegenOutput& out,
        std::vector<codegen::DispatchInput>& inputs,
        std::vector<codegen::DispatchOutput>& outputs
    ) override;
};

MemmoveNode& add_memmove_node(
    builder::StructuredSDFGBuilder& builder,
    Block& block,
    const std::string& src_ptr,
    const std::string& dst_ptr,
    const symbolic::Expression& count,
    const types::IType& ptr_type,
    DebugInfo debug_info = DebugInfo()
);

std::tuple<Block&, MemmoveNode&> add_memmove_block(
    builder::StructuredSDFGBuilder& builder,
    Sequence& parent,
    const std::string& src_ptr,
    const std::string& dst_ptr,
    const symbolic::Expression& count,
    const types::IType& ptr_type,
    DebugInfo debug_info = DebugInfo()
);

} // namespace stdlib
} // namespace sdfg
