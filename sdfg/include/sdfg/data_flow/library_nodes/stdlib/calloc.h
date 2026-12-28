#pragma once

#include "sdfg/data_flow/library_node.h"
#include "sdfg/data_flow/library_nodes/stdlib/stdlib_node.h"

#include "sdfg/codegen/dispatchers/block_dispatcher.h"
#include "sdfg/serializer/json_serializer.h"

namespace sdfg {
namespace stdlib {

inline data_flow::LibraryNodeCode LibraryNodeType_Calloc("Calloc");

class CallocNode : public StdlibNode {
private:
    symbolic::Expression num_;
    symbolic::Expression size_;

public:
    CallocNode(
        size_t element_id,
        const DebugInfo& debug_info,
        const graph::Vertex vertex,
        data_flow::DataFlowGraph& parent,
        const symbolic::Expression num,
        const symbolic::Expression size
    );

    const symbolic::Expression num() const;

    const symbolic::Expression size() const;

    void validate(const Function& function) const override;

    symbolic::SymbolSet symbols() const override;

    void replace(const symbolic::Expression old_expression, const symbolic::Expression new_expression) override;

    void replace(const symbolic::ExpressionMapping& replacements) override;

    std::unique_ptr<DataFlowNode>
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const override;

    /// @brief Manages memory without interpreting its elements.
    bool is_type_agnostic() const override {
        return true;
    }
};

class CallocNodeSerializer : public serializer::LibraryNodeSerializer {
public:
    nlohmann::json serialize(const data_flow::LibraryNode& library_node) override;

    data_flow::LibraryNode& deserialize(
        const nlohmann::json& j, builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& parent
    ) override;
};

class CallocNodeDispatcher : public codegen::LibraryNodeDispatcher {
public:
    CallocNodeDispatcher(
        codegen::LanguageExtension& language_extension,
        const Function& function,
        analysis::AnalysisManager& analysis_manager,
        const data_flow::DataFlowGraph& data_flow_graph,
        const CallocNode& node
    );

    void dispatch_code(
        codegen::PrettyPrinter& stream,
        codegen::PrettyPrinter& globals_stream,
        codegen::CodeSnippetFactory& library_snippet_factory
    ) override;
};

} // namespace stdlib
} // namespace sdfg
