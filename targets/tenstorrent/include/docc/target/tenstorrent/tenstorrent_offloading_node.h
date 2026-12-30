#pragma once
#include "docc/target/tenstorrent/ttnn/dispatcher.h"

#include "sdfg/codegen/dispatchers/block_dispatcher.h"
#include "sdfg/serializer/json_serializer.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/targets/offloading/data_offloading_node.h"

namespace sdfg {
namespace tenstorrent {

inline data_flow::LibraryNodeCode LibraryNodeType_Tenstorrent_Offloading("TTOffloading");

class TTDataOffloadingNode : public offloading::DataOffloadingNode {
    friend class sdfg::builder::SDFGBuilder;
    friend class sdfg::builder::StructuredSDFGBuilder;

private:
    bool blocking_;
    symbolic::Expression page_size_;
    int cq_no_;
    std::string device_handle_;

public:
    TTDataOffloadingNode(
        size_t element_id,
        const DebugInfo& debug_info,
        const graph::Vertex vertex,
        data_flow::DataFlowGraph& parent,
        offloading::DataTransferDirection transfer_direction,
        offloading::BufferLifecycle allocation_handling,
        symbolic::Expression size,
        bool blocking,
        std::string device_handle,
        symbolic::Expression page_size,
        int cq_no = 0
    );

    enum class Layout { Flat, Tiled };
    Layout layout = Layout::Flat;
    symbolic::MultiExpression shape;
    types::PrimitiveType dtype = types::PrimitiveType::UInt8;
    symbolic::Expression row_stride = SymEngine::null;
    symbolic::Expression beta = SymEngine::null;


    TTDataOffloadingNode(
        size_t id,
        const sdfg::DebugInfo& info,
        sdfg::graph::Vertex vertex,
        sdfg::data_flow::DataFlowGraph& parent,
        sdfg::offloading::DataTransferDirection direction,
        sdfg::offloading::BufferLifecycle lifecycle,
        sdfg::symbolic::Expression bytes,
        sdfg::symbolic::MultiExpression shape,
        sdfg::types::PrimitiveType dtype,
        sdfg::symbolic::Expression row_stride = SymEngine::null,
        sdfg::symbolic::Expression beta = SymEngine::null
    );

    void validate(const Function& function) const override;

    virtual bool blocking() const override;
    const symbolic::Expression page_size() const;
    int cq_no() const;
    std::string device_handle() const;

    virtual const symbolic::Expression alloc_size() const override;

    std::unique_ptr<data_flow::DataFlowNode>
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const override;

    symbolic::SymbolSet symbols() const override;

    void replace(const symbolic::Expression old_expression, const symbolic::Expression new_expression) override;

    bool is_compatible_with(const offloading::DataOffloadingNode& other) const override;

    virtual bool is_same_target(const offloading::DataOffloadingNode& other) const override;
};

class TTDataOffloadingNodeDispatcher : public docc::target::tenstorrent::ttnn::TTNNDispatcher {
    void dispatch_tiled(
        codegen::CodegenOutput& out,
        std::vector<codegen::DispatchInput>& inputs,
        std::vector<codegen::DispatchOutput>& outputs
    );

public:
    TTDataOffloadingNodeDispatcher(
        codegen::LanguageExtension& language_extension,
        const Function& function,
        analysis::AnalysisManager& analysis_manager,
        const data_flow::DataFlowGraph& data_flow_graph,
        const data_flow::LibraryNode& node
    );

    static void dispatch_enqueue_read_safe(
        codegen::LanguageExtension& language_extension,
        codegen::PrettyPrinter& stream,
        codegen::PrettyPrinter& globals_stream,
        codegen::CodeSnippetFactory& library_snippet_factory,
        const std::string& src_ptr,
        const std::string& dst_ptr,
        const std::string& dev_handle,
        symbolic::Expression size,
        bool blocking,
        int cq_no = 0
    );

    static void dispatch_enqueue_read_full(
        codegen::PrettyPrinter& stream,
        codegen::PrettyPrinter& globals_stream,
        codegen::CodeSnippetFactory& library_snippet_factory,
        const std::string& src_ptr,
        const std::string& dst_ptr,
        const std::string& dev_handle,
        bool blocking,
        int cq_no = 0
    );

    static void dispatch_enqueue_write_safe(
        codegen::LanguageExtension& language_extension,
        codegen::PrettyPrinter& stream,
        codegen::PrettyPrinter& globals_stream,
        codegen::CodeSnippetFactory& library_snippet_factory,
        const std::string& src_ptr,
        const std::string& dst_ptr,
        const std::string& dev_handle,
        symbolic::Expression size,
        bool blocking,
        int cq_no = 0
    );

    static void dispatch_enqueue_write_full(
        codegen::PrettyPrinter& stream,
        codegen::PrettyPrinter& globals_stream,
        codegen::CodeSnippetFactory& library_snippet_factory,
        const std::string& src_ptr,
        const std::string& dst_ptr,
        const std::string& dev_handle,
        bool blocking,
        int cq_no = 0
    );

    static void dispatch_allocate(
        codegen::PrettyPrinter& stream,
        codegen::PrettyPrinter& globals_stream,
        codegen::CodeSnippetFactory& library_snippet_factory,
        codegen::LanguageExtension& language_extension,
        const std::string& var_name,
        const std::string& device_handle,
        const symbolic::Expression size,
        const symbolic::Expression page_size
    );

    void dispatch_code_with_edges(
        codegen::CodegenOutput& out,
        std::vector<codegen::DispatchInput>& inputs,
        std::vector<codegen::DispatchOutput>& outputs
    ) override;

    virtual codegen::InstrumentationInfo instrumentation_info() const override;
};

class TTDataOffloadingNodeSerializer : public offloading::DataOffloadingNodeSerializer {
public:
    nlohmann::json serialize(const sdfg::data_flow::LibraryNode& library_node) override;

    data_flow::LibraryNode& deserialize(
        const nlohmann::json& j, builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& parent
    ) override;
};

} // namespace tenstorrent
} // namespace sdfg
