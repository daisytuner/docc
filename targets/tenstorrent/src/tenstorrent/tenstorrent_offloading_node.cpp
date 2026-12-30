#include "docc/target/tenstorrent/tenstorrent_offloading_node.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <nlohmann/json_fwd.hpp>
#include <string>

#include "docc/target/tenstorrent/codegen.h"
#include "docc/target/tenstorrent/plugin.h"
#include "docc/target/tenstorrent/tenstorrent_transfer_arg.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/codegen/code_snippet_factory.h"
#include "sdfg/codegen/dispatchers/block_dispatcher.h"
#include "sdfg/codegen/instrumentation/instrumentation_info.h"
#include "sdfg/codegen/language_extension.h"
#include "sdfg/codegen/utils.h"
#include "sdfg/data_flow/data_flow_graph.h"
#include "sdfg/data_flow/data_flow_node.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/element.h"
#include "sdfg/exceptions.h"
#include "sdfg/function.h"
#include "sdfg/graph/graph.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/targets/offloading/data_offloading_node.h"
#include "symengine/symengine_rcp.h"

namespace sdfg {
namespace tenstorrent {

TTDataOffloadingNode::TTDataOffloadingNode(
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
    int cq_no
)
    : offloading::DataOffloadingNode(
          element_id,
          debug_info,
          vertex,
          parent,
          LibraryNodeType_Tenstorrent_Offloading,
          transfer_direction,
          allocation_handling,
          size
      ),
      blocking_(blocking), page_size_(page_size), cq_no_(cq_no), device_handle_(device_handle) {
}

TTDataOffloadingNode::TTDataOffloadingNode(
    size_t id,
    const DebugInfo& info,
    graph::Vertex vertex,
    data_flow::DataFlowGraph& parent,
    offloading::DataTransferDirection direction,
    offloading::BufferLifecycle lifecycle,
    sdfg::symbolic::Expression bytes,
    sdfg::symbolic::MultiExpression shape,
    types::PrimitiveType dtype,
    sdfg::symbolic::Expression row_stride,
    sdfg::symbolic::Expression beta
)
    : TTDataOffloadingNode(id, info, vertex, parent, direction, lifecycle, bytes, true, "tt_device", SymEngine::null) {
    this->layout = Layout::Tiled;
    this->shape = std::move(shape);
    this->dtype = dtype;
    this->row_stride = row_stride;
    this->beta = beta;
}

void TTDataOffloadingNode::validate(const Function& function) const {
    if (layout == Layout::Tiled &&
        ((!row_stride.is_null() && shape.size() != 2) || !docc::target::tenstorrent::ttnn::is_supported_type(dtype))) {
        throw InvalidSDFGException("Invalid tiled Tenstorrent transfer");
    }
    // Prevent copy-in and free
    if (this->is_h2d() && this->is_free()) {
        throw InvalidSDFGException("TTDataOffloadingNode: Combination copy-in and free is not allowed");
    }

    // Prevent copy-out and alloc
    if (this->is_d2h() && this->is_alloc()) {
        throw InvalidSDFGException("TTDataOffloadingNode: Combination copy-out and alloc is not allowed");
    }
}

bool TTDataOffloadingNode::blocking() const {
    return this->blocking_;
}

const symbolic::Expression TTDataOffloadingNode::page_size() const {
    return this->page_size_;
}

int TTDataOffloadingNode::cq_no() const {
    return this->cq_no_;
}

std::string TTDataOffloadingNode::device_handle() const {
    return this->device_handle_;
}

const symbolic::Expression TTDataOffloadingNode::alloc_size() const {
    if (layout == Layout::Tiled) {
        return this->size();
    }
    auto size = this->size();
    auto page_size = this->page_size();
    return TransferArg::calc_allocated_size(size, page_size);
}

std::unique_ptr<data_flow::DataFlowNode> TTDataOffloadingNode::
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const {
    if (layout == Layout::Tiled) {
        return std::make_unique<TTDataOffloadingNode>(
            element_id,
            debug_info(),
            vertex,
            parent,
            transfer_direction(),
            buffer_lifecycle(),
            size(),
            shape,
            dtype,
            row_stride,
            beta
        );
    }
    return std::make_unique<TTDataOffloadingNode>(
        element_id,
        this->debug_info(),
        vertex,
        parent,
        this->transfer_direction(),
        this->buffer_lifecycle(),
        this->size(),
        this->blocking(),
        this->device_handle(),
        this->page_size(),
        this->cq_no()
    );
}

bool TTDataOffloadingNode::is_compatible_with(const DataOffloadingNode& other) const {
    auto* rhs = dynamic_cast<const TTDataOffloadingNode*>(&other);
    return rhs && layout == rhs->layout && device_handle_ == rhs->device_handle_ && cq_no_ == rhs->cq_no_ &&
           blocking_ == rhs->blocking_ && symbolic::null_safe_eq(page_size_, rhs->page_size_) &&
           sdfg::symbolic::null_safe_eq(row_stride, rhs->row_stride) && sdfg::symbolic::null_safe_eq(beta, rhs->beta) &&
           DataOffloadingNode::is_compatible_with(other) && dtype == rhs->dtype &&
           std::equal(shape.begin(), shape.end(), rhs->shape.begin(), rhs->shape.end(), [](const auto& a, const auto& b) {
               return sdfg::symbolic::eq(a, b);
           });
}

sdfg::symbolic::SymbolSet TTDataOffloadingNode::symbols() const {
    auto result = DataOffloadingNode::symbols();
    auto expressions = shape;
    if (!page_size_.is_null()) {
        expressions.push_back(page_size_);
    }
    if (!row_stride.is_null()) {
        expressions.push_back(row_stride);
    }
    if (!beta.is_null()) {
        expressions.push_back(beta);
    }
    for (auto& dim : expressions) {
        auto atoms = sdfg::symbolic::atoms(dim);
        result.insert(atoms.begin(), atoms.end());
    }
    return result;
}

void TTDataOffloadingNode::replace(sdfg::symbolic::Expression from, sdfg::symbolic::Expression to) {
    DataOffloadingNode::replace(from, to);
    if (!page_size_.is_null()) {
        page_size_ = symbolic::subs(page_size_, from, to);
    }
    if (!row_stride.is_null()) {
        row_stride = sdfg::symbolic::subs(row_stride, from, to);
    }
    if (!beta.is_null()) {
        beta = sdfg::symbolic::subs(beta, from, to);
    }
    for (auto& dim : shape) {
        dim = sdfg::symbolic::subs(dim, from, to);
    }
}

bool TTDataOffloadingNode::is_same_target(const offloading::DataOffloadingNode& other) const {
    auto* other_tt = dynamic_cast<const TTDataOffloadingNode*>(&other);
    return other_tt != nullptr && layout == other_tt->layout && other_tt->device_handle() == this->device_handle();
}

TTDataOffloadingNodeDispatcher::TTDataOffloadingNodeDispatcher(
    codegen::LanguageExtension& language_extension,
    const Function& function,
    analysis::AnalysisManager& analysis_manager,
    const data_flow::DataFlowGraph& data_flow_graph,
    const data_flow::LibraryNode& node
)
    : TTNNDispatcher(language_extension, function, analysis_manager, data_flow_graph, node) {
}

void TTDataOffloadingNodeDispatcher::dispatch_enqueue_read_safe(
    codegen::LanguageExtension& language_extension,
    codegen::PrettyPrinter& stream,
    codegen::PrettyPrinter& globals_stream,
    codegen::CodeSnippetFactory& library_snippet_factory,
    const std::string& src_ptr,
    const std::string& dst_ptr,
    const std::string& dev_handle,
    symbolic::Expression size,
    bool blocking,
    int cq_no
) {
    stream << "__daisy_tt_d2h_transfer(" << std::endl;
    stream << "\t" << dev_handle << ",";
    stream << "\t" << cq_no << "," << std::endl;
    stream << "\t" << src_ptr << ", " << dst_ptr << ", " << std::endl;
    stream << "\t" << language_extension.expression(std::move(size)) << "," << std::endl;
    stream << "\t" << blocking << std::endl;
    stream << ");" << std::endl;

    emit_d2h_transfer_helper_once(language_extension, globals_stream, library_snippet_factory);
}

void TTDataOffloadingNodeDispatcher::dispatch_enqueue_read_full(
    codegen::PrettyPrinter& stream,
    codegen::PrettyPrinter& globals_stream,
    codegen::CodeSnippetFactory& library_snippet_factory,
    const std::string& src_ptr,
    const std::string& dst_ptr,
    const std::string& dev_handle,
    bool blocking,
    int cq_no
) {
    stream << dev_handle << "->mesh_command_queue(" << cq_no << ").enqueue_read_mesh_buffer(" << dst_ptr << ", "
           << src_ptr << ", " << blocking << ");" << std::endl;
}

void TTDataOffloadingNodeDispatcher::dispatch_enqueue_write_safe(
    codegen::LanguageExtension& language_extension,
    codegen::PrettyPrinter& stream,
    codegen::PrettyPrinter& globals_stream,
    codegen::CodeSnippetFactory& library_snippet_factory,
    const std::string& src_ptr,
    const std::string& dst_ptr,
    const std::string& dev_handle,
    symbolic::Expression size,
    bool blocking,
    int cq_no
) {
    stream << "__daisy_tt_h2d_transfer(" << std::endl;
    stream << "\t" << dev_handle << ", " << std::endl;
    stream << "\t" << cq_no << ", " << std::endl;
    stream << "\t" << dst_ptr << ", " << src_ptr << ", " << std::endl;
    stream << "\t" << language_extension.expression(std::move(size)) << "," << std::endl;
    stream << "\t" << blocking << std::endl;
    stream << ");" << std::endl;

    emit_h2d_transfer_helper_once(language_extension, globals_stream, library_snippet_factory);
}

void TTDataOffloadingNodeDispatcher::dispatch_enqueue_write_full(
    codegen::PrettyPrinter& stream,
    codegen::PrettyPrinter& globals_stream,
    codegen::CodeSnippetFactory& library_snippet_factory,
    const std::string& src_ptr,
    const std::string& dst_ptr,
    const std::string& dev_handle,
    bool blocking,
    int cq_no
) {
    stream << dev_handle << "->mesh_command_queue(" << cq_no << ").enqueue_write_mesh_buffer(" << dst_ptr << ", "
           << src_ptr << ", " << blocking << ");" << std::endl;
}

void TTDataOffloadingNodeDispatcher::dispatch_allocate(
    codegen::PrettyPrinter& stream,
    codegen::PrettyPrinter& globals_stream,
    codegen::CodeSnippetFactory& library_snippet_factory,
    codegen::LanguageExtension& language_extension,
    const std::string& var_name,
    const std::string& device_handle,
    const symbolic::Expression size,
    const symbolic::Expression page_size
) {
    stream << var_name << " = tt::tt_metal::distributed::MeshBuffer::create(" << std::endl;
    auto orgIndent = stream.indent();
    stream.setIndent(orgIndent + 4);
    stream << "tt::tt_metal::distributed::ReplicatedBufferConfig{.size = static_cast<tt::tt_metal::DeviceAddr>("
           << language_extension.expression(size) << ")}," << std::endl;
    stream << "tt::tt_metal::distributed::DeviceLocalBufferConfig{" << std::endl;
    stream << "    .page_size = static_cast<tt::tt_metal::DeviceAddr>(" << language_extension.expression(page_size)
           << ")," << std::endl;
    stream << "    .buffer_type = tt::tt_metal::BufferType::DRAM}," << std::endl;
    stream << device_handle << std::endl;
    stream.setIndent(orgIndent);
    stream << ");" << std::endl;
}

void TTDataOffloadingNodeDispatcher::dispatch_code_with_edges(
    codegen::CodegenOutput& out,
    std::vector<codegen::DispatchInput>& inputs,
    std::vector<codegen::DispatchOutput>& outputs
) {
    auto& offloading_node = static_cast<const TTDataOffloadingNode&>(this->node_);

    if (offloading_node.layout == TTDataOffloadingNode::Layout::Tiled) {
        return dispatch_tiled(out, inputs, outputs);
    }
    std::string dev_buf;
    if (offloading_node.is_alloc()) {
        auto& buf = outputs.at(0);
        pre_allocate_output(out, buf, offloading_node.output(0));
        dev_buf = *buf.local_name;
        dispatch_allocate(
            out.stream,
            out.globals_stream,
            out.library_snippet_factory,
            language_extension_,
            dev_buf,
            offloading_node.device_handle(),
            offloading_node.alloc_size(),
            offloading_node.page_size()
        );
    } else {
        dev_buf = inputs.at(offloading_node.dev_ptr_input_idx()).expr;
    }

    if (offloading_node.is_h2d()) {
        dispatch_enqueue_write_safe(
            language_extension_,
            out.stream,
            out.globals_stream,
            out.library_snippet_factory,
            inputs.at(offloading_node.host_ptr_input_idx()).expr,
            dev_buf,
            offloading_node.device_handle(),
            offloading_node.size(),
            offloading_node.blocking(),
            offloading_node.cq_no()
        );
    } else if (offloading_node.is_d2h()) {
        dispatch_enqueue_read_safe(
            language_extension_,
            out.stream,
            out.globals_stream,
            out.library_snippet_factory,
            dev_buf,
            inputs.at(offloading_node.host_ptr_input_idx()).expr,
            offloading_node.device_handle(),
            offloading_node.size(),
            offloading_node.blocking(),
            offloading_node.cq_no()
        );
    }

    if (offloading_node.is_free()) {
        // MeshBuffer is reference counted: releasing the handle deallocates it.
        out.stream << dev_buf << ".reset();" << std::endl;
    }
}

codegen::InstrumentationInfo TTDataOffloadingNodeDispatcher::instrumentation_info() const {
    auto& tt_node = static_cast<const TTDataOffloadingNode&>(node_);
    if (tt_node.is_d2h()) {
        return codegen::InstrumentationInfo(
            node_.element_id(),
            "d2h_transfer",
            TargetType_Tenstorrent,
            codegen::InstrumentationEventType::NONE,
            analysis::LoopInfo{},
            {{"pcie_bytes", language_extension_.expression(tt_node.size())}}
        );
    } else if (tt_node.is_h2d()) {
        return codegen::InstrumentationInfo(
            node_.element_id(),
            "h2d_transfer",
            TargetType_Tenstorrent,
            codegen::InstrumentationEventType::NONE,
            analysis::LoopInfo{},
            {{"pcie_bytes", language_extension_.expression(tt_node.size())}}
        );
    } else {
        return codegen::LibraryNodeDispatcher::instrumentation_info();
    }
}

void TTDataOffloadingNodeDispatcher::dispatch_tiled(
    codegen::CodegenOutput& out,
    std::vector<codegen::DispatchInput>& inputs,
    std::vector<codegen::DispatchOutput>& outputs
) {
    auto& transfer = static_cast<const TTDataOffloadingNode&>(node_);
    require_runtime(out);
    std::string device;
    if (transfer.is_alloc()) {
        pre_allocate_output(out, outputs.at(0), transfer.output(0));
        device = *outputs.at(0).local_name;
        out.stream << device << " = new std::optional<::ttnn::Tensor>();" << std::endl;
    } else {
        device = inputs.at(transfer.dev_ptr_input_idx()).expr;
    }
    if (transfer.has_transfer()) {
        auto host = inputs.at(transfer.host_ptr_input_idx()).expr;
        auto strided = !transfer.row_stride.is_null();
        if (!transfer.beta.is_null()) {
            out.stream << "if (" << language_extension_.expression(transfer.beta) << " != 0) {" << std::endl;
        }
        if (strided) {
            out.stream << "size_t rows = " << language_extension_.expression(transfer.shape[0])
                       << ", cols = " << language_extension_.expression(transfer.shape[1])
                       << ", stride = " << language_extension_.expression(transfer.row_stride) << ";" << std::endl;
            out.stream << "std::vector<" << host_type(transfer.dtype) << "> packed(rows * cols);" << std::endl;
            if (transfer.is_h2d()) {
                out.stream << "for (size_t i=0; i<rows; ++i) std::copy_n(" << host
                           << " + i*stride, cols, packed.data() + i*cols);" << std::endl;
            }
        }
        auto ptr = strided ? "packed.data()" : host;
        if (transfer.is_h2d()) {
            upload(out, "__tt_input", ptr, transfer.shape, transfer.dtype);
            out.stream << "*" << device << " = std::move(__tt_input);" << std::endl;
        } else {
            download(out, "**" + device, ptr, transfer.dtype);
            if (strided) {
                out.stream << "for (size_t i=0; i<rows; ++i) std::copy_n(packed.data() + i*cols, cols, " << host
                           << " + i*stride);" << std::endl;
            }
        }
        if (!transfer.beta.is_null()) {
            out.stream << "}" << std::endl;
        }
    }
    if (transfer.is_free()) {
        out.stream << "delete " << device << ";" << std::endl;
    }
}

nlohmann::json TTDataOffloadingNodeSerializer::serialize(const sdfg::data_flow::LibraryNode& library_node) {
    const auto& node = static_cast<const TTDataOffloadingNode&>(library_node);
    auto j = DataOffloadingNodeSerializer::serialize(library_node);

    j["layout"] = node.layout == TTDataOffloadingNode::Layout::Tiled ? "tiled" : "flat";
    if (node.layout == TTDataOffloadingNode::Layout::Tiled) {
        j["dtype"] = types::primitive_type_to_string(node.dtype);
        j["shape"] = nlohmann::json::array();
        serializer::JSONSerializer serializer;
        if (!node.row_stride.is_null()) {
            j["row_stride"] = serializer.expression(node.row_stride);
        }
        if (!node.beta.is_null()) {
            j["beta"] = serializer.expression(node.beta);
        }
        for (auto& dim : node.shape) {
            j["shape"].push_back(serializer.expression(dim));
        }
    }

    j["blocking"] = node.blocking();
    j["cq_no"] = node.cq_no();
    j["device_handle"] = node.device_handle();
    sdfg::serializer::JSONSerializer serializer;
    if (node.page_size().is_null()) {
        j["page_size"] = nlohmann::json::value_t::null;
    } else {
        j["page_size"] = serializer.expression(node.page_size());
    }

    return j;
}

data_flow::LibraryNode& TTDataOffloadingNodeSerializer::deserialize(
    const nlohmann::json& j, sdfg::builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& parent
) {
    auto code = j["code"].get<std::string>();
    if (code != LibraryNodeType_Tenstorrent_Offloading.value()) {
        throw std::runtime_error("Invalid library node code");
    }

    auto layout = j.value("layout", "flat");
    if (layout == "tiled") {
        sdfg::symbolic::MultiExpression shape;
        for (auto& dim : j.at("shape")) {
            shape.push_back(sdfg::symbolic::parse(dim));
        }
        return deserialize_generic_offload<TTDataOffloadingNode>(
            j,
            builder,
            parent,
            shape,
            types::primitive_type_from_string(j.at("dtype").get<std::string>()),
            j.contains("row_stride") ? sdfg::symbolic::parse(j.at("row_stride")) : SymEngine::null,
            j.contains("beta") ? sdfg::symbolic::parse(j.at("beta")) : SymEngine::null
        );
    }
    if (layout != "flat") {
        throw std::runtime_error("Invalid Tenstorrent buffer layout");
    }
    bool blocking = j.at("blocking").get<bool>();
    int cq_no = j.at("cq_no").get<int>();
    std::string device_handle = j.at("device_handle").get<std::string>();
    symbolic::Expression page_size;
    if (!j.contains("page_size") || j.at("page_size").is_null()) {
        page_size = SymEngine::null;
    } else {
        page_size = symbolic::parse(j.at("page_size"));
    }

    return offloading::DataOffloadingNodeSerializer::deserialize_generic_offload<
        TTDataOffloadingNode>(j, builder, parent, blocking, device_handle, page_size, cq_no);
}

} // namespace tenstorrent
} // namespace sdfg
