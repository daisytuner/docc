#include "sdfg/targets/cuda/blas/dot.h"
#include <sdfg/data_flow/library_nodes/math/blas/dot_node.h>
#include "sdfg/codegen/dispatchers/block_dispatcher.h"
#include "sdfg/data_flow/library_nodes/math/blas/blas_node.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/targets/cuda/blas/utils.h"
#include "sdfg/targets/cuda/cuda.h"
#include "sdfg/targets/cuda/cuda_data_offloading_node.h"

namespace sdfg::cuda::blas {

DotNodeDispatcher_CUBLASWithTransfers::DotNodeDispatcher_CUBLASWithTransfers(
    codegen::LanguageExtension& language_extension,
    const Function& function,
    analysis::AnalysisManager& analysis_manager,
    const data_flow::DataFlowGraph& data_flow_graph,
    const math::blas::DotNode& node
)
    : codegen::LibraryNodeDispatcher(language_extension, function, analysis_manager, data_flow_graph, node) {
}

void DotNodeDispatcher_CUBLASWithTransfers::dispatch_code(
    codegen::PrettyPrinter& stream,
    codegen::PrettyPrinter& globals_stream,
    codegen::CodeSnippetFactory& library_snippet_factory
) {
    auto& dot_node = static_cast<const math::blas::DotNode&>(this->node_);

    library_snippet_factory.add_global("#include <cuda.h>");
    library_snippet_factory.add_global("#include <cublas_v2.h>");

    std::string type2;
    switch (dot_node.precision()) {
        case sdfg::math::blas::BLAS_Precision::s:
            type2 = "S";
            break;
        case sdfg::math::blas::BLAS_Precision::d:
            type2 = "D";
            break;
        default:
            throw std::runtime_error("Invalid precision for CUBLAS DOT node");
    }

    types::Scalar base_type(math::blas::BLAS_Precision_to_primitive_type(dot_node.precision()));
    const symbolic::Expression x_size = symbolic::mul(
        symbolic::add(symbolic::mul(symbolic::sub(dot_node.n(), symbolic::one()), dot_node.incx()), symbolic::one()),
        symbolic::size_of_type(base_type)
    );
    const symbolic::Expression y_size = symbolic::mul(
        symbolic::add(symbolic::mul(symbolic::sub(dot_node.n(), symbolic::one()), dot_node.incy()), symbolic::one()),
        symbolic::size_of_type(base_type)
    );

    const std::string* async_alloc_md = this->function_.metadata_if_exists("cuda_async_alloc");
    const bool async_alloc = async_alloc_md != nullptr && *async_alloc_md == "1";

    stream << "cudaError_t err_cuda;" << std::endl;
    stream << this->language_extension_.primitive_type(base_type.primitive_type()) << " *dx, *dy;" << std::endl;
    dispatch_cuda_malloc(stream, this->language_extension_, "dx", x_size, "err_cuda", async_alloc);
    dispatch_cuda_malloc(stream, this->language_extension_, "dy", y_size, "err_cuda", async_alloc);

    dispatch_cuda_memcpy(
        stream, this->language_extension_, "dx", "__x", x_size, "cudaMemcpyHostToDevice", "err_cuda", async_alloc
    );
    dispatch_cuda_memcpy(
        stream, this->language_extension_, "dy", "__y", y_size, "cudaMemcpyHostToDevice", "err_cuda", async_alloc
    );

    setup_blas_handle(library_snippet_factory, this->language_extension_, async_alloc);
    stream << "cublasStatus_t err;" << std::endl;

    stream << "err = cublas" << type2 << "dot(handle, " << this->language_extension_.expression(dot_node.n())
           << ", dx, " << this->language_extension_.expression(dot_node.incx()) << ", dy, "
           << this->language_extension_.expression(dot_node.incy()) << ", &__out);" << std::endl;
    cublas_error_checking(stream, this->language_extension_, "err");
    check_cuda_kernel_launch_errors(stream, this->language_extension_, false);

    dispatch_cuda_free(stream, this->language_extension_, "dx", "err_cuda", async_alloc);
    dispatch_cuda_free(stream, this->language_extension_, "dy", "err_cuda", async_alloc);
}

codegen::InstrumentationInfo DotNodeDispatcher_CUBLASWithTransfers::instrumentation_info() const {
    return {
        node_.element_id(),
        std::string(node_.element_type()) + ":::" + node_.code().value(),
        TargetType_CUDA,
        codegen::InstrumentationEventType::CUDA,
        analysis::LoopInfo{},
        {}
    };
}

DotNodeDispatcher_CUBLASWithoutTransfers::DotNodeDispatcher_CUBLASWithoutTransfers(
    codegen::LanguageExtension& language_extension,
    const Function& function,
    analysis::AnalysisManager& analysis_manager,
    const data_flow::DataFlowGraph& data_flow_graph,
    const math::blas::DotNode& node
)
    : codegen::LibraryNodeDispatcher(language_extension, function, analysis_manager, data_flow_graph, node) {
}

void DotNodeDispatcher_CUBLASWithoutTransfers::dispatch_code(
    codegen::PrettyPrinter& stream,
    codegen::PrettyPrinter& globals_stream,
    codegen::CodeSnippetFactory& library_snippet_factory
) {
    auto& dot_node = static_cast<const math::blas::DotNode&>(this->node_);
    library_snippet_factory.add_global("#include <cuda.h>");
    library_snippet_factory.add_global("#include <cublas_v2.h>");

    const std::string* async_alloc_md = this->function_.metadata_if_exists("cuda_async_alloc");
    const bool async_alloc = async_alloc_md != nullptr && *async_alloc_md == "1";

    setup_blas_handle(library_snippet_factory, this->language_extension_, async_alloc);

    stream << "cudaError_t err_cuda;" << std::endl;
    stream << "cublasStatus_t err;" << std::endl;

    stream << "err = cublas";
    switch (dot_node.precision()) {
        case sdfg::math::blas::BLAS_Precision::s:
            stream << "S";
            break;
        case sdfg::math::blas::BLAS_Precision::d:
            stream << "D";
            break;
        default:
            throw std::runtime_error("Invalid precision for CUBLAS DOT node");
    }
    stream << "dot(handle, " << this->language_extension_.expression(dot_node.n()) << ", __x, "
           << this->language_extension_.expression(dot_node.incx()) << ", __y, "
           << this->language_extension_.expression(dot_node.incy()) << ", &__out);" << std::endl;

    cublas_error_checking(stream, this->language_extension_, "err");
    check_cuda_kernel_launch_errors(stream, this->language_extension_, false);
}

codegen::InstrumentationInfo DotNodeDispatcher_CUBLASWithoutTransfers::instrumentation_info() const {
    return {
        node_.element_id(),
        std::string(node_.element_type()) + ":::" + node_.code().value(),
        TargetType_CUDA,
        codegen::InstrumentationEventType::CUDA,
        analysis::LoopInfo{},
        {}
    };
}

} // namespace sdfg::cuda::blas
