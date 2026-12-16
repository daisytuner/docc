#include "sdfg/targets/cuda/blas/gemm.h"

#include "sdfg/data_flow/library_nodes/math/blas/blas_node.h"
#include "sdfg/data_flow/library_nodes/math/blas/gemm_node.h"
#include "sdfg/targets/cuda/blas/utils.h"
#include "sdfg/targets/cuda/cuda.h"

namespace sdfg::cuda::blas {

GEMMNodeDispatcher_CUBLASWithTransfers::GEMMNodeDispatcher_CUBLASWithTransfers(
    codegen::LanguageExtension& language_extension,
    const Function& function,
    analysis::AnalysisManager& analysis_manager,
    const data_flow::DataFlowGraph& data_flow_graph,
    const math::blas::GEMMNode& node
)
    : codegen::LibraryNodeDispatcher(language_extension, function, analysis_manager, data_flow_graph, node) {
}


void add_guard_clause(
    codegen::PrettyPrinter& stream,
    codegen::LanguageExtension& language_extension,
    const math::blas::GEMMNode& gemm_node
) {
    stream << "if (" << language_extension.expression(gemm_node.m()) << " != 0 && "
           << language_extension.expression(gemm_node.n()) << " != 0 && "
           << language_extension.expression(gemm_node.k()) << " != 0) {" << std::endl;
    stream.setIndent(stream.indent() + 4);
}

void remove_guard_clause(codegen::PrettyPrinter& stream) {
    stream.setIndent(stream.indent() - 4);
    stream << "}" << std::endl;
}

void GEMMNodeDispatcher_CUBLASWithTransfers::dispatch_code(
    codegen::PrettyPrinter& stream,
    codegen::PrettyPrinter& globals_stream,
    codegen::CodeSnippetFactory& library_snippet_factory
) {
    auto& gemm_node = static_cast<const math::blas::GEMMNode&>(this->node_);

    library_snippet_factory.add_global("#include <cuda.h>");
    library_snippet_factory.add_global("#include <cublas_v2.h>");
    library_snippet_factory.add_global("#include <cuda_fp16.h>");

    if (gemm_node.precision() != math::blas::BLAS_Precision::h &&
        gemm_node.precision() != math::blas::BLAS_Precision::s &&
        gemm_node.precision() != math::blas::BLAS_Precision::d) {
        throw std::runtime_error("Invalid precision for CUBLAS GEMM node");
    }
    const types::PrimitiveType prim_type = math::blas::BLAS_Precision_to_primitive_type(gemm_node.precision());
    const std::string type = this->language_extension_.primitive_type(prim_type);

    std::string size_A = "(" + this->language_extension_.expression(symbolic::mul(gemm_node.m(), gemm_node.k())) +
                         ") * sizeof(" + type + ")";

    std::string size_B = "(" + this->language_extension_.expression(symbolic::mul(gemm_node.k(), gemm_node.n())) +
                         ") * sizeof(" + type + ")";

    std::string size_C = "(" + this->language_extension_.expression(symbolic::mul(gemm_node.m(), gemm_node.n())) +
                         ") * sizeof(" + type + ")";

    add_guard_clause(stream, this->language_extension_, gemm_node);

    stream << "cudaError_t err_cuda;" << std::endl;

    stream << type << " *dA, *dB, *dC;" << std::endl;

    stream << "err_cuda = cudaMalloc((void**) &dA, " << size_A << ");" << std::endl;
    cuda_error_checking(stream, this->language_extension_, "err_cuda");
    stream << "err_cuda = cudaMalloc((void**) &dB, " << size_B << ");" << std::endl;
    cuda_error_checking(stream, this->language_extension_, "err_cuda");
    stream << "err_cuda = cudaMalloc((void**) &dC, " << size_C << ");" << std::endl;
    cuda_error_checking(stream, this->language_extension_, "err_cuda");

    stream << "err_cuda = cudaMemcpy(dA, __A, " << size_A << ", cudaMemcpyHostToDevice);" << std::endl;
    cuda_error_checking(stream, this->language_extension_, "err_cuda");
    stream << "err_cuda = cudaMemcpy(dB, __B, " << size_B << ", cudaMemcpyHostToDevice);" << std::endl;
    cuda_error_checking(stream, this->language_extension_, "err_cuda");
    stream << "err_cuda = cudaMemcpy(dC, __C, " << size_C << ", cudaMemcpyHostToDevice);" << std::endl;
    cuda_error_checking(stream, this->language_extension_, "err_cuda");

    setup_blas_handle(library_snippet_factory, this->language_extension_);

    generate_kernel_gemm(stream, this->language_extension_, gemm_node);

    stream << "err_cuda = cudaMemcpy(__C, dC, " << size_C << ", cudaMemcpyDeviceToHost);" << std::endl;
    cuda_error_checking(stream, this->language_extension_, "err_cuda");

    stream << "err_cuda = cudaFree(dA);" << std::endl;
    cuda_error_checking(stream, this->language_extension_, "err_cuda");
    stream << "err_cuda = cudaFree(dB);" << std::endl;
    cuda_error_checking(stream, this->language_extension_, "err_cuda");
    stream << "err_cuda = cudaFree(dC);" << std::endl;
    cuda_error_checking(stream, this->language_extension_, "err_cuda");

    remove_guard_clause(stream);
}

codegen::InstrumentationInfo GEMMNodeDispatcher_CUBLASWithTransfers::instrumentation_info() const {
    return {
        node_.element_id(),
        std::string(node_.element_type()) + ":::" + node_.code().value(),
        TargetType_CUDA,
        codegen::InstrumentationEventType::CUDA,
        analysis::LoopInfo{},
        {}
    };
}

GEMMNodeDispatcher_CUBLASWithoutTransfers::GEMMNodeDispatcher_CUBLASWithoutTransfers(
    codegen::LanguageExtension& language_extension,
    const Function& function,
    analysis::AnalysisManager& analysis_manager,
    const data_flow::DataFlowGraph& data_flow_graph,
    const math::blas::GEMMNode& node
)
    : codegen::LibraryNodeDispatcher(language_extension, function, analysis_manager, data_flow_graph, node) {
}

void GEMMNodeDispatcher_CUBLASWithoutTransfers::dispatch_code(
    codegen::PrettyPrinter& stream,
    codegen::PrettyPrinter& globals_stream,
    codegen::CodeSnippetFactory& library_snippet_factory
) {
    auto& gemm_node = static_cast<const math::blas::GEMMNode&>(this->node_);

    library_snippet_factory.add_global("#include <cuda.h>");
    library_snippet_factory.add_global("#include <cublas_v2.h>");
    library_snippet_factory.add_global("#include <cuda_fp16.h>");

    add_guard_clause(stream, this->language_extension_, gemm_node);

    setup_blas_handle(library_snippet_factory, this->language_extension_);

    generate_kernel_gemm(stream, this->language_extension_, gemm_node);

    remove_guard_clause(stream);
}

void generate_kernel_gemm(
    codegen::PrettyPrinter& stream,
    codegen::LanguageExtension& language_extension,
    const math::blas::GEMMNode& gemm_node
) {
    std::string type;

    switch (gemm_node.precision()) {
        case sdfg::math::blas::BLAS_Precision::s:
            type = "S";
            break;
        case sdfg::math::blas::BLAS_Precision::d:
            type = "D";
            break;
        case sdfg::math::blas::BLAS_Precision::h:
            type = "H";
            break;
        default:
            throw std::runtime_error("Invalid precision for CUBLAS GEMM node");
    }

    auto first_dim = gemm_node.m();
    auto second_dim = gemm_node.n();
    auto first_mat = "A";
    auto second_mat = "B";
    auto ld_first = gemm_node.lda();
    auto ld_second = gemm_node.ldb();
    auto ldc = gemm_node.ldc();
    auto trans_first = gemm_node.trans_a();
    auto trans_second = gemm_node.trans_b();
    if (gemm_node.layout() == sdfg::math::blas::BLAS_Layout::RowMajor) {
        first_dim = gemm_node.n();
        second_dim = gemm_node.m();
        first_mat = "B";
        second_mat = "A";
        ldc = gemm_node.n();
        trans_first = gemm_node.trans_b();
        trans_second = gemm_node.trans_a();
        ld_first = (trans_first == sdfg::math::blas::BLAS_Transpose::No) ? gemm_node.n() : gemm_node.k();
        ld_second = (trans_second == sdfg::math::blas::BLAS_Transpose::No) ? gemm_node.k() : gemm_node.m();
    }

    std::string trans_first_str = (trans_first == sdfg::math::blas::BLAS_Transpose::No) ? "CUBLAS_OP_N" : "CUBLAS_OP_T";
    std::string trans_second_str = (trans_second == sdfg::math::blas::BLAS_Transpose::No) ? "CUBLAS_OP_N"
                                                                                          : "CUBLAS_OP_T";

    std::string prefix = gemm_node.implementation_type() == cuda::ImplementationType_CUDAWithTransfers ? "d" : "__";

    // cublasHgemm expects __half operands. The SDFG types the operands as _Float16, which is
    // bit-identical to __half but a distinct C++ type, so bind correctly-typed locals once.
    std::string alpha_arg = "&__alpha";
    std::string beta_arg = "&__beta";
    std::string a_arg = prefix + first_mat;
    std::string b_arg = prefix + second_mat;
    std::string c_arg = prefix + "C";
    if (gemm_node.precision() == sdfg::math::blas::BLAS_Precision::h) {
        stream << "const __half* alpha_h = reinterpret_cast<const __half*>(&__alpha);" << std::endl;
        stream << "const __half* beta_h = reinterpret_cast<const __half*>(&__beta);" << std::endl;
        stream << "const __half* A_h = reinterpret_cast<const __half*>(" << a_arg << ");" << std::endl;
        stream << "const __half* B_h = reinterpret_cast<const __half*>(" << b_arg << ");" << std::endl;
        stream << "__half* C_h = reinterpret_cast<__half*>(" << c_arg << ");" << std::endl;
        alpha_arg = "alpha_h";
        beta_arg = "beta_h";
        a_arg = "A_h";
        b_arg = "B_h";
        c_arg = "C_h";
    }

    stream << "cublasStatus_t err;" << std::endl;
    stream << "err = cublas" << type << "gemm(handle, " << trans_first_str << ", " << trans_second_str << ", "
           << language_extension.expression(first_dim) << ", " << language_extension.expression(second_dim) << ", "
           << language_extension.expression(gemm_node.k()) << ", " << alpha_arg << ", " << a_arg << ", "
           << language_extension.expression(ld_first) << ", " << b_arg << ", "
           << language_extension.expression(ld_second) << ", " << beta_arg << ", " << c_arg << ", "
           << language_extension.expression(ldc) << ");" << std::endl;

    cublas_error_checking(stream, language_extension, "err");
    check_cuda_kernel_launch_errors(stream, language_extension, false);
}

codegen::InstrumentationInfo GEMMNodeDispatcher_CUBLASWithoutTransfers::instrumentation_info() const {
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
