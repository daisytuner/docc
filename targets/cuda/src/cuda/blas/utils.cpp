#include "sdfg/targets/cuda/blas/utils.h"

#include "sdfg/codegen/code_snippet_factory.h"
#include "sdfg/codegen/language_extension.h"
#include "sdfg/codegen/utils.h"
#include "sdfg/targets/cuda/cuda.h"
namespace sdfg {
namespace cuda {
namespace blas {

void create_blas_handle(codegen::PrettyPrinter& stream, const codegen::LanguageExtension& language_extension, bool async) {
    stream << "cublasHandle_t handle;" << std::endl;
    stream << "{" << std::endl;
    stream.changeIndent(+4);
    if (async) {
        stream << "if (__daisy_cublas_handle == nullptr) {" << std::endl;
        stream.changeIndent(+4);
        stream << "cublasStatus_t status_create = cublasCreate(&__daisy_cublas_handle);" << std::endl;
        cublas_error_checking(stream, language_extension, "status_create");
        stream.changeIndent(-4);
        stream << "}" << std::endl
               << "handle = __daisy_cublas_handle;" << std::endl
               << "cublasStatus_t status_set_stream = cublasSetStream(handle, __daisy_stream);" << std::endl;
        cublas_error_checking(stream, language_extension, "status_set_stream");
    } else {
        stream << "cublasStatus_t status_create = cublasCreate(&handle);" << std::endl;
        cublas_error_checking(stream, language_extension, "status_create");
    }
    stream.changeIndent(-4);
    stream << "}" << std::endl;
}

void destroy_blas_handle(codegen::PrettyPrinter& stream, const codegen::LanguageExtension& language_extension) {
    stream << "{" << std::endl;
    stream.changeIndent(+4);
    stream << "cublasStatus_t status_destroy = cublasDestroy(handle);" << std::endl;
    cublas_error_checking(stream, language_extension, "status_destroy");
    stream.changeIndent(-4);
    stream << "}" << std::endl;
}

void setup_blas_handle(
    codegen::CodeSnippetFactory& factory, const codegen::LanguageExtension& language_extension, bool async
) {
    codegen::PrettyPrinter setup_stream;
    create_blas_handle(setup_stream, language_extension, async);
    factory.add_setup(setup_stream.str());

    if (async) {
        // Persistent handle bound to __daisy_stream: cublasCreate/cublasDestroy are not capturable.
        emit_cuda_stream_global(factory);
        factory.add_global("#include <cublas_v2.h>\nstatic cublasHandle_t __daisy_cublas_handle = nullptr;");
    } else {
        codegen::PrettyPrinter teardown_stream;
        destroy_blas_handle(teardown_stream, language_extension);
        factory.add_teardown(teardown_stream.str());
    }
}

void cublas_error_checking(
    codegen::PrettyPrinter& stream,
    const codegen::LanguageExtension& language_extension,
    const std::string& status_variable
) {
    if (!do_cuda_error_checking()) {
        return;
    }
    stream << "if (" << status_variable << " != CUBLAS_STATUS_SUCCESS) {" << std::endl;
    stream.setIndent(stream.indent() + 4);
    stream << language_extension.external_prefix() << "fprintf(stderr, \"CUBLAS error: %d File: %s, Line: %d\\n\", "
           << status_variable << ", __FILE__, __LINE__);" << std::endl;
    stream << language_extension.external_prefix() << "exit(EXIT_FAILURE);" << std::endl;
    stream.setIndent(stream.indent() - 4);
    stream << "}" << std::endl;
}

} // namespace blas
} // namespace cuda
} // namespace sdfg
