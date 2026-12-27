#include "sdfg/targets/cuda/cuda.h"

#include <cstdlib>
#include <sdfg/codegen/dispatchers/sequence_dispatcher.h>
#include <string>

#include "sdfg/targets/gpu/gpu_map_utils_impl.h"
#include "sdfg/targets/gpu/transformations/gpu_offload_nested_loop_impl.h"

namespace sdfg {
namespace cuda {

void cuda_error_checking(
    codegen::PrettyPrinter& stream,
    const codegen::LanguageExtension& language_extension,
    const std::string& status_variable
) {
    if (!do_cuda_error_checking()) {
        return;
    }
    stream << "if (" << status_variable << " != cudaSuccess) {" << std::endl;
    stream.setIndent(stream.indent() + 4);
    stream << "fprintf(stderr, \"CUDA error: %s File: %s, Line: %d\\n\", cudaGetErrorString(" << status_variable
           << "), __FILE__, __LINE__);" << std::endl;
    stream << "exit(EXIT_FAILURE);" << std::endl;
    stream.setIndent(stream.indent() - 4);
    stream << "}" << std::endl;
}

bool do_cuda_error_checking() {
    auto env = getenv("DOCC_CUDA_DEBUG");
    if (env == nullptr) {
        return false;
    }
    std::string env_str(env);
    std::transform(env_str.begin(), env_str.end(), env_str.begin(), ::tolower);
    if (env_str == "1" || env_str == "true") {
        return true;
    }
    return false;
}

void check_cuda_kernel_launch_errors(
    codegen::PrettyPrinter& stream, const codegen::LanguageExtension& language_extension, bool instrumented
) {
    if (!do_cuda_error_checking()) {
        return;
    }
    stream << "cudaError_t launch_err = cudaDeviceSynchronize();" << std::endl;
    cuda_error_checking(stream, language_extension, "launch_err");
    stream << "launch_err = cudaGetLastError();" << std::endl;
    cuda_error_checking(stream, language_extension, "launch_err");
}
void emit_cuda_stream_global(codegen::CodeSnippetFactory& library_snippet_factory) {
    // The setter is weak: the C/LLVM path links several SDFG objects into one executable,
    // and each of them emits this snippet.
    library_snippet_factory.add_global(
        "#include <cuda_runtime.h>\nstatic cudaStream_t __daisy_stream = (cudaStream_t)0;\nextern \"C\" "
        "__attribute__((weak)) void __daisy_set_stream(void* __s) { __daisy_stream = (cudaStream_t)__s; }"
    );
}
} // namespace cuda

namespace gpu {

template<>
int64_t gpu_warp_size<cuda::ScheduleType_CUDA_Offload>() {
    return cuda::CUDA_WARP_SIZE;
}

template symbolic::Expression find_nested_gpu_blocksize<cuda::ScheduleType_CUDA>(
    structured_control_flow::Map& node, analysis::AnalysisManager& analysis_manager, GPUDimension dimension
);

template symbolic::Expression find_nested_gpu_iterations<cuda::ScheduleType_CUDA>(
    structured_control_flow::Map& node, analysis::AnalysisManager& analysis_manager, GPUDimension dimension
);

template bool is_outermost_gpu_map<
    cuda::ScheduleType_CUDA>(structured_control_flow::Map& node, analysis::AnalysisManager& analysis_manager);

template symbolic::SymbolSet get_gpu_indvars<cuda::ScheduleType_CUDA>(
    structured_control_flow::Map& node, analysis::AnalysisManager& analysis_manager, GPUDimension dimension
);

template std::vector<structured_control_flow::Map*> get_gpu_maps<cuda::ScheduleType_CUDA>(
    structured_control_flow::Map& node, analysis::AnalysisManager& analysis_manager, GPUDimension dimension
);

template class GPUOffloadNestedLoop<cuda::ScheduleType_CUDA_Offload>;

} // namespace gpu
} // namespace sdfg
