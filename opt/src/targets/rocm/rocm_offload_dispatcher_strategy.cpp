#include "sdfg/targets/rocm/rocm_offload_dispatcher_strategy.h"

#include <string>
#include <vector>

#include <sdfg/analysis/analysis.h>
#include <sdfg/analysis/loop_analysis.h>
#include <sdfg/helpers/helpers.h>

#include "sdfg/targets/rocm/rocm.h"

namespace sdfg {
namespace rocm {

ROCMOffloadDispatcherStrategy::ROCMOffloadDispatcherStrategy() {};


void ROCMOffloadDispatcherStrategy::dispatch_kernel_call(
    codegen::PrettyPrinter& main_stream,
    const std::string& kernel_name,
    codegen::LanguageExtension& host_language_ext,
    symbolic::Expression& num_blocks_x,
    symbolic::Expression& num_blocks_y,
    symbolic::Expression& num_blocks_z,
    symbolic::Expression& block_size_x,
    symbolic::Expression& block_size_y,
    symbolic::Expression& block_size_z,
    std::vector<std::string>& arguments_device
) {
    main_stream << "{" << std::endl;
    main_stream.setIndent(main_stream.indent() + 4);

    // Kernel launch
    main_stream << "hipLaunchKernelGGL(" << kernel_name << ", ";
    main_stream << "dim3((int)(" << host_language_ext.expression(num_blocks_x) << "), ";
    main_stream << "(int)(" << host_language_ext.expression(num_blocks_y) << "), ";
    main_stream << "(int)(" << host_language_ext.expression(num_blocks_z) << ")), ";
    main_stream << "dim3((int)(" << host_language_ext.expression(block_size_x) << "), ";
    main_stream << "(int)(" << host_language_ext.expression(block_size_y) << "), ";
    main_stream << "(int)(" << host_language_ext.expression(block_size_z) << ")), ";
    // Shared-mem size, then the stream. Launching on __daisy_stream (set from the
    // caller's current stream, default 0) instead of the hard-coded stream 0 lets
    // the kernels join a HIP graph when the caller captures on that stream.
    main_stream << "0, __daisy_stream, ";
    main_stream << helpers::join(arguments_device, ", ");
    main_stream << ")";
    main_stream << ";" << std::endl;

    // Synchronize / check launch errors
    this->dispatch_kernel_launch_error_check(main_stream, host_language_ext);

    main_stream.setIndent(main_stream.indent() - 4);
    main_stream << "}" << std::endl;
}

void ROCMOffloadDispatcherStrategy::emit_target_header_declarations(codegen::PrettyPrinter& kernel_header_stream) {
    // fp16/bf16 atomics (e.g. split-K accumulate) use the __half / __hip_bfloat16
    // struct overloads of atomicAdd, declared in these HIP headers.
    // BFloat is emitted as the legacy hip_bfloat16 type (matching rocwmma::bfloat16_t),
    // which lives in a different header than __hip_bfloat16.
    kernel_header_stream << "#include <hip/hip_bfloat16.h>" << std::endl;
}

void ROCMOffloadDispatcherStrategy::emit_target_global_includes(codegen::CodeSnippetFactory& library_snippet_factory) {
    library_snippet_factory.add_global("#include <hip/hip_bfloat16.h>");

    // File-scope stream used by every kernel launch and scratch alloc/free in
    // this artifact. Defaults to stream 0 (legacy behaviour). The Python runtime
    // calls __daisy_set_stream() with the caller's current stream before each
    // invocation; during HIP-graph capture that is the capture stream, so the
    // whole region records into the graph instead of stalling the host.
    // The setter is weak: the C/LLVM path links several SDFG objects into one
    // executable, and each of them emits this snippet.
    library_snippet_factory.add_global(
        "#include <hip/hip_runtime.h>\n"
        "static hipStream_t __daisy_stream = (hipStream_t)0;\n"
        "extern \"C\" __attribute__((weak)) void __daisy_set_stream(void* __s) { __daisy_stream = (hipStream_t)__s; }"
    );
}

void ROCMOffloadDispatcherStrategy::dispatch_kernel_launch_error_check(
    codegen::PrettyPrinter& stream, const codegen::LanguageExtension& language_extension
) {
    check_rocm_kernel_launch_errors(stream, language_extension);
}

int ROCMOffloadDispatcherStrategy::get_warp_size() const {
    return rocm_wavefront_size();
}

bool ROCMOffloadDispatcherStrategy::is_device_pointer_storage(const types::StorageType& storage) const {
    return storage.is_amd_generic();
}

std::string ROCMOffloadDispatcherStrategy::kernel_file_extension() const {
    return KERNEL_SNIPPET_FILE_EXT;
}

std::string ROCMOffloadDispatcherStrategy::kernel_header_file_extension() const {
    return KERNEL_SNIPPET_HEADER_EXT;
}

std::string ROCMOffloadDispatcherStrategy::
    warp_shuffle_xor(const std::string& value, const std::string& lane_mask, bool wave_converged) const {
    if (wave_converged) {
        // Every lane of the wavefront is active here, so HIP's __shfl_xor_sync would only add
        // its per-call exec-mask check and branch around the bpermute.
        return "__shfl_xor(" + value + ", " + lane_mask + ", " + std::to_string(rocm_wavefront_size()) + ")";
    }
    // HIP's __shfl_xor_sync requires a 64-bit membership mask (static_assert on
    // sizeof(mask) == 8), so the literal is always ULL-typed. The value covers
    // exactly the physical wavefront: the low 32 bits for wave32 (RDNA), all 64
    // bits for wave64 (CDNA/GCN).
    const std::string mask = rocm_wavefront_size() > 32 ? "0xffffffffffffffffULL" : "0x00000000ffffffffULL";
    return "__shfl_xor_sync(" + mask + ", " + value + ", " + lane_mask + ")";
}

codegen::TargetType ROCMOffloadDispatcherStrategy::get_instrumentation_kernel_target_type() const {
    return TargetType_ROCM;
}

bool ROCMOffloadDispatcherStrategy::is_matching_kernel_language_extension(
    const StructuredSDFG& sdfg, const StructuredLoop& loop, codegen::LanguageExtension& language_extension
) {
    return dynamic_cast<ROCMLanguageExtension*>(&language_extension) != nullptr;
}

std::unique_ptr<codegen::LanguageExtension> ROCMOffloadDispatcherStrategy::
    create_kernel_language_extension(StructuredSDFG& sdfg, const StructuredLoop& loop) {
    auto* arch = sdfg::gpu::rocm::rocm_arch_from_schedule_type(loop.schedule_type());
    return std::make_unique<ROCMLanguageExtension>(sdfg, arch);
}

} // namespace rocm
} // namespace sdfg
