#include "docc/target/cuda/target.h"
#include "docc/compile/src_file_compiler_builder.h"
#include "docc/target/cuda/cuda_offload_dispatcher_strategy.h"
#include "docc/target/cuda/cuda_offload_scheduler.h"
#include "docc/target/cuda/passes/cuda_library_node_expansion_pass.h"
#include "docc/target/cuda/passes/cuda_library_node_rewriter_pass.h"
#include "docc/target/cuda/plugin.h"
#include "docc/target/cuda/util/cuda_query_compute_capability.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/passes/expansion/conv_im2col_expander.h"
#include "sdfg/passes/expansion/library_node_expansion_pass.h"
#include "sdfg/passes/expansion/switch_expander.h"
#include "sdfg/scheduling/sdfg/a_priori_loop_nest_normalization.h"
#include "sdfg/scheduling/sdfg/passthrough_scheduler.h"


namespace docc::target::cuda {
static DoccTarget cuda_target = {
    .api_ver = DoccTarget::NEWEST_API_VER,
    .short_name = "cuda",
    .apply_additional_compile_options = [](compile::SrcFileCompilerBuilder& builder) -> bool {
        builder.add_compile_option("-x cuda");
        builder.add_link_option("-lcuda");
        builder.add_link_option("/usr/local/cuda/lib64/libcudart.so");
        builder.add_link_option("/usr/local/cuda/lib64/libcublas.so");

        compile::SrcFileCompilerBuilder b;
        b.inherit(builder, true);

        const char* arch_env = std::getenv("DOCC_CUDA_ARCH");
        if (arch_env) { // build for a specific arch
            builder.add_compile_option("--cuda-gpu-arch=" + std::string(arch_env));
            b.add_compile_option("--cuda-gpu-arch=" + std::string(arch_env));
        } else {
            auto caps = sdfg::cuda::query_cuda_compute_capabilities();
            if (!caps.empty()) {
                auto& first = caps.front();
                std::cerr << "[DOCC] Compiling CUDA for sm_" << first.compute_cap << " of "
                          << ((first.device_names.empty()) ? "unidentified GPU" : first.device_names.front())
                          << std::endl;
                util::clang_21_set_cuda_specific_compute_cap(builder, b, caps.front().compute_cap);
            } else {
                // don't know the arch, so try to build for all with the driver handling the rest (may not work for all
                // cases)
                std::cerr << "[DOCC] No CUDA ARCH identified, trying to compile for all supported architectures"
                          << std::endl;
                util::clang_21_set_cuda_forward_compatible_options(builder, b);
            }
        }

        b.add_compile_option("--cuda-path=/usr/local/cuda");
        b.set_bin_extension("cu");
        b.set_compile_order(1, 1);
        builder.redirect_snippet(sdfg::cuda::CUDAOffloadDispatcherStrategy::KERNEL_SNIPPET_FILE_EXT, std::move(b));

        compile::SrcFileCompilerBuilder hb;
        hb.inherit(builder, false);
        hb.codegen_only();
        hb.set_compile_order(0);

        builder.redirect_snippet(sdfg::cuda::CUDAOffloadDispatcherStrategy::KERNEL_SNIPPET_HEADER_EXT, std::move(hb));
        return true;
    },
    .apply_expand_time_mapping = [](sdfg::builder::StructuredSDFGBuilder& builder,
                                    sdfg::analysis::AnalysisManager& analysis_manager,
                                    const TargetOptions& options) -> bool {
        sdfg::cuda::CudaExpansionPass cuda_expansion_pass(*options.options);
        bool changed = cuda_expansion_pass.run(builder, analysis_manager);

        sdfg::passes::LibraryNodeExpansionPass
            exp_pass(std::make_shared<sdfg::math::tensor::MatMulBlasExpander>(true), *options.options);
        changed |= exp_pass.run_pass(builder, analysis_manager);

        return changed;
    },
    .apply_sched_time_mapping = [](sdfg::builder::StructuredSDFGBuilder& builder,
                                   sdfg::analysis::AnalysisManager& analysis_manager,
                                   const TargetOptions& options) -> bool {
        sdfg::cuda::CudaLibraryNodeRewriterPass cuda_pass;
        return cuda_pass.run(builder, analysis_manager);
    },
    .scheduling =
        {.create_sdfg_scheduler =
             [](const TargetOptions& options) -> std::unique_ptr<sdfg::passes::scheduler::SDFGScheduler> {
             return std::make_unique<sdfg::scheduling::sdfg::PassthroughScheduler>();
         },
         .create_loop_schedulers =
             [](const TargetOptions& options) -> std::vector<std::shared_ptr<sdfg::passes::scheduler::LoopScheduler>> {
             return {std::make_shared<sdfg::cuda::CUDAOffloadScheduler>()};
         },
         .remote_normalization = true}
};

void register_plugin(sdfg::plugins::Context& context) {
    sdfg::cuda::register_cuda_plugin(context);
    context.add_target(&cuda_target);
}
} // namespace docc::target::cuda
