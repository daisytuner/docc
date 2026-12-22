#include "docc/target/rocm/target.h"
#include "docc/compile/src_file_compiler_builder.h"
#include "docc/target/rocm/passes/rocm_library_node_expansion_pass.h"
#include "docc/target/rocm/passes/rocm_library_node_rewriter_pass.h"
#include "docc/target/rocm/plugin.h"
#include "docc/target/rocm/rocm_offload_dispatcher_strategy.h"
#include "docc/target/rocm/rocm_offload_scheduler.h"
#include "docc/target/rocm/util/rocm_query_arch.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/passes/expansion/conv_im2col_expander.h"
#include "sdfg/passes/expansion/library_node_expansion_pass.h"
#include "sdfg/passes/expansion/switch_expander.h"
#include "sdfg/scheduling/sdfg/a_priori_loop_nest_normalization.h"
#include "sdfg/scheduling/sdfg/passthrough_scheduler.h"

namespace docc::target::rocm {
static DoccTarget rocm_target = {
    .api_ver = DoccTarget::NEWEST_API_VER,
    .short_name = "rocm",
    .apply_additional_compile_options = [](compile::SrcFileCompilerBuilder& builder) -> bool {
        builder.add_compile_option("-x hip");
        // Enable the synchronizing warp builtins (e.g. __shfl_xor_sync).
        builder.add_compile_option("-DHIP_ENABLE_WARP_SYNC_BUILTINS");

        auto arch = util::rocm_select_offload_arch();
        if (!arch) {
            throw std::runtime_error(
                "Could not determine ROCm architecture. Please set the DOCC_ROCM_ARCH environment variable."
            );
        }

        builder.add_compile_option("--offload-arch=" + *arch);
        const char* rocm_env = std::getenv("ROCM_PATH");
        std::filesystem::path rocm_path = (rocm_env && *rocm_env) ? rocm_env : "/opt/rocm";
        builder.add_compile_option("--offload-host-only");
        builder.add_compile_option("--rocm-path=" + rocm_path.string());
        builder.add_include_path(rocm_path / "include");

        auto lib_path = rocm_path / "lib";
        builder.add_link_option(lib_path / "libamdhip64.so");
        builder.add_link_option(lib_path / "libhiprtc.so");
        builder.add_link_option(lib_path / "libhipblas.so");

        compile::SrcFileCompilerBuilder b;
        b.inherit(builder, true);
        b.remove_compile_option("--offload-host-only");
        b.set_compile_order(1, 1);

        builder.redirect_snippet(sdfg::rocm::ROCMOffloadDispatcherStrategy::KERNEL_SNIPPET_FILE_EXT, std::move(b));

        compile::SrcFileCompilerBuilder hb;
        hb.inherit(builder, false);
        hb.codegen_only();
        hb.set_compile_order(0);

        builder.redirect_snippet(sdfg::rocm::ROCMOffloadDispatcherStrategy::KERNEL_SNIPPET_HEADER_EXT, std::move(hb));

        return true;
    },
    .apply_expand_time_mapping = [](sdfg::builder::StructuredSDFGBuilder& builder,
                                    sdfg::analysis::AnalysisManager& analysis_manager,
                                    const TargetOptions& options) -> bool {
        sdfg::rocm::RocmExpansionPass rocm_expansion_pass(*options.options);
        bool changed = rocm_expansion_pass.run(builder, analysis_manager);

        sdfg::passes::LibraryNodeExpansionPass
            exp_pass(std::make_shared<sdfg::math::tensor::MatMulBlasExpander>(true, true), *options.options);
        changed |= exp_pass.run_pass(builder, analysis_manager);

        return changed;
    },
    .apply_sched_time_mapping = [](sdfg::builder::StructuredSDFGBuilder& builder,
                                   sdfg::analysis::AnalysisManager& analysis_manager,
                                   const TargetOptions& options) -> bool {
        sdfg::rocm::RocmLibraryNodeRewriterPass rocm_pass;
        return rocm_pass.run(builder, analysis_manager);
    },
    .scheduling =
        {.create_sdfg_scheduler =
             [](const TargetOptions& options) -> std::unique_ptr<sdfg::passes::scheduler::SDFGScheduler> {
             return std::make_unique<sdfg::scheduling::sdfg::PassthroughScheduler>();
         },
         .create_loop_schedulers =
             [](const TargetOptions& options) -> std::vector<std::shared_ptr<sdfg::passes::scheduler::LoopScheduler>> {
             return {std::make_shared<sdfg::rocm::ROCMOffloadScheduler>()};
         },
         .remote_normalization = true}
};

void register_plugin(sdfg::plugins::Context& context) {
    sdfg::rocm::register_rocm_plugin(context);
    context.add_target(&rocm_target);
}
} // namespace docc::target::rocm
