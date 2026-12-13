#include "docc/target/omp/target.h"

#include <memory>

#include "docc/compile/src_file_compiler_builder.h"
#include "docc/target/docc_target.h"
#include "docc/target/omp/codegen/omp_map_dispatcher.h"
#include "docc/target/omp/omp_scheduler.h"
#include "docc/target/omp/plugin.h"
#include "docc/target/omp/schedule.h"
#include "docc/target/omp/transformations/omp_transform.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/passes/expansion/conv_im2col_expander.h"
#include "sdfg/passes/expansion/library_node_expansion_pass.h"
#include "sdfg/passes/expansion/switch_expander.h"
#include "sdfg/plugins/targets.h"
#include "sdfg/scheduling/sdfg/a_priori_loop_nest_normalization.h"

namespace docc::target::omp {

static DoccTarget openmp_target = {
    .short_name = "openmp",
    .apply_additional_compile_options = [](compile::SrcFileCompilerBuilder& builder) -> bool {
#if defined(__APPLE__)
        builder.add_common_option("-Xpreprocessor -fopenmp");
        builder.add_library_path("/opt/homebrew/opt/libomp/lib");
        builder.add_library_path("/opt/homebrew/opt/libomp/include");
        builder.add_link_option("-lomp");
#else
        builder.add_common_option("-fopenmp");
#endif
        return true;
    },
    .apply_expand_time_mapping = [](sdfg::builder::StructuredSDFGBuilder& builder,
                                    sdfg::analysis::AnalysisManager& analysis_manager,
                                    const TargetOptions& options) -> bool {
        auto expander = std::make_shared<sdfg::passes::SwitchExpander>(
            std::make_shared<sdfg::math::tensor::ConvIm2ColExpander>(),
            std::make_shared<sdfg::math::tensor::MatMulBlasExpander>()
        );
        sdfg::passes::LibraryNodeExpansionPass libnode_expansion_pass(expander, *options.options);
        return libnode_expansion_pass.run(builder, analysis_manager);
    },
    .scheduling =
        {.create_sdfg_scheduler = [](const TargetOptions&) -> std::unique_ptr<sdfg::passes::scheduler::SDFGScheduler> {
             return std::make_unique<sdfg::scheduling::sdfg::APrioriLoopNestNormalization>();
         },
         .create_loop_schedulers =
             [](const TargetOptions& options) -> std::vector<std::shared_ptr<sdfg::passes::scheduler::LoopScheduler>> {
             return {std::make_shared<OMPScheduler>()};
         }}
};

void register_plugin(sdfg::plugins::Context& context) {
    context.transformation_registry().add<OMPTransform>("OMPTransform");
    context.get_map_dispatcher_registry().register_map_dispatcher(
        ScheduleType_OMP::value(),
        [](sdfg::codegen::LanguageExtension& language_extension,
           sdfg::StructuredSDFG& sdfg,
           sdfg::analysis::AnalysisManager& analysis_manager,
           sdfg::structured_control_flow::Map& node,
           sdfg::codegen::InstrumentationPlan& instrumentation_plan,
           sdfg::codegen::ArgCapturePlan& arg_capture_plan) {
            return std::make_unique<OMPMapDispatcher>(
                language_extension, sdfg, analysis_manager, node, instrumentation_plan, arg_capture_plan
            );
        }
    );

    context.get_tile_target_registry().register_target(ScheduleType_OMP::value(), std::make_shared<OMPTileTarget>());

    context.add_target(&openmp_target);
}

} // namespace docc::target::omp
