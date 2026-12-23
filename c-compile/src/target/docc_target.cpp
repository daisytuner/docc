#include "docc/target/docc_target.h"
#include "docc/compile/src_file_compiler_builder.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/passes/expansion/conv_im2col_expander.h"
#include "sdfg/passes/expansion/library_node_expansion_pass.h"
#include "sdfg/passes/expansion/switch_expander.h"
#include "sdfg/scheduling/sdfg/a_priori_loop_nest_normalization.h"

namespace docc::target {

static DoccTarget sequential_target = {
    .short_name = "sequential",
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
    .scheduling = {
        .create_sdfg_scheduler = [](const TargetOptions&) -> std::unique_ptr<sdfg::passes::scheduler::SDFGScheduler> {
            return std::make_unique<sdfg::scheduling::sdfg::APrioriLoopNestNormalization>();
        },
        .create_loop_schedulers =
            [](const TargetOptions& options) -> std::vector<std::shared_ptr<sdfg::passes::scheduler::LoopScheduler>> {
            return {};
        }
    }
};

void register_builtin_targets(sdfg::plugins::Context& context) {
    context.add_target(&sequential_target);
}

} // namespace docc::target
