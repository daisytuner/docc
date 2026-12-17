#include "sdfg/fp_math/passes/fma_fusion.h"

#include <vector>

#include "sdfg/fp_math/transformations/fuse_fma.h"
#include "sdfg/fp_math/transformations/unfuse_fma.h"

namespace sdfg {
namespace fp_math {

FMAFusion::FMAFusion(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager)
    : visitor::NonStoppingStructuredSDFGVisitor(builder, analysis_manager) {
}

bool FMAFusion::visit() {
    bool applied = visitor::NonStoppingStructuredSDFGVisitor::visit();
    if (applied) {
        analysis_manager_.invalidate_all();
    }
    return applied;
}

bool FMAFusion::accept(structured_control_flow::Block& block) {
    bool applied = false;
    auto tasklets = block.dataflow().tasklets();
    std::vector<data_flow::Tasklet*> additions;
    for (auto* tasklet : tasklets) {
        if (tasklet->code() == data_flow::TaskletCode::fp_add) {
            additions.push_back(tasklet);
        }
    }
    for (auto* addition : additions) {
        FuseFMA transformation(*addition, false);
        if (transformation.try_apply(builder_, analysis_manager_)) {
            applied = true;
        }
    }
    return applied;
}

FMAUnfusion::FMAUnfusion(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager)
    : visitor::NonStoppingStructuredSDFGVisitor(builder, analysis_manager) {
}

bool FMAUnfusion::accept(structured_control_flow::Block& block) {
    bool applied = false;
    for (auto* tasklet : block.dataflow().tasklets()) {
        if (tasklet->code() != data_flow::TaskletCode::fp_fma) {
            continue;
        }
        UnfuseFMA transformation(*tasklet);
        if (transformation.can_be_applied(builder_, analysis_manager_)) {
            transformation.apply(builder_, analysis_manager_);
            applied = true;
        }
    }
    return applied;
}

bool fuse_fmas(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    const docc::target::TargetOptions& options,
    const docc::target::DoccTarget* target
) {
    if (docc::target::resolve_fuse_fma(options, target)) {
        FMAFusionPass pass;
        return pass.run(builder, analysis_manager);
    }
    FMAUnfusionPass pass;
    return pass.run(builder, analysis_manager);
}

} // namespace fp_math
} // namespace sdfg
