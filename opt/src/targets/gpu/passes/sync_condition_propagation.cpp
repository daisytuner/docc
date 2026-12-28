#include "sdfg/targets/gpu/passes/sync_condition_propagation.h"

#include "sdfg/analysis/loop_analysis.h"
#include "sdfg/targets/cuda/cuda.h"
#include "sdfg/targets/gpu/gpu_map_utils.h"
#include "sdfg/targets/gpu/gpu_schedule_type.h"
#include "sdfg/targets/gpu/transformations/gpu_condition_propagation.h"
namespace sdfg::gpu {

using namespace sdfg::passes;

bool SyncConditionPropagation::
    run_pass(sdfg::builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    auto& loop_analysis = analysis_manager.get<analysis::LoopAnalysis>();
    bool modified = false;

    for (auto loop : loop_analysis.loops()) {
        if (auto map = dyn_cast<structured_control_flow::Map*>(loop)) {
            if (gpu::is_gpu_schedule(map->schedule_type())) {
                sdfg::gpu::GPUConditionPropagation gpu_condition_propagation(*map);
                if (gpu_condition_propagation.can_be_applied(builder, analysis_manager)) {
                    gpu_condition_propagation.apply(builder, analysis_manager);
                    modified = true;
                }
            }
        }
    }

    return modified;
}

SyncConditionPropagation::SyncConditionPropagation() {
}

} // namespace sdfg::gpu
