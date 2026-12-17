#include "sdfg/scheduling/sdfg/gpu_normalization.h"

#include "sdfg/passes/statistics.h"
#include "sdfg/reordering/reordering.h"

namespace sdfg {
namespace scheduling {
namespace sdfg {

bool GPUNormalization::schedule(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    passes::CompileStatistics::enter_stage_if_enabled("normalize");
    auto stride_minimization = reordering::stride_minimization();
    stride_minimization.run(builder, analysis_manager);
    reordering::fuse_loop_nests(builder, analysis_manager);
    reordering::split_loops_at_branches(builder, analysis_manager);
    passes::CompileStatistics::exit_stage_if_enabled();
    return true;
}

} // namespace sdfg
} // namespace scheduling
} // namespace sdfg
