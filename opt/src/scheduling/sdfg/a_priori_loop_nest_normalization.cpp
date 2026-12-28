#include "sdfg/scheduling/sdfg/a_priori_loop_nest_normalization.h"

#include "sdfg/loops/passes/loop_branches.h"
#include "sdfg/passes/dataflow/dead_data_elimination.h"
#include "sdfg/passes/pipeline.h"
#include "sdfg/passes/statistics.h"
#include "sdfg/passes/symbolic/symbol_propagation.h"
#include "sdfg/reordering/reordering.h"

namespace sdfg {
namespace scheduling {
namespace sdfg {

bool APrioriLoopNestNormalization::
    schedule(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    passes::CompileStatistics::enter_stage_if_enabled("normalize");

    // Step 1: Distribute loops and canonicalize ordering
    passes::Pipeline pipeline("APrioriLoopNestNormalization");
    pipeline.register_pass<loops::LoopBranchFoldingPass>();
    pipeline.register_pass<loops::BranchLoopSplitPass>();
    pipeline.register_pass<reordering::PerfectLoopDistributionPass>();
    pipeline.register_pass<reordering::ComponentDistributionPass>();
    pipeline.register_pass<reordering::StrideMinimization>();
    pipeline.run(builder, analysis_manager);
    analysis_manager.invalidate_all();

    // Cleanup
    passes::SymbolPropagation symbol_propagation;
    symbol_propagation.run(builder, analysis_manager);
    passes::DeadDataElimination dead_data_elimination;
    dead_data_elimination.run(builder, analysis_manager);
    auto dead_code_elimination = passes::Pipeline::dead_code_elimination();
    dead_code_elimination.run(builder, analysis_manager);

    passes::CompileStatistics::exit_stage_if_enabled();

    return true;
}

} // namespace sdfg
} // namespace scheduling
} // namespace sdfg
