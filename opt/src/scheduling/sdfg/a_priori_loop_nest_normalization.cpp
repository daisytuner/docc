#include "sdfg/scheduling/sdfg/a_priori_loop_nest_normalization.h"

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
    // Distribute loops as far as legal and minimize the strides of the nests, then fuse them again.
    auto loop_normalization = reordering::loop_normalization();
    loop_normalization.run(builder, analysis_manager);
    reordering::fuse_loop_nests(builder, analysis_manager);
    reordering::split_loops_at_branches(builder, analysis_manager);
    passes::CompileStatistics::exit_stage_if_enabled();

    passes::SymbolPropagation symbol_propagation;
    symbol_propagation.run(builder, analysis_manager);
    passes::DeadDataElimination dead_data_elimination;
    dead_data_elimination.run(builder, analysis_manager);
    auto dead_code_elimination = passes::Pipeline::dead_code_elimination();
    dead_code_elimination.run(builder, analysis_manager);
    return true;
}

} // namespace sdfg
} // namespace scheduling
} // namespace sdfg
