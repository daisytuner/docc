#include "sdfg/passes/pass.h"
#include "sdfg/data_flow/library_nodes/mpi_node.h"

#include <chrono>

#include "sdfg/helpers/helpers.h"
#include "sdfg/passes/dataflow/memlet_simplification.h"
#include "sdfg/passes/dataflow/tasklet_fusion.h"
#include "sdfg/passes/statistics.h"
#include "sdfg/passes/structured_control_flow/block_fusion.h"
#include "sdfg/passes/structured_control_flow/sequence_fusion.h"
#include "sdfg/passes/structured_control_flow/while_to_for_conversion.h"

namespace sdfg {
namespace passes {

bool Pass::run(builder::SDFGBuilder& builder, bool create_report) {
    CompileStatistics::enter_pass_if_enabled(this->name());

    bool applied = this->run_pass(builder);

    CompileStatistics::exit_pass_if_enabled();

#ifndef NDEBUG
    builder.subject().validate();
#endif

    return applied;
};

bool Pass::run(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager, bool create_report) {
    // Tasklet and memlet rewrites stay inside a block. Block fusion rejects
    // either adjacent block with side effects. Sequence flattening preserves
    // order, and loop conversion checks its candidate's entire subtree.
    // Unreviewed nonlocal passes must run on isolated compute regions only.
    if (!dynamic_cast<TaskletFusionPass*>(this) && !dynamic_cast<MemletSimplificationPass*>(this) &&
        !dynamic_cast<BlockFusionPass*>(this) && !dynamic_cast<NoLibnodesBlockFusionPass*>(this) &&
        !dynamic_cast<SequenceFusion*>(this) && !dynamic_cast<WhileToForConversion*>(this) &&
        data_flow::contains_blocking_mpi(builder.subject())) {
        return false;
    }

    CompileStatistics::enter_pass_if_enabled(this->name());

    bool applied = this->run_pass(builder, analysis_manager);
    this->invalidates(analysis_manager, applied);

    CompileStatistics::exit_pass_if_enabled();
#ifndef NDEBUG
    builder.subject().validate();
#endif

    return applied;
};

bool Pass::run_pass(builder::SDFGBuilder& builder) {
    throw std::logic_error("Not implemented");
};

bool Pass::run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    throw std::logic_error("Not implemented");
};

void Pass::invalidates(analysis::AnalysisManager& analysis_manager, bool applied) {
    if (applied) {
        analysis_manager.invalidate_all();
    }
};

} // namespace passes
} // namespace sdfg
