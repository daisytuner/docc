#pragma once

#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/passes/pass.h>
#include <set>
#include <string>

namespace docc::target::axelera::passes {

using namespace sdfg;

/**
 * Fuses maps that compute per row from the results of a reduction per row, such as a mean or a norm from a sum, with
 * the map around the reduction, whose datapath then computes them from the reduced PWORD; also in the bodies of
 * sequential loops. The target picks the pairs; docc's MapFusion fuses each, inlining the epilogue where the reduction
 * stores its result, and dead data elimination drops the store nothing reads any more.
 * @return the maps removed
 */
class RowEpilogueFusionPass : public sdfg::passes::Pass {
    std::set<structured_control_flow::ControlFlowNode*> fused_;

public:
    std::string name() override {
        return "AxeleraRowEpilogueFusion";
    }

    /// The nodes the last run removed.
    const std::set<structured_control_flow::ControlFlowNode*>& fused() const {
        return fused_;
    }

    bool run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
};

} // namespace docc::target::axelera::passes
