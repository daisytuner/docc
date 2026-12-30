#pragma once

#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/passes/pass.h>
#include <set>
#include <string>

namespace docc::target::axelera::passes {

using namespace sdfg;

/**
 * Starts each accumulator that scalar promotion loads from an array element, at the top level or in a map (possibly
 * inside maps), from the constant that the element was last set to: by a block, or a nest of maps over the same
 * elements, as frontends zero the result of a sum first. The bodies of sequential loops, such as a scan's, count as
 * top levels. That fill then goes if the reduction stores the element
 * before anything reads it.
 * @return the nodes removed
 */
class InitializationFoldingPass : public sdfg::passes::Pass {
    std::set<structured_control_flow::ControlFlowNode*> removed_;

public:
    std::string name() override {
        return "AxeleraInitializationFolding";
    }

    /// The nodes the last run removed.
    const std::set<structured_control_flow::ControlFlowNode*>& removed() const {
        return removed_;
    }

    bool run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
};

} // namespace docc::target::axelera::passes
