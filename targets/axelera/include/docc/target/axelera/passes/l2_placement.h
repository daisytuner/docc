#pragma once

#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/passes/pass.h>

namespace docc::target::axelera::passes {

using namespace sdfg;

/**
 * Moves the transients steps hand each other from DDR into L2, smallest first while they fit (@ref l2_bytes), so
 * that no step's intermediate, also none one core hands another, takes DDR traffic.
 */
class L2PlacementPass : public sdfg::passes::Pass {
public:
    std::string name() override {
        return "AxeleraL2Placement";
    }
    bool run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
};

} // namespace docc::target::axelera::passes
