#pragma once

#include "sdfg/passes/pass.h"

namespace sdfg {
namespace reordering {

/**
 * Gives each independent computation in a loop nest a nest of its own: splits each block in a loop body into its
 * weakly connected components (code_motion::transformations::BlockFission) and distributes the loops around the parts
 * (transformations::LoopDistribute), from the innermost outwards, as far as legal.
 */
class ComponentDistributionPass : public ::sdfg::passes::Pass {
public:
    std::string name() override {
        return "ComponentDistribution";
    }

    bool run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;
};

} // namespace reordering
} // namespace sdfg
