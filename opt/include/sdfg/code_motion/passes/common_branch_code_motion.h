#pragma once

#include "sdfg/passes/pass.h"

namespace sdfg::code_motion {

/// Factors identical boundary blocks out of exhaustive branches.
class CommonBranchCodeMotion : public passes::Pass {
public:
    std::string name() override {
        return "CommonBranchCodeMotion";
    }

    bool run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;
};

} // namespace sdfg::code_motion
