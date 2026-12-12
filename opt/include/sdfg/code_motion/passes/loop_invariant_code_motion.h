#pragma once

#include "sdfg/passes/pass.h"

namespace sdfg::code_motion {

/// Hoists loop-invariant blocks and eligible transient allocation lifetimes.
class LoopInvariantCodeMotion : public passes::Pass {
public:
    std::string name() override {
        return "LoopInvariantCodeMotion";
    }

    bool run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;
};

} // namespace sdfg::code_motion
