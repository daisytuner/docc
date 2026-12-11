#pragma once

#include "sdfg/passes/pass.h"

namespace sdfg::code_motion {

/// Hoists loop-invariant blocks when their repeated execution can safely be replaced by one execution.
class LoopInvariantCodeMotion : public passes::Pass {
public:
    std::string name() override {
        return "LoopInvariantCodeMotion";
    }

    bool run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;
};

} // namespace sdfg::code_motion
