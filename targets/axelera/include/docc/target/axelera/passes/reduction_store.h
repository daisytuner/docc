#pragma once

#include <optional>
#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/passes/pass.h>
#include <sdfg/passes/pipeline.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <string>
#include <vector>

namespace docc::target::axelera::passes {

using namespace sdfg;

/**
 * Gives every reduction a store right after it: a reduction into a scalar that later code reads directly, as scalar
 * promotion leaves a one-row reduction's result (see scheduling::LoopScheduler::pre_schedule), accumulates into a fresh
 * scalar instead, which a block then assigns to the result. Datapaths reduce in a register and store the result in that
 * block.
 */
class ReductionStorePass : public sdfg::passes::Pass {
public:
    std::string name() override {
        return "AxeleraReductionStore";
    }
    bool run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
};

} // namespace docc::target::axelera::passes
