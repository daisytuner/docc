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
 * Moves the loads of scalars from array elements (`s = a[i]`) out of blocks that also compute, into a block of their
 * own right before: the RISC-V loads, and the rest computes with the loaded values (see the code generator's steps).
 */
class LoadSplitPass : public sdfg::passes::Pass {
public:
    std::string name() override {
        return "AxeleraLoadSplit";
    }
    bool run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
};

} // namespace docc::target::axelera::passes
