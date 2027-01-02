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
 * Gives every reduction's accumulator initialization (`acc = constant`) a block of its own right before the reduction:
 * datapaths, and ReductionStorePass, take the block before a reduction as its initialization alone. Block fusion may
 * merge it into a block that also does other work, such as a scalar computation that happened to precede it, and the
 * PyTorch frontend allocates the next operation's output between the two.
 */
class ReductionInitSplitPass : public sdfg::passes::Pass {
public:
    std::string name() override {
        return "AxeleraReductionInitSplit";
    }
    bool run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
};

} // namespace docc::target::axelera::passes
