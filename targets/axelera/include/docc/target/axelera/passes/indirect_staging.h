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

class IndirectStagingPass : public sdfg::passes::Pass {
public:
    std::string name() override {
        return "AxeleraIndirectStaging";
    }
    bool run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
};

} // namespace docc::target::axelera::passes
