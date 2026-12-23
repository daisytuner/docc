#pragma once

#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/passes/pass.h>
#include <string>

namespace docc::target::axelera::passes {

using namespace sdfg;

/// Pads dense, exclusively read GEMM arguments to a whole-PWORD K, recording runtime input packing.
class GemmPackingPass : public sdfg::passes::Pass {
public:
    std::string name() override {
        return "AxeleraGemmPacking";
    }

    bool run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
};

} // namespace docc::target::axelera::passes
