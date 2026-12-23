#pragma once

#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/passes/pass.h>
#include <string>

namespace docc::target::axelera::passes {

using namespace sdfg;

/// Throws if a float contraction is left for the target: the MVM multiplies int8 only, so float matmuls need a
/// contraction precision (ozaki1, the default, or int8) rather than native.
class FloatContractionCheckPass : public sdfg::passes::Pass {
    std::string contraction_precision_;

public:
    explicit FloatContractionCheckPass(std::string contraction_precision)
        : contraction_precision_(std::move(contraction_precision)) {
    }

    std::string name() override {
        return "AxeleraFloatContractionCheck";
    }

    bool run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
};

} // namespace docc::target::axelera::passes
