#pragma once

#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/passes/pass.h>
#include <sdfg/passes/pipeline.h>
#include <string>

namespace docc::target::axelera::scheduling {

using namespace sdfg;

/**
 * Brings the SDFG into the Axelera normal form (see SDFGScheduler): placed copies, perfect nests of independent
 * computations, staged indirect accesses, delinearized maps and collapsed rows, with the blocks the rewrites
 * leave apart fused afterwards.
 */
class NormalFormPass : public sdfg::passes::Pass {
    /// The rewrites, run to a fixed point.
    static sdfg::passes::Pipeline rewrites();

    /// Fuses the blocks the rewrites leave apart.
    static sdfg::passes::Pipeline cleanup();

public:
    std::string name() override {
        return "AxeleraNormalForm";
    }

    bool run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
};

} // namespace docc::target::axelera::scheduling
