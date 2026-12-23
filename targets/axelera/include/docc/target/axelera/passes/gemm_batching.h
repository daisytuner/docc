#pragma once

#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/passes/pass.h>
#include <string>

namespace docc::target::axelera::passes {

using namespace sdfg;

/**
 * Replaces each sequential loop of the top level that runs one GEMM per iteration on views stepping by whole dense
 * matrices, as the Python frontend writes `a @ b` of a batch, by one batched float MatMul of those matrices, which
 * docc's contraction precision lowers, and the MVM runs, as one.
 * @return whether any loop was replaced
 */
class GemmBatchingPass : public sdfg::passes::Pass {
public:
    std::string name() override {
        return "AxeleraGemmBatching";
    }

    bool run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
};

} // namespace docc::target::axelera::passes
