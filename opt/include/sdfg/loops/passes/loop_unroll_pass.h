#pragma once

#include <cstdint>
#include <functional>
#include <string>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/passes/pass.h"
#include "sdfg/structured_control_flow/structured_loop.h"

namespace sdfg {
namespace loops {

/**
 * @brief Unrolls the loops a policy selects (see transformations::LoopUnroll), outermost first.
 *
 * The default policy unrolls every loop of at most @p max_iterations iterations. A target passes its own, such as
 * loops whose counter it cannot address otherwise; LoopUnroll's conditions apply in either case. Afterwards, the
 * constants that replaced the counters propagate into their uses (see passes::ConstantPropagation).
 */
class LoopUnrollPass : public ::sdfg::passes::Pass {
public:
    /// Whether to unroll @p loop, which runs a constant number of iterations.
    using Policy = std::function<
        bool(builder::StructuredSDFGBuilder&, analysis::AnalysisManager&, structured_control_flow::StructuredLoop&)>;

private:
    Policy policy_;
    int64_t max_iterations_;
    bool privatize_;

public:
    explicit LoopUnrollPass(int64_t max_iterations = 8, bool privatize = true);
    LoopUnrollPass(Policy policy, int64_t max_iterations, bool privatize = true);

    std::string name() override {
        return "LoopUnroll";
    }

    bool run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;
};

} // namespace loops
} // namespace sdfg
