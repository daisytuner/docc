#pragma once

#include <string>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/passes/pass.h"
#include "sdfg/plugins/targets.h"

namespace sdfg {
namespace fp_math {

/**
 * @brief Reciprocal math (like `-freciprocal-math`): divides by reciprocals computed once per value rather than once
 * per use.
 *
 * - `a / s[E]`, for a float transient `s` that one memlet writes, only divisions like this read, and an `E` the
 *   innermost loop around the division does not index, becomes `a * r[E]`, with `r[k] = 1 / s[k]` computed right after
 *   `s[k]` is written, in the same loops. `s` is then dead, so the rewrite stores no more than before;
 * - `a / c`, for a float constant `c` whose reciprocal is finite, becomes `a * (1 / c)`, the reciprocal folded.
 *
 * Both round twice instead of once and so change results, unless the target divides by multiplying with a reciprocal
 * anyway, as units without a divider do.
 */
class ReciprocalMathPass : public passes::Pass {
public:
    std::string name() override {
        return "ReciprocalMath";
    }

    bool run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;
};

/// Applies @ref ReciprocalMathPass if docc::target::resolve_reciprocal_math holds for @p options and @p target; run by
/// every frontend before scheduling.
bool reciprocal_math(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    const docc::target::TargetOptions& options,
    const docc::target::DoccTarget* target
);

} // namespace fp_math
} // namespace sdfg
