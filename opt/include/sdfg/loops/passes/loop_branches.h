#pragma once

#include <cstddef>
#include <string>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/passes/pass.h"
#include "sdfg/structured_control_flow/structured_loop.h"

namespace sdfg {
namespace loops {

/// Drops the branches inside @p loop that never run within its iterations and inlines one that always runs, for
/// conditions comparing its induction variable with constants; @p loop must step by 1 between constants. Whether any
/// branch folded.
bool fold_loop_branches(builder::StructuredSDFGBuilder& builder, structured_control_flow::StructuredLoop& loop);

/**
 * @brief Folds branches that the range of an enclosing loop decides.
 *
 * In every loop stepping by 1 between constants, a branch whose condition compares the induction variable with
 * constants, such as `if (j < 32)` in a loop over [0, 32), is dropped if it never runs and inlined if it always runs.
 * Splitting, peeling or tiling a loop narrows ranges such that branches become decided.
 */
class LoopBranchFoldingPass : public ::sdfg::passes::Pass {
public:
    std::string name() override {
        return "LoopBranchFolding";
    }

    bool run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;
};

/**
 * @brief Splits loops where branches on their induction variable change, so that the branches fold.
 *
 * Branches that compare the induction variable with constants, such as the halves of a concatenation
 * `if (j < 32) ... else ...`, make the body differ between ranges of iterations. The loop is split with LoopSplit into
 * one loop per range, in order, and in each the branches fold (fold_loop_branches). Maps among the parts count from
 * zero, their bodies reading the counter shifted, unless the counter is read as data; other loops keep the iterations
 * they had.
 *
 * A loop splits only if it steps by 1 between constants, every condition on its induction variable inside it compares
 * an affine expression of it alone, so that no branch on it is left in any part, and it splits into at most
 * @p max_parts loops.
 */
class BranchLoopSplitPass : public ::sdfg::passes::Pass {
    size_t max_parts_;

public:
    explicit BranchLoopSplitPass(size_t max_parts = 8);

    std::string name() override {
        return "BranchLoopSplit";
    }

    bool run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;
};

} // namespace loops
} // namespace sdfg
