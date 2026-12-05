#pragma once

#include <llvm/IR/PassManager.h>

#include "docc/analysis/analysis.h"

namespace docc::passes {

/**
 * Adds the passes docc runs at the start of the pipeline, up to SDFGs in their target's precision: the canonicalization
 * lifting needs (inlining, simplification, loop rotation and simplification, switch lowering), lifting functions into
 * SDFGs, lifting contractions if @p einsum, and the contraction precision (ContractionPrecisionPass).
 *
 * @param lower_invoke whether to lower invokes into calls before lifting
 */
void add_lifting_passes(llvm::ModulePassManager& MPM, analysis::AnalysisManager& AM, bool einsum, bool lower_invoke);

} // namespace docc::passes
