#pragma once

#include "sdfg/passes/pass.h"

namespace sdfg {
namespace passes {

/**
 * @brief Fills the opaque pointers nested in memlet base types from analysis::TypeAnalysis.
 *
 * Producers such as the LLVM frontend lift nested pointer accesses with opaque inner pointers, e.g. a pointer load
 * `q = *p` as a dereference memlet with base type `Pointer(Pointer())`. If the memory those inner pointers point to
 * is Homogeneous or PseudoHeterogeneous, the pass writes its canonical element into the base type
 * (`Pointer(Pointer(Float))`), level by level (analysis::TypeAnalysis::refined_type).
 *
 * Matches every memlet (computational, reference and dereference) on the side of its container. Changes only opaque
 * pointers below a base type's outermost level: scalars, structures, typed pointers, an opaque base type and
 * container declarations stay as they are. Pointers to Heterogeneous or Unknown memory and to recursive data stay
 * opaque. Idempotent: a second run changes nothing.
 */
class TypeInferencePass : public Pass {
public:
    std::string name() override;

    /// @return Whether a memlet base type changed
    bool run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;
};

} // namespace passes
} // namespace sdfg
