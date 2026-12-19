/**
 * @file map_subset_simplification.h
 * @brief Pass for simplifying mixed-radix index expressions in memlet subsets
 *
 * This pass simplifies index expressions that arise from MapCollapse.
 * When a nested loop is collapsed into a single loop with index `i`,
 * array accesses become expressions like:
 *
 *   s0*(i/s0) + s1*((i/s1)%d1) + s2*((i/s2)%d2) + (i%d3)
 *
 * For C-contiguous arrays where s[k] = product of dimensions after k, this
 * expression equals `i` (mixed-radix number theorem). This pass recognizes
 * and simplifies such patterns.
 *
 * The pass only applies to Maps in loop normal form (init=0, stride=1) where
 * the index is proven non-negative.
 */

#pragma once

#include <string>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/passes/pass.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/visitor/structured_sdfg_visitor.h"

namespace sdfg {
namespace passes {

/**
 * @class MemletSimplification
 * @brief Simplifies mixed-radix index expressions in memlet subsets
 *
 * This pass targets memlets with single-element subsets (flat pointer accesses)
 * within Maps that are in loop normal form. It recognizes patterns of the form:
 *
 *   sum of stride[k] * ((idx / stride[k]) % dim[k])
 *
 * where the strides form a C-contiguous layout, and simplifies them to just `idx`.
 *
 * Prerequisites:
 * - MapCollapse has been applied (creates div/mod decomposition)
 * - Maps are in loop normal form (zero init, unit stride)
 */
class MemletSimplification : public visitor::NonStoppingStructuredSDFGVisitor {
public:
    /**
     * @brief Constructs a new MemletSimplification pass
     * @param builder The structured SDFG builder
     * @param analysis_manager The analysis manager
     */
    MemletSimplification(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager);

    /**
     * @brief Returns the name of the pass
     * @return The string "MemletSimplification"
     */
    static std::string name() {
        return "MemletSimplification";
    }

    /**
     * @brief Accepts a Map and simplifies memlet subsets in immediate blocks
     * @param map The map to process
     * @return true if any memlet subsets were simplified
     */
    virtual bool accept(structured_control_flow::Map& map) override;

    /**
     * @brief Simplifies a mixed-radix decomposition of @p base in @p expr to the base itself
     *
     * Matches `f * (sum_k d_k * ((base / d_k) % m_k)) + rest`, where the innermost digit has d = 1, each d_{k+1} =
     * d_k * m_k, the outermost digit has no modulus, and f, d, m and rest are free of the base (symbolic or not),
     * and returns `f * base + rest`. This is what MapCollapse's index recovery leaves in a subset that was affine in
     * the collapsed counters with row-major coefficients. Valid for a non-negative base.
     * @return the simplified expression, or nullopt if @p expr uses the base otherwise
     */
    static std::optional<symbolic::Expression>
    simplify_index(const symbolic::Expression& expr, const symbolic::Symbol& base);
};

typedef VisitorPass<MemletSimplification> MemletSimplificationPass;

} // namespace passes
} // namespace sdfg
