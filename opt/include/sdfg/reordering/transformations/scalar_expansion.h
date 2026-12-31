#pragma once

#include <string>
#include <vector>

#include "sdfg/data_flow/access_node.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/transformations/transformation.h"

namespace sdfg {
namespace reordering {
namespace transformations {

/**
 * @brief Gives each iteration of a loop nest its own element of a scalar it writes before reading
 *
 * The scalar is the container of @p access, an access node in @p loop. The expanded loops are @p loop and the
 * structured loops inside it around every access of the scalar in it, outermost first. Applied, a new transient stack
 * array holds one element per iteration of these loops, indexed by `counter - init` for each, and every access of the
 * scalar in @p loop, including the accumulators of reductions, addresses that element. The loop can then be
 * distributed (see LoopDistribute). Legal if
 * - the scalar is a transient scalar whose address is never taken (no views or moves of it), used in @p loop only by
 *   access nodes,
 * - the expanded loops have unit stride and a constant bound on their iteration count (its over-approximation, see
 *   StructuredLoop::num_iterations_approx, sizes the array),
 * - no expanded loop carries a read of the scalar over its iterations (LoopCarriedDependencyAnalysis): every read sees
 *   a write of the same iteration, so no iteration reads another's element, and
 * - the scalar is dead after @p loop (memory::Liveness), so that the value the last iteration leaves is not needed.
 */
class ScalarExpansion : public ::sdfg::transformations::Transformation {
    structured_control_flow::StructuredLoop& loop_;
    const data_flow::AccessNode& access_;

    /// The expanded loops, outermost first (set by can_be_applied).
    std::vector<structured_control_flow::StructuredLoop*> loops_;
    std::string expanded_;

public:
    ScalarExpansion(structured_control_flow::StructuredLoop& loop, const data_flow::AccessNode& access);

    std::string name() const override;

    bool can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void to_json(nlohmann::json& j) const override;

    static ScalarExpansion from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& j);

    /// The array the scalar became (set by apply).
    const std::string& expanded_container() const {
        return expanded_;
    }
};

} // namespace transformations
} // namespace reordering
} // namespace sdfg
