#pragma once

#include "sdfg/structured_control_flow/map.h"
#include "sdfg/transformations/transformation.h"

namespace docc::target::axelera::transformations {

using namespace sdfg;

/**
 * @brief Fuses two consecutive maps over the same iterations into one map that runs both bodies in turn.
 *
 * Unlike docc's MapFusion, which inlines a producer at each of its consumer's reads, the bodies stay whole: the
 * second map's body follows the first's inside the shared loop, with its induction variable renamed. A row-wise
 * chain such as the squares, sum, square root and scaling of RMSNorm thus becomes one loop over rows whose body
 * keeps its inner loops, so that each row is finished before the next starts.
 *
 * Iteration i of the fused map runs both bodies for i only, so it is legal if no iteration of one map touches
 * what another iteration of the other writes. That holds if every container that either map writes and both
 * access is accessed by tasklets in blocks owned by i: in the one dimension of its subsets that depends on i, as
 * a·i + o + r with the same constant a > 0 and offset o in both maps, o of symbols neither map writes (such as the
 * counter of a loop around them) and r in [0, a) over the inner loops, and nowhere else.
 *
 * @note Both maps must be children of the same sequence, the second right after the first unless
 *       @p require_consecutive is false, as for checking maps that what lies between them will not separate, with the
 *       same init, bound and update. Their bodies must hold only blocks, branches and loops with constant bounds.
 */
class OuterMapFusion : public sdfg::transformations::Transformation {
    structured_control_flow::Map& first_;
    structured_control_flow::Map& second_;
    bool require_consecutive_;

public:
    OuterMapFusion(
        structured_control_flow::Map& first, structured_control_flow::Map& second, bool require_consecutive = true
    );

    std::string name() const override;

    bool can_be_applied(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;

    void apply(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;

    void to_json(nlohmann::json& j) const override;

    static OuterMapFusion from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& j);
};

} // namespace docc::target::axelera::transformations
