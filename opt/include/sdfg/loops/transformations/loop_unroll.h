#pragma once

#include <vector>

#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/transformations/transformation.h"

namespace sdfg {
namespace loops {
namespace transformations {

/**
 * @brief Unrolls a loop fully: one copy of its body per iteration, in order, in place of the loop.
 *
 * In copy k, the loop's induction variable is its value in iteration k, init + k * stride, in every expression and as
 * a constant where the body reads it as data. Counters of loops inside the body get fresh containers in every copy
 * but the first. With @p privatize, so do the transients only the body uses whose every read in the body is reached
 * only by writes in the body that dominate it: each iteration's values are its own, so the copies may keep them apart,
 * as a target needing a single writer per value does. A transient a read takes from an earlier iteration, such as a
 * running sum, stays shared.
 *
 * Applicable if the loop runs a constant, positive number of iterations and is a child of a sequence; structured loops
 * neither write their induction variable nor leave their body early (see WhileToForConversion). If the induction
 * variable is used after the loop, it is assigned its final value after the copies.
 *
 * Unlike UnrollTransform, which keeps the loop and only asks the backend compiler to unroll it.
 */
class LoopUnroll : public ::sdfg::transformations::Transformation {
    structured_control_flow::StructuredLoop& loop_;
    bool privatize_;
    std::vector<structured_control_flow::Sequence*> copies_;

public:
    explicit LoopUnroll(structured_control_flow::StructuredLoop& loop, bool privatize = true);

    std::string name() const override;

    bool can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void to_json(nlohmann::json& j) const override;

    static LoopUnroll from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& j);

    /// The copies of the body, one per iteration in order; empty before apply().
    const std::vector<structured_control_flow::Sequence*>& copies() const;
};

} // namespace transformations
} // namespace loops
} // namespace sdfg
