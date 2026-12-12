#pragma once

#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/for.h"
#include "sdfg/transformations/transformation.h"

namespace sdfg::code_motion::transformations {

/**
 * Reuses a transient malloc/free pair across a nonempty sequential loop without early exits. The allocation size
 * must be invariant and not locally aliased, and the pointer confined to its lifetime and inaccessible outside the
 * loop. Allocation failures and allocator side effects are assumed unobservable for the transient buffer.
 */
class HoistAllocation : public ::sdfg::transformations::Transformation {
    structured_control_flow::For& loop_;
    structured_control_flow::Block& allocation_;
    structured_control_flow::Block& release_;

public:
    HoistAllocation(
        structured_control_flow::For& loop,
        structured_control_flow::Block& allocation,
        structured_control_flow::Block& release
    );

    std::string name() const override;
    bool can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;
    void apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;
    void to_json(nlohmann::json& j) const override;
    static HoistAllocation from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& j);
};

} // namespace sdfg::code_motion::transformations
