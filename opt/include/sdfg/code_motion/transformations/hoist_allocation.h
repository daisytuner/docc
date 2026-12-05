#pragma once

#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/for.h"
#include "sdfg/transformations/transformation.h"

namespace sdfg {
namespace code_motion {
namespace transformations {

/**
 * @brief Allocates a buffer a sequential loop's body allocates and frees in every iteration once around the loop
 *
 * @p allocation, a block of the body holding nothing but a malloc of a transient, moves before the loop, and
 * @p release, a later block of the body holding nothing but its free, after it: what an allocation holds is
 * undefined, so one buffer serves every iteration. Unlike HoistChild, which keeps what one child computes, this keeps
 * the buffer's lifetime: no iteration uses it outside its own allocation and free. Legal if
 * - the loop is a sequential For: the iterations of a map would share the buffer,
 * - the size uses neither the loop's counter nor any symbol the loop writes,
 * - the body uses the buffer only while it lives (memory::confined), and
 * - no child between @p allocation and @p release captures, overwrites or lets the pointer escape (memory::uses).
 *
 * The loop may run no iteration, and break, continue or return in the body; the buffer is then allocated and freed
 * once more, or freed where the body leaked it.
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

} // namespace transformations
} // namespace code_motion
} // namespace sdfg
