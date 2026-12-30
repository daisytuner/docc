#pragma once

#include "sdfg/data_flow/access_node.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/transformations/transformation.h"

namespace sdfg {
namespace code_motion {
namespace transformations {

/**
 * @brief Splits the write of an access node out of a block into a new block before it.
 *
 * The new block computes @p target from copies of the code it depends on, with scalars written on the way renamed.
 * The block stops writing @p target, reads a scalar target from where the new block left it, and drops the code only
 * the target needed. Unlike BlockFission, the two parts may share inputs and intermediate values.
 *
 * Legal if the block is a child of a sequence; @p target is written once, by tasklets and library nodes without side
 * effects, from constants, array elements and scalars; the block does not need the old value of @p target elsewhere;
 * and no other block reads a scalar of the computation as this block leaves it.
 */
class BlockSplit : public ::sdfg::transformations::Transformation {
    structured_control_flow::Block& block_;
    const data_flow::AccessNode& target_;
    structured_control_flow::Block* first_ = nullptr;

public:
    BlockSplit(structured_control_flow::Block& block, const data_flow::AccessNode& target);

    std::string name() const override;

    bool can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void to_json(nlohmann::json& j) const override;

    static BlockSplit from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& j);

    /// The new block, which writes the target; null before apply().
    structured_control_flow::Block* first() const;
};

} // namespace transformations
} // namespace code_motion
} // namespace sdfg
