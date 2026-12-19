#pragma once

#include "sdfg/data_flow/access_node.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/transformations/transformation.h"

namespace sdfg {
namespace code_motion {
namespace transformations {

/**
 * @brief Splits the write of an access node out of a block into a block of its own before it.
 *
 * The new block computes what @p target is written, from copies of everything that computation reads in the block,
 * and writes it; the scalars it writes on the way take names of their own. The block then no longer writes @p target:
 * it reads a scalar target from where the new block left it, and drops what only computed it. What else of the
 * computation the block still uses, it computes as before.
 *
 * Unlike BlockFission, which separates parts of the dataflow that share nothing, the parts here may share inputs and
 * intermediate values: the new block computes its own copy of them.
 *
 * Legal if the block is a child of a sequence, @p target is written once in it, by tasklets and library nodes
 * without side effects, from constants, elements of arrays and scalars; and no other block reads a value a scalar
 * of the computation holds after the block, as it does not hold it any more where the block drops it.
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
