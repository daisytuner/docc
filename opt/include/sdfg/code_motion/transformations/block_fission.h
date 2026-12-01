#pragma once

#include <vector>

#include "sdfg/structured_control_flow/block.h"
#include "sdfg/transformations/transformation.h"

namespace sdfg {
namespace code_motion {
namespace transformations {

/**
 * @brief Splits a block into one block per weakly connected component of its dataflow
 *
 * The parts run one after another in the order their first nodes take in the dataflow's topological order, the last
 * in the block itself, which keeps its transition. A constant feeding several components counts towards none of
 * them; each part gets a copy. Legal if the block has at least two components, is movable (see code_motion::movable)
 * and no component writes a container another uses, as data or as a symbol: the components then run in any order.
 */
class BlockFission : public ::sdfg::transformations::Transformation {
    structured_control_flow::Block& block_;
    std::vector<structured_control_flow::Block*> parts_;

public:
    /// @param block A child of a sequence
    explicit BlockFission(structured_control_flow::Block& block);

    std::string name() const override;

    bool can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void to_json(nlohmann::json& j) const override;

    static BlockFission from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& j);

    /// The blocks @ref apply left, in order, ending with the block itself.
    const std::vector<structured_control_flow::Block*>& parts() const {
        return parts_;
    }
};

} // namespace transformations
} // namespace code_motion
} // namespace sdfg
