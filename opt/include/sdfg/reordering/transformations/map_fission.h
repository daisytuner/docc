#pragma once

#include "sdfg/data_flow/access_node.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/transformations/transformation.h"

namespace sdfg {
namespace reordering {
namespace transformations {

/**
 * @brief Splits the computation of a scalar out of a perfect nest of maps around one block, expanding the scalar into
 *        a container with an element per iteration.
 *
 * A new nest of the same maps, under counters of its own, runs before the nest: it computes @p value from what the
 * block computes it from and stores it to `container[index]`, @p index in terms of the nest's counters. The nest then
 * reads it from there, and drops the code only the value needed. A store of the value to the same element of
 * @p container, which the new nest makes now, goes from the nest too. Without @p read_back, the nest keeps computing
 * the value for its other uses, as where it must not read the container, such as an argument it may only write.
 *
 * Legal if the nest is a perfect nest of maps around a block, the value is a scalar the block writes once, and what
 * it is computed from are tasklets, library nodes without side effects and scalars the block writes and reads alone,
 * besides the elements it reads from arrays: maps carry no dependence between iterations, so computing the value of
 * every iteration first reads what each would. A store the nest already makes keeps its memlet's type; otherwise the
 * container's type addresses the element.
 *
 * It composes generic transformations: BlockSplit computes the value (or, without @p read_back, its store) in a block
 * before the rest, ScalarExpansion gives each iteration its own element of @p container, and LoopDistribute splits
 * the nest, innermost map first.
 */
class MapFission : public ::sdfg::transformations::Transformation {
    structured_control_flow::Map& map_;
    const data_flow::AccessNode& value_;
    std::string container_;
    data_flow::Subset index_;
    bool read_back_;
    structured_control_flow::Map* first_ = nullptr;

public:
    /// @param container an existing container; its type gives the memlets' base type
    MapFission(
        structured_control_flow::Map& map,
        const data_flow::AccessNode& value,
        const std::string& container,
        const data_flow::Subset& index,
        bool read_back = true
    );

    std::string name() const override;

    bool can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void to_json(nlohmann::json& j) const override;

    static MapFission from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& j);

    /// The outer map of the new nest, which computes the value; null before apply().
    structured_control_flow::Map* first() const;
};

} // namespace transformations
} // namespace reordering
} // namespace sdfg
