#pragma once

#include "sdfg/data_flow/access_node.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/transformations/transformation.h"

namespace sdfg {
namespace reordering {
namespace transformations {

/**
 * @brief Splits the computation of a scalar out of a perfect nest of maps around one block.
 *
 * A new nest of the same maps runs first: it computes @p value and stores it to `container[index]`, @p index in terms
 * of its counters. The original nest reads it from there and drops the code only the value needed; an existing store
 * of the value to that element moves to the new nest. Without @p read_back, the original nest keeps computing the
 * value for its other uses, e.g. if the container must not be read.
 *
 * Legal if the value is a transient scalar written once that no other block reads, and BlockSplit can split it off.
 * With @p read_back, @p index must address a different element in every iteration (see ScalarExpansion). A store the
 * nest already makes keeps its memlet type; otherwise the container's type addresses the element.
 *
 * Composed of BlockSplit, ScalarExpansion and LoopDistribute, innermost map first.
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
