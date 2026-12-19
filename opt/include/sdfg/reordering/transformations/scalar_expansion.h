#pragma once

#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/transformations/transformation.h"

namespace sdfg {
namespace reordering {
namespace transformations {

/**
 * @brief Gives a scalar each iteration of a loop writes before it reads an element of its own.
 *
 * Every access of @p scalar in @p loop accesses `container[index]` instead, @p index in terms of the counters of
 * @p loop and the loops inside it around the accesses. A loop whose body hands a value from one child to a later one
 * in such a scalar can then be distributed (see LoopDistribute), as each iteration's value stays where it is. Stores
 * of the scalar to the same element, `container[index] = scalar`, are then redundant and go; their memlet's type
 * addresses the element, else @p container's type does.
 *
 * Legal if the scalar is a transient no read after the loop takes from it (blocks elsewhere write it before they
 * read it), every read of it in the loop follows a write in the same iteration, @p container is accessed in the loop
 * only by such stores, and @p index addresses a different element in every iteration: affine in the counters of loops
 * with constant iteration counts, whose steps are each at least the span of the smaller ones.
 */
class ScalarExpansion : public ::sdfg::transformations::Transformation {
    structured_control_flow::StructuredLoop& loop_;
    std::string scalar_;
    std::string container_;
    data_flow::Subset index_;

public:
    ScalarExpansion(
        structured_control_flow::StructuredLoop& loop,
        const std::string& scalar,
        const std::string& container,
        const data_flow::Subset& index
    );

    std::string name() const override;

    bool can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void to_json(nlohmann::json& j) const override;

    static ScalarExpansion from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& j);
};

} // namespace transformations
} // namespace reordering
} // namespace sdfg
