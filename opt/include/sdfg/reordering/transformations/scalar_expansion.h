#pragma once

#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/transformations/transformation.h"

namespace sdfg {
namespace users {
class UsersView;
}
namespace reordering {
namespace transformations {

/**
 * @brief Gives each iteration of a loop its own element for a scalar it writes before reading.
 *
 * Every access of @p scalar in @p loop becomes `container[index]`, with @p index in terms of the loop counters. The
 * loop can then be distributed (see LoopDistribute). Stores `container[index] = scalar` become redundant and are
 * removed; their memlet type addresses the element, else the container's type does.
 *
 * Legal if the scalar is transient and not used after the loop; every read in the loop follows a write in the same
 * iteration; @p container is accessed in the loop only by such stores; all accesses sit in the same loops; and
 * @p index addresses a different element in every iteration: affine in the counters of loops with constant iteration
 * counts, each step at least the span of the smaller ones, the other symbols unmodified in the loop.
 *
 * The caller picks a container the loop may overwrite; its use outside the loop is not checked.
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

    /// Whether `container[index]`, the container of @p type, is a different element in every iteration of @p loops,
    /// the loops around the accesses in @p body.
    static bool distinct_elements(
        const types::IType& type,
        const data_flow::Subset& index,
        const std::vector<structured_control_flow::StructuredLoop*>& loops,
        users::UsersView& body
    );
};

} // namespace transformations
} // namespace reordering
} // namespace sdfg
