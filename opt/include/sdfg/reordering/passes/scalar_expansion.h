#pragma once

#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "sdfg/passes/pass.h"
#include "sdfg/structured_control_flow/structured_loop.h"

namespace sdfg {
namespace reordering {

/**
 * Expands the scalars that carry a value from one child of a loop body to another, such as a reduction's accumulator
 * from its initialization through the reduction to a store, into stack arrays (transformations::ScalarExpansion), so
 * that the loop can be distributed into its children (transformations::LoopDistribute). A loop's scalars are expanded
 * only if all of them can be.
 */
class ScalarExpansionPass : public ::sdfg::passes::Pass {
public:
    std::string name() override {
        return "ScalarExpansion";
    }

    bool run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    /**
     * Expands the scalars that carry a value from one piece of @p loop's body to another, all or none.
     * @param pieces the indices of the children that start a piece, the first child's implied; none makes every child
     *        a piece of its own. Scalars only the children of one piece hand each other stay scalars.
     * @return per scalar expanded, the array it became; none if one of them cannot be expanded
     */
    static std::optional<std::vector<std::pair<std::string, std::string>>> expand(
        builder::StructuredSDFGBuilder& builder,
        analysis::AnalysisManager& analysis_manager,
        structured_control_flow::StructuredLoop& loop,
        const std::set<size_t>& pieces = {}
    );
};

} // namespace reordering
} // namespace sdfg
