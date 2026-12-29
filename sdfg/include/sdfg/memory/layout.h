/**
 * @file memory_layout_analysis.h
 * @brief Analysis for inferring memory layouts of memlets
 *
 * This analysis attempts to infer the memory layout of memlets using
 * symbolic assumptions to interpret linearized subset expressions.
 */

#pragma once

#include <functional>
#include <map>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <string>

#include "sdfg/analysis/analysis.h"
#include "sdfg/analysis/assumptions_analysis.h"
#include "sdfg/data_flow/memlet.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/control_flow_node.h"
#include "sdfg/symbolic/extreme_values.h"
#include "sdfg/symbolic/symbolic.h"

namespace sdfg {
namespace users {
class User;
}
namespace analysis {
using users::User;
}
namespace memory {

typedef math::tensor::TensorLayout Layout;

struct Access {
    std::string container; // Container name
    data_flow::Subset min_subset; // Minimum accessed indices in this tile
    data_flow::Subset max_subset; // Maximum accessed indices (empty for point tiles: max == min)
    Layout layout; // Inferred tile layout at this loop level
    bool first_dim_bounded; // True if first dimension is bounded (Tensor/Array), false for unbounded pointers

    // A pre-ranged access already spans its full accessed region in [min_subset,
    // max_subset] (e.g. a library-node operand whose offset was partitioned into
    // per-dimension bases). During merge its min gets only a lower bound and its
    // max only an upper bound. A point access (false) samples a single index that
    // must be swept over its own symbols' ranges, so both bounds apply to it.
    bool pre_ranged = false;

    /// A trivial (point) tile: a single index per dimension (min == max), as
    /// opposed to a bounded range. Point tiles leave `max_subset` empty.
    bool is_point() const;

    /// The upper index per dimension: `max_subset`, or `min_subset` for point
    /// tiles (which omit `max_subset` since it would equal `min_subset`).
    const data_flow::Subset& upper_subset() const {
        return max_subset.empty() ? min_subset : max_subset;
    }

    /// Per-dimension bounding box extents: max[d] - min[d] + 1.
    /// Returns `SymEngine::null` in slot `d` if that extent would depend on an
    /// unbounded leading-dimension sentinel. Callers MUST check each entry for null
    /// before using it.
    symbolic::MultiExpression extents() const;

    /// Per-dimension extents with min/max resolved to upper bounds via overapproximation.
    /// Returns `SymEngine::null` in slot `d` if that extent would depend on an
    /// unbounded leading-dimension sentinel. Callers MUST check each entry for null.
    symbolic::MultiExpression extents_approx() const;

    /// First and last linear element addresses: offset + sum(stride[d] * idx[d]).
    /// Returns `{SymEngine::null, SymEngine::null}` if either endpoint would depend
    /// on an unbounded leading-dimension sentinel (e.g. a layout whose strides
    /// reference an unknown shape entry). Callers MUST check `.first.is_null()` /
    /// `.second.is_null()` before using the result.
    std::pair<symbolic::Expression, symbolic::Expression> contiguous_range() const;
};

/// Which accesses of a library-node operand @ref operand_layout describes.
enum class OperandAccess { Read, Write, Any };

/**
 * @brief The elements a library node accesses through the bare base pointer @p memlet hands it
 *
 * The layout its `pointer_access_type` reports for @p access (for `Any`, the read layout, else the write layout),
 * else the operand's `Tensor` type's layout. The one definition of a library node's footprint, shared by the
 * analyses and transformations that bound accesses.
 * @param memlet An input memlet (AccessNode -> LibraryNode) with an empty subset
 * @return None if @p memlet is no such operand or neither bounds the elements
 */
std::optional<Layout> operand_layout(const data_flow::Memlet& memlet, OperandAccess access);

/**
 * @brief Which dimension of @p from each dimension of @p access indexes
 *
 * An access of a container that @p from lays out addresses its elements with @p from's dimensions if it starts at
 * the same offset and each of its dimensions of extent other than one strides as a dimension of @p from (each one
 * at most once): it may permute and squeeze them. Extent-one dimensions index none.
 * @return None if @p access addresses the elements otherwise
 */
std::optional<std::vector<std::optional<size_t>>> dimensions_in(const Layout& access, const Layout& from);

/// @p access, whose dimensions index @p dimensions of a layout like @p to, addressing the elements @p to lays out.
Layout relocate(const Layout& access, const std::vector<std::optional<size_t>>& dimensions, const Layout& to);

/// The address in @p to of the element at @p index of an access whose dimensions index @p dimensions of @p to.
symbolic::Expression
relocate(const data_flow::Subset& index, const std::vector<std::optional<size_t>>& dimensions, const Layout& to);

struct AccessGroup {
    Access tile; // Bounding box for this group
    std::vector<const data_flow::Memlet*> memlets; // Memlets belonging to this group
};

/**
 * @class LayoutAnalysis
 * @brief Analysis that infers the assumed memory layouts of memlets
 *
 * This analysis attempts to infer the memory layout of memlets using
 * symbolic assumptions to interpret linearized subset expressions.
 *
 * The technique is based on the algorithm described in:
 * "Optimistic Delinearization of Parametrically Sized Arrays"
 * by Grosser et al.
 * https://dl.acm.org/doi/10.1145/2751205.2751248
 */
class LayoutAnalysis : public analysis::Analysis {
private:
    std::unordered_map<const data_flow::Memlet*, Access> accesses_;
    // Per node, the memlets in its subtree whose accesses are recorded, and the nodes whose tiles are up to date.
    // Queries compute a scope that is not, from its children that are not either: after a local invalidation, only
    // what is queried is computed again.
    std::unordered_map<const structured_control_flow::ControlFlowNode*, std::vector<const data_flow::Memlet*>>
        scope_memlets_;
    // Per node, the containers its subtree accesses at elements no recorded access describes (e.g. an index that
    // does not delinearize). A tile of only the recorded accesses would miss those elements, so they get none.
    std::unordered_map<const structured_control_flow::ControlFlowNode*, std::unordered_set<std::string>>
        unrecorded_containers_;
    // Per node, the containers its subtree writes, induction variables included. A scalar index symbol outside this
    // set holds one value throughout the node, so it is opaque there like a parameter.
    std::unordered_map<const structured_control_flow::ControlFlowNode*, std::unordered_set<std::string>>
        data_dependent_symbols_;
    std::unordered_set<const structured_control_flow::ControlFlowNode*> computed_;
    analysis::AnalysisManager* analysis_manager_ = nullptr;
    std::map<std::pair<const structured_control_flow::ControlFlowNode*, std::string>, Access> tiles_;
    std::map<std::pair<const structured_control_flow::ControlFlowNode*, std::string>, std::vector<AccessGroup>>
        tile_groups_;

    // Owned, branch-condition-aware `AssumptionsAnalysis` instance. The
    // manager-cached AA is kept cheap and does NOT refine branch
    // assumptions; MLA's per-scope tile inference must see the refined
    // halo-style coupled constraints emitted at IfElse guards, so it owns
    // its own instance rebuilt on every `run()`.
    std::unique_ptr<analysis::AssumptionsAnalysis> detailed_assumptions_;

    // Per-run bounds/proof caches, shared by all blocks with the same assumption set.
    std::unordered_map<const symbolic::Assumptions*, std::unique_ptr<symbolic::AssumptionsBounds>> bounds_cache_;

    void traverse(structured_control_flow::ControlFlowNode& node, analysis::AnalysisManager& analysis_manager);

    /// Computes the tiles of @p scope if they are not up to date.
    void ensure(const structured_control_flow::ControlFlowNode& scope) const;

    /// Records the accesses of @p block; adds to @p unrecorded the containers it accesses at elements it records none
    /// of.
    void process_block(
        structured_control_flow::Block& block,
        std::unordered_set<std::string>& unrecorded,
        analysis::AnalysisManager& analysis_manager
    );

    void record_access(const data_flow::Memlet& memlet, Access access);

    void merge_scope_layouts(
        structured_control_flow::ControlFlowNode& scope,
        const std::vector<const data_flow::Memlet*>& memlets,
        analysis::AnalysisManager& analysis_manager
    );

    void compute_tile_groups(
        structured_control_flow::ControlFlowNode& scope,
        const std::string& container,
        const std::vector<const data_flow::Memlet*>& memlets,
        const Layout& reference_layout,
        size_t ndims,
        symbolic::BoundAnalysis& ba_tight,
        symbolic::BoundAnalysis& ba_loose,
        const std::function<bool(const symbolic::Expression&)>& bounds_are_sound
    );

protected:
    void run(analysis::AnalysisManager& analysis_manager) override;

public:
    LayoutAnalysis(StructuredSDFG& sdfg);
    LayoutAnalysis(StructuredSDFG& sdfg, const Options& options);

    std::string name() const override {
        return "LayoutAnalysis";
    }

    /// Marks the subtree of @p changed and the scopes around it as out of date; queries compute them again.
    bool invalidate(structured_control_flow::ControlFlowNode& changed) override;

    /**
     * @brief Get the inferred memory layout for a memlet
     * @param memlet The memlet to query
     * @return A pointer to the inferred memory layout information if inference was successful, nullptr otherwise
     */
    const Access* access(const data_flow::Memlet& memlet) const;

    /**
     * @brief Get the inferred memory layout for a container at a specific scope
     * @param scope The structured control-flow scope to query (Sequence, IfElse, While, StructuredLoop)
     * @param container The container name
     * @return A pointer to the memory tile at that scope, nullptr if not available
     */
    const Access* tile(const structured_control_flow::ControlFlowNode& scope, const std::string& container) const;

    /**
     * @brief Get tile groups for a container at a specific scope
     * @param scope The structured control-flow scope to query
     * @param container The container name
     * @return A pointer to the vector of tile groups, nullptr if not available
     */
    const std::vector<AccessGroup>*
    tile_groups(const structured_control_flow::ControlFlowNode& scope, const std::string& container) const;

    /**
     * @brief Get the tile group containing a specific memlet at a scope
     * @param scope The structured control-flow scope to query
     * @param memlet The memlet to find
     * @return A pointer to the tile group containing the memlet, nullptr if not found
     */
    const AccessGroup*
    tile_group_for(const structured_control_flow::ControlFlowNode& scope, const data_flow::Memlet& memlet) const;
};

/**
 * The subsets @p user addresses, one per memlet of its access node: the indices LayoutAnalysis delinearizes it to
 * where it does, so that `A[i*N + j]` compares as `A[i, j]`, else the memlet's subset. A use that is no access node,
 * as a symbol in a header, gives its own subsets.
 */
std::vector<data_flow::Subset> indices(analysis::User& user, const LayoutAnalysis& layouts);

/**
 * Whether the memlets on @p container access its memory as elements of different widths (types::width_compatible).
 * Their indices count different units, so neither the subsets nor the accesses LayoutAnalysis records compare:
 * analyses that compare them must treat such a container as accessed anywhere.
 *
 * Only the container's own memlets count, the accesses those analyses compare; accesses through other containers
 * that alias it are the pointer facts' to judge. Which memlets access elements, and as what, is TypeAnalysis's rule
 * (analysis::element_access); TypeAnalysis applies it over alias classes instead, for the memory itself.
 */
bool mixed_widths(const Function& function, analysis::AnalysisManager& analysis_manager, const std::string& container);

} // namespace memory
} // namespace sdfg
