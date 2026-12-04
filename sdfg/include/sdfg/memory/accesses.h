#pragma once

#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "sdfg/analysis/analysis.h"
#include "sdfg/memory/region.h"
#include "sdfg/structured_control_flow/control_flow_node.h"
#include "sdfg/symbolic/assumptions.h"

namespace sdfg {
namespace memory {

/// How a subtree uses a container.
struct Use {
    bool reads = false;
    bool writes = false;
    /// The boxes around the elements it may access; none if any.
    std::optional<std::vector<Box>> boxes;
};

/// How a subtree uses each container it uses: computed once, compared with several others.
using Accesses = std::map<std::string, Use>;

/**
 * @brief How each subtree uses each container, cached per node
 *
 * The elements a subtree accesses are the boxes LayoutAnalysis bounds them by: a block's per memlet, another node's
 * per access group. A container is accessed anywhere if the subtree uses it as a symbol, views, moves, captures or
 * invalidates its pointer, or touches it through a memlet no box covers. Whether it reads or writes a container
 * follows the users and the library nodes' pointer metadata (memory::uses).
 *
 * Any change invalidates every entry: a removed node's address may come back as a new node's. Debug builds compute
 * each cached entry again on every query and throw if it went stale.
 */
class AccessAnalysis : public analysis::Analysis {
    analysis::AnalysisManager* analysis_manager_ = nullptr;
    std::unordered_map<const structured_control_flow::ControlFlowNode*, Accesses> accesses_;

    Accesses compute(structured_control_flow::ControlFlowNode& node) const;

protected:
    void run(analysis::AnalysisManager& analysis_manager) override;

public:
    AccessAnalysis(StructuredSDFG& sdfg);

    std::string name() const override {
        return "AccessAnalysis";
    }

    bool invalidate(structured_control_flow::ControlFlowNode& changed) override;

    /// How @p node uses each container it uses.
    const Accesses& accesses(structured_control_flow::ControlFlowNode& node);
};

/// The kinds of dependences between two subtrees @ref may_conflict looks for.
struct Dependences {
    bool flow = true; ///< the first writes what the second reads
    bool anti = true; ///< the first reads what the second writes
    bool output = true; ///< both write the same
};

/**
 * Whether subtrees accessing @p first and @p second may depend on one another by one of @p kinds: unless, for every
 * container the kinds relate, the elements they access are disjoint. With all kinds, the two may compute differently
 * in the other order.
 *
 * @param scope Assumptions on the symbols both use. Symbols constant in it take the same value in both subtrees;
 *        the others, e.g. the counter of a loop around both marked non-constant, take any values in each.
 */
bool may_conflict(
    const Accesses& first, const Accesses& second, const symbolic::Assumptions& scope, Dependences kinds = {}
);

/// @ref may_conflict of the accesses of @p first and @p second.
bool may_conflict(
    analysis::AnalysisManager& analysis_manager,
    structured_control_flow::ControlFlowNode& first,
    structured_control_flow::ControlFlowNode& second,
    const symbolic::Assumptions& scope,
    Dependences kinds = {}
);

/// Whether a subtree with @p accesses reads a container it writes: running it again may then compute differently.
bool reads_what_it_writes(const Accesses& accesses);

} // namespace memory
} // namespace sdfg
