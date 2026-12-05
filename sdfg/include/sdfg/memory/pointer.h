#pragma once

#include <map>
#include <string>
#include <vector>

#include "sdfg/analysis/users.h"
#include "sdfg/structured_control_flow/control_flow_node.h"

namespace sdfg {

class StructuredSDFG;

namespace structured_control_flow {
class StructuredLoop;
}

namespace memory {

/// How a subtree uses a container, read straight off the dataflow (memlet types and the library nodes' pointer
/// metadata) through the pointer analyzers, independent of the Users analysis.
struct PointerUse {
    bool reads = false; ///< a computational read of the container
    bool writes = false; ///< a computational write of the container
    bool escapes = false; ///< the pointer's value leaves the dataflow: a reference, a symbol, a return
    bool overwritten = false; ///< the pointer itself is assigned
    bool captured = false; ///< a library node takes the pointer without promising not to keep it

    /// Whether the container's memory may be reached outside the memlets that name it, or the name may stand for
    /// other memory: any of the three.
    bool aliased() const {
        return escapes || overwritten || captured;
    }
};

/**
 * How @p node, its headers and conditions included, uses @p container. A transformation that rewrites the memlets
 * naming the container covers all its accesses unless the pointer escapes, is overwritten or swapped, or is
 * captured by a library node (PointerUse::aliased).
 */
PointerUse uses(const StructuredSDFG& sdfg, structured_control_flow::ControlFlowNode& node, const std::string& container);

/// How @p node uses every container it uses, in one walk.
std::map<std::string, PointerUse> uses(const StructuredSDFG& sdfg, structured_control_flow::ControlFlowNode& node);

/**
 * The uses at which @p container's pointer itself is assigned, rather than an element through it: a reference or
 * dereference that moves it, a memlet writing the pointer (as an allocation's result), or a symbol assignment.
 */
std::vector<analysis::User*> assignments(analysis::Users& users, const std::string& container);

/// How the body of @p loop, without the loop's header, uses @p container.
PointerUse
body_uses(const StructuredSDFG& sdfg, structured_control_flow::StructuredLoop& loop, const std::string& container);

} // namespace memory
} // namespace sdfg
