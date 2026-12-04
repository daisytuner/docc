#pragma once

#include <map>
#include <string>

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
    bool aliased = false; ///< the pointer escapes, is overwritten, or is captured by a library node
};

/**
 * How @p node, its headers and conditions included, uses @p container. `aliased` is set when the pointer escapes, is
 * overwritten or swapped, or is passed to a library node that may capture it: any of these lets the container's
 * memory be reached outside the memlets a transformation rewrites.
 */
PointerUse uses(const StructuredSDFG& sdfg, structured_control_flow::ControlFlowNode& node, const std::string& container);

/// How @p node uses every container it uses, in one walk.
std::map<std::string, PointerUse> uses(const StructuredSDFG& sdfg, structured_control_flow::ControlFlowNode& node);

/// How the body of @p loop, without the loop's header, uses @p container.
PointerUse
body_uses(const StructuredSDFG& sdfg, structured_control_flow::StructuredLoop& loop, const std::string& container);

} // namespace memory
} // namespace sdfg
