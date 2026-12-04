#pragma once

#include "sdfg/structured_control_flow/control_flow_node.h"
#include "sdfg/structured_sdfg.h"

namespace sdfg {
namespace code_motion {

/**
 * Whether @p node may run at another point of the program: it transfers no control (return, break, continue) and
 * calls no library node with side effects other than its accesses: a library node with side effects may move if it
 * has memlets and describes every pointer it takes (LibraryNode::pointer_use_creates_side_effects), as allocations,
 * frees and tile copies do.
 */
bool movable(StructuredSDFG& sdfg, structured_control_flow::ControlFlowNode& node);

} // namespace code_motion
} // namespace sdfg
