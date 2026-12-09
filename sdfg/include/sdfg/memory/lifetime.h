#pragma once

#include <optional>
#include <string>

#include "sdfg/analysis/users.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/data_flow_graph.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/structured_control_flow/control_flow_node.h"

namespace sdfg {
namespace memory {

/**
 * The access node of the container @p node allocates in @p graph; null if it allocates none. Host allocations are
 * malloc, calloc and alloca; a device allocation is an offloading node that allocates, which may also copy the host's
 * data in.
 */
const data_flow::AccessNode* allocated(const data_flow::DataFlowGraph& graph, const data_flow::LibraryNode& node);

/// The access node of the container @p node releases in @p graph: a free, or an offloading node that frees, which
/// may also copy the data out first; null if it releases none.
const data_flow::AccessNode* released(const data_flow::DataFlowGraph& graph, const data_flow::LibraryNode& node);

/// A buffer's lifetime: from the use at which it is allocated to the one at which it is released.
struct Lifetime {
    std::string container;
    analysis::User* allocation = nullptr;
    analysis::User* release = nullptr;
};

/// The lifetime from the allocation at @p allocation to the release at @p release; none if Users records no use
/// at either.
std::optional<Lifetime>
lifetime(analysis::Users& users, const data_flow::AccessNode& allocation, const data_flow::AccessNode& release);

/// Whether @p first has ended before @p second begins on every path: @p first's release dominates @p second's
/// allocation.
bool before(const Lifetime& first, const Lifetime& second, analysis::Users& users);

/// Whether @p first and @p second may be live at once: neither surely ends before the other begins.
bool interferes(const Lifetime& first, const Lifetime& second, analysis::Users& users);

/// Whether @p use surely happens while @p lifetime lasts: the allocation dominates it and the release
/// post-dominates it.
bool spans(const Lifetime& lifetime, analysis::User& use, analysis::Users& users);

/**
 * Whether the buffer is used, within @p scope, only while @p lifetime lasts: the allocation dominates every other use
 * of the container there, and the release none. A path may leave before the release, by a break or return; the
 * buffer then is not released on it.
 */
bool confined(const Lifetime& lifetime, analysis::Users& users, structured_control_flow::ControlFlowNode& scope);

} // namespace memory
} // namespace sdfg
