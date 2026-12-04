#pragma once

#include "sdfg/data_flow/memlet.h"
#include "sdfg/memory/layout.h"
#include "sdfg/symbolic/assumptions.h"

namespace sdfg {
namespace memory {

/// A box of elements of a container: per dimension of its index space, the first and last index.
struct Box {
    Layout layout;
    data_flow::Subset lower;
    data_flow::Subset upper;
};

/**
 * Whether @p first and @p second may share an element. Boxes of one index space compare per index, others by linear
 * address.
 *
 * @param scope Assumptions on the symbols both use; symbols constant in it take the same value in both.
 */
bool may_overlap(const Box& first, const Box& second, const symbolic::Assumptions& scope);

} // namespace memory
} // namespace sdfg
