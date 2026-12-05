#pragma once

#include <vector>

#include "sdfg/data_flow/memlet.h"
#include "sdfg/memory/layout.h"
#include "sdfg/symbolic/assumptions.h"
#include "sdfg/symbolic/extreme_values.h"
#include "sdfg/symbolic/maps.h"

namespace sdfg {
namespace memory {

/// A box of elements of a container: per dimension of its index space, the first and last index.
struct Box {
    Layout layout;
    data_flow::Subset lower;
    data_flow::Subset upper;
};

/**
 * Elements of a container: the values @p indices take, one per dimension of an index space or one linear address,
 * over the symbols @p assumptions bound. Symbols constant there take one value; the others, as the counters of
 * loops or the fresh counters spanning a box, any value within their bounds.
 */
struct Elements {
    symbolic::MultiExpression indices;
    symbolic::Assumptions assumptions;
};

/**
 * The elements of @p box, its indices or, if @p linear, its linear addresses, over a fresh counter per dimension
 * bounded by the box, with the assumptions of @p scope. @p counters numbers the fresh counters, so that the elements
 * of several boxes do not share one.
 */
Elements elements(const Box& box, bool linear, const symbolic::Assumptions& scope, size_t& counters);

/// The linear addresses of the elements @p layout lays out, over fresh counters; see the other overload.
Elements elements(const Layout& layout, size_t& counters);

/// Gives each of @p first and @p second the assumptions on the symbols only the other bounds, so both bound every
/// symbol of the pair.
void share(symbolic::Assumptions& first, symbolic::Assumptions& second);

/**
 * Whether @p first and @p second may share an element. Boxes of one index space compare per index, others by linear
 * address.
 *
 * @param scope Assumptions on the symbols both use; symbols constant in it take the same value in both.
 */
bool may_overlap(const Box& first, const Box& second, const symbolic::Assumptions& scope);

/**
 * Whether every element of @p inner is one of @p outer, with @p scope's assumptions on the symbols both use. Boxes of
 * one index space compare per index; others by linear address, which proves containment only in a dense @p outer.
 * False if it cannot tell.
 */
bool contains(const Box& outer, const Box& inner, const symbolic::Assumptions& scope);

/// Whether @p first and @p second may share an element, the symbols constant in both taking one value.
bool may_overlap(Elements first, Elements second);

/**
 * The distances along @p counter, a symbol non-constant in both, from an instance of @p first to an instance of
 * @p second at a later value of it that accesses the same element; empty if none does. Each side gets the bounds
 * only the other has (see share).
 */
symbolic::maps::DependenceDeltas distances(const Elements& first, const Elements& second, const symbolic::Symbol& counter);

/**
 * The union of the distances along @p counter over every pair of indices in @p first and @p second, which
 * @p first_bounds and @p second_bounds bound: empty if no pair accesses the same element at a later value of
 * @p counter, without a set if a distance cannot be represented. The bounds are the caller's, to be reused.
 */
symbolic::maps::DependenceDeltas distances(
    const std::vector<data_flow::Subset>& first,
    symbolic::AssumptionsBounds& first_bounds,
    const std::vector<data_flow::Subset>& second,
    symbolic::AssumptionsBounds& second_bounds,
    const symbolic::Symbol& counter
);

/**
 * Whether an element some subset of @p first addresses may be one some subset of @p second does, each subset's
 * symbols bounded by its side's bounds.
 */
bool intersects(
    const std::vector<data_flow::Subset>& first,
    symbolic::AssumptionsBounds& first_bounds,
    const std::vector<data_flow::Subset>& second,
    symbolic::AssumptionsBounds& second_bounds
);

/// Whether every subset of @p inner lies within a subset of @p outer, each bounded by its side's bounds.
bool covers(
    const std::vector<data_flow::Subset>& outer,
    symbolic::AssumptionsBounds& outer_bounds,
    const std::vector<data_flow::Subset>& inner,
    symbolic::AssumptionsBounds& inner_bounds
);

} // namespace memory
} // namespace sdfg
