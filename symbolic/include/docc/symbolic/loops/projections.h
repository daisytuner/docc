#pragma once

#include <cstddef>
#include <functional>
#include <optional>

#include "docc/symbolic/loops/domain.h"

namespace docc {
namespace symbolic {
namespace loops {

struct StripMinedDomains {
    Domain outer;
    Domain inner;
    Expression outer_count;
    Expression inner_count;
};

/// Whether a strip extent is a representable multiple of the positive stride, greater than the stride.
bool is_valid_strip_size(const Domain& domain, size_t strip_size);

/**
 * @brief Strip-mine a loop domain using a fresh outer induction variable.
 *
 * The condition must stay false after the loop terminates along its positive
 * stride. The optional count must be the exact original trip count; pass a
 * null expression when unknown. Counts in the result are null unless every
 * strip is known to be full. This does not check graph-level legality.
 *
 * @return Projected domains and counts, or nullopt for unsupported input.
 */
std::optional<StripMinedDomains> strip_mine_domain(
    const Domain& domain,
    const Symbol& strip_indvar,
    size_t strip_size,
    const Expression& count = {},
    bool simplify_bounds = true
);

struct DomainSwap {
    Domain new_outer;
    Domain new_inner;
};

/**
 * @brief Project a dependent two-loop domain into the opposite nesting order.
 *
 * Supports positive constant strides and strict upper bounds built from affine
 * min/max pieces and supported floor divisions. The outer domain must not
 * depend on the inner variable, and each initializer and upper bound must be
 * independent of its own induction variable. This only changes iteration
 * geometry; callers must separately check dependence legality.
 *
 * @param nonnegative Optional proof that an expression is non-negative throughout
 *                    the original inner domain. Return false when unknown.
 * @return Interchanged domains, or nullopt if the input is unsupported.
 */
std::optional<DomainSwap> interchange_dependent_domains(
    const Domain& outer, const Domain& inner, const std::function<bool(const Expression&)>& nonnegative = {}
);

} // namespace loops
} // namespace symbolic
} // namespace docc
