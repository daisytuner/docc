#pragma once

#include <functional>
#include <optional>

#include "docc/symbolic/loops/domain.h"

namespace docc {
namespace symbolic {
namespace loops {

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
