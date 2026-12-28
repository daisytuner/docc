#pragma once

#include <optional>

#include "docc/symbolic/basic.h"

namespace docc {
namespace symbolic {
namespace conditions {

/// Inclusive bounds and the clauses not represented by those bounds.
struct Bounds {
    std::optional<Expression> lower;
    std::optional<Expression> upper;
    Condition residual;
};

/// Extract bounds from top-level conjunctions of integer inequalities.
/// The original condition is equivalent to residual && lower <= variable &&
/// variable <= upper, omitting absent bounds. Neither bound contains variable.
Bounds extract_bounds(const Condition& condition, const Symbol& variable);

} // namespace conditions
} // namespace symbolic
} // namespace docc
