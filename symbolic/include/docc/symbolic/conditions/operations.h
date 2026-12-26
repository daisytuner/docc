#pragma once

#include "docc/symbolic/basic.h"

namespace docc {
namespace symbolic {
namespace conditions {

/// Construct boolean constants.
Condition __false__();
Condition __true__();

/// Construct logical expressions.
Condition And(const Condition lhs, const Condition rhs);
Condition Or(const Condition lhs, const Condition rhs);
Condition Not(const Condition expr);

/// Test whether an expression is a boolean constant.
bool is_true(const Expression expr);
bool is_false(const Expression expr);

/// Construct relational comparisons.
Condition Eq(const Expression lhs, const Expression rhs);
Condition Ne(const Expression lhs, const Expression rhs);
Condition Lt(const Expression lhs, const Expression rhs);
Condition Gt(const Expression lhs, const Expression rhs);
Condition Le(const Expression lhs, const Expression rhs);
Condition Ge(const Expression lhs, const Expression rhs);

} // namespace conditions
} // namespace symbolic
} // namespace docc
