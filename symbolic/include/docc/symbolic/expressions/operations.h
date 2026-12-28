#pragma once

#include <symengine/functions.h>
#include "docc/symbolic/basic.h"

namespace docc {
namespace symbolic {
namespace expressions {

/// Construct integer arithmetic expressions.
Expression add(const Expression lhs, const Expression rhs);
Expression sub(const Expression lhs, const Expression rhs);
Expression mul(const Expression lhs, const Expression rhs);

/// Signed C/C++ int64 division, truncated toward zero (e.g. -7 / 2 == -3).
/// Division by zero and INT64_MIN / -1 are undefined and are not folded.
Expression div(const Expression lhs, const Expression rhs);

/// Exact floor division. Nonzero integer divisors are supported; otherwise the divisor must be positive.
Expression floor_div(const Expression lhs, const Expression divisor);

/// Exact ceiling division. Nonzero integer divisors are supported; otherwise the divisor must be positive.
Expression ceil_div(const Expression dividend, const Expression divisor);

/// Number of chunks of positive size covering an extent: max(0, ceil(extent / chunk)).
Expression ceil_count(const Expression extent, const Expression chunk);

Expression min(const Expression lhs, const Expression rhs);
Expression max(const Expression lhs, const Expression rhs);
Expression abs(const Expression expr);

/// Signed C/C++ int64 remainder, with the sign of lhs (e.g. -7 % 2 == -1).
/// Literal folding follows the same rules as div.
Expression mod(const Expression lhs, const Expression rhs);

/// Integer bitwise XOR.
Expression bit_xor(const Expression lhs, const Expression rhs);

/// Symbolic integer modulo function class.
class IModFunction : public SymEngine::FunctionSymbol {
public:
    IModFunction(const Expression lhs, const Expression rhs) : FunctionSymbol("imod", {lhs, rhs}) {
    }
};

Expression pow(const Expression base, const Expression exp);

} // namespace expressions
} // namespace symbolic
} // namespace docc
