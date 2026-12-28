#pragma once

#include <symengine/functions.h>
#include "docc/symbolic/basic.h"

namespace docc {
namespace symbolic {
namespace expressions {

/// Zero-extend to a 64-bit integer.
Expression zext_i64(const Expression expr);

class ZExtI64Function : public SymEngine::FunctionSymbol {
public:
    explicit ZExtI64Function(const Expression expr) : FunctionSymbol("zext_i64", expr) {
    }
};

/// Truncate to a 32-bit integer.
Expression trunc_i32(const Expression expr);

class TruncI32Function : public SymEngine::FunctionSymbol {
public:
    explicit TruncI32Function(const Expression expr) : FunctionSymbol("trunc_i32", expr) {
    }
};

} // namespace expressions
} // namespace symbolic
} // namespace docc
