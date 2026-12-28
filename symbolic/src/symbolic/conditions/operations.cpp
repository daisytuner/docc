#include "docc/symbolic/conditions/operations.h"

namespace docc {
namespace symbolic {
namespace conditions {

Condition __false__() {
    return SymEngine::boolean(false);
}

Condition __true__() {
    return SymEngine::boolean(true);
}

Condition And(const Condition lhs, const Condition rhs) {
    return SymEngine::logical_and({lhs, rhs});
}

Condition Or(const Condition lhs, const Condition rhs) {
    return SymEngine::logical_or({lhs, rhs});
}

Condition Not(const Condition expr) {
    return expr->logical_not();
}

bool is_true(const Expression expr) {
    return SymEngine::eq(*SymEngine::boolTrue, *expr);
}

bool is_false(const Expression expr) {
    return SymEngine::eq(*SymEngine::boolFalse, *expr);
}

Condition Eq(const Expression lhs, const Expression rhs) {
    return SymEngine::Eq(lhs, rhs);
}

Condition Ne(const Expression lhs, const Expression rhs) {
    return SymEngine::Ne(lhs, rhs);
}

Condition Lt(const Expression lhs, const Expression rhs) {
    return SymEngine::Lt(lhs, rhs);
}

Condition Gt(const Expression lhs, const Expression rhs) {
    return SymEngine::Gt(lhs, rhs);
}

Condition Le(const Expression lhs, const Expression rhs) {
    return SymEngine::Le(lhs, rhs);
}

Condition Ge(const Expression lhs, const Expression rhs) {
    return SymEngine::Ge(lhs, rhs);
}

} // namespace conditions
} // namespace symbolic
} // namespace docc
