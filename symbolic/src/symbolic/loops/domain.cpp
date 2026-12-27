#include "docc/symbolic/loops/domain.h"

#include <limits>

#include "docc/symbolic/conditions/bounds.h"
#include "docc/symbolic/conditions/operations.h"
#include "sdfg/symbolic/symbolic.h"

namespace docc {
namespace symbolic {
namespace loops {

namespace sym = ::sdfg::symbolic;

namespace {

// Shift each min/max operand so equivalent bounds keep their useful shape.
Expression shift_bound(const Expression& bound, bool upper) {
    if (upper && SymEngine::is_a<SymEngine::Min>(*bound)) {
        Expression result = SymEngine::null;
        for (const auto& arg : bound->get_args()) {
            auto shifted = shift_bound(arg, upper);
            result = result.is_null() ? shifted : sym::min(result, shifted);
        }
        return result;
    }
    if (!upper && SymEngine::is_a<SymEngine::Max>(*bound)) {
        Expression result = SymEngine::null;
        for (const auto& arg : bound->get_args()) {
            auto shifted = shift_bound(arg, upper);
            result = result.is_null() ? shifted : sym::max(result, shifted);
        }
        return result;
    }
    return sym::simplify(sym::expand(upper ? sym::add(bound, sym::one()) : sym::sub(bound, sym::one())));
}

bool valid_condition(const Domain& domain) {
    return !domain.indvar.is_null() && !domain.condition.is_null();
}

} // namespace

std::optional<int64_t> constant_stride(const Domain& domain) {
    if (domain.indvar.is_null() || domain.update.is_null()) {
        return std::nullopt;
    }
    auto stride = sym::constant(sym::sub(domain.update, domain.indvar));
    if (!stride || *stride == 0) {
        return std::nullopt;
    }
    return stride;
}

Expression upper_bound(const Domain& domain) {
    if (!valid_condition(domain)) {
        return SymEngine::null;
    }
    auto bounds = conditions::extract_bounds(domain.condition, domain.indvar);
    return bounds.upper ? shift_bound(*bounds.upper, true) : Expression(SymEngine::null);
}

Expression lower_bound(const Domain& domain) {
    if (!valid_condition(domain)) {
        return SymEngine::null;
    }
    auto bounds = conditions::extract_bounds(domain.condition, domain.indvar);
    return bounds.lower ? shift_bound(*bounds.lower, false) : Expression(SymEngine::null);
}

Expression canonical_bound(const Domain& domain) {
    auto stride = constant_stride(domain);
    if (!stride || *stride == std::numeric_limits<int64_t>::min() || domain.init.is_null() ||
        !valid_condition(domain) || sym::uses(domain.init, domain.indvar)) {
        return SymEngine::null;
    }
    auto bounds = conditions::extract_bounds(domain.condition, domain.indvar);
    if (!conditions::is_true(bounds.residual)) {
        return SymEngine::null;
    }
    if (*stride > 0) {
        if (!bounds.upper || (bounds.lower && !conditions::is_true(conditions::Ge(domain.init, *bounds.lower)))) {
            return SymEngine::null;
        }
        return shift_bound(*bounds.upper, true);
    }
    if (!bounds.lower || (bounds.upper && !conditions::is_true(conditions::Le(domain.init, *bounds.upper)))) {
        return SymEngine::null;
    }
    return shift_bound(*bounds.lower, false);
}

Expression num_iterations(const Domain& domain) {
    auto stride = constant_stride(domain);
    auto bound = canonical_bound(domain);
    if (!stride || bound.is_null()) {
        return SymEngine::null;
    }
    auto distance = *stride > 0 ? sym::sub(bound, domain.init) : sym::sub(domain.init, bound);
    auto step = sym::integer(*stride > 0 ? *stride : -*stride);
    return sym::simplify(sym::ceil_count(sym::expand(distance), step));
}

} // namespace loops
} // namespace symbolic
} // namespace docc
