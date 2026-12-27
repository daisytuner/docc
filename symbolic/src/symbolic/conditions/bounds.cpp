#include "docc/symbolic/conditions/bounds.h"

#include <cstdint>
#include <limits>
#include <stdexcept>

#include "docc/symbolic/conditions/operations.h"
#include "docc/symbolic/expressions/operations.h"
#include "sdfg/symbolic/polynomials.h"

namespace docc {
namespace symbolic {
namespace conditions {
namespace {

namespace expr = ::docc::symbolic::expressions;
namespace legacy = ::sdfg::symbolic;

void extract_clause(const Condition& clause, const Symbol& variable, Bounds& result) {
    if (SymEngine::is_a<SymEngine::And>(*clause)) {
        for (const auto& arg : clause->get_args()) {
            extract_clause(SymEngine::rcp_static_cast<const SymEngine::Boolean>(arg), variable, result);
        }
        return;
    }

    const bool strict = SymEngine::is_a<SymEngine::StrictLessThan>(*clause);
    if (!strict && !SymEngine::is_a<SymEngine::LessThan>(*clause)) {
        result.residual = And(result.residual, clause);
        return;
    }

    auto relation = SymEngine::rcp_static_cast<const SymEngine::Relational>(clause);
    auto difference = expr::sub(relation->get_arg1(), relation->get_arg2());

    // affine_coefficients reserves this name for the constant term.
    if (variable->get_name() == "__daisy_constant__") {
        result.residual = And(result.residual, clause);
        return;
    }
    auto affine = legacy::affine_decomposition(difference, variable);
    if (!affine.success || legacy::atoms(affine.offset).count(variable)) {
        result.residual = And(result.residual, clause);
        return;
    }
    const int64_t coefficient = SymEngine::down_cast<const SymEngine::Integer&>(*affine.coeff).as_int();
    if (coefficient == std::numeric_limits<int64_t>::min()) {
        result.residual = And(result.residual, clause);
        return;
    }

    auto adjustment = legacy::integer(strict ? 1 : 0);
    if (coefficient > 0) {
        auto numerator = legacy::expand(expr::sub(expr::sub(legacy::zero(), affine.offset), adjustment));
        auto bound = expr::floor_div(numerator, affine.coeff);
        result.upper = result.upper ? expr::min(*result.upper, bound) : bound;
    } else {
        auto numerator = legacy::expand(expr::add(affine.offset, adjustment));
        auto bound = coefficient == -1 ? numerator : expr::ceil_div(numerator, legacy::integer(-coefficient));
        result.lower = result.lower ? expr::max(*result.lower, bound) : bound;
    }
}

} // namespace

Bounds extract_bounds(const Condition& condition, const Symbol& variable) {
    if (condition.is_null() || variable.is_null()) {
        throw std::invalid_argument("extract_bounds requires a condition and variable");
    }
    Bounds result{std::nullopt, std::nullopt, __true__()};
    extract_clause(condition, variable, result);
    return result;
}

} // namespace conditions
} // namespace symbolic
} // namespace docc
