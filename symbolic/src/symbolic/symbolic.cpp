#include "sdfg/symbolic/symbolic.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <regex>
#include <string>

#include "sdfg/symbolic/polynomials.h"

#include <symengine/functions.h>
#include <symengine/logic.h>
#include <symengine/parser.h>
#include <symengine/subs.h>


namespace sdfg {
namespace symbolic {

Symbol symbol(const std::string& name) {
    if (name == "null") {
        throw std::runtime_error("null is not a valid symbol");
    } else if (name == "NULL") {
        throw std::runtime_error("NULL is not a valid symbol");
    } else if (name == "nullptr") {
        throw std::runtime_error("nullptr is not a valid symbol");
    }

    return SymEngine::symbol(name);
};

Integer integer(int64_t value) {
    return SymEngine::integer(value);
};

Integer zero() {
    return symbolic::integer(0);
};

Integer one() {
    return symbolic::integer(1);
};

Condition __false__() {
    return SymEngine::boolean(false);
};

Condition __true__() {
    return SymEngine::boolean(true);
};

Symbol __nullptr__() {
    return SymEngine::symbol("__daisy_nullptr");
};

bool is_nullptr(const Symbol symbol) {
    return is_nullptr(symbol->get_name());
};

bool is_nullptr(const std::string& name) {
    return name == "__daisy_nullptr";
};

bool is_pointer(const Symbol symbol) {
    return is_nullptr(symbol);
};

bool is_nv(const Symbol symbol) {
    if (eq(symbol, threadIdx_x()) || eq(symbol, threadIdx_y()) || eq(symbol, threadIdx_z()) ||
        eq(symbol, blockIdx_x()) || eq(symbol, blockIdx_y()) || eq(symbol, blockIdx_z()) || eq(symbol, blockDim_x()) ||
        eq(symbol, blockDim_y()) || eq(symbol, blockDim_z()) || eq(symbol, gridDim_x()) || eq(symbol, gridDim_y()) ||
        eq(symbol, gridDim_z())) {
        return true;
    } else {
        return false;
    }
};

namespace {

// Both operands as int64 values, if they are integer literals that fit.
bool int64_operands(const Expression& lhs, const Expression& rhs, int64_t& a, int64_t& b) {
    if (!SymEngine::is_a<SymEngine::Integer>(*lhs) || !SymEngine::is_a<SymEngine::Integer>(*rhs)) {
        return false;
    }
    const auto& x = SymEngine::down_cast<const SymEngine::Integer&>(*lhs).as_integer_class();
    const auto& y = SymEngine::down_cast<const SymEngine::Integer&>(*rhs).as_integer_class();
    if (!SymEngine::mp_fits_slong_p(x) || !SymEngine::mp_fits_slong_p(y)) {
        return false;
    }
    a = SymEngine::mp_get_si(x);
    b = SymEngine::mp_get_si(y);
    return true;
}

// Division by zero and INT64_MIN / -1 are undefined in C, so they are never folded.
bool c_division_defined(int64_t a, int64_t b) {
    return b != 0 && !(a == std::numeric_limits<int64_t>::min() && b == -1);
}

} // namespace

Expression ceil_div(const Expression dividend, const Expression divisor) {
    int64_t a, b;
    if (int64_operands(dividend, divisor, a, b) && c_division_defined(a, b)) {
        return integer(a / b + ((a % b != 0) && ((a < 0) == (b < 0)) ? 1 : 0));
    }
    if (SymEngine::is_a<SymEngine::Integer>(*divisor) &&
        SymEngine::down_cast<const SymEngine::Integer&>(*divisor).is_negative()) {
        return symbolic::ceil_div(symbolic::mul(integer(-1), dividend), symbolic::mul(integer(-1), divisor));
    }
    // ceil(a/b) = idiv(max(a,0) + b-1, b) + idiv(min(a,0), b) for b > 0: one term is zero, and C truncation
    // rounds the negative quotient up.
    return symbolic::
        add(symbolic::div(symbolic::add(symbolic::max(dividend, zero()), symbolic::sub(divisor, one())), divisor),
            symbolic::div(symbolic::min(dividend, zero()), divisor));
}

Expression ceil_count(const Expression dividend, const Expression divisor) {
    int64_t a, b;
    if (int64_operands(dividend, divisor, a, b) && c_division_defined(a, b)) {
        return symbolic::max(zero(), symbolic::ceil_div(dividend, divisor));
    }
    // For dividend <= 0 the truncated quotient is <= 0 as well, so the clamp makes this exact.
    return symbolic::max(zero(), symbolic::div(symbolic::add(dividend, symbolic::sub(divisor, one())), divisor));
}

/***** Logical Expressions *****/

Condition And(const Condition lhs, const Condition rhs) {
    return SymEngine::logical_and({lhs, rhs});
};

Condition Or(const Condition lhs, const Condition rhs) {
    return SymEngine::logical_or({lhs, rhs});
};

Condition Not(const Condition expr) {
    return expr->logical_not();
};

bool is_true(const Expression expr) {
    return SymEngine::eq(*SymEngine::boolTrue, *expr);
};

bool is_false(const Expression expr) {
    return SymEngine::eq(*SymEngine::boolFalse, *expr);
};

/***** Integer Functions *****/

Expression add(const Expression lhs, const Expression rhs) {
    return SymEngine::add(lhs, rhs);
};

Expression sub(const Expression lhs, const Expression rhs) {
    return SymEngine::sub(lhs, rhs);
};

Expression mul(const Expression lhs, const Expression rhs) {
    return SymEngine::mul(lhs, rhs);
};

Expression div(const Expression lhs, const Expression rhs) {
    auto symbolic_div = [&]() {
        return SymEngine::function_symbol("idiv", {lhs, rhs});
    };
    int64_t a, b;
    if (int64_operands(lhs, rhs, a, b)) {
        return c_division_defined(a, b) ? Expression(integer(a / b)) : symbolic_div();
    }
    if (eq(rhs, zero())) {
        return symbolic_div();
    }
    if (eq(rhs, one())) {
        return lhs;
    }
    if (eq(rhs, integer(-1))) {
        return symbolic::mul(integer(-1), lhs);
    }
    if (eq(lhs, zero())) {
        return zero();
    }
    if (eq(lhs, rhs)) {
        return one();
    }
    return symbolic_div();
};

Expression floor_div(const Expression lhs, const Expression divisor) {
    int64_t a, b;
    if (int64_operands(lhs, divisor, a, b) && c_division_defined(a, b)) {
        return integer(a / b - ((a % b != 0) && ((a < 0) != (b < 0)) ? 1 : 0));
    }
    if (SymEngine::is_a<SymEngine::Integer>(*divisor) &&
        SymEngine::down_cast<const SymEngine::Integer&>(*divisor).is_negative()) {
        return symbolic::floor_div(symbolic::mul(integer(-1), lhs), symbolic::mul(integer(-1), divisor));
    }
    if (eq(divisor, one())) {
        return lhs;
    }
    // floor(x/b) = idiv(max(x,0), b) - idiv(b-1-min(x,0), b) for b > 0: one term is zero, both numerators are >= 0.
    return symbolic::
        sub(symbolic::div(symbolic::max(lhs, zero()), divisor),
            symbolic::div(symbolic::sub(symbolic::sub(divisor, one()), symbolic::min(lhs, zero())), divisor));
};

Expression min(const Expression lhs, const Expression rhs) {
    return SymEngine::min({lhs, rhs});
};

Expression max(const Expression lhs, const Expression rhs) {
    return SymEngine::max({lhs, rhs});
};

Expression abs(const Expression expr) {
    auto abs = SymEngine::function_symbol("iabs", {expr});
    return abs;
};

Expression mod(const Expression lhs, const Expression rhs) {
    int64_t a, b;
    if (int64_operands(lhs, rhs, a, b)) {
        return c_division_defined(a, b) ? Expression(integer(a % b)) : SymEngine::function_symbol("imod", {lhs, rhs});
    }
    if (eq(rhs, one()) || eq(rhs, integer(-1)) || eq(lhs, zero())) {
        return zero();
    }
    if (eq(lhs, rhs) || eq(lhs, symbolic::mul(integer(-1), rhs))) {
        return zero();
    }
    return SymEngine::function_symbol("imod", {lhs, rhs});
};

Expression bit_xor(const Expression lhs, const Expression rhs) {
    if (eq(rhs, integer(0))) {
        return lhs;
    }
    if (eq(lhs, integer(0))) {
        return rhs;
    }
    return SymEngine::function_symbol("bit_xor", {lhs, rhs});
};

Expression pow(const Expression base, const Expression exp) {
    return SymEngine::pow(base, exp);
};

Expression zext_i64(const Expression expr) {
    auto zext = SymEngine::make_rcp<ZExtI64Function>(expr);
    return zext;
}

Expression trunc_i32(const Expression expr) {
    auto trunc = SymEngine::make_rcp<TruncI32Function>(expr);
    return trunc;
}

Expression dynamic_sizeof(const Symbol symbol) {
    auto so = SymEngine::make_rcp<DynamicSizeOfFunction>(symbol);
    return so;
}

Expression malloc_usable_size(const Symbol symbol) {
    auto mus = SymEngine::make_rcp<MallocUsableSizeFunction>(symbol);
    return mus;
}

/***** Comparisions *****/

Condition Eq(const Expression lhs, const Expression rhs) {
    return SymEngine::Eq(lhs, rhs);
};

Condition Ne(const Expression lhs, const Expression rhs) {
    return SymEngine::Ne(lhs, rhs);
};

Condition Lt(const Expression lhs, const Expression rhs) {
    return SymEngine::Lt(lhs, rhs);
};

Condition Gt(const Expression lhs, const Expression rhs) {
    return SymEngine::Gt(lhs, rhs);
};

Condition Le(const Expression lhs, const Expression rhs) {
    return SymEngine::Le(lhs, rhs);
};

Condition Ge(const Expression lhs, const Expression rhs) {
    return SymEngine::Ge(lhs, rhs);
};

/***** Modification *****/

Expression expand(const Expression expr) {
    auto new_expr = SymEngine::expand(expr);
    return new_expr;
};

Expression factor(const Expression expr) {
    // Atomic forms — nothing to factor
    if (SymEngine::is_a<SymEngine::Integer>(*expr) || SymEngine::is_a<SymEngine::Symbol>(*expr)) {
        return expr;
    }

    // Factor inside Pow: factor the base
    if (SymEngine::is_a<SymEngine::Pow>(*expr)) {
        auto args = expr->get_args();
        if (args.size() == 2) {
            auto factored_base = factor(args[0]);
            if (!eq(factored_base, args[0])) {
                return symbolic::pow(factored_base, args[1]);
            }
        }
        return expr;
    }

    // Factor inside Mul: factor each argument
    if (SymEngine::is_a<SymEngine::Mul>(*expr)) {
        auto args = expr->get_args();
        Expression result = symbolic::one();
        bool changed = false;
        for (const auto& arg : args) {
            auto factored = factor(arg);
            if (!eq(factored, arg)) {
                changed = true;
            }
            result = symbolic::mul(result, factored);
        }
        return changed ? result : expr;
    }

    // Main case: Add (polynomial)
    if (!SymEngine::is_a<SymEngine::Add>(*expr)) {
        return expr;
    }

    auto symbol_set = atoms(expr);
    if (symbol_set.empty()) {
        return expr;
    }

    // Try each symbol as the polynomial variable
    for (const auto& sym : symbol_set) {
        SymbolVec gens = {sym};
        auto poly = polynomial(expr, gens);
        if (poly.is_null()) {
            continue;
        }

        auto& dict = poly->get_poly().get_dict();

        // Collect degree and coefficients
        int degree = 0;
        for (const auto& [exp, coeff] : dict) {
            degree = std::max(degree, static_cast<int>(exp[0]));
        }
        if (degree < 2 || degree > 20) {
            continue;
        }

        std::vector<Expression> sym_coeffs(degree + 1, symbolic::zero());
        for (const auto& [exp, coeff] : dict) {
            sym_coeffs[exp[0]] = coeff;
        }

        // Check if all coefficients are integers
        bool all_integer = true;
        std::vector<int64_t> int_coeffs(degree + 1, 0);
        for (int i = 0; i <= degree; i++) {
            if (SymEngine::is_a<SymEngine::Integer>(*sym_coeffs[i])) {
                try {
                    int_coeffs[i] = SymEngine::rcp_static_cast<const SymEngine::Integer>(sym_coeffs[i])->as_int();
                } catch (...) {
                    all_integer = false;
                    break;
                }
            } else if (!eq(sym_coeffs[i], symbolic::zero())) {
                all_integer = false;
            }
        }

        Expression common_factor = symbolic::one();

        // If not all integer, try extracting a common symbolic factor
        if (!all_integer) {
            Expression gcd_candidate = SymEngine::null;
            size_t min_complexity = SIZE_MAX;
            for (int i = 0; i <= degree; i++) {
                if (eq(sym_coeffs[i], symbolic::zero())) {
                    continue;
                }
                if (SymEngine::is_a<SymEngine::Integer>(*sym_coeffs[i])) {
                    continue;
                }
                size_t complexity = atoms(sym_coeffs[i]).size();
                if (complexity < min_complexity) {
                    min_complexity = complexity;
                    gcd_candidate = sym_coeffs[i];
                }
            }

            if (!gcd_candidate.is_null()) {
                bool all_divide = true;
                std::vector<Expression> reduced(degree + 1, symbolic::zero());
                for (int i = 0; i <= degree; i++) {
                    if (eq(sym_coeffs[i], symbolic::zero())) {
                        continue;
                    }
                    auto [q, r] = polynomial_div(sym_coeffs[i], gcd_candidate);
                    if (!eq(r, symbolic::zero())) {
                        all_divide = false;
                        break;
                    }
                    reduced[i] = q;
                }

                if (all_divide) {
                    all_integer = true;
                    for (int i = 0; i <= degree; i++) {
                        if (SymEngine::is_a<SymEngine::Integer>(*reduced[i])) {
                            try {
                                int_coeffs[i] =
                                    SymEngine::rcp_static_cast<const SymEngine::Integer>(reduced[i])->as_int();
                            } catch (...) {
                                all_integer = false;
                                break;
                            }
                        } else if (!eq(reduced[i], symbolic::zero())) {
                            all_integer = false;
                        }
                    }
                    if (all_integer) {
                        common_factor = gcd_candidate;
                    }
                }
            }

            if (!all_integer) {
                continue;
            }
        }

        // Extract GCD of integer coefficients
        int64_t coeff_gcd = 0;
        for (int i = 0; i <= degree; i++) {
            coeff_gcd = std::gcd(coeff_gcd, std::abs(int_coeffs[i]));
        }
        if (coeff_gcd > 1) {
            for (int i = 0; i <= degree; i++) {
                int_coeffs[i] /= coeff_gcd;
            }
            common_factor = symbolic::mul(common_factor, symbolic::integer(coeff_gcd));
        }

        // Ensure leading coefficient is positive
        if (int_coeffs[degree] < 0) {
            for (int i = 0; i <= degree; i++) {
                int_coeffs[i] = -int_coeffs[i];
            }
            common_factor = symbolic::mul(common_factor, symbolic::integer(-1));
        }

        // Factor integer-coefficient polynomial via integer root finding
        int current_degree = degree;
        std::vector<int64_t> current(int_coeffs.begin(), int_coeffs.end());
        Expression factored_result = common_factor;
        bool made_progress = false;

        while (current_degree >= 1) {
            if (current[0] == 0) {
                // x = 0 is a root
                int mult = 0;
                while (current_degree >= 1 && current[0] == 0) {
                    mult++;
                    for (int i = 0; i < current_degree; i++) {
                        current[i] = current[i + 1];
                    }
                    current_degree--;
                    current.resize(current_degree + 1);
                }
                factored_result = symbolic::mul(factored_result, symbolic::pow(sym, symbolic::integer(mult)));
                made_progress = true;
                continue;
            }

            // Candidate roots: divisors of |constant term|
            int64_t abs_a0 = std::abs(current[0]);
            std::vector<int64_t> divisors;
            for (int64_t d = 1; d * d <= abs_a0 && divisors.size() < 200; d++) {
                if (abs_a0 % d == 0) {
                    divisors.push_back(d);
                    if (d != abs_a0 / d) {
                        divisors.push_back(abs_a0 / d);
                    }
                }
            }

            bool found_root = false;
            for (int64_t d : divisors) {
                for (int64_t root : {d, -d}) {
                    // Horner evaluation
                    int64_t val = current[current_degree];
                    bool overflow = false;
                    for (int i = current_degree - 1; i >= 0; i--) {
                        if (root != 0 && std::abs(val) > (int64_t) 1e15 / (std::abs(root) + 1)) {
                            overflow = true;
                            break;
                        }
                        val = val * root + current[i];
                    }
                    if (overflow || val != 0) {
                        continue;
                    }

                    // Found root — extract with multiplicity via synthetic division
                    int mult = 0;
                    while (current_degree >= 1) {
                        std::vector<int64_t> quotient(current_degree, 0);
                        quotient[current_degree - 1] = current[current_degree];
                        for (int i = current_degree - 1; i >= 1; i--) {
                            quotient[i - 1] = current[i] + root * quotient[i];
                        }
                        int64_t rem = current[0] + root * quotient[0];
                        if (rem != 0) {
                            break;
                        }

                        mult++;
                        current_degree--;
                        current = quotient;
                    }

                    factored_result = symbolic::
                        mul(factored_result,
                            symbolic::pow(symbolic::sub(sym, symbolic::integer(root)), symbolic::integer(mult)));
                    made_progress = true;
                    found_root = true;
                    break;
                }
                if (found_root) {
                    break;
                }
            }

            if (!found_root) {
                break;
            }
        }

        // Check remaining degree-2 for perfect square: a*x^2 + b*x + c with b^2 = 4ac
        if (current_degree == 2) {
            int64_t a = current[2], b = current[1], c = current[0];
            if (std::abs(b) < (int64_t) 1e9 && std::abs(a) < (int64_t) 1e9 && std::abs(c) < (int64_t) 1e9) {
                int64_t disc = b * b - 4 * a * c;
                if (disc == 0 && a > 0) {
                    int64_t d = static_cast<int64_t>(std::round(std::sqrt(static_cast<double>(a))));
                    if (d > 0 && d * d == a && b % (2 * d) == 0) {
                        int64_t e = b / (2 * d);
                        if (e * e == c) {
                            Expression base =
                                (d == 1)
                                    ? symbolic::add(sym, symbolic::integer(e))
                                    : symbolic::add(symbolic::mul(symbolic::integer(d), sym), symbolic::integer(e));
                            factored_result = symbolic::mul(factored_result, symbolic::pow(base, symbolic::integer(2)));
                            current_degree = 0;
                            made_progress = true;
                        }
                    }
                }
            }
        }

        if (!made_progress) {
            continue;
        }

        // Add remaining unfactored polynomial
        if (current_degree >= 1) {
            Expression remaining = symbolic::zero();
            for (int i = current_degree; i >= 0; i--) {
                if (current[i] == 0) {
                    continue;
                }
                if (i == 0) {
                    remaining = symbolic::add(remaining, symbolic::integer(current[i]));
                } else if (i == 1) {
                    remaining = symbolic::add(remaining, symbolic::mul(symbolic::integer(current[i]), sym));
                } else {
                    remaining = symbolic::
                        add(remaining,
                            symbolic::mul(symbolic::integer(current[i]), symbolic::pow(sym, symbolic::integer(i))));
                }
            }
            factored_result = symbolic::mul(factored_result, remaining);
        } else if (current_degree == 0 && current[0] != 1) {
            factored_result = symbolic::mul(factored_result, symbolic::integer(current[0]));
        }

        return factored_result;
    }

    return expr;
}

namespace {

/// Decompose expr into (base, integer_offset) where expr = base + offset.
/// If expr is purely an integer, base = integer(0).
/// If expr has no integer addend, offset = 0.
std::pair<Expression, int64_t> decompose_offset(const Expression& expr) {
    if (SymEngine::is_a<SymEngine::Integer>(*expr)) {
        try {
            return {symbolic::zero(), SymEngine::rcp_static_cast<const SymEngine::Integer>(expr)->as_int()};
        } catch (const SymEngine::SymEngineException&) {
            return {expr, 0};
        }
    }
    if (SymEngine::is_a<SymEngine::Add>(*expr)) {
        auto add = SymEngine::rcp_static_cast<const SymEngine::Add>(expr);
        auto constant = add->get_coef();
        if (SymEngine::is_a<SymEngine::Integer>(*constant)) {
            try {
                int64_t offset = SymEngine::rcp_static_cast<const SymEngine::Integer>(constant)->as_int();
                if (offset != 0) {
                    auto base = SymEngine::sub(expr, constant);
                    return {base, offset};
                }
            } catch (const SymEngine::SymEngineException&) {
                // too large
            }
        }
    }
    return {expr, 0};
}

/// Simplify min/max by grouping args that share the same base expression
/// and keeping only the extreme offset per group.
/// For max: keep the largest offset per base → max(i, i-1, i+1) = i+1
/// For min: keep the smallest offset per base → min(i, i-1, i+1) = i-1
template<bool IsMax>
Expression simplify_minmax(const SymEngine::vec_basic& args) {
    // Map from base expression to best (offset, original_expr)
    std::vector<std::pair<Expression, std::pair<int64_t, Expression>>> groups;

    for (const auto& arg : args) {
        // Expanded so a factored offset (16*(1 + i) vs 16*i) still exposes its constant.
        auto [base, offset] = decompose_offset(symbolic::expand(arg));

        bool found = false;
        for (auto& [g_base, g_best] : groups) {
            if (symbolic::eq(g_base, base)) {
                if constexpr (IsMax) {
                    if (offset > g_best.first) {
                        g_best = {offset, arg};
                    }
                } else {
                    if (offset < g_best.first) {
                        g_best = {offset, arg};
                    }
                }
                found = true;
                break;
            }
        }
        if (!found) {
            groups.push_back({base, {offset, arg}});
        }
    }

    // If we eliminated any args, rebuild
    if (groups.size() < args.size()) {
        if (groups.size() == 1) {
            return groups[0].second.second;
        }
        SymEngine::vec_basic new_args;
        for (auto& [_, best] : groups) {
            new_args.push_back(best.second);
        }
        if constexpr (IsMax) {
            return SymEngine::max(new_args);
        } else {
            return SymEngine::min(new_args);
        }
    }

    return SymEngine::null;
}

// SymEngine::simplify (refine without assumptions + SimplifyVisitor) is the identity on trees of
// numbers, symbols, Add/Mul, FunctionSymbols and Min/Max with at most one numeric argument:
// without assumptions only numbers have a known sign, and Min/Max already fold numeric args.
bool is_plain_polynomial(const Expression& expr) {
    if (SymEngine::is_a<SymEngine::Integer>(*expr) || SymEngine::is_a<SymEngine::Rational>(*expr) ||
        SymEngine::is_a<SymEngine::Symbol>(*expr)) {
        return true;
    }
    if (SymEngine::is_a<SymEngine::Min>(*expr) || SymEngine::is_a<SymEngine::Max>(*expr)) {
        size_t numbers = 0;
        for (const auto& arg : expr->get_args()) {
            numbers += SymEngine::is_a_Number(*arg) ? 1 : 0;
        }
        if (numbers > 1) {
            return false;
        }
    } else if (!SymEngine::is_a<SymEngine::Add>(*expr) && !SymEngine::is_a<SymEngine::Mul>(*expr) &&
               !SymEngine::is_a<SymEngine::FunctionSymbol>(*expr)) {
        return false;
    }
    for (const auto& arg : expr->get_args()) {
        if (!is_plain_polynomial(arg)) {
            return false;
        }
    }
    return true;
}

} // anonymous namespace

Expression simplify(const Expression expr) {
    if (SymEngine::is_a<SymEngine::StrictLessThan>(*expr)) {
        auto slt = SymEngine::rcp_static_cast<const SymEngine::StrictLessThan>(expr);
        auto lhs = slt->get_arg1();
        auto rhs = slt->get_arg2();
        auto simple_lhs = symbolic::simplify(lhs);
        auto simple_rhs = symbolic::simplify(rhs);
        return symbolic::Lt(simple_lhs, simple_rhs);
    }
    if (SymEngine::is_a<SymEngine::LessThan>(*expr)) {
        auto le = SymEngine::rcp_static_cast<const SymEngine::LessThan>(expr);
        auto lhs = le->get_arg1();
        auto rhs = le->get_arg2();
        auto simple_lhs = symbolic::simplify(lhs);
        auto simple_rhs = symbolic::simplify(rhs);
        return symbolic::Le(simple_lhs, simple_rhs);
    }

    // Simplify max(a, a+c1, a+c2, ...) by keeping only the largest offset per base
    if (SymEngine::is_a<SymEngine::Max>(*expr)) {
        auto max_op = SymEngine::rcp_static_cast<const SymEngine::Max>(expr);
        auto args = max_op->get_args();
        // First simplify each arg
        SymEngine::vec_basic simple_args;
        for (const auto& arg : args) {
            simple_args.push_back(symbolic::simplify(arg));
        }
        auto result = simplify_minmax<true>(simple_args);
        if (!result.is_null()) {
            return result;
        }
        return SymEngine::max(simple_args);
    }

    // Simplify min(a, a+c1, a+c2, ...) by keeping only the smallest offset per base
    if (SymEngine::is_a<SymEngine::Min>(*expr)) {
        auto min_op = SymEngine::rcp_static_cast<const SymEngine::Min>(expr);
        auto args = min_op->get_args();
        // First simplify each arg
        SymEngine::vec_basic simple_args;
        for (const auto& arg : args) {
            simple_args.push_back(symbolic::simplify(arg));
        }
        auto result = simplify_minmax<false>(simple_args);
        if (!result.is_null()) {
            return result;
        }
        return SymEngine::min(simple_args);
    }

    if (SymEngine::is_a<SymEngine::Add>(*expr)) {
        auto add = SymEngine::rcp_static_cast<const SymEngine::Add>(expr);
        auto args = add->get_args();
        for (const auto& arg : args) {
            if (SymEngine::is_a<SymEngine::Max>(*arg)) {
                auto max_op = SymEngine::rcp_static_cast<const SymEngine::Max>(arg);
                auto max_args = max_op->get_args();

                std::vector<Expression> other_args;
                bool skipped = false;
                for (const auto& a : args) {
                    if (eq(a, arg) && !skipped) {
                        skipped = true;
                    } else {
                        other_args.push_back(a);
                    }
                }
                auto rest = SymEngine::add(other_args);

                SymEngine::vec_basic new_max_args;
                for (const auto& m_arg : max_args) {
                    new_max_args.push_back(symbolic::simplify(SymEngine::add(rest, m_arg)));
                }
                return SymEngine::max(new_max_args);
            }
        }
    }

    if (SymEngine::is_a<SymEngine::FunctionSymbol>(*expr)) {
        auto func_sym = SymEngine::rcp_static_cast<const SymEngine::FunctionSymbol>(expr);
        auto func_id = func_sym->get_name();
        if (func_id == "idiv" || func_id == "imod") {
            bool is_div = func_id == "idiv";
            auto lhs = func_sym->get_args()[0];
            auto rhs = func_sym->get_args()[1];
            auto folded = is_div ? symbolic::div(lhs, rhs) : symbolic::mod(lhs, rhs);
            if (!symbolic::eq(folded, expr)) {
                return folded;
            }
            if (symbolic::is_true(symbolic::Le(symbolic::zero(), lhs)) && symbolic::is_true(symbolic::Lt(lhs, rhs))) {
                return is_div ? Expression(symbolic::zero()) : lhs;
            }
            // (k*X) is an exact multiple of c when c divides k.
            if (SymEngine::is_a<SymEngine::Mul>(*lhs) && SymEngine::is_a<SymEngine::Integer>(*rhs)) {
                auto lhs_mul = SymEngine::rcp_static_cast<const SymEngine::Mul>(lhs);
                const auto& c = SymEngine::down_cast<const SymEngine::Integer&>(*rhs).as_integer_class();
                if (SymEngine::is_a<SymEngine::Integer>(*lhs_mul->get_coef()) && c != 0) {
                    const auto& k =
                        SymEngine::down_cast<const SymEngine::Integer&>(*lhs_mul->get_coef()).as_integer_class();
                    if (k % c == 0) {
                        if (!is_div) {
                            return symbolic::zero();
                        }
                        auto rest = SymEngine::div(lhs, lhs_mul->get_coef());
                        return SymEngine::mul(SymEngine::integer(SymEngine::integer_class(k / c)), rest);
                    }
                }
            }
        } else if (func_id == "zext_i64") {
            auto arg = func_sym->get_args()[0];
            auto simple_arg = symbolic::simplify(arg);

            bool non_negative = false;
            if (SymEngine::is_a<SymEngine::Integer>(*simple_arg)) {
                try {
                    if (SymEngine::rcp_static_cast<const SymEngine::Integer>(simple_arg)->as_int() >= 0) {
                        non_negative = true;
                    }
                } catch (const SymEngine::SymEngineException&) {
                    // Integer too large to check, assume not simplifiable
                }
            } else if (SymEngine::is_a<SymEngine::Max>(*simple_arg)) {
                auto max_op = SymEngine::rcp_static_cast<const SymEngine::Max>(simple_arg);
                for (const auto& m_arg : max_op->get_args()) {
                    if (SymEngine::is_a<SymEngine::Integer>(*m_arg)) {
                        try {
                            if (SymEngine::rcp_static_cast<const SymEngine::Integer>(m_arg)->as_int() >= 0) {
                                non_negative = true;
                                break;
                            }
                        } catch (const SymEngine::SymEngineException&) {
                            // Integer too large, skip this arg
                        }
                    }
                }
            }

            if (non_negative) {
                return simple_arg;
            }

            if (!eq(arg, simple_arg)) {
                return zext_i64(simple_arg);
            }
        } else if (func_id == "iabs") {
            auto arg = func_sym->get_args()[0];
            auto simple_arg = symbolic::simplify(arg);
            if (SymEngine::is_a<SymEngine::Integer>(*simple_arg)) {
                try {
                    auto val = SymEngine::rcp_static_cast<const SymEngine::Integer>(simple_arg)->as_int();
                    return integer(val >= 0 ? val : -val);
                } catch (const SymEngine::SymEngineException&) {
                    // Integer too large, cannot simplify - fall through
                }
            }
        }
    }

    if (is_plain_polynomial(expr)) {
        return expr;
    }

    try {
        auto new_expr = SymEngine::simplify(expr);
        return new_expr;
    } catch (const SymEngine::SymEngineException& e) {
        return expr;
    }
};

Expression overapproximate(const Expression expr) {
    // For min: pick the arg with the largest integer offset (upper bound of min)
    if (SymEngine::is_a<SymEngine::Min>(*expr)) {
        auto min_op = SymEngine::rcp_static_cast<const SymEngine::Min>(expr);
        auto args = min_op->get_args();

        // First overapproximate each arg recursively
        SymEngine::vec_basic approx_args;
        for (const auto& arg : args) {
            approx_args.push_back(overapproximate(arg));
        }

        // Find the arg with purely integer value (prefer constant over symbolic)
        Expression best = SymEngine::null;
        int64_t best_val = std::numeric_limits<int64_t>::min();
        bool has_integer = false;
        for (const auto& arg : approx_args) {
            if (SymEngine::is_a<SymEngine::Integer>(*arg)) {
                try {
                    auto val = SymEngine::rcp_static_cast<const SymEngine::Integer>(arg)->as_int();
                    if (!has_integer || val > best_val) {
                        best = arg;
                        best_val = val;
                        has_integer = true;
                    }
                } catch (const SymEngine::SymEngineException&) {
                }
            }
        }
        if (has_integer) {
            return best;
        }

        // No pure integer arg — group by base, pick largest offset per group
        auto result = simplify_minmax<true>(approx_args);
        if (!result.is_null()) {
            return result;
        }
        return SymEngine::min(approx_args);
    }

    // For max: pick the arg with the largest integer offset (upper bound of max)
    if (SymEngine::is_a<SymEngine::Max>(*expr)) {
        auto max_op = SymEngine::rcp_static_cast<const SymEngine::Max>(expr);
        auto args = max_op->get_args();

        SymEngine::vec_basic approx_args;
        for (const auto& arg : args) {
            approx_args.push_back(overapproximate(arg));
        }

        Expression best = SymEngine::null;
        int64_t best_val = std::numeric_limits<int64_t>::min();
        bool all_integer = true;
        for (const auto& arg : approx_args) {
            if (SymEngine::is_a<SymEngine::Integer>(*arg)) {
                try {
                    auto val = SymEngine::rcp_static_cast<const SymEngine::Integer>(arg)->as_int();
                    if (val > best_val) {
                        best = arg;
                        best_val = val;
                    }
                } catch (const SymEngine::SymEngineException&) {
                    all_integer = false;
                }
            } else {
                all_integer = false;
            }
        }
        // An integer bounds a max only if every argument does: max(8, x) may exceed 8.
        if (all_integer && !best.is_null()) {
            return best;
        }

        auto result = simplify_minmax<true>(approx_args);
        if (!result.is_null()) {
            return result;
        }
        return SymEngine::max(approx_args);
    }

    // Recurse into Add
    if (SymEngine::is_a<SymEngine::Add>(*expr)) {
        auto add_node = SymEngine::rcp_static_cast<const SymEngine::Add>(expr);
        auto args = add_node->get_args();

        // If an addend is a Min (or, failing that, a Max), distribute the rest into it:
        // min(a, b) + c = min(a+c, b+c), max(a, b) + c = max(a+c, b+c)
        // This exposes pure integer args after cancellation, e.g. for the merged extent
        // max(min(...), min(...)) - base + 1 of several clipped accesses.
        SymEngine::vec_basic min_children;
        SymEngine::vec_basic rest;
        int min_count = 0;
        bool is_max = false;
        auto distributable = [](const Expression& arg) {
            return SymEngine::is_a<SymEngine::Min>(*arg);
        };
        auto pick = std::find_if(args.begin(), args.end(), distributable);
        if (pick == args.end()) {
            pick = std::find_if(args.begin(), args.end(), [](const Expression& arg) {
                return SymEngine::is_a<SymEngine::Max>(*arg);
            });
            is_max = pick != args.end();
        }
        for (auto it = args.begin(); it != args.end(); ++it) {
            if (it == pick) {
                min_count++;
                for (const auto& mc : (*it)->get_args()) {
                    min_children.push_back(mc);
                }
            } else {
                rest.push_back(*it);
            }
        }

        if (min_count == 1 && !rest.empty()) {
            auto sum_rest = SymEngine::add(rest);
            SymEngine::vec_basic new_min_args;
            for (const auto& mc : min_children) {
                new_min_args.push_back(SymEngine::expand(SymEngine::add(mc, sum_rest)));
            }
            return overapproximate(is_max ? SymEngine::max(new_min_args) : SymEngine::min(new_min_args));
        }

        // Normal case: recurse into each addend
        SymEngine::vec_basic new_args;
        bool changed = false;
        for (const auto& arg : args) {
            auto new_arg = overapproximate(arg);
            new_args.push_back(new_arg);
            if (!symbolic::eq(arg, new_arg)) {
                changed = true;
            }
        }
        if (changed) {
            return SymEngine::add(new_args);
        }
    }

    // Recurse into Mul
    if (SymEngine::is_a<SymEngine::Mul>(*expr)) {
        auto mul_node = SymEngine::rcp_static_cast<const SymEngine::Mul>(expr);
        auto args = mul_node->get_args();
        SymEngine::vec_basic new_args;
        bool changed = false;
        for (const auto& arg : args) {
            auto new_arg = overapproximate(arg);
            new_args.push_back(new_arg);
            if (!symbolic::eq(arg, new_arg)) {
                changed = true;
            }
        }
        if (changed) {
            return SymEngine::mul(new_args);
        }
    }

    return expr;
};

bool eq(const Expression lhs, const Expression rhs) {
    return SymEngine::eq(*lhs, *rhs);
};

bool null_safe_eq(const Expression lhs, const Expression rhs) {
    if (lhs.is_null() && rhs.is_null()) {
        return true;
    } else if (!lhs.is_null() && !rhs.is_null()) {
        return SymEngine::eq(*lhs, *rhs);
    } else {
        return false;
    }
}

std::optional<int64_t> constant(const Expression expr) {
    if (expr.is_null()) {
        return std::nullopt;
    }
    auto expanded = SymEngine::is_a<SymEngine::Integer>(*expr) ? expr : symbolic::expand(expr);
    if (!SymEngine::is_a<SymEngine::Integer>(*expanded)) {
        return std::nullopt;
    }
    auto& value = SymEngine::down_cast<const SymEngine::Integer&>(*expanded).as_integer_class();
    // SymEngine reads only C longs, 32 bits on LLP64: split the value into high * 2^32 + low, low in [0, 2^32). It
    // fits 64 bits exactly if high fits 32.
    SymEngine::integer_class radix, high, low;
    SymEngine::mp_pow_ui(radix, SymEngine::integer_class(2), 32);
    SymEngine::mp_fdiv_qr(high, low, value, radix);
    SymEngine::integer_class lowest(std::numeric_limits<int32_t>::min());
    SymEngine::integer_class highest(std::numeric_limits<int32_t>::max());
    if (high < lowest || high > highest) {
        return std::nullopt;
    }
    auto bits = (static_cast<uint64_t>(static_cast<int64_t>(SymEngine::mp_get_si(high))) << 32) |
                static_cast<uint64_t>(SymEngine::mp_get_ui(low));
    return static_cast<int64_t>(bits);
}

Expression fold_integer_divisions(Expression expr) {
    for (bool changed = true; changed;) {
        changed = false;
        for (auto& call : SymEngine::atoms<SymEngine::FunctionSymbol>(*expr)) {
            auto& function = SymEngine::down_cast<const SymEngine::FunctionSymbol&>(*call);
            auto args = function.get_args();
            bool division = function.get_name() == "idiv";
            if (!division && function.get_name() != "imod") {
                continue;
            }
            auto divisor = constant(args[1]);
            if (!divisor || *divisor <= 0) {
                continue;
            }
            auto dividend = symbolic::expand(args[0]);
            bool exact = std::ranges::all_of(summands(dividend), [&](auto& term) {
                return integer_coefficient(term) % *divisor == 0;
            });
            Expression folded;
            if (exact) {
                folded = division ? symbolic::expand(SymEngine::div(dividend, args[1])) : Expression(zero());
            } else if (constant(dividend)) {
                folded = division ? symbolic::div(dividend, args[1]) : symbolic::mod(dividend, args[1]);
            } else {
                continue;
            }
            expr = symbolic::expand(symbolic::subs(expr, call, folded));
            changed = true;
            break;
        }
    }
    return expr;
}

MultiExpression summands(const Expression expr) {
    if (SymEngine::is_a<SymEngine::Add>(*expr)) {
        auto args = expr->get_args();
        return MultiExpression(args.begin(), args.end());
    }
    return {expr};
}

int64_t integer_coefficient(const Expression term) {
    if (auto value = constant(term)) {
        return *value;
    }
    if (SymEngine::is_a<SymEngine::Mul>(*term)) {
        if (auto factor = constant(SymEngine::down_cast<const SymEngine::Mul&>(*term).get_coef())) {
            return *factor;
        }
    }
    return 1;
}

bool has_integer_coefficients(const Expression expr) {
    for (auto& term : summands(expr)) {
        Expression factor = term;
        if (SymEngine::is_a<SymEngine::Mul>(*term)) {
            factor = SymEngine::down_cast<const SymEngine::Mul&>(*term).get_coef();
        }
        if (SymEngine::is_a_Number(*factor) && !SymEngine::is_a<SymEngine::Integer>(*factor)) {
            return false;
        }
    }
    return true;
}

bool uses(const Expression expr, const Symbol sym) {
    return SymEngine::has_symbol(*expr, *sym);
};

bool uses(const Expression expr, const std::string& name) {
    return symbolic::uses(expr, symbol(name));
};

SymbolSet atoms(const Expression expr) {
    struct Hash {
        size_t operator()(const Expression& e) const noexcept {
            return e->hash();
        }
    };
    struct Eq {
        bool operator()(const Expression& a, const Expression& b) const noexcept {
            return a.get() == b.get() || SymEngine::eq(*a, *b);
        }
    };
    // Pure and very hot (bounding, delinearization, MLA); memoized per thread.
    static constexpr size_t kMaxEntries = 1 << 15;
    thread_local std::unordered_map<Expression, SymbolSet, Hash, Eq> memo;
    auto it = memo.find(expr);
    if (it != memo.end()) {
        return it->second;
    }
    if (memo.size() >= kMaxEntries) {
        memo.clear();
    }
    SymbolSet atoms;
    for (auto& atom : SymEngine::atoms<const SymEngine::Basic>(*expr)) {
        if (SymEngine::is_a<SymEngine::Symbol>(*atom)) {
            atoms.insert(SymEngine::rcp_static_cast<const SymEngine::Symbol>(atom));
        }
    }
    memo.emplace(expr, atoms);
    return atoms;
};

ExpressionSet muls(const Expression expr) {
    return SymEngine::atoms<const SymEngine::Mul>(*expr);
};

Expression subs(const Expression expr, const Expression old_expr, const Expression new_expr) {
    SymEngine::map_basic_basic d;
    d[old_expr] = new_expr;

    return SymEngine::subs(expr, d);
};

Condition subs(const Condition expr, const Expression old_expr, const Expression new_expr) {
    SymEngine::map_basic_basic d;
    d[old_expr] = new_expr;

    return SymEngine::rcp_dynamic_cast<const SymEngine::Boolean>(subs(expr, d));
};

Condition subs(const Condition expr, const symbolic::ExpressionMapping& replacements) {
    return SymEngine::rcp_dynamic_cast<const SymEngine::Boolean>(SymEngine::subs(expr, replacements));
}

bool substitute(ExpressionSet& set, const symbolic::ExpressionMapping& replacements) {
    bool changed = false;

    std::vector<std::tuple<ExpressionSet::const_iterator, Expression>> replacements_vec;

    for (auto it = set.begin(); it != set.end(); ++it) {
        auto new_expr = SymEngine::subs(*it, replacements);
        if (new_expr.get() != it->get()) {
            replacements_vec.emplace_back(it, new_expr);
            changed = true;
        }
    }

    for (auto& [old_it, new_entry] : replacements_vec) {
        auto extracted = set.extract(old_it);
        extracted.value() = new_entry;
        set.insert(std::move(extracted));
    }

    return changed;
}

MultiExpression substitute(const MultiExpression& vec, const symbolic::ExpressionMapping& replacements) {
    MultiExpression remapped;
    remapped.reserve(vec.size());
    for (auto& dim : vec) {
        remapped.emplace_back(symbolic::subs(dim, replacements));
    }
    return std::move(remapped);
}

Expression parse(const std::string& expr_str) {
    static const std::regex gpu_builtin(R"(\b(?:threadIdx|blockIdx|blockDim|gridDim)\.[xyz]\b)");
    std::map<const std::string, const Expression> constants;
    std::string parsed_text;
    std::string prefix = "__daisy_parse_gpu_";
    while (expr_str.find(prefix) != std::string::npos) {
        prefix += "_";
    }
    size_t position = 0;
    // SymEngine's lexer rejects dots in identifiers; parser-local tokens restore the original builtin symbols.
    for (auto match = std::sregex_iterator(expr_str.begin(), expr_str.end(), gpu_builtin);
         match != std::sregex_iterator();
         ++match) {
        parsed_text.append(expr_str, position, match->position() - position);
        auto token = prefix + std::to_string(constants.size());
        constants.emplace(token, symbolic::symbol(match->str()));
        parsed_text += token;
        position = match->position() + match->length();
    }
    parsed_text.append(expr_str, position, std::string::npos);
    // Identifiers are program symbols: SymEngine would read a variable named e or pi as a mathematical constant.
    for (auto name : {"e", "E", "pi", "I", "EulerGamma", "Catalan", "GoldenRatio"}) {
        constants.emplace(name, symbolic::symbol(name));
    }
    auto expr = SymEngine::parse(parsed_text, true, constants);
    expr = symbolic::subs(expr, symbolic::symbol("true"), symbolic::one());
    expr = symbolic::subs(expr, symbolic::symbol("false"), symbolic::zero());
    return expr;
};

Expression inverse(const Expression expr, const Symbol symbol) {
    // Currently only affine inverse is supported
    SymbolVec symbols = {symbol};
    Polynomial poly = polynomial(expr, symbols);
    if (poly.is_null()) {
        return SymEngine::null;
    }
    AffineCoeffs affine_coeffs = affine_coefficients(poly);
    return affine_inverse(affine_coeffs, symbol);
}

/***** NV Symbols *****/

Symbol threadIdx_x() {
    return symbol("threadIdx.x");
};

Symbol threadIdx_y() {
    return symbol("threadIdx.y");
};

Symbol threadIdx_z() {
    return symbol("threadIdx.z");
};

Symbol blockDim_x() {
    return symbol("blockDim.x");
};

Symbol blockDim_y() {
    return symbol("blockDim.y");
};

Symbol blockDim_z() {
    return symbol("blockDim.z");
};

Symbol blockIdx_x() {
    return symbol("blockIdx.x");
};

Symbol blockIdx_y() {
    return symbol("blockIdx.y");
};

Symbol blockIdx_z() {
    return symbol("blockIdx.z");
};

Symbol gridDim_x() {
    return symbol("gridDim.x");
};

Symbol gridDim_y() {
    return symbol("gridDim.y");
};

Symbol gridDim_z() {
    return symbol("gridDim.z");
}

bool has_dynamic_sizeof(const Expression expr) {
    for (auto& func : SymEngine::atoms<SymEngine::FunctionSymbol>(*expr)) {
        if (SymEngine::is_a<DynamicSizeOfFunction>(*func) &&
            SymEngine::rcp_static_cast<const SymEngine::FunctionSymbol>(func)->get_name() == "dynamic_sizeof") {
            return true;
        }
    }
    return false;
};

} // namespace symbolic
} // namespace sdfg
