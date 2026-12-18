#include "sdfg/symbolic/extreme_values.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <optional>
#include <unordered_map>
#include <vector>

#include "sdfg/symbolic/polynomials.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/symbolic/utils.h"
#include "symengine/basic.h"
#include "symengine/constants.h"
#include "symengine/functions.h"
#include "symengine/mul.h"
#include "symengine/number.h"

namespace sdfg {
namespace symbolic {

namespace {

// Type-derived "trivial" bounds (see `Assumption::create`) inject the primitive
// type's numeric limits as loose lower/upper bounds — e.g. an `int64_t` loop
// counter gets `[INT64_MIN, INT64_MAX]` alongside its real loop range. In a
// `min`/`max` aggregation these sentinels are, by construction, the loosest
// possible operand (>= / <= every value the variable can take), so they never
// tighten the result. Worse, when a real bound is symbolic they leave an
// irreducible `min(N-3, INT64_MAX)` that blocks coupled cancellation such as
// proving `N - 2 - j >= 0` from `j <= N - 3`. We therefore drop these
// sentinels from the aggregation whenever a real bound is also present.
//
// Only exact type-limit magnitudes are matched (a real bound coincidentally
// equal to a type limit is astronomically unlikely, and dropping it from a
// min/max is sound regardless — it only affects tightness). Unsigned lower
// limits are 0, which is a common *real* bound, so they are intentionally NOT
// treated as sentinels.
bool matches_any(const Expression& e, const std::vector<int64_t>& values) {
    if (!SymEngine::is_a<SymEngine::Integer>(*e)) {
        return false;
    }
    for (auto v : values) {
        if (SymEngine::eq(*e, *symbolic::integer(v))) {
            return true;
        }
    }
    return false;
}

bool is_type_upper_sentinel(const Expression& e) {
    static const std::vector<int64_t> kMaxima = {
        127, 255, 32767, 65535, 2147483647LL, 4294967295LL, 9223372036854775807LL
    };
    return matches_any(e, kMaxima);
}

bool is_type_lower_sentinel(const Expression& e) {
    static const std::vector<int64_t> kMinima = {-128, -32768, -2147483648LL, std::numeric_limits<int64_t>::min()};
    return matches_any(e, kMinima);
}

// Upper/lower residues of solving constraint `c <= 0` for `sym` (null if not invertible).
struct ConstraintProjection {
    Expression upper;
    Expression lower;
};

struct ProjectionKeyHash {
    size_t operator()(const std::pair<Expression, Expression>& k) const noexcept {
        size_t h = k.first->hash();
        h ^= k.second->hash() + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct ProjectionKeyEq {
    bool operator()(const std::pair<Expression, Expression>& a, const std::pair<Expression, Expression>& b) const noexcept {
        return SymEngine::eq(*a.first, *b.first) && SymEngine::eq(*a.second, *b.second);
    }
};

// Pure function of (c, sym); memoized because prove_ge_zero builds many short-lived BoundAnalysis instances.
const ConstraintProjection& project_constraint(const Expression& c, const Symbol& sym) {
    static constexpr size_t kMaxEntries = 1 << 16;
    thread_local std::
        unordered_map<std::pair<Expression, Expression>, ConstraintProjection, ProjectionKeyHash, ProjectionKeyEq>
            memo;
    auto key = std::make_pair(c, Expression(sym));
    auto it = memo.find(key);
    if (it != memo.end()) {
        return it->second;
    }
    if (memo.size() >= kMaxEntries) {
        memo.clear();
    }
    ConstraintProjection proj;
    proj.upper = symbolic::solve_affine_bound(c, sym, symbolic::zero(), /*is_lower_bound=*/false);
    auto neg_c = symbolic::expand(symbolic::mul(symbolic::integer(-1), c));
    proj.lower = symbolic::solve_affine_bound(neg_c, sym, symbolic::zero(), /*is_lower_bound=*/true);
    return memo.emplace(std::move(key), std::move(proj)).first->second;
}

} // namespace

// ============================================================================
// BoundAnalysis implementation
// ============================================================================

BoundAnalysis::BoundAnalysis(
    const SymbolSet& parameters,
    const Assumptions& assumptions,
    bool use_tight_assumptions,
    int64_t budget,
    bool project_constraints
)
    : parameters_(parameters), assumptions_(assumptions), use_tight_(use_tight_assumptions), budget_(budget),
      project_constraints_(project_constraints) {
}

Interval BoundAnalysis::bound(const Expression& expr) {
    return visit(expr, 0);
}

Expression BoundAnalysis::lower_bound(const Expression& expr) {
    return visit(expr, 0).lower;
}

Expression BoundAnalysis::upper_bound(const Expression& expr) {
    return visit(expr, 0).upper;
}

// ============================================================================
// Main dispatch
// ============================================================================

// Proof-search work budget. Some queries over deeply-nested tile nests (e.g.
// blocked LU) trigger a large fan-out of speculative sub-proofs that ultimately
// return "unknown"; the successful bounds resolve in far fewer steps. Capping
// the total node visits per top-level query bails those fruitless searches early
// with the same (conservative "unknown") result, keeping analysis time bounded.
// Tunable via DOCC_BOUND_BUDGET for diagnostics.
namespace {
thread_local int64_t g_bound_work = 0;
thread_local int g_bound_depth = 0;
// Bumped whenever the budget cuts a visit short; results computed meanwhile are not cached.
thread_local uint64_t g_budget_hits = 0;

// Resets the work counter on the outermost top-level query only.
struct BoundWorkGuard {
    BoundWorkGuard() {
        if (g_bound_depth++ == 0) {
            g_bound_work = 0;
        }
    }
    ~BoundWorkGuard() {
        --g_bound_depth;
    }
};
} // namespace

Interval BoundAnalysis::visit(const Expression& expr, size_t depth) {
    if (depth > MAX_DEPTH) {
        ++limit_hits_;
        return Interval::failure();
    }
    // Work budget across the whole top-level proof; per-instance limit, shared
    // transient counter (thread_local) so nested descent accumulates correctly.
    if (g_bound_depth > 0 && ++g_bound_work > budget_) {
        ++g_budget_hits;
        return Interval::failure();
    }

    // Cache lookup. The cache stores only fully-successful intervals (both
    // endpoints non-null) AND that were produced without triggering the
    // `visit_symbol` cycle guard anywhere in the subtree. A cycle hit during
    // resolution means the intermediate result depended on the current
    // `visiting_` state — for example, `visit_symbol(j)` called nested under
    // `visit_symbol(i)` may fail to project a coupled constraint because the
    // residue references `i` (which is already in `visiting_`) and returns the
    // un-tightened per-symbol bound. Caching that value would prevent a later
    // top-level call for `j` (with empty `visiting_`) from doing the
    // projection successfully.
    auto it = cache_.find(expr);
    if (it != cache_.end()) {
        return it->second;
    }

    size_t cycle_hits_before = cycle_hits_;
    size_t limit_hits_before = limit_hits_;
    uint64_t budget_hits_before = g_budget_hits;
    Interval result = visit_uncached(expr, depth);

    // Untainted results (incl. failures) depend only on `expr` under this instance's fixed inputs.
    if (cycle_hits_ == cycle_hits_before && limit_hits_ == limit_hits_before && g_budget_hits == budget_hits_before) {
        cache_.emplace(expr, result);
    }
    return result;
}

Interval BoundAnalysis::visit_uncached(const Expression& expr, size_t depth) {
    // Fail on NaN / Infty
    if (SymEngine::is_a<SymEngine::NaN>(*expr) || SymEngine::is_a<SymEngine::Infty>(*expr)) {
        return Interval::failure();
    }

    // Integer constant
    if (SymEngine::is_a<SymEngine::Integer>(*expr)) {
        return Interval::exact(expr);
    }

    // Rational constant
    if (SymEngine::is_a<SymEngine::Rational>(*expr)) {
        return Interval::exact(expr);
    }

    // Symbol: parameter check (early return before deeper analysis)
    if (SymEngine::is_a<SymEngine::Symbol>(*expr)) {
        auto sym = SymEngine::rcp_static_cast<const SymEngine::Symbol>(expr);
        if (parameters_.find(sym) != parameters_.end()) {
            return Interval::exact(sym);
        }
        return visit_symbol(sym, depth);
    }

    // Function symbols (idiv, imod, zext_i64, trunc_i32)
    if (SymEngine::is_a<SymEngine::FunctionSymbol>(*expr)) {
        return visit_function(SymEngine::rcp_static_cast<const SymEngine::FunctionSymbol>(expr), depth);
    }

    // Pow
    if (SymEngine::is_a<SymEngine::Pow>(*expr)) {
        return visit_pow(SymEngine::rcp_static_cast<const SymEngine::Pow>(expr), depth);
    }

    // Mul
    if (SymEngine::is_a<SymEngine::Mul>(*expr)) {
        return visit_mul(SymEngine::rcp_static_cast<const SymEngine::Mul>(expr), depth);
    }

    // Add
    if (SymEngine::is_a<SymEngine::Add>(*expr)) {
        return visit_add(SymEngine::rcp_static_cast<const SymEngine::Add>(expr), depth);
    }

    // Max
    if (SymEngine::is_a<SymEngine::Max>(*expr)) {
        return visit_max(expr, depth);
    }

    // Min
    if (SymEngine::is_a<SymEngine::Min>(*expr)) {
        return visit_min(expr, depth);
    }

    return Interval::failure();
}

// ============================================================================
// Symbol
// ============================================================================

Interval BoundAnalysis::visit_symbol(const SymEngine::RCP<const SymEngine::Symbol>& sym, size_t depth) {
    // Cycle detection: if we're already computing bounds for this symbol, break the cycle
    if (visiting_.count(sym)) {
        ++cycle_hits_;
        return Interval::failure();
    }
    visiting_.insert(sym);

    auto it = assumptions_.find(sym);
    if (it == assumptions_.end()) {
        visiting_.erase(sym);
        return Interval::failure();
    }
    const auto& assum = it->second;

    Expression lb = SymEngine::null;
    Expression ub = SymEngine::null;

    if (use_tight_) {
        // Tight mode: use tight bounds
        if (!assum.tight_lower_bound().is_null()) {
            lb = visit(assum.tight_lower_bound(), depth + 1).lower;
        }
        if (!assum.tight_upper_bound().is_null()) {
            ub = visit(assum.tight_upper_bound(), depth + 1).upper;
        }
    } else {
        // Loose mode: effective lower bound = max of all lower_bounds.
        // Type-limit sentinels are pruned when a real bound exists (see
        // `is_type_lower_sentinel`): they only ever loosen the max and would
        // otherwise block coupled cancellation downstream.
        Expression lb_real = SymEngine::null;
        Expression lb_sentinel = SymEngine::null;
        for (auto& bound : assum.lower_bounds()) {
            auto bound_lb = visit(bound, depth + 1).lower;
            if (bound_lb.is_null()) {
                continue;
            }
            if (is_type_lower_sentinel(bound)) {
                lb_sentinel = lb_sentinel.is_null() ? bound_lb : symbolic::max(lb_sentinel, bound_lb);
            } else {
                lb_real = lb_real.is_null() ? bound_lb : symbolic::max(lb_real, bound_lb);
            }
        }
        lb = !lb_real.is_null() ? lb_real : lb_sentinel;
        // Fall back to tight_lower_bound
        if (lb.is_null() && !assum.tight_lower_bound().is_null()) {
            lb = assum.tight_lower_bound();
        }

        // Effective upper bound = min of all upper_bounds (sentinels pruned
        // when a real bound exists, mirroring the lower-bound handling).
        Expression ub_real = SymEngine::null;
        Expression ub_sentinel = SymEngine::null;
        for (auto& bound : assum.upper_bounds()) {
            auto bound_ub = visit(bound, depth + 1).upper;
            if (bound_ub.is_null()) {
                continue;
            }
            if (is_type_upper_sentinel(bound)) {
                ub_sentinel = ub_sentinel.is_null() ? bound_ub : symbolic::min(ub_sentinel, bound_ub);
            } else {
                ub_real = ub_real.is_null() ? bound_ub : symbolic::min(ub_real, bound_ub);
            }
        }
        ub = !ub_real.is_null() ? ub_real : ub_sentinel;
        // Fall back to tight_upper_bound
        if (ub.is_null() && !assum.tight_upper_bound().is_null()) {
            ub = assum.tight_upper_bound();
        }
    }

    // Project per-symbol bounds out of coupled affine constraints. Applies
    // in both tight and loose modes — the projection only ever intersects
    // (min for upper, max for lower) with the existing per-symbol bound, so
    // it can only tighten and is sound in either mode.
    //
    // Each constraint `c <= 0` involving `sym` and other symbols can be
    // rearranged via affine inversion into `sym <= U(other syms)` (when
    // the coefficient on `sym` is positive) or `sym >= L(other syms)`
    // (when negative). The residue `U` / `L` is then bounded recursively
    // by the same `BoundAnalysis`; the cycle guard already prevents
    // re-entry on `sym`, so any constraint whose residue ultimately
    // depends on `sym` itself collapses to failure rather than tightening
    // — this is the soundness fence against the "j <= 15-i, i <= 15-j"
    // mutual-dependency case that motivated refusing such literals in
    // `extract_bound_from_literal` historically. The cycle guard also bumps
    // `cycle_hits_`, which prevents `visit()` from caching the un-tightened
    // result so a later top-level query for the same symbol (without the
    // cycle context) can re-run the projection successfully.
    //
    // Sign handling: `solve_affine_bound` only inverts positive
    // coefficients. For negative coefficients, negate the constraint and
    // flip the inequality direction.
    static const ExpressionSet kNoConstraints;
    for (const auto& c : project_constraints_ ? assum.constraints() : kNoConstraints) {
        // Copy: the memo may be cleared by nested visits.
        const ConstraintProjection proj = project_constraint(c, sym);
        // Upper-bound projection (positive coeff): solve `c <= 0` for sym
        if (const auto& u_residue = proj.upper; !u_residue.is_null()) {
            auto u_iv = visit(u_residue, depth + 1);
            if (!u_iv.upper.is_null()) {
                ub = ub.is_null() ? u_iv.upper : symbolic::min(ub, u_iv.upper);
            }
        }
        // Lower-bound projection (negative coeff): solve `-c >= 0` for sym
        if (const auto& l_residue = proj.lower; !l_residue.is_null()) {
            auto l_iv = visit(l_residue, depth + 1);
            if (!l_iv.lower.is_null()) {
                lb = lb.is_null() ? l_iv.lower : symbolic::max(lb, l_iv.lower);
            }
        }
    }

    // For constant symbols without evolution (outer-scope values, array dimensions),
    // the symbol's value is exactly itself. Use it as fallback when bounds are missing.
    if (assum.constant() && assum.map().is_null()) {
        if (lb.is_null()) {
            lb = sym;
        }
        if (ub.is_null()) {
            ub = sym;
        }
    }

    visiting_.erase(sym);
    return {lb, ub};
}

// ============================================================================
// FunctionSymbol (idiv, imod, zext_i64, trunc_i32)
// ============================================================================

Interval BoundAnalysis::visit_function(const SymEngine::RCP<const SymEngine::FunctionSymbol>& func, size_t depth) {
    auto func_id = func->get_name();

    // zext_i64: monotonic, bounds pass through
    if (func_id == "zext_i64") {
        auto zext = SymEngine::rcp_static_cast<const symbolic::ZExtI64Function>(func);
        auto arg_iv = visit(zext->get_args()[0], depth + 1);
        Expression lb = arg_iv.has_lower() ? symbolic::zext_i64(arg_iv.lower) : SymEngine::null;
        Expression ub = arg_iv.has_upper() ? symbolic::zext_i64(arg_iv.upper) : SymEngine::null;
        return {lb, ub};
    }

    // trunc_i32: monotonic, bounds pass through
    if (func_id == "trunc_i32") {
        auto trunc = SymEngine::rcp_static_cast<const symbolic::TruncI32Function>(func);
        auto arg_iv = visit(trunc->get_args()[0], depth + 1);
        Expression lb = arg_iv.has_lower() ? symbolic::trunc_i32(arg_iv.lower) : SymEngine::null;
        Expression ub = arg_iv.has_upper() ? symbolic::trunc_i32(arg_iv.upper) : SymEngine::null;
        return {lb, ub};
    }

    // idiv(numerator, denominator) — C truncating division by a non-zero constant
    if (func_id == "idiv") {
        auto numerator = func->get_args()[0];
        auto denominator = func->get_args()[1];
        if (!SymEngine::is_a<const SymEngine::Integer>(*denominator) || symbolic::eq(denominator, symbolic::zero())) {
            return Interval::failure();
        }
        // Truncation is monotone in the numerator: increasing for a positive and decreasing for a negative
        // denominator, so each numerator bound maps through independently (one-sided bounds stay one-sided).
        auto num_iv = visit(numerator, depth + 1);
        Expression lb = num_iv.has_lower() ? symbolic::div(num_iv.lower, denominator) : Expression(SymEngine::null);
        Expression ub = num_iv.has_upper() ? symbolic::div(num_iv.upper, denominator) : Expression(SymEngine::null);
        if (SymEngine::down_cast<const SymEngine::Integer&>(*denominator).is_negative()) {
            std::swap(lb, ub);
        }
        if (lb.is_null() && ub.is_null()) {
            return Interval::failure();
        }
        return {lb, ub};
    }

    // imod(lhs, rhs) — C remainder by a non-zero constant: sign of lhs, magnitude below |rhs|
    if (func_id == "imod") {
        auto lhs = func->get_args()[0];
        auto rhs = func->get_args()[1];
        if (!SymEngine::is_a<const SymEngine::Integer>(*rhs) || symbolic::eq(rhs, symbolic::zero())) {
            return Interval::failure();
        }
        auto zero = symbolic::zero();
        auto max_magnitude =
            symbolic::integer(std::abs(SymEngine::down_cast<const SymEngine::Integer&>(*rhs).as_int()) - 1);

        auto lhs_iv = visit(lhs, depth + 1);

        // One dividend, such as a parameter, has one remainder.
        if (lhs_iv.has_lower() && lhs_iv.has_upper() && symbolic::eq(lhs_iv.lower, lhs_iv.upper)) {
            auto remainder = symbolic::mod(lhs_iv.lower, rhs);
            return {remainder, remainder};
        }

        // Exact for literal bounds with a common quotient: the remainder is then lhs - rhs*q, increasing in lhs.
        if (lhs_iv.has_lower() && lhs_iv.has_upper() && SymEngine::is_a<SymEngine::Integer>(*lhs_iv.lower) &&
            SymEngine::is_a<SymEngine::Integer>(*lhs_iv.upper)) {
            auto q_lower = symbolic::div(lhs_iv.lower, rhs);
            auto q_upper = symbolic::div(lhs_iv.upper, rhs);
            if (SymEngine::is_a<SymEngine::Integer>(*q_lower) && symbolic::eq(q_lower, q_upper)) {
                return {symbolic::mod(lhs_iv.lower, rhs), symbolic::mod(lhs_iv.upper, rhs)};
            }
        }

        bool non_negative = lhs_iv.has_lower() && symbolic::is_true(symbolic::Ge(lhs_iv.lower, zero));
        bool non_positive = lhs_iv.has_upper() && symbolic::is_true(symbolic::Le(lhs_iv.upper, zero));
        if (non_negative) {
            return {zero, max_magnitude};
        }
        if (non_positive) {
            return {symbolic::mul(symbolic::integer(-1), max_magnitude), zero};
        }
        return {symbolic::mul(symbolic::integer(-1), max_magnitude), max_magnitude};
    }

    return Interval::failure();
}

// ============================================================================
// Pow(base, k) with constant integer exponent k
// ============================================================================

Interval BoundAnalysis::visit_pow(const SymEngine::RCP<const SymEngine::Pow>& pow_expr, size_t depth) {
    auto args = pow_expr->get_args();
    if (args.size() != 2 || !SymEngine::is_a<SymEngine::Integer>(*args[1])) {
        return Interval::failure();
    }

    long long exp_val = 0;
    try {
        exp_val = SymEngine::rcp_static_cast<const SymEngine::Integer>(args[1])->as_int();
    } catch (const SymEngine::SymEngineException&) {
        return Interval::failure();
    }

    if (exp_val < 0) {
        return Interval::failure();
    }
    if (exp_val == 0) {
        return Interval::exact(symbolic::one());
    }

    auto base_iv = visit(args[0], depth + 1);
    if (!base_iv.has_lower() || !base_iv.has_upper()) {
        return Interval::failure();
    }

    auto exp_expr = symbolic::integer(exp_val);
    auto lb_pow = symbolic::pow(base_iv.lower, exp_expr);
    auto ub_pow = symbolic::pow(base_iv.upper, exp_expr);

    // Odd powers are monotonic
    if (exp_val % 2 != 0) {
        return {lb_pow, ub_pow};
    }

    // Even powers: need sign analysis
    auto zero = symbolic::zero();
    bool interval_nonneg = symbolic::is_true(symbolic::Ge(base_iv.lower, zero));
    bool interval_nonpos = symbolic::is_true(symbolic::Le(base_iv.upper, zero));
    bool crosses_zero = symbolic::is_true(symbolic::Le(base_iv.lower, zero)) &&
                        symbolic::is_true(symbolic::Ge(base_iv.upper, zero));

    if (crosses_zero) {
        // Min is 0, max is the larger of the two endpoint powers
        return {zero, symbolic::max(lb_pow, ub_pow)};
    }
    if (interval_nonneg) {
        // Monotonically increasing
        return {lb_pow, ub_pow};
    }
    if (interval_nonpos) {
        // Monotonically decreasing (for even power on negatives)
        return {ub_pow, lb_pow};
    }

    return Interval::failure();
}

// ============================================================================
// Mul — vertex enumeration of 2^n bound combinations
// ============================================================================

Interval BoundAnalysis::visit_mul(const SymEngine::RCP<const SymEngine::Mul>& mul_expr, size_t depth) {
    const auto& args = mul_expr->get_args();
    size_t n = args.size();

    // Collect intervals for all factors
    std::vector<Interval> factor_ivs;
    factor_ivs.reserve(n);
    bool all_complete = true;

    for (const auto& arg : args) {
        auto iv = visit(arg, depth + 1);
        if (!iv.has_lower() && !iv.has_upper()) {
            return Interval::failure();
        }
        if (!iv.has_lower() || !iv.has_upper()) {
            all_complete = false;
        }
        factor_ivs.push_back(iv);
    }

    // Non-negative fast path: if all factors have non-negative lower bounds,
    // lb = product of lower bounds, ub = product of upper bounds.
    // This avoids symbolic min/max expressions and works with incomplete intervals.
    bool all_nonneg = true;
    for (const auto& iv : factor_ivs) {
        if (!iv.has_lower() || !symbolic::is_true(symbolic::Ge(iv.lower, symbolic::zero()))) {
            all_nonneg = false;
            break;
        }
    }
    if (all_nonneg) {
        Expression lb_product = symbolic::one();
        Expression ub_product = symbolic::one();
        bool ub_valid = true;
        for (const auto& iv : factor_ivs) {
            lb_product = symbolic::mul(lb_product, iv.lower);
            if (iv.has_upper()) {
                ub_product = symbolic::mul(ub_product, iv.upper);
            } else {
                ub_valid = false;
            }
        }
        return {lb_product, ub_valid ? ub_product : SymEngine::null};
    }

    if (!all_complete) {
        return Interval::failure();
    }

    // Enumerate all 2^n vertex combinations
    Expression min_product = SymEngine::null;
    Expression max_product = SymEngine::null;
    const size_t total_combinations = 1ULL << n;

    for (size_t mask = 0; mask < total_combinations; ++mask) {
        Expression product = symbolic::integer(1);
        for (size_t i = 0; i < n; ++i) {
            Expression val = (mask & (1ULL << i)) ? factor_ivs[i].upper : factor_ivs[i].lower;
            product = symbolic::mul(product, val);
        }
        if (min_product.is_null()) {
            min_product = product;
            max_product = product;
        } else {
            min_product = symbolic::min(min_product, product);
            max_product = symbolic::max(max_product, product);
        }
    }

    return {min_product, max_product};
}

// ============================================================================
// Add — polynomial normalization + sign-aware affine bounding
// ============================================================================

// True if `expr` contains any FunctionSymbol (idiv, imod, zext_i64, trunc_i32).
// Such terms are opaque to the polynomial/affine machinery.
static bool contains_function_symbol(const SymEngine::RCP<const SymEngine::Basic>& expr) {
    if (SymEngine::is_a<SymEngine::FunctionSymbol>(*expr)) {
        return true;
    }
    for (const auto& arg : expr->get_args()) {
        if (contains_function_symbol(arg)) {
            return true;
        }
    }
    return false;
}

Interval BoundAnalysis::visit_add(const SymEngine::RCP<const SymEngine::Add>& add_expr, size_t depth) {
    const auto& args = add_expr->get_args();

    // Min/Max distribution (translation invariance): a variable appearing both
    // inside a `min`/`max` and additively outside must cancel, e.g.
    //   min(N, k + i) - i  ==  min(N - i, k).
    // Per-term interval bounding decorrelates the two `i` occurrences (it maxes
    // the min-arg with i's upper and mins the outside `-i` with i's lower). Push
    // the remaining addends into the extremum's args so the cancellation happens
    // structurally, then bound the rewrite. Handle exactly one top-level Min/Max
    // addend, possibly scaled by a constant (a subtracted `min` appears as
    // `(-1)*min(...)`, and negation flips min<->max); fall through if it doesn't
    // tighten. This is the shape of tile-coverage boundary guards
    // (`i + idiv(c,B) - min(N, k+i, ...)`).
    {
        SymEngine::RCP<const SymEngine::Basic> extremum;
        bool is_min = false;
        long long coeff = 1;
        size_t extremum_count = 0;
        Expression rest = symbolic::zero();
        auto classify = [](const SymEngine::RCP<const SymEngine::Basic>& a,
                           SymEngine::RCP<const SymEngine::Basic>& ext,
                           bool& ext_is_min,
                           long long& ext_coeff) {
            if (SymEngine::is_a<SymEngine::Min>(*a)) {
                ext = a;
                ext_is_min = true;
                ext_coeff = 1;
                return true;
            }
            if (SymEngine::is_a<SymEngine::Max>(*a)) {
                ext = a;
                ext_is_min = false;
                ext_coeff = 1;
                return true;
            }
            if (SymEngine::is_a<SymEngine::Mul>(*a)) {
                auto mul = SymEngine::rcp_static_cast<const SymEngine::Mul>(a);
                const auto& dict = mul->get_dict();
                if (dict.size() == 1 && SymEngine::is_a<SymEngine::Integer>(*mul->get_coef()) &&
                    SymEngine::eq(*dict.begin()->second, *SymEngine::one)) {
                    const auto& base = dict.begin()->first;
                    if (SymEngine::is_a<SymEngine::Min>(*base) || SymEngine::is_a<SymEngine::Max>(*base)) {
                        auto c = SymEngine::rcp_static_cast<const SymEngine::Integer>(mul->get_coef());
                        if (!SymEngine::mp_fits_slong_p(c->as_integer_class())) {
                            return false;
                        }
                        ext = base;
                        ext_is_min = SymEngine::is_a<SymEngine::Min>(*base);
                        ext_coeff = c->as_int();
                        return true;
                    }
                }
            }
            return false;
        };
        for (const auto& a : args) {
            SymEngine::RCP<const SymEngine::Basic> ext;
            bool ext_is_min = false;
            long long ext_coeff = 1;
            if (classify(a, ext, ext_is_min, ext_coeff)) {
                extremum = ext;
                is_min = ext_is_min;
                coeff = ext_coeff;
                ++extremum_count;
            } else {
                rest = symbolic::add(rest, a);
            }
        }
        if (extremum_count == 1 && coeff != 0 && !symbolic::eq(rest, symbolic::zero())) {
            // Negative scaling flips min<->max (translation-and-scaling invariance).
            bool result_is_min = (coeff > 0) ? is_min : !is_min;
            auto coeff_expr = symbolic::integer(coeff);
            Expression distributed = SymEngine::null;
            for (const auto& m : extremum->get_args()) {
                auto shifted = symbolic::add(symbolic::mul(coeff_expr, m), rest);
                distributed = distributed.is_null() ? shifted
                                                    : (result_is_min ? symbolic::min(distributed, shifted)
                                                                     : symbolic::max(distributed, shifted));
            }
            if (!distributed.is_null()) {
                auto iv = visit(distributed, depth + 1);
                if (iv.has_lower() || iv.has_upper()) {
                    return iv;
                }
            }
        }
    }

    // Separable opaque atoms: split the sum into an affine-in-loop-vars part and
    // an opaque part (containing idiv/imod/... function symbols) over *disjoint*
    // variables, bound each independently, and add the intervals. A single
    // polynomial over both would treat the opaque term's inner variable (e.g. the
    // cooperative index in `idiv(coop, 64)`) as a generator, degenerate to degree
    // 0, and fall back to per-term bounding that drops coupled-constraint
    // tightening on the affine part. Disjoint variable sets make the interval
    // sum exact; sound regardless (an over-approximation otherwise).
    {
        Expression affine_sum = symbolic::zero();
        Expression opaque_sum = symbolic::zero();
        bool has_affine = false;
        bool has_opaque = false;
        SymbolSet affine_syms;
        SymbolSet opaque_syms;
        for (const auto& a : args) {
            if (contains_function_symbol(a)) {
                opaque_sum = symbolic::add(opaque_sum, a);
                has_opaque = true;
                for (const auto& s : atoms(a)) {
                    opaque_syms.insert(s);
                }
            } else {
                affine_sum = symbolic::add(affine_sum, a);
                has_affine = true;
                for (const auto& s : atoms(a)) {
                    affine_syms.insert(s);
                }
            }
        }
        if (has_affine && has_opaque) {
            bool disjoint = true;
            for (const auto& s : opaque_syms) {
                if (affine_syms.find(s) != affine_syms.end()) {
                    disjoint = false;
                    break;
                }
            }
            if (disjoint) {
                auto iv_a = visit(affine_sum, depth + 1);
                auto iv_o = visit(opaque_sum, depth + 1);
                Expression lb = (iv_a.has_lower() && iv_o.has_lower()) ? symbolic::add(iv_a.lower, iv_o.lower)
                                                                       : Expression(SymEngine::null);
                Expression ub = (iv_a.has_upper() && iv_o.has_upper()) ? symbolic::add(iv_a.upper, iv_o.upper)
                                                                       : Expression(SymEngine::null);
                if (!lb.is_null() || !ub.is_null()) {
                    return {lb, ub};
                }
            }
        }
    }

    Expression expr = add_expr;

    // Collect generators: non-parameter symbols with a map (loop induction variables).
    // This groups correlated addends (e.g., -2*x + T*x → (T-2)*x) while keeping
    // constant parameters like TSTEPS in the coefficients where they belong.
    SymbolVec gens;
    for (auto& sym : atoms(expr)) {
        if (parameters_.find(sym) != parameters_.end()) {
            continue;
        }
        auto it = assumptions_.find(sym);
        if (it == assumptions_.end()) {
            return Interval::failure();
        }
        // Only include symbols with a map (loop variables).
        // Constant symbols without maps (like TSTEPS) stay in coefficients.
        if (it->second.map().is_null()) {
            continue;
        }
        gens.push_back(sym);
    }

    if (!gens.empty() && gens.size() <= MAX_GENERATORS) {
        auto poly = polynomial(expr, gens);
        if (!poly.is_null()) {
            // Try affine fast-path: if all terms are degree <= 1,
            // use sign-aware monotonicity substitution.
            auto coeffs = affine_coefficients(poly);
            if (!coeffs.empty()) {
                auto result = visit_add_affine(coeffs, gens, depth);

                // Tighten via coupled-constraint projection: per-symbol
                // bounding (inside `visit_add_affine`) sums independent
                // per-generator bounds and so loses the coupling expressed
                // by registered constraints like `x + kx <= N - 1`. The
                // helper looks for a non-negative integer combination of
                // constraints whose generator coefficients match the sum's,
                // yielding a tighter bound on the whole expression.
                if (gens.size() >= 2 && project_constraints_) {
                    auto coupled = visit_add_coupled_constraints(coeffs, gens, depth);
                    if (coupled.has_upper()) {
                        result.upper = result.has_upper() ? symbolic::min(result.upper, coupled.upper) : coupled.upper;
                    }
                    if (coupled.has_lower()) {
                        result.lower = result.has_lower() ? symbolic::max(result.lower, coupled.lower) : coupled.lower;
                    }
                }

                if (result.has_lower() || result.has_upper()) {
                    return result;
                }
            }

            // General polynomial: bound each monomial term independently
            auto result = visit_add_polynomial(poly, gens, depth);
            if (result.has_lower() || result.has_upper()) {
                return result;
            }
            // Fall through to arg-wise if polynomial bounding failed
        }
    }

    // Fallback: arg-wise bounding (sound for independent addends)
    return visit_add_argwise(args, depth);
}

// ============================================================================
// Max / Min
// ============================================================================

Interval BoundAnalysis::visit_max(const Expression& expr, size_t depth) {
    auto args = SymEngine::rcp_dynamic_cast<const SymEngine::Max>(expr)->get_args();

    Expression lb = SymEngine::null;
    Expression ub = SymEngine::null;

    for (const auto& arg : args) {
        auto iv = visit(arg, depth + 1);
        if (!iv.has_lower() || !iv.has_upper()) {
            return Interval::failure();
        }

        // Lower bound of max(a,b,...) = max(lb_a, lb_b, ...)
        lb = lb.is_null() ? iv.lower : symbolic::max(lb, iv.lower);

        // Upper bound of max(a,b,...) = max(ub_a, ub_b, ...)
        ub = ub.is_null() ? iv.upper : symbolic::max(ub, iv.upper);
    }

    return {lb, ub};
}

Interval BoundAnalysis::visit_min(const Expression& expr, size_t depth) {
    auto args = SymEngine::rcp_dynamic_cast<const SymEngine::Min>(expr)->get_args();

    Expression lb = SymEngine::null;
    Expression ub = SymEngine::null;

    for (const auto& arg : args) {
        auto iv = visit(arg, depth + 1);
        if (!iv.has_lower() || !iv.has_upper()) {
            return Interval::failure();
        }

        // Lower bound of min(a,b,...) = min(lb_a, lb_b, ...)
        lb = lb.is_null() ? iv.lower : symbolic::min(lb, iv.lower);

        // Upper bound of min(a,b,...) = min(ub_a, ub_b, ...)
        ub = ub.is_null() ? iv.upper : symbolic::min(ub, iv.upper);
    }

    return {lb, ub};
}

// ============================================================================
// Add helpers
// ============================================================================

Interval BoundAnalysis::visit_add_affine(const AffineCoeffs& coeffs, const SymbolVec& gens, size_t depth) {
    Expression lb_sum = SymEngine::null;
    Expression ub_sum = SymEngine::null;
    auto constant_sym = symbolic::symbol("__daisy_constant__");
    bool lb_valid = true;
    bool ub_valid = true;

    for (auto& [sym, coeff] : coeffs) {
        // Handle constant term
        if (symbolic::eq(sym, constant_sym)) {
            auto coeff_iv = visit(coeff, depth + 1);
            if (coeff_iv.has_lower() && lb_valid) {
                lb_sum = lb_sum.is_null() ? coeff_iv.lower : symbolic::add(lb_sum, coeff_iv.lower);
            } else {
                lb_valid = false;
            }
            if (coeff_iv.has_upper() && ub_valid) {
                ub_sum = ub_sum.is_null() ? coeff_iv.upper : symbolic::add(ub_sum, coeff_iv.upper);
            } else {
                ub_valid = false;
            }
            continue;
        }

        // For term coeff * sym: use sign of coefficient to determine monotonicity
        auto sym_iv = visit(sym, depth + 1);
        auto coeff_iv = visit(coeff, depth + 1);

        // Determine sign of coefficient (only needs one bound direction)
        bool coeff_nonneg = coeff_iv.has_lower() && symbolic::is_true(symbolic::Ge(coeff_iv.lower, symbolic::zero()));
        bool coeff_nonpos = coeff_iv.has_upper() && symbolic::is_true(symbolic::Le(coeff_iv.upper, symbolic::zero()));

        Expression term_lb = SymEngine::null;
        Expression term_ub = SymEngine::null;

        if (coeff_nonneg) {
            // Monotonically increasing in sym: lb = coeff_lb * sym_lb, ub = coeff_ub * sym_ub
            if (coeff_iv.has_lower() && sym_iv.has_lower()) {
                term_lb = symbolic::mul(coeff_iv.lower, sym_iv.lower);
            }
            if (coeff_iv.has_upper() && sym_iv.has_upper()) {
                term_ub = symbolic::mul(coeff_iv.upper, sym_iv.upper);
            }
        } else if (coeff_nonpos) {
            // Monotonically decreasing in sym: lb = coeff_lb * sym_ub, ub = coeff_ub * sym_lb
            if (coeff_iv.has_lower() && sym_iv.has_upper()) {
                term_lb = symbolic::mul(coeff_iv.lower, sym_iv.upper);
            }
            if (coeff_iv.has_upper() && sym_iv.has_lower()) {
                term_ub = symbolic::mul(coeff_iv.upper, sym_iv.lower);
            }
        } else {
            // Unknown sign: need all 4 bounds for corner enumeration
            if (coeff_iv.has_lower() && coeff_iv.has_upper() && sym_iv.has_lower() && sym_iv.has_upper()) {
                auto a = symbolic::mul(coeff_iv.lower, sym_iv.lower);
                auto b = symbolic::mul(coeff_iv.lower, sym_iv.upper);
                auto c = symbolic::mul(coeff_iv.upper, sym_iv.lower);
                auto d = symbolic::mul(coeff_iv.upper, sym_iv.upper);
                term_lb = symbolic::min(symbolic::min(a, b), symbolic::min(c, d));
                term_ub = symbolic::max(symbolic::max(a, b), symbolic::max(c, d));
            }
        }

        if (!term_lb.is_null() && lb_valid) {
            lb_sum = lb_sum.is_null() ? term_lb : symbolic::add(lb_sum, term_lb);
        } else {
            lb_valid = false;
        }
        if (!term_ub.is_null() && ub_valid) {
            ub_sum = ub_sum.is_null() ? term_ub : symbolic::add(ub_sum, term_ub);
        } else {
            ub_valid = false;
        }
    }

    return {lb_valid ? lb_sum : SymEngine::null, ub_valid ? ub_sum : SymEngine::null};
}

Interval BoundAnalysis::visit_add_polynomial(const Polynomial& poly, const SymbolVec& gens, size_t depth) {
    auto& D = poly->get_poly().get_dict();
    Expression lb_sum = SymEngine::null;
    Expression ub_sum = SymEngine::null;
    bool lb_valid = true;
    bool ub_valid = true;

    for (auto& [exponents, coeff] : D) {
        // Reconstruct term: coeff * gen_0^e0 * gen_1^e1 * ...
        Expression term = coeff;
        for (size_t i = 0; i < exponents.size(); i++) {
            if (exponents[i] != 0) {
                term = symbolic::mul(term, symbolic::pow(gens[i], symbolic::integer(exponents[i])));
            }
        }
        auto term_iv = visit(term, depth + 1);
        if (term_iv.has_lower() && lb_valid) {
            lb_sum = lb_sum.is_null() ? term_iv.lower : symbolic::add(lb_sum, term_iv.lower);
        } else {
            lb_valid = false;
        }
        if (term_iv.has_upper() && ub_valid) {
            ub_sum = ub_sum.is_null() ? term_iv.upper : symbolic::add(ub_sum, term_iv.upper);
        } else {
            ub_valid = false;
        }
    }

    return {lb_valid ? lb_sum : SymEngine::null, ub_valid ? ub_sum : SymEngine::null};
}

Interval BoundAnalysis::visit_add_argwise(const SymEngine::vec_basic& args, size_t depth) {
    Expression lb_sum = SymEngine::null;
    Expression ub_sum = SymEngine::null;
    bool lb_valid = true;
    bool ub_valid = true;

    for (const auto& arg : args) {
        auto iv = visit(arg, depth + 1);
        if (iv.has_lower() && lb_valid) {
            lb_sum = lb_sum.is_null() ? iv.lower : symbolic::add(lb_sum, iv.lower);
        } else {
            lb_valid = false;
        }
        if (iv.has_upper() && ub_valid) {
            ub_sum = ub_sum.is_null() ? iv.upper : symbolic::add(ub_sum, iv.upper);
        } else {
            ub_valid = false;
        }
    }

    return {lb_valid ? lb_sum : SymEngine::null, ub_valid ? ub_sum : SymEngine::null};
}

// ============================================================================
// Coupled-constraint projection helper for affine sums
// ============================================================================

namespace {

// Extract the integer coefficient of `gen` from an `AffineCoeffs` map.
// Returns true on success. Non-integer coefficients are rejected (the
// helper deliberately stays in the integer regime).
bool integer_coeff(const AffineCoeffs& coeffs, const Symbol& gen, long long& out) {
    auto it = coeffs.find(gen);
    if (it == coeffs.end()) {
        out = 0;
        return true;
    }
    if (!SymEngine::is_a<SymEngine::Integer>(*it->second)) {
        return false;
    }
    out = SymEngine::rcp_static_cast<const SymEngine::Integer>(it->second)->as_int();
    return true;
}

// Convert a registered constraint expression into its affine decomposition
// over the given generator vector. Returns false if the constraint is not
// purely affine with integer generator coefficients (the helper only
// reasons in the integer regime).
//
// The constant-part expression is returned via `out_const` and may still
// contain parameters (constant assumption symbols, array dimensions, ...).
bool decompose_constraint(
    const Expression& constraint, const SymbolVec& gens, std::vector<long long>& out_g_coeffs, Expression& out_const
) {
    SymbolVec gens_copy = gens;
    auto poly = polynomial(constraint, gens_copy);
    if (poly.is_null()) {
        return false;
    }
    auto coeffs = affine_coefficients(poly);
    if (coeffs.empty()) {
        return false;
    }

    out_g_coeffs.assign(gens.size(), 0);
    out_const = symbolic::zero();

    auto constant_sym = symbolic::symbol("__daisy_constant__");
    for (const auto& [sym, coeff] : coeffs) {
        if (symbolic::eq(sym, constant_sym)) {
            out_const = coeff;
            continue;
        }
        if (!SymEngine::is_a<SymEngine::Integer>(*coeff)) {
            return false;
        }
        long long v = SymEngine::rcp_static_cast<const SymEngine::Integer>(coeff)->as_int();
        if (v == 0) {
            continue;
        }
        // Locate this symbol in `gens`.
        bool found = false;
        for (size_t i = 0; i < gens.size(); ++i) {
            if (symbolic::eq(gens[i], sym)) {
                out_g_coeffs[i] = v;
                found = true;
                break;
            }
        }
        if (!found) {
            // Constraint mentions a generator outside the target sum's
            // generator set. We can't cancel that contribution, so this
            // constraint cannot participate.
            return false;
        }
    }
    return true;
}

} // namespace

Interval BoundAnalysis::visit_add_coupled_constraints(const AffineCoeffs& coeffs, const SymbolVec& gens, size_t depth) {
    if (gens.empty()) {
        return Interval::failure();
    }

    auto constant_sym = symbolic::symbol("__daisy_constant__");

    // Materialize the sum's generator coefficients and constant part.
    std::vector<long long> sum_g(gens.size(), 0);
    Expression sum_const = symbolic::zero();
    for (size_t i = 0; i < gens.size(); ++i) {
        long long c = 0;
        if (!integer_coeff(coeffs, gens[i], c)) {
            return Interval::failure();
        }
        sum_g[i] = c;
    }
    {
        auto it = coeffs.find(constant_sym);
        if (it != coeffs.end()) {
            sum_const = it->second;
        }
    }

    // Collect candidate constraints from every generator's assumption,
    // deduplicating by SymEngine equality.
    struct Candidate {
        Expression expr;
        std::vector<long long> g_coeffs;
        Expression const_part;
    };
    std::vector<Candidate> cands;
    ExpressionSet seen;
    for (const auto& g : gens) {
        auto a_it = assumptions_.find(g);
        if (a_it == assumptions_.end()) {
            continue;
        }
        for (const auto& c : a_it->second.constraints()) {
            if (!seen.insert(c).second) {
                continue;
            }
            Candidate cand;
            cand.expr = c;
            if (!decompose_constraint(c, gens, cand.g_coeffs, cand.const_part)) {
                continue;
            }
            cands.push_back(std::move(cand));
        }
    }
    if (cands.empty()) {
        return Interval::failure();
    }

    // Greedy peel in one direction, with partial-peel fallback. `direction
    // = +1` projects toward an upper bound (each constraint `c <= 0` is
    // scaled by a non-negative lambda); `direction = -1` projects toward a
    // lower bound (using `-c >= 0`, scaled by non-negative mu). The same
    // loop computes both directions by negating the residual sign.
    //
    // After the loop, ANY leftover residual is bounded per-symbol and added
    // back: `expr <= K_now + sum(residual_now[i] * gens[i])` (for
    // direction=+1). This recovers the partial benefit even when the sum
    // has free terms (`c` in im2col) that no registered constraint mentions.
    // If residual fully cancels, the per-symbol fallback contributes 0 and
    // the returned bound is just `K_now`.
    //
    // Returns an expression `E` such that `direction * expr <= E`. For
    // direction=+1 the caller uses `E.upper` as `expr`'s upper bound; for
    // direction=-1 it negates `E` and uses `(-E).lower` as `expr`'s lower
    // bound.
    auto try_direction = [&](int direction) -> Expression {
        std::vector<long long> residual = sum_g;
        for (auto& v : residual) {
            v *= direction;
        }
        Expression accumulated_const = sum_const;
        if (direction < 0) {
            accumulated_const = symbolic::mul(symbolic::integer(-1), accumulated_const);
        }

        for (int iter = 0; iter < 32; ++iter) {
            // Walk all generators; apply the first (generator, constraint)
            // pair that makes non-overshooting progress. This is critical
            // when the sum mixes constraint-capable terms (`hout`, `kh`)
            // with free terms (`c`) - picking the first non-zero residual
            // would otherwise bail immediately on the free term.
            bool advanced = false;
            for (size_t pick = 0; pick < gens.size() && !advanced; ++pick) {
                if (residual[pick] == 0) {
                    continue;
                }
                long long need = residual[pick];
                for (const auto& c : cands) {
                    long long cc = c.g_coeffs[pick];
                    if (cc == 0) {
                        continue;
                    }
                    if (need % cc != 0) {
                        continue;
                    }
                    long long lambda = need / cc;
                    if (lambda <= 0) {
                        continue;
                    }

                    // Tentatively subtract `lambda * c` from the residual.
                    std::vector<long long> r_new = residual;
                    bool overshoot = false;
                    for (size_t i = 0; i < gens.size(); ++i) {
                        long long sub = lambda * c.g_coeffs[i];
                        long long old_val = r_new[i];
                        long long new_val = old_val - sub;
                        // Don't allow a coefficient to grow in absolute value:
                        // greedy must always move toward zero.
                        if (old_val == 0) {
                            if (new_val != 0) {
                                overshoot = true;
                                break;
                            }
                        } else {
                            long long abs_old = old_val < 0 ? -old_val : old_val;
                            long long abs_new = new_val < 0 ? -new_val : new_val;
                            if (abs_new > abs_old) {
                                overshoot = true;
                                break;
                            }
                        }
                        r_new[i] = new_val;
                    }
                    if (overshoot) {
                        continue;
                    }

                    residual = std::move(r_new);
                    accumulated_const =
                        symbolic::sub(accumulated_const, symbolic::mul(symbolic::integer(lambda), c.const_part));
                    advanced = true;
                    break;
                }
            }
            if (!advanced) {
                break;
            }
        }

        // Build the partial bound: `K + sum(residual[i] * gens[i])`. For
        // each leftover term, substitute the generator with its per-symbol
        // upper/lower bound (sign of `residual[i]` picks which). Using
        // `visit_symbol` (NOT `visit`) avoids re-entering `visit_add` and
        // therefore this helper, keeping the recursion bounded.
        Expression bound = accumulated_const;
        for (size_t i = 0; i < gens.size(); ++i) {
            if (residual[i] == 0) {
                continue;
            }
            auto sym_iv = visit(gens[i], depth + 1);
            Expression chosen;
            if (residual[i] > 0) {
                if (!sym_iv.has_upper()) {
                    return Expression(SymEngine::null);
                }
                chosen = sym_iv.upper;
            } else {
                if (!sym_iv.has_lower()) {
                    return Expression(SymEngine::null);
                }
                chosen = sym_iv.lower;
            }
            bound = symbolic::add(bound, symbolic::mul(symbolic::integer(residual[i]), chosen));
        }
        return bound;
    };

    Expression upper_k = try_direction(+1);
    Expression lower_k = try_direction(-1);

    Expression ub = SymEngine::null;
    if (!upper_k.is_null()) {
        // `K` may still mention parameters - resolve via the regular flow.
        auto k_iv = visit(symbolic::expand(upper_k), depth + 1);
        if (k_iv.has_upper()) {
            ub = k_iv.upper;
        }
    }
    Expression lb = SymEngine::null;
    if (!lower_k.is_null()) {
        // For the lower bound: `-residual = expr - sum(mu_i * c_i)`, so
        // `expr = -K_lower + sum(mu_i * (-c_i)) >= -K_lower`. Negate.
        auto neg_k = symbolic::mul(symbolic::integer(-1), lower_k);
        auto k_iv = visit(symbolic::expand(neg_k), depth + 1);
        if (k_iv.has_lower()) {
            lb = k_iv.lower;
        }
    }

    return {lb, ub};
}

// ============================================================================
// Backward-compatible free functions
// ============================================================================

Expression minimum(const Expression expr, const SymbolSet& parameters, const Assumptions& assumptions, bool tight) {
    BoundWorkGuard guard;
    BoundAnalysis analysis(parameters, assumptions, tight);
    return analysis.lower_bound(expr);
}

Expression maximum(const Expression expr, const SymbolSet& parameters, const Assumptions& assumptions, bool tight) {
    BoundWorkGuard guard;
    BoundAnalysis analysis(parameters, assumptions, tight);
    return analysis.upper_bound(expr);
}

// ============================================================================
// Inequality proofs
// ============================================================================
//
// All `is_*` predicates are sound and incomplete: TRUE means proven; FALSE
// means unknown OR disproven. Implementation chain:
//   1. Direct boolean check on the predicate operator.
//   2. BoundAnalysis interval check on `(a - b)` against zero.
//   3. Min/Max descent: substitute one Min/Max subexpression with each of its
//      arguments (one at a time) and recurse, since
//          Max(a_1,...,a_n) >= a_i  and  Min(a_1,...,a_n) <= a_i.
//      Substituting Max with a smaller arg yields a LOWER bound on the
//      enclosing expression; substituting Min with any arg yields an UPPER
//      bound. Both are sound when the Min/Max appears in a monotone-
//      nondecreasing position (e.g. additive top-level), which is the case
//      for the affine subscript expressions this API targets.

namespace {

// Find the first Min subexpression (DFS). Returns null if none.
SymEngine::RCP<const SymEngine::Basic> find_first_min(const Expression& expr) {
    std::vector<SymEngine::RCP<const SymEngine::Basic>> worklist;
    worklist.push_back(expr);
    while (!worklist.empty()) {
        auto node = worklist.back();
        worklist.pop_back();
        if (SymEngine::is_a<SymEngine::Min>(*node)) {
            return node;
        }
        for (auto& a : node->get_args()) {
            worklist.push_back(a);
        }
    }
    return SymEngine::null;
}

// Find the first Max subexpression (DFS). Returns null if none.
SymEngine::RCP<const SymEngine::Basic> find_first_max(const Expression& expr) {
    std::vector<SymEngine::RCP<const SymEngine::Basic>> worklist;
    worklist.push_back(expr);
    while (!worklist.empty()) {
        auto node = worklist.back();
        worklist.pop_back();
        if (SymEngine::is_a<SymEngine::Max>(*node)) {
            return node;
        }
        for (auto& a : node->get_args()) {
            worklist.push_back(a);
        }
    }
    return SymEngine::null;
}

/// @brief The sign of the coefficient with which @p max_node occurs in @p diff: +1 or -1 if @p diff is the Max itself
/// or has it as a direct addend with a constant coefficient, 0 otherwise (unknown monotonicity).
int max_coefficient_sign(const Expression& diff, const SymEngine::RCP<const SymEngine::Basic>& max_node) {
    auto sign_of = [&](const SymEngine::RCP<const SymEngine::Basic>& term) {
        if (term.get() == max_node.get() || symbolic::eq(term, max_node)) {
            return 1;
        }
        if (!SymEngine::is_a<SymEngine::Mul>(*term)) {
            return 0;
        }
        auto& mul = static_cast<const SymEngine::Mul&>(*term);
        auto& factors = mul.get_dict();
        if (factors.size() != 1 || !symbolic::eq(factors.begin()->first, max_node) ||
            !symbolic::eq(factors.begin()->second, symbolic::one())) {
            return 0;
        }
        auto& coefficient = *mul.get_coef();
        return coefficient.is_positive() ? 1 : coefficient.is_negative() ? -1 : 0;
    };
    if (!SymEngine::is_a<SymEngine::Add>(*diff)) {
        return sign_of(diff);
    }
    for (const auto& term : diff->get_args()) {
        if (int sign = sign_of(term)) {
            return sign;
        }
    }
    return 0;
}

constexpr int kProofDepthLimit = 4;

const SymbolSet kNoParameters;

// Sub-goal results within one top-level proof: INT_MAX = proven, otherwise the largest depth that failed.
using ProofMemo = std::unordered_map<Expression, int, SymEngine::RCPBasicHash, SymEngine::RCPBasicKeyEq>;

// One top-level proof shares its BoundAnalysis instances so sub-proofs reuse cached intervals.
struct ProofCtx {
    const SymbolSet& parameters;
    const Assumptions& assumptions;
    bool tight;
    BoundAnalysis& ba; // built with `parameters`
    BoundAnalysis* ba_no_params; // built with empty parameters; null iff `parameters` is empty
    ProofMemo& memo;
    ProofMemo* memo_no_params;
};

// Forward decl: shared core that proves `diff >= 0` (when strict=false)
// or `diff > 0` (when strict=true).
bool prove_ge_zero(const Expression& diff, const ProofCtx& ctx, bool strict, int depth);

/// @brief Proves `diff >= 0` (`> 0` if @p strict) by substituting the first Max subexpression with each of its args.
///
/// With a positive coefficient, substituting any arg yields a lower bound on @p diff, so one proven branch suffices;
/// with a negative coefficient (`-max(a, b) = min(-a, -b)`) every branch must be proven. A Max that is neither
/// @p diff itself nor a direct addend with a constant coefficient is not descended.
bool descend_max(const Expression& diff, const ProofCtx& ctx, bool strict, int depth) {
    auto max_node = find_first_max(diff);
    if (max_node.is_null()) {
        return false;
    }
    int sign = max_coefficient_sign(diff, max_node);
    if (sign == 0) {
        return false;
    }
    auto max_op = SymEngine::rcp_static_cast<const SymEngine::Max>(max_node);
    for (auto& arg : max_op->get_args()) {
        Expression replaced = symbolic::simplify(symbolic::expand(symbolic::subs(diff, max_node, arg)));
        bool proven = prove_ge_zero(replaced, ctx, strict, depth - 1);
        if (sign > 0 && proven) {
            return true;
        }
        if (sign < 0 && !proven) {
            return false;
        }
    }
    return sign < 0;
}

// AND-style Min descent: when proving `e >= 0` (or `> 0`) and `e` contains a
// `Min` subexpression in monotone-nondecreasing position, the equality
// `f(min(a, b)) = min(f(a), f(b))` (for f nondecreasing) lets us replace Min
// with each arg in turn and require ALL substitutions to be provable.
//
// Conservative monotonicity check: the original `e` must be either the Min
// itself, or an Add containing the Min as a direct addend (so the implicit
// coefficient is +1). Anything else is rejected to avoid unsound descent
// through negations or non-positive multipliers.
bool descend_min_and(const Expression& e, const ProofCtx& ctx, bool strict, int depth) {
    auto min_node = find_first_min(e);
    if (min_node.is_null()) {
        return false;
    }

    // Monotonicity check: Min must appear at top level or as a direct addend.
    bool ok = false;
    if (e.get() == min_node.get()) {
        ok = true;
    } else if (SymEngine::is_a<SymEngine::Add>(*e)) {
        for (const auto& term : e->get_args()) {
            if (term.get() == min_node.get() || symbolic::eq(term, min_node)) {
                ok = true;
                break;
            }
        }
    }
    if (!ok) {
        return false;
    }

    auto min_op = SymEngine::rcp_static_cast<const SymEngine::Min>(min_node);
    for (auto& arg : min_op->get_args()) {
        Expression replaced = symbolic::simplify(symbolic::expand(symbolic::subs(e, min_node, arg)));
        if (!prove_ge_zero(replaced, ctx, strict, depth - 1)) {
            return false;
        }
    }
    return true;
}

// OR-style descent for a `k*min(...)` addend with k < 0: `k*min(a_1..a_n) >= k*a_i` for every i,
// so substituting any single argument yields a sound lower bound.
bool descend_neg_min(const Expression& e, const ProofCtx& ctx, bool strict, int depth) {
    SymEngine::vec_basic terms;
    if (SymEngine::is_a<SymEngine::Add>(*e)) {
        terms = e->get_args();
    } else {
        terms.push_back(e);
    }
    for (size_t t = 0; t < terms.size(); ++t) {
        if (!SymEngine::is_a<SymEngine::Mul>(*terms[t])) {
            continue;
        }
        auto mul = SymEngine::rcp_static_cast<const SymEngine::Mul>(terms[t]);
        if (mul->get_dict().size() != 1 || !mul->get_coef()->is_negative()) {
            continue;
        }
        const auto& [base, exp] = *mul->get_dict().begin();
        if (!SymEngine::is_a<SymEngine::Min>(*base) || !symbolic::eq(exp, symbolic::one())) {
            continue;
        }
        Expression rest = symbolic::zero();
        for (size_t o = 0; o < terms.size(); ++o) {
            if (o != t) {
                rest = symbolic::add(rest, terms[o]);
            }
        }
        for (const auto& arg : base->get_args()) {
            auto replaced = symbolic::expand(symbolic::add(rest, symbolic::mul(mul->get_coef(), arg)));
            if (prove_ge_zero(replaced, ctx, strict, depth - 1)) {
                return true;
            }
        }
    }
    return false;
}

// Substitute a symbol with its SYMBOLIC bound to recover coupling that
// per-symbol interval bounding loses. For proving `e >= 0`, a symbol `s` that
// appears affinely in `e` with a constant integer coefficient `c` is monotone in
// `s`, so the extreme of `e` over `s`'s range is at one endpoint:
//   c < 0: `e` decreases in `s` -> substitute `s -> tight_upper_bound(s)`.
//   c > 0: `e` increases in `s` -> substitute `s -> tight_lower_bound(s)`.
// The substituted expression is a sound lower bound on `e`, and any subexpression
// shared between `s`'s bound and the rest of `e` (e.g. a compound tile base
// appearing in both `s`'s bound and a constraint) now cancels syntactically,
// which interval bounding cannot do when the base is a non-polynomial function of
// another generator (Stream-K's `64*imod(idiv(t,16),16)`).
//
// `only_reducing` restricts to substitutions that strictly shrink the atom set
// (i.e. actually cancel a coupled symbol). Those are cheap and often decisive,
// so `prove_ge_zero` runs a reducing-only pass *before* the interval descent to
// keep the shared work budget from being drained on the coupled goal before the
// cancellation shortcut is ever reached.
bool descend_symbol_bounds(const Expression& diff, const ProofCtx& ctx, bool strict, int depth, bool only_reducing) {
    const SymbolSet& parameters = ctx.parameters;
    const Assumptions& assumptions = ctx.assumptions;
    auto e = symbolic::expand(diff);
    auto zero = symbolic::zero();
    auto one = symbolic::integer(1);
    auto two = symbolic::integer(2);
    const size_t base_atoms = symbolic::atoms(e).size();

    // Collect every valid single-symbol bound substitution, then try the ones
    // that cancel the most terms first (fewest atoms remaining). Substituting a
    // symbol by its symbolic bound can cancel a coupled term -- e.g. `i + j20`
    // with `j20 >= 64 - i + i_tile0` collapses to `64 + i_tile0`, dropping `i`
    // -- turning an unprovable coupled goal into a trivially-bounded one.
    std::vector<Expression> candidates;
    for (auto& s : symbolic::atoms(e)) {
        if (parameters.find(s) != parameters.end()) {
            continue;
        }
        auto it = assumptions.find(s);
        if (it == assumptions.end()) {
            continue;
        }

        // Linear coefficient of `s` via second-difference test (constant iff linear).
        auto c0 = symbolic::subs(e, s, zero);
        auto c1 = symbolic::subs(e, s, one);
        auto c2 = symbolic::subs(e, s, two);
        auto d1 = symbolic::simplify(symbolic::expand(symbolic::sub(c1, c0)));
        auto d2 = symbolic::simplify(symbolic::expand(symbolic::sub(c2, c1)));
        if (!SymEngine::eq(*symbolic::simplify(symbolic::sub(d1, d2)), *zero)) {
            continue;
        }
        if (!SymEngine::is_a<SymEngine::Integer>(*d1)) {
            continue;
        }
        auto coeff = SymEngine::rcp_static_cast<const SymEngine::Integer>(d1);
        if (coeff->is_zero()) {
            continue;
        }

        Expression bound = coeff->is_negative() ? it->second.tight_upper_bound() : it->second.tight_lower_bound();
        // Only worthwhile for a compound symbolic bound; numeric bounds are
        // already handled by the interval path, and a self-referential bound
        // would loop.
        if (bound.is_null() || SymEngine::is_a<SymEngine::Integer>(*bound)) {
            continue;
        }
        if (symbolic::atoms(bound).count(s)) {
            continue;
        }

        Expression replaced = symbolic::simplify(symbolic::expand(symbolic::subs(e, s, bound)));
        if (only_reducing && symbolic::atoms(replaced).size() >= base_atoms) {
            continue;
        }
        candidates.push_back(replaced);
    }

    std::stable_sort(candidates.begin(), candidates.end(), [](const Expression& a, const Expression& b) {
        return symbolic::atoms(a).size() < symbolic::atoms(b).size();
    });

    for (auto& replaced : candidates) {
        if (prove_ge_zero(replaced, ctx, strict, depth - 1)) {
            return true;
        }
    }
    return false;
}

bool prove_ge_zero_uncached(const Expression& e, const ProofCtx& ctx, bool strict, int depth);

// Descents commute (max/min/idiv/symbol substitutions), so identical sub-goals recur along many paths.
bool prove_ge_zero(const Expression& diff, const ProofCtx& ctx, bool strict, int depth) {
    auto e = symbolic::expand(diff);
    auto it = ctx.memo.find(e);
    if (it != ctx.memo.end() && (it->second == std::numeric_limits<int>::max() || it->second >= depth)) {
        return it->second == std::numeric_limits<int>::max();
    }
    bool result = prove_ge_zero_uncached(e, ctx, strict, depth);
    int& slot = ctx.memo[e];
    slot = result ? std::numeric_limits<int>::max() : std::max(slot, depth);
    return result;
}

bool prove_ge_zero_uncached(const Expression& e, const ProofCtx& ctx, bool strict, int depth) {
    BoundWorkGuard guard;

    // Constant integer fast path.
    if (SymEngine::is_a<SymEngine::Integer>(*e)) {
        auto i = SymEngine::rcp_static_cast<const SymEngine::Integer>(e);
        return strict ? i->is_positive() : !i->is_negative();
    }

    // Direct decidable check.
    if (strict) {
        if (symbolic::is_true(symbolic::Gt(e, symbolic::zero()))) {
            return true;
        }
    } else {
        if (symbolic::is_true(symbolic::Ge(e, symbolic::zero()))) {
            return true;
        }
    }

    // Cheap coupling shortcut before the interval descent: a symbolic-bound
    // substitution that strictly cancels a coupled symbol (e.g. `i + j20` with
    // `j20 >= 64 - i + i_tile0` collapsing to `64 + i_tile0`) is both decisive
    // and inexpensive. Running it here keeps the shared work budget from being
    // exhausted by `try_lb`'s min/max fan-out on the coupled goal before the
    // cancellation is ever tried.
    if (depth > 0 && descend_symbol_bounds(e, ctx, strict, depth, /*only_reducing=*/true)) {
        return true;
    }

    // Interval check via BoundAnalysis with the supplied parameter set.
    auto try_lb = [&](const ProofCtx& params) -> bool {
        auto lb = params.ba.lower_bound(e);
        if (lb.is_null() || SymEngine::is_a<SymEngine::Infty>(*lb)) {
            return false;
        }
        // Simplify the computed bound: BoundAnalysis can return shapes like
        // `N - (N - 1)` that don't reduce inside `is_true(Ge(...))`.
        auto lb_s = symbolic::simplify(symbolic::expand(lb));
        if (SymEngine::is_a<SymEngine::Integer>(*lb_s)) {
            auto i = SymEngine::rcp_static_cast<const SymEngine::Integer>(lb_s);
            if (strict ? i->is_positive() : !i->is_negative()) {
                return true;
            }
        }
        if (strict) {
            if (symbolic::is_true(symbolic::Gt(lb_s, symbolic::zero()))) {
                return true;
            }
        } else {
            if (symbolic::is_true(symbolic::Ge(lb_s, symbolic::zero()))) {
                return true;
            }
        }
        // Max-descent on the computed lower bound: tight bounds frequently
        // take the shape `c + max(0, X)`. Substituting Max with one arg yields
        // a (sound) lower bound on `lb`, which transitively bounds `e`.
        if (depth > 0 && descend_max(lb_s, params, strict, depth - 1)) {
            return true;
        }
        // Min-descent (AND): `BoundAnalysis` may emit shapes like
        // `N + min(0, 1 - N)` whose value depends on the Min branches.
        // For each Min arg, substitute and require ALL branches to be
        // provable (sound when Min sits in monotone-nondecreasing position).
        if (depth > 0 && descend_min_and(lb_s, params, strict, depth - 1)) {
            return true;
        }
        return false;
    };
    // First with the caller's parameters (preserves chain-resolution shapes
    // like `upper(i) = N - 1` when N is a parameter).
    if (try_lb(ctx)) {
        return true;
    }
    // Fallback with empty parameters: lets BoundAnalysis substitute
    // assumption-derived bounds on parameters themselves (e.g. `N >= 1`).
    if (ctx.ba_no_params) {
        ProofCtx no_params{
            kNoParameters, ctx.assumptions, ctx.tight, *ctx.ba_no_params, nullptr, *ctx.memo_no_params, nullptr
        };
        if (try_lb(no_params)) {
            return true;
        }
    }

    if (depth <= 0) {
        return false;
    }

    // Max descent on the original expression.
    if (descend_max(e, ctx, strict, depth)) {
        return true;
    }

    // Min-AND descent on the original expression: `min(a,b) - c >= 0` iff
    // `a - c >= 0` AND `b - c >= 0`. The interval path handles most mins, but a
    // Stream-K store bound `min(N-1, min(3+_j1, 63+base)) - _j1 - d` needs the
    // branches split so the per-branch symbolic substitution below can fire.
    if (descend_min_and(e, ctx, strict, depth)) {
        return true;
    }

    if (descend_neg_min(e, ctx, strict, depth)) {
        return true;
    }

    // Symbolic-bound substitution: recover coupling lost by per-symbol interval
    // bounding (e.g. `_j1 - base` when `_j1 in [base, base+K]` and `base` is a
    // non-polynomial function of another generator).
    if (descend_symbol_bounds(e, ctx, strict, depth, /*only_reducing=*/false)) {
        return true;
    }

    return false;
}

bool prove_ge_zero_top(
    const Expression& expr,
    const SymbolSet& parameters,
    const Assumptions& assumptions,
    bool tight,
    bool strict,
    int64_t budget = DEFAULT_BOUND_BUDGET
) {
    // Cheap pass without coupled-constraint projection: most goals (`i >= 0`, `N >= 1`) follow from
    // per-symbol bound chains, while projection fans out exponentially over deep tile nests.
    for (bool project : {false, true}) {
        BoundAnalysis ba(parameters, assumptions, tight, budget, project);
        std::optional<BoundAnalysis> ba_no_params;
        if (!parameters.empty()) {
            ba_no_params.emplace(kNoParameters, assumptions, tight, budget, project);
        }
        ProofMemo memo;
        ProofMemo memo_no_params;
        ProofCtx ctx{
            parameters,
            assumptions,
            tight,
            ba,
            ba_no_params ? &*ba_no_params : nullptr,
            memo,
            ba_no_params ? &memo_no_params : nullptr
        };
        if (prove_ge_zero(expr, ctx, strict, project ? kProofDepthLimit : 0)) {
            return true;
        }
    }
    return false;
}

} // namespace

bool is_nonneg(const Expression& expr, const SymbolSet& parameters, const Assumptions& assumptions, bool tight) {
    return prove_ge_zero_top(expr, parameters, assumptions, tight, /*strict=*/false);
}

bool is_positive(const Expression& expr, const SymbolSet& parameters, const Assumptions& assumptions, bool tight) {
    return prove_ge_zero_top(expr, parameters, assumptions, tight, /*strict=*/true);
}

namespace {

bool memoized_proof(
    std::unordered_map<
        std::string,
        std::unordered_map<Expression, bool, SymEngine::RCPBasicHash, SymEngine::RCPBasicKeyEq>>& memo,
    const Expression& expr,
    const SymbolSet& parameters,
    const Assumptions& assums,
    bool strict
) {
    std::string key = strict ? "s" : "n";
    for (const auto& p : parameters) {
        key += '|';
        key += p->get_name();
    }
    auto& by_expr = memo[key];
    auto it = by_expr.find(expr);
    if (it != by_expr.end()) {
        return it->second;
    }
    // Exact for quasi-affine goals and cheap, unlike a failing bound proof which exhausts its budget.
    auto decided = decide_nonneg(expr, assums, strict);
    bool result =
        decided ? *decided
                : prove_ge_zero_top(expr, parameters, assums, /*tight=*/false, strict, DELINEARIZATION_PROOF_BUDGET);
    by_expr.emplace(expr, result);
    return result;
}

} // namespace

bool AssumptionsBounds::is_nonneg(const Expression& expr, const SymbolSet& parameters) {
    return memoized_proof(proof_memo_, expr, parameters, assums_, /*strict=*/false);
}

bool AssumptionsBounds::is_positive(const Expression& expr, const SymbolSet& parameters) {
    return memoized_proof(proof_memo_, expr, parameters, assums_, /*strict=*/true);
}

bool is_nonpos(const Expression& expr, const SymbolSet& parameters, const Assumptions& assumptions, bool tight) {
    // expr <= 0  iff  -expr >= 0
    return is_nonneg(symbolic::mul(symbolic::integer(-1), expr), parameters, assumptions, tight);
}

bool is_negative(const Expression& expr, const SymbolSet& parameters, const Assumptions& assumptions, bool tight) {
    // expr < 0  iff  -expr > 0
    return is_positive(symbolic::mul(symbolic::integer(-1), expr), parameters, assumptions, tight);
}

bool is_ge(
    const Expression& a, const Expression& b, const SymbolSet& parameters, const Assumptions& assumptions, bool tight
) {
    return is_nonneg(symbolic::sub(a, b), parameters, assumptions, tight);
}

bool is_gt(
    const Expression& a, const Expression& b, const SymbolSet& parameters, const Assumptions& assumptions, bool tight
) {
    // For `a > b`, descending Min on the LHS is also sound: `a > min(x,y)` if
    // `a > x` OR `a > y`. Implement by routing through `is_positive(a - b)`
    // then, if that fails, doing a Min descent on `b` (i.e. on the negative
    // term of the difference).
    auto diff = symbolic::sub(a, b);
    if (is_positive(diff, parameters, assumptions, tight)) {
        return true;
    }
    // Min descent on b: a > min(args) iff a > arg_i for some i.
    auto min_node = find_first_min(b);
    if (!min_node.is_null()) {
        auto min_op = SymEngine::rcp_static_cast<const SymEngine::Min>(min_node);
        for (auto& arg : min_op->get_args()) {
            Expression b_replaced = symbolic::simplify(symbolic::expand(symbolic::subs(b, min_node, arg)));
            if (is_gt(a, b_replaced, parameters, assumptions, tight)) {
                return true;
            }
        }
    }
    return false;
}

bool is_le(
    const Expression& a, const Expression& b, const SymbolSet& parameters, const Assumptions& assumptions, bool tight
) {
    return is_ge(b, a, parameters, assumptions, tight);
}

bool is_lt(
    const Expression& a, const Expression& b, const SymbolSet& parameters, const Assumptions& assumptions, bool tight
) {
    return is_gt(b, a, parameters, assumptions, tight);
}

bool is_eq(
    const Expression& a, const Expression& b, const SymbolSet& parameters, const Assumptions& assumptions, bool tight
) {
    if (symbolic::eq(a, b)) {
        return true;
    }
    return is_ge(a, b, parameters, assumptions, tight) && is_ge(b, a, parameters, assumptions, tight);
}

// ============================================================================
// BoundAnalysis-based overloads (cache-amortized)
// ============================================================================
//
// These mirror the legacy `is_*` predicates but route every interval query
// through the caller-supplied `BoundAnalysis`. Semantics match the legacy
// versions when invoked with a `BoundAnalysis` constructed from the same
// `(parameters, assumptions, tight)`; the only difference is that the
// empty-parameter fallback (`try_lb({})`) is omitted, since callers that
// want it can construct a second `BoundAnalysis` and call the predicate
// twice.

namespace {

bool prove_ge_zero_ba(const Expression& diff, BoundAnalysis& ba, bool strict, int depth);

/// @brief descend_max for BoundAnalysis-based proofs.
bool descend_max_ba(const Expression& diff, BoundAnalysis& ba, bool strict, int depth) {
    auto max_node = find_first_max(diff);
    if (max_node.is_null()) {
        return false;
    }
    // With a positive coefficient, any argument bounds the residue from below; with a negative one, every argument
    // must prove it.
    int sign = max_coefficient_sign(diff, max_node);
    if (sign == 0) {
        return false;
    }
    auto max_op = SymEngine::rcp_static_cast<const SymEngine::Max>(max_node);
    for (auto& arg : max_op->get_args()) {
        Expression replaced = symbolic::simplify(symbolic::expand(symbolic::subs(diff, max_node, arg)));
        bool proven = prove_ge_zero_ba(replaced, ba, strict, depth - 1);
        if (sign > 0 && proven) {
            return true;
        }
        if (sign < 0 && !proven) {
            return false;
        }
    }
    return sign < 0;
}

bool descend_min_and_ba(const Expression& e, BoundAnalysis& ba, bool strict, int depth) {
    auto min_node = find_first_min(e);
    if (min_node.is_null()) {
        return false;
    }

    bool ok = false;
    if (e.get() == min_node.get()) {
        ok = true;
    } else if (SymEngine::is_a<SymEngine::Add>(*e)) {
        for (const auto& term : e->get_args()) {
            if (term.get() == min_node.get() || symbolic::eq(term, min_node)) {
                ok = true;
                break;
            }
        }
    }
    if (!ok) {
        return false;
    }

    auto min_op = SymEngine::rcp_static_cast<const SymEngine::Min>(min_node);
    for (auto& arg : min_op->get_args()) {
        Expression replaced = symbolic::simplify(symbolic::expand(symbolic::subs(e, min_node, arg)));
        if (!prove_ge_zero_ba(replaced, ba, strict, depth - 1)) {
            return false;
        }
    }
    return true;
}

bool prove_ge_zero_ba(const Expression& diff, BoundAnalysis& ba, bool strict, int depth) {
    BoundWorkGuard guard;
    auto e = symbolic::expand(diff);

    // Constant integer fast path.
    if (SymEngine::is_a<SymEngine::Integer>(*e)) {
        auto i = SymEngine::rcp_static_cast<const SymEngine::Integer>(e);
        return strict ? i->is_positive() : !i->is_negative();
    }

    // Direct decidable check.
    if (strict) {
        if (symbolic::is_true(symbolic::Gt(e, symbolic::zero()))) {
            return true;
        }
    } else {
        if (symbolic::is_true(symbolic::Ge(e, symbolic::zero()))) {
            return true;
        }
    }

    // Interval check via the supplied BoundAnalysis.
    auto lb = ba.lower_bound(e);
    if (!lb.is_null() && !SymEngine::is_a<SymEngine::Infty>(*lb)) {
        auto lb_s = symbolic::simplify(symbolic::expand(lb));
        if (SymEngine::is_a<SymEngine::Integer>(*lb_s)) {
            auto i = SymEngine::rcp_static_cast<const SymEngine::Integer>(lb_s);
            if (strict ? i->is_positive() : !i->is_negative()) {
                return true;
            }
        }
        if (strict) {
            if (symbolic::is_true(symbolic::Gt(lb_s, symbolic::zero()))) {
                return true;
            }
        } else {
            if (symbolic::is_true(symbolic::Ge(lb_s, symbolic::zero()))) {
                return true;
            }
        }
        if (depth > 0 && descend_max_ba(lb_s, ba, strict, depth - 1)) {
            return true;
        }
        if (depth > 0 && descend_min_and_ba(lb_s, ba, strict, depth - 1)) {
            return true;
        }
    }

    if (depth <= 0) {
        return false;
    }

    // Max descent on the original expression.
    if (descend_max_ba(e, ba, strict, depth)) {
        return true;
    }

    return false;
}

} // namespace

bool is_nonneg(const Expression& expr, BoundAnalysis& ba) {
    return prove_ge_zero_ba(expr, ba, /*strict=*/false, kProofDepthLimit);
}

bool is_positive(const Expression& expr, BoundAnalysis& ba) {
    return prove_ge_zero_ba(expr, ba, /*strict=*/true, kProofDepthLimit);
}

bool is_nonpos(const Expression& expr, BoundAnalysis& ba) {
    return is_nonneg(symbolic::mul(symbolic::integer(-1), expr), ba);
}

bool is_negative(const Expression& expr, BoundAnalysis& ba) {
    return is_positive(symbolic::mul(symbolic::integer(-1), expr), ba);
}

bool is_ge(const Expression& a, const Expression& b, BoundAnalysis& ba) {
    return is_nonneg(symbolic::sub(a, b), ba);
}

bool is_gt(const Expression& a, const Expression& b, BoundAnalysis& ba) {
    auto diff = symbolic::sub(a, b);
    if (is_positive(diff, ba)) {
        return true;
    }
    // Min descent on b: a > min(args) iff a > arg_i for some i.
    auto min_node = find_first_min(b);
    if (!min_node.is_null()) {
        auto min_op = SymEngine::rcp_static_cast<const SymEngine::Min>(min_node);
        for (auto& arg : min_op->get_args()) {
            Expression b_replaced = symbolic::simplify(symbolic::expand(symbolic::subs(b, min_node, arg)));
            if (is_gt(a, b_replaced, ba)) {
                return true;
            }
        }
    }
    return false;
}

bool is_le(const Expression& a, const Expression& b, BoundAnalysis& ba) {
    return is_ge(b, a, ba);
}

bool is_lt(const Expression& a, const Expression& b, BoundAnalysis& ba) {
    return is_gt(b, a, ba);
}

bool is_eq(const Expression& a, const Expression& b, BoundAnalysis& ba) {
    if (symbolic::eq(a, b)) {
        return true;
    }
    return is_ge(a, b, ba) && is_ge(b, a, ba);
}

} // namespace symbolic
} // namespace sdfg
