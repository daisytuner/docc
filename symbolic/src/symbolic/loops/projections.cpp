#include "docc/symbolic/loops/projections.h"

#include <algorithm>
#include <limits>
#include <vector>

#include "sdfg/symbolic/polynomials.h"

namespace docc {
namespace symbolic {
namespace loops {

/// Extract the upper bound from a condition of the form `indvar [+ offset] < expr`,
/// or `And(indvar < expr1, indvar < expr2, ...)`.
/// Returns the equivalent RHS such that `indvar < result` (using min for conjunctions).
/// Returns SymEngine::null if the condition is not extractable.
static Expression
extract_strict_upper_bound(const sdfg::symbolic::Condition& condition, const sdfg::symbolic::Symbol& indvar) {
    if (SymEngine::is_a<SymEngine::StrictLessThan>(*condition)) {
        auto lt = SymEngine::rcp_static_cast<const SymEngine::StrictLessThan>(condition);
        auto lhs = lt->get_arg1();
        auto rhs = lt->get_arg2();
        if (sdfg::symbolic::eq(lhs, indvar)) {
            return rhs;
        }
        // Handle: Lt(indvar + offset, bound) → indvar < bound - offset
        if (sdfg::symbolic::uses(lhs, indvar->get_name()) && !sdfg::symbolic::uses(rhs, indvar->get_name())) {
            auto offset = sdfg::symbolic::sub(lhs, indvar);
            if (!sdfg::symbolic::uses(offset, indvar->get_name())) {
                return sdfg::symbolic::sub(rhs, offset);
            }
        }
    }
    // Handle: And(cond1, cond2, ...) → min of extracted bounds
    if (SymEngine::is_a<SymEngine::And>(*condition)) {
        auto conj = SymEngine::rcp_static_cast<const SymEngine::And>(condition);
        Expression result = SymEngine::null;
        for (auto& arg : conj->get_container()) {
            auto bound = extract_strict_upper_bound(SymEngine::rcp_dynamic_cast<const SymEngine::Boolean>(arg), indvar);
            if (bound == SymEngine::null) {
                return SymEngine::null;
            }
            if (result == SymEngine::null) {
                result = bound;
            } else {
                result = sdfg::symbolic::min(result, bound);
            }
        }
        return result;
    }
    return SymEngine::null;
}

/// `floor((coefficient * sym + constant) / divisor)` with an integer coefficient and positive divisor.
struct AffinePiece {
    int64_t coefficient;
    Expression constant;
    int64_t divisor = 1;
};

// Proves `expr >= 0` within the loop nest; empty when no assumptions are available.
using NonNegProof = std::function<bool(const Expression&)>;

// Marks `idiv(x, q)` known to equal floor(x / q) in its context; only lives inside piece collection.
static Expression floor_piece(const Expression& numerator, const Expression& divisor) {
    return SymEngine::function_symbol("__floor_piece", {numerator, divisor});
}

static bool is_floor_piece(const Expression& expr) {
    return SymEngine::is_a<SymEngine::FunctionSymbol>(*expr) &&
           SymEngine::down_cast<const SymEngine::FunctionSymbol&>(*expr).get_name() == "__floor_piece" &&
           expr->get_args().size() == 2;
}

static bool positive_integer_divisor(const Expression& expr) {
    return SymEngine::is_a<SymEngine::Integer>(*expr) &&
           SymEngine::down_cast<const SymEngine::Integer&>(*expr).is_positive();
}

static bool contains_min_max(const Expression& expr) {
    if (SymEngine::is_a<SymEngine::Min>(*expr) || SymEngine::is_a<SymEngine::Max>(*expr)) {
        return true;
    }
    for (auto& arg : expr->get_args()) {
        if (contains_min_max(arg)) {
            return true;
        }
    }
    return false;
}

// Flattens `expr` into affine pieces it is the min (or max) of, distributing sums and positive scalings.
static bool collect_pieces(const Expression& expr, bool is_min, const NonNegProof& nonneg, std::vector<Expression>& out) {
    constexpr size_t max_pieces = 16;
    if ((is_min && SymEngine::is_a<SymEngine::Min>(*expr)) || (!is_min && SymEngine::is_a<SymEngine::Max>(*expr))) {
        for (auto& arg : expr->get_args()) {
            if (!collect_pieces(arg, is_min, nonneg, out) || out.size() > max_pieces) {
                return false;
            }
        }
        return true;
    }
    if (SymEngine::is_a<SymEngine::FunctionSymbol>(*expr) &&
        SymEngine::down_cast<const SymEngine::FunctionSymbol&>(*expr).get_name() == "idiv") {
        auto args = expr->get_args();
        if (args.size() != 2 || !positive_integer_divisor(args[1])) {
            return false;
        }
        auto numerator = args[0];
        auto divisor = args[1];
        // max(0, trunc(x/q)) == max(0, floor(x/q)), so the zero sibling makes truncation exact.
        if (!is_min && SymEngine::is_a<SymEngine::Max>(*numerator)) {
            auto args = numerator->get_args();
            bool has_zero = std::any_of(args.begin(), args.end(), [](auto& a) {
                return sdfg::symbolic::eq(a, sdfg::symbolic::zero());
            });
            if (has_zero) {
                for (auto& arg : args) {
                    if (sdfg::symbolic::eq(arg, sdfg::symbolic::zero())) {
                        out.push_back(sdfg::symbolic::zero());
                        continue;
                    }
                    std::vector<Expression> numerators;
                    if (!collect_pieces(arg, is_min, nonneg, numerators) ||
                        out.size() + numerators.size() > max_pieces) {
                        return false;
                    }
                    for (auto& piece : numerators) {
                        out.push_back(floor_piece(piece, divisor));
                    }
                }
                return true;
            }
        }
        if (nonneg && !contains_min_max(numerator) && nonneg(numerator)) {
            out.push_back(floor_piece(numerator, divisor));
            return true;
        }
        return false;
    }
    if (SymEngine::is_a<SymEngine::Add>(*expr)) {
        std::vector<Expression> sums = {sdfg::symbolic::zero()};
        for (auto& term : expr->get_args()) {
            std::vector<Expression> term_pieces;
            if (!collect_pieces(term, is_min, nonneg, term_pieces) || sums.size() * term_pieces.size() > max_pieces) {
                return false;
            }
            std::vector<Expression> next;
            for (auto& sum : sums) {
                for (auto& piece : term_pieces) {
                    next.push_back(sdfg::symbolic::add(sum, piece));
                }
            }
            sums = std::move(next);
        }
        out.insert(out.end(), sums.begin(), sums.end());
        return true;
    }
    if (SymEngine::is_a<SymEngine::Mul>(*expr)) {
        auto& mul = SymEngine::down_cast<const SymEngine::Mul&>(*expr);
        auto factor = mul.get_coef();
        auto rest = SymEngine::div(expr, factor);
        if (SymEngine::is_a<SymEngine::Integer>(*factor) &&
            SymEngine::down_cast<const SymEngine::Integer&>(*factor).is_positive() && !sdfg::symbolic::eq(rest, expr)) {
            std::vector<Expression> rest_pieces;
            if (!collect_pieces(rest, is_min, nonneg, rest_pieces)) {
                return false;
            }
            for (auto& piece : rest_pieces) {
                out.push_back(sdfg::symbolic::mul(factor, piece));
            }
            return true;
        }
    }
    if (contains_min_max(expr)) {
        return false;
    }
    out.push_back(expr);
    return true;
}

static std::optional<AffinePiece> linear_piece(const Expression& expr, const sdfg::symbolic::Symbol& variable) {
    sdfg::symbolic::SymbolVec syms = {variable};
    auto poly = sdfg::symbolic::polynomial(expr, syms);
    if (poly == SymEngine::null) {
        return std::nullopt;
    }
    auto coeffs = sdfg::symbolic::affine_coefficients(poly);
    if (coeffs.empty()) {
        return std::nullopt;
    }
    auto coeff = coeffs[variable];
    if (!SymEngine::is_a<SymEngine::Integer>(*coeff)) {
        return std::nullopt;
    }
    auto value = sdfg::symbolic::constant(coeff);
    if (!value || *value == std::numeric_limits<int64_t>::min()) {
        return std::nullopt;
    }
    return AffinePiece{*value, coeffs[sdfg::symbolic::symbol("__daisy_constant__")]};
}

// `r + floor(p / q)` with r, p affine in sym becomes floor((p + q*r) / q).
static std::optional<AffinePiece> affine_piece(const Expression& expr, const sdfg::symbolic::Symbol& variable) {
    Expression floor_term = SymEngine::null;
    std::vector<Expression> rest;
    auto terms = SymEngine::is_a<SymEngine::Add>(*expr) ? expr->get_args() : SymEngine::vec_basic{expr};
    for (auto& term : terms) {
        if (is_floor_piece(term)) {
            if (!floor_term.is_null()) {
                return std::nullopt;
            }
            floor_term = term;
        } else {
            rest.push_back(term);
        }
    }
    auto linear = linear_piece(rest.empty() ? Expression(sdfg::symbolic::zero()) : SymEngine::add(rest), variable);
    if (!linear) {
        return std::nullopt;
    }
    AffinePiece piece = *linear;
    if (!floor_term.is_null()) {
        auto numerator = linear_piece(floor_term->get_args()[0], variable);
        if (!numerator) {
            return std::nullopt;
        }
        auto q = sdfg::symbolic::constant(floor_term->get_args()[1]);
        if (!q || *q <= 0) {
            return std::nullopt;
        }
        auto coefficient = sdfg::symbolic::constant(
            sdfg::symbolic::
                add(sdfg::symbolic::integer(numerator->coefficient),
                    sdfg::symbolic::mul(sdfg::symbolic::integer(*q), sdfg::symbolic::integer(piece.coefficient)))
        );
        if (!coefficient || *coefficient == std::numeric_limits<int64_t>::min()) {
            return std::nullopt;
        }
        piece = AffinePiece{
            *coefficient,
            sdfg::symbolic::add(numerator->constant, sdfg::symbolic::mul(sdfg::symbolic::integer(*q), piece.constant)),
            *q
        };
    }
    if (sdfg::symbolic::uses(piece.constant, "__floor_piece")) {
        return std::nullopt;
    }
    return piece;
}

static std::optional<std::vector<AffinePiece>>
affine_pieces(const Expression& expr, bool is_min, const sdfg::symbolic::Symbol& variable, const NonNegProof& nonneg) {
    std::vector<Expression> pieces;
    if (!collect_pieces(expr, is_min, nonneg, pieces)) {
        return std::nullopt;
    }
    std::vector<AffinePiece> result;
    for (auto& piece : pieces) {
        auto decomp = affine_piece(piece, variable);
        if (!decomp) {
            return std::nullopt;
        }
        result.push_back(*decomp);
    }
    return result;
}

static std::optional<int64_t> positive_stride(const Domain& loop) {
    if (loop.indvar.is_null() || loop.update.is_null()) {
        return std::nullopt;
    }
    auto stride = sdfg::symbolic::sub(loop.update, loop.indvar);
    if (!SymEngine::is_a<SymEngine::Integer>(*stride)) {
        return std::nullopt;
    }
    auto value = sdfg::symbolic::constant(stride);
    if (!value || *value <= 0) {
        return std::nullopt;
    }
    return *value;
}

static std::optional<int64_t> strip_stride(const Domain& domain) {
    if (domain.indvar.is_null() || domain.update.is_null()) {
        return std::nullopt;
    }
    auto stride = sdfg::symbolic::constant(sdfg::symbolic::sub(domain.update, domain.indvar));
    if (!stride || *stride <= 0) {
        return std::nullopt;
    }
    return stride;
}

bool is_valid_strip_size(const Domain& domain, size_t strip_size) {
    auto stride = strip_stride(domain);
    if (!stride || strip_size > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
        return false;
    }
    const auto step = static_cast<uint64_t>(*stride);
    const auto extent = static_cast<uint64_t>(strip_size);
    return extent > step && extent % step == 0;
}

std::optional<StripMinedDomains> strip_mine_domain(
    const Domain& domain, const Symbol& strip_indvar, size_t strip_size, const Expression& count, bool simplify_bounds
) {
    if (domain.indvar.is_null() || domain.init.is_null() || domain.condition.is_null() || domain.update.is_null() ||
        strip_indvar.is_null() || sdfg::symbolic::eq(domain.indvar, strip_indvar) ||
        sdfg::symbolic::uses(domain.init, strip_indvar) || sdfg::symbolic::uses(domain.condition, strip_indvar) ||
        sdfg::symbolic::uses(domain.update, strip_indvar) || !is_valid_strip_size(domain, strip_size)) {
        return std::nullopt;
    }
    auto stride = strip_stride(domain);
    auto trip = !count.is_null() && SymEngine::is_a<SymEngine::Integer>(*count) ? sdfg::symbolic::constant(count)
                                                                                : std::nullopt;
    bool full_strips = *stride == 1 && trip && *trip > 0 && *trip % static_cast<int64_t>(strip_size) == 0;
    auto extent = sdfg::symbolic::integer(static_cast<int64_t>(strip_size));
    auto inner_condition = sdfg::symbolic::Lt(domain.indvar, sdfg::symbolic::add(strip_indvar, extent));
    if (!simplify_bounds || !full_strips) {
        inner_condition = sdfg::symbolic::And(inner_condition, domain.condition);
    }
    return StripMinedDomains{
        {strip_indvar,
         domain.init,
         sdfg::symbolic::subs(domain.condition, domain.indvar, strip_indvar),
         sdfg::symbolic::add(strip_indvar, extent)},
        {domain.indvar, strip_indvar, inner_condition, domain.update},
        full_strips ? sdfg::symbolic::div(count, extent) : SymEngine::null,
        full_strips ? Expression(extent) : SymEngine::null
    };
}

std::optional<DomainSwap>
interchange_dependent_domains(const Domain& outer_loop, const Domain& inner_loop, const NonNegProof& nonneg) {
    auto o = outer_loop.indvar;
    auto j = inner_loop.indvar;
    if (o.is_null() || j.is_null() || outer_loop.init.is_null() || inner_loop.init.is_null() ||
        outer_loop.condition.is_null() || inner_loop.condition.is_null() || outer_loop.update.is_null() ||
        inner_loop.update.is_null() || sdfg::symbolic::eq(o, j) || sdfg::symbolic::uses(outer_loop.init, o) ||
        sdfg::symbolic::uses(outer_loop.init, j) || sdfg::symbolic::uses(inner_loop.init, j)) {
        return std::nullopt;
    }
    auto outer_stride = positive_stride(outer_loop);
    auto inner_stride = positive_stride(inner_loop);
    auto o_bound = extract_strict_upper_bound(outer_loop.condition, o);
    auto j_bound = extract_strict_upper_bound(inner_loop.condition, j);
    if (!outer_stride || !inner_stride || o_bound.is_null() || j_bound.is_null() || sdfg::symbolic::uses(o_bound, j) ||
        sdfg::symbolic::uses(o_bound, o) || sdfg::symbolic::uses(j_bound, j)) {
        return std::nullopt;
    }
    auto lowers = affine_pieces(inner_loop.init, /*is_min=*/false, o, nonneg);
    auto uppers = affine_pieces(j_bound, /*is_min=*/true, o, nonneg);
    if (!lowers || !uppers) {
        return std::nullopt;
    }
    // j keeps its stride, so every outer iteration must start j on the same lattice.
    if (*inner_stride > 1) {
        if (lowers->size() != 1 || lowers->at(0).divisor != 1) {
            return std::nullopt;
        }
        const auto coefficient = lowers->at(0).coefficient;
        if (coefficient > std::numeric_limits<int64_t>::max() / *outer_stride ||
            coefficient < std::numeric_limits<int64_t>::min() / *outer_stride ||
            (coefficient * *outer_stride) % *inner_stride != 0) {
            return std::nullopt;
        }
    }

    DomainSwap result{inner_loop, outer_loop};
    // Every piece is monotonic in o, so the j range lies within each piece's extreme over the first and last o.
    auto o_last = sdfg::symbolic::sub(o_bound, sdfg::symbolic::one());
    if (*outer_stride > 1 && *inner_stride > 1) {
        auto distance = sdfg::symbolic::max(sdfg::symbolic::zero(), sdfg::symbolic::sub(o_last, outer_loop.init));
        auto stride = sdfg::symbolic::integer(*outer_stride);
        o_last =
            sdfg::symbolic::add(outer_loop.init, sdfg::symbolic::mul(stride, sdfg::symbolic::div(distance, stride)));
    }
    auto piece_at = [&](const AffinePiece& piece, const Expression& at) {
        auto value =
            sdfg::symbolic::add(sdfg::symbolic::mul(sdfg::symbolic::integer(piece.coefficient), at), piece.constant);
        return piece.divisor == 1 ? value : sdfg::symbolic::div(value, sdfg::symbolic::integer(piece.divisor));
    };
    bool monotone = std::all_of(
                        lowers->begin(),
                        lowers->end(),
                        [](auto& p) {
                            return p.coefficient >= 0;
                        }
                    ) &&
                    std::all_of(uppers->begin(), uppers->end(), [](auto& p) {
                        return p.coefficient >= 0;
                    });
    if (monotone) {
        result.new_outer.init = sdfg::symbolic::subs(inner_loop.init, o, outer_loop.init);
        result.new_outer.condition = sdfg::symbolic::
            Lt(j, sdfg::symbolic::simplify(sdfg::symbolic::expand(sdfg::symbolic::subs(j_bound, o, o_last))));
    } else {
        // Floor pieces may have negative numerators, where idiv truncates instead.
        auto floors = [](const std::vector<AffinePiece>& pieces) {
            return std::any_of(pieces.begin(), pieces.end(), [](auto& p) {
                return p.divisor != 1;
            });
        };
        if (floors(*lowers) || floors(*uppers)) {
            return std::nullopt;
        }
        Expression lowest = SymEngine::null;
        for (auto& piece : *lowers) {
            auto value = piece_at(piece, piece.coefficient >= 0 ? outer_loop.init : o_last);
            lowest = lowest.is_null() ? value : sdfg::symbolic::max(lowest, value);
        }
        Expression highest = SymEngine::null;
        for (auto& piece : *uppers) {
            auto value = piece_at(piece, piece.coefficient >= 0 ? o_last : outer_loop.init);
            highest = highest.is_null() ? value : sdfg::symbolic::min(highest, value);
        }
        result.new_outer.init = sdfg::symbolic::simplify(sdfg::symbolic::expand(lowest));
        result.new_outer.condition = sdfg::symbolic::Lt(j, sdfg::symbolic::simplify(sdfg::symbolic::expand(highest)));
    }

    // Bounds on o are expressed relative to o_init, which keeps every numerator non-negative and
    // turns floor division into plain C division. For a piece v(o) = floor((a*o + b) / q) with a > 0:
    //   j <  v(o)  <=>  o >= o_init + idiv(max(0, q*(j+1) - b - a*o_init + a - 1), a)   (with o >= o_init)
    //   j >= v(o)  <=>  o <  o_init + idiv(q*j + q - 1 - b - a*o_init, a) + 1           (j >= J_0 >= v(o_init))
    // and for a piece v(o) = a*o + b with a = -A < 0:
    //   j <  v(o)  <=>  o <  o_init + idiv(b - (j+1) - A*o_init + A, A)   (truncation only empties an empty range)
    //   j >= v(o)  <=>  o >= o_init + idiv(max(0, b - j - A*o_init) + A - 1, A)            (with o >= o_init)
    auto o_init = outer_loop.init;
    auto quotient = [](const Expression& numerator, int64_t coefficient) {
        auto simplified = sdfg::symbolic::simplify(sdfg::symbolic::expand(numerator));
        return coefficient == 1 ? simplified : sdfg::symbolic::div(simplified, sdfg::symbolic::integer(coefficient));
    };
    Expression lower_offset = SymEngine::null;
    Expression o_upper = o_bound;
    for (auto& piece : *lowers) {
        if (piece.coefficient < 0) {
            auto A = -piece.coefficient;
            auto numerator = sdfg::symbolic::
                sub(sdfg::symbolic::sub(piece.constant, j), sdfg::symbolic::mul(sdfg::symbolic::integer(A), o_init));
            numerator = sdfg::symbolic::add(
                sdfg::symbolic::max(sdfg::symbolic::zero(), sdfg::symbolic::simplify(sdfg::symbolic::expand(numerator))),
                sdfg::symbolic::integer(A - 1)
            );
            auto offset = quotient(numerator, A);
            lower_offset = lower_offset.is_null() ? offset : sdfg::symbolic::max(lower_offset, offset);
        }
    }
    for (auto& piece : *uppers) {
        if (piece.coefficient < 0) {
            auto A = -piece.coefficient;
            auto numerator = sdfg::symbolic::
                add(sdfg::symbolic::
                        sub(sdfg::symbolic::sub(piece.constant, sdfg::symbolic::add(j, sdfg::symbolic::one())),
                            sdfg::symbolic::mul(sdfg::symbolic::integer(A), o_init)),
                    sdfg::symbolic::integer(A));
            auto bound = sdfg::symbolic::add(o_init, quotient(numerator, A));
            o_upper = sdfg::symbolic::min(o_upper, sdfg::symbolic::simplify(sdfg::symbolic::expand(bound)));
        }
    }
    for (auto& piece : *uppers) {
        if (piece.coefficient > 0) {
            auto a = sdfg::symbolic::integer(piece.coefficient);
            auto q = sdfg::symbolic::integer(piece.divisor);
            auto numerator = sdfg::symbolic::add(
                sdfg::symbolic::
                    sub(sdfg::symbolic::
                            sub(sdfg::symbolic::mul(q, sdfg::symbolic::add(j, sdfg::symbolic::one())), piece.constant),
                        sdfg::symbolic::mul(a, o_init)),
                sdfg::symbolic::integer(piece.coefficient - 1)
            );
            numerator =
                sdfg::symbolic::max(sdfg::symbolic::zero(), sdfg::symbolic::simplify(sdfg::symbolic::expand(numerator)));
            auto offset = quotient(numerator, piece.coefficient);
            lower_offset = lower_offset.is_null() ? offset : sdfg::symbolic::max(lower_offset, offset);
        }
    }
    if (lower_offset.is_null()) {
        lower_offset = sdfg::symbolic::zero();
    }
    for (auto& piece : *lowers) {
        if (piece.coefficient > 0) {
            auto a = sdfg::symbolic::integer(piece.coefficient);
            auto q = sdfg::symbolic::integer(piece.divisor);
            auto numerator = sdfg::symbolic::
                sub(sdfg::symbolic::
                        sub(sdfg::symbolic::add(sdfg::symbolic::mul(q, j), sdfg::symbolic::integer(piece.divisor - 1)),
                            piece.constant),
                    sdfg::symbolic::mul(a, o_init));
            auto bound = sdfg::symbolic::
                add(sdfg::symbolic::add(o_init, quotient(numerator, piece.coefficient)), sdfg::symbolic::one());
            o_upper = sdfg::symbolic::min(o_upper, sdfg::symbolic::simplify(sdfg::symbolic::expand(bound)));
        }
    }
    if (*outer_stride > 1) {
        // Round up onto the outer lattice o_init + S_o * k; the offset is non-negative.
        auto stride = sdfg::symbolic::integer(*outer_stride);
        lower_offset = sdfg::symbolic::mul(
            stride,
            sdfg::symbolic::div(sdfg::symbolic::add(lower_offset, sdfg::symbolic::integer(*outer_stride - 1)), stride)
        );
    }
    result.new_inner.init = sdfg::symbolic::simplify(sdfg::symbolic::add(o_init, lower_offset));
    result.new_inner.condition = sdfg::symbolic::Lt(o, sdfg::symbolic::simplify(o_upper));
    return result;
}

} // namespace loops
} // namespace symbolic
} // namespace docc
