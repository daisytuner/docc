#include "sdfg/reordering/transformations/loop_interchange.h"

#include <isl/ctx.h>
#include <isl/map.h>
#include <isl/options.h>
#include <isl/set.h>

#include <functional>
#include <optional>

#include "sdfg/analysis/assumptions_analysis.h"
#include "sdfg/exceptions.h"
#include "sdfg/reordering/analysis/loop_carried_dependency_analysis.h"
#include "sdfg/structured_control_flow/for.h"
#include "sdfg/structured_control_flow/reduce.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/symbolic/polynomials.h"
#include "sdfg/types/scalar.h"

namespace sdfg {
namespace reordering {
namespace transformations {

// The projection of `deltas` onto `dim_name` is provably non-negative; false when unknown.
static bool is_inner_distance_nonneg(const symbolic::maps::DependenceDeltas& deltas, const std::string& dim_name) {
    if (deltas.deltas_str.empty()) {
        return false;
    }
    auto it = std::find(deltas.dimensions.begin(), deltas.dimensions.end(), dim_name);
    if (it == deltas.dimensions.end()) {
        return false;
    }
    int dim = it - deltas.dimensions.begin();

    isl_ctx* ctx = isl_ctx_alloc();
    isl_options_set_on_error(ctx, ISL_ON_ERROR_CONTINUE);
    bool legal = false;
    isl_set* set = isl_set_read_from_str(ctx, deltas.deltas_str.c_str());
    if (set && isl_set_dim(set, isl_dim_set) == static_cast<isl_size>(deltas.dimensions.size())) {
        int n = isl_set_dim(set, isl_dim_set);
        set = isl_set_project_out(set, isl_dim_set, dim + 1, n - dim - 1);
        set = isl_set_project_out(set, isl_dim_set, 0, dim);
        isl_set* negative = isl_set_read_from_str(ctx, "{ [x] : x < 0 }");
        set = isl_set_intersect(set, negative);
        legal = set && isl_set_is_empty(set) == isl_bool_true;
    }
    isl_set_free(set);
    isl_ctx_free(ctx);
    return legal;
}

/// Extract the upper bound from a condition of the form `indvar [+ offset] < expr`,
/// or `And(indvar < expr1, indvar < expr2, ...)`.
/// Returns the equivalent RHS such that `indvar < result` (using min for conjunctions).
/// Returns SymEngine::null if the condition is not extractable.
static symbolic::Expression
extract_strict_upper_bound(const symbolic::Condition& condition, const symbolic::Symbol& indvar) {
    if (SymEngine::is_a<SymEngine::StrictLessThan>(*condition)) {
        auto lt = SymEngine::rcp_static_cast<const SymEngine::StrictLessThan>(condition);
        auto lhs = lt->get_arg1();
        auto rhs = lt->get_arg2();
        if (symbolic::eq(lhs, indvar)) {
            return rhs;
        }
        // Handle: Lt(indvar + offset, bound) → indvar < bound - offset
        if (symbolic::uses(lhs, indvar->get_name()) && !symbolic::uses(rhs, indvar->get_name())) {
            auto offset = symbolic::sub(lhs, indvar);
            if (!symbolic::uses(offset, indvar->get_name())) {
                return symbolic::sub(rhs, offset);
            }
        }
    }
    // Handle: And(cond1, cond2, ...) → min of extracted bounds
    if (SymEngine::is_a<SymEngine::And>(*condition)) {
        auto conj = SymEngine::rcp_static_cast<const SymEngine::And>(condition);
        symbolic::Expression result = SymEngine::null;
        for (auto& arg : conj->get_container()) {
            auto bound = extract_strict_upper_bound(SymEngine::rcp_dynamic_cast<const SymEngine::Boolean>(arg), indvar);
            if (bound == SymEngine::null) {
                return SymEngine::null;
            }
            if (result == SymEngine::null) {
                result = bound;
            } else {
                result = symbolic::min(result, bound);
            }
        }
        return result;
    }
    return SymEngine::null;
}

/// `floor((coefficient * sym + constant) / divisor)` with an integer coefficient and positive divisor.
struct AffinePiece {
    int64_t coefficient;
    symbolic::Expression constant;
    int64_t divisor = 1;
};

// Proves `expr >= 0` within the loop nest; empty when no assumptions are available.
using NonNegProof = std::function<bool(const symbolic::Expression&)>;

// Marks `idiv(x, q)` known to equal floor(x / q) in its context; only lives inside piece collection.
static symbolic::Expression floor_piece(const symbolic::Expression& numerator, const symbolic::Expression& divisor) {
    return SymEngine::function_symbol("__floor_piece", {numerator, divisor});
}

static bool is_floor_piece(const symbolic::Expression& expr) {
    return SymEngine::is_a<SymEngine::FunctionSymbol>(*expr) &&
           SymEngine::down_cast<const SymEngine::FunctionSymbol&>(*expr).get_name() == "__floor_piece";
}

static bool positive_integer_divisor(const symbolic::Expression& expr) {
    return SymEngine::is_a<SymEngine::Integer>(*expr) &&
           SymEngine::down_cast<const SymEngine::Integer&>(*expr).is_positive();
}

static bool contains_min_max(const symbolic::Expression& expr) {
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
static bool collect_pieces(
    const symbolic::Expression& expr, bool is_min, const NonNegProof& nonneg, std::vector<symbolic::Expression>& out
) {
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
        SymEngine::down_cast<const SymEngine::FunctionSymbol&>(*expr).get_name() == "idiv" &&
        positive_integer_divisor(expr->get_args()[1])) {
        auto numerator = expr->get_args()[0];
        auto divisor = expr->get_args()[1];
        // max(0, trunc(x/q)) == max(0, floor(x/q)), so the zero sibling makes truncation exact.
        if (!is_min && SymEngine::is_a<SymEngine::Max>(*numerator)) {
            auto args = numerator->get_args();
            bool has_zero = std::any_of(args.begin(), args.end(), [](auto& a) {
                return symbolic::eq(a, symbolic::zero());
            });
            if (has_zero) {
                for (auto& arg : args) {
                    if (symbolic::eq(arg, symbolic::zero())) {
                        out.push_back(symbolic::zero());
                        continue;
                    }
                    std::vector<symbolic::Expression> numerators;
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
        std::vector<symbolic::Expression> sums = {symbolic::zero()};
        for (auto& term : expr->get_args()) {
            std::vector<symbolic::Expression> term_pieces;
            if (!collect_pieces(term, is_min, nonneg, term_pieces) || sums.size() * term_pieces.size() > max_pieces) {
                return false;
            }
            std::vector<symbolic::Expression> next;
            for (auto& sum : sums) {
                for (auto& piece : term_pieces) {
                    next.push_back(symbolic::add(sum, piece));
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
            SymEngine::down_cast<const SymEngine::Integer&>(*factor).is_positive() && !symbolic::eq(rest, expr)) {
            std::vector<symbolic::Expression> rest_pieces;
            if (!collect_pieces(rest, is_min, nonneg, rest_pieces)) {
                return false;
            }
            for (auto& piece : rest_pieces) {
                out.push_back(symbolic::mul(factor, piece));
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

static std::optional<AffinePiece> linear_piece(const symbolic::Expression& expr, const symbolic::Symbol& sym) {
    symbolic::SymbolVec syms = {sym};
    auto poly = symbolic::polynomial(expr, syms);
    if (poly == SymEngine::null) {
        return std::nullopt;
    }
    auto coeffs = symbolic::affine_coefficients(poly);
    if (coeffs.empty()) {
        return std::nullopt;
    }
    auto coeff = coeffs[sym];
    if (!SymEngine::is_a<SymEngine::Integer>(*coeff)) {
        return std::nullopt;
    }
    int64_t value = SymEngine::down_cast<const SymEngine::Integer&>(*coeff).as_int();
    return AffinePiece{value, coeffs[symbolic::symbol("__daisy_constant__")]};
}

// `r + floor(p / q)` with r, p affine in sym becomes floor((p + q*r) / q).
static std::optional<AffinePiece> affine_piece(const symbolic::Expression& expr, const symbolic::Symbol& sym) {
    symbolic::Expression floor_term = SymEngine::null;
    std::vector<symbolic::Expression> rest;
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
    auto linear = linear_piece(rest.empty() ? symbolic::Expression(symbolic::zero()) : SymEngine::add(rest), sym);
    if (!linear) {
        return std::nullopt;
    }
    AffinePiece piece = *linear;
    if (!floor_term.is_null()) {
        auto numerator = linear_piece(floor_term->get_args()[0], sym);
        if (!numerator) {
            return std::nullopt;
        }
        int64_t q = SymEngine::down_cast<const SymEngine::Integer&>(*floor_term->get_args()[1]).as_int();
        piece = AffinePiece{
            numerator->coefficient + q * piece.coefficient,
            symbolic::add(numerator->constant, symbolic::mul(symbolic::integer(q), piece.constant)),
            q
        };
    }
    if (symbolic::uses(piece.constant, "__floor_piece")) {
        return std::nullopt;
    }
    return piece;
}

static std::optional<std::vector<AffinePiece>>
affine_pieces(const symbolic::Expression& expr, bool is_min, const symbolic::Symbol& sym, const NonNegProof& nonneg) {
    std::vector<symbolic::Expression> pieces;
    if (!collect_pieces(expr, is_min, nonneg, pieces)) {
        return std::nullopt;
    }
    std::vector<AffinePiece> result;
    for (auto& piece : pieces) {
        auto decomp = affine_piece(piece, sym);
        if (!decomp) {
            return std::nullopt;
        }
        result.push_back(*decomp);
    }
    return result;
}

static std::optional<int64_t> positive_stride(const structured_control_flow::StructuredLoop& loop) {
    auto stride = symbolic::sub(loop.update(), loop.indvar());
    if (!SymEngine::is_a<SymEngine::Integer>(*stride)) {
        return std::nullopt;
    }
    int64_t value = SymEngine::down_cast<const SymEngine::Integer&>(*stride).as_int();
    if (value <= 0) {
        return std::nullopt;
    }
    return value;
}

/// Fourier-Motzkin projection of the 2-D nest
///   for o = o_init; o < o_bound; o += S_o:  for j = max_l(v_l(o)); j < min_k(v_k(o)); j += S_j
/// with pieces v(o) = floor((a*o + b) / q), integer a, q >= 1. Returns the new outer (j) and inner (o)
/// headers, or nullopt if unsupported.
static std::optional<::sdfg::loops::LoopSwap> dependent_interchange(
    structured_control_flow::StructuredLoop& outer_loop,
    structured_control_flow::StructuredLoop& inner_loop,
    const NonNegProof& nonneg
) {
    auto o = outer_loop.indvar();
    auto j = inner_loop.indvar();
    auto outer_stride = positive_stride(outer_loop);
    auto inner_stride = positive_stride(inner_loop);
    auto o_bound = extract_strict_upper_bound(outer_loop.condition(), o);
    auto j_bound = extract_strict_upper_bound(inner_loop.condition(), j);
    if (!outer_stride || !inner_stride || o_bound.is_null() || j_bound.is_null() ||
        symbolic::uses(o_bound, j->get_name())) {
        return std::nullopt;
    }
    auto lowers = affine_pieces(inner_loop.init(), /*is_min=*/false, o, nonneg);
    auto uppers = affine_pieces(j_bound, /*is_min=*/true, o, nonneg);
    if (!lowers || !uppers) {
        return std::nullopt;
    }
    // j keeps its stride, so every outer iteration must start j on the same lattice.
    if (*inner_stride > 1 && (lowers->size() != 1 || lowers->at(0).divisor != 1 ||
                              (lowers->at(0).coefficient * *outer_stride) % *inner_stride != 0)) {
        return std::nullopt;
    }

    ::sdfg::loops::LoopSwap result{
        outer_loop,
        inner_loop,
        {inner_loop.init(), inner_loop.condition(), inner_loop.update()},
        {outer_loop.init(), outer_loop.condition(), outer_loop.update()}
    };
    // Every piece is monotonic in o, so the j range lies within each piece's extreme over the first and last o.
    auto o_last = symbolic::sub(o_bound, symbolic::one());
    auto piece_at = [&](const AffinePiece& piece, const symbolic::Expression& at) {
        auto value = symbolic::add(symbolic::mul(symbolic::integer(piece.coefficient), at), piece.constant);
        return piece.divisor == 1 ? value : symbolic::div(value, symbolic::integer(piece.divisor));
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
        result.new_outer.init = symbolic::subs(inner_loop.init(), o, outer_loop.init());
        result.new_outer.condition =
            symbolic::Lt(j, symbolic::simplify(symbolic::expand(symbolic::subs(j_bound, o, o_last))));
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
        symbolic::Expression lowest = SymEngine::null;
        for (auto& piece : *lowers) {
            auto value = piece_at(piece, piece.coefficient >= 0 ? outer_loop.init() : o_last);
            lowest = lowest.is_null() ? value : symbolic::max(lowest, value);
        }
        symbolic::Expression highest = SymEngine::null;
        for (auto& piece : *uppers) {
            auto value = piece_at(piece, piece.coefficient >= 0 ? o_last : outer_loop.init());
            highest = highest.is_null() ? value : symbolic::min(highest, value);
        }
        result.new_outer.init = symbolic::simplify(symbolic::expand(lowest));
        result.new_outer.condition = symbolic::Lt(j, symbolic::simplify(symbolic::expand(highest)));
    }

    // Bounds on o are expressed relative to o_init, which keeps every numerator non-negative and
    // turns floor division into plain C division. For a piece v(o) = floor((a*o + b) / q) with a > 0:
    //   j <  v(o)  <=>  o >= o_init + idiv(max(0, q*(j+1) - b - a*o_init + a - 1), a)   (with o >= o_init)
    //   j >= v(o)  <=>  o <  o_init + idiv(q*j + q - 1 - b - a*o_init, a) + 1           (j >= J_0 >= v(o_init))
    // and for a piece v(o) = a*o + b with a = -A < 0:
    //   j <  v(o)  <=>  o <  o_init + idiv(b - (j+1) - A*o_init + A, A)   (truncation only empties an empty range)
    //   j >= v(o)  <=>  o >= o_init + idiv(max(0, b - j - A*o_init) + A - 1, A)            (with o >= o_init)
    auto o_init = outer_loop.init();
    auto quotient = [](const symbolic::Expression& numerator, int64_t coefficient) {
        auto simplified = symbolic::simplify(symbolic::expand(numerator));
        return coefficient == 1 ? simplified : symbolic::div(simplified, symbolic::integer(coefficient));
    };
    symbolic::Expression lower_offset = SymEngine::null;
    symbolic::Expression o_upper = o_bound;
    for (auto& piece : *lowers) {
        if (piece.coefficient < 0) {
            auto A = -piece.coefficient;
            auto numerator =
                symbolic::sub(symbolic::sub(piece.constant, j), symbolic::mul(symbolic::integer(A), o_init));
            numerator = symbolic::
                add(symbolic::max(symbolic::zero(), symbolic::simplify(symbolic::expand(numerator))),
                    symbolic::integer(A - 1));
            auto offset = quotient(numerator, A);
            lower_offset = lower_offset.is_null() ? offset : symbolic::max(lower_offset, offset);
        }
    }
    for (auto& piece : *uppers) {
        if (piece.coefficient < 0) {
            auto A = -piece.coefficient;
            auto numerator = symbolic::
                add(symbolic::
                        sub(symbolic::sub(piece.constant, symbolic::add(j, symbolic::one())),
                            symbolic::mul(symbolic::integer(A), o_init)),
                    symbolic::integer(A));
            auto bound = symbolic::add(o_init, quotient(numerator, A));
            o_upper = symbolic::min(o_upper, symbolic::simplify(symbolic::expand(bound)));
        }
    }
    for (auto& piece : *uppers) {
        if (piece.coefficient > 0) {
            auto a = symbolic::integer(piece.coefficient);
            auto q = symbolic::integer(piece.divisor);
            auto numerator = symbolic::
                add(symbolic::
                        sub(symbolic::sub(symbolic::mul(q, symbolic::add(j, symbolic::one())), piece.constant),
                            symbolic::mul(a, o_init)),
                    symbolic::integer(piece.coefficient - 1));
            numerator = symbolic::max(symbolic::zero(), symbolic::simplify(symbolic::expand(numerator)));
            auto offset = quotient(numerator, piece.coefficient);
            lower_offset = lower_offset.is_null() ? offset : symbolic::max(lower_offset, offset);
        }
    }
    if (lower_offset.is_null()) {
        lower_offset = symbolic::zero();
    }
    for (auto& piece : *lowers) {
        if (piece.coefficient > 0) {
            auto a = symbolic::integer(piece.coefficient);
            auto q = symbolic::integer(piece.divisor);
            auto numerator = symbolic::sub(
                symbolic::sub(symbolic::add(symbolic::mul(q, j), symbolic::integer(piece.divisor - 1)), piece.constant),
                symbolic::mul(a, o_init)
            );
            auto bound = symbolic::add(symbolic::add(o_init, quotient(numerator, piece.coefficient)), symbolic::one());
            o_upper = symbolic::min(o_upper, symbolic::simplify(symbolic::expand(bound)));
        }
    }
    if (*outer_stride > 1) {
        // Round up onto the outer lattice o_init + S_o * k; the offset is non-negative.
        auto stride = symbolic::integer(*outer_stride);
        lower_offset = symbolic::
            mul(stride, symbolic::div(symbolic::add(lower_offset, symbolic::integer(*outer_stride - 1)), stride));
    }
    result.new_inner.init = symbolic::simplify(symbolic::add(o_init, lower_offset));
    result.new_inner.condition = symbolic::Lt(o, symbolic::simplify(o_upper));
    return result;
}

LoopInterchange::LoopInterchange(
    structured_control_flow::StructuredLoop& outer_loop, structured_control_flow::StructuredLoop& inner_loop
)
    : outer_loop_(outer_loop), inner_loop_(inner_loop) {

      };

// Non-negativity under the assumptions of the inner loop body, where both indvars are bounded.
static NonNegProof
nonneg_proof(analysis::AnalysisManager* analysis_manager, structured_control_flow::StructuredLoop& inner_loop) {
    if (analysis_manager == nullptr) {
        return {};
    }
    auto& assumptions_analysis = analysis_manager->get<analysis::AssumptionsAnalysis>();
    const auto& assumptions = assumptions_analysis.get(inner_loop.root(), true);
    const auto& parameters = assumptions_analysis.parameters();
    return [&assumptions, &parameters](const symbolic::Expression& expr) {
        return symbolic::is_nonneg(expr, parameters, assumptions, true);
    };
}

std::string LoopInterchange::name() const {
    return "LoopInterchange";
};

// Build the loop headers shared by footprint preview and apply without mutating the graph.
::sdfg::loops::LoopSwap LoopInterchange::proposal(analysis::AnalysisManager* analysis_manager) const {
    ::sdfg::loops::LoopSwap result{
        outer_loop_,
        inner_loop_,
        {inner_loop_.init(), inner_loop_.condition(), inner_loop_.update()},
        {outer_loop_.init(), outer_loop_.condition(), outer_loop_.update()}
    };
    bool dependent = symbolic::uses(inner_loop_.init(), outer_loop_.indvar()) ||
                     symbolic::uses(inner_loop_.condition(), outer_loop_.indvar());
    if (!dependent) {
        return result;
    }

    auto projected = dependent_interchange(outer_loop_, inner_loop_, nonneg_proof(analysis_manager, inner_loop_));
    if (!projected) {
        throw InvalidSDFGException("LoopInterchange: unsupported dependent-bound proposal");
    }
    return *projected;
}

bool LoopInterchange::can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& outer_indvar = this->outer_loop_.indvar();

    // Check if inner bounds depend on outer loop
    auto inner_loop_init = this->inner_loop_.init();
    auto inner_loop_condition = this->inner_loop_.condition();
    auto inner_loop_update = this->inner_loop_.update();

    // Inner update must never depend on outer
    if (symbolic::uses(inner_loop_update, outer_indvar->get_name())) {
        return false;
    }

    bool inner_depends_on_outer = symbolic::uses(inner_loop_init, outer_indvar->get_name()) ||
                                  symbolic::uses(inner_loop_condition, outer_indvar->get_name());

    if (inner_depends_on_outer) {
        // Fourier-Motzkin elimination: only For-For
        if (dyn_cast<structured_control_flow::Map*>(&outer_loop_) ||
            dyn_cast<structured_control_flow::Map*>(&inner_loop_)) {
            return false;
        }
        if (!dependent_interchange(outer_loop_, inner_loop_, nonneg_proof(&analysis_manager, inner_loop_))) {
            return false;
        }
    }

    // Criterion: Outer loop must not have any outer blocks
    if (outer_loop_.root().size() != 1) {
        return false;
    }
    if (&outer_loop_.root().at(0) != &inner_loop_) {
        return false;
    }

    // Criterion: Any of both loops is a map
    if (dyn_cast<structured_control_flow::Map*>(&outer_loop_) ||
        dyn_cast<structured_control_flow::Map*>(&inner_loop_)) {
        return reduction_buffers_supported(analysis_manager);
    }

    auto& users_analysis = analysis_manager.get<analysis::Users>();
    analysis::UsersView body_users(users_analysis, inner_loop_.root());
    if (!body_users.views().empty() || !body_users.moves().empty()) {
        // Views and moves may have complex semantics that we don't handle yet
        return false;
    }

    // For-For: check legality using dependence delta sets
    auto& lcd = analysis_manager.get<reordering::LoopCarriedDependencyAnalysis>();

    if (!lcd.available(outer_loop_) || !lcd.available(inner_loop_)) {
        return false;
    }

    std::string outer_indvar_name = outer_loop_.indvar()->get_name();
    std::string inner_indvar_name = inner_loop_.indvar()->get_name();

    // Pairs carried by the inner loop share the outer iteration, whose relative order interchange preserves.
    // Pairs carried by the outer loop (d_outer > 0) stay ordered iff d_inner >= 0.
    auto& outer_pairs = lcd.pairs(outer_loop_);

    std::unordered_set<std::string> flow_containers;
    for (auto& pair : outer_pairs) {
        if (pair.type == LOOP_CARRIED_DEPENDENCY_READ_WRITE) {
            flow_containers.insert(pair.writer->container());
        }
    }
    // Scalar temporaries without carried flow that are dead after the nest can be privatized.
    auto locals = users_analysis.locals(outer_loop_);
    auto is_private_scalar = [&](const std::string& container) {
        return !flow_containers.count(container) && locals.count(container) &&
               builder.subject().kind(container) == types::TypeID::Scalar;
    };
    // Reductions are associative and commutative, so any iteration order is valid.
    auto is_reduction = [&](const std::string& container) {
        for (auto& reduction : lcd.reductions(outer_loop_)) {
            if (reduction.container == container) {
                return true;
            }
        }
        // The outer body is exactly the inner loop, so an inner Reduce's accumulator is reduced over the whole nest.
        if (auto* reduce = dyn_cast<structured_control_flow::Reduce*>(&inner_loop_)) {
            for (auto& reduction : reduce->reductions()) {
                if (reduction.container == container) {
                    return true;
                }
            }
        }
        return false;
    };

    for (auto& pair : outer_pairs) {
        const auto& container = pair.writer->container();
        if (container == outer_indvar_name || container == inner_indvar_name) {
            continue;
        }
        auto& deltas = pair.deltas;
        if (deltas.empty) {
            continue;
        }
        if (is_reduction(container) || is_private_scalar(container)) {
            continue;
        }
        if (!is_inner_distance_nonneg(deltas, inner_indvar_name)) {
            return false;
        }
    }

    return reduction_buffers_supported(analysis_manager);
};

// Check affected GPU owners against the proposed nesting before changing the live graph.
bool LoopInterchange::reduction_buffers_supported(analysis::AnalysisManager& analysis_manager) const {
    auto& buffers = analysis_manager.get<tiles::ReductionBufferAnalysis>();
    if (buffers.affected_reductions(outer_loop_).empty()) {
        return true;
    }
    try {
        return buffers.supports_interchange(proposal(&analysis_manager));
    } catch (const InvalidSDFGException&) {
        return false;
    }
}

void LoopInterchange::apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    if (!reduction_buffers_supported(analysis_manager)) {
        throw InvalidSDFGException("LoopInterchange: proposed GPU reduction buffers are not representable");
    }
    auto& outer_scope = static_cast<structured_control_flow::Sequence&>(*outer_loop_.get_parent());
    auto& inner_scope = outer_loop_.root();

    int index = outer_scope.index(this->outer_loop_);

    // Add new outer and inner loops
    structured_control_flow::StructuredLoop* new_outer_loop = nullptr;
    structured_control_flow::StructuredLoop* new_inner_loop = nullptr;

    auto* inner_map = dyn_cast<structured_control_flow::Map*>(&inner_loop_);
    auto* outer_map = dyn_cast<structured_control_flow::Map*>(&outer_loop_);
    auto* inner_reduce = dyn_cast<structured_control_flow::Reduce*>(&inner_loop_);
    auto* outer_reduce = dyn_cast<structured_control_flow::Reduce*>(&outer_loop_);

    const auto geometry = proposal(&analysis_manager);

    bool dependent = !inner_map && !outer_map &&
                     (symbolic::uses(inner_loop_.init(), outer_loop_.indvar()->get_name()) ||
                      symbolic::uses(inner_loop_.condition(), outer_loop_.indvar()->get_name()));

    if (dependent) {
        auto outer_indvar = outer_loop_.indvar();
        auto inner_indvar = inner_loop_.indvar();
        auto new_outer_init = geometry.new_outer.init;
        auto new_outer_cond = geometry.new_outer.condition;
        auto new_inner_init = geometry.new_inner.init;
        auto new_inner_cond = geometry.new_inner.condition;

        if (inner_reduce) {
            new_outer_loop = &builder.add_reduce_after(
                outer_scope,
                this->outer_loop_,
                inner_indvar,
                new_outer_cond,
                new_outer_init,
                this->inner_loop_.update(),
                inner_reduce->reductions(),
                this->inner_loop_.schedule_type(),
                this->inner_loop_.debug_info()
            );
        } else {
            new_outer_loop = &builder.add_for_after(
                outer_scope,
                this->outer_loop_,
                inner_indvar,
                new_outer_cond,
                new_outer_init,
                this->inner_loop_.update(),
                this->inner_loop_.debug_info()
            );
        }

        if (outer_reduce) {
            new_inner_loop = &builder.add_reduce_after(
                inner_scope,
                this->inner_loop_,
                outer_indvar,
                new_inner_cond,
                new_inner_init,
                this->outer_loop_.update(),
                outer_reduce->reductions(),
                this->outer_loop_.schedule_type(),
                this->outer_loop_.debug_info()
            );
        } else {
            new_inner_loop = &builder.add_for_after(
                inner_scope,
                this->inner_loop_,
                outer_indvar,
                new_inner_cond,
                new_inner_init,
                this->outer_loop_.update(),
                this->outer_loop_.debug_info()
            );
        }
    } else {
        // Standard case: just swap loop headers
        if (inner_map) {
            new_outer_loop = &builder.add_map_after(
                outer_scope,
                this->outer_loop_,
                inner_map->indvar(),
                inner_map->condition(),
                inner_map->init(),
                inner_map->update(),
                inner_map->schedule_type(),
                this->inner_loop_.debug_info()
            );
        } else if (inner_reduce) {
            new_outer_loop = &builder.add_reduce_after(
                outer_scope,
                this->outer_loop_,
                this->inner_loop_.indvar(),
                this->inner_loop_.condition(),
                this->inner_loop_.init(),
                this->inner_loop_.update(),
                inner_reduce->reductions(),
                this->inner_loop_.schedule_type(),
                this->inner_loop_.debug_info()
            );
        } else {
            new_outer_loop = &builder.add_for_after(
                outer_scope,
                this->outer_loop_,
                this->inner_loop_.indvar(),
                this->inner_loop_.condition(),
                this->inner_loop_.init(),
                this->inner_loop_.update(),
                this->inner_loop_.debug_info()
            );
        }

        if (outer_map) {
            new_inner_loop = &builder.add_map_after(
                inner_scope,
                this->inner_loop_,
                outer_map->indvar(),
                outer_map->condition(),
                outer_map->init(),
                outer_map->update(),
                outer_map->schedule_type(),
                this->outer_loop_.debug_info()
            );
        } else if (outer_reduce) {
            new_inner_loop = &builder.add_reduce_after(
                inner_scope,
                this->inner_loop_,
                this->outer_loop_.indvar(),
                this->outer_loop_.condition(),
                this->outer_loop_.init(),
                this->outer_loop_.update(),
                outer_reduce->reductions(),
                this->outer_loop_.schedule_type(),
                this->outer_loop_.debug_info()
            );
        } else {
            new_inner_loop = &builder.add_for_after(
                inner_scope,
                this->inner_loop_,
                this->outer_loop_.indvar(),
                this->outer_loop_.condition(),
                this->outer_loop_.init(),
                this->outer_loop_.update(),
                this->outer_loop_.debug_info()
            );
        }
    }

    // Schedules travel with the loop headers, but nest annotations describe the nest and stay on its outermost loop.
    {
        auto outer_schedule = new_outer_loop->schedule_type();
        structured_control_flow::ScheduleType_NestAnnotations::strip(outer_schedule);
        structured_control_flow::ScheduleType_NestAnnotations::copy(this->outer_loop_.schedule_type(), outer_schedule);
        builder.update_schedule_type(*new_outer_loop, outer_schedule, false);

        auto inner_schedule = new_inner_loop->schedule_type();
        structured_control_flow::ScheduleType_NestAnnotations::strip(inner_schedule);
        structured_control_flow::ScheduleType_NestAnnotations::copy(this->inner_loop_.schedule_type(), inner_schedule);
        builder.update_schedule_type(*new_inner_loop, inner_schedule, false);
    }

    // Insert inner loop body into new inner loop
    builder.move_children(this->inner_loop_.root(), new_inner_loop->root());

    // Insert outer loop body into new outer loop
    builder.move_children(this->outer_loop_.root(), new_outer_loop->root());

    // Remove old loops
    builder.remove_child(new_outer_loop->root(), 0);
    builder.remove_child(outer_scope, index);

    // The new loops took the old ones' place and hold all that changed.
    analysis_manager.invalidate_all(*new_outer_loop);
    applied_ = true;
    new_outer_loop_ = new_outer_loop;
    new_inner_loop_ = new_inner_loop;
};

void LoopInterchange::to_json(nlohmann::json& j) const {
    j["transformation_type"] = this->name();
    j["parameters"] = nlohmann::json::object();

    serializer::JSONSerializer ser_flat(false);
    j["subgraph"] = nlohmann::json::object();
    j["subgraph"]["0"] = nlohmann::json::object();
    ser_flat.serialize_node(j["subgraph"]["0"], this->outer_loop_);

    j["subgraph"]["1"] = nlohmann::json::object();
    ser_flat.serialize_node(j["subgraph"]["1"], this->inner_loop_);
};

LoopInterchange LoopInterchange::from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) {
    auto outer_loop_id = desc["subgraph"]["0"]["element_id"].get<size_t>();
    auto inner_loop_id = desc["subgraph"]["1"]["element_id"].get<size_t>();
    auto outer_element = builder.find_element_by_id(outer_loop_id);
    auto inner_element = builder.find_element_by_id(inner_loop_id);
    if (outer_element == nullptr) {
        throw ::sdfg::transformations::InvalidTransformationDescriptionException(
            "Element with ID " + std::to_string(outer_loop_id) + " not found."
        );
    }
    if (inner_element == nullptr) {
        throw ::sdfg::transformations::InvalidTransformationDescriptionException(
            "Element with ID " + std::to_string(inner_loop_id) + " not found."
        );
    }
    auto outer_loop = dyn_cast<structured_control_flow::StructuredLoop*>(outer_element);
    if (outer_loop == nullptr) {
        throw ::sdfg::transformations::InvalidTransformationDescriptionException(
            "Element with ID " + std::to_string(outer_loop_id) + " is not a StructuredLoop."
        );
    }
    auto inner_loop = dyn_cast<structured_control_flow::StructuredLoop*>(inner_element);
    if (inner_loop == nullptr) {
        throw ::sdfg::transformations::InvalidTransformationDescriptionException(
            "Element with ID " + std::to_string(inner_loop_id) + " is not a StructuredLoop."
        );
    }

    return LoopInterchange(*outer_loop, *inner_loop);
};

structured_control_flow::StructuredLoop* LoopInterchange::new_outer_loop() const {
    if (!applied_) {
        throw ::sdfg::transformations::
            InvalidTransformationDescriptionException("Transformation has not been applied yet.");
    }
    return new_outer_loop_;
};

structured_control_flow::StructuredLoop* LoopInterchange::new_inner_loop() const {
    if (!applied_) {
        throw ::sdfg::transformations::
            InvalidTransformationDescriptionException("Transformation has not been applied yet.");
    }
    return new_inner_loop_;
};

} // namespace transformations
} // namespace reordering
} // namespace sdfg
