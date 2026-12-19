#include "sdfg/passes/dataflow/memlet_simplification.h"

#include <algorithm>
#include <optional>
#include <vector>

#include "sdfg/data_flow/data_flow_graph.h"
#include "sdfg/data_flow/memlet.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/visitor/structured_sdfg_visitor.h"

namespace sdfg {
namespace passes {

namespace {

/// The arguments of @p expr if it is a call of the integer function @p name with two arguments.
std::optional<std::pair<symbolic::Expression, symbolic::Expression>>
parse_call(const symbolic::Expression& expr, const std::string& name) {
    if (!SymEngine::is_a<SymEngine::FunctionSymbol>(*expr)) {
        return std::nullopt;
    }
    auto& function = SymEngine::down_cast<const SymEngine::FunctionSymbol&>(*expr);
    auto args = function.get_args();
    if (function.get_name() != name || args.size() != 2) {
        return std::nullopt;
    }
    return std::make_pair(args[0], args[1]);
}

/**
 * @brief A term of a mixed-radix decomposition of the base: coefficient * ((base / divisor) % modulus)
 *
 * The divisor is 1 for the innermost digit; the outermost has no modulus (null).
 */
struct Digit {
    symbolic::Expression coefficient;
    symbolic::Expression divisor;
    symbolic::Expression modulus;
};

/// @p atom as a digit of @p base with coefficient @p coefficient: base, idiv(base, d), imod(base, m) or
/// imod(idiv(base, d), m), d and m free of the base.
std::optional<Digit>
parse_digit(const symbolic::Expression& coefficient, symbolic::Expression atom, const symbolic::Symbol& base) {
    Digit digit{coefficient, symbolic::one(), SymEngine::null};
    if (auto mod = parse_call(atom, "imod")) {
        if (symbolic::uses(mod->second, base)) {
            return std::nullopt;
        }
        digit.modulus = mod->second;
        atom = mod->first;
    }
    if (auto div = parse_call(atom, "idiv")) {
        if (symbolic::uses(div->second, base)) {
            return std::nullopt;
        }
        digit.divisor = div->second;
        atom = div->first;
    }
    if (!symbolic::eq(atom, base)) {
        return std::nullopt;
    }
    return digit;
}

bool equal(const symbolic::Expression& a, const symbolic::Expression& b) {
    return symbolic::eq(symbolic::expand(symbolic::sub(a, b)), symbolic::zero());
}

} // anonymous namespace

MemletSimplification::
    MemletSimplification(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager)
    : visitor::NonStoppingStructuredSDFGVisitor(builder, analysis_manager) {
}

std::optional<symbolic::Expression> MemletSimplification::
    simplify_index(const symbolic::Expression& expr, const symbolic::Symbol& base) {
    auto expanded = symbolic::expand(expr);
    std::vector<symbolic::Expression> terms;
    if (SymEngine::is_a<SymEngine::Add>(*expanded)) {
        for (auto& arg : expanded->get_args()) {
            terms.push_back(arg);
        }
    } else {
        terms.push_back(expanded);
    }

    // Each term is either free of the base or a coefficient free of it times one digit of it.
    symbolic::Expression rest = symbolic::zero();
    std::vector<Digit> digits;
    for (auto& term : terms) {
        if (!symbolic::uses(term, base)) {
            rest = symbolic::add(rest, term);
            continue;
        }
        std::vector<symbolic::Expression> factors;
        if (SymEngine::is_a<SymEngine::Mul>(*term)) {
            for (auto& arg : term->get_args()) {
                factors.push_back(arg);
            }
        } else {
            factors.push_back(term);
        }
        symbolic::Expression coefficient = symbolic::one();
        symbolic::Expression atom = SymEngine::null;
        for (auto& factor : factors) {
            if (!symbolic::uses(factor, base)) {
                coefficient = symbolic::mul(coefficient, factor);
            } else if (atom.is_null()) {
                atom = factor;
            } else {
                return std::nullopt;
            }
        }
        auto digit = parse_digit(coefficient, atom, base);
        if (!digit) {
            return std::nullopt;
        }
        digits.push_back(*digit);
    }
    if (digits.empty()) {
        return std::nullopt;
    }

    // The digits must chain from the innermost (divisor 1) outwards, each divisor the product of the moduli inside
    // it, each coefficient a common factor times its divisor, up to one without modulus: their sum is the base times
    // the factor (mixed-radix decomposition of a non-negative base).
    auto innermost = std::ranges::find_if(digits, [](auto& digit) {
        return equal(digit.divisor, symbolic::one());
    });
    if (innermost == digits.end()) {
        return std::nullopt;
    }
    auto factor = innermost->coefficient;
    symbolic::Expression divisor = symbolic::one();
    std::vector<bool> used(digits.size(), false);
    for (size_t chained = 0; chained < digits.size(); ++chained) {
        auto next = std::ranges::find_if(digits, [&](auto& digit) {
            return !used[&digit - digits.data()] && equal(digit.divisor, divisor);
        });
        if (next == digits.end() || !equal(next->coefficient, symbolic::mul(factor, divisor))) {
            return std::nullopt;
        }
        used[next - digits.begin()] = true;
        if (next->modulus.is_null()) {
            if (chained + 1 != digits.size()) {
                return std::nullopt;
            }
            return symbolic::add(symbolic::mul(factor, base), rest);
        }
        divisor = symbolic::mul(divisor, next->modulus);
    }
    // The outermost digit keeps its modulus: the sum only reconstructs the base modulo the product of the moduli.
    return std::nullopt;
}

bool MemletSimplification::accept(structured_control_flow::Map& map) {
    // Only process Maps in loop normal form (init=0, stride=1)
    if (!map.is_loop_normal_form()) {
        return false;
    }

    auto indvar = map.indvar();
    bool applied = false;

    // Walk immediate blocks in the map's body
    auto& body = map.root();
    std::list<structured_control_flow::ControlFlowNode*> queue = {&body};
    while (!queue.empty()) {
        auto* current = queue.front();
        queue.pop_front();


        if (auto* block = dyn_cast<structured_control_flow::Block*>(current)) {
            // Process all memlets in this block
            auto& dfg = block->dataflow();
            for (auto& memlet : dfg.edges()) {
                auto subset = memlet.subset();
                bool simplified = false;
                for (auto& dimension : subset) {
                    auto simple = simplify_index(dimension, indvar);
                    if (simple && !symbolic::eq(*simple, symbolic::expand(dimension))) {
                        dimension = *simple;
                        simplified = true;
                    }
                }
                if (simplified) {
                    memlet.set_subset(subset);
                    applied = true;
                }
            }
        } else if (auto* seq = dyn_cast<structured_control_flow::Sequence*>(current)) {
            // Add children of sequences to the queue
            for (size_t i = 0; i < seq->size(); ++i) {
                queue.push_back(&seq->at(i));
            }
        } else if (auto* if_stmt = dyn_cast<structured_control_flow::IfElse*>(current)) {
            // Add branches of if statements to the queue
            for (size_t i = 0; i < if_stmt->size(); ++i) {
                queue.push_back(&if_stmt->at(i).first);
            }
        }
    }

    return applied;
}

} // namespace passes
} // namespace sdfg
