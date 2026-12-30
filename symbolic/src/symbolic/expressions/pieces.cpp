#include "docc/symbolic/expressions/pieces.h"

#include <stdexcept>
#include <vector>

#include "sdfg/symbolic/symbolic.h"

namespace docc::symbolic::expressions {
namespace {

namespace sym = ::sdfg::symbolic;

MinMaxResolution resolve(const Expression& expression, const Symbol& variable, int64_t value) {
    const bool is_min = SymEngine::is_a<SymEngine::Min>(*expression);
    const bool is_max = SymEngine::is_a<SymEngine::Max>(*expression);
    const auto args = expression->get_args();
    if (args.empty()) {
        return {expression, true};
    }

    std::vector<MinMaxResolution> children;
    children.reserve(args.size());
    bool complete = true;
    for (const auto& arg : args) {
        children.push_back(resolve(arg, variable, value));
        complete = complete && children.back().complete;
    }
    if (is_min || is_max) {
        size_t best = 0;
        bool decided = true;
        for (size_t i = 1; i < children.size(); ++i) {
            auto difference =
                sym::subs(sym::sub(children[i].expression, children[best].expression), variable, sym::integer(value));
            auto comparison = sym::constant(difference);
            if (!comparison) {
                decided = false;
                break;
            }
            if (is_min ? *comparison < 0 : *comparison > 0) {
                best = i;
            }
        }
        if (decided) {
            return children[best];
        }
        auto result = children.front().expression;
        for (size_t i = 1; i < children.size(); ++i) {
            result = is_min ? sym::min(result, children[i].expression) : sym::max(result, children[i].expression);
        }
        return {result, false};
    }
    auto result = expression;
    for (size_t i = 0; i < args.size(); ++i) {
        if (!sym::eq(args[i], children[i].expression)) {
            result = sym::subs(result, args[i], children[i].expression);
        }
    }
    return {result, complete};
}

} // namespace

MinMaxResolution resolve_min_max_at(const Expression& expression, const Symbol& variable, int64_t value) {
    if (expression.is_null() || variable.is_null()) {
        throw std::invalid_argument("resolve_min_max_at requires an expression and variable");
    }
    return resolve(expression, variable, value);
}

} // namespace docc::symbolic::expressions
