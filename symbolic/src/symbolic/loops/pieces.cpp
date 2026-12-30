#include "docc/symbolic/loops/pieces.h"

#include <limits>

#include "sdfg/symbolic/symbolic.h"

namespace docc::symbolic::loops {
namespace {

namespace sym = ::sdfg::symbolic;

bool same_expressions(
    const std::vector<expressions::MinMaxResolution>& left, const std::vector<expressions::MinMaxResolution>& right
) {
    for (size_t i = 0; i < left.size(); ++i) {
        if (left[i].complete != right[i].complete || !sym::eq(left[i].expression, right[i].expression)) {
            return false;
        }
    }
    return true;
}

} // namespace

std::optional<std::vector<ExpressionPiece>>
partition_by_expressions(const Domain& domain, const std::vector<Expression>& inputs, size_t max_iterations) {
    auto stride = constant_stride(domain);
    auto first = sym::constant(domain.init);
    auto count = sym::constant(num_iterations(domain));
    if (!stride || *stride <= 0 || !first || !count || *count < 0 || static_cast<uint64_t>(*count) > max_iterations) {
        return std::nullopt;
    }
    for (const auto& input : inputs) {
        if (input.is_null()) {
            return std::nullopt;
        }
    }
    std::vector<ExpressionPiece> pieces;
    auto value = *first;
    for (int64_t k = 0; k < *count; ++k) {
        if (value > std::numeric_limits<int64_t>::max() - *stride) {
            return std::nullopt;
        }
        auto end = value + *stride;
        std::vector<expressions::MinMaxResolution> specialized;
        specialized.reserve(inputs.size());
        for (const auto& input : inputs) {
            specialized.push_back(expressions::resolve_min_max_at(input, domain.indvar, value));
        }
        if (!pieces.empty() && same_expressions(pieces.back().expressions, specialized)) {
            pieces.back().end = end;
        } else {
            pieces.push_back({value, end, std::move(specialized)});
        }
        value = end;
    }
    return pieces;
}

} // namespace docc::symbolic::loops
