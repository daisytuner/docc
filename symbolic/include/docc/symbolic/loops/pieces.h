#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "docc/symbolic/expressions/pieces.h"
#include "docc/symbolic/loops/domain.h"

namespace docc::symbolic::loops {

struct ExpressionPiece {
    int64_t first;
    int64_t end;
    std::vector<expressions::MinMaxResolution> expressions;
};

/// Partition the positive-stride iteration lattice into consecutive runs on which
/// the specialized expressions are identical. Each [first,end) denotes only
/// values on the original lattice, not every integer in the interval.
///
/// Returns nullopt for unsupported or unrepresentable domains, null expressions,
/// or when the exact constant trip count exceeds max_iterations. An empty domain
/// yields an empty vector. Other symbols must remain invariant over the loop.
std::optional<std::vector<ExpressionPiece>>
partition_by_expressions(const Domain& domain, const std::vector<Expression>& expressions, size_t max_iterations);

} // namespace docc::symbolic::loops
