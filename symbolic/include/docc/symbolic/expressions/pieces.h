#pragma once

#include <cstdint>

#include "docc/symbolic/basic.h"

namespace docc::symbolic::expressions {

struct MinMaxResolution {
    Expression expression;
    bool complete;
};

/// Specialize decidable min/max nodes at variable=value, retaining symbolic operands.
/// Undecidable nodes are preserved and make complete false. Null inputs throw.
MinMaxResolution resolve_min_max_at(const Expression& expression, const Symbol& variable, int64_t value);

} // namespace docc::symbolic::expressions
