#pragma once

#include "docc/symbolic/indexing/multi_index.h"
#include "sdfg/symbolic/assumptions.h"
#include "sdfg/symbolic/extreme_values.h"

namespace docc {
namespace symbolic {
namespace indexing {

struct DelinearizeResult {
    MultiIndex indices;
    std::vector<Expression> dimensions;
    bool success;
};

/**
 * @brief Recover multidimensional indices and inner dimension sizes from a linear index.
 *
 * For example, `i*N + j` may be delinearized into indices `[i, j]` and
 * dimensions `[N]`. The leading dimension is not inferred. The result is
 * conditional on the supplied assumptions and reports whether inference succeeded.
 *
 * Based on "Optimistic Delinearization of Parametrically Sized Arrays":
 * https://dl.acm.org/doi/10.1145/2751205.2751248
 */
DelinearizeResult delinearize(const Expression& expr, const sdfg::symbolic::Assumptions& assums);

/// Reuse bounds and delinearization memoization across calls for the same assumptions.
DelinearizeResult delinearize(const Expression& expr, sdfg::symbolic::AssumptionsBounds& bounds);

} // namespace indexing
} // namespace symbolic
} // namespace docc
