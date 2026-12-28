#pragma once

#include <cstdint>
#include <optional>

#include "docc/symbolic/basic.h"

namespace docc {
namespace symbolic {
namespace loops {

/// A loop domain with an induction variable, initial value, condition and update.
struct Domain {
    Symbol indvar;
    Expression init;
    Condition condition;
    Expression update;
};

/// Return the nonzero constant stride of the update, or nullopt if unsupported.
std::optional<int64_t> constant_stride(const Domain& domain);

/// Return a necessary exclusive upper or lower bound from the condition, or null if unavailable.
Expression upper_bound(const Domain& domain);
Expression lower_bound(const Domain& domain);

/**
 * Return the exclusive bound in the direction of the stride when it describes
 * the whole loop, or null if the remaining conditions cannot be proved redundant.
 *
 * Symbols other than the induction variable must remain invariant during the loop.
 * As with other symbolic arithmetic, intermediate values must be representable.
 */
Expression canonical_bound(const Domain& domain);

/// Return the exact trip count, or null if the domain cannot be canonicalized.
Expression num_iterations(const Domain& domain);

} // namespace loops
} // namespace symbolic
} // namespace docc
