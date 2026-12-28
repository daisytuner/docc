#pragma once

#include <vector>

#include "docc/symbolic/basic.h"

namespace docc {
namespace symbolic {
namespace indexing {

/// Coordinate expressions for a multidimensional index.
using MultiIndex = std::vector<Expression>;

} // namespace indexing
} // namespace symbolic
} // namespace docc
