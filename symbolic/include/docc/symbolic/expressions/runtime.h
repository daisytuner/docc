#pragma once

#include <symengine/functions.h>
#include "docc/symbolic/basic.h"

namespace docc {
namespace symbolic {
namespace expressions {
namespace runtime {

/// Construct a placeholder for the dynamic size of a memory region.
Expression dynamic_sizeof(const Symbol symbol);

class DynamicSizeOfFunction : public SymEngine::FunctionSymbol {
public:
    explicit DynamicSizeOfFunction(const Symbol symbol) : FunctionSymbol("dynamic_sizeof", symbol) {
    }
};

/// Construct a query for the usable size of a malloc allocation.
Expression malloc_usable_size(const Symbol symbol);

class MallocUsableSizeFunction : public SymEngine::FunctionSymbol {
public:
    explicit MallocUsableSizeFunction(const Symbol symbol) : FunctionSymbol("malloc_usable_size", symbol) {
    }
};

/// Check whether an expression contains a dynamic_sizeof operation.
bool has_dynamic_sizeof(const Expression expr);

} // namespace runtime
} // namespace expressions
} // namespace symbolic
} // namespace docc
