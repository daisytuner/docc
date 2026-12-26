/**
 * @file symbolic.h
 * @brief Symbolic system for integer-based symbol analysis
 *
 * This file defines the symbolic system used throughout sdfglib.
 * Symbolic expressions form the basis of the IR and are used to represent:
 * - Address calculations in memlets
 * - Loop iteration variables and bounds (indvar, bounds)
 * - Conditional expressions in if-else statements (conditions)
 *
 * ## Symbolic System
 *
 * Symbolic expressions are functions of symbols, constants, and other symbolic expressions.
 * The system is thereby constrained to the representation of integer-like symbols:
 * - Every constant integer is a symbolic expression.
 * - Every container declared as an integer is a symbol.
 * - Every pointer declared in the SDFG system is a symbol.
 * - Arithmetic operations (+, -, *, /, %, min, max, abs, pow) on symbolic expressions yield new symbolic expressions.
 *
 * ## Examples
 *
 * Creating symbols and expressions:
 * @code
 * auto x = symbolic::symbol("x");
 * auto y = symbolic::symbol("y");
 * auto expr = symbolic::add(symbolic::mul(x, symbolic::integer(2)), y);  // 2*x + y
 * @endcode
 *
 * Building conditions:
 * @code
 * auto cond = symbolic::And(symbolic::Ge(x, symbolic::zero()), symbolic::Lt(x, symbolic::integer(10)));
 * @endcode
 *
 * @see assumptions.h for information on reasoning about symbol bounds and evolution
 * @see sets.h for integer set operations and disjointness checking
 */

#pragma once

#include <optional>

#include <symengine/add.h>
#include <symengine/basic.h>
#include <symengine/dict.h>
#include <symengine/integer.h>
#include <symengine/logic.h>
#include <symengine/mul.h>
#include <symengine/nan.h>
#include <symengine/real_double.h>
#include <symengine/simplify.h>
#include <symengine/symbol.h>

#include <unordered_map>
#include "docc/symbolic/conditions/operations.h"
#include "docc/symbolic/expressions/casts.h"
#include "docc/symbolic/expressions/operations.h"
#include "docc/symbolic/expressions/runtime.h"
#include "symengine/functions.h"
#include "symengine/subs.h"

namespace sdfg {

namespace symbolic {

/**
 * @defgroup symbolic_types Symbolic Type Definitions
 * @brief Core type definitions for symbolic expressions
 * @{
 */

/** @brief Reference-counted pointer to a SymEngine Symbol */
using ::docc::symbolic::Symbol;

/** @brief Reference-counted pointer to a SymEngine Number */
typedef SymEngine::RCP<const SymEngine::Number> Number;

/** @brief Reference-counted pointer to a SymEngine Integer constant */
typedef SymEngine::RCP<const SymEngine::Integer> Integer;

/** @brief Reference-counted pointer to a SymEngine Infinity value */
typedef SymEngine::RCP<const SymEngine::Infty> Infty;

/** @brief Reference-counted pointer to a symbolic expression (SymEngine Basic) */
using ::docc::symbolic::Expression;

/** @brief Reference-counted pointer to a boolean condition expression */
using ::docc::symbolic::Condition;

using ::docc::symbolic::conditions::__false__;
using ::docc::symbolic::conditions::__true__;
using ::docc::symbolic::conditions::And;
using ::docc::symbolic::conditions::Eq;
using ::docc::symbolic::conditions::Ge;
using ::docc::symbolic::conditions::Gt;
using ::docc::symbolic::conditions::is_false;
using ::docc::symbolic::conditions::is_true;
using ::docc::symbolic::conditions::Le;
using ::docc::symbolic::conditions::Lt;
using ::docc::symbolic::conditions::Ne;
using ::docc::symbolic::conditions::Not;
using ::docc::symbolic::conditions::Or;

using ::docc::symbolic::expressions::abs;
using ::docc::symbolic::expressions::add;
using ::docc::symbolic::expressions::bit_xor;
using ::docc::symbolic::expressions::ceil_count;
using ::docc::symbolic::expressions::ceil_div;
using ::docc::symbolic::expressions::div;
using ::docc::symbolic::expressions::floor_div;
using ::docc::symbolic::expressions::IModFunction;
using ::docc::symbolic::expressions::max;
using ::docc::symbolic::expressions::min;
using ::docc::symbolic::expressions::mod;
using ::docc::symbolic::expressions::mul;
using ::docc::symbolic::expressions::pow;
using ::docc::symbolic::expressions::sub;
using ::docc::symbolic::expressions::trunc_i32;
using ::docc::symbolic::expressions::TruncI32Function;
using ::docc::symbolic::expressions::zext_i64;
using ::docc::symbolic::expressions::ZExtI64Function;
using ::docc::symbolic::expressions::runtime::dynamic_sizeof;
using ::docc::symbolic::expressions::runtime::DynamicSizeOfFunction;
using ::docc::symbolic::expressions::runtime::has_dynamic_sizeof;
using ::docc::symbolic::expressions::runtime::malloc_usable_size;
using ::docc::symbolic::expressions::runtime::MallocUsableSizeFunction;

/** @brief Vector of symbolic expressions for multi-dimensional operations */
typedef std::vector<Expression> MultiExpression;

/** @brief Vector of symbols */
typedef std::vector<Symbol> SymbolVec;

/** @brief Ordered set of symbols */
typedef std::set<Symbol, SymEngine::RCPBasicKeyLess> SymbolSet;

/** @brief Map from symbols to expressions */
typedef std::unordered_map<Symbol, Expression, SymEngine::RCPBasicHash, SymEngine::RCPBasicKeyEq> SymbolMap;

/** @brief Vector of expressions */
typedef std::vector<Symbol> ExpressionVec;

/** @brief Ordered set of expressions */
typedef std::set<Expression, SymEngine::RCPBasicKeyLess> ExpressionSet;

/** @brief Map from expressions to expressions */
typedef std::unordered_map<Expression, Expression, SymEngine::RCPBasicHash, SymEngine::RCPBasicKeyEq> ExpressionMap;

typedef SymEngine::map_basic_basic ExpressionMapping;

/** @} */ // end of symbolic_types group

/**
 * @defgroup symbolic_creation Symbol and Constant Creation
 * @brief Functions for creating symbols and constant values
 * @{
 */

/**
 * @brief Creates a symbolic variable with the given name
 * @param name The name of the symbol (must not be "null", "NULL", or "nullptr")
 * @return A new Symbol with the specified name
 * @throws InvalidSDFGException if name is a reserved keyword
 *
 * @code
 * auto x = symbolic::symbol("x");
 * auto loop_bound = symbolic::symbol("N");
 * @endcode
 */
Symbol symbol(const std::string& name);

/**
 * @brief Creates an integer constant
 * @param value The integer value
 * @return An Integer constant expression
 *
 * @code
 * auto two = symbolic::integer(2);
 * auto negative = symbolic::integer(-5);
 * @endcode
 */
Integer integer(int64_t value);

/**
 * @brief Creates the integer constant 0
 * @return Zero as an Integer expression
 */
Integer zero();

/**
 * @brief Creates the integer constant 1
 * @return One as an Integer expression
 */
Integer one();

/**
 * @brief Creates a special null pointer symbol
 * @return A Symbol representing the null pointer
 *
 * In the symbolic system, pointers are interpreted as integers without dereferencing.
 * This function provides a special symbol to represent null pointer values.
 */
Symbol __nullptr__();

/**
 * @brief Checks if a symbol is the null pointer
 * @param symbol The symbol to check
 * @return true if the symbol represents a null pointer
 */
bool is_nullptr(const Symbol symbol);

/// Same as `is_nullptr(symbol(name))` without constructing a symbol.
bool is_nullptr(const std::string& name);

/**
 * @brief Checks if a symbol represents a pointer
 * @param symbol The symbol to check
 * @return true if the symbol is a pointer (currently equivalent to is_nullptr)
 */
bool is_pointer(const Symbol symbol);

/**
 * @brief Checks if a symbol is an NVIDIA GPU built-in variable
 * @param symbol The symbol to check
 * @return true if the symbol is threadIdx, blockIdx, blockDim, or gridDim in any dimension
 *
 * NVIDIA GPU built-in variables include threadIdx_{x,y,z}, blockIdx_{x,y,z},
 * blockDim_{x,y,z}, and gridDim_{x,y,z}.
 */
bool is_nv(const Symbol symbol);

/** @} */ // end of symbolic_creation group

/**
 * @defgroup symbolic_manipulation Expression Manipulation
 * @brief Functions for transforming and analyzing expressions
 *
 * These functions provide utilities for expanding, simplifying, and analyzing symbolic expressions.
 * They are essential for expression optimization and analysis.
 * @{
 */

/**
 * @brief Expands an expression algebraically
 * @param expr Expression to expand
 * @return Expanded form of the expression
 *
 * Performs algebraic expansion, such as distributing multiplications over additions.
 */
Expression expand(const Expression expr);

/**
 * @brief Factors an expression into a product of simpler terms
 * @param expr Expression to factor
 * @return Factored form of the expression
 *
 * Attempts to factor polynomials by finding integer roots via trial division
 * and detecting perfect squares. For example, x^2 - 4*x + 4 becomes (x - 2)^2.
 * Recurses into Mul and Pow sub-expressions.
 */
Expression factor(const Expression expr);

/**
 * @brief Simplifies an expression
 * @param expr Expression to simplify
 * @return Simplified form of the expression
 *
 * Applies simplification rules to reduce the expression to a canonical form.
 */
Expression simplify(const Expression expr);

/**
 * @brief Overapproximates an expression by resolving min/max to upper bounds
 * @param expr Expression to overapproximate
 * @return An expression that is >= the original for all symbol valuations
 *
 * Traverses the expression and replaces:
 * - min(a, b) with the argument that has the larger constant offset (upper bound of min)
 * - max(a, b) with the argument that has the larger constant offset (upper bound of max)
 *
 * This is useful for computing conservative upper bounds on working set sizes,
 * e.g. a tile extent of min(32, M - i_tile) overapproximates to 32.
 */
Expression overapproximate(const Expression expr);

/**
 * @brief The value of an expression that is a constant integer
 * @param expr Expression to read (can be null)
 * @return The value if @p expr expands to an integer that fits 64 bits, e.g. 2 for `2*(i + 1) - 2*i`
 */
std::optional<int64_t> constant(const Expression expr);

/// The additive terms of @p expr: its arguments if it is a sum, else @p expr itself.
MultiExpression summands(const Expression expr);

/// The integer factor of a term: 32 for `32*i`, the value of an integer literal, and 1 otherwise (e.g. `i/2`).
int64_t integer_coefficient(const Expression term);

/**
 * @brief Whether no term of @p expr has a fractional numeric factor, as `i/2 + 1` does
 *
 * Unlike is_integer_affine, non-affine terms such as `idiv(i, 3)` or `N*i` count too.
 */
bool has_integer_coefficients(const Expression expr);

/**
 * @brief Folds the `idiv(a, c)` and `imod(a, c)` with a positive literal `c` that need no symbol's value
 *
 * Folds them where every term of the expanded `a` is a multiple of `c`, or `a` is a literal, e.g.
 * `idiv(32*t + 32, 32)` to `t + 1` and `imod(64*t, 32)` to 0; `idiv(t, 32)` stays.
 */
Expression fold_integer_divisions(Expression expr);

/**
 * @brief Tests structural equality of two expressions
 * @param lhs First expression
 * @param rhs Second expression
 * @return true if the expressions are structurally equal
 */
bool eq(const Expression lhs, const Expression rhs);

/**
 * @brief Tests equality of expressions with null-safety
 * @param lhs First expression (can be null)
 * @param rhs Second expression (can be null)
 * @return true if expressions are equal; both null is considered equal
 *
 * This is a null-safe version of eq() where both inputs being null is also considered equal.
 */
bool null_safe_eq(const Expression lhs, const Expression rhs);

/**
 * @brief Tests if an expression uses a specific symbol
 * @param expr Expression to search
 * @param sym Symbol to look for
 * @return true if expr contains sym
 */
bool uses(const Expression expr, const Symbol sym);

/**
 * @brief Tests if an expression uses a symbol with a specific name
 * @param expr Expression to search
 * @param name Name of the symbol to look for
 * @return true if expr contains a symbol with the given name
 */
bool uses(const Expression expr, const std::string& name);

/**
 * @brief Extracts all symbols (atoms) from an expression
 * @param expr Expression to analyze
 * @return Set of all symbols appearing in the expression
 */
SymbolSet atoms(const Expression expr);

/**
 * @brief Checks if an expression contains a specific SymEngine type
 * @tparam T SymEngine type to search for
 * @param expr Expression to search
 * @return true if expr contains an instance of type T
 */
template<typename T>
inline bool has(const Expression expr) {
    for (auto& atom : SymEngine::atoms<T>(*expr)) {
        if (SymEngine::is_a<T>(*atom)) {
            return true;
        }
    }
    return false;
}

/**
 * @brief Finds all instances of a specific SymEngine type in an expression
 * @tparam T SymEngine type to search for
 * @param expr Expression to search
 * @return Set of all sub-expressions of type T
 */
template<typename T>
inline ExpressionSet find(const Expression expr) {
    ExpressionSet res;
    for (auto& atom : SymEngine::atoms<T>(*expr)) {
        if (SymEngine::is_a<T>(*atom)) {
            res.insert(atom);
        }
    }
    return res;
}

/**
 * @brief Extracts all multiplication operations from an expression
 * @param expr Expression to analyze
 * @return Set of multiplication sub-expressions
 */
ExpressionSet muls(const Expression expr);

/**
 * @brief Substitutes a sub-expression with another expression
 * @param expr Expression to perform substitution in
 * @param old_expr Sub-expression to replace
 * @param new_expr Expression to substitute
 * @return New expression with substitution applied
 *
 * @code
 * auto x = symbolic::symbol("x");
 * auto expr = symbolic::add(x, symbolic::integer(1));  // x + 1
 * auto result = symbolic::subs(expr, x, symbolic::integer(5));  // 5 + 1 = 6
 * @endcode
 */
Expression subs(const Expression expr, const Expression old_expr, const Expression new_expr);

/**
 * Bulk replacement
 */
inline Expression subs(const Expression expr, const symbolic::ExpressionMapping& replacements) {
    return SymEngine::subs(expr, replacements);
}

/**
 * @brief Substitutes a sub-expression in a condition
 * @param expr Condition to perform substitution in
 * @param old_expr Sub-expression to replace
 * @param new_expr Expression to substitute
 * @return New condition with substitution applied
 */
Condition subs(const Condition expr, const Expression old_expr, const Expression new_expr);

/**
 * Bulk replacement
 */
Condition subs(const Condition expr, const symbolic::ExpressionMapping& replacements);

bool substitute(ExpressionSet& set, const symbolic::ExpressionMapping& replacements);

MultiExpression substitute(const MultiExpression& vec, const symbolic::ExpressionMapping& replacements);

/**
 * @brief Computes the inverse of an expression with respect to a symbol
 * @param expr Expression to invert
 * @param symbol Symbol to solve for
 * @return Inverse expression, or null if inverse doesn't exist
 *
 * For an expression y = f(x), computes x = f^(-1)(y).
 */
Expression inverse(const Expression expr, const Symbol symbol);

/** @} */ // end of symbolic_manipulation group

/**
 * @defgroup symbolic_gpu GPU Built-in Symbols
 * @brief NVIDIA CUDA built-in variable symbols
 *
 * These functions provide access to NVIDIA GPU thread and block indexing symbols.
 * They are used when generating GPU code to reference thread/block indices and dimensions.
 * @{
 */

/** @brief Thread index in X dimension */
Symbol threadIdx_x();

/** @brief Thread index in Y dimension */
Symbol threadIdx_y();

/** @brief Thread index in Z dimension */
Symbol threadIdx_z();

/** @brief Block dimension (threads per block) in X */
Symbol blockDim_x();

/** @brief Block dimension (threads per block) in Y */
Symbol blockDim_y();

/** @brief Block dimension (threads per block) in Z */
Symbol blockDim_z();

/** @brief Block index in X dimension */
Symbol blockIdx_x();

/** @brief Block index in Y dimension */
Symbol blockIdx_y();

/** @brief Block index in Z dimension */
Symbol blockIdx_z();

/** @brief Grid dimension (blocks per grid) in X */
Symbol gridDim_x();

/** @brief Grid dimension (blocks per grid) in Y */
Symbol gridDim_y();

/** @brief Grid dimension (blocks per grid) in Z */
Symbol gridDim_z();

/** @} */ // end of symbolic_gpu group

/**
 * @defgroup symbolic_parsing Expression Parsing
 * @brief Functions for parsing string representations
 * @{
 */

/**
 * @brief Parses a string into a symbolic expression
 * @param expr_str String representation of an expression
 * @return Parsed symbolic expression
 *
 * Uses SymEngine's parser to convert string representations into symbolic expressions.
 *
 * @code
 * auto expr = symbolic::parse("2*x + y - 3");
 * @endcode
 */
Expression parse(const std::string& expr_str);

/** @} */ // end of symbolic_parsing group

} // namespace symbolic
} // namespace sdfg
