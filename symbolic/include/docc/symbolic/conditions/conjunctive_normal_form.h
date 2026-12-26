#pragma once

#include <exception>
#include <string>
#include <vector>

#include "docc/symbolic/basic.h"

namespace docc {
namespace symbolic {
namespace conditions {

/**
 * @class CNFException
 * @brief Exception thrown when CNF conversion fails
 *
 * This exception is thrown when a condition cannot be converted to CNF,
 * typically due to unsupported operations or malformed expressions.
 */
class CNFException : public std::exception {
public:
    CNFException(const std::string& message) : message_(message) {
    }
    const char* what() const noexcept override {
        return message_.c_str();
    }

private:
    std::string message_;
};

/**
 * @brief Conjunctive Normal Form representation
 *
 * A CNF is represented as a vector of clauses, where each clause is a vector
 * of conditions (literals). The overall expression is the AND of all clauses,
 * and each clause is the OR of its literals.
 *
 * Example: [[A, B], [C, D], [E]] represents (A OR B) AND (C OR D) AND E
 */
typedef std::vector<std::vector<Condition>> CNF;

/**
 * @brief Convert a condition to conjunctive normal form
 *
 * @param cond The condition to convert
 * @return The conjunctive normal form of the condition
 * @throws CNFException if the condition cannot be converted to CNF
 *
 * Converts a boolean condition into CNF by applying logical equivalences and
 * distribution laws. The result is a standardized form that can be used for
 * further analysis or optimization.
 *
 * @code
 * // Convert (A AND B) OR C to CNF
 * auto cnf = conjunctive_normal_form(condition);
 * // Result: (A OR C) AND (B OR C)
 * @endcode
 */
CNF conjunctive_normal_form(const Condition cond);

/**
 * @brief Check if a disjunctive clause is a tautology
 *
 * @param clause The clause to check, represented as a vector of conditions (literals)
 * @return true if the clause is a tautology, false otherwise
 */
bool is_tautology(const std::vector<Condition>& clause);

} // namespace conditions
} // namespace symbolic
} // namespace docc
