#include "docc/symbolic/conditions/bounds.h"
#include "docc/symbolic/conditions/operations.h"
#include "sdfg/symbolic/symbolic.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace c = docc::symbolic::conditions;
namespace s = sdfg::symbolic;

namespace {

int64_t evaluate(const s::Expression& expression) {
    if (SymEngine::is_a<SymEngine::Integer>(*expression)) {
        return SymEngine::down_cast<const SymEngine::Integer&>(*expression).as_int();
    }
    const auto args = expression->get_args();
    if (SymEngine::is_a<SymEngine::Add>(*expression)) {
        int64_t value = 0;
        for (const auto& arg : args) {
            value += evaluate(arg);
        }
        return value;
    }
    if (SymEngine::is_a<SymEngine::Mul>(*expression)) {
        int64_t value = 1;
        for (const auto& arg : args) {
            value *= evaluate(arg);
        }
        return value;
    }
    if (SymEngine::is_a<SymEngine::Min>(*expression) || SymEngine::is_a<SymEngine::Max>(*expression)) {
        int64_t value = evaluate(args.front());
        for (const auto& arg : args) {
            value = SymEngine::is_a<SymEngine::Min>(*expression) ? std::min(value, evaluate(arg))
                                                                 : std::max(value, evaluate(arg));
        }
        return value;
    }
    if (SymEngine::is_a<SymEngine::FunctionSymbol>(*expression) &&
        SymEngine::down_cast<const SymEngine::FunctionSymbol&>(*expression).get_name() == "idiv") {
        return evaluate(args[0]) / evaluate(args[1]);
    }
    ADD_FAILURE() << "Unexpected expression: " << *expression;
    return 0;
}

int64_t at(const s::Expression& expression, const s::Symbol& variable, int64_t value) {
    return evaluate(SymEngine::subs(expression, {{variable, s::integer(value)}}));
}

void expect_same(const s::Expression& actual, const s::Expression& expected) {
    EXPECT_TRUE(SymEngine::eq(*actual, *expected)) << *actual << " != " << *expected;
}

} // namespace

TEST(ConditionBoundsTest, EnumeratesSignedNumeratorsAndCoefficients) {
    auto x = s::symbol("x");
    auto n = s::symbol("n");
    for (int64_t coefficient : {-5, -3, -2, -1, 1, 2, 3, 5}) {
        auto lhs = s::mul(s::integer(coefficient), x);
        for (bool strict : {false, true}) {
            auto condition = strict ? c::Lt(lhs, n) : c::Le(lhs, n);
            auto bounds = c::extract_bounds(condition, x);
            ASSERT_TRUE(c::is_true(bounds.residual));
            ASSERT_EQ(bounds.lower.has_value(), coefficient < 0);
            ASSERT_EQ(bounds.upper.has_value(), coefficient > 0);
            const auto& bound = coefficient < 0 ? *bounds.lower : *bounds.upper;
            EXPECT_EQ(s::atoms(bound).count(x), 0);
            for (int64_t numerator = -12; numerator <= 12; ++numerator) {
                const int64_t b = at(bound, n, numerator);
                for (int64_t value = -15; value <= 15; ++value) {
                    SCOPED_TRACE(
                        ::testing::Message()
                        << "coefficient=" << coefficient << " strict=" << strict << " n=" << numerator << " x=" << value
                    );
                    bool original = strict ? coefficient * value < numerator : coefficient * value <= numerator;
                    bool reconstructed = coefficient < 0 ? b <= value : value <= b;
                    EXPECT_EQ(original, reconstructed);
                }
            }
        }
    }
}

TEST(ConditionBoundsTest, CombinesBoundsWithVariableOnBothSides) {
    auto x = s::symbol("x");
    auto n = s::symbol("n");
    // 2*x + 1 <= x + n, and x + n < -2*x.
    auto first = c::Le(s::add(s::mul(s::integer(2), x), s::one()), s::add(x, n));
    auto second = c::Lt(s::add(x, n), s::mul(s::integer(-2), x));
    auto condition = c::
        And(c::And(first, second),
            c::And(c::And(c::Ge(x, s::integer(-4)), c::Ge(x, s::sub(n, s::integer(5)))), c::Le(x, s::integer(8))));
    auto bounds = c::extract_bounds(condition, x);
    ASSERT_TRUE(bounds.lower);
    ASSERT_TRUE(bounds.upper);
    ASSERT_TRUE(c::is_true(bounds.residual));
    EXPECT_EQ(s::atoms(*bounds.lower).count(x), 0);
    EXPECT_EQ(s::atoms(*bounds.upper).count(x), 0);
    for (int64_t nv = -9; nv <= 9; ++nv) {
        auto lower = at(*bounds.lower, n, nv);
        auto upper = at(*bounds.upper, n, nv);
        for (int64_t xv = -12; xv <= 12; ++xv) {
            bool original = 2 * xv + 1 <= xv + nv && xv + nv < -2 * xv && xv >= -4 && xv >= nv - 5 && xv <= 8;
            EXPECT_EQ(original, lower <= xv && xv <= upper) << "n=" << nv << " x=" << xv;
        }
    }
}

TEST(ConditionBoundsTest, UnitCoefficientsSimplifySymbolicBounds) {
    auto x = s::symbol("x");
    auto n = s::symbol("n");
    auto bounds = c::extract_bounds(c::Ge(x, n), x);
    ASSERT_TRUE(bounds.lower);
    expect_same(*bounds.lower, n);

    bounds = c::extract_bounds(c::Lt(x, s::sub(n, s::integer(3))), x);
    ASSERT_TRUE(bounds.upper);
    expect_same(*bounds.upper, s::sub(n, s::integer(4)));
}

TEST(ConditionBoundsTest, PreservesUnsupportedAndIndependentClauses) {
    auto x = s::symbol("x");
    auto y = s::symbol("y");
    auto independent = c::Lt(y, s::integer(7));
    auto nonlinear = c::Le(s::mul(x, x), y);
    auto disjunction = c::Or(c::Lt(x, s::integer(1)), c::Gt(x, s::integer(3)));
    auto equality = c::Eq(x, y);
    auto unsupported = c::And(c::And(independent, nonlinear), c::And(disjunction, equality));
    auto condition = c::And(unsupported, c::Ge(x, s::integer(-2)));
    auto bounds = c::extract_bounds(condition, x);
    ASSERT_TRUE(bounds.lower);
    EXPECT_FALSE(bounds.upper);
    expect_same(*bounds.lower, s::integer(-2));
    expect_same(bounds.residual, unsupported);

    auto independent_only = c::extract_bounds(independent, x);
    EXPECT_FALSE(independent_only.lower);
    EXPECT_FALSE(independent_only.upper);
    expect_same(independent_only.residual, independent);

    auto canceled = c::Le(s::add(x, y), s::add(x, s::one()));
    auto canceled_bounds = c::extract_bounds(canceled, x);
    EXPECT_FALSE(canceled_bounds.lower);
    EXPECT_FALSE(canceled_bounds.upper);
    expect_same(canceled_bounds.residual, canceled);

    auto false_bounds = c::extract_bounds(c::__false__(), x);
    EXPECT_FALSE(false_bounds.lower);
    EXPECT_FALSE(false_bounds.upper);
    EXPECT_TRUE(c::is_false(false_bounds.residual));
}

TEST(ConditionBoundsTest, RejectsUnsafeDecompositions) {
    auto x = s::symbol("x");
    auto y = s::symbol("y");
    auto min_coefficient = c::Le(s::mul(s::integer(std::numeric_limits<int64_t>::min()), x), y);
    auto symbolic_coefficient = c::Le(s::mul(x, y), s::one());
    auto opaque_target = c::Le(s::add(x, s::div(x, s::integer(2))), y);
    auto reserved = s::symbol("__daisy_constant__");
    auto reserved_condition = c::Le(s::add(reserved, y), s::one());
    for (const auto& condition : {min_coefficient, symbolic_coefficient, opaque_target}) {
        auto bounds = c::extract_bounds(condition, x);
        EXPECT_FALSE(bounds.lower);
        EXPECT_FALSE(bounds.upper);
        expect_same(bounds.residual, condition);
    }
    auto bounds = c::extract_bounds(reserved_condition, reserved);
    EXPECT_FALSE(bounds.lower);
    EXPECT_FALSE(bounds.upper);
    expect_same(bounds.residual, reserved_condition);
}

TEST(ConditionBoundsTest, RejectsNullInputs) {
    s::Condition null_condition = SymEngine::null;
    s::Symbol null_symbol = SymEngine::null;
    EXPECT_THROW(c::extract_bounds(null_condition, s::symbol("x")), std::invalid_argument);
    EXPECT_THROW(c::extract_bounds(c::__true__(), null_symbol), std::invalid_argument);
}
