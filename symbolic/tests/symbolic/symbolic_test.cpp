#include "sdfg/symbolic/symbolic.h"
#include "docc/symbolic/expressions/casts.h"
#include "docc/symbolic/expressions/operations.h"
#include "docc/symbolic/expressions/runtime.h"

#include <gtest/gtest.h>

#include <limits>
#include <type_traits>

using namespace sdfg;

TEST(SymbolicTest, ExpressionNamespacesRetainLegacyNames) {
    namespace expr = docc::symbolic::expressions;
    namespace runtime = docc::symbolic::expressions::runtime;
    static_assert(std::is_same_v<symbolic::IModFunction, expr::IModFunction>);
    static_assert(std::is_same_v<symbolic::ZExtI64Function, expr::ZExtI64Function>);
    static_assert(std::is_same_v<symbolic::TruncI32Function, expr::TruncI32Function>);
    static_assert(std::is_same_v<symbolic::DynamicSizeOfFunction, runtime::DynamicSizeOfFunction>);
    static_assert(std::is_same_v<symbolic::MallocUsableSizeFunction, runtime::MallocUsableSizeFunction>);
    EXPECT_EQ(&symbolic::add, &expr::add);
    EXPECT_EQ(&symbolic::sub, &expr::sub);
    EXPECT_EQ(&symbolic::mul, &expr::mul);
    EXPECT_EQ(&symbolic::div, &expr::div);
    EXPECT_EQ(&symbolic::floor_div, &expr::floor_div);
    EXPECT_EQ(&symbolic::ceil_div, &expr::ceil_div);
    EXPECT_EQ(&symbolic::ceil_count, &expr::ceil_count);
    EXPECT_EQ(&symbolic::min, &expr::min);
    EXPECT_EQ(&symbolic::max, &expr::max);
    EXPECT_EQ(&symbolic::abs, &expr::abs);
    EXPECT_EQ(&symbolic::mod, &expr::mod);
    EXPECT_EQ(&symbolic::bit_xor, &expr::bit_xor);
    EXPECT_EQ(&symbolic::pow, &expr::pow);
    EXPECT_EQ(&symbolic::zext_i64, &expr::zext_i64);
    EXPECT_EQ(&symbolic::trunc_i32, &expr::trunc_i32);
    EXPECT_EQ(&symbolic::dynamic_sizeof, &runtime::dynamic_sizeof);
    EXPECT_EQ(&symbolic::malloc_usable_size, &runtime::malloc_usable_size);
    EXPECT_EQ(&symbolic::has_dynamic_sizeof, &runtime::has_dynamic_sizeof);
}

TEST(SymbolicTest, ExpressionNamespacesConstructSpecialFunctions) {
    namespace expr = docc::symbolic::expressions;
    namespace runtime = docc::symbolic::expressions::runtime;
    auto x = SymEngine::symbol("x");
    auto extended = expr::zext_i64(x);
    auto truncated = expr::trunc_i32(x);
    EXPECT_EQ(extended->__str__(), "zext_i64(x)");
    EXPECT_EQ(truncated->__str__(), "trunc_i32(x)");
    EXPECT_FALSE(SymEngine::rcp_dynamic_cast<const symbolic::ZExtI64Function>(extended).is_null());
    EXPECT_FALSE(SymEngine::rcp_dynamic_cast<const symbolic::TruncI32Function>(truncated).is_null());
    auto size = runtime::dynamic_sizeof(x);
    EXPECT_EQ(size->__str__(), "dynamic_sizeof(x)");
    EXPECT_TRUE(runtime::has_dynamic_sizeof(expr::add(size, SymEngine::integer(1))));
    auto usable = runtime::malloc_usable_size(x);
    EXPECT_EQ(usable->__str__(), "malloc_usable_size(x)");
    EXPECT_FALSE(SymEngine::rcp_dynamic_cast<const symbolic::MallocUsableSizeFunction>(usable).is_null());
    EXPECT_FALSE(runtime::has_dynamic_sizeof(usable));
}

TEST(SymbolicTest, Symbols) {
    auto x = symbolic::symbol("x");
    EXPECT_EQ(x->get_name(), "x");
}

TEST(SymbolicTest, GpuBuiltinsUseSymbolicEquality) {
    for (const auto& builtin :
         {symbolic::threadIdx_x(),
          symbolic::threadIdx_y(),
          symbolic::threadIdx_z(),
          symbolic::blockIdx_x(),
          symbolic::blockIdx_y(),
          symbolic::blockIdx_z(),
          symbolic::blockDim_x(),
          symbolic::blockDim_y(),
          symbolic::blockDim_z(),
          symbolic::gridDim_x(),
          symbolic::gridDim_y(),
          symbolic::gridDim_z()}) {
        EXPECT_TRUE(symbolic::is_nv(builtin));
        EXPECT_TRUE(symbolic::is_nv(symbolic::symbol(builtin->get_name())));
        EXPECT_TRUE(symbolic::eq(symbolic::parse(builtin->get_name()), builtin));
    }
    EXPECT_FALSE(symbolic::is_nv(symbolic::symbol("threadIdx")));
    EXPECT_FALSE(symbolic::is_nv(symbolic::symbol("threadIdx.w")));
    EXPECT_FALSE(symbolic::is_nv(symbolic::symbol("ordinary_index")));
}

TEST(SymbolicTest, GpuBuiltinExpressionsRoundTrip) {
    auto expression = symbolic::
        add(symbolic::threadIdx_x(),
            symbolic::mul(symbolic::blockDim_x(), symbolic::add(symbolic::threadIdx_y(), symbolic::threadIdx_z())));
    expression = symbolic::add(expression, symbolic::symbol("__daisy_parse_gpu_0"));
    expression = symbolic::add(expression, symbolic::symbol("__daisy_parse_gpu__0"));
    EXPECT_TRUE(symbolic::eq(symbolic::parse(expression->__str__()), expression));
    EXPECT_TRUE(
        symbolic::eq(symbolic::parse("threadIdx.x + 1.5"), symbolic::add(symbolic::threadIdx_x(), symbolic::parse("1.5")))
    );
    EXPECT_TRUE(symbolic::eq(symbolic::parse("threadIdx_x"), symbolic::symbol("threadIdx_x")));
    EXPECT_THROW(symbolic::parse("threadIdx.xx"), SymEngine::SymEngineException);
}

TEST(SymbolicTest, IdentifiersNamedLikeConstantsParseAsSymbols) {
    for (auto name : {"e", "E", "pi", "I"}) {
        auto parsed = symbolic::parse(std::string(name) + " + j");
        EXPECT_TRUE(symbolic::eq(parsed, symbolic::add(symbolic::symbol(name), symbolic::symbol("j"))));
    }
}

TEST(SymbolicTest, Integers) {
    auto num = symbolic::integer(-2);
    EXPECT_EQ(num->as_int(), -2);

    num = symbolic::integer(2);
    EXPECT_EQ(num->as_int(), 2);

    auto zero = symbolic::zero();
    EXPECT_EQ(zero->as_int(), 0);

    auto one = symbolic::one();
    EXPECT_EQ(one->as_int(), 1);

    auto infty = SymEngine::Inf;
    EXPECT_TRUE(SymEngine::eq(*infty, *SymEngine::infty(1)));

    infty = SymEngine::NegInf;
    EXPECT_TRUE(SymEngine::eq(*infty, *SymEngine::infty(-1)));
}

TEST(SymbolicTest, Booleans) {
    auto boolean = symbolic::__true__();
    EXPECT_TRUE(symbolic::is_true(boolean));

    boolean = symbolic::__false__();
    EXPECT_TRUE(symbolic::is_false(boolean));
}

TEST(SymbolicTest, Pointers) {
    auto ptr = symbolic::__nullptr__();
    EXPECT_TRUE(symbolic::is_pointer(ptr));

    auto intptr = symbolic::symbol("123");
    EXPECT_TRUE(!symbolic::is_pointer(intptr));
}

TEST(SymbolicTest, LogicalExpressions) {
    auto x = symbolic::symbol("x");
    auto y = symbolic::symbol("y");

    auto cond = symbolic::And(symbolic::Eq(x, y), symbolic::Ne(x, symbolic::zero()));
    EXPECT_EQ(cond->__str__(), "And(0 != x, x == y)");

    cond = symbolic::Or(symbolic::Eq(x, y), symbolic::Ne(x, symbolic::zero()));
    EXPECT_EQ(cond->__str__(), "Or(0 != x, x == y)");

    cond = symbolic::Not(symbolic::Eq(x, y));
    EXPECT_EQ(cond->__str__(), "x != y");
}

TEST(SymbolicTest, ArithmeticExpressions) {
    auto x = symbolic::symbol("x");
    auto y = symbolic::symbol("y");

    auto expr = symbolic::add(x, y);
    EXPECT_EQ(expr->__str__(), "x + y");

    expr = symbolic::sub(x, y);
    EXPECT_EQ(expr->__str__(), "x - y");

    expr = symbolic::mul(x, y);
    EXPECT_EQ(expr->__str__(), "x*y");

    expr = symbolic::div(x, y);
    EXPECT_EQ(expr->__str__(), "idiv(x, y)");

    expr = symbolic::min(x, y);
    EXPECT_EQ(expr->__str__(), "min(x, y)");

    expr = symbolic::max(x, y);
    EXPECT_EQ(expr->__str__(), "max(x, y)");

    expr = symbolic::pow(x, y);
    EXPECT_EQ(expr->__str__(), "x**y");
}

TEST(SymbolicTest, eq) {
    auto x = symbolic::symbol("x");
    auto one = symbolic::one();
    auto num = symbolic::integer(1);

    EXPECT_TRUE(symbolic::eq(one, num));
    EXPECT_FALSE(symbolic::eq(one, x));
}

TEST(SymbolicTest, uses) {
    auto x = symbolic::symbol("x");
    auto y = symbolic::symbol("y");
    auto z = symbolic::symbol("z");

    auto expr = symbolic::add(x, y);
    EXPECT_TRUE(symbolic::uses(expr, x));
    EXPECT_TRUE(symbolic::uses(expr, y));
    EXPECT_FALSE(symbolic::uses(expr, z));
}

TEST(SymbolicTest, atoms) {
    auto x = symbolic::symbol("x");
    auto y = symbolic::symbol("y");
    auto z = symbolic::symbol("z");

    auto expr = symbolic::add(x, y);
    auto atoms = symbolic::atoms(expr);
    EXPECT_EQ(atoms.size(), 2);
    EXPECT_TRUE(atoms.find(x) != atoms.end());
    EXPECT_TRUE(atoms.find(y) != atoms.end());
    EXPECT_FALSE(atoms.find(z) != atoms.end());
}

TEST(SymbolicTest, subs) {
    auto x = symbolic::symbol("x");
    auto y = symbolic::symbol("y");
    auto z = symbolic::symbol("z");

    auto expr = symbolic::add(x, y);
    auto new_expr = symbolic::subs(expr, x, z);
    EXPECT_EQ(new_expr->__str__(), "y + z");
}

TEST(SymbolicTest, has) {
    auto x = symbolic::symbol("x");
    auto inf = SymEngine::Inf;

    auto expr = symbolic::max(x, inf);
    EXPECT_TRUE(symbolic::has<SymEngine::Infty>(expr));
}

TEST(SymbolicTest, OverapproximateDistributesIntoMin) {
    // The extent of a ragged tile: min(i0 + 64, N) - i0 is at most 64.
    auto i0 = symbolic::symbol("i0");
    auto n = symbolic::symbol("N");
    auto e = symbolic::sub(symbolic::min(symbolic::add(i0, symbolic::integer(64)), n), i0);
    EXPECT_TRUE(symbolic::eq(symbolic::simplify(symbolic::expand(symbolic::overapproximate(e))), symbolic::integer(64)));
}

TEST(SymbolicTest, OverapproximateDistributesIntoMax) {
    // The merged extent of two clipped accesses: max(min(b + 31, N), min(b + 15, N)) - b + 1 is at most 32.
    auto b = symbolic::symbol("b");
    auto n = symbolic::symbol("N");
    auto e = symbolic::
        add(symbolic::
                sub(symbolic::
                        max(symbolic::min(symbolic::add(b, symbolic::integer(31)), n),
                            symbolic::min(symbolic::add(b, symbolic::integer(15)), n)),
                    b),
            symbolic::one());
    auto approx = symbolic::simplify(symbolic::expand(symbolic::overapproximate(e)));
    EXPECT_TRUE(symbolic::eq(approx, symbolic::integer(32))) << approx->__str__();
}

TEST(SymbolicTest, OverapproximateMaxKeepsSymbolicArguments) {
    // max(8, x) may exceed 8, so no integer is a sound upper bound.
    auto x = symbolic::symbol("x");
    auto approx = symbolic::overapproximate(symbolic::max(symbolic::integer(8), x));
    EXPECT_FALSE(SymEngine::is_a<SymEngine::Integer>(*approx)) << approx->__str__();
    // With every argument constant, the largest one bounds the max.
    auto c = symbolic::overapproximate(symbolic::max(symbolic::integer(8), symbolic::integer(16)));
    EXPECT_TRUE(symbolic::eq(c, symbolic::integer(16)));
}

TEST(SymbolicTest, ConstantReadsConstantIntegersThatFit) {
    EXPECT_EQ(symbolic::constant(symbolic::integer(-7)), -7);
    EXPECT_EQ(symbolic::constant(symbolic::symbol("i")), std::nullopt);
    EXPECT_EQ(symbolic::constant(symbolic::Expression()), std::nullopt);
    EXPECT_EQ(symbolic::constant(symbolic::mul(symbolic::integer(2), symbolic::symbol("i"))), std::nullopt);
    auto i = symbolic::symbol("i");
    auto two = symbolic::
        sub(symbolic::mul(symbolic::integer(2), symbolic::add(i, symbolic::one())),
            symbolic::mul(symbolic::integer(2), i));
    EXPECT_EQ(symbolic::constant(two), 2);
    auto huge = SymEngine::pow(SymEngine::integer(2), SymEngine::integer(80));
    EXPECT_EQ(symbolic::constant(huge), std::nullopt);
}

TEST(SymbolicTest, ConstantReadsEvery64BitInteger) {
    // Built from strings, so that no step depends on the width of a C long (32 bits on LLP64).
    auto literal = [](const std::string& digits) {
        return SymEngine::integer(SymEngine::integer_class(digits));
    };
    EXPECT_EQ(symbolic::constant(literal("5000000000")), int64_t{5000000000});
    EXPECT_EQ(symbolic::constant(literal("-5000000001")), int64_t{-5000000001});
    EXPECT_EQ(symbolic::constant(literal("9223372036854775807")), std::numeric_limits<int64_t>::max());
    EXPECT_EQ(symbolic::constant(literal("-9223372036854775808")), std::numeric_limits<int64_t>::min());
    EXPECT_EQ(symbolic::constant(literal("9223372036854775808")), std::nullopt);
    EXPECT_EQ(symbolic::constant(literal("-9223372036854775809")), std::nullopt);
}

TEST(SymbolicTest, SummandsAndTheirIntegerCoefficients) {
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto expr = symbolic::add(symbolic::mul(symbolic::integer(32), i), symbolic::add(j, symbolic::integer(4)));
    auto terms = symbolic::summands(expr);
    ASSERT_EQ(terms.size(), 3u);
    int64_t sum = 0;
    for (auto& term : terms) {
        sum += symbolic::integer_coefficient(term);
    }
    EXPECT_EQ(sum, 32 + 1 + 4);
    ASSERT_EQ(symbolic::summands(i).size(), 1u);
    EXPECT_EQ(symbolic::integer_coefficient(SymEngine::div(i, symbolic::integer(2))), 1);
}

TEST(SymbolicTest, IntegerCoefficientsAllowTermsThatAreNotAffine) {
    auto i = symbolic::symbol("i");
    auto n = symbolic::symbol("N");
    EXPECT_TRUE(
        symbolic::has_integer_coefficients(symbolic::add(symbolic::mul(n, i), symbolic::div(i, symbolic::integer(3))))
    );
    EXPECT_FALSE(
        symbolic::has_integer_coefficients(
            symbolic::expand(symbolic::add(SymEngine::div(i, symbolic::integer(2)), symbolic::one()))
        )
    );
}
