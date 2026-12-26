#include "docc/symbolic/conditions/operations.h"
#include "sdfg/symbolic/symbolic.h"

#include <gtest/gtest.h>

#include <type_traits>

namespace ops = docc::symbolic::conditions;
namespace legacy = sdfg::symbolic;

TEST(ConditionOperationsTest, LegacyNamesReferToNewOperations) {
    static_assert(std::is_same_v<docc::symbolic::Expression, legacy::Expression>);
    static_assert(std::is_same_v<docc::symbolic::Condition, legacy::Condition>);
    static_assert(std::is_same_v<docc::symbolic::Symbol, legacy::Symbol>);
    EXPECT_EQ(&legacy::__true__, &ops::__true__);
    EXPECT_EQ(&legacy::__false__, &ops::__false__);
    EXPECT_EQ(&legacy::And, &ops::And);
    EXPECT_EQ(&legacy::Or, &ops::Or);
    EXPECT_EQ(&legacy::Not, &ops::Not);
    EXPECT_EQ(&legacy::is_true, &ops::is_true);
    EXPECT_EQ(&legacy::is_false, &ops::is_false);
    EXPECT_EQ(&legacy::Eq, &ops::Eq);
    EXPECT_EQ(&legacy::Ne, &ops::Ne);
    EXPECT_EQ(&legacy::Lt, &ops::Lt);
    EXPECT_EQ(&legacy::Gt, &ops::Gt);
    EXPECT_EQ(&legacy::Le, &ops::Le);
    EXPECT_EQ(&legacy::Ge, &ops::Ge);
}

TEST(ConditionOperationsTest, ConstructLogicalAndRelationalConditions) {
    auto one = SymEngine::integer(1);
    auto two = SymEngine::integer(2);
    EXPECT_TRUE(ops::is_true(ops::Eq(one, one)));
    EXPECT_TRUE(ops::is_true(ops::Ne(one, two)));
    EXPECT_TRUE(ops::is_true(ops::Lt(one, two)));
    EXPECT_TRUE(ops::is_true(ops::Gt(two, one)));
    EXPECT_TRUE(ops::is_true(ops::Le(one, one)));
    EXPECT_TRUE(ops::is_true(ops::Ge(two, one)));
    EXPECT_TRUE(ops::is_false(ops::And(ops::__true__(), ops::__false__())));
    EXPECT_TRUE(ops::is_true(ops::Or(ops::__true__(), ops::__false__())));
    EXPECT_TRUE(ops::is_true(ops::Not(ops::__false__())));
}
