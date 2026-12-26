#include "docc/symbolic/loops/projections.h"

#include <gtest/gtest.h>

#include <limits>
#include <set>

namespace sym = sdfg::symbolic;
namespace dsym = docc::symbolic::loops;

namespace {

int64_t value(const sym::Expression& expr, const sym::ExpressionMapping& values) {
    auto folded = sym::fold_integer_divisions(sym::subs(expr, values));
    auto result = sym::constant(folded);
    if (!result) {
        ADD_FAILURE() << "Not an integer: " << folded->__str__();
        return 0;
    }
    return *result;
}

bool holds(const sym::Condition& condition, const sym::ExpressionMapping& values) {
    auto folded = sym::fold_integer_divisions(sym::subs(condition, values));
    if (!sym::is_true(folded) && !sym::is_false(folded)) {
        ADD_FAILURE() << "Not a boolean: " << folded->__str__();
    }
    return sym::is_true(folded);
}

std::set<std::pair<int64_t, int64_t>> enumerate(
    const dsym::Domain& outer, const dsym::Domain& inner, const sym::ExpressionMapping& parameters, bool swapped
) {
    std::set<std::pair<int64_t, int64_t>> result;
    auto outer_values = parameters;
    int64_t outer_value = value(outer.init, outer_values);
    for (int outer_count = 0; outer_count < 100; ++outer_count) {
        outer_values[outer.indvar] = sym::integer(outer_value);
        if (!holds(outer.condition, outer_values)) {
            return result;
        }
        auto inner_values = outer_values;
        int64_t inner_value = value(inner.init, inner_values);
        bool inner_finished = false;
        for (int inner_count = 0; inner_count < 100; ++inner_count) {
            inner_values[inner.indvar] = sym::integer(inner_value);
            if (!holds(inner.condition, inner_values)) {
                inner_finished = true;
                break;
            }
            result.insert(swapped ? std::pair{inner_value, outer_value} : std::pair{outer_value, inner_value});
            inner_value = value(inner.update, inner_values);
        }
        if (!inner_finished) {
            ADD_FAILURE() << "Inner loop did not terminate";
            return result;
        }
        outer_value = value(outer.update, outer_values);
    }
    ADD_FAILURE() << "Outer loop did not terminate";
    return result;
}

void check_equivalent(
    const dsym::Domain& outer,
    const dsym::Domain& inner,
    const sym::Symbol& n,
    const std::function<bool(const sym::Expression&)>& nonnegative = {}
) {
    auto projected = dsym::interchange_dependent_domains(outer, inner, nonnegative);
    ASSERT_TRUE(projected.has_value());
    for (int64_t count = 0; count <= 12; ++count) {
        sym::ExpressionMapping params{{n, sym::integer(count)}};
        EXPECT_EQ(
            enumerate(outer, inner, params, false), enumerate(projected->new_outer, projected->new_inner, params, true)
        ) << "n = "
          << count;
    }
}

} // namespace

TEST(DomainTest, ProjectsDependentDomains) {
    auto o = sym::symbol("o");
    auto j = sym::symbol("j");
    auto n = sym::symbol("n");
    dsym::Domain outer{o, sym::zero(), sym::Lt(o, n), sym::add(o, sym::one())};
    dsym::Domain inner{j, o, sym::Lt(j, sym::add(o, sym::integer(3))), sym::add(j, sym::one())};
    check_equivalent(outer, inner, n);

    inner.init = sym::max(o, sym::sub(sym::integer(6), o));
    inner.condition = sym::Lt(j, sym::min(sym::add(o, sym::integer(8)), sym::sub(sym::mul(sym::integer(2), n), o)));
    check_equivalent(outer, inner, n);

    inner.init = sym::div(sym::max(sym::zero(), sym::sub(o, sym::integer(2))), sym::integer(2));
    inner.condition = sym::Lt(j, sym::add(o, sym::integer(3)));
    check_equivalent(outer, inner, n);

    inner.init = sym::div(o, sym::integer(2));
    EXPECT_FALSE(dsym::interchange_dependent_domains(outer, inner));
    check_equivalent(outer, inner, n, [&](const sym::Expression& expr) {
        return sym::eq(expr, o);
    });
}

TEST(DomainTest, PreservesNonUnitStrideLattices) {
    auto o = sym::symbol("o");
    auto j = sym::symbol("j");
    auto n = sym::symbol("n");
    auto twice_o = sym::mul(sym::integer(2), o);
    dsym::Domain outer{o, sym::one(), sym::Lt(o, n), sym::add(o, sym::integer(2))};
    dsym::Domain inner{
        j, sym::add(twice_o, sym::one()), sym::Lt(j, sym::add(twice_o, sym::integer(7))), sym::add(j, sym::integer(2))
    };
    check_equivalent(outer, inner, n);

    inner.init = sym::sub(sym::integer(20), o);
    inner.condition = sym::Lt(j, sym::add(inner.init, sym::integer(5)));
    check_equivalent(outer, inner, n);
}

TEST(DomainTest, RejectsUnsupportedDomains) {
    auto o = sym::symbol("o");
    auto j = sym::symbol("j");
    auto n = sym::symbol("n");
    dsym::Domain outer{o, sym::zero(), sym::Lt(o, n), sym::add(o, sym::one())};
    dsym::Domain inner{j, o, sym::Lt(j, n), sym::add(j, sym::integer(2))};
    EXPECT_FALSE(dsym::interchange_dependent_domains(outer, inner));

    inner.update = sym::sub(j, sym::one());
    EXPECT_FALSE(dsym::interchange_dependent_domains(outer, inner));
    inner.update = sym::add(j, sym::one());
    inner.init = sym::mul(o, o);
    EXPECT_FALSE(dsym::interchange_dependent_domains(outer, inner));
    inner.init = j;
    EXPECT_FALSE(dsym::interchange_dependent_domains(outer, inner));
    inner.init = o;
    outer.init = j;
    EXPECT_FALSE(dsym::interchange_dependent_domains(outer, inner));
    outer.init = sym::zero();
    inner.indvar = o;
    EXPECT_FALSE(dsym::interchange_dependent_domains(outer, inner));

    inner.indvar = j;
    inner.init = SymEngine::function_symbol("idiv", SymEngine::vec_basic{o});
    EXPECT_FALSE(dsym::interchange_dependent_domains(outer, inner));

    inner.init = sym::mul(sym::integer(std::numeric_limits<int64_t>::max()), o);
    inner.update = sym::add(j, sym::integer(2));
    outer.update = sym::add(o, sym::integer(2));
    EXPECT_FALSE(dsym::interchange_dependent_domains(outer, inner));

    outer.init = {};
    EXPECT_FALSE(dsym::interchange_dependent_domains(outer, inner));
}
