#include "docc/symbolic/loops/projections.h"
#include "sdfg/symbolic/symbolic.h"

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

TEST(DomainTest, CanonicalBoundsAndCountsFollowStride) {
    auto i = sym::symbol("i");
    auto n = sym::symbol("n");
    for (int64_t coefficient : {-2, 2}) {
        for (int64_t step : {-2, -1, 1, 2}) {
            if ((coefficient > 0) != (step > 0)) {
                continue;
            }
            for (bool inclusive : {false, true}) {
                auto lhs = sym::mul(sym::integer(coefficient), i);
                auto condition = inclusive ? sym::Le(lhs, n) : sym::Lt(lhs, n);
                for (int64_t init : {-3, 0, 3}) {
                    dsym::Domain domain{i, sym::integer(init), condition, sym::add(i, sym::integer(step))};
                    auto bound = dsym::canonical_bound(domain);
                    auto count = dsym::num_iterations(domain);
                    ASSERT_FALSE(bound.is_null());
                    ASSERT_FALSE(count.is_null());
                    for (int64_t threshold = -5; threshold <= 5; ++threshold) {
                        int64_t expected = 0;
                        for (int64_t current = init;
                             inclusive ? coefficient * current <= threshold : coefficient * current < threshold;
                             current += step) {
                            ASSERT_LT(expected++, 100);
                        }
                        EXPECT_EQ(value(count, {{n, sym::integer(threshold)}}), expected)
                            << "coefficient=" << coefficient << ", step=" << step << ", init=" << init
                            << ", threshold=" << threshold << ", inclusive=" << inclusive;
                    }
                }
            }
        }
    }
}

TEST(DomainTest, CanonicalBoundsRequireAllConditions) {
    auto i = sym::symbol("i");
    auto n = sym::symbol("n");
    auto p = sym::symbol("p");
    dsym::Domain domain{i, sym::zero(), sym::And(sym::Lt(i, n), sym::Ge(i, sym::integer(3))), sym::add(i, sym::one())};
    EXPECT_TRUE(sym::eq(dsym::upper_bound(domain), n));
    EXPECT_TRUE(dsym::canonical_bound(domain).is_null());
    EXPECT_TRUE(dsym::num_iterations(domain).is_null());

    domain.init = sym::integer(4);
    EXPECT_TRUE(sym::eq(dsym::canonical_bound(domain), n));
    domain.condition = sym::And(sym::Lt(i, n), sym::Gt(p, sym::zero()));
    EXPECT_TRUE(dsym::canonical_bound(domain).is_null());
}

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

TEST(DomainTest, TilesPreserveIterationLattice) {
    auto i = sym::symbol("i");
    auto tile = sym::symbol("tile");
    auto n = sym::symbol("n");
    dsym::Domain domain{i, sym::integer(-2), sym::Lt(i, n), sym::add(i, sym::integer(2))};
    auto projected = dsym::strip_mine_domain(domain, tile, 6);
    ASSERT_TRUE(projected);
    EXPECT_TRUE(projected->outer_count.is_null());
    EXPECT_TRUE(projected->inner_count.is_null());
    for (int64_t bound = -4; bound <= 13; ++bound) {
        std::set<int64_t> expected;
        for (int64_t x = -2; x < bound; x += 2) {
            expected.insert(x);
        }
        auto iterations = enumerate(projected->outer, projected->inner, {{n, sym::integer(bound)}}, false);
        std::set<int64_t> actual;
        for (const auto& [tile_value, element] : iterations) {
            actual.insert(element);
        }
        EXPECT_EQ(actual, expected) << "bound = " << bound;
        EXPECT_EQ(iterations.size(), actual.size()) << "bound = " << bound;
    }
}

TEST(DomainTest, TileCountsAndOptionalBoundSimplification) {
    auto i = sym::symbol("i");
    auto tile = sym::symbol("tile");
    dsym::Domain domain{i, sym::zero(), sym::Lt(i, sym::integer(8)), sym::add(i, sym::one())};
    auto projected = dsym::strip_mine_domain(domain, tile, 4, sym::integer(8));
    ASSERT_TRUE(projected);
    EXPECT_TRUE(sym::eq(projected->outer_count, sym::integer(2)));
    EXPECT_TRUE(sym::eq(projected->inner_count, sym::integer(4)));
    EXPECT_TRUE(sym::eq(projected->inner.condition, sym::Lt(i, sym::add(tile, sym::integer(4)))));
    auto nested = dsym::strip_mine_domain(projected->inner, sym::symbol("tile_inner"), 2, projected->inner_count);
    ASSERT_TRUE(nested);
    EXPECT_TRUE(sym::eq(nested->outer_count, sym::integer(2)));
    EXPECT_TRUE(sym::eq(nested->inner_count, sym::integer(2)));

    projected = dsym::strip_mine_domain(domain, tile, 4, sym::integer(8), false);
    ASSERT_TRUE(projected);
    EXPECT_TRUE(
        sym::eq(projected->inner.condition, sym::And(sym::Lt(i, sym::add(tile, sym::integer(4))), domain.condition))
    );
    EXPECT_TRUE(sym::eq(projected->inner_count, sym::integer(4)));

    projected = dsym::strip_mine_domain(domain, tile, 3, sym::integer(8));
    ASSERT_TRUE(projected);
    EXPECT_TRUE(projected->inner_count.is_null());
    EXPECT_TRUE(
        sym::eq(projected->inner.condition, sym::And(sym::Lt(i, sym::add(tile, sym::integer(3))), domain.condition))
    );

    projected = dsym::strip_mine_domain(domain, tile, 4, sym::zero());
    ASSERT_TRUE(projected);
    EXPECT_TRUE(projected->inner_count.is_null());

    domain.update = sym::add(i, sym::integer(2));
    projected = dsym::strip_mine_domain(domain, tile, 4, sym::integer(4));
    ASSERT_TRUE(projected);
    EXPECT_TRUE(projected->inner_count.is_null());

    auto huge = SymEngine::integer(SymEngine::integer_class("9223372036854775808"));
    domain.update = sym::add(i, sym::one());
    projected = dsym::strip_mine_domain(domain, tile, 4, huge);
    ASSERT_TRUE(projected);
    EXPECT_TRUE(projected->inner_count.is_null());
}

TEST(DomainTest, RejectsUnsupportedTiles) {
    auto i = sym::symbol("i");
    auto tile = sym::symbol("tile");
    auto n = sym::symbol("n");
    dsym::Domain domain{i, sym::zero(), sym::Lt(i, n), sym::add(i, sym::integer(2))};
    EXPECT_FALSE(dsym::is_valid_strip_size(domain, 0));
    EXPECT_FALSE(dsym::is_valid_strip_size(domain, 2));
    EXPECT_FALSE(dsym::is_valid_strip_size(domain, 3));
    EXPECT_TRUE(dsym::is_valid_strip_size(domain, 4));
    domain.update = sym::sub(sym::mul(sym::integer(2), sym::add(i, sym::one())), i);
    EXPECT_TRUE(dsym::is_valid_strip_size(domain, 4));
    EXPECT_TRUE(dsym::strip_mine_domain(domain, tile, 4));
    EXPECT_FALSE(dsym::strip_mine_domain(domain, i, 4));
    EXPECT_FALSE(dsym::strip_mine_domain(domain, n, 4));
    EXPECT_FALSE(dsym::strip_mine_domain(domain, {}, 4));
    if constexpr (sizeof(size_t) >= sizeof(int64_t)) {
        EXPECT_FALSE(dsym::is_valid_strip_size(domain, std::numeric_limits<size_t>::max()));
    }
    domain.update = sym::sub(i, sym::one());
    EXPECT_FALSE(dsym::strip_mine_domain(domain, tile, 4));
    domain.update = sym::add(i, n);
    EXPECT_FALSE(dsym::strip_mine_domain(domain, tile, 4));
    domain.update = {};
    EXPECT_FALSE(dsym::strip_mine_domain(domain, tile, 4));
}
