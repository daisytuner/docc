#include "docc/symbolic/expressions/pieces.h"
#include "docc/symbolic/loops/pieces.h"
#include "sdfg/symbolic/symbolic.h"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

namespace sym = sdfg::symbolic;
namespace expr = docc::symbolic::expressions;
namespace loops = docc::symbolic::loops;

TEST(ExpressionPiecesTest, ResolvesKnownComparisonsAndPreservesUnknownNodes) {
    auto c = sym::symbol("c");
    auto n = sym::symbol("n");
    auto resolved = expr::resolve_min_max_at(sym::min(sym::add(n, c), sym::add(n, sym::integer(3))), c, 2);
    EXPECT_TRUE(resolved.complete);
    EXPECT_TRUE(sym::eq(resolved.expression, sym::add(n, c)));

    auto input = sym::max(n, sym::min(c, sym::integer(3)));
    resolved = expr::resolve_min_max_at(input, c, 2);
    EXPECT_FALSE(resolved.complete);
    EXPECT_TRUE(sym::eq(resolved.expression, sym::max(n, c)));
    EXPECT_THROW(expr::resolve_min_max_at(SymEngine::null, c, 0), std::invalid_argument);
}

TEST(LoopPiecesTest, PartitionsOnlyOnTheOriginalStrideLattice) {
    auto c = sym::symbol("c");
    loops::Domain domain{c, sym::one(), sym::Lt(c, sym::integer(399)), sym::add(c, sym::integer(100))};
    std::vector<sym::Expression> expressions{
        sym::max(sym::one(), sym::sub(c, sym::integer(16))), sym::min(sym::integer(399), sym::add(c, sym::integer(116)))
    };
    auto pieces = loops::partition_by_expressions(domain, expressions, 4);
    ASSERT_TRUE(pieces);
    ASSERT_EQ(pieces->size(), 3);
    EXPECT_EQ((*pieces)[0].first, 1);
    EXPECT_EQ((*pieces)[0].end, 101);
    EXPECT_EQ((*pieces)[1].first, 101);
    EXPECT_EQ((*pieces)[1].end, 301);
    EXPECT_EQ((*pieces)[2].first, 301);
    EXPECT_EQ((*pieces)[2].end, 401);
    for (const auto& piece : *pieces) {
        for (auto value = piece.first; value < piece.end; value += 100) {
            for (size_t i = 0; i < expressions.size(); ++i) {
                EXPECT_TRUE(piece.expressions[i].complete);
                EXPECT_TRUE(
                    sym::
                        eq(sym::subs(piece.expressions[i].expression, c, sym::integer(value)),
                           sym::subs(expressions[i], c, sym::integer(value)))
                );
            }
        }
    }
}

TEST(LoopPiecesTest, ReportsUnresolvedExpressionsAndRejectsUnsupportedDomains) {
    auto c = sym::symbol("c");
    auto n = sym::symbol("n");
    loops::Domain domain{c, sym::zero(), sym::Lt(c, sym::integer(3)), sym::add(c, sym::one())};
    auto pieces = loops::partition_by_expressions(domain, {sym::max(c, n)}, 3);
    ASSERT_TRUE(pieces);
    ASSERT_EQ(pieces->size(), 1);
    EXPECT_FALSE(pieces->front().expressions.front().complete);
    EXPECT_FALSE(loops::partition_by_expressions(domain, {sym::max(c, n)}, 2));
    EXPECT_FALSE(loops::partition_by_expressions(domain, {SymEngine::null}, 3));

    domain.condition = sym::Lt(c, sym::zero());
    pieces = loops::partition_by_expressions(domain, {c}, 3);
    ASSERT_TRUE(pieces);
    EXPECT_TRUE(pieces->empty());
    domain.update = sym::sub(c, sym::one());
    EXPECT_FALSE(loops::partition_by_expressions(domain, {c}, 3));
}

TEST(LoopPiecesTest, NestedPiecesAreEquivalentAtNegativeValuesAndTies) {
    auto c = sym::symbol("c");
    loops::Domain domain{c, sym::integer(-5), sym::Lt(c, sym::integer(6)), sym::add(c, sym::integer(2))};
    auto input = sym::min(sym::max(c, sym::integer(-1)), sym::add(c, sym::integer(3)));
    auto pieces = loops::partition_by_expressions(domain, {input}, 6);
    ASSERT_TRUE(pieces);
    for (const auto& piece : *pieces) {
        for (auto value = piece.first; value < piece.end; value += 2) {
            EXPECT_TRUE(piece.expressions.front().complete);
            EXPECT_TRUE(
                sym::
                    eq(sym::subs(piece.expressions.front().expression, c, sym::integer(value)),
                       sym::subs(input, c, sym::integer(value)))
            ) << value;
        }
    }
}

TEST(LoopPiecesTest, RejectsUnrepresentableExclusiveEnd) {
    auto c = sym::symbol("c");
    auto maximum = std::numeric_limits<int64_t>::max();
    loops::Domain domain{c, sym::integer(maximum - 1), sym::Lt(c, sym::integer(maximum)), sym::add(c, sym::integer(2))};
    EXPECT_FALSE(loops::partition_by_expressions(domain, {c}, 1));
}
