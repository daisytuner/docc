#include "sdfg/memory/region.h"

#include <gtest/gtest.h>

#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/scalar.h"

using namespace sdfg;

namespace {

/// The elements `A[i + shift]` over a counter `i` in [0, 7], which varies.
memory::Elements shifted(int64_t shift) {
    auto i = symbolic::symbol("i");
    auto assumption = symbolic::Assumption::create(i, types::Scalar(types::PrimitiveType::Int64));
    assumption.add_lower_bound(symbolic::zero());
    assumption.add_upper_bound(symbolic::integer(7));
    assumption.tight_lower_bound(symbolic::zero());
    assumption.tight_upper_bound(symbolic::integer(7));
    assumption.map(symbolic::add(i, symbolic::one()));
    assumption.constant(false);
    memory::Elements elements{{symbolic::add(i, symbolic::integer(shift))}, {}};
    elements.assumptions.insert_or_assign(i, assumption);
    return elements;
}

} // namespace

TEST(RegionTest, ElementsOfALayoutAreItsAddresses) {
    size_t counters = 0;
    memory::Layout layout({symbolic::integer(4), symbolic::integer(8)}, {symbolic::integer(16), symbolic::one()});
    auto elements = memory::elements(layout, counters);
    EXPECT_EQ(counters, 2u);
    ASSERT_EQ(elements.indices.size(), 1u);
    // Rows 16 apart, 8 elements each: 4..7 of a row is not addressed, a second layout there does not overlap.
    memory::Layout
        gaps({symbolic::integer(4), symbolic::integer(8)}, {symbolic::integer(16), symbolic::one()}, symbolic::integer(8));
    EXPECT_FALSE(memory::may_overlap(elements, memory::elements(gaps, counters)));
    memory::Layout shifted_row(
        {symbolic::integer(4), symbolic::integer(8)}, {symbolic::integer(16), symbolic::one()}, symbolic::integer(4)
    );
    EXPECT_TRUE(memory::may_overlap(elements, memory::elements(shifted_row, counters)));
}

TEST(RegionTest, DistancesLookForwardAlongTheCounter) {
    auto i = symbolic::symbol("i");
    // A[i] written, A[i - 1] read: the read one iteration later sees the write.
    EXPECT_FALSE(memory::distances(shifted(0), shifted(-1), i).empty);
    // A[i] written, A[i + 1] read: no later iteration reads what an earlier one wrote.
    EXPECT_TRUE(memory::distances(shifted(0), shifted(1), i).empty);
}
