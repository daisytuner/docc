#include "docc/symbolic/indexing/delinearization.h"
#include "sdfg/symbolic/sets.h"

#include <gtest/gtest.h>

#include <type_traits>

#include "sdfg/symbolic/delinearization.h"

using namespace sdfg;

TEST(DelinearizeTest, IndexingAndLegacyApisShareTypesAndMemo) {
    namespace indexing = docc::symbolic::indexing;
    static_assert(std::is_same_v<indexing::MultiIndex, symbolic::MultiExpression>);
    static_assert(std::is_same_v<indexing::DelinearizeResult, symbolic::DelinearizeResult>);
    using CachedDelinearize =
        indexing::DelinearizeResult (*)(const symbolic::Expression&, symbolic::AssumptionsBounds&);
    using UncachedDelinearize =
        indexing::DelinearizeResult (*)(const symbolic::Expression&, const symbolic::Assumptions&);
    EXPECT_EQ(
        static_cast<CachedDelinearize>(&indexing::delinearize), static_cast<CachedDelinearize>(&symbolic::delinearize)
    );
    EXPECT_EQ(
        static_cast<UncachedDelinearize>(&indexing::delinearize),
        static_cast<UncachedDelinearize>(&symbolic::delinearize)
    );

    symbolic::Assumptions assums;
    symbolic::AssumptionsBounds bounds(assums);
    auto x = symbolic::symbol("x");
    auto result = indexing::delinearize(x, bounds);
    ASSERT_TRUE(result.success);
    ASSERT_EQ(result.indices.size(), 1);
    EXPECT_TRUE(symbolic::eq(result.indices[0], x));
    EXPECT_TRUE(result.dimensions.empty());
    ASSERT_EQ(bounds.delinearize_memo().size(), 1);
    auto cached = bounds.delinearize_memo().at(x);
    auto legacy_result = symbolic::delinearize(x, bounds);
    EXPECT_TRUE(legacy_result.success);
    EXPECT_EQ(bounds.delinearize_memo().at(x), cached);
}

TEST(DelinearizeTest, Delinearize2D) {
    auto x = symbolic::symbol("x");
    auto y = symbolic::symbol("y");
    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    using desc = int8_t;

    auto assum_x = symbolic::Assumption::create<desc>(x);
    assum_x.add_lower_bound(symbolic::zero());
    assum_x.add_upper_bound(symbolic::sub(N, symbolic::integer(1)));

    auto assum_y = symbolic::Assumption::create<desc>(y);
    assum_y.add_lower_bound(symbolic::zero());
    assum_y.add_upper_bound(symbolic::sub(M, symbolic::integer(1)));

    auto assum_N = symbolic::Assumption::create<desc>(N);
    assum_N.add_lower_bound(symbolic::integer(1));
    assum_N.add_upper_bound(symbolic::integer(10));
    assum_N.constant(true);

    auto assum_M = symbolic::Assumption::create<desc>(M);
    assum_M.add_lower_bound(symbolic::integer(1));
    assum_M.add_upper_bound(symbolic::integer(20));
    assum_M.constant(true);

    symbolic::Assumptions assums;
    assums.insert({x, assum_x});
    assums.insert({y, assum_y});
    assums.insert({N, assum_N});
    assums.insert({M, assum_M});

    auto expr = symbolic::add(symbolic::mul(x, M), y);

    auto result = symbolic::delinearize(expr, assums);
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.dimensions.size(), 1);
    EXPECT_EQ(result.indices.size(), 2);
    EXPECT_TRUE(symbolic::eq(result.indices.at(0), x));
    EXPECT_TRUE(symbolic::eq(result.indices.at(1), y));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(0), M));
    auto indexed = docc::symbolic::indexing::delinearize(expr, assums);
    ASSERT_TRUE(indexed.success);
    ASSERT_EQ(indexed.indices.size(), 2);
    ASSERT_EQ(indexed.dimensions.size(), 1);
    EXPECT_TRUE(symbolic::eq(indexed.indices[0], x));
    EXPECT_TRUE(symbolic::eq(indexed.indices[1], y));
    EXPECT_TRUE(symbolic::eq(indexed.dimensions[0], M));
}

TEST(DelinearizeTest, Delinearize3D) {
    auto x = symbolic::symbol("x");
    auto y = symbolic::symbol("y");
    auto z = symbolic::symbol("z");
    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    auto K = symbolic::symbol("K");
    using desc = int8_t;

    auto assum_x = symbolic::Assumption::create<desc>(x);
    assum_x.add_lower_bound(symbolic::zero());
    assum_x.add_upper_bound(symbolic::sub(N, symbolic::integer(1)));

    auto assum_y = symbolic::Assumption::create<desc>(y);
    assum_y.add_lower_bound(symbolic::zero());
    assum_y.add_upper_bound(symbolic::sub(M, symbolic::integer(1)));

    auto assum_z = symbolic::Assumption::create<desc>(z);
    assum_z.add_lower_bound(symbolic::zero());
    assum_z.add_upper_bound(symbolic::sub(K, symbolic::integer(1)));

    auto assum_N = symbolic::Assumption::create<desc>(N);
    assum_N.add_lower_bound(symbolic::integer(1));
    assum_N.add_upper_bound(symbolic::integer(10));
    assum_N.constant(true);

    auto assum_M = symbolic::Assumption::create<desc>(M);
    assum_M.add_lower_bound(symbolic::integer(1));
    assum_M.add_upper_bound(symbolic::integer(20));
    assum_M.constant(true);

    auto assum_K = symbolic::Assumption::create<desc>(K);
    assum_K.add_lower_bound(symbolic::integer(1));
    assum_K.add_upper_bound(symbolic::integer(30));
    assum_K.constant(true);

    symbolic::Assumptions assums;
    assums.insert({x, assum_x});
    assums.insert({y, assum_y});
    assums.insert({z, assum_z});
    assums.insert({N, assum_N});
    assums.insert({M, assum_M});
    assums.insert({K, assum_K});

    auto expr = symbolic::add(symbolic::add(symbolic::mul(x, symbolic::mul(M, K)), symbolic::mul(y, K)), z);
    auto result = symbolic::delinearize(expr, assums);
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.dimensions.size(), 2);
    EXPECT_EQ(result.indices.size(), 3);
    for (auto& dim : result.dimensions) {
        std::cout << dim->__str__() << std::endl;
    }
    for (auto& idx : result.indices) {
        std::cout << idx->__str__() << std::endl;
    }

    EXPECT_TRUE(symbolic::eq(result.indices.at(0), x));
    EXPECT_TRUE(symbolic::eq(result.indices.at(1), y));
    EXPECT_TRUE(symbolic::eq(result.indices.at(2), z));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(0), M));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(1), K));
}


TEST(DelinearizeTest, Delinearize4D) {
    using desc_i64 = int64_t;
    using desc_i32 = int32_t;

    // Bounds
    auto _19 = symbolic::symbol("_19");
    auto assums_19 = symbolic::Assumption::create<desc_i32>(_19);
    assums_19.add_lower_bound(symbolic::integer(1));
    assums_19.constant(true);

    auto _1 = symbolic::symbol("_1");
    auto assums_1 = symbolic::Assumption::create<desc_i64>(_1);
    assums_1.add_lower_bound(symbolic::integer(1));
    assums_1.constant(true);

    auto _2 = symbolic::symbol("_2");
    auto assums_2 = symbolic::Assumption::create<desc_i64>(_2);
    assums_2.add_lower_bound(symbolic::integer(1));
    assums_2.constant(true);

    auto _3 = symbolic::symbol("_3");
    auto assums_3 = symbolic::Assumption::create<desc_i64>(_3);
    assums_3.add_lower_bound(symbolic::integer(1));
    assums_3.constant(true);

    // Indvars
    auto _13 = symbolic::symbol("_13");
    auto assum_13 = symbolic::Assumption::create<desc_i64>(_13);
    assum_13.add_lower_bound(symbolic::zero());
    assum_13.add_upper_bound(symbolic::sub(_19, symbolic::one()));
    assum_13.map(symbolic::add(_13, symbolic::one()));

    auto _24 = symbolic::symbol("_24");
    auto assum_24 = symbolic::Assumption::create<desc_i64>(_24);
    assum_24.add_lower_bound(symbolic::zero());
    assum_24.add_upper_bound(symbolic::sub(_1, symbolic::one()));
    assum_24.map(symbolic::add(_24, symbolic::one()));

    auto _28 = symbolic::symbol("_28");
    auto assum_28 = symbolic::Assumption::create<desc_i64>(_28);
    assum_28.add_lower_bound(symbolic::zero());
    assum_28.add_upper_bound(symbolic::sub(_2, symbolic::one()));
    assum_28.map(symbolic::add(_28, symbolic::one()));

    auto _32 = symbolic::symbol("_32");
    auto assum_32 = symbolic::Assumption::create<desc_i64>(_32);
    assum_32.add_lower_bound(symbolic::zero());
    assum_32.add_upper_bound(symbolic::sub(_3, symbolic::one()));
    assum_32.map(symbolic::add(_32, symbolic::one()));

    symbolic::Assumptions assums;
    assums.insert({_13, assum_13});
    assums.insert({_24, assum_24});
    assums.insert({_28, assum_28});
    assums.insert({_32, assum_32});
    assums.insert({_19, assums_19});
    assums.insert({_1, assums_1});
    assums.insert({_2, assums_2});
    assums.insert({_3, assums_3});

    auto expr = symbolic::add(_32, symbolic::mul(_3, _28));
    expr = symbolic::add(expr, symbolic::mul(symbolic::mul(_3, _2), _24));
    expr = symbolic::add(expr, symbolic::mul(symbolic::mul(symbolic::mul(_3, _2), _1), _13));

    auto result = symbolic::delinearize(expr, assums);
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.dimensions.size(), 3);
    EXPECT_EQ(result.indices.size(), 4);
    EXPECT_TRUE(symbolic::eq(result.indices.at(0), _13));
    EXPECT_TRUE(symbolic::eq(result.indices.at(1), _24));
    EXPECT_TRUE(symbolic::eq(result.indices.at(2), _28));
    EXPECT_TRUE(symbolic::eq(result.indices.at(3), _32));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(0), _1));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(1), _2));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(2), _3));
}

TEST(DelinearizeTest, Delinearize4D_WithOffsets) {
    using desc_i64 = int64_t;
    using desc_i32 = int32_t;

    // Bounds
    auto _19 = symbolic::symbol("_19");
    auto assums_19 = symbolic::Assumption::create<desc_i32>(_19);
    assums_19.add_lower_bound(symbolic::integer(1));
    assums_19.constant(true);

    auto _1 = symbolic::symbol("_1");
    auto assums_1 = symbolic::Assumption::create<desc_i64>(_1);
    assums_1.add_lower_bound(symbolic::integer(1));
    assums_1.constant(true);

    auto _2 = symbolic::symbol("_2");
    auto assums_2 = symbolic::Assumption::create<desc_i64>(_2);
    assums_2.add_lower_bound(symbolic::integer(1));
    assums_2.constant(true);

    auto _3 = symbolic::symbol("_3");
    auto assums_3 = symbolic::Assumption::create<desc_i64>(_3);
    assums_3.add_lower_bound(symbolic::integer(1));
    assums_3.constant(true);

    // Indvars
    auto _13 = symbolic::symbol("_13");
    auto assum_13 = symbolic::Assumption::create<desc_i64>(_13);
    assum_13.add_lower_bound(symbolic::zero());
    assum_13.add_upper_bound(symbolic::sub(_19, symbolic::one()));
    assum_13.map(symbolic::add(_13, symbolic::one()));

    auto _24 = symbolic::symbol("_24");
    auto assum_24 = symbolic::Assumption::create<desc_i64>(_24);
    assum_24.add_lower_bound(symbolic::zero());
    assum_24.add_upper_bound(symbolic::sub(_1, symbolic::one()));
    assum_24.map(symbolic::add(_24, symbolic::one()));

    auto _28 = symbolic::symbol("_28");
    auto assum_28 = symbolic::Assumption::create<desc_i64>(_28);
    assum_28.add_lower_bound(symbolic::zero());
    assum_28.add_upper_bound(symbolic::sub(_2, symbolic::one()));
    assum_28.map(symbolic::add(_28, symbolic::one()));

    auto _32 = symbolic::symbol("_32");
    auto assum_32 = symbolic::Assumption::create<desc_i64>(_32);
    assum_32.add_lower_bound(symbolic::zero());
    assum_32.add_upper_bound(symbolic::sub(_3, symbolic::one()));
    assum_32.map(symbolic::add(_32, symbolic::one()));

    symbolic::Assumptions assums;
    assums.insert({_13, assum_13});
    assums.insert({_24, assum_24});
    assums.insert({_28, assum_28});
    assums.insert({_32, assum_32});
    assums.insert({_19, assums_19});
    assums.insert({_1, assums_1});
    assums.insert({_2, assums_2});
    assums.insert({_3, assums_3});

    // 1 + _32 + (2 + _3)*(1 + _28) + (2 + _3)*(2 + _2)*(1 + _24) + (2 + _3)*(2 + _2)*(2 + _1)*_13
    auto stride_1 = symbolic::add(symbolic::integer(2), _1);
    auto stride_2 = symbolic::add(symbolic::integer(2), _2);
    auto stride_3 = symbolic::add(symbolic::integer(2), _3);
    auto offset_32 = symbolic::add(symbolic::one(), _32);
    auto offset_28 = symbolic::add(symbolic::one(), _28);
    auto offset_24 = symbolic::add(symbolic::one(), _24);
    auto expr = symbolic::add(offset_32, symbolic::mul(stride_3, offset_28));
    expr = symbolic::add(expr, symbolic::mul(symbolic::mul(stride_3, stride_2), offset_24));
    expr = symbolic::add(expr, symbolic::mul(symbolic::mul(symbolic::mul(stride_3, stride_2), stride_1), _13));

    auto result = symbolic::delinearize(expr, assums);
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.dimensions.size(), 3);
    EXPECT_EQ(result.indices.size(), 4);
    EXPECT_TRUE(symbolic::eq(result.indices.at(0), _13));
    EXPECT_TRUE(symbolic::eq(result.indices.at(1), offset_24));
    EXPECT_TRUE(symbolic::eq(result.indices.at(2), offset_28));
    EXPECT_TRUE(symbolic::eq(result.indices.at(3), offset_32));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(0), stride_1));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(1), stride_2));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(2), stride_3));
}

TEST(DelinearizeTest, Delinearize4D_WithOffsets_Symbolic) {
    using desc_i64 = int64_t;
    using desc_i32 = int32_t;

    // Bounds
    auto _19 = symbolic::symbol("_19");
    auto assums_19 = symbolic::Assumption::create<desc_i32>(_19);
    assums_19.add_lower_bound(symbolic::integer(1));
    assums_19.constant(true);

    auto _1 = symbolic::symbol("_1");
    auto assums_1 = symbolic::Assumption::create<desc_i64>(_1);
    assums_1.add_lower_bound(symbolic::integer(1));
    assums_1.constant(true);

    auto _2 = symbolic::symbol("_2");
    auto assums_2 = symbolic::Assumption::create<desc_i64>(_2);
    assums_2.add_lower_bound(symbolic::integer(1));
    assums_2.constant(true);

    auto _3 = symbolic::symbol("_3");
    auto assums_3 = symbolic::Assumption::create<desc_i64>(_3);
    assums_3.add_lower_bound(symbolic::integer(1));
    assums_3.constant(true);

    auto _4 = symbolic::symbol("_4");
    auto assums_4 = symbolic::Assumption::create<desc_i64>(_4);
    assums_4.constant(true);

    auto _5 = symbolic::symbol("_5");
    auto assums_5 = symbolic::Assumption::create<desc_i64>(_5);
    assums_5.constant(true);

    // Indvars
    auto _13 = symbolic::symbol("_13");
    auto assum_13 = symbolic::Assumption::create<desc_i64>(_13);
    assum_13.add_lower_bound(symbolic::zero());
    assum_13.add_upper_bound(symbolic::sub(_19, symbolic::one()));
    assum_13.map(symbolic::add(_13, symbolic::one()));

    auto _24 = symbolic::symbol("_24");
    auto assum_24 = symbolic::Assumption::create<desc_i64>(_24);
    assum_24.add_lower_bound(symbolic::zero());
    assum_24.add_upper_bound(symbolic::sub(_1, symbolic::one()));
    assum_24.map(symbolic::add(_24, symbolic::one()));

    auto _28 = symbolic::symbol("_28");
    auto assum_28 = symbolic::Assumption::create<desc_i64>(_28);
    assum_28.add_lower_bound(symbolic::zero());
    assum_28.add_upper_bound(symbolic::sub(_2, symbolic::one()));
    assum_28.map(symbolic::add(_28, symbolic::one()));

    auto _32 = symbolic::symbol("_32");
    auto assum_32 = symbolic::Assumption::create<desc_i64>(_32);
    assum_32.add_lower_bound(symbolic::zero());
    assum_32.add_upper_bound(symbolic::sub(_3, symbolic::one()));
    assum_32.map(symbolic::add(_32, symbolic::one()));

    symbolic::Assumptions assums;
    assums.insert({_13, assum_13});
    assums.insert({_24, assum_24});
    assums.insert({_28, assum_28});
    assums.insert({_32, assum_32});
    assums.insert({_19, assums_19});
    assums.insert({_1, assums_1});
    assums.insert({_2, assums_2});
    assums.insert({_3, assums_3});
    assums.insert({_4, assums_4});
    assums.insert({_5, assums_5});

    // 1 + _32 + (2 + _3)*(1 + _28) + (2 + _3)*(2 + _2)*(1 + _24) + (2 + _3)*(2 + _2)*(2 + _1)*_13 + _4*(_5 - 1)*(2 +
    // _3)*(2 + _2)*(2 + _1)
    auto stride_1 = symbolic::add(symbolic::integer(2), _1);
    auto stride_2 = symbolic::add(symbolic::integer(2), _2);
    auto stride_3 = symbolic::add(symbolic::integer(2), _3);
    auto offset_32 = symbolic::add(symbolic::one(), _32);
    auto offset_28 = symbolic::add(symbolic::one(), _28);
    auto offset_24 = symbolic::add(symbolic::one(), _24);
    auto expr = symbolic::add(offset_32, symbolic::mul(stride_3, offset_28));
    expr = symbolic::add(expr, symbolic::mul(symbolic::mul(stride_3, stride_2), offset_24));
    expr = symbolic::add(expr, symbolic::mul(symbolic::mul(symbolic::mul(stride_3, stride_2), stride_1), _13));
    expr = symbolic::add(
        expr,
        symbolic::
            mul(symbolic::mul(symbolic::mul(symbolic::mul(_4, symbolic::sub(_5, symbolic::one())), stride_3), stride_2),
                stride_1)
    );

    auto result = symbolic::delinearize({expr}, assums);
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.dimensions.size(), 3);
    EXPECT_EQ(result.indices.size(), 4);
    EXPECT_TRUE(symbolic::eq(result.indices.at(0), symbolic::add(symbolic::sub(_13, _4), symbolic::mul(_4, _5))));
    EXPECT_TRUE(symbolic::eq(result.indices.at(1), offset_24));
    EXPECT_TRUE(symbolic::eq(result.indices.at(2), offset_28));
    EXPECT_TRUE(symbolic::eq(result.indices.at(3), offset_32));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(0), stride_1));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(1), stride_2));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(2), stride_3));
}

TEST(DelinearizeTest, Delinearize4D_PowStride) {
    // 4D: T[i + s0*i1 + s0*s1*i2 + s0*s1**2*i3]
    using namespace symbolic;
    using desc = int64_t;
    auto i0 = symbolic::symbol("i0");
    auto i1 = symbolic::symbol("i1");
    auto i2 = symbolic::symbol("i2");
    auto i3 = symbolic::symbol("i3");
    auto s0 = symbolic::symbol("s0");
    auto s1 = symbolic::symbol("s1");

    symbolic::Assumptions assums;
    auto assum_i0 = symbolic::Assumption::create<desc>(i0);
    assum_i0.add_lower_bound(symbolic::zero());
    assum_i0.add_upper_bound(symbolic::sub(s0, symbolic::one()));
    assum_i0.map(symbolic::add(i0, symbolic::one()));
    assum_i0.constant(true);
    assums.insert({i0, assum_i0});

    auto assum_i1 = symbolic::Assumption::create<desc>(i1);
    assum_i1.add_lower_bound(symbolic::zero());
    assum_i1.add_upper_bound(symbolic::sub(s1, symbolic::one()));
    assum_i1.map(symbolic::add(i1, symbolic::one()));
    assum_i1.constant(true);
    assums.insert({i1, assum_i1});

    auto assum_i2 = symbolic::Assumption::create<desc>(i2);
    assum_i2.add_lower_bound(symbolic::zero());
    assum_i2.add_upper_bound(symbolic::sub(s1, symbolic::one()));
    assum_i2.map(symbolic::add(i2, symbolic::one()));
    assum_i2.constant(true);
    assums.insert({i2, assum_i2});

    auto assum_i3 = symbolic::Assumption::create<desc>(i3);
    assum_i3.add_lower_bound(symbolic::zero());
    assum_i3.add_upper_bound(symbolic::sub(s1, symbolic::one()));
    assum_i3.map(symbolic::add(i3, symbolic::one()));
    assum_i3.constant(true);
    assums.insert({i3, assum_i3});

    auto assum_s0 = symbolic::Assumption::create<desc>(s0);
    assum_s0.add_lower_bound(symbolic::integer(1));
    assum_s0.constant(true);
    assums.insert({s0, assum_s0});

    auto assum_s1 = symbolic::Assumption::create<desc>(s1);
    assum_s1.add_lower_bound(symbolic::integer(1));
    assum_s1.constant(true);
    assums.insert({s1, assum_s1});

    // _i3 + _s1*_i2 + _s1**2*_i1 + _s0*_s1**2*_i0
    auto s1_2 = symbolic::pow(s1, symbolic::integer(2));
    auto expr = symbolic::mul(symbolic::mul(s0, s1_2), i0);
    expr = symbolic::add(expr, symbolic::mul(s1_2, i1));
    expr = symbolic::add(expr, symbolic::mul(s1, i2));
    expr = symbolic::add(expr, i3);

    auto result = symbolic::delinearize(expr, assums);
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.dimensions.size(), 3);
    EXPECT_EQ(result.indices.size(), 4);
    EXPECT_TRUE(symbolic::eq(result.indices.at(0), i0));
    EXPECT_TRUE(symbolic::eq(result.indices.at(1), i1));
    EXPECT_TRUE(symbolic::eq(result.indices.at(2), i2));
    EXPECT_TRUE(symbolic::eq(result.indices.at(3), i3));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(0), s0));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(1), s1));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(2), s1));
}

TEST(DelinearizeTest, ZeroStride) {
    auto x = symbolic::symbol("x");
    auto y = symbolic::symbol("y");
    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    using desc = int8_t;

    auto assum_x = symbolic::Assumption::create<desc>(x);
    assum_x.add_lower_bound(symbolic::zero());
    assum_x.add_upper_bound(symbolic::sub(N, symbolic::integer(1)));

    auto assum_y = symbolic::Assumption::create<desc>(y);
    assum_y.add_lower_bound(symbolic::zero());
    assum_y.add_upper_bound(symbolic::sub(M, symbolic::integer(1)));

    auto assum_N = symbolic::Assumption::create<desc>(N);
    assum_N.add_lower_bound(symbolic::integer(0));
    assum_N.add_upper_bound(symbolic::integer(10));
    assum_N.constant(true);

    auto assum_M = symbolic::Assumption::create<desc>(M);
    assum_M.add_lower_bound(symbolic::integer(0));
    assum_M.add_upper_bound(symbolic::integer(20));
    assum_M.constant(true);

    symbolic::Assumptions assums;
    assums.insert({x, assum_x});
    assums.insert({y, assum_y});
    assums.insert({N, assum_N});
    assums.insert({M, assum_M});

    auto expr = symbolic::add(symbolic::mul(x, M), y);

    auto result = symbolic::delinearize({expr}, assums);
    EXPECT_FALSE(result.success);
    EXPECT_EQ(result.dimensions.size(), 0);
    EXPECT_EQ(result.indices.size(), 1);
    EXPECT_TRUE(symbolic::eq(result.indices.at(0), expr));
}

TEST(DelinearizeTest, NegativeStride) {
    auto x = symbolic::symbol("x");
    auto y = symbolic::symbol("y");
    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    using desc = int8_t;

    auto assum_x = symbolic::Assumption::create<desc>(x);
    assum_x.add_lower_bound(symbolic::integer(-1));
    assum_x.add_upper_bound(symbolic::sub(N, symbolic::integer(1)));

    auto assum_y = symbolic::Assumption::create<desc>(y);
    assum_y.add_lower_bound(symbolic::integer(-1));
    assum_y.add_upper_bound(symbolic::sub(M, symbolic::integer(1)));

    auto assum_N = symbolic::Assumption::create<desc>(N);
    assum_N.add_lower_bound(symbolic::integer(1));
    assum_N.add_upper_bound(symbolic::integer(10));
    assum_N.constant(true);

    auto assum_M = symbolic::Assumption::create<desc>(M);
    assum_M.add_lower_bound(symbolic::integer(1));
    assum_M.add_upper_bound(symbolic::integer(20));
    assum_M.constant(true);

    symbolic::Assumptions assums;
    assums.insert({x, assum_x});
    assums.insert({y, assum_y});
    assums.insert({N, assum_N});
    assums.insert({M, assum_M});

    auto expr = symbolic::add(symbolic::mul(x, M), y);

    auto result = symbolic::delinearize({expr}, assums);
    EXPECT_FALSE(result.success);
    EXPECT_EQ(result.dimensions.size(), 0);
    EXPECT_EQ(result.indices.size(), 1);
    EXPECT_TRUE(symbolic::eq(result.indices.at(0), expr));
}

// Test based on jacobi2d slice pattern:
// for(_slice_iter_0_0 = 0; _slice_iter_0_0 < -2 + _s0; ...)
//   for(_slice_iter_1_0 = 0; _slice_iter_1_0 < -2 + _s0; ...)
//     _tmp_5[_slice_iter_1_0 + (-2 + _s0)*_slice_iter_0_0]
//     B[1 + _slice_iter_1_0 + _s0*(1 + _slice_iter_0_0)]
TEST(DelinearizeTest, Jacobi2D_SlicePattern) {
    using desc = int64_t;

    // Symbolic stride
    auto _s0 = symbolic::symbol("_s0");
    auto assum_s0 = symbolic::Assumption::create<desc>(_s0);
    assum_s0.add_lower_bound(symbolic::integer(3)); // Must be >= 3 for -2 + _s0 >= 1
    assum_s0.constant(true);

    // Loop induction variables with bounds [0, _s0 - 3]
    auto iter0 = symbolic::symbol("_slice_iter_0_0");
    auto assum_iter0 = symbolic::Assumption::create<desc>(iter0);
    assum_iter0.add_lower_bound(symbolic::zero());
    assum_iter0.add_upper_bound(symbolic::sub(_s0, symbolic::integer(3)));
    assum_iter0.map(symbolic::add(iter0, symbolic::one()));

    auto iter1 = symbolic::symbol("_slice_iter_1_0");
    auto assum_iter1 = symbolic::Assumption::create<desc>(iter1);
    assum_iter1.add_lower_bound(symbolic::zero());
    assum_iter1.add_upper_bound(symbolic::sub(_s0, symbolic::integer(3)));
    assum_iter1.map(symbolic::add(iter1, symbolic::one()));

    symbolic::Assumptions assums;
    assums.insert({_s0, assum_s0});
    assums.insert({iter0, assum_iter0});
    assums.insert({iter1, assum_iter1});

    // Pattern 1: _tmp_5[_slice_iter_1_0 + (-2 + _s0)*_slice_iter_0_0]
    // This is a 2D access with stride (_s0 - 2)
    auto stride_tmp = symbolic::sub(_s0, symbolic::integer(2));
    auto expr_tmp = symbolic::add(iter1, symbolic::mul(stride_tmp, iter0));

    auto result_tmp = symbolic::delinearize(expr_tmp, assums);
    EXPECT_TRUE(result_tmp.success);
    EXPECT_EQ(result_tmp.dimensions.size(), 1);
    EXPECT_EQ(result_tmp.indices.size(), 2);
    EXPECT_TRUE(symbolic::eq(result_tmp.indices.at(0), iter0));
    EXPECT_TRUE(symbolic::eq(result_tmp.indices.at(1), iter1));
    EXPECT_TRUE(symbolic::eq(result_tmp.dimensions.at(0), stride_tmp));

    // Pattern 2: B[1 + _slice_iter_1_0 + _s0*(1 + _slice_iter_0_0)]
    // Expanded: 1 + _slice_iter_1_0 + _s0 + _s0*_slice_iter_0_0
    // This is a 2D access with indices (1 + iter0, 1 + iter1) and stride _s0
    auto offset_iter0 = symbolic::add(symbolic::one(), iter0);
    auto offset_iter1 = symbolic::add(symbolic::one(), iter1);
    auto expr_B = symbolic::add(offset_iter1, symbolic::mul(_s0, offset_iter0));

    auto result_B = symbolic::delinearize(expr_B, assums);
    EXPECT_TRUE(result_B.success);
    EXPECT_EQ(result_B.dimensions.size(), 1);
    EXPECT_EQ(result_B.indices.size(), 2);
    EXPECT_TRUE(symbolic::eq(result_B.indices.at(0), offset_iter0));
    EXPECT_TRUE(symbolic::eq(result_B.indices.at(1), offset_iter1));
    EXPECT_TRUE(symbolic::eq(result_B.dimensions.at(0), _s0));
}

// Test for simple 2D linearized access like _tmp_3[_i1 + _s0*_i0]
// Both loops iterate 0 to _s0 with the same bound
TEST(DelinearizeTest, Simple2D_SameBounds) {
    using desc = int64_t;

    // Symbolic stride
    auto _s0 = symbolic::symbol("_s0");
    auto assum_s0 = symbolic::Assumption::create<desc>(_s0);
    assum_s0.add_lower_bound(symbolic::integer(1));
    assum_s0.constant(true);

    // Loop induction variables with bounds [0, _s0-1]
    auto _i0 = symbolic::symbol("_i0");
    auto assum_i0 = symbolic::Assumption::create<desc>(_i0);
    assum_i0.add_lower_bound(symbolic::zero());
    assum_i0.add_upper_bound(symbolic::sub(_s0, symbolic::one()));
    assum_i0.tight_lower_bound(symbolic::zero());
    assum_i0.tight_upper_bound(symbolic::sub(_s0, symbolic::one()));

    auto _i1 = symbolic::symbol("_i1");
    auto assum_i1 = symbolic::Assumption::create<desc>(_i1);
    assum_i1.add_lower_bound(symbolic::zero());
    assum_i1.add_upper_bound(symbolic::sub(_s0, symbolic::one()));
    assum_i1.tight_lower_bound(symbolic::zero());
    assum_i1.tight_upper_bound(symbolic::sub(_s0, symbolic::one()));

    symbolic::Assumptions assums;
    assums.insert({_s0, assum_s0});
    assums.insert({_i0, assum_i0});
    assums.insert({_i1, assum_i1});

    // Pattern: _i1 + _s0*_i0
    auto expr = symbolic::add(_i1, symbolic::mul(_s0, _i0));

    std::cout << "Delinearizing: " << expr->__str__() << std::endl;
    for (auto& [sym, a] : assums) {
        std::cout << "  " << sym->get_name() << ": constant=" << a.constant() << ", map.is_null=" << a.map().is_null()
                  << std::endl;
    }

    auto result = symbolic::delinearize(expr, assums);

    std::cout << "Result: success=" << result.success << ", indices=" << result.indices.size()
              << ", dims=" << result.dimensions.size() << std::endl;
    for (auto& idx : result.indices) {
        std::cout << "  index: " << idx->__str__() << std::endl;
    }
    for (auto& dim : result.dimensions) {
        std::cout << "  dim: " << dim->__str__() << std::endl;
    }

    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.indices.size(), 2);
    EXPECT_EQ(result.dimensions.size(), 1);
    EXPECT_TRUE(symbolic::eq(result.indices.at(0), _i0));
    EXPECT_TRUE(symbolic::eq(result.indices.at(1), _i1));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(0), _s0));
}

// Test for 4D linearized access with repeated symbols in strides:
// _tmp_5[_i17 + _s1*_i16 + _s1*_s1*_i15 + _s0*_s1*_s1*_i14]
// Loops: _i14 in [0,_s0), _i15 in [0,_s0), _i16 in [0,_s1), _i17 in [0,_s1)
TEST(DelinearizeTest, Simple4D_RepeatedStrides) {
    using desc = int64_t;

    // Symbolic bounds
    auto _s0 = symbolic::symbol("_s0");
    auto assum_s0 = symbolic::Assumption::create<desc>(_s0);
    assum_s0.add_lower_bound(symbolic::integer(1));
    assum_s0.constant(true);

    auto _s1 = symbolic::symbol("_s1");
    auto assum_s1 = symbolic::Assumption::create<desc>(_s1);
    assum_s1.add_lower_bound(symbolic::integer(1));
    assum_s1.constant(true);

    // Loop induction variables
    auto _i14 = symbolic::symbol("_i14");
    auto assum_i14 = symbolic::Assumption::create<desc>(_i14);
    assum_i14.add_lower_bound(symbolic::zero());
    assum_i14.add_upper_bound(symbolic::sub(_s0, symbolic::one()));
    assum_i14.tight_lower_bound(symbolic::zero());
    assum_i14.tight_upper_bound(symbolic::sub(_s0, symbolic::one()));

    auto _i15 = symbolic::symbol("_i15");
    auto assum_i15 = symbolic::Assumption::create<desc>(_i15);
    assum_i15.add_lower_bound(symbolic::zero());
    assum_i15.add_upper_bound(symbolic::sub(_s0, symbolic::one()));
    assum_i15.tight_lower_bound(symbolic::zero());
    assum_i15.tight_upper_bound(symbolic::sub(_s0, symbolic::one()));

    auto _i16 = symbolic::symbol("_i16");
    auto assum_i16 = symbolic::Assumption::create<desc>(_i16);
    assum_i16.add_lower_bound(symbolic::zero());
    assum_i16.add_upper_bound(symbolic::sub(_s1, symbolic::one()));
    assum_i16.tight_lower_bound(symbolic::zero());
    assum_i16.tight_upper_bound(symbolic::sub(_s1, symbolic::one()));

    auto _i17 = symbolic::symbol("_i17");
    auto assum_i17 = symbolic::Assumption::create<desc>(_i17);
    assum_i17.add_lower_bound(symbolic::zero());
    assum_i17.add_upper_bound(symbolic::sub(_s1, symbolic::one()));
    assum_i17.tight_lower_bound(symbolic::zero());
    assum_i17.tight_upper_bound(symbolic::sub(_s1, symbolic::one()));

    symbolic::Assumptions assums;
    assums.insert({_s0, assum_s0});
    assums.insert({_s1, assum_s1});
    assums.insert({_i14, assum_i14});
    assums.insert({_i15, assum_i15});
    assums.insert({_i16, assum_i16});
    assums.insert({_i17, assum_i17});

    // Pattern: _i17 + _s1*_i16 + _s1*_s1*_i15 + _s0*_s1*_s1*_i14
    auto s1_sq = symbolic::mul(_s1, _s1);
    auto expr = symbolic::add(_i17, symbolic::mul(_s1, _i16));
    expr = symbolic::add(expr, symbolic::mul(s1_sq, _i15));
    expr = symbolic::add(expr, symbolic::mul(symbolic::mul(_s0, s1_sq), _i14));

    auto result = symbolic::delinearize(expr, assums);
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.indices.size(), 4);
    EXPECT_EQ(result.dimensions.size(), 3);
}

// Regression: expanded-form stride like `_s0*i + (-2)*i + j` (the distributed
// form of `(_s0 - 2)*i + j`) must delinearize to the same 2D shape as the
// factored form. Otherwise stride-based decomposition produces 3 groups
// {_s0:i, -2:i, 1:j} instead of {(_s0-2):i, 1:j} and fails dimension
// matching downstream (e.g. MapFusion).
TEST(DelinearizeTest, ExpandedNegativeIntegerStride) {
    using desc = int64_t;

    auto _s0 = symbolic::symbol("_s0");
    auto assum_s0 = symbolic::Assumption::create<desc>(_s0);
    assum_s0.add_lower_bound(symbolic::integer(3));
    assum_s0.constant(true);

    auto i = symbolic::symbol("_i0");
    auto assum_i = symbolic::Assumption::create<desc>(i);
    assum_i.add_lower_bound(symbolic::zero());
    assum_i.add_upper_bound(symbolic::sub(_s0, symbolic::integer(3)));
    assum_i.map(symbolic::add(i, symbolic::one()));

    auto j = symbolic::symbol("_i1");
    auto assum_j = symbolic::Assumption::create<desc>(j);
    assum_j.add_lower_bound(symbolic::zero());
    assum_j.add_upper_bound(symbolic::sub(_s0, symbolic::integer(3)));
    assum_j.map(symbolic::add(j, symbolic::one()));

    symbolic::Assumptions assums;
    assums.insert({_s0, assum_s0});
    assums.insert({i, assum_i});
    assums.insert({j, assum_j});

    // Expanded form: _s0*i + (-2)*i + j  (equivalent to (_s0 - 2)*i + j)
    auto expr = symbolic::add(symbolic::add(symbolic::mul(_s0, i), symbolic::mul(symbolic::integer(-2), i)), j);
    expr = symbolic::expand(expr);

    auto result = symbolic::delinearize(expr, assums);
    EXPECT_TRUE(result.success);
    ASSERT_EQ(result.indices.size(), 2u);
    EXPECT_EQ(result.dimensions.size(), 1u);
    EXPECT_TRUE(symbolic::eq(result.indices.at(0), i));
    EXPECT_TRUE(symbolic::eq(result.indices.at(1), j));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(0), symbolic::sub(_s0, symbolic::integer(2))));
}

// Regression: 3D expanded form arising from heat_3d after the producer's tmp
// stride `(_s0-2)` cascades through. The consumer access on `_tmp_11`:
//   4*i - 2*j + k - 4*_s0*i + _s0*j + _s0^2*i
// must recover the 3D shape `[(_s0-2)^2, (_s0-2), 1]` with indices `[i, j, k]`.
// Several stride monomials here are non-positive (-4*_s0, -2, 4) and must be
// merged into the parametric sibling sharing the same index.
TEST(DelinearizeTest, ExpandedSquaredSymbolicStride3D) {
    using desc = int64_t;

    auto _s0 = symbolic::symbol("_s0");
    auto assum_s0 = symbolic::Assumption::create<desc>(_s0);
    assum_s0.add_lower_bound(symbolic::integer(3));
    assum_s0.constant(true);

    auto i = symbolic::symbol("_i36");
    auto assum_i = symbolic::Assumption::create<desc>(i);
    assum_i.add_lower_bound(symbolic::zero());
    assum_i.add_upper_bound(symbolic::sub(_s0, symbolic::integer(3)));
    assum_i.map(symbolic::add(i, symbolic::one()));

    auto j = symbolic::symbol("_i37");
    auto assum_j = symbolic::Assumption::create<desc>(j);
    assum_j.add_lower_bound(symbolic::zero());
    assum_j.add_upper_bound(symbolic::sub(_s0, symbolic::integer(3)));
    assum_j.map(symbolic::add(j, symbolic::one()));

    auto k = symbolic::symbol("_i38");
    auto assum_k = symbolic::Assumption::create<desc>(k);
    assum_k.add_lower_bound(symbolic::zero());
    assum_k.add_upper_bound(symbolic::sub(_s0, symbolic::integer(3)));
    assum_k.map(symbolic::add(k, symbolic::one()));

    symbolic::Assumptions assums;
    assums.insert({_s0, assum_s0});
    assums.insert({i, assum_i});
    assums.insert({j, assum_j});
    assums.insert({k, assum_k});

    // 4*i - 2*j + k - 4*_s0*i + _s0*j + _s0^2*i
    // == (_s0-2)^2 * i + (_s0-2) * j + k
    auto s0_sq = symbolic::mul(_s0, _s0);
    auto expr = symbolic::add(symbolic::mul(symbolic::integer(4), i), symbolic::mul(symbolic::integer(-2), j));
    expr = symbolic::add(expr, k);
    expr = symbolic::add(expr, symbolic::mul(symbolic::integer(-4), symbolic::mul(_s0, i)));
    expr = symbolic::add(expr, symbolic::mul(_s0, j));
    expr = symbolic::add(expr, symbolic::mul(s0_sq, i));
    expr = symbolic::expand(expr);

    auto result = symbolic::delinearize(expr, assums);
    EXPECT_TRUE(result.success);
    ASSERT_EQ(result.indices.size(), 3u);
    EXPECT_EQ(result.dimensions.size(), 2u);
    EXPECT_TRUE(symbolic::eq(result.indices.at(0), i));
    EXPECT_TRUE(symbolic::eq(result.indices.at(1), j));
    EXPECT_TRUE(symbolic::eq(result.indices.at(2), k));

    // dimensions are stride ratios: outer-stride/mid-stride and mid-stride/inner-stride.
    // Strides peel as [(_s0-2)^2, (_s0-2), 1], yielding dims [(_s0-2), (_s0-2)].
    auto stride_mid = symbolic::sub(_s0, symbolic::integer(2));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(0), stride_mid));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(1), stride_mid));
}

// ---------------------------------------------------------------------------
// Halo / stencil delinearization that requires coupled-constraint reasoning.
//
// Pattern: a stencil access `A[x + kx][y + ky]` lowered to the linearized
// form `N*(x + kx) + (y + ky)`. With per-indvar bounds alone:
//
//     x, y in [0, N-1]   ;   kx, ky in [0, K-1]
//
// the loose upper bound on the inner residue `y + ky` is `(N-1) + (K-1)
// = N + K - 2`, which is >= N (the outer stride) whenever K >= 2. So the
// peel cannot prove the stride dominates and delinearize aborts -- even
// though the access is in fact a clean 2D access into an N x N array,
// because the stencil is guarded by `0 <= x + kx < N` and likewise for y.
//
// The guard's CNF literal `x + kx + 1 - N <= 0` (etc.) is registered by
// `AssumptionsAnalysis` as a *constraint* on every generator it mentions
// (`Assumption::constraints()`). The delinearize residue check goes
// through `BoundAnalysis`, which projects each constraint onto one symbol
// at a time -- losing the coupling needed to bound the SUM `y + ky` by
// `N - 1`.
//
// These tests pin down the gap and the fix: with the coupled-constraint
// upper bound applied to the residue sum, delinearize cleanly recovers
// the natural 2D / 3D shape.
// ---------------------------------------------------------------------------
TEST(DelinearizeTest, Halo2D_RequiresCoupledConstraint) {
    using desc = int64_t;

    constexpr long long N = 5;
    constexpr long long K = 3;

    auto make_iv = [&](const std::string& name, long long ub) {
        auto s = symbolic::symbol(name);
        auto a = symbolic::Assumption::create<desc>(s);
        a.add_lower_bound(symbolic::zero());
        a.add_upper_bound(symbolic::integer(ub - 1));
        a.map(symbolic::add(s, symbolic::one()));
        return std::make_pair(s, a);
    };

    auto [x, ax] = make_iv("x", N);
    auto [y, ay] = make_iv("y", N);
    auto [kx, akx] = make_iv("kx", K);
    auto [ky, aky] = make_iv("ky", K);

    // In-bounds guard literals (canonical `delta <= 0`):
    //   x + kx <= N - 1  ->  x + kx - (N-1) <= 0
    //   y + ky <= N - 1  ->  y + ky - (N-1) <= 0
    auto c_x = symbolic::expand(symbolic::sub(symbolic::add(x, kx), symbolic::integer(N - 1)));
    auto c_y = symbolic::expand(symbolic::sub(symbolic::add(y, ky), symbolic::integer(N - 1)));
    ax.add_constraint(c_x);
    akx.add_constraint(c_x);
    ay.add_constraint(c_y);
    aky.add_constraint(c_y);

    symbolic::Assumptions assums;
    assums.insert({x, ax});
    assums.insert({y, ay});
    assums.insert({kx, akx});
    assums.insert({ky, aky});

    // expr = N*(x + kx) + (y + ky)  =  N*x + N*kx + y + ky
    auto expr = symbolic::add(symbolic::mul(symbolic::integer(N), symbolic::add(x, kx)), symbolic::add(y, ky));

    auto result = symbolic::delinearize(expr, assums);

    ASSERT_TRUE(result.success);
    ASSERT_EQ(result.indices.size(), 2u);
    ASSERT_EQ(result.dimensions.size(), 1u);
    EXPECT_TRUE(symbolic::eq(result.indices.at(0), symbolic::add(x, kx)));
    EXPECT_TRUE(symbolic::eq(result.indices.at(1), symbolic::add(y, ky)));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(0), symbolic::integer(N)));
}

TEST(DelinearizeTest, Halo3D_RequiresCoupledConstraints) {
    using desc = int64_t;

    constexpr long long N = 5;
    constexpr long long K = 3;
    constexpr long long N2 = N * N;

    auto make_iv = [&](const std::string& name, long long ub) {
        auto s = symbolic::symbol(name);
        auto a = symbolic::Assumption::create<desc>(s);
        a.add_lower_bound(symbolic::zero());
        a.add_upper_bound(symbolic::integer(ub - 1));
        a.map(symbolic::add(s, symbolic::one()));
        return std::make_pair(s, a);
    };

    auto [x, ax] = make_iv("x", N);
    auto [y, ay] = make_iv("y", N);
    auto [z, az] = make_iv("z", N);
    auto [kx, akx] = make_iv("kx", K);
    auto [ky, aky] = make_iv("ky", K);
    auto [kz, akz] = make_iv("kz", K);

    // Three guard literals, one per axis.
    auto c_x = symbolic::expand(symbolic::sub(symbolic::add(x, kx), symbolic::integer(N - 1)));
    auto c_y = symbolic::expand(symbolic::sub(symbolic::add(y, ky), symbolic::integer(N - 1)));
    auto c_z = symbolic::expand(symbolic::sub(symbolic::add(z, kz), symbolic::integer(N - 1)));
    ax.add_constraint(c_x);
    akx.add_constraint(c_x);
    ay.add_constraint(c_y);
    aky.add_constraint(c_y);
    az.add_constraint(c_z);
    akz.add_constraint(c_z);

    symbolic::Assumptions assums;
    assums.insert({x, ax});
    assums.insert({y, ay});
    assums.insert({z, az});
    assums.insert({kx, akx});
    assums.insert({ky, aky});
    assums.insert({kz, akz});

    // expr = N^2 * (x+kx) + N * (y+ky) + (z+kz)
    auto expr = symbolic::
        add(symbolic::mul(symbolic::integer(N2), symbolic::add(x, kx)),
            symbolic::add(symbolic::mul(symbolic::integer(N), symbolic::add(y, ky)), symbolic::add(z, kz)));

    auto result = symbolic::delinearize(expr, assums);

    ASSERT_TRUE(result.success);
    ASSERT_EQ(result.indices.size(), 3u);
    ASSERT_EQ(result.dimensions.size(), 2u);
    EXPECT_TRUE(symbolic::eq(result.indices.at(0), symbolic::add(x, kx)));
    EXPECT_TRUE(symbolic::eq(result.indices.at(1), symbolic::add(y, ky)));
    EXPECT_TRUE(symbolic::eq(result.indices.at(2), symbolic::add(z, kz)));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(0), symbolic::integer(N)));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(1), symbolic::integer(N)));
}

// ---------------------------------------------------------------------------
// im2col: ResNet's first 7x7 stride-2 conv lowering. The input access into the
// 4D image `_1[n][c][h][w]` (linearized) is:
//
//   in_idx = -3 + 224*(-3 + ((c0/7)%7) + 2*((n0/112)%112))
//          + 50176*(c0/49) + 150528*(n0/12544) + (c0%7) + 2*(n0%112)
//
// Or, in the un-collapsed 6D form:
//
//   in_idx = 150528*n + 50176*c + 224*(2*hout + kh - 3) + (2*wout + kw - 3)
//
// Both forms must delinearize to the 4D shape (?, Cin, Hin, Hin). The halo
// guard `0 <= h_in < Hin` and `0 <= w_in < Hin` is registered as constraints
// on (hout, kh) and (wout, kw) respectively.
// ---------------------------------------------------------------------------
TEST(DelinearizeTest, Im2colExplicit6D_RequiresOffsetAwareStrideCheck) {
    using desc = int64_t;

    constexpr long long kN = 32;
    constexpr long long kCin = 3;
    constexpr long long kHin = 224;
    constexpr long long kHout = 112;
    constexpr long long kKh = 7;

    auto make_iv = [&](const std::string& name, long long ub) {
        auto s = symbolic::symbol(name);
        auto a = symbolic::Assumption::create<desc>(s);
        a.add_lower_bound(symbolic::zero());
        a.add_upper_bound(symbolic::integer(ub - 1));
        a.map(symbolic::add(s, symbolic::one()));
        return std::make_pair(s, a);
    };

    auto [n, an] = make_iv("n", kN);
    auto [c, ac] = make_iv("c", kCin);
    auto [hout, ahout] = make_iv("hout", kHout);
    auto [wout, awout] = make_iv("wout", kHout);
    auto [kh, akh] = make_iv("kh", kKh);
    auto [kw, akw] = make_iv("kw", kKh);

    // In-bounds guard literals:
    //   h_in = 2*hout + kh - 3  in [0, Hin-1]
    //   w_in = 2*wout + kw - 3  in [0, Hin-1]
    // Upper-bound literals canonicalised to `delta <= 0`:
    //   2*hout + kh - 3 - (Hin - 1) <= 0  ->  2*hout + kh - (Hin + 2) <= 0
    //   2*wout + kw - (Hin + 2) <= 0
    auto c_h_ub = symbolic::expand(
        symbolic::sub(symbolic::add(symbolic::mul(symbolic::integer(2), hout), kh), symbolic::integer(kHin + 2))
    );
    auto c_w_ub = symbolic::expand(
        symbolic::sub(symbolic::add(symbolic::mul(symbolic::integer(2), wout), kw), symbolic::integer(kHin + 2))
    );
    // Lower-bound literals (`delta <= 0` form of `h_in >= 0`):
    //   -(2*hout + kh - 3) <= 0  ->  -2*hout - kh + 3 <= 0
    auto c_h_lb = symbolic::
        expand(symbolic::sub(symbolic::integer(3), symbolic::add(symbolic::mul(symbolic::integer(2), hout), kh)));
    auto c_w_lb = symbolic::
        expand(symbolic::sub(symbolic::integer(3), symbolic::add(symbolic::mul(symbolic::integer(2), wout), kw)));
    ahout.add_constraint(c_h_ub);
    akh.add_constraint(c_h_ub);
    awout.add_constraint(c_w_ub);
    akw.add_constraint(c_w_ub);
    ahout.add_constraint(c_h_lb);
    akh.add_constraint(c_h_lb);
    awout.add_constraint(c_w_lb);
    akw.add_constraint(c_w_lb);

    symbolic::Assumptions assums;
    assums.insert({n, an});
    assums.insert({c, ac});
    assums.insert({hout, ahout});
    assums.insert({wout, awout});
    assums.insert({kh, akh});
    assums.insert({kw, akw});

    // in_idx = 150528*n + 50176*c + 224*(2*hout + kh - 3) + (2*wout + kw - 3)
    auto h_in = symbolic::sub(symbolic::add(symbolic::mul(symbolic::integer(2), hout), kh), symbolic::integer(kKh / 2));
    auto w_in = symbolic::sub(symbolic::add(symbolic::mul(symbolic::integer(2), wout), kw), symbolic::integer(kKh / 2));
    auto expr = symbolic::
        add(symbolic::
                add(symbolic::
                        add(symbolic::mul(symbolic::integer(kN * kCin * kHin * kHin / kN), n),
                            symbolic::mul(symbolic::integer(kHin * kHin), c)),
                    symbolic::mul(symbolic::integer(kHin), h_in)),
            w_in);

    auto result = symbolic::delinearize(expr, assums);

    ASSERT_TRUE(result.success);
    // Expected 4D shape: (?, Cin, Hin, Hin)
    ASSERT_EQ(result.indices.size(), 4u);
    ASSERT_EQ(result.dimensions.size(), 3u);
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(0), symbolic::integer(kCin)));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(1), symbolic::integer(kHin)));
    EXPECT_TRUE(symbolic::eq(result.dimensions.at(2), symbolic::integer(kHin)));
}
