#include "sdfg/tiles/transformations/overlapped_tiling.h"

#include <gtest/gtest.h>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/for.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"

using namespace sdfg;

namespace {

/**
 *   for t in [0, T):
 *     map i in [1, N - 1): B[i] = A[i - 1] + A[i] + A[i + 1 + shift]
 *     map j in [1, N - 1): A[j] = B[j - 1] + B[j] + B[j + 1]
 */
structured_control_flow::For& jacobi_1d(builder::StructuredSDFGBuilder& builder, bool time_in_subset = false) {
    types::Scalar index(types::PrimitiveType::Int64);
    builder.add_container("T", index, true);
    builder.add_container("N", index, true);
    builder.add_container("t", index);
    builder.add_container("i", index);
    builder.add_container("j", index);
    types::Scalar element(types::PrimitiveType::Double);
    types::Pointer pointer(element);
    builder.add_container("A", types::Pointer(), true);
    builder.add_container("B", types::Pointer(), true);

    auto t = symbolic::symbol("t");
    auto N = symbolic::symbol("N");
    auto& time = builder.add_for(
        builder.subject().root(),
        t,
        symbolic::Lt(t, symbolic::symbol("T")),
        symbolic::zero(),
        symbolic::add(t, symbolic::one())
    );
    auto step = [&](const std::string& counter, const std::string& in, const std::string& out, bool uses_time) {
        auto i = symbolic::symbol(counter);
        auto& loop = builder.add_map(
            time.root(),
            i,
            symbolic::Lt(i, symbolic::sub(N, symbolic::one())),
            symbolic::one(),
            symbolic::add(i, symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        auto& block = builder.add_block(loop.root());
        auto& source = builder.add_access(block, in);
        auto& target = builder.add_access(block, out);
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::fp_fma, "_out", {"_in1", "_in2", "_in3"});
        auto right = symbolic::add(i, symbolic::one());
        if (uses_time) {
            right = symbolic::add(right, t);
        }
        builder.add_computational_memlet(block, source, tasklet, "_in1", {symbolic::sub(i, symbolic::one())}, pointer);
        builder.add_computational_memlet(block, source, tasklet, "_in2", {i}, pointer);
        builder.add_computational_memlet(block, source, tasklet, "_in3", {right}, pointer);
        builder.add_computational_memlet(block, tasklet, "_out", target, {i}, pointer);
    };
    step("i", "A", "B", time_in_subset);
    step("j", "B", "A", false);
    return time;
}

} // namespace

TEST(OverlappedTilingTest, Jacobi1DRunsBandsOfIndependentTiles) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& time = jacobi_1d(builder);
    analysis::AnalysisManager analysis_manager(builder.subject());

    transformations::OverlappedTiling tiling(time, 64, 4);
    ASSERT_TRUE(tiling.can_be_applied(builder, analysis_manager));
    EXPECT_EQ(tiling.radius(), 2);
    tiling.apply(builder, analysis_manager);

    // Allocations of the shadows, the band loop, their releases.
    auto& root = builder.subject().root();
    auto* band = tiling.band_loop();
    ASSERT_NE(band, nullptr);
    EXPECT_EQ(root.index(*band), 2);
    EXPECT_EQ(root.size(), 5);
    EXPECT_TRUE(symbolic::eq(band->update(), symbolic::add(band->indvar(), symbolic::integer(4))));

    // The band: its tiles, then the copies of the shadows back.
    auto* tiles = tiling.tile_map();
    ASSERT_NE(tiles, nullptr);
    EXPECT_EQ(&band->root().at(0), tiles);
    EXPECT_EQ(band->root().size(), 3);
    EXPECT_TRUE(symbolic::eq(tiles->update(), symbolic::add(tiles->indvar(), symbolic::integer(64))));

    // A tile: copies into its buffers, the band's time steps, copies of its rows into the shadows.
    ASSERT_EQ(tiles->root().size(), 5);
    EXPECT_EQ(&tiles->root().at(2), &time);
    EXPECT_TRUE(symbolic::eq(time.init(), band->indvar()));
    EXPECT_TRUE(builder.subject().exists("__ot_buf_A0"));
    EXPECT_TRUE(builder.subject().exists("__ot_buf_B0"));

    // The first step at the band's first time step computes the tile's rows and the 2 * 3 + 1 the band still reads.
    auto* first = dynamic_cast<structured_control_flow::StructuredLoop*>(&time.root().at(0));
    ASSERT_NE(first, nullptr);
    auto at_start = symbolic::subs(first->init(), time.indvar(), band->indvar());
    EXPECT_TRUE(symbolic::uses(at_start, tiles->indvar()->get_name()));
    // The tile of counter 63 starts at element 64: the map counts from the first element, 1.
    auto lowest = symbolic::subs(at_start, tiles->indvar(), symbolic::integer(63));
    EXPECT_TRUE(symbolic::eq(lowest, symbolic::integer(64 - 7))) << lowest->__str__();
}

TEST(OverlappedTilingTest, UniformBandsRunEveryStepOverTheFirstStepsRows) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& time = jacobi_1d(builder);
    analysis::AnalysisManager analysis_manager(builder.subject());

    transformations::OverlappedTiling tiling(time, 64, 4, /*uniform=*/true);
    ASSERT_TRUE(tiling.can_be_applied(builder, analysis_manager));
    tiling.apply(builder, analysis_manager);

    for (size_t s = 0; s < time.root().size(); ++s) {
        auto* step = dynamic_cast<structured_control_flow::StructuredLoop*>(&time.root().at(s));
        ASSERT_NE(step, nullptr);
        EXPECT_FALSE(symbolic::uses(step->init(), time.indvar()->get_name()));
        EXPECT_FALSE(symbolic::uses(step->condition(), time.indvar()->get_name()));
    }
    auto* first = dynamic_cast<structured_control_flow::StructuredLoop*>(&time.root().at(0));
    auto lowest = symbolic::subs(first->init(), tiling.tile_map()->indvar(), symbolic::integer(63));
    EXPECT_TRUE(symbolic::eq(lowest, symbolic::integer(64 - 7))) << lowest->__str__();
}

TEST(OverlappedTilingTest, StagedBandsLeaveTheBuffersToTheTargetAndReportTheOwnedRows) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& time = jacobi_1d(builder);
    analysis::AnalysisManager analysis_manager(builder.subject());

    transformations::OverlappedTiling tiling(time, 64, 4, /*uniform=*/true, /*staged=*/true);
    ASSERT_TRUE(tiling.can_be_applied(builder, analysis_manager));
    tiling.apply(builder, analysis_manager);

    EXPECT_FALSE(builder.subject().exists("__ot_buf_A0"));
    // The tile holds only the band's time loop; the steps access the containers themselves.
    ASSERT_EQ(tiling.tile_map()->root().size(), 1);
    EXPECT_EQ(&tiling.tile_map()->root().at(0), &time);
    ASSERT_EQ(tiling.owned().size(), 2);
    for (auto& owned : tiling.owned()) {
        EXPECT_TRUE(builder.subject().exists(owned.shadow));
        EXPECT_TRUE(symbolic::eq(owned.extent, symbolic::integer(64)));
        auto low = symbolic::subs(owned.low, tiling.tile_map()->indvar(), symbolic::integer(64));
        EXPECT_TRUE(symbolic::eq(low, symbolic::integer(65))) << low->__str__();
    }
}

TEST(OverlappedTilingTest, TilesStartAtTheOriginTheirBoundariesAlignTo) {
    // From origin 0, tile k owns [64 k, 64 k + 64): the first owns from the first element computed, 1.
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& time = jacobi_1d(builder);
    analysis::AnalysisManager analysis_manager(builder.subject());

    transformations::OverlappedTiling tiling(time, 64, 4, /*uniform=*/true, /*staged=*/true, /*origin=*/0);
    ASSERT_TRUE(tiling.can_be_applied(builder, analysis_manager));
    tiling.apply(builder, analysis_manager);

    auto counter = tiling.tile_map()->indvar();
    for (auto& owned : tiling.owned()) {
        auto second = symbolic::subs(owned.low, counter, symbolic::integer(64));
        EXPECT_TRUE(symbolic::eq(second, symbolic::integer(64))) << second->__str__();
        // The first tile's steps compute from element 1 on, as they did.
        auto* first = dynamic_cast<structured_control_flow::StructuredLoop*>(&time.root().at(0));
        auto from = symbolic::subs(first->init(), counter, symbolic::zero());
        EXPECT_TRUE(symbolic::eq(from, symbolic::one())) << from->__str__();
    }

    // An origin past the first element computed leaves it to no tile.
    builder::StructuredSDFGBuilder other("sdfg_test", FunctionType_CPU);
    auto& late = jacobi_1d(other);
    analysis::AnalysisManager other_manager(other.subject());
    transformations::OverlappedTiling past(late, 64, 4, true, true, /*origin=*/2);
    EXPECT_FALSE(past.can_be_applied(other, other_manager));
}

TEST(OverlappedTilingTest, StepsThatUseTheTimeCounterAreRejected) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& time = jacobi_1d(builder, true);
    analysis::AnalysisManager analysis_manager(builder.subject());

    transformations::OverlappedTiling tiling(time, 64, 4);
    EXPECT_FALSE(tiling.can_be_applied(builder, analysis_manager));
}
