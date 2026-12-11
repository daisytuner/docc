#include <gtest/gtest.h>

#include "docc/target/omp/schedule.h"
#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/tiles/analysis/tile_analysis.h"
#include "sdfg/tiles/tile.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"

using namespace sdfg;
namespace omp = docc::target::omp;

// OpenMP (CPU-parallel) map, tile shared across threads -> cooperation cannot use a
// private stack, so the required space is Global.
TEST(OMPTileAnalysisTest, CpuParallel_CooperativeGlobal) {
    builder::StructuredSDFGBuilder builder("ta_omp_coop", FunctionType_CPU);
    auto& root = builder.subject().root();
    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    types::Pointer opaque;
    builder.add_container("i", sym);
    builder.add_container("t", sym);
    builder.add_container("N", sym, true);
    builder.add_container("A", ptr, true);
    builder.add_container("C", opaque, true);

    auto i = symbolic::symbol("i");
    auto t = symbolic::symbol("t");
    auto N = symbolic::symbol("N");
    auto& map_i = builder.add_map(
        root,
        i,
        symbolic::Lt(i, N),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1)),
        omp::ScheduleType_OMP::create()
    );
    auto& loop_t = builder.add_for(
        map_i.root(),
        t,
        symbolic::Lt(t, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(t, symbolic::integer(1))
    );
    auto& block = builder.add_block(loop_t.root());
    auto& a_in = builder.add_access(block, "A");
    auto& c_out = builder.add_access(block, "C");
    auto& tk = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, a_in, tk, "_in", {t}, ptr); // A[t]: i not in base -> cooperative
    builder.add_computational_memlet(block, tk, "_out", c_out, {t}, ptr);

    analysis::AnalysisManager am(builder.subject());
    auto& ta = am.get<tiles::TileAnalysis>();
    const auto* tile = ta.tile(loop_t, "A");
    ASSERT_NE(tile, nullptr);
    ASSERT_EQ(tile->axes().size(), 1u);
    EXPECT_FALSE(tile->axes()[0].schedule().has_scratchpad());
    EXPECT_EQ(tile->axes()[0].role(), tiles::Role::Cooperative);
    EXPECT_EQ(tile->axes()[0].schedule().level(), tiles::Level::Device);
    EXPECT_TRUE(tile->cooperative());
    EXPECT_EQ(tile->required_space(), tiles::Space::Global);
}

// OpenMP map whose indvar addresses the base -> per-thread private (registers).
TEST(OMPTileAnalysisTest, CpuParallel_PerThreadRegisters) {
    builder::StructuredSDFGBuilder builder("ta_omp_perthread", FunctionType_CPU);
    auto& root = builder.subject().root();
    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    types::Pointer opaque;
    builder.add_container("i", sym);
    builder.add_container("t", sym);
    builder.add_container("N", sym, true);
    builder.add_container("A", ptr, true);
    builder.add_container("C", opaque, true);

    auto i = symbolic::symbol("i");
    auto t = symbolic::symbol("t");
    auto N = symbolic::symbol("N");
    auto& map_i = builder.add_map(
        root,
        i,
        symbolic::Lt(i, N),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1)),
        omp::ScheduleType_OMP::create()
    );
    auto& loop_t = builder.add_for(
        map_i.root(),
        t,
        symbolic::Lt(t, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(t, symbolic::integer(1))
    );
    auto& block = builder.add_block(loop_t.root());
    auto& a_in = builder.add_access(block, "A");
    auto& c_out = builder.add_access(block, "C");
    auto& tk = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    auto idx = symbolic::add(symbolic::mul(i, symbolic::integer(8)), t); // A[i*8+t]: i in base -> private
    builder.add_computational_memlet(block, a_in, tk, "_in", {idx}, ptr);
    builder.add_computational_memlet(block, tk, "_out", c_out, {t}, ptr);

    analysis::AnalysisManager am(builder.subject());
    auto& ta = am.get<tiles::TileAnalysis>();
    const auto* tile = ta.tile(loop_t, "A");
    ASSERT_NE(tile, nullptr);
    ASSERT_EQ(tile->axes().size(), 1u);
    EXPECT_FALSE(tile->axes()[0].schedule().has_scratchpad());
    EXPECT_EQ(tile->axes()[0].role(), tiles::Role::Private);
    EXPECT_FALSE(tile->cooperative());
    EXPECT_EQ(tile->required_space(), tiles::Space::Register);
}
