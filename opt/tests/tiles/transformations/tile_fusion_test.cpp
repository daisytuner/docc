#include "sdfg/tiles/transformations/tile_fusion.h"

#include <gtest/gtest.h>

#include <functional>
#include <set>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/stdlib/memmove.h"
#include "sdfg/loops/transformations/loop_tiling.h"
#include "sdfg/passes/structured_control_flow/dead_cfg_elimination.h"
#include "sdfg/passes/structured_control_flow/sequence_fusion.h"
#include "sdfg/structured_control_flow/for.h"
#include "sdfg/structured_control_flow/if_else.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/tiles/layout.h"
#include "sdfg/tiles/library_nodes/tile_copy_node.h"
#include "sdfg/tiles/tile_target.h"
#include "sdfg/tiles/tile_target_registry.h"
#include "sdfg/tiles/tiled_copy.h"
#include "sdfg/types/array.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"

namespace tile_fusion_test {

using namespace sdfg;

/**
 * Helper: Build a Jacobi-1D-like SDFG with two Maps inside a For time loop.
 *
 *   for t = 0..TSTEPS:
 *     map i = 0..N-2: B[1+i] = 0.333*(A[i] + A[1+i] + A[2+i])
 *     map j = 0..N-2: A[1+j] = 0.333*(B[j] + B[1+j] + B[2+j])
 *
 * Returns the builder (not moved), along with references to the two maps. With `opaque`, A and B are declared as
 * opaque pointers and accessed as `double*`.
 */
struct Jacobi1DFixture {
    std::unique_ptr<builder::StructuredSDFGBuilder> builder;
    structured_control_flow::Map* map_k1 = nullptr;
    structured_control_flow::Map* map_k2 = nullptr;
    structured_control_flow::StructuredLoop* loop_t = nullptr;

    void build(bool opaque = false) {
        builder = std::make_unique<builder::StructuredSDFGBuilder>("jacobi_1d", FunctionType_CPU);

        types::Scalar sym_desc(types::PrimitiveType::Int64);
        builder->add_container("TSTEPS", sym_desc, true);
        builder->add_container("N", sym_desc, true);
        builder->add_container("t", sym_desc);
        builder->add_container("i", sym_desc);
        builder->add_container("j", sym_desc);

        types::Scalar elem_desc(types::PrimitiveType::Double);
        builder->add_container("tmp1", elem_desc);
        builder->add_container("tmp2", elem_desc);
        builder->add_container("tmp3", elem_desc);
        builder->add_container("tmp4", elem_desc);

        types::Array array_1d(elem_desc, symbolic::symbol("N"));
        types::Pointer pointer_1d(elem_desc);
        const types::IType& desc_1d = opaque ? static_cast<const types::IType&>(pointer_1d) : array_1d;
        builder->add_container("A", opaque ? static_cast<const types::IType&>(types::Pointer()) : array_1d, true);
        builder->add_container("B", opaque ? static_cast<const types::IType&>(types::Pointer()) : array_1d, true);

        auto& root = builder->subject().root();

        // Time loop
        auto& time_loop = builder->add_for(
            root,
            symbolic::symbol("t"),
            symbolic::Lt(symbolic::symbol("t"), symbolic::symbol("TSTEPS")),
            symbolic::integer(0),
            symbolic::add(symbolic::symbol("t"), symbolic::integer(1))
        );
        loop_t = &time_loop;
        auto& body_t = time_loop.root();

        // K1: map i = 0..N-2: B[1+i] = 0.333 * (A[i] + A[1+i] + A[2+i])
        auto& k1 = builder->add_map(
            body_t,
            symbolic::symbol("i"),
            symbolic::Lt(symbolic::symbol("i"), symbolic::sub(symbolic::symbol("N"), symbolic::integer(2))),
            symbolic::integer(0),
            symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        map_k1 = &k1;
        {
            // Block 1: tmp1 = A[i] + A[1+i]
            auto& block1 = builder->add_block(k1.root());
            auto& a_in1 = builder->add_access(block1, "A");
            auto& tasklet1 = builder->add_tasklet(block1, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
            auto& tmp1_out = builder->add_access(block1, "tmp1");
            builder->add_computational_memlet(block1, a_in1, tasklet1, "_in1", {symbolic::symbol("i")}, desc_1d);
            builder->add_computational_memlet(
                block1, a_in1, tasklet1, "_in2", {symbolic::add(symbolic::symbol("i"), symbolic::integer(1))}, desc_1d
            );
            builder->add_computational_memlet(block1, tasklet1, "_out", tmp1_out, {});

            // Block 2: tmp2 = tmp1 + A[2+i]
            auto& block2 = builder->add_block(k1.root());
            auto& tmp1_in = builder->add_access(block2, "tmp1");
            auto& a_in2 = builder->add_access(block2, "A");
            auto& tasklet2 = builder->add_tasklet(block2, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
            auto& tmp2_out = builder->add_access(block2, "tmp2");
            builder->add_computational_memlet(block2, tmp1_in, tasklet2, "_in1", {});
            builder->add_computational_memlet(
                block2, a_in2, tasklet2, "_in2", {symbolic::add(symbolic::symbol("i"), symbolic::integer(2))}, desc_1d
            );
            builder->add_computational_memlet(block2, tasklet2, "_out", tmp2_out, {});

            // Block 3: B[1+i] = 0.333 * tmp2
            auto& block3 = builder->add_block(k1.root());
            auto& tmp2_in = builder->add_access(block3, "tmp2");
            auto& const_node = builder->add_constant(block3, "0.333", elem_desc);
            auto& tasklet3 = builder->add_tasklet(block3, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
            auto& b_out = builder->add_access(block3, "B");
            builder->add_computational_memlet(block3, const_node, tasklet3, "_in1", {});
            builder->add_computational_memlet(block3, tmp2_in, tasklet3, "_in2", {});
            builder->add_computational_memlet(
                block3, tasklet3, "_out", b_out, {symbolic::add(symbolic::symbol("i"), symbolic::integer(1))}, desc_1d
            );
        }

        // K2: map j = 0..N-2: A[1+j] = 0.333 * (B[j] + B[1+j] + B[2+j])
        auto& k2 = builder->add_map(
            body_t,
            symbolic::symbol("j"),
            symbolic::Lt(symbolic::symbol("j"), symbolic::sub(symbolic::symbol("N"), symbolic::integer(2))),
            symbolic::integer(0),
            symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        map_k2 = &k2;
        {
            // Block 1: tmp3 = B[j] + B[1+j]
            auto& block1 = builder->add_block(k2.root());
            auto& b_in1 = builder->add_access(block1, "B");
            auto& tasklet1 = builder->add_tasklet(block1, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
            auto& tmp3_out = builder->add_access(block1, "tmp3");
            builder->add_computational_memlet(block1, b_in1, tasklet1, "_in1", {symbolic::symbol("j")}, desc_1d);
            builder->add_computational_memlet(
                block1, b_in1, tasklet1, "_in2", {symbolic::add(symbolic::symbol("j"), symbolic::integer(1))}, desc_1d
            );
            builder->add_computational_memlet(block1, tasklet1, "_out", tmp3_out, {});

            // Block 2: tmp4 = tmp3 + B[2+j]
            auto& block2 = builder->add_block(k2.root());
            auto& tmp3_in = builder->add_access(block2, "tmp3");
            auto& b_in2 = builder->add_access(block2, "B");
            auto& tasklet2 = builder->add_tasklet(block2, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
            auto& tmp4_out = builder->add_access(block2, "tmp4");
            builder->add_computational_memlet(block2, tmp3_in, tasklet2, "_in1", {});
            builder->add_computational_memlet(
                block2, b_in2, tasklet2, "_in2", {symbolic::add(symbolic::symbol("j"), symbolic::integer(2))}, desc_1d
            );
            builder->add_computational_memlet(block2, tasklet2, "_out", tmp4_out, {});

            // Block 3: A[1+j] = 0.333 * tmp4
            auto& block3 = builder->add_block(k2.root());
            auto& tmp4_in = builder->add_access(block3, "tmp4");
            auto& const_node = builder->add_constant(block3, "0.333", elem_desc);
            auto& tasklet3 = builder->add_tasklet(block3, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
            auto& a_out = builder->add_access(block3, "A");
            builder->add_computational_memlet(block3, const_node, tasklet3, "_in1", {});
            builder->add_computational_memlet(block3, tmp4_in, tasklet3, "_in2", {});
            builder->add_computational_memlet(
                block3, tasklet3, "_out", a_out, {symbolic::add(symbolic::symbol("j"), symbolic::integer(1))}, desc_1d
            );
        }
    }
};

TEST(TileFusionTest, Jacobi1D_Basic) {
    Jacobi1DFixture fixture;
    fixture.build();
    auto& builder = *fixture.builder;

    // First, tile both inner maps with tile size 32
    auto structured_sdfg = builder.move();
    builder::StructuredSDFGBuilder builder_opt(structured_sdfg);
    analysis::AnalysisManager analysis_manager(builder_opt.subject());

    // Find the maps inside the time loop
    auto& time_loop_body = fixture.loop_t->root();
    // After move, we need to re-navigate the SDFG
    auto& root = builder_opt.subject().root();
    ASSERT_EQ(root.size(), 1);
    auto* time_loop = dyn_cast<structured_control_flow::For*>(&root.at(0));
    ASSERT_NE(time_loop, nullptr);
    ASSERT_EQ(time_loop->root().size(), 2);

    auto* k1 = dyn_cast<structured_control_flow::Map*>(&time_loop->root().at(0));
    auto* k2 = dyn_cast<structured_control_flow::Map*>(&time_loop->root().at(1));
    ASSERT_NE(k1, nullptr);
    ASSERT_NE(k2, nullptr);

    // Tile K1
    loops::transformations::LoopTiling tiling_k1(*k1, 32);
    ASSERT_TRUE(tiling_k1.can_be_applied(builder_opt, analysis_manager));
    tiling_k1.apply(builder_opt, analysis_manager);
    auto* k1_outer = dyn_cast<structured_control_flow::Map*>(tiling_k1.outer_loop());
    auto* k1_inner = dyn_cast<structured_control_flow::Map*>(tiling_k1.inner_loop());
    ASSERT_NE(k1_outer, nullptr);
    ASSERT_NE(k1_inner, nullptr);

    // Tile K2
    loops::transformations::LoopTiling tiling_k2(*k2, 32);
    ASSERT_TRUE(tiling_k2.can_be_applied(builder_opt, analysis_manager));
    tiling_k2.apply(builder_opt, analysis_manager);
    auto* k2_outer = dyn_cast<structured_control_flow::Map*>(tiling_k2.outer_loop());
    auto* k2_inner = dyn_cast<structured_control_flow::Map*>(tiling_k2.inner_loop());
    ASSERT_NE(k2_outer, nullptr);
    ASSERT_NE(k2_inner, nullptr);

    // Cleanup
    passes::SequenceFusion sequence_fusion;
    passes::DeadCFGElimination dead_cfg;
    bool applies;
    do {
        applies = false;
        applies |= dead_cfg.run(builder_opt, analysis_manager);
        applies |= sequence_fusion.run(builder_opt, analysis_manager);
    } while (applies);

    // Now apply TileFusion on the two tiled outer maps
    ASSERT_EQ(time_loop->root().size(), 2);
    auto* tile_k1 = dyn_cast<structured_control_flow::Map*>(&time_loop->root().at(0));
    auto* tile_k2 = dyn_cast<structured_control_flow::Map*>(&time_loop->root().at(1));
    ASSERT_NE(tile_k1, nullptr);
    ASSERT_NE(tile_k2, nullptr);

    transformations::TileFusion tile_fusion(*tile_k1, *tile_k2);
    EXPECT_TRUE(tile_fusion.can_be_applied(builder_opt, analysis_manager));
    EXPECT_EQ(tile_fusion.radius(), 1);

    tile_fusion.apply(builder_opt, analysis_manager);

    // Verify structure: time loop now has 1 child (fused For tile loop).
    // The init copy is inside the fused loop guarded by if (tile == init).
    ASSERT_EQ(time_loop->root().size(), 1);
    auto* fused_tile = dyn_cast<structured_control_flow::For*>(&time_loop->root().at(0));
    ASSERT_NE(fused_tile, nullptr);

    // The fused tile loop should have 5 children with double-buffer:
    //   1. if-else guard (init copy on first tile iteration)
    //   2. pre-fetch copy (buf_pf = C[next tile])
    //   3. producer Map (K1, reads buf_cur)
    //   4. consumer Map (K2, writes original C)
    //   5. swap copy (buf_cur = buf_pf)
    ASSERT_EQ(fused_tile->root().size(), 5);
    auto* init_if_else = dyn_cast<structured_control_flow::IfElse*>(&fused_tile->root().at(0));
    auto* pf_copy = dyn_cast<structured_control_flow::Map*>(&fused_tile->root().at(1));
    auto* fused_producer = dyn_cast<structured_control_flow::Map*>(&fused_tile->root().at(2));
    auto* fused_consumer = dyn_cast<structured_control_flow::Map*>(&fused_tile->root().at(3));
    auto* swap_copy = dyn_cast<structured_control_flow::Map*>(&fused_tile->root().at(4));
    ASSERT_NE(init_if_else, nullptr);
    ASSERT_NE(pf_copy, nullptr);
    ASSERT_NE(fused_producer, nullptr);
    ASSERT_NE(fused_consumer, nullptr);
    ASSERT_NE(swap_copy, nullptr);

    // Producer should have extended bounds (radius=1 for Jacobi stencil)
    // Init should involve max(0, tile - 1)
    EXPECT_TRUE(symbolic::uses(fused_producer->init(), fused_tile->indvar()->get_name()));

    // Consumer bounds should reference the tile indvar
    EXPECT_TRUE(symbolic::uses(fused_consumer->init(), fused_tile->indvar()->get_name()));

    // Both inner maps should preserve their computation blocks
    EXPECT_GE(fused_producer->root().size(), 1);
    EXPECT_GE(fused_consumer->root().size(), 1);
}

TEST(TileFusionTest, NonConsecutiveMaps_ShouldFail) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    types::Scalar sym_desc(types::PrimitiveType::Int64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("i_tile", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("j_tile", sym_desc);
    builder.add_container("k", sym_desc);

    types::Scalar elem_desc(types::PrimitiveType::Double);
    types::Array desc_1d(elem_desc, symbolic::symbol("N"));
    builder.add_container("A", desc_1d, true);
    builder.add_container("B", desc_1d, true);
    builder.add_container("C", desc_1d, true);

    auto& root = builder.subject().root();

    // Map 1
    auto& m1 = builder.add_map(
        root,
        symbolic::symbol("i_tile"),
        symbolic::Lt(symbolic::symbol("i_tile"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i_tile"), symbolic::integer(32)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    {
        // Inner map
        auto& inner = builder.add_map(
            m1.root(),
            symbolic::symbol("i"),
            symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
            symbolic::integer(0),
            symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        auto& block = builder.add_block(inner.root());
        auto& a_in = builder.add_access(block, "A");
        auto& b_out = builder.add_access(block, "B");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, a_in, tasklet, "_in", {symbolic::symbol("i")}, desc_1d);
        builder.add_computational_memlet(block, tasklet, "_out", b_out, {symbolic::symbol("i")}, desc_1d);
    }

    // Blocker map (inserted between m1 and m2)
    auto& blocker = builder.add_map(
        root,
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    {
        auto& block = builder.add_block(blocker.root());
        auto& a_in = builder.add_access(block, "A");
        auto& c_out = builder.add_access(block, "C");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, a_in, tasklet, "_in", {symbolic::symbol("k")}, desc_1d);
        builder.add_computational_memlet(block, tasklet, "_out", c_out, {symbolic::symbol("k")}, desc_1d);
    }

    // Map 2
    auto& m2 = builder.add_map(
        root,
        symbolic::symbol("j_tile"),
        symbolic::Lt(symbolic::symbol("j_tile"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j_tile"), symbolic::integer(32)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    {
        auto& inner = builder.add_map(
            m2.root(),
            symbolic::symbol("j"),
            symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
            symbolic::integer(0),
            symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        auto& block = builder.add_block(inner.root());
        auto& b_in = builder.add_access(block, "B");
        auto& a_out = builder.add_access(block, "A");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, b_in, tasklet, "_in", {symbolic::symbol("j")}, desc_1d);
        builder.add_computational_memlet(block, tasklet, "_out", a_out, {symbolic::symbol("j")}, desc_1d);
    }

    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(m1, m2);
    EXPECT_FALSE(tile_fusion.can_be_applied(builder, analysis_manager));
}

TEST(TileFusionTest, IncompatibleTileSizes_ShouldFail) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    types::Scalar sym_desc(types::PrimitiveType::Int64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("i_tile", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("j_tile", sym_desc);

    types::Scalar elem_desc(types::PrimitiveType::Double);
    types::Array desc_1d(elem_desc, symbolic::symbol("N"));
    builder.add_container("A", desc_1d, true);
    builder.add_container("B", desc_1d, true);

    auto& root = builder.subject().root();

    // Map 1 with tile size 32
    auto& m1 = builder.add_map(
        root,
        symbolic::symbol("i_tile"),
        symbolic::Lt(symbolic::symbol("i_tile"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i_tile"), symbolic::integer(32)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    {
        auto& inner = builder.add_map(
            m1.root(),
            symbolic::symbol("i"),
            symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
            symbolic::integer(0),
            symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        auto& block = builder.add_block(inner.root());
        auto& a_in = builder.add_access(block, "A");
        auto& b_out = builder.add_access(block, "B");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, a_in, tasklet, "_in", {symbolic::symbol("i")}, desc_1d);
        builder.add_computational_memlet(block, tasklet, "_out", b_out, {symbolic::symbol("i")}, desc_1d);
    }

    // Map 2 with tile size 64 (different!)
    auto& m2 = builder.add_map(
        root,
        symbolic::symbol("j_tile"),
        symbolic::Lt(symbolic::symbol("j_tile"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j_tile"), symbolic::integer(64)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    {
        auto& inner = builder.add_map(
            m2.root(),
            symbolic::symbol("j"),
            symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
            symbolic::integer(0),
            symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        auto& block = builder.add_block(inner.root());
        auto& b_in = builder.add_access(block, "B");
        auto& a_out = builder.add_access(block, "A");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, b_in, tasklet, "_in", {symbolic::symbol("j")}, desc_1d);
        builder.add_computational_memlet(block, tasklet, "_out", a_out, {symbolic::symbol("j")}, desc_1d);
    }

    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(m1, m2);
    EXPECT_FALSE(tile_fusion.can_be_applied(builder, analysis_manager));
}

TEST(TileFusionTest, NoSharedContainer_FusesIndependentMaps) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    types::Scalar sym_desc(types::PrimitiveType::Int64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("i_tile", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("j_tile", sym_desc);

    types::Scalar elem_desc(types::PrimitiveType::Double);
    types::Array desc_1d(elem_desc, symbolic::symbol("N"));
    builder.add_container("A", desc_1d, true);
    builder.add_container("B", desc_1d, true);
    builder.add_container("C", desc_1d, true);
    builder.add_container("D", desc_1d, true);

    auto& root = builder.subject().root();

    // Map 1: reads A, writes B
    auto& m1 = builder.add_map(
        root,
        symbolic::symbol("i_tile"),
        symbolic::Lt(symbolic::symbol("i_tile"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i_tile"), symbolic::integer(32)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    {
        auto& inner = builder.add_map(
            m1.root(),
            symbolic::symbol("i"),
            symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
            symbolic::integer(0),
            symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        auto& block = builder.add_block(inner.root());
        auto& a_in = builder.add_access(block, "A");
        auto& b_out = builder.add_access(block, "B");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, a_in, tasklet, "_in", {symbolic::symbol("i")}, desc_1d);
        builder.add_computational_memlet(block, tasklet, "_out", b_out, {symbolic::symbol("i")}, desc_1d);
    }

    // Map 2: reads C, writes D — NO shared container with Map 1
    auto& m2 = builder.add_map(
        root,
        symbolic::symbol("j_tile"),
        symbolic::Lt(symbolic::symbol("j_tile"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j_tile"), symbolic::integer(32)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    {
        auto& inner = builder.add_map(
            m2.root(),
            symbolic::symbol("j"),
            symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
            symbolic::integer(0),
            symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        auto& block = builder.add_block(inner.root());
        auto& c_in = builder.add_access(block, "C");
        auto& d_out = builder.add_access(block, "D");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, c_in, tasklet, "_in", {symbolic::symbol("j")}, desc_1d);
        builder.add_computational_memlet(block, tasklet, "_out", d_out, {symbolic::symbol("j")}, desc_1d);
    }

    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(m1, m2);
    // No dependence connects the maps: each fused iteration runs both, which may still run in parallel.
    EXPECT_TRUE(tile_fusion.can_be_applied(builder, analysis_manager));
    EXPECT_FALSE(tile_fusion.sequential());
}

TEST(TileFusionTest, ConsumerAlsoWritesIntermediate_FusesElementwise) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    types::Scalar sym_desc(types::PrimitiveType::Int64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("i_tile", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("j_tile", sym_desc);

    types::Scalar elem_desc(types::PrimitiveType::Double);
    types::Array desc_1d(elem_desc, symbolic::symbol("N"));
    builder.add_container("A", desc_1d, true);
    builder.add_container("B", desc_1d, true);

    auto& root = builder.subject().root();

    // Map 1: reads A, writes B
    auto& m1 = builder.add_map(
        root,
        symbolic::symbol("i_tile"),
        symbolic::Lt(symbolic::symbol("i_tile"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i_tile"), symbolic::integer(32)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    {
        auto& inner = builder.add_map(
            m1.root(),
            symbolic::symbol("i"),
            symbolic::And(
                symbolic::Lt(symbolic::symbol("i"), symbolic::add(symbolic::symbol("i_tile"), symbolic::integer(32))),
                symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N"))
            ),
            symbolic::symbol("i_tile"),
            symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        auto& block = builder.add_block(inner.root());
        auto& a_in = builder.add_access(block, "A");
        auto& b_out = builder.add_access(block, "B");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, a_in, tasklet, "_in", {symbolic::symbol("i")}, desc_1d);
        builder.add_computational_memlet(block, tasklet, "_out", b_out, {symbolic::symbol("i")}, desc_1d);
    }

    // Map 2: reads B AND writes B (consumer also produces to intermediate)
    auto& m2 = builder.add_map(
        root,
        symbolic::symbol("j_tile"),
        symbolic::Lt(symbolic::symbol("j_tile"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j_tile"), symbolic::integer(32)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    {
        auto& inner = builder.add_map(
            m2.root(),
            symbolic::symbol("j"),
            symbolic::And(
                symbolic::Lt(symbolic::symbol("j"), symbolic::add(symbolic::symbol("j_tile"), symbolic::integer(32))),
                symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N"))
            ),
            symbolic::symbol("j_tile"),
            symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        auto& block = builder.add_block(inner.root());
        auto& b_in = builder.add_access(block, "B");
        auto& b_out = builder.add_access(block, "B");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, b_in, tasklet, "_in", {symbolic::symbol("j")}, desc_1d);
        builder.add_computational_memlet(block, tasklet, "_out", b_out, {symbolic::symbol("j")}, desc_1d);
    }

    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(m1, m2);
    // The consumer reads and writes only the elements of B its own tile's producer wrote: no dependence crosses tiles.
    EXPECT_TRUE(tile_fusion.can_be_applied(builder, analysis_manager));
    EXPECT_FALSE(tile_fusion.sequential());
}

TEST(TileFusionTest, ZeroRadiusElementwise) {
    // Elementwise: B[i] = f(A[i]), A[j] = g(B[j])
    // Radius should be 0, but transformation should still work
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    types::Scalar sym_desc(types::PrimitiveType::Int64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("i_tile", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("j_tile", sym_desc);

    types::Scalar elem_desc(types::PrimitiveType::Double);
    types::Array desc_1d(elem_desc, symbolic::symbol("N"));
    builder.add_container("A", desc_1d, true);
    builder.add_container("B", desc_1d, true);

    auto& root = builder.subject().root();

    // Map 1: B[i] = A[i] (elementwise, radius 0)
    auto& m1 = builder.add_map(
        root,
        symbolic::symbol("i_tile"),
        symbolic::Lt(symbolic::symbol("i_tile"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i_tile"), symbolic::integer(32)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    {
        auto& inner = builder.add_map(
            m1.root(),
            symbolic::symbol("i"),
            symbolic::
                And(symbolic::Lt(symbolic::symbol("i"), symbolic::add(m1.indvar(), symbolic::integer(32))),
                    symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N"))),
            m1.indvar(),
            symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        auto& block = builder.add_block(inner.root());
        auto& a_in = builder.add_access(block, "A");
        auto& b_out = builder.add_access(block, "B");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, a_in, tasklet, "_in", {symbolic::symbol("i")}, desc_1d);
        builder.add_computational_memlet(block, tasklet, "_out", b_out, {symbolic::symbol("i")}, desc_1d);
    }

    // Map 2: A[j] = B[j] (elementwise, radius 0)
    auto& m2 = builder.add_map(
        root,
        symbolic::symbol("j_tile"),
        symbolic::Lt(symbolic::symbol("j_tile"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j_tile"), symbolic::integer(32)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    {
        auto& inner = builder.add_map(
            m2.root(),
            symbolic::symbol("j"),
            symbolic::
                And(symbolic::Lt(symbolic::symbol("j"), symbolic::add(m2.indvar(), symbolic::integer(32))),
                    symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N"))),
            m2.indvar(),
            symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        auto& block = builder.add_block(inner.root());
        auto& b_in = builder.add_access(block, "B");
        auto& a_out = builder.add_access(block, "A");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, b_in, tasklet, "_in", {symbolic::symbol("j")}, desc_1d);
        builder.add_computational_memlet(block, tasklet, "_out", a_out, {symbolic::symbol("j")}, desc_1d);
    }

    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(m1, m2);
    EXPECT_TRUE(tile_fusion.can_be_applied(builder, analysis_manager));
    EXPECT_EQ(tile_fusion.radius(), 0);

    tile_fusion.apply(builder, analysis_manager);

    // Verify: a single tile Map with 2 inner Maps; each tile only reads and writes its own elements, so tiles stay
    // parallel.
    auto& new_root = builder.subject().root();
    ASSERT_EQ(new_root.size(), 1);
    auto* fused_tile = dyn_cast<structured_control_flow::Map*>(&new_root.at(0));
    ASSERT_NE(fused_tile, nullptr);
    ASSERT_EQ(fused_tile->root().size(), 2);

    auto* producer = dyn_cast<structured_control_flow::Map*>(&fused_tile->root().at(0));
    auto* consumer = dyn_cast<structured_control_flow::Map*>(&fused_tile->root().at(1));
    ASSERT_NE(producer, nullptr);
    ASSERT_NE(consumer, nullptr);
}

// =============================================================================
// Double-buffer pre-fetch tests
// =============================================================================

/**
 * Verify that the Jacobi-1D double-buffer creates the correct buffer containers
 * and that K1's reads are redirected to buf_cur.
 */
TEST(TileFusionTest, Jacobi1D_DoubleBufferContainers) {
    Jacobi1DFixture fixture;
    fixture.build();
    auto& builder = *fixture.builder;

    auto structured_sdfg = builder.move();
    builder::StructuredSDFGBuilder builder_opt(structured_sdfg);
    analysis::AnalysisManager analysis_manager(builder_opt.subject());

    auto& root = builder_opt.subject().root();
    auto* time_loop = dyn_cast<structured_control_flow::For*>(&root.at(0));
    auto* k1 = dyn_cast<structured_control_flow::Map*>(&time_loop->root().at(0));
    auto* k2 = dyn_cast<structured_control_flow::Map*>(&time_loop->root().at(1));

    loops::transformations::LoopTiling tiling_k1(*k1, 32);
    ASSERT_TRUE(tiling_k1.can_be_applied(builder_opt, analysis_manager));
    tiling_k1.apply(builder_opt, analysis_manager);

    loops::transformations::LoopTiling tiling_k2(*k2, 32);
    ASSERT_TRUE(tiling_k2.can_be_applied(builder_opt, analysis_manager));
    tiling_k2.apply(builder_opt, analysis_manager);

    passes::SequenceFusion sequence_fusion;
    passes::DeadCFGElimination dead_cfg;
    bool applies;
    do {
        applies = false;
        applies |= dead_cfg.run(builder_opt, analysis_manager);
        applies |= sequence_fusion.run(builder_opt, analysis_manager);
    } while (applies);

    auto* tile_k1 = dyn_cast<structured_control_flow::Map*>(&time_loop->root().at(0));
    auto* tile_k2 = dyn_cast<structured_control_flow::Map*>(&time_loop->root().at(1));

    transformations::TileFusion tile_fusion(*tile_k1, *tile_k2);
    ASSERT_TRUE(tile_fusion.can_be_applied(builder_opt, analysis_manager));
    tile_fusion.apply(builder_opt, analysis_manager);

    auto& sdfg = builder_opt.subject();

    // Verify buffer containers were created
    EXPECT_TRUE(sdfg.exists("__tf_buf_cur_A"));
    EXPECT_TRUE(sdfg.exists("__tf_buf_pf_A"));

    // Verify buffer type is Array of Double with correct size
    // Buffer size = tile_size + 2*radius + max_offset - min_offset = 32 + 2*1 + 2 - 0 = 36
    auto& buf_cur_type = sdfg.value_type("__tf_buf_cur_A");
    auto* buf_arr = dynamic_cast<const types::Array*>(&buf_cur_type);
    ASSERT_NE(buf_arr, nullptr);
    auto& elem_type = buf_arr->element_type();
    auto* elem_scalar = dynamic_cast<const types::Scalar*>(&elem_type);
    ASSERT_NE(elem_scalar, nullptr);
    EXPECT_EQ(elem_scalar->primitive_type(), types::PrimitiveType::Double);

    // Verify K1 reads from buf_cur, not from A
    auto* fused_tile = dyn_cast<structured_control_flow::For*>(&time_loop->root().at(0));
    auto* fused_producer = dyn_cast<structured_control_flow::Map*>(&fused_tile->root().at(2));

    // Walk K1's blocks and check that reads of "A" are now reads of "__tf_buf_cur_A"
    bool found_buf_cur_read = false;
    bool found_direct_a_read = false;
    std::function<void(structured_control_flow::ControlFlowNode&)> check_reads;
    check_reads = [&](structured_control_flow::ControlFlowNode& node) {
        if (auto* block = dyn_cast<structured_control_flow::Block*>(&node)) {
            for (auto* access : block->dataflow().data_nodes()) {
                if (access->data() == "__tf_buf_cur_A" && block->dataflow().out_degree(*access) > 0) {
                    found_buf_cur_read = true;
                }
                if (access->data() == "A" && block->dataflow().out_degree(*access) > 0) {
                    found_direct_a_read = true;
                }
            }
        } else if (auto* seq = dyn_cast<structured_control_flow::Sequence*>(&node)) {
            for (size_t i = 0; i < seq->size(); i++) {
                check_reads(seq->at(i));
            }
        } else if (auto* loop = dyn_cast<structured_control_flow::StructuredLoop*>(&node)) {
            check_reads(loop->root());
        }
    };
    check_reads(fused_producer->root());

    EXPECT_TRUE(found_buf_cur_read) << "K1 should read from __tf_buf_cur_A";
    EXPECT_FALSE(found_direct_a_read) << "K1 should NOT read directly from A";

    // Verify K2 still writes to A (not to a buffer)
    auto* fused_consumer = dyn_cast<structured_control_flow::Map*>(&fused_tile->root().at(3));
    bool found_a_write = false;
    std::function<void(structured_control_flow::ControlFlowNode&)> check_writes;
    check_writes = [&](structured_control_flow::ControlFlowNode& node) {
        if (auto* block = dyn_cast<structured_control_flow::Block*>(&node)) {
            for (auto* access : block->dataflow().data_nodes()) {
                if (access->data() == "A" && block->dataflow().in_degree(*access) > 0) {
                    found_a_write = true;
                }
            }
        } else if (auto* seq = dyn_cast<structured_control_flow::Sequence*>(&node)) {
            for (size_t i = 0; i < seq->size(); i++) {
                check_writes(seq->at(i));
            }
        } else if (auto* loop = dyn_cast<structured_control_flow::StructuredLoop*>(&node)) {
            check_writes(loop->root());
        }
    };
    check_writes(fused_consumer->root());
    EXPECT_TRUE(found_a_write) << "K2 should still write to A";
}

/**
 * The double buffers of opaque pointer containers take their element from K1's reads,
 * and the copies into them keep the pointer's declared storage.
 */
TEST(TileFusionTest, Jacobi1D_OpaquePointerDoubleBuffers) {
    Jacobi1DFixture fixture;
    fixture.build(true);
    auto structured_sdfg = fixture.builder->move();
    builder::StructuredSDFGBuilder builder_opt(structured_sdfg);
    builder_opt.change_type("A", types::Pointer(types::StorageType::NV_Global(), 0, ""));
    analysis::AnalysisManager analysis_manager(builder_opt.subject());

    auto* time_loop = dyn_cast<structured_control_flow::For*>(&builder_opt.subject().root().at(0));
    for (size_t k = 0; k < 2; k++) {
        auto* map = dyn_cast<structured_control_flow::Map*>(&time_loop->root().at(k));
        loops::transformations::LoopTiling tiling(*map, 32);
        ASSERT_TRUE(tiling.can_be_applied(builder_opt, analysis_manager));
        tiling.apply(builder_opt, analysis_manager);
    }
    passes::SequenceFusion sequence_fusion;
    passes::DeadCFGElimination dead_cfg;
    bool applies;
    do {
        applies = dead_cfg.run(builder_opt, analysis_manager);
        applies |= sequence_fusion.run(builder_opt, analysis_manager);
    } while (applies);

    transformations::TileFusion tile_fusion(
        *dyn_cast<structured_control_flow::Map*>(&time_loop->root().at(0)),
        *dyn_cast<structured_control_flow::Map*>(&time_loop->root().at(1))
    );
    ASSERT_TRUE(tile_fusion.can_be_applied(builder_opt, analysis_manager));
    tile_fusion.apply(builder_opt, analysis_manager);

    auto& sdfg = builder_opt.subject();
    auto* buffer = dynamic_cast<const types::Array*>(&sdfg.value_type("__tf_buf_cur_A"));
    ASSERT_NE(buffer, nullptr);
    EXPECT_EQ(buffer->element_type().primitive_type(), types::PrimitiveType::Double);

    // Every access of A, including the copies into the buffers, is typed.
    size_t accesses = 0;
    size_t global_reads = 0;
    std::function<void(structured_control_flow::ControlFlowNode&)> check;
    check = [&](structured_control_flow::ControlFlowNode& node) {
        if (auto* block = dyn_cast<structured_control_flow::Block*>(&node)) {
            for (auto& memlet : block->dataflow().edges()) {
                auto* access = dynamic_cast<const data_flow::AccessNode*>(&memlet.src());
                if (access == nullptr) {
                    access = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
                }
                if (access != nullptr && access->data() == "A") {
                    accesses++;
                    EXPECT_NO_THROW(memlet.result_type(sdfg));
                    if (memlet.base_type().storage_type() == types::StorageType::NV_Global()) {
                        global_reads++;
                    }
                }
            }
        } else if (auto* seq = dyn_cast<structured_control_flow::Sequence*>(&node)) {
            for (size_t i = 0; i < seq->size(); i++) {
                check(seq->at(i));
            }
        } else if (auto* if_else = dyn_cast<structured_control_flow::IfElse*>(&node)) {
            for (size_t i = 0; i < if_else->size(); i++) {
                check(if_else->at(i).first);
            }
        } else if (auto* loop = dyn_cast<structured_control_flow::StructuredLoop*>(&node)) {
            check(loop->root());
        }
    };
    check(sdfg.root());
    EXPECT_GT(accesses, 0u);
    EXPECT_GT(global_reads, 0u) << "Copies into the buffers should keep A's NV_Global storage";
}

/**
 * Verify that the init copy, pre-fetch, and swap loops all copy the right
 * container and reference the right buffers.
 */
TEST(TileFusionTest, Jacobi1D_CopyLoopTargets) {
    Jacobi1DFixture fixture;
    fixture.build();
    auto& builder = *fixture.builder;

    auto structured_sdfg = builder.move();
    builder::StructuredSDFGBuilder builder_opt(structured_sdfg);
    analysis::AnalysisManager analysis_manager(builder_opt.subject());

    auto& root = builder_opt.subject().root();
    auto* time_loop = dyn_cast<structured_control_flow::For*>(&root.at(0));
    auto* k1 = dyn_cast<structured_control_flow::Map*>(&time_loop->root().at(0));
    auto* k2 = dyn_cast<structured_control_flow::Map*>(&time_loop->root().at(1));

    loops::transformations::LoopTiling tiling_k1(*k1, 32);
    tiling_k1.can_be_applied(builder_opt, analysis_manager);
    tiling_k1.apply(builder_opt, analysis_manager);
    loops::transformations::LoopTiling tiling_k2(*k2, 32);
    tiling_k2.can_be_applied(builder_opt, analysis_manager);
    tiling_k2.apply(builder_opt, analysis_manager);

    passes::SequenceFusion sf;
    passes::DeadCFGElimination dcfg;
    bool a;
    do {
        a = false;
        a |= dcfg.run(builder_opt, analysis_manager);
        a |= sf.run(builder_opt, analysis_manager);
    } while (a);

    auto* tile_k1 = dyn_cast<structured_control_flow::Map*>(&time_loop->root().at(0));
    auto* tile_k2 = dyn_cast<structured_control_flow::Map*>(&time_loop->root().at(1));

    transformations::TileFusion tile_fusion(*tile_k1, *tile_k2);
    tile_fusion.can_be_applied(builder_opt, analysis_manager);
    tile_fusion.apply(builder_opt, analysis_manager);

    // Helper: collect data node names from a Map's body
    auto collect_data_nodes = [](structured_control_flow::Map& map) {
        std::set<std::string> names;
        auto& seq = map.root();
        for (size_t i = 0; i < seq.size(); i++) {
            auto* block = dyn_cast<structured_control_flow::Block*>(&seq.at(i));
            if (!block) {
                continue;
            }
            for (auto* access : block->dataflow().data_nodes()) {
                names.insert(access->data());
            }
        }
        return names;
    };

    // Init copy: inside if-else at fused_for[0], reads A, writes __tf_buf_cur_A
    auto* fused_tile = dyn_cast<structured_control_flow::For*>(&time_loop->root().at(0));
    ASSERT_NE(fused_tile, nullptr);

    auto* init_if_else = dyn_cast<structured_control_flow::IfElse*>(&fused_tile->root().at(0));
    ASSERT_NE(init_if_else, nullptr);
    ASSERT_GE(init_if_else->size(), 1);
    auto& init_then = init_if_else->at(0).first;
    ASSERT_GE(init_then.size(), 1);
    auto* init_copy = dyn_cast<structured_control_flow::Map*>(&init_then.at(0));
    ASSERT_NE(init_copy, nullptr);
    auto init_nodes = collect_data_nodes(*init_copy);
    EXPECT_TRUE(init_nodes.count("A")) << "Init copy should read from A";
    EXPECT_TRUE(init_nodes.count("__tf_buf_cur_A")) << "Init copy should write to __tf_buf_cur_A";

    // Pre-fetch: reads A, writes __tf_buf_pf_A
    auto* pf_copy = dyn_cast<structured_control_flow::Map*>(&fused_tile->root().at(1));
    auto pf_nodes = collect_data_nodes(*pf_copy);
    EXPECT_TRUE(pf_nodes.count("A")) << "Pre-fetch should read from A";
    EXPECT_TRUE(pf_nodes.count("__tf_buf_pf_A")) << "Pre-fetch should write to __tf_buf_pf_A";

    // Swap: reads __tf_buf_pf_A, writes __tf_buf_cur_A
    auto* swap_copy = dyn_cast<structured_control_flow::Map*>(&fused_tile->root().at(4));
    auto swap_nodes = collect_data_nodes(*swap_copy);
    EXPECT_TRUE(swap_nodes.count("__tf_buf_pf_A")) << "Swap should read from __tf_buf_pf_A";
    EXPECT_TRUE(swap_nodes.count("__tf_buf_cur_A")) << "Swap should write to __tf_buf_cur_A";
}

/**
 * When K1 writes B and K2 reads B, but K2 does NOT write something K1 reads,
 * no double-buffer should be created.
 */
TEST(TileFusionTest, NoCyclicDependency_NoBuffers) {
    // K1: B[i] = A[i] + A[1+i] + A[2+i]  (reads A, writes B)
    // K2: C[j] = B[j] + B[1+j] + B[2+j]  (reads B, writes C)
    // No cyclic: K2 writes C, K1 doesn't read C.
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    types::Scalar sym_desc(types::PrimitiveType::Int64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("i_tile", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("j_tile", sym_desc);

    types::Scalar elem_desc(types::PrimitiveType::Double);
    builder.add_container("tmp1", elem_desc);
    types::Array desc_1d(elem_desc, symbolic::symbol("N"));
    builder.add_container("A", desc_1d, true);
    builder.add_container("B", desc_1d, true);
    builder.add_container("C", desc_1d, true);

    auto& root = builder.subject().root();

    // K1: B[i] = A[i] + A[1+i] (stencil, radius=1)
    auto& m1 = builder.add_map(
        root,
        symbolic::symbol("i_tile"),
        symbolic::Lt(symbolic::symbol("i_tile"), symbolic::sub(symbolic::symbol("N"), symbolic::integer(1))),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i_tile"), symbolic::integer(32)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    {
        auto& inner = builder.add_map(
            m1.root(),
            symbolic::symbol("i"),
            symbolic::
                And(symbolic::Lt(symbolic::symbol("i"), symbolic::add(m1.indvar(), symbolic::integer(32))),
                    symbolic::Lt(symbolic::symbol("i"), symbolic::sub(symbolic::symbol("N"), symbolic::integer(1)))),
            m1.indvar(),
            symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        auto& block1 = builder.add_block(inner.root());
        auto& a_in = builder.add_access(block1, "A");
        auto& tasklet = builder.add_tasklet(block1, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        auto& b_out = builder.add_access(block1, "B");
        builder.add_computational_memlet(block1, a_in, tasklet, "_in1", {symbolic::symbol("i")}, desc_1d);
        builder.add_computational_memlet(
            block1, a_in, tasklet, "_in2", {symbolic::add(symbolic::symbol("i"), symbolic::integer(1))}, desc_1d
        );
        builder.add_computational_memlet(block1, tasklet, "_out", b_out, {symbolic::symbol("i")}, desc_1d);
    }

    // K2: C[j] = B[j] + B[1+j] (stencil, radius=1)
    auto& m2 = builder.add_map(
        root,
        symbolic::symbol("j_tile"),
        symbolic::Lt(symbolic::symbol("j_tile"), symbolic::sub(symbolic::symbol("N"), symbolic::integer(1))),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j_tile"), symbolic::integer(32)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    {
        auto& inner = builder.add_map(
            m2.root(),
            symbolic::symbol("j"),
            symbolic::
                And(symbolic::Lt(symbolic::symbol("j"), symbolic::add(m2.indvar(), symbolic::integer(32))),
                    symbolic::Lt(symbolic::symbol("j"), symbolic::sub(symbolic::symbol("N"), symbolic::integer(1)))),
            m2.indvar(),
            symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        auto& block1 = builder.add_block(inner.root());
        auto& b_in = builder.add_access(block1, "B");
        auto& tasklet = builder.add_tasklet(block1, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        auto& c_out = builder.add_access(block1, "C");
        builder.add_computational_memlet(block1, b_in, tasklet, "_in1", {symbolic::symbol("j")}, desc_1d);
        builder.add_computational_memlet(
            block1, b_in, tasklet, "_in2", {symbolic::add(symbolic::symbol("j"), symbolic::integer(1))}, desc_1d
        );
        builder.add_computational_memlet(block1, tasklet, "_out", c_out, {symbolic::symbol("j")}, desc_1d);
    }

    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(m1, m2);
    ASSERT_TRUE(tile_fusion.can_be_applied(builder, analysis_manager));
    EXPECT_EQ(tile_fusion.radius(), 1);

    tile_fusion.apply(builder, analysis_manager);

    // No cyclic dependency → fused For has 2 children (K1 + K2), no buffer loops
    ASSERT_EQ(root.size(), 1);
    auto* fused_tile = dyn_cast<structured_control_flow::For*>(&root.at(0));
    ASSERT_NE(fused_tile, nullptr);
    ASSERT_EQ(fused_tile->root().size(), 2) << "Without cyclic deps, no buffer loops should be added";

    // Verify no buffer containers were created
    EXPECT_FALSE(builder.subject().exists("__tf_buf_cur_A"));
    EXPECT_FALSE(builder.subject().exists("__tf_buf_pf_A"));
}

/**
 * Verify TileFusion serialization round-trip still works with the new fields.
 */
TEST(TileFusionTest, Jacobi1D_Serialization) {
    Jacobi1DFixture fixture;
    fixture.build();
    auto& builder = *fixture.builder;

    auto structured_sdfg = builder.move();
    builder::StructuredSDFGBuilder builder_opt(structured_sdfg);
    analysis::AnalysisManager analysis_manager(builder_opt.subject());

    auto& root = builder_opt.subject().root();
    auto* time_loop = dyn_cast<structured_control_flow::For*>(&root.at(0));
    auto* k1 = dyn_cast<structured_control_flow::Map*>(&time_loop->root().at(0));
    auto* k2 = dyn_cast<structured_control_flow::Map*>(&time_loop->root().at(1));

    loops::transformations::LoopTiling tiling_k1(*k1, 32);
    tiling_k1.can_be_applied(builder_opt, analysis_manager);
    tiling_k1.apply(builder_opt, analysis_manager);
    loops::transformations::LoopTiling tiling_k2(*k2, 32);
    tiling_k2.can_be_applied(builder_opt, analysis_manager);
    tiling_k2.apply(builder_opt, analysis_manager);

    passes::SequenceFusion sf;
    passes::DeadCFGElimination dcfg;
    bool a;
    do {
        a = false;
        a |= dcfg.run(builder_opt, analysis_manager);
        a |= sf.run(builder_opt, analysis_manager);
    } while (a);

    auto* tile_k1 = dyn_cast<structured_control_flow::Map*>(&time_loop->root().at(0));
    auto* tile_k2 = dyn_cast<structured_control_flow::Map*>(&time_loop->root().at(1));

    // Serialize before applying
    transformations::TileFusion tile_fusion(*tile_k1, *tile_k2);
    ASSERT_TRUE(tile_fusion.can_be_applied(builder_opt, analysis_manager));

    nlohmann::json j;
    tile_fusion.to_json(j);

    // Verify JSON structure
    EXPECT_EQ(j["transformation_type"], "TileFusion");
    EXPECT_TRUE(j["subgraph"].contains("0"));
    EXPECT_TRUE(j["subgraph"].contains("1"));

    // Round-trip: from_json should produce a valid transformation
    auto tile_fusion2 = transformations::TileFusion::from_json(builder_opt, j);
    EXPECT_TRUE(tile_fusion2.can_be_applied(builder_opt, analysis_manager));
    EXPECT_EQ(tile_fusion2.radius(), 1);
}

} // namespace tile_fusion_test

// =============================================================================
// Legality from dependences
// =============================================================================

using namespace sdfg;

namespace {

/// Two tiled maps over N in tiles of 32: B[write(i)] = A[i], then C[j] = B[read(j)].
std::pair<structured_control_flow::Map*, structured_control_flow::Map*> producer_consumer(
    builder::StructuredSDFGBuilder& builder,
    const std::function<symbolic::Expression(const symbolic::Symbol&)>& write,
    const std::function<symbolic::Expression(const symbolic::Symbol&)>& read,
    types::PrimitiveType read_as = types::PrimitiveType::Double,
    const std::string& source = "B"
) {
    types::Scalar sym_desc(types::PrimitiveType::Int64);
    for (auto name : {"t", "i", "u", "j"}) {
        builder.add_container(name, sym_desc);
    }
    builder.add_container("N", sym_desc, true);
    types::Scalar elem_desc(types::PrimitiveType::Double);
    types::Pointer desc(elem_desc);
    for (auto name : {"A", "B", "C"}) {
        builder.add_container(name, desc, true);
    }
    auto N = symbolic::symbol("N");
    auto tiled =
        [&](const std::string& tile,
            const std::string& point) -> std::pair<structured_control_flow::Map*, structured_control_flow::Map*> {
        auto t = symbolic::symbol(tile);
        auto p = symbolic::symbol(point);
        auto& outer = builder.add_map(
            builder.subject().root(),
            t,
            symbolic::Lt(t, N),
            symbolic::zero(),
            symbolic::add(t, symbolic::integer(32)),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        auto& inner = builder.add_map(
            outer.root(),
            p,
            symbolic::And(symbolic::Lt(p, symbolic::add(t, symbolic::integer(32))), symbolic::Lt(p, N)),
            t,
            symbolic::add(p, symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        return {&outer, &inner};
    };
    auto [first, first_inner] = tiled("t", "i");
    {
        auto& block = builder.add_block(first_inner->root());
        auto& a = builder.add_access(block, "A");
        auto& b = builder.add_access(block, "B");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, a, tasklet, "_in", {symbolic::symbol("i")}, desc);
        builder.add_computational_memlet(block, tasklet, "_out", b, {write(symbolic::symbol("i"))}, desc);
    }
    auto [second, second_inner] = tiled("u", "j");
    {
        auto& block = builder.add_block(second_inner->root());
        auto& b = builder.add_access(block, source);
        auto& c = builder.add_access(block, "C");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(
            block, b, tasklet, "_in", {read(symbolic::symbol("j"))}, types::Pointer(types::Scalar(read_as))
        );
        builder.add_computational_memlet(block, tasklet, "_out", c, {symbolic::symbol("j")}, desc);
    }
    return {first, second};
}

} // namespace

TEST(TileFusionTest, EarlierTilesProducingFuseSequentially) {
    // B[i + 1] = A[i]; C[j] = B[j]: each tile reads what its own and the previous tile wrote.
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto [first, second] = producer_consumer(
        builder,
        [](auto& i) {
            return symbolic::add(i, symbolic::one());
        },
        [](auto& j) {
            return j;
        }
    );
    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(*first, *second);
    ASSERT_TRUE(tile_fusion.can_be_applied(builder, analysis_manager));
    EXPECT_TRUE(tile_fusion.sequential());
    EXPECT_EQ(tile_fusion.radius(), 0);
    tile_fusion.apply(builder, analysis_manager);
    ASSERT_EQ(builder.subject().root().size(), 1u);
    EXPECT_NE(dyn_cast<structured_control_flow::For*>(&builder.subject().root().at(0)), nullptr);
}

TEST(TileFusionTest, MixedWidthReadIsNotFusedInParallel) {
    // B[i] = A[i] as doubles; C[j] = ((float*)B)[j]: float j lies in double j / 2, which another tile writes.
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto [first, second] = producer_consumer(
        builder,
        [](auto& i) {
            return i;
        },
        [](auto& j) {
            return j;
        },
        types::PrimitiveType::Float
    );
    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(*first, *second);
    if (tile_fusion.can_be_applied(builder, analysis_manager)) {
        EXPECT_TRUE(tile_fusion.sequential());
    }
}

TEST(TileFusionTest, MixedWidthReadsOnlyFuseInParallel) {
    // B[i] = A[i] as doubles; C[j] = ((float*)A)[j]: A is only read, so its widths do not matter.
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto [first, second] = producer_consumer(
        builder,
        [](auto& i) {
            return i;
        },
        [](auto& j) {
            return j;
        },
        types::PrimitiveType::Float,
        "A"
    );
    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(*first, *second);
    ASSERT_TRUE(tile_fusion.can_be_applied(builder, analysis_manager));
    EXPECT_FALSE(tile_fusion.sequential());
}

TEST(TileFusionTest, LaterTilesProducingNeedAHalo) {
    // B[i] = A[i]; C[j] = B[j + 1]: the last element of each tile reads what the next tile writes.
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto [first, second] = producer_consumer(
        builder,
        [](auto& i) {
            return i;
        },
        [](auto& j) {
            return symbolic::add(j, symbolic::one());
        }
    );
    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(*first, *second);
    ASSERT_TRUE(tile_fusion.can_be_applied(builder, analysis_manager));
    EXPECT_TRUE(tile_fusion.sequential());
    EXPECT_EQ(tile_fusion.radius(), 1);
}

TEST(TileFusionTest, UnboundedLaterTilesProducingIsRejected) {
    // B[i] = A[i]; C[j] = B[N - 1 - j]: the first tile reads what the last writes.
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto [first, second] = producer_consumer(
        builder,
        [](auto& i) {
            return i;
        },
        [](auto& j) {
            return symbolic::sub(symbolic::sub(symbolic::symbol("N"), symbolic::one()), j);
        }
    );
    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(*first, *second);
    EXPECT_FALSE(tile_fusion.can_be_applied(builder, analysis_manager));
}

namespace {

/// Two tile maps over N in tiles of 4, each copying one tile: B[t:t+4] = A[t:t+4], then C[u:u+4] = B[u+shift:...].
std::pair<structured_control_flow::Map*, structured_control_flow::Map*>
tile_copies(builder::StructuredSDFGBuilder& builder, int64_t shift) {
    types::Scalar sym_desc(types::PrimitiveType::Int64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("t", sym_desc);
    builder.add_container("u", sym_desc);
    types::Scalar elem_desc(types::PrimitiveType::Float);
    types::Pointer desc(elem_desc);
    for (auto name : {"A", "B", "C"}) {
        builder.add_container(name, desc, true);
    }
    auto copy = [&](const std::string& tile,
                    const std::string& src,
                    const std::string& dst,
                    int64_t offset) -> structured_control_flow::Map* {
        auto counter = symbolic::symbol(tile);
        auto& map = builder.add_map(
            builder.subject().root(),
            counter,
            symbolic::Lt(counter, symbolic::symbol("N")),
            symbolic::zero(),
            symbolic::add(counter, symbolic::integer(4)),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        auto& block = builder.add_block(map.root());
        tiles::TiledCopy plan;
        plan.src = tiles::
            Layout({symbolic::integer(4)}, {symbolic::integer(1)}, symbolic::add(counter, symbolic::integer(offset)));
        plan.dst = tiles::Layout({symbolic::integer(4)}, {symbolic::integer(1)}, counter);
        plan.atom = tiles::CopyAtom::ScalarSync;
        auto& node = builder.add_library_node<tiles::TileCopyNode>(
            block, DebugInfo(), data_flow::ImplementationType{"DUMMY"}, plan, tiles::CopyDirection::In, 16u
        );
        builder.add_computational_memlet(block, builder.add_access(block, dst), node, "_dst", {}, desc);
        builder.add_computational_memlet(block, builder.add_access(block, src), node, "_src", {}, desc);
        return &map;
    };
    auto* first = copy("t", "A", "B", 0);
    auto* second = copy("u", "B", "C", shift);
    return {first, second};
}

} // namespace

TEST(TileFusionTest, TileCopiesOfTheSameTileFuseInParallel) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto [first, second] = tile_copies(builder, 0);
    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(*first, *second);
    ASSERT_TRUE(tile_fusion.can_be_applied(builder, analysis_manager));
    EXPECT_FALSE(tile_fusion.sequential());
}

TEST(TileFusionTest, TileCopyOfTheNextTileIsRejected) {
    // The second copy reads the tile the next iteration's first copy writes.
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto [first, second] = tile_copies(builder, 4);
    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(*first, *second);
    EXPECT_FALSE(tile_fusion.can_be_applied(builder, analysis_manager));
}

TEST(TileFusionTest, TransposedReadIsRejected) {
    // B[i][k] = A[i][k] over row tiles, then C[j][k] = B[k][j]: each row tile reads a column of every row tile.
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    types::Scalar sym_desc(types::PrimitiveType::Int64);
    for (auto name : {"t", "i", "k", "u", "j", "l"}) {
        builder.add_container(name, sym_desc);
    }
    types::Scalar elem_desc(types::PrimitiveType::Double);
    types::Array row(elem_desc, symbolic::integer(64));
    types::Array matrix(row, symbolic::integer(64));
    for (auto name : {"A", "B", "C"}) {
        builder.add_container(name, matrix, true);
    }
    auto nest = [&](const std::string& tile, const std::string& point, const std::string& column, bool transposed) {
        auto t = symbolic::symbol(tile);
        auto p = symbolic::symbol(point);
        auto c = symbolic::symbol(column);
        auto sequential = structured_control_flow::ScheduleType_Sequential::create();
        auto& outer = builder.add_map(
            builder.subject().root(),
            t,
            symbolic::Lt(t, symbolic::integer(64)),
            symbolic::zero(),
            symbolic::add(t, symbolic::integer(8)),
            sequential
        );
        auto& rows = builder.add_map(
            outer.root(),
            p,
            symbolic::Lt(p, symbolic::add(t, symbolic::integer(8))),
            t,
            symbolic::add(p, symbolic::one()),
            sequential
        );
        auto& columns = builder.add_map(
            rows.root(),
            c,
            symbolic::Lt(c, symbolic::integer(64)),
            symbolic::zero(),
            symbolic::add(c, symbolic::one()),
            sequential
        );
        auto& block = builder.add_block(columns.root());
        auto& src = builder.add_access(block, transposed ? "B" : "A");
        auto& dst = builder.add_access(block, transposed ? "C" : "B");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(
            block, src, tasklet, "_in", transposed ? data_flow::Subset{c, p} : data_flow::Subset{p, c}, matrix
        );
        builder.add_computational_memlet(block, tasklet, "_out", dst, {p, c}, matrix);
        return &outer;
    };
    auto* first = nest("t", "i", "k", false);
    auto* second = nest("u", "j", "l", true);
    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(*first, *second);
    EXPECT_FALSE(tile_fusion.can_be_applied(builder, analysis_manager));
}

TEST(TileFusionTest, LibraryNodeWithoutAccessMetadataIsRejected) {
    // B[i] = A[i]; C[j] = B[j], and the second map also memmoves C over A, which later tiles of the first map read.
    // memmove reports no pointer access metadata: it may access and capture any element of both.
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto [first, second] = producer_consumer(
        builder,
        [](auto& i) {
            return i;
        },
        [](auto& j) {
            return j;
        }
    );
    types::Scalar elem_desc(types::PrimitiveType::Double);
    types::Pointer desc(elem_desc);
    auto& block = builder.add_block(second->root());
    auto& node = builder.add_library_node<stdlib::MemmoveNode>(block, DebugInfo(), symbolic::integer(256));
    builder.add_computational_memlet(block, builder.add_access(block, "A"), node, "_dst", {}, desc);
    builder.add_computational_memlet(block, builder.add_access(block, "C"), node, "_src", {}, desc);
    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(*first, *second);
    EXPECT_FALSE(tile_fusion.can_be_applied(builder, analysis_manager));
}

TEST(TileFusionTest, ReferenceIntoAContainerIsRejected) {
    // B[i] = A[i]; C[j] = B[j], and the second map also reads the next tile's B through P = &B[0]: P[u + 32].
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto [first, second] = producer_consumer(
        builder,
        [](auto& i) {
            return i;
        },
        [](auto& j) {
            return j;
        }
    );
    types::Scalar elem_desc(types::PrimitiveType::Double);
    types::Pointer desc(elem_desc);
    builder.add_container("P", desc);
    auto& alias = builder.add_block(second->root());
    builder.add_reference_memlet(
        alias, builder.add_access(alias, "B"), builder.add_access(alias, "P"), {symbolic::zero()}, desc
    );
    auto& read = builder.add_block(second->root());
    auto& tasklet = builder.add_tasklet(read, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(
        read,
        builder.add_access(read, "P"),
        tasklet,
        "_in",
        {symbolic::add(symbolic::symbol("u"), symbolic::integer(32))},
        desc
    );
    builder
        .add_computational_memlet(read, tasklet, "_out", builder.add_access(read, "C"), {symbolic::symbol("u")}, desc);
    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(*first, *second);
    EXPECT_FALSE(tile_fusion.can_be_applied(builder, analysis_manager));
}

// =============================================================================
// Aligning iterations by number
// =============================================================================

namespace {

/// B[i] = A[i] over 256 elements in tiles of 32 counted by t, then C[x] = B[x] over the same tiles counted by u from
/// @p init in steps of @p step: tile u's elements x = 32 * ((u - init) / step + shift) + p.
std::pair<structured_control_flow::Map*, structured_control_flow::Map*>
aligned_tiles(builder::StructuredSDFGBuilder& builder, int64_t init, int64_t step, int64_t shift = 0) {
    types::Scalar sym_desc(types::PrimitiveType::Int64);
    for (auto name : {"t", "i", "u", "p"}) {
        builder.add_container(name, sym_desc);
    }
    types::Scalar elem_desc(types::PrimitiveType::Double);
    types::Pointer desc(elem_desc);
    for (auto name : {"A", "B", "C"}) {
        builder.add_container(name, desc, true);
    }
    auto sequential = structured_control_flow::ScheduleType_Sequential::create();
    auto copy = [&](structured_control_flow::Sequence& body,
                    const std::string& src,
                    const std::string& dst,
                    const symbolic::Expression& element) {
        auto& block = builder.add_block(body);
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, builder.add_access(block, src), tasklet, "_in", {element}, desc);
        builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, dst), {element}, desc);
    };
    auto t = symbolic::symbol("t");
    auto i = symbolic::symbol("i");
    auto& first = builder.add_map(
        builder.subject().root(),
        t,
        symbolic::Lt(t, symbolic::integer(256)),
        symbolic::zero(),
        symbolic::add(t, symbolic::integer(32)),
        sequential
    );
    auto& points = builder.add_map(
        first.root(),
        i,
        symbolic::Lt(i, symbolic::add(t, symbolic::integer(32))),
        t,
        symbolic::add(i, symbolic::one()),
        sequential
    );
    copy(points.root(), "A", "B", i);
    auto u = symbolic::symbol("u");
    auto p = symbolic::symbol("p");
    auto& second = builder.add_map(
        builder.subject().root(),
        u,
        symbolic::Lt(u, symbolic::integer(init + 8 * step)),
        symbolic::integer(init),
        symbolic::add(u, symbolic::integer(step)),
        sequential
    );
    auto& lanes = builder.add_map(
        second.root(),
        p,
        symbolic::Lt(p, symbolic::integer(32)),
        symbolic::zero(),
        symbolic::add(p, symbolic::one()),
        sequential
    );
    // 32 * (u - init) / step, exact for the steps the tests use.
    auto tile = symbolic::
        add(symbolic::mul(symbolic::integer(32 / step), symbolic::sub(u, symbolic::integer(init))),
            symbolic::integer(32 * shift));
    copy(lanes.root(), "B", "C", symbolic::add(tile, p));
    return {&first, &second};
}

} // namespace

TEST(TileFusionTest, DifferentStepsAlignIterationsByNumber) {
    // The second map counts the tiles 0, 1, ..., 7: its n-th iteration reads what the first's n-th wrote.
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto [first, second] = aligned_tiles(builder, 0, 1);
    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(*first, *second);
    ASSERT_TRUE(tile_fusion.can_be_applied(builder, analysis_manager));
    EXPECT_FALSE(tile_fusion.sequential());
    tile_fusion.apply(builder, analysis_manager);
    ASSERT_EQ(builder.subject().root().size(), 1u);
    auto* fused = dyn_cast<structured_control_flow::Map*>(&builder.subject().root().at(0));
    ASSERT_NE(fused, nullptr);
    EXPECT_TRUE(symbolic::eq(fused->init(), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(fused->stride(), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(fused->num_iterations(), symbolic::integer(8)));
    // The first body's tile starts at 32 k.
    auto* points = dyn_cast<structured_control_flow::Map*>(&fused->root().at(0));
    ASSERT_NE(points, nullptr);
    EXPECT_TRUE(symbolic::eq(points->init(), symbolic::mul(symbolic::integer(32), fused->indvar())));
}

TEST(TileFusionTest, OffsetInitAlignsIterationsByNumber) {
    // The second map counts the tiles from 32 in the first's steps: u = t + 32.
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto [first, second] = aligned_tiles(builder, 32, 32);
    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(*first, *second);
    ASSERT_TRUE(tile_fusion.can_be_applied(builder, analysis_manager));
    EXPECT_FALSE(tile_fusion.sequential());
    tile_fusion.apply(builder, analysis_manager);
    ASSERT_EQ(builder.subject().root().size(), 1u);
    auto* fused = dyn_cast<structured_control_flow::Map*>(&builder.subject().root().at(0));
    ASSERT_NE(fused, nullptr);
    EXPECT_TRUE(symbolic::eq(fused->init(), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(fused->stride(), symbolic::integer(32)));
}

TEST(TileFusionTest, MisalignedIterationsAreRejected) {
    // The second map's n-th iteration reads what the first's (n+1)-th writes: B[32 (u + 1) + p].
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto [first, second] = aligned_tiles(builder, 0, 1, 1);
    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(*first, *second);
    EXPECT_FALSE(tile_fusion.can_be_applied(builder, analysis_manager));
}

TEST(TileFusionTest, ShadowedCounterIsRejected) {
    // The point loop of each map counts with its tile loop's name.
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    types::Scalar sym_desc(types::PrimitiveType::Int64);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    types::Scalar elem_desc(types::PrimitiveType::Double);
    types::Pointer desc(elem_desc);
    for (auto name : {"A", "B", "C"}) {
        builder.add_container(name, desc, true);
    }
    auto sequential = structured_control_flow::ScheduleType_Sequential::create();
    auto nest = [&](const std::string& name, const std::string& src, const std::string& dst) {
        auto c = symbolic::symbol(name);
        auto& tiles = builder.add_map(
            builder.subject().root(),
            c,
            symbolic::Lt(c, symbolic::integer(256)),
            symbolic::zero(),
            symbolic::add(c, symbolic::integer(32)),
            sequential
        );
        auto& points = builder.add_map(
            tiles.root(),
            c,
            symbolic::Lt(c, symbolic::add(c, symbolic::integer(32))),
            c,
            symbolic::add(c, symbolic::one()),
            sequential
        );
        auto& block = builder.add_block(points.root());
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, builder.add_access(block, src), tasklet, "_in", {c}, desc);
        builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, dst), {c}, desc);
        return &tiles;
    };
    auto* first = nest("i", "A", "B");
    auto* second = nest("j", "B", "C");
    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(*first, *second);
    EXPECT_FALSE(tile_fusion.can_be_applied(builder, analysis_manager));
}

TEST(TileFusionTest, TileCopyOutWritesTheGlobalTile) {
    // Copy tile t of A out of the buffer L into B, then copy tile u of B in: a copy out writes the global tile its
    // plan's `src` lays out, so both maps touch tile t of B in iteration t.
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    types::Scalar sym_desc(types::PrimitiveType::Int64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("t", sym_desc);
    builder.add_container("u", sym_desc);
    types::Scalar elem_desc(types::PrimitiveType::Float);
    types::Pointer desc(elem_desc);
    for (auto name : {"L", "B", "C"}) {
        builder.add_container(name, desc, true);
    }
    auto copy =
        [&](const std::string& tile, const std::string& src, const std::string& dst, tiles::CopyDirection direction) {
            auto counter = symbolic::symbol(tile);
            auto& map = builder.add_map(
                builder.subject().root(),
                counter,
                symbolic::Lt(counter, symbolic::symbol("N")),
                symbolic::zero(),
                symbolic::add(counter, symbolic::integer(4)),
                structured_control_flow::ScheduleType_Sequential::create()
            );
            auto& block = builder.add_block(map.root());
            tiles::TiledCopy plan;
            // The global tile starts at the counter, the buffer's at zero.
            plan.src = tiles::Layout({symbolic::integer(4)}, {symbolic::integer(1)}, counter);
            plan.dst = tiles::Layout({symbolic::integer(4)}, {symbolic::integer(1)}, symbolic::zero());
            plan.atom = tiles::CopyAtom::ScalarSync;
            auto& node = builder.add_library_node<
                tiles::TileCopyNode>(block, DebugInfo(), data_flow::ImplementationType{"DUMMY"}, plan, direction, 16u);
            builder.add_computational_memlet(block, builder.add_access(block, dst), node, "_dst", {}, desc);
            builder.add_computational_memlet(block, builder.add_access(block, src), node, "_src", {}, desc);
            return &map;
        };
    auto* first = copy("t", "L", "B", tiles::CopyDirection::Out);
    auto* second = copy("u", "B", "C", tiles::CopyDirection::In);
    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(*first, *second);
    ASSERT_TRUE(tile_fusion.can_be_applied(builder, analysis_manager));
    EXPECT_FALSE(tile_fusion.sequential());
}

namespace {

const std::string ITERATION_PRIVATE_SCHEDULE = "TILE_FUSION_ITERATION_PRIVATE";
const types::StorageType ITERATION_PRIVATE_STORAGE("TILE_FUSION_PRIVATE");

/// Each iteration of a map scheduled ITERATION_PRIVATE_SCHEDULE has its own ITERATION_PRIVATE_STORAGE.
class IterationPrivateTarget : public tiles::TileTarget {
public:
    std::optional<tiles::AxisSchedule> classify(const structured_control_flow::ScheduleType&) const override {
        return std::nullopt;
    }
    tiles::Space space(tiles::Level) const override {
        return tiles::Space::Global;
    }
    bool supports_cooperative_staging(const structured_control_flow::ScheduleType&) const override {
        return false;
    }
    types::StorageType storage_type(tiles::Space) const override {
        return types::StorageType::CPU_Heap();
    }
    unsigned lane_width() const override {
        return 1;
    }
    data_flow::ImplementationType implementation_type() const override {
        return data_flow::ImplementationType{"DUMMY"};
    }
    bool iteration_private(
        const structured_control_flow::ScheduleType& sched, const types::StorageType& storage
    ) const override {
        return sched.value() == ITERATION_PRIVATE_SCHEDULE && storage == ITERATION_PRIVATE_STORAGE;
    }
};

/// Two maps over 8 iterations under @p schedule: S[0:4] = A[4t:4t+4], then B[4u:4u+4] = S[0:4], with S a scratch buffer
/// in @p storage.
std::pair<structured_control_flow::Map*, structured_control_flow::Map*> scratch_maps(
    builder::StructuredSDFGBuilder& builder,
    const structured_control_flow::ScheduleType& schedule,
    const types::StorageType& storage
) {
    types::Scalar sym_desc(types::PrimitiveType::Int64);
    for (auto name : {"t", "u", "p", "q"}) {
        builder.add_container(name, sym_desc);
    }
    types::Scalar elem_desc(types::PrimitiveType::Float);
    types::Pointer desc(elem_desc);
    builder.add_container("A", desc, true);
    builder.add_container("B", desc, true);
    types::Array scratch(storage, 0, "", elem_desc, symbolic::integer(4));
    builder.add_container("S", scratch);
    auto map = [&](const std::string& tile, const std::string& point, bool fill) {
        auto t = symbolic::symbol(tile);
        auto p = symbolic::symbol(point);
        auto& outer = builder.add_map(
            builder.subject().root(),
            t,
            symbolic::Lt(t, symbolic::integer(8)),
            symbolic::zero(),
            symbolic::add(t, symbolic::one()),
            schedule
        );
        auto& inner = builder.add_for(
            outer.root(), p, symbolic::Lt(p, symbolic::integer(4)), symbolic::zero(), symbolic::add(p, symbolic::one())
        );
        auto& block = builder.add_block(inner.root());
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        auto global = symbolic::add(symbolic::mul(symbolic::integer(4), t), p);
        if (fill) {
            builder.add_computational_memlet(block, builder.add_access(block, "A"), tasklet, "_in", {global}, desc);
            builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, "S"), {p}, scratch);
        } else {
            builder.add_computational_memlet(block, builder.add_access(block, "S"), tasklet, "_in", {p}, scratch);
            builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, "B"), {global}, desc);
        }
        return &outer;
    };
    auto* first = map("t", "p", true);
    auto* second = map("u", "q", false);
    return {first, second};
}

} // namespace

TEST(TileFusionTest, SharedScratchIsRejected) {
    // Every iteration reuses S: the second map's first iteration reads what the first map's last wrote.
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto [first, second] =
        scratch_maps(builder, structured_control_flow::ScheduleType_Sequential::create(), types::StorageType::CPU_Stack());
    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(*first, *second);
    EXPECT_FALSE(tile_fusion.can_be_applied(builder, analysis_manager));
}

TEST(TileFusionTest, IterationPrivateScratchFusesInParallel) {
    // Each iteration has its own S, the same in both maps: the n-th iteration of the second reads what the n-th of
    // the first wrote.
    tiles::TileTargetRegistry::instance()
        .register_target(ITERATION_PRIVATE_SCHEDULE, std::make_shared<IterationPrivateTarget>());
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    structured_control_flow::ScheduleType
        schedule(ITERATION_PRIVATE_SCHEDULE, structured_control_flow::ScheduleTypeCategory::Offloader);
    auto [first, second] = scratch_maps(builder, schedule, ITERATION_PRIVATE_STORAGE);
    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(*first, *second);
    ASSERT_TRUE(tile_fusion.can_be_applied(builder, analysis_manager));
    EXPECT_FALSE(tile_fusion.sequential());
}

TEST(TileFusionTest, SequentialLoopFusesSequentially) {
    // map t: B[t:t+32] = A[t:t+32]; for u: s += B[u:u+32]: the reduction keeps its order in a fused For.
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    types::Scalar index(types::PrimitiveType::Int64);
    for (auto name : {"t", "i", "u", "j"}) {
        builder.add_container(name, index);
    }
    types::Scalar elem(types::PrimitiveType::Double);
    types::Pointer desc(elem);
    builder.add_container("A", desc, true);
    builder.add_container("B", desc, true);
    builder.add_container("s", elem, true);
    auto& root = builder.subject().root();
    auto t = symbolic::symbol("t");
    auto i = symbolic::symbol("i");
    auto& first = builder.add_map(
        root,
        t,
        symbolic::Lt(t, symbolic::integer(256)),
        symbolic::zero(),
        symbolic::add(t, symbolic::integer(32)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& points = builder.add_map(
        first.root(),
        i,
        symbolic::Lt(i, symbolic::add(t, symbolic::integer(32))),
        t,
        symbolic::add(i, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    {
        auto& block = builder.add_block(points.root());
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, builder.add_access(block, "A"), tasklet, "_in", {i}, desc);
        builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, "B"), {i}, desc);
    }
    auto u = symbolic::symbol("u");
    auto j = symbolic::symbol("j");
    auto& second = builder.add_for(
        root, u, symbolic::Lt(u, symbolic::integer(256)), symbolic::zero(), symbolic::add(u, symbolic::integer(32))
    );
    auto& sum = builder.add_for(
        second.root(), j, symbolic::Lt(j, symbolic::add(u, symbolic::integer(32))), u, symbolic::add(j, symbolic::one())
    );
    {
        auto& block = builder.add_block(sum.root());
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block, builder.add_access(block, "s"), tasklet, "_in1", {}, elem);
        builder.add_computational_memlet(block, builder.add_access(block, "B"), tasklet, "_in2", {j}, desc);
        builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, "s"), {}, elem);
    }
    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::TileFusion tile_fusion(first, second);
    ASSERT_TRUE(tile_fusion.can_be_applied(builder, analysis_manager));
    EXPECT_TRUE(tile_fusion.sequential());
    tile_fusion.apply(builder, analysis_manager);
    ASSERT_EQ(root.size(), 1u);
    EXPECT_NE(dyn_cast<structured_control_flow::For*>(&root.at(0)), nullptr);
}
