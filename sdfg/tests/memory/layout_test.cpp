#include "sdfg/memory/layout.h"

#include <gtest/gtest.h>

#include <iostream>

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/library_nodes/math/blas/gemm_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/symbolic/extreme_values.h"
#include "sdfg/symbolic/options.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/array.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/types/tensor.h"
#include "sdfg/types/type.h"

using namespace sdfg;

TEST(MemoryLayoutAnalysisTest, BoundBudgetOptionIsPerAnalysis) {
    builder::StructuredSDFGBuilder builder("budget", FunctionType_CPU);
    builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
    builder.add_container("A", types::Pointer(types::Scalar(types::PrimitiveType::Float)), true);
    auto i = symbolic::symbol("i");
    auto& loop = builder.add_map(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(10)),
        symbolic::zero(),
        symbolic::add(i, symbolic::one()),
        ScheduleType_Sequential::create()
    );
    auto& block = builder.add_block(loop.root());
    auto& input = builder.add_access(block, "A");
    auto& output = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, input, tasklet, "_in", {i});
    builder.add_computational_memlet(block, tasklet, "_out", output, {i});

    OptionRegistry registry;
    registry.register_option(symbolic::BOUND_BUDGET.spec(symbolic::DEFAULT_BOUND_BUDGET, "Bound budget"));
    Options limited;
    limited.set_option(registry, "symbolic.bound_budget", int64_t{0});
    analysis::AnalysisManager limited_manager(builder.subject(), limited);
    EXPECT_EQ(limited_manager.get<memory::LayoutAnalysis>().tile(loop, "A"), nullptr);

    analysis::AnalysisManager default_manager(builder.subject());
    auto* tile = default_manager.get<memory::LayoutAnalysis>().tile(loop, "A");
    ASSERT_NE(tile, nullptr);
    ASSERT_EQ(tile->min_subset.size(), 1);
    ASSERT_EQ(tile->max_subset.size(), 1);
    EXPECT_TRUE(symbolic::eq(tile->min_subset[0], symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile->max_subset[0], symbolic::integer(9)));
}

TEST(MemoryLayoutAnalysisTest, Linearized_2D_RowMajor) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("N", index_type, true);
    builder.add_container("M", index_type, true);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("A", pointer_type, true);

    // Define outer loop: for i in [0, N)
    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto& outer_loop =
        builder.add_for(root, i, symbolic::Lt(i, N), symbolic::integer(0), symbolic::add(i, symbolic::one()));

    // Define inner loop: for j in [0, M)
    auto& inner_loop =
        builder
            .add_for(outer_loop.root(), j, symbolic::Lt(j, M), symbolic::integer(0), symbolic::add(j, symbolic::one()));

    // Create block with linearized access: A[i*M + j]
    auto& block = builder.add_block(inner_loop.root());
    auto& access_in = builder.add_access(block, "A");
    auto& access_out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    auto linearized = symbolic::add(symbolic::mul(i, M), j);
    auto& memlet_in = builder.add_computational_memlet(block, access_in, tasklet, "_in", {linearized});
    auto& memlet_out = builder.add_computational_memlet(block, tasklet, "_out", access_out, {linearized});

    // Run the analysis
    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    // Check access in body
    auto result_in = analysis.access(memlet_in);
    ASSERT_NE(result_in, nullptr);

    ASSERT_EQ(result_in->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(result_in->min_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(result_in->min_subset.at(1), j));

    const auto& layout_in = result_in->layout;
    ASSERT_EQ(layout_in.shape().size(), 2);
    EXPECT_TRUE(symbolic::eq(layout_in.shape().at(0), symbolic::symbol("__unbounded__")));
    EXPECT_TRUE(symbolic::eq(layout_in.shape().at(1), M));

    ASSERT_EQ(layout_in.strides().size(), 2);
    EXPECT_TRUE(symbolic::eq(layout_in.strides().at(0), M));
    EXPECT_TRUE(symbolic::eq(layout_in.strides().at(1), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(layout_in.offset(), symbolic::zero()));

    // Check tile at inner loop
    auto* tile_j = analysis.tile(inner_loop, "A");
    ASSERT_NE(tile_j, nullptr);

    ASSERT_EQ(tile_j->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j->min_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(tile_j->min_subset.at(1), symbolic::zero()));

    ASSERT_EQ(tile_j->max_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j->max_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(tile_j->max_subset.at(1), symbolic::sub(M, symbolic::one())));

    auto& tile_j_layout = tile_j->layout;
    ASSERT_EQ(tile_j_layout.shape().size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j_layout.shape().at(0), symbolic::symbol("__unbounded__")));
    EXPECT_TRUE(symbolic::eq(tile_j_layout.shape().at(1), M));

    ASSERT_EQ(tile_j_layout.strides().size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j_layout.strides().at(0), M));
    EXPECT_TRUE(symbolic::eq(tile_j_layout.strides().at(1), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(tile_j_layout.offset(), symbolic::zero()));

    // Inner tile extents: [1, M] and contiguous range: [i*M, i*M + M-1]
    auto tile_j_ext = tile_j->extents();
    ASSERT_EQ(tile_j_ext.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j_ext.at(0), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(tile_j_ext.at(1), M));

    auto [tile_j_first, tile_j_last] = tile_j->contiguous_range();
    EXPECT_TRUE(symbolic::eq(tile_j_first, symbolic::mul(i, M)));
    EXPECT_TRUE(symbolic::eq(tile_j_last, symbolic::sub(symbolic::add(symbolic::mul(i, M), M), symbolic::one())));

    // Check tile at outer loop
    auto* tile_i = analysis.tile(outer_loop, "A");
    ASSERT_NE(tile_i, nullptr);

    ASSERT_EQ(tile_i->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i->min_subset.at(0), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_i->min_subset.at(1), symbolic::zero()));

    ASSERT_EQ(tile_i->max_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i->max_subset.at(0), symbolic::sub(N, symbolic::one())));
    EXPECT_TRUE(symbolic::eq(tile_i->max_subset.at(1), symbolic::sub(M, symbolic::one())));

    auto& tile_i_layout = tile_i->layout;
    ASSERT_EQ(tile_i_layout.shape().size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i_layout.shape().at(0), symbolic::symbol("__unbounded__")));
    EXPECT_TRUE(symbolic::eq(tile_i_layout.shape().at(1), M));

    ASSERT_EQ(tile_i_layout.strides().size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i_layout.strides().at(0), M));
    EXPECT_TRUE(symbolic::eq(tile_i_layout.strides().at(1), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(tile_i_layout.offset(), symbolic::zero()));

    // Outer tile extents: [N, M] and contiguous range: [0, (N-1)*M + M-1] = [0, N*M - 1]
    auto tile_i_ext = tile_i->extents();
    ASSERT_EQ(tile_i_ext.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i_ext.at(0), N));
    EXPECT_TRUE(symbolic::eq(tile_i_ext.at(1), M));

    auto [tile_i_first, tile_i_last] = tile_i->contiguous_range();
    EXPECT_TRUE(symbolic::eq(tile_i_first, symbolic::zero()));
    // last = M*(N-1) + (M-1) = MN - 1
    EXPECT_TRUE(symbolic::eq(tile_i_last, symbolic::sub(symbolic::mul(M, N), symbolic::one())));
}

TEST(MemoryLayoutAnalysisTest, Linearized_2D_ColMajor) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("N", index_type, true);
    builder.add_container("M", index_type, true);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("A", pointer_type, true);

    // Define outer loop: for i in [0, N)
    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto& outer_loop =
        builder.add_for(root, i, symbolic::Lt(i, N), symbolic::integer(0), symbolic::add(i, symbolic::one()));

    // Define inner loop: for j in [0, M)
    auto& inner_loop =
        builder
            .add_for(outer_loop.root(), j, symbolic::Lt(j, M), symbolic::integer(0), symbolic::add(j, symbolic::one()));

    // Create block with linearized access: A[j*N + i]
    auto& block = builder.add_block(inner_loop.root());
    auto& access_in = builder.add_access(block, "A");
    auto& access_out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    auto linearized = symbolic::add(symbolic::mul(j, N), i);
    auto& memlet_in = builder.add_computational_memlet(block, access_in, tasklet, "_in", {linearized});
    auto& memlet_out = builder.add_computational_memlet(block, tasklet, "_out", access_out, {linearized});

    // Run the analysis
    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    // Check access in body
    auto result_in = analysis.access(memlet_in);
    ASSERT_NE(result_in, nullptr);

    ASSERT_EQ(result_in->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(result_in->min_subset.at(0), j));
    EXPECT_TRUE(symbolic::eq(result_in->min_subset.at(1), i));

    const auto& layout_in = result_in->layout;
    ASSERT_EQ(layout_in.shape().size(), 2);
    EXPECT_TRUE(symbolic::eq(layout_in.shape().at(0), symbolic::symbol("__unbounded__")));
    EXPECT_TRUE(symbolic::eq(layout_in.shape().at(1), N));

    ASSERT_EQ(layout_in.strides().size(), 2);
    EXPECT_TRUE(symbolic::eq(layout_in.strides().at(0), N));
    EXPECT_TRUE(symbolic::eq(layout_in.strides().at(1), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(layout_in.offset(), symbolic::zero()));

    // Check tile at inner loop
    auto* tile_j = analysis.tile(inner_loop, "A");
    ASSERT_NE(tile_j, nullptr);

    ASSERT_EQ(tile_j->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j->min_subset.at(0), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_j->min_subset.at(1), i));

    ASSERT_EQ(tile_j->max_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j->max_subset.at(0), symbolic::sub(M, symbolic::one())));
    EXPECT_TRUE(symbolic::eq(tile_j->max_subset.at(1), i));

    auto& tile_j_layout = tile_j->layout;
    ASSERT_EQ(tile_j_layout.shape().size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j_layout.shape().at(0), symbolic::symbol("__unbounded__")));
    EXPECT_TRUE(symbolic::eq(tile_j_layout.shape().at(1), N));

    ASSERT_EQ(tile_j_layout.strides().size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j_layout.strides().at(0), N));
    EXPECT_TRUE(symbolic::eq(tile_j_layout.strides().at(1), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(tile_j_layout.offset(), symbolic::zero()));

    // Inner tile extents: [M, 1] and contiguous range: [i, N*(M-1) + i]
    auto tile_j_ext = tile_j->extents();
    ASSERT_EQ(tile_j_ext.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j_ext.at(0), M));
    EXPECT_TRUE(symbolic::eq(tile_j_ext.at(1), symbolic::one()));

    auto [tile_j_first, tile_j_last] = tile_j->contiguous_range();
    EXPECT_TRUE(symbolic::eq(tile_j_first, i));
    // last = N*(M-1) + i = MN - N + i
    EXPECT_TRUE(symbolic::eq(tile_j_last, symbolic::add(symbolic::sub(symbolic::mul(M, N), N), i)));

    // Check tile at outer loop
    auto* tile_i = analysis.tile(outer_loop, "A");
    ASSERT_NE(tile_i, nullptr);

    ASSERT_EQ(tile_i->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i->min_subset.at(0), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_i->min_subset.at(1), symbolic::zero()));

    ASSERT_EQ(tile_i->max_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i->max_subset.at(0), symbolic::sub(M, symbolic::one())));
    EXPECT_TRUE(symbolic::eq(tile_i->max_subset.at(1), symbolic::sub(N, symbolic::one())));

    auto& tile_i_layout = tile_i->layout;
    ASSERT_EQ(tile_i_layout.shape().size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i_layout.shape().at(0), symbolic::symbol("__unbounded__")));
    EXPECT_TRUE(symbolic::eq(tile_i_layout.shape().at(1), N));

    ASSERT_EQ(tile_i_layout.strides().size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i_layout.strides().at(0), N));
    EXPECT_TRUE(symbolic::eq(tile_i_layout.strides().at(1), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(tile_i_layout.offset(), symbolic::zero()));

    // Outer tile extents: [M, N]
    auto tile_i_ext = tile_i->extents();
    ASSERT_EQ(tile_i_ext.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i_ext.at(0), M));
    EXPECT_TRUE(symbolic::eq(tile_i_ext.at(1), N));

    auto [tile_i_first, tile_i_last] = tile_i->contiguous_range();
    EXPECT_TRUE(symbolic::eq(tile_i_first, symbolic::zero()));
    // last = N*(M-1) + (N-1) = MN - 1
    EXPECT_TRUE(symbolic::eq(tile_i_last, symbolic::sub(symbolic::mul(M, N), symbolic::one())));
}

TEST(MemoryLayoutAnalysisTest, Linearized_3D_RowMajor) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("N", index_type, true);
    builder.add_container("M", index_type, true);
    builder.add_container("K", index_type, true);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("k", index_type);
    builder.add_container("A", pointer_type, true);

    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    auto K = symbolic::symbol("K");
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto k = symbolic::symbol("k");

    // for i in [0, N)
    auto& outer_loop =
        builder.add_for(root, i, symbolic::Lt(i, N), symbolic::integer(0), symbolic::add(i, symbolic::one()));
    // for j in [0, M)
    auto& middle_loop =
        builder
            .add_for(outer_loop.root(), j, symbolic::Lt(j, M), symbolic::integer(0), symbolic::add(j, symbolic::one()));
    // for k in [0, K)
    auto& inner_loop =
        builder
            .add_for(middle_loop.root(), k, symbolic::Lt(k, K), symbolic::integer(0), symbolic::add(k, symbolic::one()));

    // A[i*M*K + j*K + k]
    auto& block = builder.add_block(inner_loop.root());
    auto& access_in = builder.add_access(block, "A");
    auto& access_out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    auto linearized = symbolic::add(symbolic::add(symbolic::mul(i, symbolic::mul(M, K)), symbolic::mul(j, K)), k);
    auto& memlet_in = builder.add_computational_memlet(block, access_in, tasklet, "_in", {linearized});
    auto& memlet_out = builder.add_computational_memlet(block, tasklet, "_out", access_out, {linearized});

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    // Check access in body
    auto result_in = analysis.access(memlet_in);
    ASSERT_NE(result_in, nullptr);

    ASSERT_EQ(result_in->min_subset.size(), 3);
    EXPECT_TRUE(symbolic::eq(result_in->min_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(result_in->min_subset.at(1), j));
    EXPECT_TRUE(symbolic::eq(result_in->min_subset.at(2), k));

    const auto& layout_in = result_in->layout;
    ASSERT_EQ(layout_in.shape().size(), 3);
    EXPECT_TRUE(symbolic::eq(layout_in.shape().at(0), symbolic::symbol("__unbounded__")));
    EXPECT_TRUE(symbolic::eq(layout_in.shape().at(1), M));
    EXPECT_TRUE(symbolic::eq(layout_in.shape().at(2), K));

    ASSERT_EQ(layout_in.strides().size(), 3);
    EXPECT_TRUE(symbolic::eq(layout_in.strides().at(0), symbolic::mul(M, K)));
    EXPECT_TRUE(symbolic::eq(layout_in.strides().at(1), K));
    EXPECT_TRUE(symbolic::eq(layout_in.strides().at(2), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(layout_in.offset(), symbolic::zero()));

    // Check tile at innermost loop (k)
    auto* tile_k = analysis.tile(inner_loop, "A");
    ASSERT_NE(tile_k, nullptr);

    ASSERT_EQ(tile_k->min_subset.size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_k->min_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(tile_k->min_subset.at(1), j));
    EXPECT_TRUE(symbolic::eq(tile_k->min_subset.at(2), symbolic::zero()));

    ASSERT_EQ(tile_k->max_subset.size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_k->max_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(tile_k->max_subset.at(1), j));
    EXPECT_TRUE(symbolic::eq(tile_k->max_subset.at(2), symbolic::sub(K, symbolic::one())));

    auto& tile_k_layout = tile_k->layout;
    ASSERT_EQ(tile_k_layout.shape().size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_k_layout.shape().at(0), symbolic::symbol("__unbounded__")));
    EXPECT_TRUE(symbolic::eq(tile_k_layout.shape().at(1), M));
    EXPECT_TRUE(symbolic::eq(tile_k_layout.shape().at(2), K));

    ASSERT_EQ(tile_k_layout.strides().size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_k_layout.strides().at(0), symbolic::mul(M, K)));
    EXPECT_TRUE(symbolic::eq(tile_k_layout.strides().at(1), K));
    EXPECT_TRUE(symbolic::eq(tile_k_layout.strides().at(2), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(tile_k_layout.offset(), symbolic::zero()));

    // tile_k extents: [1, 1, K], range: [i*M*K + j*K, i*M*K + j*K + K-1]
    auto tile_k_ext = tile_k->extents();
    ASSERT_EQ(tile_k_ext.size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_k_ext.at(0), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(tile_k_ext.at(1), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(tile_k_ext.at(2), K));

    auto [tile_k_first, tile_k_last] = tile_k->contiguous_range();
    auto iMK_jK = symbolic::add(symbolic::mul(i, symbolic::mul(M, K)), symbolic::mul(j, K));
    EXPECT_TRUE(symbolic::eq(tile_k_first, iMK_jK));
    EXPECT_TRUE(symbolic::eq(tile_k_last, symbolic::add(iMK_jK, symbolic::sub(K, symbolic::one()))));

    // Check tile at middle loop (j)
    auto* tile_j = analysis.tile(middle_loop, "A");
    ASSERT_NE(tile_j, nullptr);

    ASSERT_EQ(tile_j->min_subset.size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_j->min_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(tile_j->min_subset.at(1), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_j->min_subset.at(2), symbolic::zero()));

    ASSERT_EQ(tile_j->max_subset.size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_j->max_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(tile_j->max_subset.at(1), symbolic::sub(M, symbolic::one())));
    EXPECT_TRUE(symbolic::eq(tile_j->max_subset.at(2), symbolic::sub(K, symbolic::one())));

    auto& tile_j_layout = tile_j->layout;
    ASSERT_EQ(tile_j_layout.shape().size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_j_layout.shape().at(0), symbolic::symbol("__unbounded__")));
    EXPECT_TRUE(symbolic::eq(tile_j_layout.shape().at(1), M));
    EXPECT_TRUE(symbolic::eq(tile_j_layout.shape().at(2), K));

    ASSERT_EQ(tile_j_layout.strides().size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_j_layout.strides().at(0), symbolic::mul(M, K)));
    EXPECT_TRUE(symbolic::eq(tile_j_layout.strides().at(1), K));
    EXPECT_TRUE(symbolic::eq(tile_j_layout.strides().at(2), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(tile_j_layout.offset(), symbolic::zero()));

    // tile_j extents: [1, M, K], range: [i*M*K, i*M*K + (M-1)*K + K-1]
    auto tile_j_ext = tile_j->extents();
    ASSERT_EQ(tile_j_ext.size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_j_ext.at(0), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(tile_j_ext.at(1), M));
    EXPECT_TRUE(symbolic::eq(tile_j_ext.at(2), K));

    auto [tile_j_first, tile_j_last] = tile_j->contiguous_range();
    // first = i*M*K
    EXPECT_TRUE(symbolic::eq(tile_j_first, symbolic::mul(i, symbolic::mul(M, K))));
    // last = i*MK + (M-1)*K + (K-1) = i*MK + MK - 1
    EXPECT_TRUE(
        symbolic::eq(
            tile_j_last,
            symbolic::sub(symbolic::add(symbolic::mul(i, symbolic::mul(M, K)), symbolic::mul(M, K)), symbolic::one())
        )
    );

    // Check tile at outer loop (i)
    auto* tile_i = analysis.tile(outer_loop, "A");
    ASSERT_NE(tile_i, nullptr);

    ASSERT_EQ(tile_i->min_subset.size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_i->min_subset.at(0), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_i->min_subset.at(1), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_i->min_subset.at(2), symbolic::zero()));

    ASSERT_EQ(tile_i->max_subset.size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_i->max_subset.at(0), symbolic::sub(N, symbolic::one())));
    EXPECT_TRUE(symbolic::eq(tile_i->max_subset.at(1), symbolic::sub(M, symbolic::one())));
    EXPECT_TRUE(symbolic::eq(tile_i->max_subset.at(2), symbolic::sub(K, symbolic::one())));

    auto& tile_i_layout = tile_i->layout;
    ASSERT_EQ(tile_i_layout.shape().size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_i_layout.shape().at(0), symbolic::symbol("__unbounded__")));
    EXPECT_TRUE(symbolic::eq(tile_i_layout.shape().at(1), M));
    EXPECT_TRUE(symbolic::eq(tile_i_layout.shape().at(2), K));

    ASSERT_EQ(tile_i_layout.strides().size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_i_layout.strides().at(0), symbolic::mul(M, K)));
    EXPECT_TRUE(symbolic::eq(tile_i_layout.strides().at(1), K));
    EXPECT_TRUE(symbolic::eq(tile_i_layout.strides().at(2), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(tile_i_layout.offset(), symbolic::zero()));

    // tile_i extents: [N, M, K], range: [0, (N-1)*M*K + (M-1)*K + K-1]
    auto tile_i_ext = tile_i->extents();
    ASSERT_EQ(tile_i_ext.size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_i_ext.at(0), N));
    EXPECT_TRUE(symbolic::eq(tile_i_ext.at(1), M));
    EXPECT_TRUE(symbolic::eq(tile_i_ext.at(2), K));

    auto [tile_i_first, tile_i_last] = tile_i->contiguous_range();
    EXPECT_TRUE(symbolic::eq(tile_i_first, symbolic::zero()));
    // last = (N-1)*MK + (M-1)*K + (K-1) = NMK - 1
    EXPECT_TRUE(symbolic::eq(tile_i_last, symbolic::sub(symbolic::mul(N, symbolic::mul(M, K)), symbolic::one())));
}

TEST(MemoryLayoutAnalysisTest, Linearized_3D_ColMajor) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("N", index_type, true);
    builder.add_container("M", index_type, true);
    builder.add_container("K", index_type, true);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("k", index_type);
    builder.add_container("A", pointer_type, true);

    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    auto K = symbolic::symbol("K");
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto k = symbolic::symbol("k");

    // for i in [0, N)
    auto& outer_loop =
        builder.add_for(root, i, symbolic::Lt(i, N), symbolic::integer(0), symbolic::add(i, symbolic::one()));
    // for j in [0, M)
    auto& middle_loop =
        builder
            .add_for(outer_loop.root(), j, symbolic::Lt(j, M), symbolic::integer(0), symbolic::add(j, symbolic::one()));
    // for k in [0, K)
    auto& inner_loop =
        builder
            .add_for(middle_loop.root(), k, symbolic::Lt(k, K), symbolic::integer(0), symbolic::add(k, symbolic::one()));

    // A[k*N*M + j*N + i]  (column-major)
    auto& block = builder.add_block(inner_loop.root());
    auto& access_in = builder.add_access(block, "A");
    auto& access_out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    auto linearized = symbolic::add(symbolic::add(symbolic::mul(k, symbolic::mul(N, M)), symbolic::mul(j, N)), i);
    auto& memlet_in = builder.add_computational_memlet(block, access_in, tasklet, "_in", {linearized});
    auto& memlet_out = builder.add_computational_memlet(block, tasklet, "_out", access_out, {linearized});

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    // Check access in body: delinearization recovers [k, j, i] with strides [N*M, N, 1]
    auto result_in = analysis.access(memlet_in);
    ASSERT_NE(result_in, nullptr);

    ASSERT_EQ(result_in->min_subset.size(), 3);
    EXPECT_TRUE(symbolic::eq(result_in->min_subset.at(0), k));
    EXPECT_TRUE(symbolic::eq(result_in->min_subset.at(1), j));
    EXPECT_TRUE(symbolic::eq(result_in->min_subset.at(2), i));

    const auto& layout_in = result_in->layout;
    ASSERT_EQ(layout_in.shape().size(), 3);
    EXPECT_TRUE(symbolic::eq(layout_in.shape().at(0), symbolic::symbol("__unbounded__")));
    EXPECT_TRUE(symbolic::eq(layout_in.shape().at(1), M));
    EXPECT_TRUE(symbolic::eq(layout_in.shape().at(2), N));

    ASSERT_EQ(layout_in.strides().size(), 3);
    EXPECT_TRUE(symbolic::eq(layout_in.strides().at(0), symbolic::mul(M, N)));
    EXPECT_TRUE(symbolic::eq(layout_in.strides().at(1), N));
    EXPECT_TRUE(symbolic::eq(layout_in.strides().at(2), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(layout_in.offset(), symbolic::zero()));

    // Check tile at innermost loop (k)
    auto* tile_k = analysis.tile(inner_loop, "A");
    ASSERT_NE(tile_k, nullptr);

    ASSERT_EQ(tile_k->min_subset.size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_k->min_subset.at(0), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_k->min_subset.at(1), j));
    EXPECT_TRUE(symbolic::eq(tile_k->min_subset.at(2), i));

    ASSERT_EQ(tile_k->max_subset.size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_k->max_subset.at(0), symbolic::sub(K, symbolic::one())));
    EXPECT_TRUE(symbolic::eq(tile_k->max_subset.at(1), j));
    EXPECT_TRUE(symbolic::eq(tile_k->max_subset.at(2), i));

    auto& tile_k_layout = tile_k->layout;
    ASSERT_EQ(tile_k_layout.shape().size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_k_layout.shape().at(0), symbolic::symbol("__unbounded__")));
    EXPECT_TRUE(symbolic::eq(tile_k_layout.shape().at(1), M));
    EXPECT_TRUE(symbolic::eq(tile_k_layout.shape().at(2), N));

    ASSERT_EQ(tile_k_layout.strides().size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_k_layout.strides().at(0), symbolic::mul(M, N)));
    EXPECT_TRUE(symbolic::eq(tile_k_layout.strides().at(1), N));
    EXPECT_TRUE(symbolic::eq(tile_k_layout.strides().at(2), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(tile_k_layout.offset(), symbolic::zero()));

    // tile_k extents: [K, 1, 1], range: [N*j + i, M*N*(K-1) + N*j + i]
    auto tile_k_ext = tile_k->extents();
    ASSERT_EQ(tile_k_ext.size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_k_ext.at(0), K));
    EXPECT_TRUE(symbolic::eq(tile_k_ext.at(1), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(tile_k_ext.at(2), symbolic::one()));

    auto [tile_k_first, tile_k_last] = tile_k->contiguous_range();
    auto Nj_i = symbolic::add(symbolic::mul(N, j), i);
    EXPECT_TRUE(symbolic::eq(tile_k_first, Nj_i));
    // last = MN*(K-1) + Nj + i = MNK - MN + Nj + i
    EXPECT_TRUE(
        symbolic::
            eq(tile_k_last,
               symbolic::add(symbolic::sub(symbolic::mul(symbolic::mul(M, N), K), symbolic::mul(M, N)), Nj_i))
    );

    // Check tile at middle loop (j)
    auto* tile_j = analysis.tile(middle_loop, "A");
    ASSERT_NE(tile_j, nullptr);

    ASSERT_EQ(tile_j->min_subset.size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_j->min_subset.at(0), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_j->min_subset.at(1), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_j->min_subset.at(2), i));

    ASSERT_EQ(tile_j->max_subset.size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_j->max_subset.at(0), symbolic::sub(K, symbolic::one())));
    EXPECT_TRUE(symbolic::eq(tile_j->max_subset.at(1), symbolic::sub(M, symbolic::one())));
    EXPECT_TRUE(symbolic::eq(tile_j->max_subset.at(2), i));

    auto& tile_j_layout = tile_j->layout;
    ASSERT_EQ(tile_j_layout.shape().size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_j_layout.shape().at(0), symbolic::symbol("__unbounded__")));
    EXPECT_TRUE(symbolic::eq(tile_j_layout.shape().at(1), M));
    EXPECT_TRUE(symbolic::eq(tile_j_layout.shape().at(2), N));

    ASSERT_EQ(tile_j_layout.strides().size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_j_layout.strides().at(0), symbolic::mul(M, N)));
    EXPECT_TRUE(symbolic::eq(tile_j_layout.strides().at(1), N));
    EXPECT_TRUE(symbolic::eq(tile_j_layout.strides().at(2), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(tile_j_layout.offset(), symbolic::zero()));

    // tile_j extents: [K, M, 1], range: [i, M*N*(K-1) + N*(M-1) + i]
    auto tile_j_ext = tile_j->extents();
    ASSERT_EQ(tile_j_ext.size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_j_ext.at(0), K));
    EXPECT_TRUE(symbolic::eq(tile_j_ext.at(1), M));
    EXPECT_TRUE(symbolic::eq(tile_j_ext.at(2), symbolic::one()));

    auto [tile_j_first, tile_j_last] = tile_j->contiguous_range();
    EXPECT_TRUE(symbolic::eq(tile_j_first, i));
    // last = MN*(K-1) + N*(M-1) + i = MNK - N + i
    EXPECT_TRUE(symbolic::eq(tile_j_last, symbolic::add(symbolic::sub(symbolic::mul(symbolic::mul(M, N), K), N), i)));

    // Check tile at outer loop (i)
    auto* tile_i = analysis.tile(outer_loop, "A");
    ASSERT_NE(tile_i, nullptr);

    ASSERT_EQ(tile_i->min_subset.size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_i->min_subset.at(0), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_i->min_subset.at(1), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_i->min_subset.at(2), symbolic::zero()));

    ASSERT_EQ(tile_i->max_subset.size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_i->max_subset.at(0), symbolic::sub(K, symbolic::one())));
    EXPECT_TRUE(symbolic::eq(tile_i->max_subset.at(1), symbolic::sub(M, symbolic::one())));
    EXPECT_TRUE(symbolic::eq(tile_i->max_subset.at(2), symbolic::sub(N, symbolic::one())));

    auto& tile_i_layout = tile_i->layout;
    ASSERT_EQ(tile_i_layout.shape().size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_i_layout.shape().at(0), symbolic::symbol("__unbounded__")));
    EXPECT_TRUE(symbolic::eq(tile_i_layout.shape().at(1), M));
    EXPECT_TRUE(symbolic::eq(tile_i_layout.shape().at(2), N));

    ASSERT_EQ(tile_i_layout.strides().size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_i_layout.strides().at(0), symbolic::mul(M, N)));
    EXPECT_TRUE(symbolic::eq(tile_i_layout.strides().at(1), N));
    EXPECT_TRUE(symbolic::eq(tile_i_layout.strides().at(2), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(tile_i_layout.offset(), symbolic::zero()));

    // tile_i extents: [K, M, N], range: [0, M*N*(K-1) + N*(M-1) + N-1]
    auto tile_i_ext = tile_i->extents();
    ASSERT_EQ(tile_i_ext.size(), 3);
    EXPECT_TRUE(symbolic::eq(tile_i_ext.at(0), K));
    EXPECT_TRUE(symbolic::eq(tile_i_ext.at(1), M));
    EXPECT_TRUE(symbolic::eq(tile_i_ext.at(2), N));

    auto [tile_i_first, tile_i_last] = tile_i->contiguous_range();
    EXPECT_TRUE(symbolic::eq(tile_i_first, symbolic::zero()));
    // last = MN*(K-1) + N*(M-1) + (N-1) = MNK - 1
    EXPECT_TRUE(symbolic::eq(tile_i_last, symbolic::sub(symbolic::mul(symbolic::mul(M, N), K), symbolic::one())));
}

TEST(MemoryLayoutAnalysisTest, Stencil_2D_5Point) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("N", index_type, true);
    builder.add_container("M", index_type, true);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("A", pointer_type, true);
    builder.add_container("B", pointer_type, true);

    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");

    // for i in [1, N-1)
    auto& outer_loop = builder.add_for(
        root,
        i,
        symbolic::Lt(i, symbolic::sub(N, symbolic::one())),
        symbolic::integer(1),
        symbolic::add(i, symbolic::one())
    );
    // for j in [1, M-1)
    auto& inner_loop = builder.add_for(
        outer_loop.root(),
        j,
        symbolic::Lt(j, symbolic::sub(M, symbolic::one())),
        symbolic::integer(1),
        symbolic::add(j, symbolic::one())
    );

    // 5-point stencil: B[i*M+j] = A[(i-1)*M+j] + A[(i+1)*M+j] + A[i*M+(j-1)] + A[i*M+(j+1)] + A[i*M+j]
    auto& block = builder.add_block(inner_loop.root());

    auto center = symbolic::add(symbolic::mul(i, M), j);
    auto north = symbolic::add(symbolic::mul(symbolic::sub(i, symbolic::one()), M), j);
    auto south = symbolic::add(symbolic::mul(symbolic::add(i, symbolic::one()), M), j);
    auto west = symbolic::add(symbolic::mul(i, M), symbolic::sub(j, symbolic::one()));
    auto east = symbolic::add(symbolic::mul(i, M), symbolic::add(j, symbolic::one()));

    auto& a_center = builder.add_access(block, "A");
    auto& a_north = builder.add_access(block, "A");
    auto& a_south = builder.add_access(block, "A");
    auto& a_west = builder.add_access(block, "A");
    auto& a_east = builder.add_access(block, "A");
    auto& b_out = builder.add_access(block, "B");

    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_c", "_n", "_s", "_w", "_e"});

    auto& m_center = builder.add_computational_memlet(block, a_center, tasklet, "_c", {center});
    auto& m_north = builder.add_computational_memlet(block, a_north, tasklet, "_n", {north});
    auto& m_south = builder.add_computational_memlet(block, a_south, tasklet, "_s", {south});
    auto& m_west = builder.add_computational_memlet(block, a_west, tasklet, "_w", {west});
    auto& m_east = builder.add_computational_memlet(block, a_east, tasklet, "_e", {east});
    auto& m_out = builder.add_computational_memlet(block, tasklet, "_out", b_out, {center});

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    // All 5 input accesses to A should delinearize to 2D with the same layout
    for (auto* memlet : {&m_center, &m_north, &m_south, &m_west, &m_east}) {
        auto result = analysis.access(*memlet);
        ASSERT_NE(result, nullptr);

        ASSERT_EQ(result->min_subset.size(), 2);
        const auto& layout = result->layout;
        ASSERT_EQ(layout.shape().size(), 2);
        EXPECT_TRUE(symbolic::eq(layout.shape().at(0), symbolic::symbol("__unbounded__")));
        EXPECT_TRUE(symbolic::eq(layout.shape().at(1), M));

        ASSERT_EQ(layout.strides().size(), 2);
        EXPECT_TRUE(symbolic::eq(layout.strides().at(0), M));
        EXPECT_TRUE(symbolic::eq(layout.strides().at(1), symbolic::one()));
    }

    // Check specific delinearized indices
    auto r_center = analysis.access(m_center);
    EXPECT_TRUE(symbolic::eq(r_center->min_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(r_center->min_subset.at(1), j));

    auto r_north = analysis.access(m_north);
    EXPECT_TRUE(symbolic::eq(r_north->min_subset.at(0), symbolic::sub(i, symbolic::one())));
    EXPECT_TRUE(symbolic::eq(r_north->min_subset.at(1), j));

    auto r_south = analysis.access(m_south);
    EXPECT_TRUE(symbolic::eq(r_south->min_subset.at(0), symbolic::add(i, symbolic::one())));
    EXPECT_TRUE(symbolic::eq(r_south->min_subset.at(1), j));

    auto r_west = analysis.access(m_west);
    EXPECT_TRUE(symbolic::eq(r_west->min_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(r_west->min_subset.at(1), symbolic::sub(j, symbolic::one())));

    auto r_east = analysis.access(m_east);
    EXPECT_TRUE(symbolic::eq(r_east->min_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(r_east->min_subset.at(1), symbolic::add(j, symbolic::one())));

    // Output memlet to B should also delinearize
    auto r_out = analysis.access(m_out);
    ASSERT_NE(r_out, nullptr);
    ASSERT_EQ(r_out->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(r_out->min_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(r_out->min_subset.at(1), j));

    // Check tile at inner loop for A: min/max across all 5 stencil points
    // i indices: {i-1, i, i+1}, j indices: {j-1, j, j+1}
    // simplify collapses: min(i, i-1, i+1) → i-1, max(i, i-1, i+1) → i+1
    auto* tile_j_A = analysis.tile(inner_loop, "A");
    ASSERT_NE(tile_j_A, nullptr);

    auto i_minus_1 = symbolic::sub(i, symbolic::one());
    auto i_plus_1 = symbolic::add(i, symbolic::one());
    auto M_minus_1 = symbolic::sub(M, symbolic::one());
    auto M_minus_2 = symbolic::sub(M, symbolic::integer(2));

    ASSERT_EQ(tile_j_A->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j_A->min_subset.at(0), i_minus_1));
    EXPECT_TRUE(symbolic::eq(tile_j_A->min_subset.at(1), symbolic::zero()));

    ASSERT_EQ(tile_j_A->max_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j_A->max_subset.at(0), i_plus_1));
    // max(M-1, M-2, M-3) simplified → M-1
    EXPECT_TRUE(symbolic::eq(tile_j_A->max_subset.at(1), M_minus_1));

    // tile_j_A extents: [(i+1)-(i-1)+1 = 3, (M-1)-0+1 = M]
    auto tile_j_A_ext = tile_j_A->extents();
    ASSERT_EQ(tile_j_A_ext.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j_A_ext.at(0), symbolic::integer(3)));
    EXPECT_TRUE(symbolic::eq(tile_j_A_ext.at(1), M));

    // contiguous_range: first = M*(i-1), last = M*(i+1) + (M-1)
    auto [tile_j_A_first, tile_j_A_last] = tile_j_A->contiguous_range();
    // first = M*(i-1) = Mi - M
    EXPECT_TRUE(symbolic::eq(tile_j_A_first, symbolic::sub(symbolic::mul(M, i), M)));
    // last = M*(i+1) + (M-1) = Mi + 2M - 1
    EXPECT_TRUE(
        symbolic::eq(
            tile_j_A_last,
            symbolic::add(symbolic::mul(M, i), symbolic::sub(symbolic::mul(symbolic::integer(2), M), symbolic::one()))
        )
    );

    // Check tile at inner loop for B
    auto* tile_j_B = analysis.tile(inner_loop, "B");
    ASSERT_NE(tile_j_B, nullptr);

    ASSERT_EQ(tile_j_B->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j_B->min_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(tile_j_B->min_subset.at(1), symbolic::integer(1)));

    ASSERT_EQ(tile_j_B->max_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j_B->max_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(tile_j_B->max_subset.at(1), M_minus_2));

    // tile_j_B extents: [1, M-2], range: [M*i + 1, M*i + M-2]
    auto tile_j_B_ext = tile_j_B->extents();
    ASSERT_EQ(tile_j_B_ext.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j_B_ext.at(0), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(tile_j_B_ext.at(1), symbolic::sub(M, symbolic::integer(2))));

    auto [tile_j_B_first, tile_j_B_last] = tile_j_B->contiguous_range();
    EXPECT_TRUE(symbolic::eq(tile_j_B_first, symbolic::add(symbolic::mul(M, i), symbolic::one())));
    EXPECT_TRUE(symbolic::eq(tile_j_B_last, symbolic::add(symbolic::mul(M, i), symbolic::sub(M, symbolic::integer(2)))));

    // Check tile at outer loop for A
    auto* tile_i_A = analysis.tile(outer_loop, "A");
    ASSERT_NE(tile_i_A, nullptr);

    auto N_minus_1 = symbolic::sub(N, symbolic::one());
    auto N_minus_2 = symbolic::sub(N, symbolic::integer(2));

    ASSERT_EQ(tile_i_A->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i_A->min_subset.at(0), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_i_A->min_subset.at(1), symbolic::zero()));

    ASSERT_EQ(tile_i_A->max_subset.size(), 2);
    // max(N-1, N-3, N-2) simplified → N-1
    EXPECT_TRUE(symbolic::eq(tile_i_A->max_subset.at(0), N_minus_1));
    // max(M-1, M-2, M-3) simplified → M-1
    EXPECT_TRUE(symbolic::eq(tile_i_A->max_subset.at(1), M_minus_1));

    // tile_i_A extents: [(N-1)-0+1 = N, (M-1)-0+1 = M]
    auto tile_i_A_ext = tile_i_A->extents();
    ASSERT_EQ(tile_i_A_ext.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i_A_ext.at(0), N));
    EXPECT_TRUE(symbolic::eq(tile_i_A_ext.at(1), M));

    // contiguous_range: first = 0, last = M*(N-1) + (M-1)
    auto [tile_i_A_first, tile_i_A_last] = tile_i_A->contiguous_range();
    EXPECT_TRUE(symbolic::eq(tile_i_A_first, symbolic::zero()));
    // last = M*(N-1) + (M-1) = MN - 1
    EXPECT_TRUE(symbolic::eq(tile_i_A_last, symbolic::sub(symbolic::mul(M, N), symbolic::one())));

    // Check tile at outer loop for B
    auto* tile_i_B = analysis.tile(outer_loop, "B");
    ASSERT_NE(tile_i_B, nullptr);

    ASSERT_EQ(tile_i_B->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i_B->min_subset.at(0), symbolic::integer(1)));
    EXPECT_TRUE(symbolic::eq(tile_i_B->min_subset.at(1), symbolic::integer(1)));

    ASSERT_EQ(tile_i_B->max_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i_B->max_subset.at(0), N_minus_2));
    EXPECT_TRUE(symbolic::eq(tile_i_B->max_subset.at(1), M_minus_2));

    // tile_i_B extents: [N-2, M-2], range: [M+1, M*(N-2) + M-2]
    auto tile_i_B_ext = tile_i_B->extents();
    ASSERT_EQ(tile_i_B_ext.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i_B_ext.at(0), symbolic::sub(N, symbolic::integer(2))));
    EXPECT_TRUE(symbolic::eq(tile_i_B_ext.at(1), symbolic::sub(M, symbolic::integer(2))));

    auto [tile_i_B_first, tile_i_B_last] = tile_i_B->contiguous_range();
    EXPECT_TRUE(symbolic::eq(tile_i_B_first, symbolic::add(M, symbolic::one())));
    // last = M*(N-2) + (M-2) = MN - M - 2
    EXPECT_TRUE(symbolic::eq(tile_i_B_last, symbolic::sub(symbolic::sub(symbolic::mul(M, N), M), symbolic::integer(2))));
}

TEST(MemoryLayoutAnalysisTest, Linearized_2D_TriangularLoop) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("N", index_type, true);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("A", pointer_type, true);

    auto N = symbolic::symbol("N");
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");

    // for i in [0, N)
    auto& outer_loop =
        builder.add_for(root, i, symbolic::Lt(i, N), symbolic::integer(0), symbolic::add(i, symbolic::one()));
    // for j in [0, i)  — triangular: inner bound depends on outer indvar
    auto& inner_loop =
        builder
            .add_for(outer_loop.root(), j, symbolic::Lt(j, i), symbolic::integer(0), symbolic::add(j, symbolic::one()));

    // A[i*N + j]
    auto& block = builder.add_block(inner_loop.root());
    auto& access_in = builder.add_access(block, "A");
    auto& access_out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    auto linearized = symbolic::add(symbolic::mul(i, N), j);
    auto& memlet_in = builder.add_computational_memlet(block, access_in, tasklet, "_in", {linearized});
    auto& memlet_out = builder.add_computational_memlet(block, tasklet, "_out", access_out, {linearized});

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    // Check access in body: delinearizes to [i, j] with stride N
    auto result_in = analysis.access(memlet_in);
    ASSERT_NE(result_in, nullptr);

    ASSERT_EQ(result_in->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(result_in->min_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(result_in->min_subset.at(1), j));

    const auto& layout_in = result_in->layout;
    ASSERT_EQ(layout_in.shape().size(), 2);
    EXPECT_TRUE(symbolic::eq(layout_in.shape().at(0), symbolic::symbol("__unbounded__")));
    EXPECT_TRUE(symbolic::eq(layout_in.shape().at(1), N));

    ASSERT_EQ(layout_in.strides().size(), 2);
    EXPECT_TRUE(symbolic::eq(layout_in.strides().at(0), N));
    EXPECT_TRUE(symbolic::eq(layout_in.strides().at(1), symbolic::one()));

    // Check tile at inner loop (j): j ranges [0, i-1], i is constant
    auto* tile_j = analysis.tile(inner_loop, "A");
    ASSERT_NE(tile_j, nullptr);

    ASSERT_EQ(tile_j->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j->min_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(tile_j->min_subset.at(1), symbolic::zero()));

    ASSERT_EQ(tile_j->max_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j->max_subset.at(0), i));
    // j's upper bound is i-1 (from j < i)
    EXPECT_TRUE(symbolic::eq(tile_j->max_subset.at(1), symbolic::sub(i, symbolic::one())));

    // tile_j extents: [1, i], range: [N*i, N*i + i-1]
    auto tile_j_ext = tile_j->extents();
    ASSERT_EQ(tile_j_ext.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j_ext.at(0), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(tile_j_ext.at(1), i));

    auto [tile_j_first, tile_j_last] = tile_j->contiguous_range();
    EXPECT_TRUE(symbolic::eq(tile_j_first, symbolic::mul(N, i)));
    EXPECT_TRUE(symbolic::eq(tile_j_last, symbolic::add(symbolic::mul(N, i), symbolic::sub(i, symbolic::one()))));

    // Check tile at outer loop (i): i ranges [0, N-1]
    // Inner tile min=[i, 0], max=[i, i-1]
    // After bounding over i: min=[0, 0], max=[N-1, N-2]
    auto* tile_i = analysis.tile(outer_loop, "A");
    ASSERT_NE(tile_i, nullptr);

    ASSERT_EQ(tile_i->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i->min_subset.at(0), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_i->min_subset.at(1), symbolic::zero()));

    ASSERT_EQ(tile_i->max_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i->max_subset.at(0), symbolic::sub(N, symbolic::one())));
    EXPECT_TRUE(symbolic::eq(tile_i->max_subset.at(1), symbolic::sub(N, symbolic::integer(2))));

    // tile_i extents: [N, N-1], range: [0, N*(N-1) + N-2]
    auto tile_i_ext = tile_i->extents();
    ASSERT_EQ(tile_i_ext.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i_ext.at(0), N));
    EXPECT_TRUE(symbolic::eq(tile_i_ext.at(1), symbolic::sub(N, symbolic::one())));

    auto [tile_i_first, tile_i_last] = tile_i->contiguous_range();
    EXPECT_TRUE(symbolic::eq(tile_i_first, symbolic::zero()));
    // last = N*(N-1) + (N-2) = N² - 2
    EXPECT_TRUE(symbolic::eq(tile_i_last, symbolic::sub(symbolic::mul(N, N), symbolic::integer(2))));
}

TEST(MemoryLayoutAnalysisTest, Linearized_2D_TiledLoop) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("N", index_type, true);
    builder.add_container("M", index_type, true);
    builder.add_container("i_tile", index_type);
    builder.add_container("j_tile", index_type);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("A", pointer_type, true);

    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    auto i_tile = symbolic::symbol("i_tile");
    auto j_tile = symbolic::symbol("j_tile");
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto tile_size = symbolic::integer(32);

    // for i_tile in [0, N) step 32
    auto& i_tile_loop =
        builder.add_for(root, i_tile, symbolic::Lt(i_tile, N), symbolic::integer(0), symbolic::add(i_tile, tile_size));

    // for j_tile in [0, M) step 32
    auto& j_tile_loop = builder.add_for(
        i_tile_loop.root(), j_tile, symbolic::Lt(j_tile, M), symbolic::integer(0), symbolic::add(j_tile, tile_size)
    );

    // for i in [i_tile, min(i_tile+32, N)):  cond = i < i_tile+32 && i < N
    auto& i_loop = builder.add_for(
        j_tile_loop.root(),
        i,
        symbolic::And(symbolic::Lt(i, symbolic::add(i_tile, tile_size)), symbolic::Lt(i, N)),
        i_tile,
        symbolic::add(i, symbolic::one())
    );

    // for j in [j_tile, min(j_tile+32, M)):  cond = j < j_tile+32 && j < M
    auto& j_loop = builder.add_for(
        i_loop.root(),
        j,
        symbolic::And(symbolic::Lt(j, symbolic::add(j_tile, tile_size)), symbolic::Lt(j, M)),
        j_tile,
        symbolic::add(j, symbolic::one())
    );

    // A[i*M + j]
    auto& block = builder.add_block(j_loop.root());
    auto& access_in = builder.add_access(block, "A");
    auto& access_out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    auto linearized = symbolic::add(symbolic::mul(i, M), j);
    auto& memlet_in = builder.add_computational_memlet(block, access_in, tasklet, "_in", {linearized});
    auto& memlet_out = builder.add_computational_memlet(block, tasklet, "_out", access_out, {linearized});

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    // Check access in body: delinearizes to [i, j] with stride M
    auto result_in = analysis.access(memlet_in);
    ASSERT_NE(result_in, nullptr);

    ASSERT_EQ(result_in->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(result_in->min_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(result_in->min_subset.at(1), j));

    const auto& layout_in = result_in->layout;
    ASSERT_EQ(layout_in.shape().size(), 2);
    EXPECT_TRUE(symbolic::eq(layout_in.shape().at(0), symbolic::symbol("__unbounded__")));
    EXPECT_TRUE(symbolic::eq(layout_in.shape().at(1), M));

    ASSERT_EQ(layout_in.strides().size(), 2);
    EXPECT_TRUE(symbolic::eq(layout_in.strides().at(0), M));
    EXPECT_TRUE(symbolic::eq(layout_in.strides().at(1), symbolic::one()));

    // Check tile at j_loop (innermost): j varies, i is constant
    // j ranges [j_tile, min(j_tile+32, M)-1]
    // tight upper bound for j: min(j_tile+31, M-1)
    auto* tile_j = analysis.tile(j_loop, "A");
    ASSERT_NE(tile_j, nullptr);

    ASSERT_EQ(tile_j->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j->min_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(tile_j->min_subset.at(1), j_tile));

    ASSERT_EQ(tile_j->max_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j->max_subset.at(0), i));
    // j's tight upper bound: min(j_tile+31, M-1)
    EXPECT_TRUE(
        symbolic::
            eq(tile_j->max_subset.at(1),
               symbolic::
                   min(symbolic::sub(symbolic::add(j_tile, tile_size), symbolic::one()),
                       symbolic::sub(M, symbolic::one())))
    );

    // tile_j extents and contiguous range
    auto min_j_upper =
        symbolic::min(symbolic::sub(symbolic::add(j_tile, tile_size), symbolic::one()), symbolic::sub(M, symbolic::one()));

    auto tile_j_ext = tile_j->extents();
    ASSERT_EQ(tile_j_ext.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j_ext.at(0), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(tile_j_ext.at(1), symbolic::add(symbolic::sub(min_j_upper, j_tile), symbolic::one())));

    // extents_approx: overapproximate picks j_tile+31 from min(j_tile+31, M-1)
    // (largest constant offset), so approx extent = j_tile+31 - j_tile + 1 = 32
    auto tile_j_ext_approx = tile_j->extents_approx();
    ASSERT_EQ(tile_j_ext_approx.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j_ext_approx.at(0), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(tile_j_ext_approx.at(1), tile_size));

    auto [tile_j_first, tile_j_last] = tile_j->contiguous_range();
    EXPECT_TRUE(symbolic::eq(tile_j_first, symbolic::add(symbolic::mul(M, i), j_tile)));
    EXPECT_TRUE(symbolic::eq(tile_j_last, symbolic::add(symbolic::mul(M, i), min_j_upper)));

    // Check tile at i_loop: i varies [i_tile, min(i_tile+32, N)-1], j resolved from inner tile
    auto* tile_i = analysis.tile(i_loop, "A");
    ASSERT_NE(tile_i, nullptr);

    ASSERT_EQ(tile_i->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i->min_subset.at(0), i_tile));
    EXPECT_TRUE(symbolic::eq(tile_i->min_subset.at(1), j_tile));

    ASSERT_EQ(tile_i->max_subset.size(), 2);
    // i's tight upper bound: min(i_tile+31, N-1)
    EXPECT_TRUE(
        symbolic::
            eq(tile_i->max_subset.at(0),
               symbolic::
                   min(symbolic::sub(symbolic::add(i_tile, tile_size), symbolic::one()),
                       symbolic::sub(N, symbolic::one())))
    );
    EXPECT_TRUE(
        symbolic::
            eq(tile_i->max_subset.at(1),
               symbolic::
                   min(symbolic::sub(symbolic::add(j_tile, tile_size), symbolic::one()),
                       symbolic::sub(M, symbolic::one())))
    );

    // tile_i extents and contiguous range
    auto min_i_upper =
        symbolic::min(symbolic::sub(symbolic::add(i_tile, tile_size), symbolic::one()), symbolic::sub(N, symbolic::one()));

    auto tile_i_ext = tile_i->extents();
    ASSERT_EQ(tile_i_ext.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i_ext.at(0), symbolic::add(symbolic::sub(min_i_upper, i_tile), symbolic::one())));
    EXPECT_TRUE(symbolic::eq(tile_i_ext.at(1), symbolic::add(symbolic::sub(min_j_upper, j_tile), symbolic::one())));

    // extents_approx: overapproximate picks i_tile+31 and j_tile+31 → [32, 32]
    auto tile_i_ext_approx = tile_i->extents_approx();
    ASSERT_EQ(tile_i_ext_approx.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i_ext_approx.at(0), tile_size));
    EXPECT_TRUE(symbolic::eq(tile_i_ext_approx.at(1), tile_size));

    auto [tile_i_first, tile_i_last] = tile_i->contiguous_range();
    EXPECT_TRUE(symbolic::eq(tile_i_first, symbolic::add(symbolic::mul(M, i_tile), j_tile)));
    EXPECT_TRUE(symbolic::eq(tile_i_last, symbolic::add(symbolic::mul(M, min_i_upper), min_j_upper)));

    // Check tile at j_tile_loop: j_tile varies [0, M) step 32
    auto* tile_jt = analysis.tile(j_tile_loop, "A");
    ASSERT_NE(tile_jt, nullptr);

    ASSERT_EQ(tile_jt->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_jt->min_subset.at(0), i_tile));
    EXPECT_TRUE(symbolic::eq(tile_jt->min_subset.at(1), symbolic::zero()));

    // Check tile at i_tile_loop (outermost): everything resolved
    auto* tile_it = analysis.tile(i_tile_loop, "A");
    ASSERT_NE(tile_it, nullptr);

    ASSERT_EQ(tile_it->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_it->min_subset.at(0), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_it->min_subset.at(1), symbolic::zero()));
}

TEST(MemoryLayoutAnalysisTest, Linearized_2D_TiledLoop_ColMajor) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("N", index_type, true);
    builder.add_container("M", index_type, true);
    builder.add_container("i_tile", index_type);
    builder.add_container("j_tile", index_type);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("A", pointer_type, true);

    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    auto i_tile = symbolic::symbol("i_tile");
    auto j_tile = symbolic::symbol("j_tile");
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto tile_size = symbolic::integer(32);

    // for i_tile in [0, N) step 32
    auto& i_tile_loop =
        builder.add_for(root, i_tile, symbolic::Lt(i_tile, N), symbolic::integer(0), symbolic::add(i_tile, tile_size));

    // for j_tile in [0, M) step 32
    auto& j_tile_loop = builder.add_for(
        i_tile_loop.root(), j_tile, symbolic::Lt(j_tile, M), symbolic::integer(0), symbolic::add(j_tile, tile_size)
    );

    // for i in [i_tile, min(i_tile+32, N))
    auto& i_loop = builder.add_for(
        j_tile_loop.root(),
        i,
        symbolic::And(symbolic::Lt(i, symbolic::add(i_tile, tile_size)), symbolic::Lt(i, N)),
        i_tile,
        symbolic::add(i, symbolic::one())
    );

    // for j in [j_tile, min(j_tile+32, M))
    auto& j_loop = builder.add_for(
        i_loop.root(),
        j,
        symbolic::And(symbolic::Lt(j, symbolic::add(j_tile, tile_size)), symbolic::Lt(j, M)),
        j_tile,
        symbolic::add(j, symbolic::one())
    );

    // A[j*N + i]  (column-major)
    auto& block = builder.add_block(j_loop.root());
    auto& access_in = builder.add_access(block, "A");
    auto& access_out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    auto linearized = symbolic::add(symbolic::mul(j, N), i);
    auto& memlet_in = builder.add_computational_memlet(block, access_in, tasklet, "_in", {linearized});
    auto& memlet_out = builder.add_computational_memlet(block, tasklet, "_out", access_out, {linearized});

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    // Check access in body: delinearizes to [j, i] with strides [N, 1]
    auto result_in = analysis.access(memlet_in);
    ASSERT_NE(result_in, nullptr);

    ASSERT_EQ(result_in->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(result_in->min_subset.at(0), j));
    EXPECT_TRUE(symbolic::eq(result_in->min_subset.at(1), i));

    const auto& layout_in = result_in->layout;
    ASSERT_EQ(layout_in.shape().size(), 2);
    EXPECT_TRUE(symbolic::eq(layout_in.shape().at(0), symbolic::symbol("__unbounded__")));
    EXPECT_TRUE(symbolic::eq(layout_in.shape().at(1), N));

    ASSERT_EQ(layout_in.strides().size(), 2);
    EXPECT_TRUE(symbolic::eq(layout_in.strides().at(0), N));
    EXPECT_TRUE(symbolic::eq(layout_in.strides().at(1), symbolic::one()));

    // Check tile at j_loop (innermost): j varies, i is constant
    // Delinearized subset dim0=j, dim1=i
    // j ranges [j_tile, min(j_tile+31, M-1)], i is constant
    auto* tile_j = analysis.tile(j_loop, "A");
    ASSERT_NE(tile_j, nullptr);

    auto min_j_upper =
        symbolic::min(symbolic::sub(symbolic::add(j_tile, tile_size), symbolic::one()), symbolic::sub(M, symbolic::one()));

    ASSERT_EQ(tile_j->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j->min_subset.at(0), j_tile));
    EXPECT_TRUE(symbolic::eq(tile_j->min_subset.at(1), i));

    ASSERT_EQ(tile_j->max_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j->max_subset.at(0), min_j_upper));
    EXPECT_TRUE(symbolic::eq(tile_j->max_subset.at(1), i));

    // tile_j extents: [min(j_tile+31,M-1)-j_tile+1, 1]
    auto tile_j_ext = tile_j->extents();
    ASSERT_EQ(tile_j_ext.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j_ext.at(0), symbolic::add(symbolic::sub(min_j_upper, j_tile), symbolic::one())));
    EXPECT_TRUE(symbolic::eq(tile_j_ext.at(1), symbolic::one()));

    // extents_approx: distribute -j_tile into min → min(32, M-j_tile) → pick 32
    auto tile_j_ext_approx = tile_j->extents_approx();
    ASSERT_EQ(tile_j_ext_approx.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_j_ext_approx.at(0), tile_size));
    EXPECT_TRUE(symbolic::eq(tile_j_ext_approx.at(1), symbolic::one()));

    // contiguous_range: first = N*j_tile + i, last = N*min_j_upper + i
    auto [tile_j_first, tile_j_last] = tile_j->contiguous_range();
    EXPECT_TRUE(symbolic::eq(tile_j_first, symbolic::add(symbolic::mul(N, j_tile), i)));
    EXPECT_TRUE(symbolic::eq(tile_j_last, symbolic::add(symbolic::mul(N, min_j_upper), i)));

    // Check tile at i_loop: i varies [i_tile, min(i_tile+31, N-1)]
    auto* tile_i = analysis.tile(i_loop, "A");
    ASSERT_NE(tile_i, nullptr);

    auto min_i_upper =
        symbolic::min(symbolic::sub(symbolic::add(i_tile, tile_size), symbolic::one()), symbolic::sub(N, symbolic::one()));

    ASSERT_EQ(tile_i->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i->min_subset.at(0), j_tile));
    EXPECT_TRUE(symbolic::eq(tile_i->min_subset.at(1), i_tile));

    ASSERT_EQ(tile_i->max_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i->max_subset.at(0), min_j_upper));
    EXPECT_TRUE(symbolic::eq(tile_i->max_subset.at(1), min_i_upper));

    // tile_i extents
    auto tile_i_ext = tile_i->extents();
    ASSERT_EQ(tile_i_ext.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i_ext.at(0), symbolic::add(symbolic::sub(min_j_upper, j_tile), symbolic::one())));
    EXPECT_TRUE(symbolic::eq(tile_i_ext.at(1), symbolic::add(symbolic::sub(min_i_upper, i_tile), symbolic::one())));

    // extents_approx: [32, 32]
    auto tile_i_ext_approx = tile_i->extents_approx();
    ASSERT_EQ(tile_i_ext_approx.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_i_ext_approx.at(0), tile_size));
    EXPECT_TRUE(symbolic::eq(tile_i_ext_approx.at(1), tile_size));

    // contiguous_range: first = N*j_tile + i_tile, last = N*min_j_upper + min_i_upper
    auto [tile_i_first, tile_i_last] = tile_i->contiguous_range();
    EXPECT_TRUE(symbolic::eq(tile_i_first, symbolic::add(symbolic::mul(N, j_tile), i_tile)));
    EXPECT_TRUE(symbolic::eq(tile_i_last, symbolic::add(symbolic::mul(N, min_j_upper), min_i_upper)));

    // Check tile at j_tile_loop
    auto* tile_jt = analysis.tile(j_tile_loop, "A");
    ASSERT_NE(tile_jt, nullptr);

    ASSERT_EQ(tile_jt->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_jt->min_subset.at(0), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_jt->min_subset.at(1), i_tile));

    // Check tile at i_tile_loop (outermost)
    auto* tile_it = analysis.tile(i_tile_loop, "A");
    ASSERT_NE(tile_it, nullptr);

    ASSERT_EQ(tile_it->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(tile_it->min_subset.at(0), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_it->min_subset.at(1), symbolic::zero()));
}

TEST(MemoryLayoutAnalysisTest, Halo_1D) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("A", pointer_type, true);

    auto i = symbolic::symbol("i");
    auto& outer = builder.add_map(
        root,
        i,
        symbolic::Lt(i, symbolic::integer(10)),
        symbolic::zero(),
        symbolic::add(i, symbolic::one()),
        ScheduleType_Sequential::create()
    );

    auto& ife = builder.add_if_else(outer.root());
    auto cond_in = symbolic::And(symbolic::Ge(i, symbolic::integer(1)), symbolic::Le(i, symbolic::integer(8)));
    auto& taken = builder.add_case(ife, cond_in);

    {
        auto& block = builder.add_block(taken);
        auto& a_in = builder.add_access(block, "A");
        auto& a_out = builder.add_access(block, "A");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, a_in, tasklet, "_in", {i});
        builder.add_computational_memlet(block, tasklet, "_out", a_out, {i});
    }

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    auto* tile = analysis.tile(outer, "A");
    ASSERT_NE(tile, nullptr);
    auto ext = tile->extents();
    ASSERT_EQ(ext.size(), 1u);
    EXPECT_TRUE(symbolic::eq(ext[0], symbolic::integer(8)));
}

TEST(MemoryLayoutAnalysisTest, Halo_2D) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("A", pointer_type, true);

    auto i = symbolic::symbol("i");
    auto& outer = builder.add_map(
        root,
        i,
        symbolic::Lt(i, symbolic::integer(10)),
        symbolic::zero(),
        symbolic::add(i, symbolic::one()),
        ScheduleType_Sequential::create()
    );

    auto j = symbolic::symbol("j");
    auto& inner = builder.add_map(
        outer.root(),
        j,
        symbolic::Lt(j, symbolic::integer(20)),
        symbolic::zero(),
        symbolic::add(j, symbolic::one()),
        ScheduleType_Sequential::create()
    );

    auto& ife = builder.add_if_else(inner.root());
    auto cond_in = symbolic::And(symbolic::Ge(i, symbolic::integer(1)), symbolic::Le(i, symbolic::integer(8)));
    cond_in = symbolic::And(cond_in, symbolic::Ge(j, symbolic::integer(11)));
    cond_in = symbolic::And(cond_in, symbolic::Le(j, symbolic::integer(18)));
    auto& taken = builder.add_case(ife, cond_in);

    {
        auto& block = builder.add_block(taken);
        auto& a_in = builder.add_access(block, "A");
        auto& a_out = builder.add_access(block, "A");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(
            block, a_in, tasklet, "_in", {symbolic::add(symbolic::mul(i, symbolic::integer(20)), j)}
        );
        builder.add_computational_memlet(
            block, tasklet, "_out", a_out, {symbolic::add(symbolic::mul(i, symbolic::integer(20)), j)}
        );
    }

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    auto* tile = analysis.tile(outer, "A");
    ASSERT_NE(tile, nullptr);
    auto ext = tile->extents();
    ASSERT_EQ(ext.size(), 2u);
    EXPECT_TRUE(symbolic::eq(ext[0], symbolic::integer(8)));
    EXPECT_TRUE(symbolic::eq(ext[1], symbolic::integer(8)));
}

TEST(MemoryLayoutAnalysisTest, Halo_2D_Circle) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("A", pointer_type, true);

    auto i = symbolic::symbol("i");
    auto& outer = builder.add_map(
        root,
        i,
        symbolic::Lt(i, symbolic::integer(10)),
        symbolic::zero(),
        symbolic::add(i, symbolic::one()),
        ScheduleType_Sequential::create()
    );

    auto j = symbolic::symbol("j");
    auto& inner = builder.add_map(
        outer.root(),
        j,
        symbolic::Lt(j, symbolic::integer(20)),
        symbolic::zero(),
        symbolic::add(j, symbolic::one()),
        ScheduleType_Sequential::create()
    );

    // Coupled diagonal-band guard: start <= i + j <= end with start=5, end=15.
    // Iteration domain becomes a band in the (i, j) plane:
    //   {(i, j) : 0 <= i <= 9, 0 <= j <= 19, 5 <= i+j <= 15}.
    // Per-axis bounding box of the band:
    //   i ranges over [0, 9]  (at i=0 the band gives j in [5,15] which is non-empty;
    //                          at i=9 the band gives j in [0, 6])
    //   j ranges over [0, 15] (at j=0 the band gives i in [5, 9]; at j=15 the
    //                          band gives i in [0, 0]; j>15 forces i<0)
    auto sum = symbolic::add(i, j);
    auto cond_in = symbolic::And(symbolic::Ge(sum, symbolic::integer(5)), symbolic::Le(sum, symbolic::integer(15)));
    auto& ife = builder.add_if_else(inner.root());
    auto& taken = builder.add_case(ife, cond_in);

    {
        auto& block = builder.add_block(taken);
        auto& a_in = builder.add_access(block, "A");
        auto& a_out = builder.add_access(block, "A");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(
            block, a_in, tasklet, "_in", {symbolic::add(symbolic::mul(i, symbolic::integer(20)), j)}
        );
        builder.add_computational_memlet(
            block, tasklet, "_out", a_out, {symbolic::add(symbolic::mul(i, symbolic::integer(20)), j)}
        );
    }

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    auto* tile = analysis.tile(outer, "A");
    ASSERT_NE(tile, nullptr);
    auto ext = tile->extents();
    ASSERT_EQ(ext.size(), 2u);
    // Per-axis bounding box of the diagonal band {(i,j) : 5 <= i+j <= 15}
    // intersected with the rectangular iteration domain [0,9] x [0,19].
    EXPECT_TRUE(symbolic::eq(ext[0], symbolic::integer(10)));
    EXPECT_TRUE(symbolic::eq(ext[1], symbolic::integer(16)));
}

// Skewed band guard with negative-coefficient projection: |j - i| <= 3.
// Iteration domain {(i,j) : 0 <= i <= 9, 0 <= j <= 19, -3 <= j - i <= 3}.
// Per-axis bounding box:
//   i in [0, 9]  — band is wider than the i-range at every j, so unchanged.
//   j in [0, 12] — at i=9 the band gives j in [6, 12]; j > 12 forces i > 9.
// This exercises the negation path in BoundAnalysis: the constraint
// `j - i - 3 <= 0` has coefficient +1 on j (direct upper-bound projection)
// but coefficient -1 on i (negation required for lower-bound projection).
TEST(MemoryLayoutAnalysisTest, Halo_2D_Skewed_NegativeCoeff) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("A", pointer_type, true);

    auto i = symbolic::symbol("i");
    auto& outer = builder.add_map(
        root,
        i,
        symbolic::Lt(i, symbolic::integer(10)),
        symbolic::zero(),
        symbolic::add(i, symbolic::one()),
        ScheduleType_Sequential::create()
    );

    auto j = symbolic::symbol("j");
    auto& inner = builder.add_map(
        outer.root(),
        j,
        symbolic::Lt(j, symbolic::integer(20)),
        symbolic::zero(),
        symbolic::add(j, symbolic::one()),
        ScheduleType_Sequential::create()
    );

    auto diff = symbolic::sub(j, i);
    auto cond_in = symbolic::And(symbolic::Ge(diff, symbolic::integer(-3)), symbolic::Le(diff, symbolic::integer(3)));
    auto& ife = builder.add_if_else(inner.root());
    auto& taken = builder.add_case(ife, cond_in);

    {
        auto& block = builder.add_block(taken);
        auto& a_in = builder.add_access(block, "A");
        auto& a_out = builder.add_access(block, "A");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(
            block, a_in, tasklet, "_in", {symbolic::add(symbolic::mul(i, symbolic::integer(20)), j)}
        );
        builder.add_computational_memlet(
            block, tasklet, "_out", a_out, {symbolic::add(symbolic::mul(i, symbolic::integer(20)), j)}
        );
    }

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    auto* tile = analysis.tile(outer, "A");
    ASSERT_NE(tile, nullptr);
    auto ext = tile->extents();
    ASSERT_EQ(ext.size(), 2u);
    EXPECT_TRUE(symbolic::eq(ext[0], symbolic::integer(10)));
    EXPECT_TRUE(symbolic::eq(ext[1], symbolic::integer(13)));
}

// Same shape as Halo_2D_Circle but using strict inequalities `i+j < 16` and
// `i+j > 4` instead of `i+j <= 15` and `i+j >= 5`. AssumptionsAnalysis
// normalizes strict integer inequalities by adjusting the constant by 1, so
// the registered constraints — and thus the resolved extents — match the
// non-strict case exactly: [10, 16].
TEST(MemoryLayoutAnalysisTest, Halo_2D_StrictInequality) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("A", pointer_type, true);

    auto i = symbolic::symbol("i");
    auto& outer = builder.add_map(
        root,
        i,
        symbolic::Lt(i, symbolic::integer(10)),
        symbolic::zero(),
        symbolic::add(i, symbolic::one()),
        ScheduleType_Sequential::create()
    );

    auto j = symbolic::symbol("j");
    auto& inner = builder.add_map(
        outer.root(),
        j,
        symbolic::Lt(j, symbolic::integer(20)),
        symbolic::zero(),
        symbolic::add(j, symbolic::one()),
        ScheduleType_Sequential::create()
    );

    auto sum = symbolic::add(i, j);
    auto cond_in = symbolic::And(symbolic::Gt(sum, symbolic::integer(4)), symbolic::Lt(sum, symbolic::integer(16)));
    auto& ife = builder.add_if_else(inner.root());
    auto& taken = builder.add_case(ife, cond_in);

    {
        auto& block = builder.add_block(taken);
        auto& a_in = builder.add_access(block, "A");
        auto& a_out = builder.add_access(block, "A");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(
            block, a_in, tasklet, "_in", {symbolic::add(symbolic::mul(i, symbolic::integer(20)), j)}
        );
        builder.add_computational_memlet(
            block, tasklet, "_out", a_out, {symbolic::add(symbolic::mul(i, symbolic::integer(20)), j)}
        );
    }

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    auto* tile = analysis.tile(outer, "A");
    ASSERT_NE(tile, nullptr);
    auto ext = tile->extents();
    ASSERT_EQ(ext.size(), 2u);
    EXPECT_TRUE(symbolic::eq(ext[0], symbolic::integer(10)));
    EXPECT_TRUE(symbolic::eq(ext[1], symbolic::integer(16)));
}

// Three-indvar coupled constraint i + j + k <= 12 over i,j,k in [0, 5].
// Iteration domain: {(i,j,k) : 0 <= i,j,k <= 5, i+j+k <= 12}.
// Per-axis bounding box:
//   i in [0, 5]: at i=5 the constraint gives j+k <= 7, which is satisfiable
//                in [0,5]^2; at i=0 trivially satisfiable.
//   j in [0, 5]: by symmetry, [0, 5].
//   k in [0, 5]: by symmetry, [0, 5].
// The constraint upper of 12 = 5+5+2, so no axis is tightened below 5.
// However the projection still has to *succeed* — when bounding `k`, the
// residue `12 - i - j` must be evaluated by BoundAnalysis, which involves
// projecting the per-symbol bounds of `i` and `j` (both opaque indvars in
// the case scope) onto an interval. Asserts the test exercises 3-symbol
// residue projection without regressing on the bounding box.
TEST(MemoryLayoutAnalysisTest, Halo_3D_Coupled) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("k", index_type);
    builder.add_container("A", pointer_type, true);

    auto i = symbolic::symbol("i");
    auto& outer = builder.add_map(
        root,
        i,
        symbolic::Lt(i, symbolic::integer(6)),
        symbolic::zero(),
        symbolic::add(i, symbolic::one()),
        ScheduleType_Sequential::create()
    );
    auto j = symbolic::symbol("j");
    auto& middle = builder.add_map(
        outer.root(),
        j,
        symbolic::Lt(j, symbolic::integer(6)),
        symbolic::zero(),
        symbolic::add(j, symbolic::one()),
        ScheduleType_Sequential::create()
    );
    auto k = symbolic::symbol("k");
    auto& inner = builder.add_map(
        middle.root(),
        k,
        symbolic::Lt(k, symbolic::integer(6)),
        symbolic::zero(),
        symbolic::add(k, symbolic::one()),
        ScheduleType_Sequential::create()
    );

    // Coupled three-indvar guard.
    auto sum = symbolic::add(symbolic::add(i, j), k);
    auto cond_in = symbolic::Le(sum, symbolic::integer(12));
    auto& ife = builder.add_if_else(inner.root());
    auto& taken = builder.add_case(ife, cond_in);

    // Access A[i*36 + j*6 + k] - delinearizes to shape [?, 6, 6].
    auto idx =
        symbolic::add(symbolic::add(symbolic::mul(i, symbolic::integer(36)), symbolic::mul(j, symbolic::integer(6))), k);

    {
        auto& block = builder.add_block(taken);
        auto& a_in = builder.add_access(block, "A");
        auto& a_out = builder.add_access(block, "A");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, a_in, tasklet, "_in", {idx});
        builder.add_computational_memlet(block, tasklet, "_out", a_out, {idx});
    }

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    auto* tile = analysis.tile(outer, "A");
    ASSERT_NE(tile, nullptr);
    auto ext = tile->extents();
    ASSERT_EQ(ext.size(), 3u);
    EXPECT_TRUE(symbolic::eq(ext[0], symbolic::integer(6)));
    EXPECT_TRUE(symbolic::eq(ext[1], symbolic::integer(6)));
    EXPECT_TRUE(symbolic::eq(ext[2], symbolic::integer(6)));
}

// Single-sided coupled guard: i + j >= 5, no upper bound on the sum.
// Iteration domain: {(i,j) : 0 <= i <= 9, 0 <= j <= 19, i+j >= 5}.
// Per-axis bounding box stays full [0, 9] x [0, 19] because:
//   For i: lower-bound projection of `5 - i - j <= 0` yields `i >= 5 - j`.
//          At j_upper = 19, `5 - j` = -14, so max(0, -14) = 0. Upper unchanged.
//   For j: symmetric. Lower = max(0, 5 - 9) = 0. Upper = 19.
// Confirms a one-sided constraint does not over-tighten: the constraint
// projection mechanism intersects with existing per-symbol bounds and so is
// a no-op when the projected residue is weaker than the per-symbol bound.
TEST(MemoryLayoutAnalysisTest, Halo_2D_LowerOnly) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("A", pointer_type, true);

    auto i = symbolic::symbol("i");
    auto& outer = builder.add_map(
        root,
        i,
        symbolic::Lt(i, symbolic::integer(10)),
        symbolic::zero(),
        symbolic::add(i, symbolic::one()),
        ScheduleType_Sequential::create()
    );

    auto j = symbolic::symbol("j");
    auto& inner = builder.add_map(
        outer.root(),
        j,
        symbolic::Lt(j, symbolic::integer(20)),
        symbolic::zero(),
        symbolic::add(j, symbolic::one()),
        ScheduleType_Sequential::create()
    );

    auto sum = symbolic::add(i, j);
    auto cond_in = symbolic::Ge(sum, symbolic::integer(5));
    auto& ife = builder.add_if_else(inner.root());
    auto& taken = builder.add_case(ife, cond_in);

    {
        auto& block = builder.add_block(taken);
        auto& a_in = builder.add_access(block, "A");
        auto& a_out = builder.add_access(block, "A");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(
            block, a_in, tasklet, "_in", {symbolic::add(symbolic::mul(i, symbolic::integer(20)), j)}
        );
        builder.add_computational_memlet(
            block, tasklet, "_out", a_out, {symbolic::add(symbolic::mul(i, symbolic::integer(20)), j)}
        );
    }

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    auto* tile = analysis.tile(outer, "A");
    ASSERT_NE(tile, nullptr);
    auto ext = tile->extents();
    ASSERT_EQ(ext.size(), 2u);
    EXPECT_TRUE(symbolic::eq(ext[0], symbolic::integer(10)));
    EXPECT_TRUE(symbolic::eq(ext[1], symbolic::integer(20)));
}

// IfElse with two cases representing two disjoint coupled bands:
//   case 0: i + j <= 5 (lower-left triangle within iteration domain)
//   case 1: i + j >= 14 (upper-right triangle within iteration domain)
// Iteration domain: [0, 9] x [0, 9]. Each case yields its own per-axis box:
//   case 0: i in [0, 5], j in [0, 5]   (at i=5: j in [0, 0]; at j=5: i in [0, 0])
//   case 1: i in [5, 9], j in [5, 9]   (at i=5: j in [9, 9]; at j=5: i in [9, 9])
// MLA merges branches at the IfElse scope as a bounding-box union, so the
// outer-loop tile should cover i in [0, 9], j in [0, 9] — extents [10, 10].
TEST(MemoryLayoutAnalysisTest, Halo_2D_MultipleCases) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("A", pointer_type, true);

    auto i = symbolic::symbol("i");
    auto& outer = builder.add_map(
        root,
        i,
        symbolic::Lt(i, symbolic::integer(10)),
        symbolic::zero(),
        symbolic::add(i, symbolic::one()),
        ScheduleType_Sequential::create()
    );

    auto j = symbolic::symbol("j");
    auto& inner = builder.add_map(
        outer.root(),
        j,
        symbolic::Lt(j, symbolic::integer(10)),
        symbolic::zero(),
        symbolic::add(j, symbolic::one()),
        ScheduleType_Sequential::create()
    );

    auto sum = symbolic::add(i, j);
    auto cond_low = symbolic::Le(sum, symbolic::integer(5));
    auto cond_high = symbolic::Ge(sum, symbolic::integer(14));
    auto& ife = builder.add_if_else(inner.root());
    auto& case_low = builder.add_case(ife, cond_low);
    auto& case_high = builder.add_case(ife, cond_high);

    auto make_access = [&](structured_control_flow::Sequence& seq) {
        auto& block = builder.add_block(seq);
        auto& a_in = builder.add_access(block, "A");
        auto& a_out = builder.add_access(block, "A");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(
            block, a_in, tasklet, "_in", {symbolic::add(symbolic::mul(i, symbolic::integer(10)), j)}
        );
        builder.add_computational_memlet(
            block, tasklet, "_out", a_out, {symbolic::add(symbolic::mul(i, symbolic::integer(10)), j)}
        );
    };
    make_access(case_low);
    make_access(case_high);

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    auto* tile = analysis.tile(outer, "A");
    ASSERT_NE(tile, nullptr);
    auto ext = tile->extents();
    ASSERT_EQ(ext.size(), 2u);
    EXPECT_TRUE(symbolic::eq(ext[0], symbolic::integer(10)));
    EXPECT_TRUE(symbolic::eq(ext[1], symbolic::integer(10)));
}

// Per-inner-iteration tile for Halo_2D_Circle: query the inner-loop scope.
// At the inner loop scope, only `j` is excluded as the loop's own indvar; `i`
// is opaque (treated as a parameter — "frozen within one inner iteration").
// The coupled constraint `i + j <= 15` projects `j <= 15 - i`, and the
// per-symbol upper of j (= 19) is intersected: `min(19, 15 - i) = 15 - i`.
// Lower symmetrically: `max(0, 5 - i)`. After delinearization (shape [?, 20]),
// dim 1 extent = `(15 - i) - max(0, 5 - i) + 1`. We assert the symbolic
// form is non-null and finite — the per-iter tile is intentionally
// `i`-dependent here, so we check the bounding-box presence rather than
// equality with a constant.
TEST(MemoryLayoutAnalysisTest, Halo_2D_InnerScopeTile) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("A", pointer_type, true);

    auto i = symbolic::symbol("i");
    auto& outer = builder.add_map(
        root,
        i,
        symbolic::Lt(i, symbolic::integer(10)),
        symbolic::zero(),
        symbolic::add(i, symbolic::one()),
        ScheduleType_Sequential::create()
    );

    auto j = symbolic::symbol("j");
    auto& inner = builder.add_map(
        outer.root(),
        j,
        symbolic::Lt(j, symbolic::integer(20)),
        symbolic::zero(),
        symbolic::add(j, symbolic::one()),
        ScheduleType_Sequential::create()
    );

    auto sum = symbolic::add(i, j);
    auto cond_in = symbolic::And(symbolic::Ge(sum, symbolic::integer(5)), symbolic::Le(sum, symbolic::integer(15)));
    auto& ife = builder.add_if_else(inner.root());
    auto& taken = builder.add_case(ife, cond_in);

    {
        auto& block = builder.add_block(taken);
        auto& a_in = builder.add_access(block, "A");
        auto& a_out = builder.add_access(block, "A");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(
            block, a_in, tasklet, "_in", {symbolic::add(symbolic::mul(i, symbolic::integer(20)), j)}
        );
        builder.add_computational_memlet(
            block, tasklet, "_out", a_out, {symbolic::add(symbolic::mul(i, symbolic::integer(20)), j)}
        );
    }

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    // Inner-loop tile: per outer-iteration, the access touches a row segment
    // that depends on i. Confirm a tile exists with 2 dims, and that the
    // outer-loop tile (which fully unfolds i) gives the expected [10, 16].
    auto* inner_tile = analysis.tile(inner, "A");
    ASSERT_NE(inner_tile, nullptr);
    auto inner_ext = inner_tile->extents();
    ASSERT_EQ(inner_ext.size(), 2u);
    EXPECT_FALSE(inner_ext[0].is_null());
    EXPECT_FALSE(inner_ext[1].is_null());

    auto* outer_tile = analysis.tile(outer, "A");
    ASSERT_NE(outer_tile, nullptr);
    auto outer_ext = outer_tile->extents();
    ASSERT_EQ(outer_ext.size(), 2u);
    EXPECT_TRUE(symbolic::eq(outer_ext[0], symbolic::integer(10)));
    EXPECT_TRUE(symbolic::eq(outer_ext[1], symbolic::integer(16)));
}

// Test tile groups: SYR2K-style access pattern A[i,k] + A[j,k]
// Two memlets to the same container with different row indices should produce two groups
TEST(MemoryLayoutAnalysisTest, TileGroups_TwoIndependentAccesses) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("N", index_type, true);
    builder.add_container("K", index_type, true);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("k", index_type);
    builder.add_container("A", pointer_type, true);
    builder.add_container("tmp", scalar_type);

    auto N = symbolic::symbol("N");
    auto K = symbolic::symbol("K");
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto k = symbolic::symbol("k");

    // for i in [0, N)
    auto& i_loop =
        builder.add_for(root, i, symbolic::Lt(i, N), symbolic::integer(0), symbolic::add(i, symbolic::one()));

    // for j in [0, N)
    auto& j_loop =
        builder.add_for(i_loop.root(), j, symbolic::Lt(j, N), symbolic::integer(0), symbolic::add(j, symbolic::one()));

    // for k in [0, K)
    auto& k_loop =
        builder.add_for(j_loop.root(), k, symbolic::Lt(k, K), symbolic::integer(0), symbolic::add(k, symbolic::one()));

    // Block: tmp = A[i*K + k] * A[j*K + k]
    auto& block = builder.add_block(k_loop.root());
    auto& access_A_ik = builder.add_access(block, "A");
    auto& access_A_jk = builder.add_access(block, "A");
    auto& access_tmp = builder.add_access(block, "tmp");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_a", "_b"});

    auto linearized_ik = symbolic::add(symbolic::mul(i, K), k);
    auto linearized_jk = symbolic::add(symbolic::mul(j, K), k);

    auto& memlet_A_ik = builder.add_computational_memlet(block, access_A_ik, tasklet, "_a", {linearized_ik});
    auto& memlet_A_jk = builder.add_computational_memlet(block, access_A_jk, tasklet, "_b", {linearized_jk});
    builder.add_computational_memlet(block, tasklet, "_out", access_tmp, {});

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    // Check that raw accesses delinearize correctly
    auto* acc_ik = analysis.access(memlet_A_ik);
    ASSERT_NE(acc_ik, nullptr);
    ASSERT_EQ(acc_ik->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(acc_ik->min_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(acc_ik->min_subset.at(1), k));

    auto* acc_jk = analysis.access(memlet_A_jk);
    ASSERT_NE(acc_jk, nullptr);
    ASSERT_EQ(acc_jk->min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(acc_jk->min_subset.at(0), j));
    EXPECT_TRUE(symbolic::eq(acc_jk->min_subset.at(1), k));

    // The merged tile at k_loop should still be nullptr or have symbolic extents
    // because merging A[i,k] and A[j,k] gives min(i,j) which is symbolic
    // (The existing behavior: tile() may or may not succeed depending on symbolic simplifier)

    // Check tile groups at k_loop: should have 2 groups for container "A"
    auto* groups = analysis.tile_groups(k_loop, "A");
    ASSERT_NE(groups, nullptr);
    ASSERT_EQ(groups->size(), 2);

    // Find which group contains memlet_A_ik and which contains memlet_A_jk
    auto* group_ik = analysis.tile_group_for(k_loop, memlet_A_ik);
    auto* group_jk = analysis.tile_group_for(k_loop, memlet_A_jk);
    ASSERT_NE(group_ik, nullptr);
    ASSERT_NE(group_jk, nullptr);
    EXPECT_NE(group_ik, group_jk); // Different groups

    // Group for A[i,k]: tile should be [i, 0] -> [i, K-1], extents [1, K]
    ASSERT_EQ(group_ik->tile.min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(group_ik->tile.min_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(group_ik->tile.min_subset.at(1), symbolic::zero()));

    ASSERT_EQ(group_ik->tile.max_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(group_ik->tile.max_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(group_ik->tile.max_subset.at(1), symbolic::sub(K, symbolic::one())));

    auto ext_ik = group_ik->tile.extents();
    ASSERT_EQ(ext_ik.size(), 2);
    EXPECT_TRUE(symbolic::eq(ext_ik.at(0), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(ext_ik.at(1), K));

    // Group for A[j,k]: tile should be [j, 0] -> [j, K-1], extents [1, K]
    ASSERT_EQ(group_jk->tile.min_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(group_jk->tile.min_subset.at(0), j));
    EXPECT_TRUE(symbolic::eq(group_jk->tile.min_subset.at(1), symbolic::zero()));

    ASSERT_EQ(group_jk->tile.max_subset.size(), 2);
    EXPECT_TRUE(symbolic::eq(group_jk->tile.max_subset.at(0), j));
    EXPECT_TRUE(symbolic::eq(group_jk->tile.max_subset.at(1), symbolic::sub(K, symbolic::one())));

    auto ext_jk = group_jk->tile.extents();
    ASSERT_EQ(ext_jk.size(), 2);
    EXPECT_TRUE(symbolic::eq(ext_jk.at(0), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(ext_jk.at(1), K));

    // Each group should contain exactly 1 memlet
    EXPECT_EQ(group_ik->memlets.size(), 1);
    EXPECT_EQ(group_jk->memlets.size(), 1);
    EXPECT_EQ(group_ik->memlets[0], &memlet_A_ik);
    EXPECT_EQ(group_jk->memlets[0], &memlet_A_jk);
}

// Test tile groups: single access pattern should produce one group
TEST(MemoryLayoutAnalysisTest, TileGroups_SingleAccess) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("N", index_type, true);
    builder.add_container("M", index_type, true);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("A", pointer_type, true);

    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");

    // for i in [0, N)
    auto& i_loop =
        builder.add_for(root, i, symbolic::Lt(i, N), symbolic::integer(0), symbolic::add(i, symbolic::one()));

    // for j in [0, M)
    auto& j_loop =
        builder.add_for(i_loop.root(), j, symbolic::Lt(j, M), symbolic::integer(0), symbolic::add(j, symbolic::one()));

    // A[i*M + j]
    auto& block = builder.add_block(j_loop.root());
    auto& access_in = builder.add_access(block, "A");
    auto& access_out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    auto linearized = symbolic::add(symbolic::mul(i, M), j);
    auto& memlet_in = builder.add_computational_memlet(block, access_in, tasklet, "_in", {linearized});
    auto& memlet_out = builder.add_computational_memlet(block, tasklet, "_out", access_out, {linearized});

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    // tile_groups at j_loop should have 1 group (both memlets access same [i,j] pattern)
    auto* groups = analysis.tile_groups(j_loop, "A");
    ASSERT_NE(groups, nullptr);
    ASSERT_EQ(groups->size(), 1);

    // The single group should contain both memlets
    auto& group = (*groups)[0];
    EXPECT_EQ(group.memlets.size(), 2);

    // Group tile should match the regular tile
    auto* regular_tile = analysis.tile(j_loop, "A");
    ASSERT_NE(regular_tile, nullptr);

    EXPECT_TRUE(symbolic::eq(group.tile.min_subset.at(0), regular_tile->min_subset.at(0)));
    EXPECT_TRUE(symbolic::eq(group.tile.min_subset.at(1), regular_tile->min_subset.at(1)));
    EXPECT_TRUE(symbolic::eq(group.tile.max_subset.at(0), regular_tile->max_subset.at(0)));
    EXPECT_TRUE(symbolic::eq(group.tile.max_subset.at(1), regular_tile->max_subset.at(1)));

    // tile_group_for should find both memlets in the same group
    auto* g_in = analysis.tile_group_for(j_loop, memlet_in);
    auto* g_out = analysis.tile_group_for(j_loop, memlet_out);
    ASSERT_NE(g_in, nullptr);
    ASSERT_NE(g_out, nullptr);
    EXPECT_EQ(g_in, g_out); // Same group
}

// Test tile groups: stencil pattern should produce multiple groups but merged tile still works
TEST(MemoryLayoutAnalysisTest, TileGroups_StencilPattern) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("N", index_type, true);
    builder.add_container("M", index_type, true);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("A", pointer_type, true);

    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");

    // for i in [1, N-1)
    auto& i_loop = builder.add_for(
        root,
        i,
        symbolic::Lt(i, symbolic::sub(N, symbolic::one())),
        symbolic::integer(1),
        symbolic::add(i, symbolic::one())
    );

    // for j in [1, M-1)
    auto& j_loop = builder.add_for(
        i_loop.root(),
        j,
        symbolic::Lt(j, symbolic::sub(M, symbolic::one())),
        symbolic::integer(1),
        symbolic::add(j, symbolic::one())
    );

    // Block: 3-point stencil in i: A[i*M+j], A[(i-1)*M+j], A[(i+1)*M+j]
    auto& block = builder.add_block(j_loop.root());
    auto& a_center = builder.add_access(block, "A");
    auto& a_north = builder.add_access(block, "A");
    auto& a_south = builder.add_access(block, "A");
    auto& access_out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_c", "_n", "_s"});

    auto center = symbolic::add(symbolic::mul(i, M), j);
    auto north = symbolic::add(symbolic::mul(symbolic::sub(i, symbolic::one()), M), j);
    auto south = symbolic::add(symbolic::mul(symbolic::add(i, symbolic::one()), M), j);

    auto& m_center = builder.add_computational_memlet(block, a_center, tasklet, "_c", {center});
    auto& m_north = builder.add_computational_memlet(block, a_north, tasklet, "_n", {north});
    auto& m_south = builder.add_computational_memlet(block, a_south, tasklet, "_s", {south});
    builder.add_computational_memlet(block, tasklet, "_out", access_out, {center});

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    // The merged tile at j_loop should still work (extents [3, M-2] are integer)
    auto* regular_tile = analysis.tile(j_loop, "A");
    ASSERT_NE(regular_tile, nullptr);

    auto ext = regular_tile->extents();
    ASSERT_EQ(ext.size(), 2);
    EXPECT_TRUE(symbolic::eq(ext.at(0), symbolic::integer(3)));

    // Tile groups at j_loop: stencil accesses have bases that differ only by
    // integer constants: [i-1, 1], [i, 1], [i+1, 1]. These get merged into
    // a single group because the differences are purely constant offsets.
    auto* groups = analysis.tile_groups(j_loop, "A");
    ASSERT_NE(groups, nullptr);
    // All stencil points merge into 1 group (constant-offset bases)
    EXPECT_EQ(groups->size(), 1);

    // The single group should contain all 4 memlets (3 inputs + 1 output)
    auto* g_center = analysis.tile_group_for(j_loop, m_center);
    ASSERT_NE(g_center, nullptr);
    EXPECT_EQ(g_center->memlets.size(), 4);

    // All stencil memlets are in the same group
    auto* g_north = analysis.tile_group_for(j_loop, m_north);
    auto* g_south = analysis.tile_group_for(j_loop, m_south);
    ASSERT_NE(g_north, nullptr);
    ASSERT_NE(g_south, nullptr);
    EXPECT_EQ(g_center, g_north);
    EXPECT_EQ(g_center, g_south);
}

// Test tile groups: tiled SYR2K pattern A[i_tile+i, k] + A[j_tile+j, k]
TEST(MemoryLayoutAnalysisTest, TileGroups_TiledTwoAccesses) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("N", index_type, true);
    builder.add_container("K", index_type, true);
    builder.add_container("i_tile", index_type);
    builder.add_container("j_tile", index_type);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("k", index_type);
    builder.add_container("A", pointer_type, true);
    builder.add_container("tmp", scalar_type);

    auto N = symbolic::symbol("N");
    auto K = symbolic::symbol("K");
    auto i_tile = symbolic::symbol("i_tile");
    auto j_tile = symbolic::symbol("j_tile");
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto k = symbolic::symbol("k");
    auto tile_size = symbolic::integer(8);

    // for i_tile in [0, N) step 8
    auto& i_tile_loop =
        builder.add_for(root, i_tile, symbolic::Lt(i_tile, N), symbolic::integer(0), symbolic::add(i_tile, tile_size));

    // for j_tile in [0, N) step 8
    auto& j_tile_loop = builder.add_for(
        i_tile_loop.root(), j_tile, symbolic::Lt(j_tile, N), symbolic::integer(0), symbolic::add(j_tile, tile_size)
    );

    // for i in [i_tile, min(i_tile+8, N))
    auto& i_loop = builder.add_for(
        j_tile_loop.root(),
        i,
        symbolic::And(symbolic::Lt(i, symbolic::add(i_tile, tile_size)), symbolic::Lt(i, N)),
        i_tile,
        symbolic::add(i, symbolic::one())
    );

    // for j in [j_tile, min(j_tile+8, N))
    auto& j_loop = builder.add_for(
        i_loop.root(),
        j,
        symbolic::And(symbolic::Lt(j, symbolic::add(j_tile, tile_size)), symbolic::Lt(j, N)),
        j_tile,
        symbolic::add(j, symbolic::one())
    );

    // for k in [0, K)
    auto& k_loop =
        builder.add_for(j_loop.root(), k, symbolic::Lt(k, K), symbolic::integer(0), symbolic::add(k, symbolic::one()));

    // Block: tmp = A[i*K + k] * A[j*K + k]
    auto& block = builder.add_block(k_loop.root());
    auto& access_A_ik = builder.add_access(block, "A");
    auto& access_A_jk = builder.add_access(block, "A");
    auto& access_tmp = builder.add_access(block, "tmp");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_a", "_b"});

    auto linearized_ik = symbolic::add(symbolic::mul(i, K), k);
    auto linearized_jk = symbolic::add(symbolic::mul(j, K), k);

    auto& memlet_A_ik = builder.add_computational_memlet(block, access_A_ik, tasklet, "_a", {linearized_ik});
    auto& memlet_A_jk = builder.add_computational_memlet(block, access_A_jk, tasklet, "_b", {linearized_jk});
    builder.add_computational_memlet(block, tasklet, "_out", access_tmp, {});

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    // At the k_loop level, tile groups should separate A[i,k] from A[j,k]
    auto* k_groups = analysis.tile_groups(k_loop, "A");
    ASSERT_NE(k_groups, nullptr);
    ASSERT_EQ(k_groups->size(), 2);

    auto* group_ik = analysis.tile_group_for(k_loop, memlet_A_ik);
    auto* group_jk = analysis.tile_group_for(k_loop, memlet_A_jk);
    ASSERT_NE(group_ik, nullptr);
    ASSERT_NE(group_jk, nullptr);
    EXPECT_NE(group_ik, group_jk);

    // Group for A[i,k]: extents should be [1, K] (integer!)
    auto ext_ik = group_ik->tile.extents();
    ASSERT_EQ(ext_ik.size(), 2);
    EXPECT_TRUE(symbolic::eq(ext_ik.at(0), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(ext_ik.at(1), K));

    // Group for A[j,k]: extents should also be [1, K] (integer!)
    auto ext_jk = group_jk->tile.extents();
    ASSERT_EQ(ext_jk.size(), 2);
    EXPECT_TRUE(symbolic::eq(ext_jk.at(0), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(ext_jk.at(1), K));
}

// ============================================================================
// LU factorization loop nest replication.
//
// Mirrors the un-tiled LUFixture in docc/opt/tests/transformations/optimizations
// /blocking_test.cpp. The point of this test is diagnostic: walk MLA over each
// of LU's seven distinct A subscripts and document which ones delinearize and
// which fall through. Failures here are expected to drive MLA improvements.
//
// LU loop nest:
//   for i in [0, N):
//     for j in [0, i):                                    // ChildA
//       for k in [0, j):
//         (1) read  A[i*N + k]
//         (2) read  A[k*N + j]
//         (3) read  A[i*N + j]
//         (4) write A[i*N + j]
//       (5) read  A[i*N + j]
//       (6) read  A[j*N + j]
//       (7) write A[i*N + j]
//     for j2 in [0, N - i):                               // ChildB
//       for k2 in [0, i):
//         (8) read  A[i*N + k2]
//         (9) read  A[k2*N + (i + j2)]
//         (10) read A[i*N + (i + j2)]
//         (11) write A[i*N + (i + j2)]
//
// Distinct subscripts on A:
//   S1: i*N + k          (i, k)
//   S2: k*N + j          (k, j)
//   S3: i*N + j          (i, j)
//   S4: j*N + j          (j, j)
//   S5: i*N + k2         (i, k2)
//   S6: k2*N + (i + j2)  (k2, i+j2)
//   S7: i*N + (i + j2)   (i, i+j2)
// ============================================================================
TEST(MemoryLayoutAnalysisTest, LU_Factorization_Diagnostic) {
    builder::StructuredSDFGBuilder builder("lu_mla", FunctionType_CPU);

    types::Scalar sym_desc(types::PrimitiveType::Int64);
    types::Scalar usym_desc(types::PrimitiveType::UInt64);
    builder.add_container("N", usym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("j2", sym_desc);
    builder.add_container("k2", sym_desc);

    types::Scalar elem_desc(types::PrimitiveType::Double);
    builder.add_container("tmp_2", elem_desc);
    builder.add_container("tmp_8", elem_desc);

    types::Pointer ptr_desc(elem_desc);
    builder.add_container("A", ptr_desc, true);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto k = symbolic::symbol("k");
    auto j2 = symbolic::symbol("j2");
    auto k2 = symbolic::symbol("k2");
    auto N = symbolic::symbol("N");
    auto one = symbolic::integer(1);
    auto zero = symbolic::integer(0);

    // for (i = 0; i < N; i++)
    auto& i_loop = builder.add_for(root, i, symbolic::Lt(i, N), zero, symbolic::add(i, one));

    // ChildA: for (j = 0; j < i; j++)
    auto& j_loop = builder.add_for(i_loop.root(), j, symbolic::Lt(j, i), zero, symbolic::add(j, one));

    // for (k = 0; k < j; k++) { tmp_2 = A[i*N+k]*A[k*N+j]; A[i*N+j] -= tmp_2; }
    auto& k_loop = builder.add_for(j_loop.root(), k, symbolic::Lt(k, j), zero, symbolic::add(k, one));

    // mul block: A[i*N + k] * A[k*N + j] -> tmp_2
    const data_flow::Memlet* mlt_S1 = nullptr;
    const data_flow::Memlet* mlt_S2 = nullptr;
    {
        auto& block = builder.add_block(k_loop.root());
        auto& a1 = builder.add_access(block, "A");
        auto& a2 = builder.add_access(block, "A");
        auto& mul_t = builder.add_tasklet(block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
        auto& tmp_out = builder.add_access(block, "tmp_2");
        mlt_S1 =
            &builder
                 .add_computational_memlet(block, a1, mul_t, "_in1", {symbolic::add(symbolic::mul(i, N), k)}, ptr_desc);
        mlt_S2 =
            &builder
                 .add_computational_memlet(block, a2, mul_t, "_in2", {symbolic::add(symbolic::mul(k, N), j)}, ptr_desc);
        builder.add_computational_memlet(block, mul_t, "_out", tmp_out, {});
    }

    // sub block: A[i*N + j] -= tmp_2
    const data_flow::Memlet* mlt_S3_in = nullptr;
    const data_flow::Memlet* mlt_S3_out = nullptr;
    {
        auto& block = builder.add_block(k_loop.root());
        auto& a_in = builder.add_access(block, "A");
        auto& tmp_in = builder.add_access(block, "tmp_2");
        auto& sub_t = builder.add_tasklet(block, data_flow::TaskletCode::fp_sub, "_out", {"_in1", "_in2"});
        auto& a_out = builder.add_access(block, "A");
        mlt_S3_in =
            &builder
                 .add_computational_memlet(block, a_in, sub_t, "_in1", {symbolic::add(symbolic::mul(i, N), j)}, ptr_desc);
        builder.add_computational_memlet(block, tmp_in, sub_t, "_in2", {});
        mlt_S3_out =
            &builder
                 .add_computational_memlet(block, sub_t, "_out", a_out, {symbolic::add(symbolic::mul(i, N), j)}, ptr_desc);
    }

    // div block: A[i*N + j] /= A[j*N + j]
    const data_flow::Memlet* mlt_S3_div_in = nullptr;
    const data_flow::Memlet* mlt_S4 = nullptr;
    const data_flow::Memlet* mlt_S3_div_out = nullptr;
    {
        auto& block = builder.add_block(j_loop.root());
        auto& a_in = builder.add_access(block, "A");
        auto& a_div = builder.add_access(block, "A");
        auto& div_t = builder.add_tasklet(block, data_flow::TaskletCode::fp_div, "_out", {"_in1", "_in2"});
        auto& a_out = builder.add_access(block, "A");
        mlt_S3_div_in =
            &builder
                 .add_computational_memlet(block, a_in, div_t, "_in1", {symbolic::add(symbolic::mul(i, N), j)}, ptr_desc);
        mlt_S4 =
            &builder
                 .add_computational_memlet(block, a_div, div_t, "_in2", {symbolic::add(symbolic::mul(j, N), j)}, ptr_desc);
        mlt_S3_div_out =
            &builder
                 .add_computational_memlet(block, div_t, "_out", a_out, {symbolic::add(symbolic::mul(i, N), j)}, ptr_desc);
    }

    // ChildB: for (j2 = 0; j2 < N - i; j2++)
    auto& j2_loop =
        builder.add_for(i_loop.root(), j2, symbolic::Lt(j2, symbolic::sub(N, i)), zero, symbolic::add(j2, one));

    // for (k2 = 0; k2 < i; k2++) { tmp_8 = A[i*N + k2]*A[k2*N + (i+j2)]; A[i*N + (i+j2)] -= tmp_8; }
    auto& k2_loop = builder.add_for(j2_loop.root(), k2, symbolic::Lt(k2, i), zero, symbolic::add(k2, one));

    const data_flow::Memlet* mlt_S5 = nullptr;
    const data_flow::Memlet* mlt_S6 = nullptr;
    {
        auto& block = builder.add_block(k2_loop.root());
        auto& a1 = builder.add_access(block, "A");
        auto& a2 = builder.add_access(block, "A");
        auto& mul_t = builder.add_tasklet(block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
        auto& tmp_out = builder.add_access(block, "tmp_8");
        mlt_S5 =
            &builder
                 .add_computational_memlet(block, a1, mul_t, "_in1", {symbolic::add(symbolic::mul(i, N), k2)}, ptr_desc);
        mlt_S6 = &builder.add_computational_memlet(
            block, a2, mul_t, "_in2", {symbolic::add(symbolic::mul(k2, N), symbolic::add(i, j2))}, ptr_desc
        );
        builder.add_computational_memlet(block, mul_t, "_out", tmp_out, {});
    }

    const data_flow::Memlet* mlt_S7_in = nullptr;
    const data_flow::Memlet* mlt_S7_out = nullptr;
    {
        auto& block = builder.add_block(k2_loop.root());
        auto& a_in = builder.add_access(block, "A");
        auto& tmp_in = builder.add_access(block, "tmp_8");
        auto& sub_t = builder.add_tasklet(block, data_flow::TaskletCode::fp_sub, "_out", {"_in1", "_in2"});
        auto& a_out = builder.add_access(block, "A");
        mlt_S7_in = &builder.add_computational_memlet(
            block, a_in, sub_t, "_in1", {symbolic::add(symbolic::mul(i, N), symbolic::add(i, j2))}, ptr_desc
        );
        builder.add_computational_memlet(block, tmp_in, sub_t, "_in2", {});
        mlt_S7_out = &builder.add_computational_memlet(
            block, sub_t, "_out", a_out, {symbolic::add(symbolic::mul(i, N), symbolic::add(i, j2))}, ptr_desc
        );
    }

    // Run the analysis
    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    auto fmt_subset = [](const data_flow::Subset& s) {
        std::string out = "[";
        for (size_t idx = 0; idx < s.size(); ++idx) {
            if (idx) {
                out += ", ";
            }
            out += SymEngine::str(*s.at(idx));
        }
        out += "]";
        return out;
    };
    auto check = [&](const char* label, const data_flow::Memlet* m) {
        auto* acc = analysis.access(*m);
        (void) label;
        (void) fmt_subset;
        return acc;
    };

    auto* a_S1 = check("S1 read  A[i*N + k]", mlt_S1);
    auto* a_S2 = check("S2 read  A[k*N + j]", mlt_S2);
    auto* a_S3a = check("S3 read  A[i*N + j] (sub)", mlt_S3_in);
    auto* a_S3b = check("S3 write A[i*N + j] (sub)", mlt_S3_out);
    auto* a_S3c = check("S3 read  A[i*N + j] (div)", mlt_S3_div_in);
    auto* a_S4 = check("S4 read  A[j*N + j]", mlt_S4);
    auto* a_S3d = check("S3 write A[i*N + j] (div)", mlt_S3_div_out);
    auto* a_S5 = check("S5 read  A[i*N + k2]", mlt_S5);
    auto* a_S6 = check("S6 read  A[k2*N + (i+j2)]", mlt_S6);
    auto* a_S7a = check("S7 read  A[i*N + (i+j2)]", mlt_S7_in);
    auto* a_S7b = check("S7 write A[i*N + (i+j2)]", mlt_S7_out);

    // S1: i*N + k --> [i, k]
    ASSERT_NE(a_S1, nullptr) << "S1 should delinearize";
    ASSERT_EQ(a_S1->min_subset.size(), 2u);
    EXPECT_TRUE(symbolic::eq(a_S1->min_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(a_S1->min_subset.at(1), k));

    // S2: k*N + j --> [k, j]
    ASSERT_NE(a_S2, nullptr) << "S2 should delinearize";
    ASSERT_EQ(a_S2->min_subset.size(), 2u);
    EXPECT_TRUE(symbolic::eq(a_S2->min_subset.at(0), k));
    EXPECT_TRUE(symbolic::eq(a_S2->min_subset.at(1), j));

    // S3: i*N + j --> [i, j]
    for (auto* acc : {a_S3a, a_S3b, a_S3c, a_S3d}) {
        ASSERT_NE(acc, nullptr) << "S3 should delinearize";
        ASSERT_EQ(acc->min_subset.size(), 2u);
        EXPECT_TRUE(symbolic::eq(acc->min_subset.at(0), i));
        EXPECT_TRUE(symbolic::eq(acc->min_subset.at(1), j));
    }

    // S4: j*N + j --> [j, j]
    ASSERT_NE(a_S4, nullptr) << "S4 should delinearize";
    ASSERT_EQ(a_S4->min_subset.size(), 2u);
    EXPECT_TRUE(symbolic::eq(a_S4->min_subset.at(0), j));
    EXPECT_TRUE(symbolic::eq(a_S4->min_subset.at(1), j));

    // S5: i*N + k2 --> [i, k2]
    ASSERT_NE(a_S5, nullptr) << "S5 should delinearize";
    ASSERT_EQ(a_S5->min_subset.size(), 2u);
    EXPECT_TRUE(symbolic::eq(a_S5->min_subset.at(0), i));
    EXPECT_TRUE(symbolic::eq(a_S5->min_subset.at(1), k2));

    // S6: k2*N + (i + j2) --> [k2, i + j2]
    ASSERT_NE(a_S6, nullptr) << "S6 should delinearize";
    ASSERT_EQ(a_S6->min_subset.size(), 2u);
    EXPECT_TRUE(symbolic::eq(a_S6->min_subset.at(0), k2));
    EXPECT_TRUE(symbolic::eq(a_S6->min_subset.at(1), symbolic::add(i, j2)));

    // S7: i*N + (i + j2) --> [i, i + j2]
    for (auto* acc : {a_S7a, a_S7b}) {
        ASSERT_NE(acc, nullptr) << "S7 should delinearize";
        ASSERT_EQ(acc->min_subset.size(), 2u);
        EXPECT_TRUE(symbolic::eq(acc->min_subset.at(0), i));
        EXPECT_TRUE(symbolic::eq(acc->min_subset.at(1), symbolic::add(i, j2)));
    }
}

// ============================================================================
// Blocked LU factorization MLA diagnostic
//
// Mirrors the loop structure that BlockingTest.LU_BlockedPipeline produces
// after `LoopTiling(i, 64)` followed by `LoopSplit(j2, (i_tile0+64) - i)`:
//
//   for i_tile0 in [0, N) step 64:
//     for i in [i_tile0, min(N, i_tile0+64)):
//       for j in [0, i):                       // ChildA (unchanged)
//         for k in [0, j):
//           A[i*N + k]; A[k*N + j]
//           A[i*N + j] -= ...
//         A[i*N + j] /= A[j*N + j]
//       for j2 in [0, (i_tile0+64) - i):       // in-panel ChildB
//         for k2 in [0, i):
//           A[i*N + k2]; A[k2*N + (i+j2)]
//           A[i*N + (i+j2)] -= ...
//       for j20 in [(i_tile0+64) - i, N - i):  // trailing ChildB (renamed)
//         for k2 in [0, i):
//           A[i*N + k2]; A[k2*N + (i+j20)]
//           A[i*N + (i+j20)] -= ...
//
// All seven distinct subscript shapes on A must delinearize to 2D row-major.
// This test serves as a fast-iteration target for MLA fixes that target the
// blocked-LU access patterns surfaced by the integration test in
// `BlockingTest.LU_BlockedPipeline`.
// ============================================================================
TEST(MemoryLayoutAnalysisTest, LU_BlockedFactorization_Diagnostic) {
    builder::StructuredSDFGBuilder builder("lu_blocked_mla", FunctionType_CPU);

    types::Scalar sym_desc(types::PrimitiveType::Int64);
    types::Scalar usym_desc(types::PrimitiveType::UInt64);
    builder.add_container("N", usym_desc, true);
    builder.add_container("i_tile0", sym_desc);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("j2", sym_desc);
    builder.add_container("j20", sym_desc);
    builder.add_container("k2", sym_desc);

    types::Scalar elem_desc(types::PrimitiveType::Double);
    builder.add_container("tmp_2", elem_desc);
    builder.add_container("tmp_8", elem_desc);

    types::Pointer ptr_desc(elem_desc);
    builder.add_container("A", ptr_desc, true);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    auto i_tile0 = symbolic::symbol("i_tile0");
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto k = symbolic::symbol("k");
    auto j2 = symbolic::symbol("j2");
    auto j20 = symbolic::symbol("j20");
    auto k2 = symbolic::symbol("k2");
    auto N = symbolic::symbol("N");
    auto one = symbolic::integer(1);
    auto zero = symbolic::integer(0);
    auto B = symbolic::integer(64);

    // for i_tile0 in [0, N) step 64
    auto& it_loop = builder.add_for(root, i_tile0, symbolic::Lt(i_tile0, N), zero, symbolic::add(i_tile0, B));

    // for i in [i_tile0, min(N, i_tile0+64))
    auto i_upper = symbolic::min(N, symbolic::add(i_tile0, B));
    auto& i_loop = builder.add_for(it_loop.root(), i, symbolic::Lt(i, i_upper), i_tile0, symbolic::add(i, one));

    // ChildA: for j in [0, i)
    auto& j_loop = builder.add_for(i_loop.root(), j, symbolic::Lt(j, i), zero, symbolic::add(j, one));

    // for k in [0, j)
    auto& k_loop = builder.add_for(j_loop.root(), k, symbolic::Lt(k, j), zero, symbolic::add(k, one));

    const data_flow::Memlet* mlt_S1 = nullptr;
    const data_flow::Memlet* mlt_S2 = nullptr;
    {
        auto& block = builder.add_block(k_loop.root());
        auto& a1 = builder.add_access(block, "A");
        auto& a2 = builder.add_access(block, "A");
        auto& mul_t = builder.add_tasklet(block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
        auto& tmp_out = builder.add_access(block, "tmp_2");
        mlt_S1 =
            &builder
                 .add_computational_memlet(block, a1, mul_t, "_in1", {symbolic::add(symbolic::mul(i, N), k)}, ptr_desc);
        mlt_S2 =
            &builder
                 .add_computational_memlet(block, a2, mul_t, "_in2", {symbolic::add(symbolic::mul(k, N), j)}, ptr_desc);
        builder.add_computational_memlet(block, mul_t, "_out", tmp_out, {});
    }

    const data_flow::Memlet* mlt_S3_in = nullptr;
    const data_flow::Memlet* mlt_S3_out = nullptr;
    {
        auto& block = builder.add_block(k_loop.root());
        auto& a_in = builder.add_access(block, "A");
        auto& tmp_in = builder.add_access(block, "tmp_2");
        auto& sub_t = builder.add_tasklet(block, data_flow::TaskletCode::fp_sub, "_out", {"_in1", "_in2"});
        auto& a_out = builder.add_access(block, "A");
        mlt_S3_in =
            &builder
                 .add_computational_memlet(block, a_in, sub_t, "_in1", {symbolic::add(symbolic::mul(i, N), j)}, ptr_desc);
        builder.add_computational_memlet(block, tmp_in, sub_t, "_in2", {});
        mlt_S3_out =
            &builder
                 .add_computational_memlet(block, sub_t, "_out", a_out, {symbolic::add(symbolic::mul(i, N), j)}, ptr_desc);
    }

    const data_flow::Memlet* mlt_S4 = nullptr;
    {
        auto& block = builder.add_block(j_loop.root());
        auto& a_in = builder.add_access(block, "A");
        auto& a_div = builder.add_access(block, "A");
        auto& div_t = builder.add_tasklet(block, data_flow::TaskletCode::fp_div, "_out", {"_in1", "_in2"});
        auto& a_out = builder.add_access(block, "A");
        builder.add_computational_memlet(block, a_in, div_t, "_in1", {symbolic::add(symbolic::mul(i, N), j)}, ptr_desc);
        mlt_S4 =
            &builder
                 .add_computational_memlet(block, a_div, div_t, "_in2", {symbolic::add(symbolic::mul(j, N), j)}, ptr_desc);
        builder.add_computational_memlet(block, div_t, "_out", a_out, {symbolic::add(symbolic::mul(i, N), j)}, ptr_desc);
    }

    // In-panel ChildB: for j2 in [0, (i_tile0 + 64) - i) with the original
    // LoopSplit-fixed conjoined condition `j2 < (i_tile0+64)-i AND j2 < N-i`.
    auto j2_split = symbolic::sub(symbolic::add(i_tile0, B), i);
    auto j2_orig_ub = symbolic::sub(N, i);
    auto j2_cond = symbolic::And(symbolic::Lt(j2, j2_split), symbolic::Lt(j2, j2_orig_ub));
    auto& j2_loop = builder.add_for(i_loop.root(), j2, j2_cond, zero, symbolic::add(j2, one));
    auto& k2a_loop = builder.add_for(j2_loop.root(), k2, symbolic::Lt(k2, i), zero, symbolic::add(k2, one));

    const data_flow::Memlet* mlt_S5_p = nullptr;
    const data_flow::Memlet* mlt_S6_p = nullptr;
    {
        auto& block = builder.add_block(k2a_loop.root());
        auto& a1 = builder.add_access(block, "A");
        auto& a2 = builder.add_access(block, "A");
        auto& mul_t = builder.add_tasklet(block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
        auto& tmp_out = builder.add_access(block, "tmp_8");
        mlt_S5_p =
            &builder
                 .add_computational_memlet(block, a1, mul_t, "_in1", {symbolic::add(symbolic::mul(i, N), k2)}, ptr_desc);
        mlt_S6_p = &builder.add_computational_memlet(
            block, a2, mul_t, "_in2", {symbolic::add(symbolic::mul(k2, N), symbolic::add(i, j2))}, ptr_desc
        );
        builder.add_computational_memlet(block, mul_t, "_out", tmp_out, {});
    }

    const data_flow::Memlet* mlt_S7_p_in = nullptr;
    const data_flow::Memlet* mlt_S7_p_out = nullptr;
    {
        auto& block = builder.add_block(k2a_loop.root());
        auto& a_in = builder.add_access(block, "A");
        auto& tmp_in = builder.add_access(block, "tmp_8");
        auto& sub_t = builder.add_tasklet(block, data_flow::TaskletCode::fp_sub, "_out", {"_in1", "_in2"});
        auto& a_out = builder.add_access(block, "A");
        mlt_S7_p_in = &builder.add_computational_memlet(
            block, a_in, sub_t, "_in1", {symbolic::add(symbolic::mul(i, N), symbolic::add(i, j2))}, ptr_desc
        );
        builder.add_computational_memlet(block, tmp_in, sub_t, "_in2", {});
        mlt_S7_p_out = &builder.add_computational_memlet(
            block, sub_t, "_out", a_out, {symbolic::add(symbolic::mul(i, N), symbolic::add(i, j2))}, ptr_desc
        );
    }

    // Trailing ChildB: for j20 in [(i_tile0+64) - i, N - i)
    auto j20_lower = symbolic::sub(symbolic::add(i_tile0, B), i);
    auto j20_upper = symbolic::sub(N, i);
    auto& j20_loop =
        builder.add_for(i_loop.root(), j20, symbolic::Lt(j20, j20_upper), j20_lower, symbolic::add(j20, one));
    auto& k2b_loop = builder.add_for(j20_loop.root(), k2, symbolic::Lt(k2, i), zero, symbolic::add(k2, one));

    const data_flow::Memlet* mlt_S5_t = nullptr;
    const data_flow::Memlet* mlt_S6_t = nullptr;
    {
        auto& block = builder.add_block(k2b_loop.root());
        auto& a1 = builder.add_access(block, "A");
        auto& a2 = builder.add_access(block, "A");
        auto& mul_t = builder.add_tasklet(block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
        auto& tmp_out = builder.add_access(block, "tmp_8");
        mlt_S5_t =
            &builder
                 .add_computational_memlet(block, a1, mul_t, "_in1", {symbolic::add(symbolic::mul(i, N), k2)}, ptr_desc);
        mlt_S6_t = &builder.add_computational_memlet(
            block, a2, mul_t, "_in2", {symbolic::add(symbolic::mul(k2, N), symbolic::add(i, j20))}, ptr_desc
        );
        builder.add_computational_memlet(block, mul_t, "_out", tmp_out, {});
    }

    const data_flow::Memlet* mlt_S7_t_in = nullptr;
    const data_flow::Memlet* mlt_S7_t_out = nullptr;
    {
        auto& block = builder.add_block(k2b_loop.root());
        auto& a_in = builder.add_access(block, "A");
        auto& tmp_in = builder.add_access(block, "tmp_8");
        auto& sub_t = builder.add_tasklet(block, data_flow::TaskletCode::fp_sub, "_out", {"_in1", "_in2"});
        auto& a_out = builder.add_access(block, "A");
        mlt_S7_t_in = &builder.add_computational_memlet(
            block, a_in, sub_t, "_in1", {symbolic::add(symbolic::mul(i, N), symbolic::add(i, j20))}, ptr_desc
        );
        builder.add_computational_memlet(block, tmp_in, sub_t, "_in2", {});
        mlt_S7_t_out = &builder.add_computational_memlet(
            block, sub_t, "_out", a_out, {symbolic::add(symbolic::mul(i, N), symbolic::add(i, j20))}, ptr_desc
        );
    }

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    auto fmt_subset = [](const data_flow::Subset& s) {
        std::string out = "[";
        for (size_t idx = 0; idx < s.size(); ++idx) {
            if (idx) {
                out += ", ";
            }
            out += SymEngine::str(*s.at(idx));
        }
        out += "]";
        return out;
    };
    auto get = [&](const char* label, const data_flow::Memlet* m) {
        auto* acc = analysis.access(*m);
        if (!acc) {
            std::cerr << "[BLOCKED-MLA-FAIL] " << label << " no access info\n";
        } else {
            std::cerr << "[BLOCKED-MLA] " << label << " -> " << fmt_subset(acc->min_subset) << "\n";
        }
        return acc;
    };

    auto* a_S1 = get("S1 A[i*N+k]", mlt_S1);
    auto* a_S2 = get("S2 A[k*N+j]", mlt_S2);
    auto* a_S3a = get("S3 A[i*N+j] (sub-in)", mlt_S3_in);
    auto* a_S3b = get("S3 A[i*N+j] (sub-out)", mlt_S3_out);
    auto* a_S4 = get("S4 A[j*N+j]", mlt_S4);
    auto* a_S5p = get("S5 A[i*N+k2] (in-panel)", mlt_S5_p);
    auto* a_S6p = get("S6 A[k2*N+(i+j2)] (in-panel)", mlt_S6_p);
    auto* a_S7p_in = get("S7 A[i*N+(i+j2)] in (in-panel)", mlt_S7_p_in);
    auto* a_S7p_out = get("S7 A[i*N+(i+j2)] out (in-panel)", mlt_S7_p_out);
    auto* a_S5t = get("S5 A[i*N+k2] (trailing)", mlt_S5_t);
    auto* a_S6t = get("S6 A[k2*N+(i+j20)] (trailing)", mlt_S6_t);
    auto* a_S7t_in = get("S7 A[i*N+(i+j20)] in (trailing)", mlt_S7_t_in);
    auto* a_S7t_out = get("S7 A[i*N+(i+j20)] out (trailing)", mlt_S7_t_out);

    auto check_2d = [](const memory::Access* acc,
                       const char* label,
                       const symbolic::Expression& d0,
                       const symbolic::Expression& d1) {
        ASSERT_NE(acc, nullptr) << label << " should delinearize";
        ASSERT_EQ(acc->min_subset.size(), 2u) << label;
        EXPECT_TRUE(symbolic::eq(acc->min_subset.at(0), d0))
            << label << " dim0 mismatch: got " << SymEngine::str(*acc->min_subset.at(0)) << " expected "
            << SymEngine::str(*d0);
        EXPECT_TRUE(symbolic::eq(acc->min_subset.at(1), d1))
            << label << " dim1 mismatch: got " << SymEngine::str(*acc->min_subset.at(1)) << " expected "
            << SymEngine::str(*d1);
    };

    check_2d(a_S1, "S1", i, k);
    check_2d(a_S2, "S2", k, j);
    check_2d(a_S3a, "S3 sub-in", i, j);
    check_2d(a_S3b, "S3 sub-out", i, j);
    check_2d(a_S4, "S4", j, j);
    check_2d(a_S5p, "S5 in-panel", i, k2);
    check_2d(a_S6p, "S6 in-panel", k2, symbolic::add(i, j2));
    check_2d(a_S7p_in, "S7 in-panel sub-in", i, symbolic::add(i, j2));
    check_2d(a_S7p_out, "S7 in-panel sub-out", i, symbolic::add(i, j2));
    check_2d(a_S5t, "S5 trailing", i, k2);
    check_2d(a_S6t, "S6 trailing", k2, symbolic::add(i, j20));
    check_2d(a_S7t_in, "S7 trailing sub-in", i, symbolic::add(i, j20));
    check_2d(a_S7t_out, "S7 trailing sub-out", i, symbolic::add(i, j20));
}

// =====================================================================
// Scope-generic API tests: tiles should also be queryable at non-loop
// control-flow scopes (root Sequence, IfElse, While).
// =====================================================================

TEST(MemoryLayoutAnalysisTest, ScopeAPI_RootSequence_SingleNestedLoop) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("N", index_type, true);
    builder.add_container("M", index_type, true);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("A", pointer_type, true);

    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");

    auto& outer_loop =
        builder.add_for(root, i, symbolic::Lt(i, N), symbolic::integer(0), symbolic::add(i, symbolic::one()));
    auto& inner_loop =
        builder
            .add_for(outer_loop.root(), j, symbolic::Lt(j, M), symbolic::integer(0), symbolic::add(j, symbolic::one()));

    auto& block = builder.add_block(inner_loop.root());
    auto& access_in = builder.add_access(block, "A");
    auto& access_out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    auto linearized = symbolic::add(symbolic::mul(i, M), j);
    builder.add_computational_memlet(block, access_in, tasklet, "_in", {linearized});
    builder.add_computational_memlet(block, tasklet, "_out", access_out, {linearized});

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    // Outer-loop tile is the established reference.
    auto* tile_outer = analysis.tile(outer_loop, "A");
    ASSERT_NE(tile_outer, nullptr);

    // Root sequence tile should exist (scope-generic API) and match the outer-loop tile,
    // because the outer loop is the only direct child carrying A accesses.
    auto* tile_root = analysis.tile(root, "A");
    ASSERT_NE(tile_root, nullptr);

    ASSERT_EQ(tile_root->min_subset.size(), tile_outer->min_subset.size());
    for (size_t d = 0; d < tile_outer->min_subset.size(); ++d) {
        EXPECT_TRUE(symbolic::eq(tile_root->min_subset.at(d), tile_outer->min_subset.at(d)));
        EXPECT_TRUE(symbolic::eq(tile_root->max_subset.at(d), tile_outer->max_subset.at(d)));
    }
}

TEST(MemoryLayoutAnalysisTest, ScopeAPI_RootSequence_TwoSiblingLoops) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("N", index_type, true);
    builder.add_container("M", index_type, true);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("i2", index_type);
    builder.add_container("j2", index_type);
    builder.add_container("A", pointer_type, true);

    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto i2 = symbolic::symbol("i2");
    auto j2 = symbolic::symbol("j2");

    // First nest: writes A[i*M + j] for i in [0, N), j in [0, M)
    {
        auto& loop_i =
            builder.add_for(root, i, symbolic::Lt(i, N), symbolic::integer(0), symbolic::add(i, symbolic::one()));
        auto& loop_j =
            builder
                .add_for(loop_i.root(), j, symbolic::Lt(j, M), symbolic::integer(0), symbolic::add(j, symbolic::one()));
        auto& block = builder.add_block(loop_j.root());
        auto& a_in = builder.add_access(block, "A");
        auto& a_out = builder.add_access(block, "A");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        auto idx = symbolic::add(symbolic::mul(i, M), j);
        builder.add_computational_memlet(block, a_in, tasklet, "_in", {idx});
        builder.add_computational_memlet(block, tasklet, "_out", a_out, {idx});
    }
    // Second nest: writes A[i2*M + j2] for i2 in [0, N), j2 in [0, M) (independent indvars)
    {
        auto& loop_i =
            builder.add_for(root, i2, symbolic::Lt(i2, N), symbolic::integer(0), symbolic::add(i2, symbolic::one()));
        auto& loop_j =
            builder
                .add_for(loop_i.root(), j2, symbolic::Lt(j2, M), symbolic::integer(0), symbolic::add(j2, symbolic::one()));
        auto& block = builder.add_block(loop_j.root());
        auto& a_in = builder.add_access(block, "A");
        auto& a_out = builder.add_access(block, "A");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        auto idx = symbolic::add(symbolic::mul(i2, M), j2);
        builder.add_computational_memlet(block, a_in, tasklet, "_in", {idx});
        builder.add_computational_memlet(block, tasklet, "_out", a_out, {idx});
    }

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    // Root sequence tile should exist and union both child loop tiles. Each loop
    // covers [0..N-1, 0..M-1], so the union is identical.
    auto* tile_root = analysis.tile(root, "A");
    ASSERT_NE(tile_root, nullptr);

    ASSERT_EQ(tile_root->min_subset.size(), 2u);
    EXPECT_TRUE(symbolic::eq(tile_root->min_subset.at(0), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_root->min_subset.at(1), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_root->max_subset.at(0), symbolic::sub(N, symbolic::one())));
    EXPECT_TRUE(symbolic::eq(tile_root->max_subset.at(1), symbolic::sub(M, symbolic::one())));
}

TEST(MemoryLayoutAnalysisTest, ScopeAPI_IfElse_BothBranches) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("N", index_type, true);
    builder.add_container("M", index_type, true);
    builder.add_container("cond", index_type, true);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("A", pointer_type, true);

    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    auto cond = symbolic::symbol("cond");
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");

    auto& if_else = builder.add_if_else(root);
    auto& branch_true = builder.add_case(if_else, symbolic::Eq(cond, symbolic::zero()));
    auto& branch_false = builder.add_case(if_else, symbolic::Ne(cond, symbolic::zero()));

    auto build_nest = [&](structured_control_flow::Sequence& parent) {
        auto& loop_i =
            builder.add_for(parent, i, symbolic::Lt(i, N), symbolic::integer(0), symbolic::add(i, symbolic::one()));
        auto& loop_j =
            builder
                .add_for(loop_i.root(), j, symbolic::Lt(j, M), symbolic::integer(0), symbolic::add(j, symbolic::one()));
        auto& block = builder.add_block(loop_j.root());
        auto& a_in = builder.add_access(block, "A");
        auto& a_out = builder.add_access(block, "A");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        auto idx = symbolic::add(symbolic::mul(i, M), j);
        builder.add_computational_memlet(block, a_in, tasklet, "_in", {idx});
        builder.add_computational_memlet(block, tasklet, "_out", a_out, {idx});
        return &loop_i;
    };

    build_nest(branch_true);
    build_nest(branch_false);

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    // Each branch sequence has its own tile.
    auto* tile_branch_true = analysis.tile(branch_true, "A");
    ASSERT_NE(tile_branch_true, nullptr);
    auto* tile_branch_false = analysis.tile(branch_false, "A");
    ASSERT_NE(tile_branch_false, nullptr);

    // The IfElse scope tile unions both branches; bounds match either branch (identical here).
    auto* tile_ife = analysis.tile(if_else, "A");
    ASSERT_NE(tile_ife, nullptr);

    ASSERT_EQ(tile_ife->min_subset.size(), 2u);
    EXPECT_TRUE(symbolic::eq(tile_ife->min_subset.at(0), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_ife->min_subset.at(1), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_ife->max_subset.at(0), symbolic::sub(N, symbolic::one())));
    EXPECT_TRUE(symbolic::eq(tile_ife->max_subset.at(1), symbolic::sub(M, symbolic::one())));

    // Root sequence picks up the IfElse contribution.
    auto* tile_root = analysis.tile(root, "A");
    ASSERT_NE(tile_root, nullptr);
    ASSERT_EQ(tile_root->min_subset.size(), 2u);
    EXPECT_TRUE(symbolic::eq(tile_root->min_subset.at(0), tile_ife->min_subset.at(0)));
    EXPECT_TRUE(symbolic::eq(tile_root->max_subset.at(0), tile_ife->max_subset.at(0)));
}

TEST(MemoryLayoutAnalysisTest, ScopeAPI_While_PassThrough) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("N", index_type, true);
    builder.add_container("M", index_type, true);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("A", pointer_type, true);

    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");

    auto& while_loop = builder.add_while(root);

    auto& loop_i =
        builder
            .add_for(while_loop.root(), i, symbolic::Lt(i, N), symbolic::integer(0), symbolic::add(i, symbolic::one()));
    auto& loop_j =
        builder.add_for(loop_i.root(), j, symbolic::Lt(j, M), symbolic::integer(0), symbolic::add(j, symbolic::one()));

    auto& block = builder.add_block(loop_j.root());
    auto& a_in = builder.add_access(block, "A");
    auto& a_out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    auto idx = symbolic::add(symbolic::mul(i, M), j);
    builder.add_computational_memlet(block, a_in, tasklet, "_in", {idx});
    builder.add_computational_memlet(block, tasklet, "_out", a_out, {idx});

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    auto* tile_body = analysis.tile(while_loop.root(), "A");
    ASSERT_NE(tile_body, nullptr);

    // While scope tile should equal its body sequence tile.
    auto* tile_while = analysis.tile(while_loop, "A");
    ASSERT_NE(tile_while, nullptr);

    ASSERT_EQ(tile_while->min_subset.size(), tile_body->min_subset.size());
    for (size_t d = 0; d < tile_body->min_subset.size(); ++d) {
        EXPECT_TRUE(symbolic::eq(tile_while->min_subset.at(d), tile_body->min_subset.at(d)));
        EXPECT_TRUE(symbolic::eq(tile_while->max_subset.at(d), tile_body->max_subset.at(d)));
    }
}

TEST(MemoryLayoutAnalysisTest, ScopeAPI_TileGroups_NonLoopScope) {
    // Stencil-like pattern with constant-offset bases should produce a merged
    // tile group not only at the loop level but also at the enclosing scope.
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Pointer pointer_type(scalar_type);
    builder.add_container("N", index_type, true);
    builder.add_container("M", index_type, true);
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("A", pointer_type, true);

    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");

    auto& loop_i = builder.add_for(
        root, i, symbolic::Lt(i, symbolic::sub(N, symbolic::one())), symbolic::one(), symbolic::add(i, symbolic::one())
    );
    auto& loop_j = builder.add_for(
        loop_i.root(),
        j,
        symbolic::Lt(j, symbolic::sub(M, symbolic::one())),
        symbolic::one(),
        symbolic::add(j, symbolic::one())
    );

    // Two reads of A with constant-offset bases: A[i*M + j] and A[i*M + (j+1)]
    auto& block = builder.add_block(loop_j.root());
    auto& a_c = builder.add_access(block, "A");
    auto& a_r = builder.add_access(block, "A");
    auto& a_out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_inc", "_inr"});
    auto idx_c = symbolic::add(symbolic::mul(i, M), j);
    auto idx_r = symbolic::add(symbolic::mul(i, M), symbolic::add(j, symbolic::one()));
    builder.add_computational_memlet(block, a_c, tasklet, "_inc", {idx_c});
    builder.add_computational_memlet(block, a_r, tasklet, "_inr", {idx_r});
    builder.add_computational_memlet(block, tasklet, "_out", a_out, {idx_c});

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    // Loop-level groups: stencil bases merge into one group at the j-loop level.
    auto* groups_j = analysis.tile_groups(loop_j, "A");
    ASSERT_NE(groups_j, nullptr);

    // The root sequence should also expose tile groups for A (propagated upward).
    auto* groups_root = analysis.tile_groups(root, "A");
    ASSERT_NE(groups_root, nullptr);
    EXPECT_FALSE(groups_root->empty());
}

// Reproduces the structure LoopTiling produces for a two-level-tiled 2D map: each
// of i, j is tiled twice, giving 6 stepped/offset loops
//   i_t0[0,N) step T1 -> i_t1[i_t0,i_t0+T1) step T2 -> i[i_t1,i_t1+T2) step 1
// (same for j), with row-major access A[i*N + j]. The per-level tiles walking from
// the innermost loop outward SHOULD have constant extents equal to the tile sizes
// (T2 at the register level, T1 at the thread level) with only the grid level
// spanning the full symbolic N. This pins down where extents_approx() diverges to
// a symbolic over-approximation (the extreme-value bounding under-substitutes the
// tight tile bounds).
TEST(MemoryLayoutAnalysisTest, TwoLevelTiled2D_ExtentDivergence) {
    builder::StructuredSDFGBuilder builder("tiled2d", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar idx(types::PrimitiveType::Int64);
    types::Scalar f(types::PrimitiveType::Float);
    types::Pointer ptr(f);
    builder.add_container("N", idx, true);
    for (const char* nm : {"i_t0", "i_t1", "i", "j_t0", "j_t1", "j"}) {
        builder.add_container(nm, idx);
    }
    builder.add_container("A", ptr, true);

    auto N = symbolic::symbol("N");
    const int64_t T1 = 128; // grid tile (CY*TY)
    const int64_t T2 = 8; // thread/register tile (CY)
    auto T1e = symbolic::integer(T1);
    auto T2e = symbolic::integer(T2);
    auto it0 = symbolic::symbol("i_t0"), it1 = symbolic::symbol("i_t1"), i = symbolic::symbol("i");
    auto jt0 = symbolic::symbol("j_t0"), jt1 = symbolic::symbol("j_t1"), j = symbolic::symbol("j");

    // i tiled twice (outer step T, inner init = outer indvar, cond And(< outer+T, < original)).
    auto& L_it0 = builder.add_map(
        root, it0, symbolic::Lt(it0, N), symbolic::zero(), symbolic::add(it0, T1e), ScheduleType_Sequential::create()
    );
    auto& L_it1 = builder.add_map(
        L_it0.root(),
        it1,
        symbolic::And(symbolic::Lt(it1, symbolic::add(it0, T1e)), symbolic::Lt(it1, N)),
        it0,
        symbolic::add(it1, T2e),
        ScheduleType_Sequential::create()
    );
    auto& L_i = builder.add_map(
        L_it1.root(),
        i,
        symbolic::
            And(symbolic::And(symbolic::Lt(i, symbolic::add(it1, T2e)), symbolic::Lt(i, symbolic::add(it0, T1e))),
                symbolic::Lt(i, N)),
        it1,
        symbolic::add(i, symbolic::one()),
        ScheduleType_Sequential::create()
    );
    // j tiled twice, nested inside i.
    auto& L_jt0 = builder.add_map(
        L_i.root(),
        jt0,
        symbolic::Lt(jt0, N),
        symbolic::zero(),
        symbolic::add(jt0, T1e),
        ScheduleType_Sequential::create()
    );
    auto& L_jt1 = builder.add_map(
        L_jt0.root(),
        jt1,
        symbolic::And(symbolic::Lt(jt1, symbolic::add(jt0, T1e)), symbolic::Lt(jt1, N)),
        jt0,
        symbolic::add(jt1, T2e),
        ScheduleType_Sequential::create()
    );
    auto& L_j = builder.add_map(
        L_jt1.root(),
        j,
        symbolic::
            And(symbolic::And(symbolic::Lt(j, symbolic::add(jt1, T2e)), symbolic::Lt(j, symbolic::add(jt0, T1e))),
                symbolic::Lt(j, N)),
        jt1,
        symbolic::add(j, symbolic::one()),
        ScheduleType_Sequential::create()
    );

    // Row-major A[i*N + j].
    auto& block = builder.add_block(L_j.root());
    auto& a_in = builder.add_access(block, "A");
    auto& a_out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    auto lin = symbolic::add(symbolic::mul(i, N), j);
    builder.add_computational_memlet(block, a_in, tasklet, "_in", {lin});
    builder.add_computational_memlet(block, tasklet, "_out", a_out, {lin});

    analysis::AnalysisManager am(sdfg);
    auto& mla = am.get<memory::LayoutAnalysis>();

    auto dump = [&](const char* name, structured_control_flow::StructuredLoop& L) -> const memory::Access* {
        const memory::Access* tl = mla.tile(L, "A");
        std::cout << "tile(" << name << ") extents_approx = [";
        if (tl) {
            for (auto& e : tl->extents_approx()) {
                std::cout << (e.is_null() ? std::string("null") : e->__str__()) << ", ";
            }
        } else {
            std::cout << "<null tile>";
        }
        std::cout << "]" << std::endl;
        return tl;
    };

    // Bottom-to-top. dim 0 = row (i), dim 1 = col (j).
    const memory::Access* t_j = dump("j", L_j);
    ASSERT_NE(t_j, nullptr);
    ASSERT_EQ(t_j->extents_approx().size(), 2u);
    EXPECT_TRUE(symbolic::eq(t_j->extents_approx().at(1), T2e)) << "inner j col extent should be T2=8";

    const memory::Access* t_jt1 = dump("j_t1", L_jt1);
    ASSERT_NE(t_jt1, nullptr);
    EXPECT_TRUE(symbolic::eq(t_jt1->extents_approx().at(1), T1e)) << "j_t1 col extent should be T1=128";

    dump("j_t0", L_jt0); // grid level: expected to span the full symbolic N.

    const memory::Access* t_i = dump("i", L_i);
    ASSERT_NE(t_i, nullptr);
    EXPECT_TRUE(symbolic::eq(t_i->extents_approx().at(0), T2e)) << "inner i row extent should be T2=8";

    const memory::Access* t_it1 = dump("i_t1", L_it1);
    ASSERT_NE(t_it1, nullptr);
    EXPECT_TRUE(symbolic::eq(t_it1->extents_approx().at(0), T1e)) << "i_t1 row extent should be T1=128";

    dump("i_t0", L_it0); // grid level: expected to span the full symbolic N.
}

// Reproduces the structure AFTER LoopPeeling 0-bases the inner nest: the register
// loop `i` and reduction loop `k` become 0-based [0, T2) / [0, TK), and their tile
// offsets move from the loop BOUNDS into the SUBSET expression
//   A[(i + i_t1) * N + (k + k_t0)]
// where i_t1 (thread tile) and k_t0 (k panel) are enclosing stepped loops. The
// tile at the k loop SHOULD still be a constant [T2, TK] block (i_t1 and k_t0 held
// fixed as enclosing-loop indvars). If extents_approx() instead unfolds the full
// ranges of i_t1 / k_t0, it reproduces the whole-matrix symbolic blowup seen in the
// GEMM agent -- i.e. the offset-in-subset (peeled) form defeats the extreme-value
// substitution that the offset-in-bounds (tiled) form handles fine.
TEST(MemoryLayoutAnalysisTest, PeeledOffsetInSubset_ExtentDivergence) {
    builder::StructuredSDFGBuilder builder("peeled2d", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar idx(types::PrimitiveType::Int64);
    types::Scalar f(types::PrimitiveType::Float);
    types::Pointer ptr(f);
    builder.add_container("N", idx, true);
    for (const char* nm : {"i_t0", "i_t1", "k_t0", "k", "i"}) {
        builder.add_container(nm, idx);
    }
    builder.add_container("A", ptr, true);

    auto N = symbolic::symbol("N");
    const int64_t T1 = 128, T2 = 8, TK = 8;
    auto T1e = symbolic::integer(T1), T2e = symbolic::integer(T2), TKe = symbolic::integer(TK);
    auto it0 = symbolic::symbol("i_t0"), it1 = symbolic::symbol("i_t1");
    auto kt0 = symbolic::symbol("k_t0"), k = symbolic::symbol("k"), i = symbolic::symbol("i");

    // Enclosing stepped tile loops (as LoopTiling leaves them): i_t0 grid, i_t1 thread.
    auto& L_it0 = builder.add_map(
        root, it0, symbolic::Lt(it0, N), symbolic::zero(), symbolic::add(it0, T1e), ScheduleType_Sequential::create()
    );
    auto& L_it1 = builder.add_map(
        L_it0.root(),
        it1,
        symbolic::And(symbolic::Lt(it1, symbolic::add(it0, T1e)), symbolic::Lt(it1, N)),
        it0,
        symbolic::add(it1, T2e),
        ScheduleType_Sequential::create()
    );
    // k panel loop (kO), stepped by TK.
    auto& L_kt0 = builder.add_map(
        L_it1.root(),
        kt0,
        symbolic::Lt(kt0, N),
        symbolic::zero(),
        symbolic::add(kt0, TKe),
        ScheduleType_Sequential::create()
    );
    // Peeled 0-based reduction loop (kI) and register loop (iReg).
    auto& L_k = builder.add_map(
        L_kt0.root(),
        k,
        symbolic::Lt(k, TKe),
        symbolic::zero(),
        symbolic::add(k, symbolic::one()),
        ScheduleType_Sequential::create()
    );
    auto& L_i = builder.add_map(
        L_k.root(),
        i,
        symbolic::Lt(i, T2e),
        symbolic::zero(),
        symbolic::add(i, symbolic::one()),
        ScheduleType_Sequential::create()
    );

    // Offsets folded into the subset (as peeling produces): A[(i + i_t1) * N + (k + k_t0)].
    auto& block = builder.add_block(L_i.root());
    auto& a_in = builder.add_access(block, "A");
    auto& a_out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    auto row = symbolic::add(i, it1);
    auto col = symbolic::add(k, kt0);
    auto lin = symbolic::add(symbolic::mul(row, N), col);
    builder.add_computational_memlet(block, a_in, tasklet, "_in", {lin});
    builder.add_computational_memlet(block, tasklet, "_out", a_out, {lin});

    analysis::AnalysisManager am(sdfg);
    auto& mla = am.get<memory::LayoutAnalysis>();

    auto dump = [&](const char* name, structured_control_flow::StructuredLoop& L) -> const memory::Access* {
        const memory::Access* tl = mla.tile(L, "A");
        std::cout << "tile(" << name << ") extents_approx = [";
        if (tl) {
            for (auto& e : tl->extents_approx()) {
                std::cout << (e.is_null() ? std::string("null") : e->__str__()) << ", ";
            }
        } else {
            std::cout << "<null tile>";
        }
        std::cout << "]" << std::endl;
        return tl;
    };

    const memory::Access* t_i = dump("i (register)", L_i);
    const memory::Access* t_k = dump("k (reduction, localize here)", L_k);

    // The per-thread panel staged at the k loop must be a constant T2 x TK block.
    ASSERT_NE(t_k, nullptr);
    ASSERT_EQ(t_k->extents_approx().size(), 2u);
    EXPECT_TRUE(symbolic::eq(t_k->extents_approx().at(0), T2e)) << "row (i) extent should be T2=8";
    EXPECT_TRUE(symbolic::eq(t_k->extents_approx().at(1), TKe)) << "col (k) extent should be TK=8";
    (void) t_i;
}

// As PeeledOffsetInSubset, but the body is wrapped in the boundary predicate that
// predicate-peeling emits: if (i + i_t1 < N && k + k_t0 < N) { ... }. The branch-
// condition-aware AssumptionsAnalysis feeds `i + i_t1 < N` / `k + k_t0 < N` into the
// extreme-value bounding, which then bounds the access by the full symbolic N
// instead of the tight tile size -- reproducing the whole-matrix symbolic extents
// that make is_constant_bounded() reject the GEMM tile. This is the divergence
// point: the guard's `< N` upper bound is looser than the enclosing tile bound and
// wins, so the substitution needs to prefer the tighter tile-derived bound.
TEST(MemoryLayoutAnalysisTest, PeeledWithBoundaryGuard_ExtentDivergence) {
    builder::StructuredSDFGBuilder builder("peeled_guard", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar idx(types::PrimitiveType::Int64);
    types::Scalar f(types::PrimitiveType::Float);
    types::Pointer ptr(f);
    builder.add_container("N", idx, true);
    for (const char* nm : {"i_t0", "i_t1", "k_t0", "k", "i"}) {
        builder.add_container(nm, idx);
    }
    builder.add_container("A", ptr, true);

    auto N = symbolic::symbol("N");
    const int64_t T1 = 128, T2 = 8, TK = 8;
    auto T1e = symbolic::integer(T1), T2e = symbolic::integer(T2), TKe = symbolic::integer(TK);
    auto it0 = symbolic::symbol("i_t0"), it1 = symbolic::symbol("i_t1");
    auto kt0 = symbolic::symbol("k_t0"), k = symbolic::symbol("k"), i = symbolic::symbol("i");

    auto& L_it0 = builder.add_map(
        root, it0, symbolic::Lt(it0, N), symbolic::zero(), symbolic::add(it0, T1e), ScheduleType_Sequential::create()
    );
    auto& L_it1 = builder.add_map(
        L_it0.root(),
        it1,
        symbolic::And(symbolic::Lt(it1, symbolic::add(it0, T1e)), symbolic::Lt(it1, N)),
        it0,
        symbolic::add(it1, T2e),
        ScheduleType_Sequential::create()
    );
    auto& L_kt0 = builder.add_map(
        L_it1.root(),
        kt0,
        symbolic::Lt(kt0, N),
        symbolic::zero(),
        symbolic::add(kt0, TKe),
        ScheduleType_Sequential::create()
    );
    auto& L_k = builder.add_map(
        L_kt0.root(),
        k,
        symbolic::Lt(k, TKe),
        symbolic::zero(),
        symbolic::add(k, symbolic::one()),
        ScheduleType_Sequential::create()
    );
    auto& L_i = builder.add_map(
        L_k.root(),
        i,
        symbolic::Lt(i, T2e),
        symbolic::zero(),
        symbolic::add(i, symbolic::one()),
        ScheduleType_Sequential::create()
    );

    auto row = symbolic::add(i, it1);
    auto col = symbolic::add(k, kt0);
    // Predicate-peel boundary guard: if (i + i_t1 < N && k + k_t0 < N).
    auto& ife = builder.add_if_else(L_i.root());
    auto guard = symbolic::And(symbolic::Lt(row, N), symbolic::Lt(col, N));
    auto& taken = builder.add_case(ife, guard);

    auto& block = builder.add_block(taken);
    auto& a_in = builder.add_access(block, "A");
    auto& a_out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    auto lin = symbolic::add(symbolic::mul(row, N), col);
    builder.add_computational_memlet(block, a_in, tasklet, "_in", {lin});
    builder.add_computational_memlet(block, tasklet, "_out", a_out, {lin});

    analysis::AnalysisManager am(sdfg);
    auto& mla = am.get<memory::LayoutAnalysis>();

    const memory::Access* t_k = mla.tile(L_k, "A");
    std::cout << "tile(k) with guard extents_approx = [";
    if (t_k) {
        for (auto& e : t_k->extents_approx()) {
            std::cout << (e.is_null() ? std::string("null") : e->__str__()) << ", ";
        }
    }
    std::cout << "]" << std::endl;

    ASSERT_NE(t_k, nullptr);
    ASSERT_EQ(t_k->extents_approx().size(), 2u);
    EXPECT_TRUE(symbolic::eq(t_k->extents_approx().at(0), T2e)) << "row (i) extent should be T2=8 (tile bound, not N)";
    EXPECT_TRUE(symbolic::eq(t_k->extents_approx().at(1), TKe)) << "col (k) extent should be TK=8 (tile bound, not N)";
}

// A MatMul library node consumes its whole operands through empty-subset
// (bare-pointer) memlets. LayoutAnalysis asks the node for each operand's
// affine layout and exposes it as a bounded [0..shape-1] tile.
TEST(MemoryLayoutAnalysisTest, LibraryNode_MatMul_Operands) {
    builder::StructuredSDFGBuilder builder("mla_matmul", FunctionType_CPU);
    auto& sdfg = builder.subject();

    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer desc_ptr(desc);
    builder.add_container("a", desc_ptr, true);
    builder.add_container("b", desc_ptr, true);
    builder.add_container("y", desc_ptr, true);

    auto& block = builder.add_block(sdfg.root());
    auto& a_node = builder.add_access(block, "a");
    auto& b_node = builder.add_access(block, "b");
    auto& y_node = builder.add_access(block, "y");

    symbolic::MultiExpression shape_a = {symbolic::integer(4), symbolic::integer(8)}; // M=4, K=8
    symbolic::MultiExpression shape_b = {symbolic::integer(8), symbolic::integer(6)}; // K=8, N=6
    symbolic::MultiExpression shape_y = {symbolic::integer(4), symbolic::integer(6)};
    types::Tensor tensor_a(desc.primitive_type(), shape_a);
    types::Tensor tensor_b(desc.primitive_type(), shape_b);
    types::Tensor tensor_y(desc.primitive_type(), shape_y);

    auto& matmul = static_cast<math::tensor::MatMulNode&>(builder.add_library_node<math::tensor::MatMulNode>(
        block, DebugInfo(), math::tensor::TensorLayout(shape_a), math::tensor::TensorLayout(shape_b)
    ));
    auto& ml_a = builder.add_computational_memlet(block, a_node, matmul, "A", {}, tensor_a, block.debug_info());
    builder.add_computational_memlet(block, b_node, matmul, "B", {}, tensor_b, block.debug_info());
    builder.add_computational_memlet(block, y_node, matmul, "Y", {}, tensor_y, block.debug_info());

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    // access() reports the operand's consumed affine layout.
    auto* acc_a = analysis.access(ml_a);
    ASSERT_NE(acc_a, nullptr);
    ASSERT_EQ(acc_a->layout.shape().size(), 2u);
    EXPECT_TRUE(symbolic::eq(acc_a->layout.shape().at(0), symbolic::integer(4)));
    EXPECT_TRUE(symbolic::eq(acc_a->layout.shape().at(1), symbolic::integer(8)));
    EXPECT_TRUE(symbolic::eq(acc_a->layout.strides().at(0), symbolic::integer(8)));
    EXPECT_TRUE(symbolic::eq(acc_a->layout.strides().at(1), symbolic::integer(1)));
    EXPECT_TRUE(acc_a->first_dim_bounded);

    // tile() exposes the whole-operand bounding box [0..M-1] x [0..K-1].
    auto* tile_a = analysis.tile(block, "a");
    ASSERT_NE(tile_a, nullptr);
    ASSERT_EQ(tile_a->min_subset.size(), 2u);
    EXPECT_TRUE(symbolic::eq(tile_a->min_subset.at(0), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_a->min_subset.at(1), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_a->max_subset.at(0), symbolic::integer(3)));
    EXPECT_TRUE(symbolic::eq(tile_a->max_subset.at(1), symbolic::integer(7)));
    ASSERT_EQ(tile_a->extents_approx().size(), 2u);
    EXPECT_TRUE(symbolic::eq(tile_a->extents_approx().at(0), symbolic::integer(4)));
    EXPECT_TRUE(symbolic::eq(tile_a->extents_approx().at(1), symbolic::integer(8)));

    auto* tile_b = analysis.tile(block, "b");
    ASSERT_NE(tile_b, nullptr);
    EXPECT_TRUE(symbolic::eq(tile_b->max_subset.at(0), symbolic::integer(7)));
    EXPECT_TRUE(symbolic::eq(tile_b->max_subset.at(1), symbolic::integer(5)));

    // Y is the written operand; it is still consumed as a whole [M, N] tile.
    auto* tile_y = analysis.tile(block, "y");
    ASSERT_NE(tile_y, nullptr);
    EXPECT_TRUE(symbolic::eq(tile_y->max_subset.at(0), symbolic::integer(3)));
    EXPECT_TRUE(symbolic::eq(tile_y->max_subset.at(1), symbolic::integer(5)));

    // tile_groups() returns a single group carrying the operand's memlet.
    auto* groups_a = analysis.tile_groups(block, "a");
    ASSERT_NE(groups_a, nullptr);
    ASSERT_EQ(groups_a->size(), 1u);
    ASSERT_EQ(groups_a->at(0).memlets.size(), 1u);
    EXPECT_EQ(groups_a->at(0).memlets.at(0), &ml_a);
}

// A GEMM operand with a padded leading dimension (lda > k) is reported as a
// strided affine tile: shape [m, k] with row stride lda, not a flat span.
TEST(MemoryLayoutAnalysisTest, LibraryNode_GEMM_LeadingDimension) {
    builder::StructuredSDFGBuilder builder("mla_gemm", FunctionType_CPU);
    auto& sdfg = builder.subject();

    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer desc_ptr(desc);
    builder.add_container("A", desc_ptr, true);
    builder.add_container("B", desc_ptr, true);
    builder.add_container("C", desc_ptr, true);

    auto& block = builder.add_block(sdfg.root());
    auto& a_node = builder.add_access(block, "A");
    auto& b_node = builder.add_access(block, "B");
    auto& c_node = builder.add_access(block, "C");

    const int m = 4, n = 6, k = 8, lda = 16; // lda padded beyond k
    auto& gemm = static_cast<math::blas::GEMMNode&>(builder.add_library_node<math::blas::GEMMNode>(
        block,
        DebugInfo(),
        data_flow::ImplementationType_NONE,
        math::blas::BLAS_Precision::s,
        math::blas::BLAS_Layout::RowMajor,
        math::blas::BLAS_Transpose::No,
        math::blas::BLAS_Transpose::No,
        symbolic::integer(m),
        symbolic::integer(n),
        symbolic::integer(k),
        symbolic::integer(lda),
        symbolic::integer(n),
        symbolic::integer(n)
    ));

    auto& alpha = builder.add_constant(block, "1.0", desc);
    auto& beta = builder.add_constant(block, "0.0", desc);
    builder.add_computational_memlet(block, a_node, gemm, "__A", {}, desc_ptr);
    builder.add_computational_memlet(block, b_node, gemm, "__B", {}, desc_ptr);
    builder.add_computational_memlet(block, c_node, gemm, "__C", {}, desc_ptr);
    builder.add_computational_memlet(block, alpha, gemm, "__alpha", {}, desc);
    builder.add_computational_memlet(block, beta, gemm, "__beta", {}, desc);

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    auto* tile_a = analysis.tile(block, "A");
    ASSERT_NE(tile_a, nullptr);
    ASSERT_EQ(tile_a->layout.shape().size(), 2u);
    EXPECT_TRUE(symbolic::eq(tile_a->layout.shape().at(0), symbolic::integer(m)));
    EXPECT_TRUE(symbolic::eq(tile_a->layout.shape().at(1), symbolic::integer(k)));
    EXPECT_TRUE(symbolic::eq(tile_a->layout.strides().at(0), symbolic::integer(lda)));
    EXPECT_TRUE(symbolic::eq(tile_a->layout.strides().at(1), symbolic::integer(1)));
    EXPECT_TRUE(symbolic::eq(tile_a->max_subset.at(0), symbolic::integer(m - 1)));
    EXPECT_TRUE(symbolic::eq(tile_a->max_subset.at(1), symbolic::integer(k - 1)));

    auto* tile_c = analysis.tile(block, "C");
    ASSERT_NE(tile_c, nullptr);
    EXPECT_TRUE(symbolic::eq(tile_c->max_subset.at(0), symbolic::integer(m - 1)));
    EXPECT_TRUE(symbolic::eq(tile_c->max_subset.at(1), symbolic::integer(n - 1)));
}

// A whole-operand tile is loop-invariant, so it propagates up to enclosing loop
// scopes — the tile a later LocalStorage would query.
TEST(MemoryLayoutAnalysisTest, LibraryNode_MatMul_InLoopPropagates) {
    builder::StructuredSDFGBuilder builder("mla_matmul_loop", FunctionType_CPU);
    auto& sdfg = builder.subject();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer desc_ptr(desc);
    builder.add_container("t", index_type, true);
    builder.add_container("i", index_type);
    builder.add_container("a", desc_ptr, true);
    builder.add_container("b", desc_ptr, true);
    builder.add_container("y", desc_ptr, true);

    auto t = symbolic::symbol("t");
    auto i = symbolic::symbol("i");
    auto& loop =
        builder.add_for(sdfg.root(), i, symbolic::Lt(i, t), symbolic::integer(0), symbolic::add(i, symbolic::one()));
    auto& block = builder.add_block(loop.root());
    auto& a_node = builder.add_access(block, "a");
    auto& b_node = builder.add_access(block, "b");
    auto& y_node = builder.add_access(block, "y");

    symbolic::MultiExpression shape_a = {symbolic::integer(4), symbolic::integer(8)};
    symbolic::MultiExpression shape_b = {symbolic::integer(8), symbolic::integer(6)};
    symbolic::MultiExpression shape_y = {symbolic::integer(4), symbolic::integer(6)};
    types::Tensor tensor_a(desc.primitive_type(), shape_a);
    types::Tensor tensor_b(desc.primitive_type(), shape_b);
    types::Tensor tensor_y(desc.primitive_type(), shape_y);

    auto& matmul = static_cast<math::tensor::MatMulNode&>(builder.add_library_node<math::tensor::MatMulNode>(
        block, DebugInfo(), math::tensor::TensorLayout(shape_a), math::tensor::TensorLayout(shape_b)
    ));
    builder.add_computational_memlet(block, a_node, matmul, "A", {}, tensor_a, block.debug_info());
    builder.add_computational_memlet(block, b_node, matmul, "B", {}, tensor_b, block.debug_info());
    builder.add_computational_memlet(block, y_node, matmul, "Y", {}, tensor_y, block.debug_info());

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    auto* tile_a = analysis.tile(loop, "a");
    ASSERT_NE(tile_a, nullptr);
    ASSERT_EQ(tile_a->min_subset.size(), 2u);
    EXPECT_TRUE(symbolic::eq(tile_a->min_subset.at(0), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_a->max_subset.at(0), symbolic::integer(3)));
    EXPECT_TRUE(symbolic::eq(tile_a->max_subset.at(1), symbolic::integer(7)));
}

// A 16x16x16 MatMul whose operand layouts carry loop-variable offsets, swept by a
// 2x2 grid of output tiles (i1, j1 in {0,1}) to realize a full 32x32x16 matmul.
// MLA must partition each per-tile offset into its dimension bases and, after
// bounding the grid loops, recover the whole-operand footprint: A[32,16], B[16,32],
// Y[32,32].
TEST(MemoryLayoutAnalysisTest, LibraryNode_MatMul_TiledOverGrid) {
    builder::StructuredSDFGBuilder builder("mla_matmul_grid", FunctionType_CPU);
    auto& sdfg = builder.subject();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer desc_ptr(desc);
    builder.add_container("i1", index_type);
    builder.add_container("j1", index_type);
    builder.add_container("a", desc_ptr, true);
    builder.add_container("b", desc_ptr, true);
    builder.add_container("y", desc_ptr, true);

    auto i1 = symbolic::symbol("i1");
    auto j1 = symbolic::symbol("j1");

    // 2x2 grid of 16x16 output tiles.
    auto& i1_loop = builder.add_for(
        sdfg.root(), i1, symbolic::Lt(i1, symbolic::integer(2)), symbolic::integer(0), symbolic::add(i1, symbolic::one())
    );
    auto& j1_loop = builder.add_for(
        i1_loop.root(),
        j1,
        symbolic::Lt(j1, symbolic::integer(2)),
        symbolic::integer(0),
        symbolic::add(j1, symbolic::one())
    );
    auto& block = builder.add_block(j1_loop.root());
    auto& a_node = builder.add_access(block, "a");
    auto& b_node = builder.add_access(block, "b");
    auto& y_node = builder.add_access(block, "y");

    // A is 32x16 row-major (strides [16, 1]); the i1 row-tile offsets rows by 16*i1,
    // i.e. a flat offset of 256*i1.
    math::tensor::TensorLayout layout_a(
        {symbolic::integer(16), symbolic::integer(16)},
        {symbolic::integer(16), symbolic::integer(1)},
        symbolic::mul(symbolic::integer(256), i1)
    );
    // B is 16x32 row-major (strides [32, 1]); the j1 col-tile offsets cols by 16*j1.
    math::tensor::TensorLayout layout_b(
        {symbolic::integer(16), symbolic::integer(16)},
        {symbolic::integer(32), symbolic::integer(1)},
        symbolic::mul(symbolic::integer(16), j1)
    );
    // Y is 32x32 row-major (strides [32, 1]); offset by (16*i1) rows + (16*j1) cols.
    math::tensor::TensorLayout layout_y(
        {symbolic::integer(16), symbolic::integer(16)},
        {symbolic::integer(32), symbolic::integer(1)},
        symbolic::add(symbolic::mul(symbolic::integer(512), i1), symbolic::mul(symbolic::integer(16), j1))
    );

    auto& matmul = static_cast<math::tensor::MatMulNode&>(builder.add_library_node<math::tensor::MatMulNode>(
        block, DebugInfo(), layout_a, layout_b, math::tensor::QUANTIZATION_MATCH_INPUTS, &layout_y
    ));
    builder.add_computational_memlet(block, a_node, matmul, "A", {}, desc_ptr, block.debug_info());
    builder.add_computational_memlet(block, b_node, matmul, "B", {}, desc_ptr, block.debug_info());
    builder.add_computational_memlet(block, y_node, matmul, "Y", {}, desc_ptr, block.debug_info());

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    // Outer-loop tile spans the full 32x32x16 footprint of each operand.
    auto* tile_a = analysis.tile(i1_loop, "a");
    ASSERT_NE(tile_a, nullptr);
    ASSERT_EQ(tile_a->min_subset.size(), 2u);
    EXPECT_TRUE(symbolic::eq(tile_a->min_subset.at(0), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_a->min_subset.at(1), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_a->max_subset.at(0), symbolic::integer(31)));
    EXPECT_TRUE(symbolic::eq(tile_a->max_subset.at(1), symbolic::integer(15)));
    auto ext_a = tile_a->extents_approx();
    EXPECT_TRUE(symbolic::eq(ext_a.at(0), symbolic::integer(32)));
    EXPECT_TRUE(symbolic::eq(ext_a.at(1), symbolic::integer(16)));

    auto* tile_b = analysis.tile(i1_loop, "b");
    ASSERT_NE(tile_b, nullptr);
    EXPECT_TRUE(symbolic::eq(tile_b->min_subset.at(0), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_b->min_subset.at(1), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_b->max_subset.at(0), symbolic::integer(15)));
    EXPECT_TRUE(symbolic::eq(tile_b->max_subset.at(1), symbolic::integer(31)));
    auto ext_b = tile_b->extents_approx();
    EXPECT_TRUE(symbolic::eq(ext_b.at(0), symbolic::integer(16)));
    EXPECT_TRUE(symbolic::eq(ext_b.at(1), symbolic::integer(32)));

    auto* tile_y = analysis.tile(i1_loop, "y");
    ASSERT_NE(tile_y, nullptr);
    EXPECT_TRUE(symbolic::eq(tile_y->min_subset.at(0), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_y->min_subset.at(1), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_y->max_subset.at(0), symbolic::integer(31)));
    EXPECT_TRUE(symbolic::eq(tile_y->max_subset.at(1), symbolic::integer(31)));
    auto ext_y = tile_y->extents_approx();
    EXPECT_TRUE(symbolic::eq(ext_y.at(0), symbolic::integer(32)));
    EXPECT_TRUE(symbolic::eq(ext_y.at(1), symbolic::integer(32)));
}

// Same 32x32x16 matmul, but the 2x2 tile grid is driven by a GPU block whose thread
// extents exceed the tile grid: 64 threads in x, 2 in y, with 32 threads cooperating
// on one 16x16 tile. The column tile index is therefore `block_x / 32` (an integer
// floor-division) and the row tile index is `block_y`. The idiv in the operand
// offsets is the case MLA must still bound: block_x in [0, 64) gives block_x/32 in
// {0, 1}, so the full 32x32 footprint must still be recovered.
TEST(MemoryLayoutAnalysisTest, LibraryNode_MatMul_GpuThreadsShareTile_Idiv) {
    builder::StructuredSDFGBuilder builder("mla_matmul_idiv", FunctionType_CPU);
    auto& sdfg = builder.subject();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer desc_ptr(desc);
    builder.add_container("block_x", index_type);
    builder.add_container("block_y", index_type);
    builder.add_container("a", desc_ptr, true);
    builder.add_container("b", desc_ptr, true);
    builder.add_container("y", desc_ptr, true);

    auto block_x = symbolic::symbol("block_x");
    auto block_y = symbolic::symbol("block_y");

    // GPU block: 64 threads in x (32 cooperate per tile -> 2 col tiles), 2 in y.
    // Modeled with bounded maps; only the indvar ranges matter to MLA.
    auto& bx_loop = builder.add_map(
        sdfg.root(),
        block_x,
        symbolic::Lt(block_x, symbolic::integer(64)),
        symbolic::zero(),
        symbolic::add(block_x, symbolic::one()),
        ScheduleType_Sequential::create()
    );
    auto& by_loop = builder.add_map(
        bx_loop.root(),
        block_y,
        symbolic::Lt(block_y, symbolic::integer(2)),
        symbolic::zero(),
        symbolic::add(block_y, symbolic::one()),
        ScheduleType_Sequential::create()
    );
    auto& block = builder.add_block(by_loop.root());
    auto& a_node = builder.add_access(block, "a");
    auto& b_node = builder.add_access(block, "b");
    auto& y_node = builder.add_access(block, "y");

    auto col_tile = symbolic::div(block_x, symbolic::integer(32)); // block_x / 32 -> {0, 1}
    auto row_tile = block_y; // {0, 1}

    // A 32x16: row tile offsets rows by 16*row_tile -> flat 256*row_tile.
    math::tensor::TensorLayout layout_a(
        {symbolic::integer(16), symbolic::integer(16)},
        {symbolic::integer(16), symbolic::integer(1)},
        symbolic::mul(symbolic::integer(256), row_tile)
    );
    // B 16x32: col tile offsets cols by 16*col_tile (carries the idiv).
    math::tensor::TensorLayout layout_b(
        {symbolic::integer(16), symbolic::integer(16)},
        {symbolic::integer(32), symbolic::integer(1)},
        symbolic::mul(symbolic::integer(16), col_tile)
    );
    // Y 32x32: (16*row_tile) rows + (16*col_tile) cols.
    math::tensor::TensorLayout layout_y(
        {symbolic::integer(16), symbolic::integer(16)},
        {symbolic::integer(32), symbolic::integer(1)},
        symbolic::add(symbolic::mul(symbolic::integer(512), row_tile), symbolic::mul(symbolic::integer(16), col_tile))
    );

    auto& matmul = static_cast<math::tensor::MatMulNode&>(builder.add_library_node<math::tensor::MatMulNode>(
        block, DebugInfo(), layout_a, layout_b, math::tensor::QUANTIZATION_MATCH_INPUTS, &layout_y
    ));
    builder.add_computational_memlet(block, a_node, matmul, "A", {}, desc_ptr, block.debug_info());
    builder.add_computational_memlet(block, b_node, matmul, "B", {}, desc_ptr, block.debug_info());
    builder.add_computational_memlet(block, y_node, matmul, "Y", {}, desc_ptr, block.debug_info());

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();

    // A depends only on block_y: full 32x16.
    auto* tile_a = analysis.tile(bx_loop, "a");
    ASSERT_NE(tile_a, nullptr);
    EXPECT_TRUE(symbolic::eq(tile_a->max_subset.at(0), symbolic::integer(31)));
    EXPECT_TRUE(symbolic::eq(tile_a->max_subset.at(1), symbolic::integer(15)));

    // B carries the idiv on block_x: block_x/32 in {0,1} must bound cols to [0, 31].
    auto* tile_b = analysis.tile(bx_loop, "b");
    ASSERT_NE(tile_b, nullptr);
    EXPECT_TRUE(symbolic::eq(tile_b->min_subset.at(0), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_b->min_subset.at(1), symbolic::zero()));
    EXPECT_TRUE(symbolic::eq(tile_b->max_subset.at(0), symbolic::integer(15)));
    EXPECT_TRUE(symbolic::eq(tile_b->max_subset.at(1), symbolic::integer(31)));
    auto ext_b = tile_b->extents_approx();
    EXPECT_TRUE(symbolic::eq(ext_b.at(0), symbolic::integer(16)));
    EXPECT_TRUE(symbolic::eq(ext_b.at(1), symbolic::integer(32)));

    // Y carries the idiv on block_x and the offset on block_y: full 32x32.
    auto* tile_y = analysis.tile(bx_loop, "y");
    ASSERT_NE(tile_y, nullptr);
    EXPECT_TRUE(symbolic::eq(tile_y->max_subset.at(0), symbolic::integer(31)));
    EXPECT_TRUE(symbolic::eq(tile_y->max_subset.at(1), symbolic::integer(31)));
    auto ext_y = tile_y->extents_approx();
    EXPECT_TRUE(symbolic::eq(ext_y.at(0), symbolic::integer(32)));
    EXPECT_TRUE(symbolic::eq(ext_y.at(1), symbolic::integer(32)));
}

// Accesses beside inner loops belong to the outer tile too, as in polybench correlation:
//   for i < 7: { C[i][i] = 1; for j in [i+1, 8): { for k < 4: C[i][j] = 1; C[j][i] = 1; } }
TEST(MemoryLayoutAnalysisTest, TileIncludesAccessesBesideInnerLoops) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& root = builder.subject().root();

    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Double);
    types::Array row_type(scalar_type, symbolic::integer(8));
    types::Pointer pointer_type(row_type);
    for (auto* name : {"i", "j", "k"}) {
        builder.add_container(name, index_type);
    }
    builder.add_container("C", pointer_type, true);

    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto k = symbolic::symbol("k");
    auto one = symbolic::one();
    auto assign_one = [&](structured_control_flow::Sequence& seq, data_flow::Subset subset) {
        auto& block = builder.add_block(seq);
        auto& out = builder.add_access(block, "C");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"1.0"});
        builder.add_computational_memlet(block, tasklet, "_out", out, subset);
    };

    auto& loop_i =
        builder.add_for(root, i, symbolic::Lt(i, symbolic::integer(7)), symbolic::zero(), symbolic::add(i, one));
    assign_one(loop_i.root(), {i, i});
    auto& loop_j = builder.add_for(
        loop_i.root(), j, symbolic::Lt(j, symbolic::integer(8)), symbolic::add(i, one), symbolic::add(j, one)
    );
    auto& loop_k =
        builder
            .add_for(loop_j.root(), k, symbolic::Lt(k, symbolic::integer(4)), symbolic::zero(), symbolic::add(k, one));
    assign_one(loop_k.root(), {i, j});
    assign_one(loop_j.root(), {j, i});

    analysis::AnalysisManager analysis_manager(builder.subject());
    auto& analysis = analysis_manager.get<memory::LayoutAnalysis>();
    auto* tile = analysis.tile(loop_i, "C");
    ASSERT_NE(tile, nullptr);
    auto range = tile->contiguous_range();
    ASSERT_FALSE(range.first.is_null());
    ASSERT_FALSE(range.second.is_null());
    // From C[0][0] (the diagonal) to at least C[7][6] (row 7 is only written transposed).
    EXPECT_TRUE(symbolic::eq(range.first, symbolic::zero()));
    EXPECT_TRUE(SymEngine::is_a<SymEngine::Integer>(*range.second));
    EXPECT_GE(SymEngine::rcp_static_cast<const SymEngine::Integer>(range.second)->as_int(), 7 * 8 + 6);
}

// for i < 4: for j < 8: x = L[i][j], L a local float[4][8]: the layout has both dimensions.
TEST(MemoryLayoutAnalysisTest, NestedArrayKeepsInnerDimensions) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar scalar_type(types::PrimitiveType::Float);
    types::Array array_type(types::Array(scalar_type, symbolic::integer(8)), symbolic::integer(4));
    builder.add_container("i", index_type);
    builder.add_container("j", index_type);
    builder.add_container("L", array_type);
    builder.add_container("x", scalar_type);

    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto& loop_i = builder.add_for(
        sdfg.root(), i, symbolic::Lt(i, symbolic::integer(4)), symbolic::zero(), symbolic::add(i, symbolic::one())
    );
    auto& loop_j = builder.add_for(
        loop_i.root(), j, symbolic::Lt(j, symbolic::integer(8)), symbolic::zero(), symbolic::add(j, symbolic::one())
    );
    auto& block = builder.add_block(loop_j.root());
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    auto& read =
        builder.add_computational_memlet(block, builder.add_access(block, "L"), tasklet, "_in", {i, j}, array_type);
    builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, "x"), {});

    analysis::AnalysisManager analysis_manager(sdfg);
    auto* access = analysis_manager.get<memory::LayoutAnalysis>().access(read);
    ASSERT_NE(access, nullptr);
    ASSERT_EQ(access->layout.shape().size(), 2);
    EXPECT_TRUE(symbolic::eq(access->layout.shape().at(0), symbolic::integer(4)));
    EXPECT_TRUE(symbolic::eq(access->layout.shape().at(1), symbolic::integer(8)));
}

TEST(MemoryLayoutAnalysisTest, OpaquePointerAccessSkipped) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    types::Scalar index_type(types::PrimitiveType::Int64);
    builder.add_container("i", index_type);
    builder.add_container("A", types::Pointer(), true);
    builder.add_container("x", types::Scalar(types::PrimitiveType::Float));

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        sdfg.root(), i, symbolic::Lt(i, symbolic::integer(8)), symbolic::zero(), symbolic::add(i, symbolic::one())
    );
    auto& block = builder.add_block(loop.root());
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, builder.add_access(block, "A"), tasklet, "_in", {i}, types::Pointer());
    builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, "x"), {});

    // An access through an opaque pointer has no element layout; the analysis skips it.
    analysis::AnalysisManager analysis_manager(sdfg);
    auto& layout_analysis = analysis_manager.get<memory::LayoutAnalysis>();
    const memory::Access* tile = nullptr;
    EXPECT_NO_THROW(tile = layout_analysis.tile(loop, "A"));
    EXPECT_EQ(tile, nullptr);
}

TEST(MemoryLayoutAnalysisTest, OpaquePointerAccessPreventsTile) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    types::Scalar index_type(types::PrimitiveType::Int64);
    types::Scalar float_type(types::PrimitiveType::Float);
    builder.add_container("i", index_type);
    builder.add_container("A", types::Pointer(), true);
    builder.add_container("x", float_type);
    builder.add_container("y", float_type);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        sdfg.root(), i, symbolic::Lt(i, symbolic::integer(8)), symbolic::zero(), symbolic::add(i, symbolic::one())
    );
    auto& typed_block = builder.add_block(loop.root());
    auto& typed_tasklet = builder.add_tasklet(typed_block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(
        typed_block, builder.add_access(typed_block, "A"), typed_tasklet, "_in", {i}, types::Pointer(float_type)
    );
    builder.add_computational_memlet(typed_block, typed_tasklet, "_out", builder.add_access(typed_block, "x"), {});
    auto& opaque_block = builder.add_block(loop.root());
    auto& opaque_tasklet = builder.add_tasklet(opaque_block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(
        opaque_block, builder.add_access(opaque_block, "A"), opaque_tasklet, "_in", {i}, types::Pointer()
    );
    builder.add_computational_memlet(opaque_block, opaque_tasklet, "_out", builder.add_access(opaque_block, "y"), {});

    // The opaque access reads elements no recorded access describes, so a tile of the typed one would miss them.
    analysis::AnalysisManager analysis_manager(sdfg);
    auto& layout_analysis = analysis_manager.get<memory::LayoutAnalysis>();
    EXPECT_EQ(layout_analysis.tile(loop, "A"), nullptr);
}
