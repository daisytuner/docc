#include <gtest/gtest.h>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/codegen/language_extensions/c_language_extension.h"
#include "sdfg/data_flow/library_nodes/math/blas/batched_gemm_node.h"
#include "sdfg/data_flow/library_nodes/math/blas/dot_node.h"
#include "sdfg/data_flow/library_nodes/math/blas/gemm_node.h"
#include "sdfg/passes/expansion/library_node_expansion_pass.h"
#include "sdfg/targets/cuda/blas/gemm.h"
#include "sdfg/targets/cuda/cuda.h"
#include "sdfg/types/pointer.h"

using namespace sdfg;

TEST(CuBlasTest, DotNodeWithDataTransfers) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);

    auto& sdfg = builder.subject();

    auto n = symbolic::integer(10);
    auto stride_a = symbolic::integer(2);
    auto stride_b = symbolic::integer(2);

    types::Scalar desc(types::PrimitiveType::Double);
    types::Array array_desc(desc, n);

    builder.add_container("a", array_desc);
    builder.add_container("b", array_desc);
    builder.add_container("c", desc);

    auto& block = builder.add_block(sdfg.root());

    auto& a_node = builder.add_access(block, "a");
    auto& b_node = builder.add_access(block, "b");
    auto& c_node = builder.add_access(block, "c");

    auto& dot_node = static_cast<math::blas::DotNode&>(builder.add_library_node<math::blas::DotNode>(
        block,
        DebugInfo(),
        cuda::ImplementationType_CUDAWithTransfers,
        math::blas::BLAS_Precision::d,
        n,
        stride_a,
        stride_b
    ));

    builder.add_computational_memlet(block, a_node, dot_node, "__x", {symbolic::zero()}, array_desc, block.debug_info());
    builder.add_computational_memlet(block, b_node, dot_node, "__y", {symbolic::zero()}, array_desc, block.debug_info());
    builder.add_computational_memlet(block, dot_node, "__out", c_node, {}, desc, block.debug_info());

    EXPECT_EQ(block.dataflow().nodes().size(), 4);

    analysis::AnalysisManager analysis_manager(builder.subject());
    auto outcome = passes::expansion::expand_single_math_node(builder, analysis_manager, block, dot_node);
    EXPECT_TRUE(outcome.expanded);
    EXPECT_TRUE(outcome.block_removed);
}

TEST(CuBlasTest, DotNodeWithoutDataTransfers) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);

    auto& sdfg = builder.subject();

    auto n = symbolic::integer(10);
    auto stride_a = symbolic::integer(2);
    auto stride_b = symbolic::integer(2);

    types::Scalar desc(types::PrimitiveType::Double);
    types::Array array_desc(desc, n);

    builder.add_container("a", array_desc);
    builder.add_container("b", array_desc);
    builder.add_container("c", desc);

    auto& block = builder.add_block(sdfg.root());

    auto& a_node = builder.add_access(block, "a");
    auto& b_node = builder.add_access(block, "b");
    auto& c_node = builder.add_access(block, "c");

    auto& dot_node = static_cast<math::blas::DotNode&>(builder.add_library_node<math::blas::DotNode>(
        block,
        DebugInfo(),
        cuda::ImplementationType_CUDAWithoutTransfers,
        math::blas::BLAS_Precision::d,
        n,
        stride_a,
        stride_b
    ));

    builder.add_computational_memlet(block, a_node, dot_node, "__x", {symbolic::zero()}, array_desc, block.debug_info());
    builder.add_computational_memlet(block, b_node, dot_node, "__y", {symbolic::zero()}, array_desc, block.debug_info());
    builder.add_computational_memlet(block, dot_node, "__out", c_node, {}, desc, block.debug_info());

    EXPECT_EQ(block.dataflow().nodes().size(), 4);

    analysis::AnalysisManager analysis_manager(builder.subject());
    auto outcome = passes::expansion::expand_single_math_node(builder, analysis_manager, block, dot_node);
    EXPECT_TRUE(outcome.expanded);
    EXPECT_TRUE(outcome.block_removed);
}

TEST(CuBlasTest, GemmNodeWithDataTransfers) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);

    auto& sdfg = builder.subject();

    int dim_i = 10;
    int dim_j = 20;
    int dim_k = 30;

    // res: ixj, A: ixk, B: kxj

    types::Scalar desc(types::PrimitiveType::Float);
    types::Array arr_a_type(desc, symbolic::mul(symbolic::integer(dim_k), symbolic::integer(dim_i)));
    types::Array arr_b_type(desc, symbolic::mul(symbolic::integer(dim_j), symbolic::integer(dim_k)));
    types::Array arr_res_type(desc, symbolic::mul(symbolic::integer(dim_j), symbolic::integer(dim_i)));

    builder.add_container("arr_a", arr_a_type);
    builder.add_container("arr_b", arr_b_type);
    builder.add_container("output", arr_res_type);

    auto& block = builder.add_block(sdfg.root());

    auto& input_a_node = builder.add_access(block, "arr_a");
    auto& input_b_node = builder.add_access(block, "arr_b");
    auto c_var_name = "output";
    auto& dummy_input_node = builder.add_access(block, c_var_name);
    auto& gemm_node = static_cast<math::blas::GEMMNode&>(builder.add_library_node<math::blas::GEMMNode>(
        block,
        DebugInfo(),
        cuda::ImplementationType_CUDAWithTransfers,
        math::blas::BLAS_Precision::s,
        math::blas::BLAS_Layout::RowMajor,
        math::blas::BLAS_Transpose::No,
        math::blas::BLAS_Transpose::No,
        symbolic::integer(dim_i),
        symbolic::integer(dim_j),
        symbolic::integer(dim_k),
        symbolic::integer(dim_j), // lda
        symbolic::integer(dim_k), // ldb
        symbolic::integer(dim_j) // ldc
    ));

    auto& alpha_node = builder.add_constant(block, "2.0", desc);
    auto& beta_node = builder.add_constant(block, "1.0", desc);

    builder.add_computational_memlet(block, input_a_node, gemm_node, "__A", {symbolic::integer(0)}, arr_a_type);
    builder.add_computational_memlet(block, input_b_node, gemm_node, "__B", {symbolic::integer(0)}, arr_b_type);
    builder.add_computational_memlet(block, dummy_input_node, gemm_node, "__C", {symbolic::integer(0)}, arr_res_type);
    builder.add_computational_memlet(block, alpha_node, gemm_node, "__alpha", {}, desc);
    builder.add_computational_memlet(block, beta_node, gemm_node, "__beta", {}, desc);

    EXPECT_EQ(block.dataflow().nodes().size(), 6);

    builder.subject().validate();
    analysis::AnalysisManager analysis_manager(builder.subject());
    auto outcome = passes::expansion::expand_single_math_node(builder, analysis_manager, block, gemm_node);
    EXPECT_TRUE(outcome.expanded);
    EXPECT_TRUE(outcome.block_removed);
    builder.subject().validate();

    EXPECT_EQ(sdfg.root().size(), 1);
    auto new_sequence = dyn_cast<structured_control_flow::Sequence*>(&sdfg.root().at(0));
    EXPECT_NE(new_sequence, nullptr);
    // beta == 1: the init nest is skipped, leaving only the compute nest.
    ASSERT_EQ(new_sequence->size(), 1);

    auto comp_map_i = dyn_cast<structured_control_flow::Map*>(&new_sequence->at(0));
    ASSERT_NE(comp_map_i, nullptr);
    EXPECT_EQ(comp_map_i->root().size(), 1);

    auto comp_map_j = dyn_cast<structured_control_flow::Map*>(&comp_map_i->root().at(0));
    ASSERT_NE(comp_map_j, nullptr);
    EXPECT_EQ(comp_map_j->root().size(), 1);

    auto comp_for_k = dyn_cast<structured_control_flow::For*>(&comp_map_j->root().at(0));
    ASSERT_NE(comp_for_k, nullptr);
    EXPECT_EQ(comp_for_k->root().size(), 1);

    auto block_fma = dyn_cast<structured_control_flow::Block*>(&comp_for_k->root().at(0));
    ASSERT_NE(block_fma, nullptr);
    // alpha != 1: p = A[i,k] * B[k,j]; q = alpha * p; C[i,j] = q + C[i,j], fused by FMAFusionPass
    // (a, b, c_in, c_out, mul, prod, alpha, scale, product, add)
    EXPECT_EQ(block_fma->dataflow().nodes().size(), 10);

    data_flow::Tasklet* add_tasklet = nullptr;
    for (auto* tasklet : block_fma->dataflow().tasklets()) {
        if (tasklet->code() == data_flow::TaskletCode::fp_add) {
            add_tasklet = tasklet;
        }
    }
    ASSERT_NE(add_tasklet, nullptr);

    // The accumulating store writes back into C.
    auto& final_edge = *block_fma->dataflow().out_edges(*add_tasklet).begin();
    auto* final_access = dynamic_cast<data_flow::AccessNode*>(&final_edge.dst());
    EXPECT_NE(final_access, nullptr);
    EXPECT_EQ(final_access->data(), c_var_name);
}

TEST(CuBlasTest, GemmNodeWithoutDataTransfers) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);

    auto& sdfg = builder.subject();

    int dim_i = 10;
    int dim_j = 20;
    int dim_k = 30;

    // res: ixj, A: ixk, B: kxj

    types::Scalar desc(types::PrimitiveType::Float);
    types::Array arr_a_type(desc, symbolic::mul(symbolic::integer(dim_k), symbolic::integer(dim_i)));
    types::Array arr_b_type(desc, symbolic::mul(symbolic::integer(dim_j), symbolic::integer(dim_k)));
    types::Array arr_res_type(desc, symbolic::mul(symbolic::integer(dim_j), symbolic::integer(dim_i)));

    builder.add_container("arr_a", arr_a_type);
    builder.add_container("arr_b", arr_b_type);
    builder.add_container("output", arr_res_type);

    auto& block = builder.add_block(sdfg.root());

    auto& input_a_node = builder.add_access(block, "arr_a");
    auto& input_b_node = builder.add_access(block, "arr_b");
    auto c_var_name = "output";
    auto& dummy_input_node = builder.add_access(block, c_var_name);
    auto& gemm_node = static_cast<math::blas::GEMMNode&>(builder.add_library_node<math::blas::GEMMNode>(
        block,
        DebugInfo(),
        cuda::ImplementationType_CUDAWithoutTransfers,
        math::blas::BLAS_Precision::s,
        math::blas::BLAS_Layout::RowMajor,
        math::blas::BLAS_Transpose::No,
        math::blas::BLAS_Transpose::No,
        symbolic::integer(dim_i),
        symbolic::integer(dim_j),
        symbolic::integer(dim_k),
        symbolic::integer(dim_j), // lda
        symbolic::integer(dim_k), // ldb
        symbolic::integer(dim_j) // ldc
    ));

    auto& alpha_node = builder.add_constant(block, "2.0", desc);
    auto& beta_node = builder.add_constant(block, "1.0", desc);

    builder.add_computational_memlet(block, input_a_node, gemm_node, "__A", {symbolic::integer(0)}, arr_a_type);
    builder.add_computational_memlet(block, input_b_node, gemm_node, "__B", {symbolic::integer(0)}, arr_b_type);
    builder.add_computational_memlet(block, dummy_input_node, gemm_node, "__C", {symbolic::integer(0)}, arr_res_type);
    builder.add_computational_memlet(block, alpha_node, gemm_node, "__alpha", {}, desc);
    builder.add_computational_memlet(block, beta_node, gemm_node, "__beta", {}, desc);

    EXPECT_EQ(block.dataflow().nodes().size(), 6);

    builder.subject().validate();
    analysis::AnalysisManager analysis_manager(builder.subject());
    auto outcome = passes::expansion::expand_single_math_node(builder, analysis_manager, block, gemm_node);
    EXPECT_TRUE(outcome.expanded);
    EXPECT_TRUE(outcome.block_removed);
    builder.subject().validate();

    EXPECT_EQ(sdfg.root().size(), 1);
    auto new_sequence = dyn_cast<structured_control_flow::Sequence*>(&sdfg.root().at(0));
    EXPECT_NE(new_sequence, nullptr);
    // beta == 1: the init nest is skipped, leaving only the compute nest.
    ASSERT_EQ(new_sequence->size(), 1);

    auto comp_map_i = dyn_cast<structured_control_flow::Map*>(&new_sequence->at(0));
    ASSERT_NE(comp_map_i, nullptr);
    EXPECT_EQ(comp_map_i->root().size(), 1);

    auto comp_map_j = dyn_cast<structured_control_flow::Map*>(&comp_map_i->root().at(0));
    ASSERT_NE(comp_map_j, nullptr);
    EXPECT_EQ(comp_map_j->root().size(), 1);

    auto comp_for_k = dyn_cast<structured_control_flow::For*>(&comp_map_j->root().at(0));
    ASSERT_NE(comp_for_k, nullptr);
    EXPECT_EQ(comp_for_k->root().size(), 1);

    auto block_fma = dyn_cast<structured_control_flow::Block*>(&comp_for_k->root().at(0));
    ASSERT_NE(block_fma, nullptr);
    // alpha != 1: p = A[i,k] * B[k,j]; q = alpha * p; C[i,j] = q + C[i,j], fused by FMAFusionPass
    // (a, b, c_in, c_out, mul, prod, alpha, scale, product, add)
    EXPECT_EQ(block_fma->dataflow().nodes().size(), 10);

    data_flow::Tasklet* add_tasklet = nullptr;
    for (auto* tasklet : block_fma->dataflow().tasklets()) {
        if (tasklet->code() == data_flow::TaskletCode::fp_add) {
            add_tasklet = tasklet;
        }
    }
    ASSERT_NE(add_tasklet, nullptr);

    // The accumulating store writes back into C.
    auto& final_edge = *block_fma->dataflow().out_edges(*add_tasklet).begin();
    auto* final_access = dynamic_cast<data_flow::AccessNode*>(&final_edge.dst());
    EXPECT_NE(final_access, nullptr);
    EXPECT_EQ(final_access->data(), c_var_name);
}

TEST(CuBlasTest, BatchedGemmNodeWithDataTransfers) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);

    auto& sdfg = builder.subject();

    int dim_batch = 4;
    int dim_i = 10;
    int dim_j = 20;
    int dim_k = 30;

    types::Scalar desc(types::PrimitiveType::Float);
    types::Array arr_a_type(desc, symbolic::integer(dim_batch * dim_i * dim_k));
    types::Array arr_b_type(desc, symbolic::integer(dim_batch * dim_k * dim_j));
    types::Array arr_res_type(desc, symbolic::integer(dim_batch * dim_i * dim_j));

    builder.add_container("arr_a", arr_a_type);
    builder.add_container("arr_b", arr_b_type);
    builder.add_container("output", arr_res_type);

    auto& block = builder.add_block(sdfg.root());

    auto& input_a_node = builder.add_access(block, "arr_a");
    auto& input_b_node = builder.add_access(block, "arr_b");
    auto c_var_name = "output";
    auto& dummy_input_node = builder.add_access(block, c_var_name);
    auto& batched_gemm_node =
        static_cast<math::blas::BatchedGEMMNode&>(builder.add_library_node<math::blas::BatchedGEMMNode>(
            block,
            DebugInfo(),
            cuda::ImplementationType_CUDAWithTransfers,
            math::blas::BLAS_Precision::s,
            math::blas::BLAS_Layout::RowMajor,
            math::blas::BLAS_Transpose::No,
            math::blas::BLAS_Transpose::No,
            symbolic::integer(dim_batch),
            symbolic::integer(dim_i),
            symbolic::integer(dim_j),
            symbolic::integer(dim_k),
            symbolic::integer(dim_k), // lda
            symbolic::integer(dim_j), // ldb
            symbolic::integer(dim_j), // ldc
            symbolic::integer(dim_i * dim_k), // stride_a
            symbolic::integer(dim_k * dim_j), // stride_b
            symbolic::integer(dim_i * dim_j) // stride_c
        ));

    auto& alpha_node = builder.add_constant(block, "2.0", desc);
    auto& beta_node = builder.add_constant(block, "1.0", desc);

    builder.add_computational_memlet(block, input_a_node, batched_gemm_node, "__A", {symbolic::integer(0)}, arr_a_type);
    builder.add_computational_memlet(block, input_b_node, batched_gemm_node, "__B", {symbolic::integer(0)}, arr_b_type);
    builder
        .add_computational_memlet(block, dummy_input_node, batched_gemm_node, "__C", {symbolic::integer(0)}, arr_res_type);
    builder.add_computational_memlet(block, alpha_node, batched_gemm_node, "__alpha", {}, desc);
    builder.add_computational_memlet(block, beta_node, batched_gemm_node, "__beta", {}, desc);

    EXPECT_EQ(block.dataflow().nodes().size(), 6);

    builder.subject().validate();
    analysis::AnalysisManager analysis_manager(builder.subject());
    auto outcome = passes::expansion::expand_single_math_node(builder, analysis_manager, block, batched_gemm_node);
    EXPECT_TRUE(outcome.expanded);
    EXPECT_TRUE(outcome.block_removed);
    builder.subject().validate();

    // After expansion: root should contain a single sequence
    EXPECT_EQ(sdfg.root().size(), 1);
    auto new_sequence = dyn_cast<structured_control_flow::Sequence*>(&sdfg.root().at(0));
    EXPECT_NE(new_sequence, nullptr);

    // Outermost map is the batch loop
    auto batch_map = dyn_cast<structured_control_flow::Map*>(&new_sequence->at(0));
    EXPECT_NE(batch_map, nullptr);
    EXPECT_EQ(batch_map->root().size(), 1);

    // Inside batch loop: map for i dimension
    auto map_i = dyn_cast<structured_control_flow::Map*>(&batch_map->root().at(0));
    EXPECT_NE(map_i, nullptr);
    EXPECT_EQ(map_i->root().size(), 1);

    // Inside i loop: map for j dimension, containing init, k-loop, flush
    auto map_j = dyn_cast<structured_control_flow::Map*>(&map_i->root().at(0));
    EXPECT_NE(map_j, nullptr);
    EXPECT_EQ(map_j->root().size(), 3);

    // Init block
    auto block_init = dyn_cast<structured_control_flow::Block*>(&map_j->root().at(0));
    EXPECT_NE(block_init, nullptr);
    EXPECT_EQ(block_init->dataflow().nodes().size(), 3);
    auto init_tasklet = *block_init->dataflow().tasklets().begin();
    EXPECT_EQ(init_tasklet->code(), data_flow::TaskletCode::assign);

    // K-loop
    auto for_k = dyn_cast<structured_control_flow::For*>(&map_j->root().at(1));
    EXPECT_NE(for_k, nullptr);
    EXPECT_EQ(for_k->root().size(), 1);

    auto block_fma = dyn_cast<structured_control_flow::Block*>(&for_k->root().at(0));
    EXPECT_NE(block_fma, nullptr);
    // sum = A * B + sum as a multiplication and an addition, fused by FMAFusionPass
    EXPECT_EQ(block_fma->dataflow().nodes().size(), 7);
    EXPECT_EQ(block_fma->dataflow().tasklets().size(), 2);

    // Flush block
    auto block_flush = dyn_cast<structured_control_flow::Block*>(&map_j->root().at(2));
    EXPECT_NE(block_flush, nullptr);
    EXPECT_EQ(block_flush->dataflow().nodes().size(), 10);
    auto flush_tasklets = block_flush->dataflow().tasklets();
    EXPECT_EQ(flush_tasklets.size(), 3);
    for (auto* t : flush_tasklets) {
        if (t->code() == data_flow::TaskletCode::fp_add) {
            EXPECT_EQ(t->output(), "_out");
            auto& final_edge = *block_flush->dataflow().out_edges(*t).begin();
            auto* final_access = dynamic_cast<data_flow::AccessNode*>(&final_edge.dst());
            EXPECT_NE(final_access, nullptr);
            EXPECT_EQ(final_access->data(), c_var_name);
        }
    }
}

TEST(CuBlasTest, BatchedGemmNodeWithoutDataTransfers) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);

    auto& sdfg = builder.subject();

    int dim_batch = 4;
    int dim_i = 10;
    int dim_j = 20;
    int dim_k = 30;

    types::Scalar desc(types::PrimitiveType::Float);
    types::Array arr_a_type(desc, symbolic::integer(dim_batch * dim_i * dim_k));
    types::Array arr_b_type(desc, symbolic::integer(dim_batch * dim_k * dim_j));
    types::Array arr_res_type(desc, symbolic::integer(dim_batch * dim_i * dim_j));

    builder.add_container("arr_a", arr_a_type);
    builder.add_container("arr_b", arr_b_type);
    builder.add_container("output", arr_res_type);

    auto& block = builder.add_block(sdfg.root());

    auto& input_a_node = builder.add_access(block, "arr_a");
    auto& input_b_node = builder.add_access(block, "arr_b");
    auto c_var_name = "output";
    auto& dummy_input_node = builder.add_access(block, c_var_name);
    auto& batched_gemm_node =
        static_cast<math::blas::BatchedGEMMNode&>(builder.add_library_node<math::blas::BatchedGEMMNode>(
            block,
            DebugInfo(),
            cuda::ImplementationType_CUDAWithoutTransfers,
            math::blas::BLAS_Precision::s,
            math::blas::BLAS_Layout::RowMajor,
            math::blas::BLAS_Transpose::No,
            math::blas::BLAS_Transpose::No,
            symbolic::integer(dim_batch),
            symbolic::integer(dim_i),
            symbolic::integer(dim_j),
            symbolic::integer(dim_k),
            symbolic::integer(dim_k), // lda
            symbolic::integer(dim_j), // ldb
            symbolic::integer(dim_j), // ldc
            symbolic::integer(dim_i * dim_k), // stride_a
            symbolic::integer(dim_k * dim_j), // stride_b
            symbolic::integer(dim_i * dim_j) // stride_c
        ));

    auto& alpha_node = builder.add_constant(block, "2.0", desc);
    auto& beta_node = builder.add_constant(block, "1.0", desc);

    builder.add_computational_memlet(block, input_a_node, batched_gemm_node, "__A", {symbolic::integer(0)}, arr_a_type);
    builder.add_computational_memlet(block, input_b_node, batched_gemm_node, "__B", {symbolic::integer(0)}, arr_b_type);
    builder
        .add_computational_memlet(block, dummy_input_node, batched_gemm_node, "__C", {symbolic::integer(0)}, arr_res_type);
    builder.add_computational_memlet(block, alpha_node, batched_gemm_node, "__alpha", {}, desc);
    builder.add_computational_memlet(block, beta_node, batched_gemm_node, "__beta", {}, desc);

    EXPECT_EQ(block.dataflow().nodes().size(), 6);

    builder.subject().validate();
    analysis::AnalysisManager analysis_manager(builder.subject());
    auto outcome = passes::expansion::expand_single_math_node(builder, analysis_manager, block, batched_gemm_node);
    EXPECT_TRUE(outcome.expanded);
    EXPECT_TRUE(outcome.block_removed);
    builder.subject().validate();

    // Same structure as WithTransfers - batch loop wrapping i/j/k
    EXPECT_EQ(sdfg.root().size(), 1);
    auto new_sequence = dyn_cast<structured_control_flow::Sequence*>(&sdfg.root().at(0));
    EXPECT_NE(new_sequence, nullptr);

    auto batch_map = dyn_cast<structured_control_flow::Map*>(&new_sequence->at(0));
    EXPECT_NE(batch_map, nullptr);

    auto map_i = dyn_cast<structured_control_flow::Map*>(&batch_map->root().at(0));
    EXPECT_NE(map_i, nullptr);

    auto map_j = dyn_cast<structured_control_flow::Map*>(&map_i->root().at(0));
    EXPECT_NE(map_j, nullptr);
    EXPECT_EQ(map_j->root().size(), 3);

    auto for_k = dyn_cast<structured_control_flow::For*>(&map_j->root().at(1));
    EXPECT_NE(for_k, nullptr);

    auto block_fma = dyn_cast<structured_control_flow::Block*>(&for_k->root().at(0));
    EXPECT_NE(block_fma, nullptr);
    EXPECT_EQ(block_fma->dataflow().tasklets().size(), 2);

    auto block_flush = dyn_cast<structured_control_flow::Block*>(&map_j->root().at(2));
    EXPECT_NE(block_flush, nullptr);
    EXPECT_EQ(block_flush->dataflow().nodes().size(), 10);
}

TEST(CuBlasTest, RowMajorGemmKeepsTheLeadingDimensions) {
    // C (4 x 6, rows 10 apart) = A (4 x 8, rows 16 apart) B^T (B: 6 x 8, rows 12 apart), as views on larger matrices.
    builder::StructuredSDFGBuilder builder("strided_gemm", FunctionType_CPU);
    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer pointer(desc);
    for (auto name : {"A", "B", "C"}) {
        builder.add_container(name, pointer, true);
    }
    auto& block = builder.add_block(builder.subject().root());
    auto& gemm = static_cast<math::blas::GEMMNode&>(builder.add_library_node<math::blas::GEMMNode>(
        block,
        DebugInfo(),
        cuda::ImplementationType_CUDAWithoutTransfers,
        math::blas::BLAS_Precision::s,
        math::blas::BLAS_Layout::RowMajor,
        math::blas::BLAS_Transpose::No,
        math::blas::BLAS_Transpose::Trans,
        symbolic::integer(4),
        symbolic::integer(6),
        symbolic::integer(8),
        symbolic::integer(16),
        symbolic::integer(12),
        symbolic::integer(10)
    ));
    builder.add_computational_memlet(block, builder.add_access(block, "A"), gemm, "__A", {}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "B"), gemm, "__B", {}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "C"), gemm, "__C", {}, pointer);
    builder.add_computational_memlet(block, builder.add_constant(block, "1.0", desc), gemm, "__alpha", {}, desc);
    builder.add_computational_memlet(block, builder.add_constant(block, "0.0", desc), gemm, "__beta", {}, desc);

    codegen::CLanguageExtension language_extension(builder.subject());
    codegen::PrettyPrinter stream;
    cuda::blas::generate_kernel_gemm(stream, language_extension, gemm);
    // Column-major cuBLAS computes C^T = B A^T: B leads with its 12, A with its 16, C keeps its 10.
    EXPECT_NE(stream.str().find("cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, 6, 4, 8,"), std::string::npos)
        << stream.str();
    EXPECT_NE(stream.str().find(", 12, "), std::string::npos) << stream.str();
    EXPECT_NE(stream.str().find(", 16, "), std::string::npos) << stream.str();
    EXPECT_NE(stream.str().find(", 10);"), std::string::npos) << stream.str();
}
