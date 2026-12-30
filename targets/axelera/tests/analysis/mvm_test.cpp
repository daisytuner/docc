#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <nlohmann/json.hpp>
#include <tuple>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/math/blas/gemm_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/copy_node.h>
#include <sdfg/data_flow/library_nodes/stdlib/free.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/loops/transformations/loop_tiling.h>
#include <sdfg/passes/expansion/library_node_expansion_pass.h>
#include <sdfg/passes/structured_control_flow/block_fusion.h>
#include <sdfg/passes/structured_control_flow/sequence_fusion.h>
#include <sdfg/reordering/passes/loop_fusion/loop_fusion_pass.h>
#include <sdfg/scheduling/loops/loop_scheduling_pass.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <sdfg/tiles/transformations/local_storage.h>
#include <sdfg/tiles/transformations/software_pipelining.h>
#include <sdfg/visitor/for_each.h>

#include "docc/target/axelera/library_nodes/imc_load_node.h"
#include "docc/target/axelera/passes/matvec_expansion.h"
#include "testing.h"

using namespace sdfg;
using namespace docc::target::axelera::test;
namespace axelera = docc::target::axelera;

namespace {

/// c[h] = a[h] @ b[h] for @p batch float matrices a (m x k) and b (k x n) one after the other, b stored transposed per
/// matrix if @p b_transposed, as the PyTorch frontend emits the products of attention's heads.
std::unique_ptr<StructuredSDFG> batched_matmul(int64_t batch, int64_t m, int64_t n, int64_t k, bool b_transposed) {
    builder::StructuredSDFGBuilder builder("bmm", FunctionType_CPU);
    types::Pointer f32_pointer{types::Scalar(types::PrimitiveType::Float)};
    for (auto name : {"a", "b", "c"}) {
        builder.add_container(name, f32_pointer, true);
    }
    auto& block = builder.add_block(builder.subject().root());
    auto i = [](int64_t value) {
        return sdfg::symbolic::integer(value);
    };
    math::tensor::TensorLayout layout_a({i(batch), i(m), i(k)});
    math::tensor::TensorLayout layout_b(
        {i(batch), i(k), i(n)},
        b_transposed ? sdfg::symbolic::MultiExpression{i(k * n), i(1), i(k)} : sdfg::symbolic::MultiExpression{i(k * n), i(n), i(1)}
    );
    math::tensor::TensorLayout layout_c({i(batch), i(m), i(n)});
    auto& matmul = builder.add_library_node<math::tensor::MatMulNode>(
        block, DebugInfo(), layout_a, layout_b, math::tensor::QUANTIZATION_MATCH_INPUTS, &layout_c
    );
    builder.add_computational_memlet(block, builder.add_access(block, "a"), matmul, "A", {}, f32_pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "b"), matmul, "B", {}, f32_pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "c"), matmul, "Y", {}, f32_pointer);
    builder.add_return(builder.subject().root(), "");
    return builder.move();
}

/// Quantizes the float MatMuls of @p sdfg as the frontends do (see lower_contractions); whether Int8 MatMuls are left.
bool quantize_matmuls(StructuredSDFG& sdfg) {
    lower_contractions(sdfg);
    return !axelera::analysis::int8_matmuls(sdfg.root()).empty();
}

size_t count_nodes(structured_control_flow::ControlFlowNode& scope, auto&& is) {
    size_t count = 0;
    visitor::for_each_block(scope, [&](structured_control_flow::Block& block) {
        for (auto* node : block.dataflow().library_nodes()) {
            count += is(*node) ? 1 : 0;
        }
    });
    return count;
}

} // namespace

TEST(AxeleraMatMulTest, PanelsTheColumnsOfQwensLmHead) {
    // lm_head's 151936 columns are 2 x 1187 PWORDs, 1187 prime: each core loads panels of 18 PWORDs, as many as the
    // IMC holds with all of K, and a narrower last one.
    for (auto [cores, tail] : {std::pair<int64_t, int64_t>{1, 1024}, {2, 1088}}) {
        axelera::analysis::MvmProblem problem{.m = 64, .n = 151936, .k = 896, .column_cores = cores};
        ASSERT_TRUE(axelera::analysis::plan_panels(axelera::metis(), problem));
        EXPECT_EQ(problem.k_panel, 896);
        EXPECT_EQ(problem.n_panel, 1152);
        EXPECT_EQ(problem.core_columns() % problem.n_panel, tail);
        EXPECT_TRUE(axelera::analysis::fits_mvm(axelera::metis(), problem));
    }
    EXPECT_FALSE(
        axelera::analysis::fits_mvm(
            axelera::metis(), {.m = 64, .n = 151936, .k = 896, .k_panel = 896, .n_panel = 1280, .column_cores = 2}
        )
    );
    // Panels of K come first while one fits the IMC with all of the core's columns.
    axelera::analysis::MvmProblem wide{.m = 64, .n = 2048, .k = 1024};
    ASSERT_TRUE(axelera::analysis::plan_panels(axelera::metis(), wide));
    EXPECT_EQ(wide.k_panel, 512);
    EXPECT_EQ(wide.n_panel, 0);
}

TEST(AxeleraMatMulTest, PanelsReductionsLongerThanTheImc) {
    // Metis's IMC holds 256 blocks: a reduction of 272 PWORDs takes two panels.
    axelera::analysis::MvmProblem reduction{.m = 64, .n = 64, .k = 17408};
    ASSERT_TRUE(axelera::analysis::plan_panels(axelera::metis(), reduction));
    EXPECT_EQ(reduction.k_panel, 8704);
}

TEST(AxeleraMatMulTest, PlansTheGridOfAQuantizedMatMulWithThePartition) {
    REQUIRE_PLANNING_SERVER();
    // The plan's partition sees the quantized program: the int8 matmul as loops, with its quantization and scaling. Its
    // reduction stays on one core, and the rows split over all four: blocks of columns would move b's rows as DMA
    // chunks of their own.
    auto sdfg = gemm_node(256, 768, 768);
    lower_contractions(*sdfg);
    auto grids = axelera::analysis::core_plan(plan_cores(axelera::metis(), *sdfg, 4)).grids;
    ASSERT_TRUE(grids.contains("_q_p0"));
    auto& grid = grids.at("_q_p0");
    EXPECT_EQ(grid.row_cores, 4);
    EXPECT_EQ(grid.column_cores, 1);
}

TEST(AxeleraMatMulTest, QuantizesBatchedMatMulsWithScalesPerMatrix) {
    // As attention scores q @ k^T: the keys are stored transposed, so every matrix of them is transposed first.
    auto sdfg = batched_matmul(4, 128, 128, 64, true);
    ASSERT_TRUE(quantize_matmuls(*sdfg));
    sdfg->validate();
    auto is_copy = [](auto& node) {
        return dynamic_cast<math::tensor::TensorCopyNode*>(&node) != nullptr;
    };
    EXPECT_EQ(count_nodes(sdfg->root(), is_copy), 1);
    std::vector<math::tensor::MatMulNode*> matmuls;
    visitor::for_each_block(sdfg->root(), [&](structured_control_flow::Block& block) {
        for (auto* node : block.dataflow().library_nodes()) {
            if (auto matmul = dynamic_cast<math::tensor::MatMulNode*>(node)) {
                matmuls.push_back(matmul);
            }
        }
    });
    ASSERT_EQ(matmuls.size(), 1);
    EXPECT_EQ(matmuls.front()->input_type(), types::PrimitiveType::Int8);
    EXPECT_EQ(matmuls.front()->layout_y().dims(), 3);
}

TEST(AxeleraMvmTest, ExpandsMatrixVectorProductsForDatapaths) {
    // x @ A (M = 1) and A @ x (N = 1) reuse no weight on the MVM: they become loops, which datapaths run in float32.
    // A product of matrices stays a GEMM for the MVM.
    auto gemms = [](StructuredSDFG& sdfg) {
        size_t count = 0;
        sdfg::visitor::for_each_block(sdfg.root(), [&](structured_control_flow::Block& block) {
            for (auto* node : block.dataflow().library_nodes()) {
                count += dynamic_cast<math::blas::GEMMNode*>(node) != nullptr;
            }
        });
        return count;
    };
    for (auto [m, n, expanded] : {std::tuple{1, 1000, true}, std::tuple{1000, 1, true}, std::tuple{128, 128, false}}) {
        auto sdfg = gemm_node(m, n, 1000);
        builder::StructuredSDFGBuilder builder(*sdfg);
        sdfg::analysis::AnalysisManager analysis_manager(*sdfg);
        EXPECT_EQ(axelera::passes::MatVecExpansionPass().run_pass(builder, analysis_manager), expanded) << m << "x" << n;
        EXPECT_EQ(gemms(builder.subject()), expanded ? 0u : 1u) << m << "x" << n;
    }
}
