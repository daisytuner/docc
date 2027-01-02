#include "sdfg/targets/cuda/math/tensor/batched_matmul_expander.h"

#include <gtest/gtest.h>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/math/blas/batched_gemm_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/visitor/for_each.h"

using namespace sdfg;

namespace {

/// Expands y[4, 3, 5] (+)= a[4, 3, 2] @ b[4, 2, 5] with y laid out as @p layout_y; the batched GEMM it became, if any.
math::blas::BatchedGEMMNode*
expand(builder::StructuredSDFGBuilder& builder, const math::tensor::TensorLayout& layout_y, bool accumulate) {
    types::Pointer pointer{types::Scalar(types::PrimitiveType::Float)};
    for (auto name : {"a", "b", "y"}) {
        builder.add_container(name, pointer, true);
    }
    auto& block = builder.add_block(builder.subject().root());
    auto c2 = symbolic::integer(2), c3 = symbolic::integer(3), c4 = symbolic::integer(4), c5 = symbolic::integer(5);
    auto& matmul = static_cast<math::tensor::MatMulNode&>(builder.add_library_node<math::tensor::MatMulNode>(
        block,
        DebugInfo(),
        math::tensor::TensorLayout({c4, c3, c2}),
        math::tensor::TensorLayout({c4, c2, c5}),
        types::PrimitiveType::Float,
        &layout_y
    ));
    if (accumulate) {
        matmul.set_accumulate(symbolic::__true__());
    }
    builder.add_computational_memlet(block, builder.add_access(block, "a"), matmul, "A", {}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "b"), matmul, "B", {}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "y"), matmul, "Y", {}, pointer);

    analysis::AnalysisManager analysis_manager(builder.subject());
    if (!cuda::CudaBatchedMatMulExpander(matmul).expand(builder, analysis_manager)) {
        return nullptr;
    }
    math::blas::BatchedGEMMNode* gemm = nullptr;
    visitor::for_each_block(builder.subject().root(), [&](structured_control_flow::Block& found) {
        for (auto* node : found.dataflow().library_nodes()) {
            if (auto* batched = dynamic_cast<math::blas::BatchedGEMMNode*>(node)) {
                gemm = batched;
            }
        }
    });
    return gemm;
}

} // namespace

TEST(CudaBatchedMatMulExpanderTest, AccumulateIsBetaOne) {
    builder::StructuredSDFGBuilder builder("batched_accumulate", FunctionType_CPU);
    auto* gemm = expand(
        builder, math::tensor::TensorLayout({symbolic::integer(4), symbolic::integer(3), symbolic::integer(5)}), true
    );
    ASSERT_TRUE(gemm);
    auto* beta = gemm->get_parent().in_edge_for_connector(*gemm, "__beta");
    ASSERT_TRUE(beta);
    EXPECT_TRUE(beta->is_src_constant(1.0));
}

TEST(CudaBatchedMatMulExpanderTest, LeavesPaddedResultsToOtherExpanders) {
    // Rows of y 8 apart: the call writes packed matrices only.
    builder::StructuredSDFGBuilder builder("batched_padded", FunctionType_CPU);
    math::tensor::TensorLayout padded(
        {symbolic::integer(4), symbolic::integer(3), symbolic::integer(5)},
        {symbolic::integer(24), symbolic::integer(8), symbolic::one()}
    );
    EXPECT_EQ(expand(builder, padded, false), nullptr);
}
