#include <gtest/gtest.h>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/math/tensor/batchnorm_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/passes/expansion/library_node_expansion_pass.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg_debug_dump.h"

using namespace sdfg;

TEST(BatchNormTest, BatchNorm_2D_Simple) {
    // Test simple 2D batch normalization with shapes: Batch[B], Var[B], E[B], Gamma[B], Beta[B], B_out[B]
    builder::StructuredSDFGBuilder builder("sdfg_batchnorm_2d", FunctionType_CPU);

    auto& sdfg = builder.subject();

    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer desc_ptr(desc);

    builder.add_container("Batch", desc_ptr, true);
    builder.add_container("Var", desc_ptr, true);
    builder.add_container("E", desc_ptr, true);
    builder.add_container("Gamma", desc_ptr, true);
    builder.add_container("Beta", desc_ptr, true);
    builder.add_container("B_out", desc_ptr, true);

    auto& block = builder.add_block(sdfg.root());

    auto& batch_node = builder.add_access(block, "Batch");
    auto& var_node = builder.add_access(block, "Var");
    auto& e_node = builder.add_access(block, "E");
    auto& gamma_node = builder.add_access(block, "Gamma");
    auto& beta_node = builder.add_access(block, "Beta");
    auto& b_out_node = builder.add_access(block, "B_out");
    auto& epsilon_node = builder.add_constant(block, "0.00001", desc);

    symbolic::MultiExpression batch_shape = {
        symbolic::integer(1), symbolic::integer(10), symbolic::integer(8), symbolic::integer(8)
    };
    symbolic::MultiExpression norm_shape = {symbolic::integer(10)};

    types::Tensor batch_tensor(desc.primitive_type(), batch_shape);
    types::Tensor var_tensor(desc.primitive_type(), norm_shape);
    types::Tensor e_tensor(desc.primitive_type(), norm_shape);
    types::Tensor gamma_tensor(desc.primitive_type(), norm_shape);
    types::Tensor beta_tensor(desc.primitive_type(), norm_shape);
    types::Tensor b_out_tensor(desc.primitive_type(), batch_shape);

    auto& batchnorm_node =
        dynamic_cast<math::tensor::BatchNormNode&>(builder.add_library_node<math::tensor::BatchNormNode>(
            block, DebugInfo(), math::tensor::TensorLayout(batch_shape), types::Float
        ));

    builder.add_computational_memlet(block, batch_node, batchnorm_node, "Batch", {}, batch_tensor, block.debug_info());
    builder.add_computational_memlet(block, var_node, batchnorm_node, "Var", {}, var_tensor, block.debug_info());
    builder.add_computational_memlet(block, e_node, batchnorm_node, "E", {}, e_tensor, block.debug_info());
    builder.add_computational_memlet(block, gamma_node, batchnorm_node, "Gamma", {}, gamma_tensor, block.debug_info());
    builder.add_computational_memlet(block, beta_node, batchnorm_node, "Beta", {}, beta_tensor, block.debug_info());
    builder.add_computational_memlet(block, epsilon_node, batchnorm_node, "epsilon", {}, desc, block.debug_info());
    builder.add_computational_memlet(block, b_out_node, batchnorm_node, "B_out", {}, b_out_tensor, block.debug_info());

    builder.subject().validate();

    dump_sdfg(builder.subject(), "0.pre-expand");

    analysis::AnalysisManager ana(builder.subject());

    auto outcome = passes::expansion::expand_single_math_node(builder, ana, block, batchnorm_node);

    dump_sdfg(builder.subject(), "1.post-expand");

    builder.subject().validate();

    EXPECT_EQ(builder.subject().root().size(), 1);
}

namespace {

void collect_writes_to(
    structured_control_flow::ControlFlowNode& node,
    const std::string& container,
    std::vector<const data_flow::Memlet*>& out
) {
    if (auto* block = dynamic_cast<structured_control_flow::Block*>(&node)) {
        for (auto& memlet : block->dataflow().edges()) {
            auto* dst = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
            if (dst && dst->data() == container) {
                out.push_back(&memlet);
            }
        }
    } else if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t i = 0; i < sequence->size(); i++) {
            collect_writes_to(sequence->at(i), container, out);
        }
    } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
        collect_writes_to(loop->root(), container, out);
    }
}

} // namespace

TEST(BatchNormTest, BatchNorm_OutputUsesItsOwnLayout) {
    builder::StructuredSDFGBuilder builder("sdfg_batchnorm_out_layout", FunctionType_CPU);
    auto& sdfg = builder.subject();

    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer desc_ptr(desc);
    for (auto* name : {"Batch", "Var", "E", "Gamma", "Beta", "B_out"}) {
        builder.add_container(name, desc_ptr, true);
    }

    auto& block = builder.add_block(sdfg.root());

    symbolic::MultiExpression batch_shape = {
        symbolic::integer(1), symbolic::integer(10), symbolic::integer(8), symbolic::integer(8)
    };
    symbolic::MultiExpression norm_shape = {symbolic::integer(10)};
    types::Tensor batch_tensor(desc.primitive_type(), batch_shape);
    types::Tensor norm_tensor(desc.primitive_type(), norm_shape);
    // B_out lives in a padded buffer: same shape as Batch, but different strides and offset.
    math::tensor::TensorLayout out_layout(
        batch_shape,
        {symbolic::integer(1440), symbolic::integer(144), symbolic::integer(16), symbolic::one()},
        symbolic::integer(5)
    );
    types::Tensor b_out_tensor(desc, out_layout);

    auto& batchnorm_node =
        dynamic_cast<math::tensor::BatchNormNode&>(builder.add_library_node<math::tensor::BatchNormNode>(
            block, DebugInfo(), math::tensor::TensorLayout(batch_shape), types::Float
        ));

    builder
        .add_computational_memlet(block, builder.add_access(block, "Batch"), batchnorm_node, "Batch", {}, batch_tensor);
    for (auto* name : {"Var", "E", "Gamma", "Beta"}) {
        builder.add_computational_memlet(block, builder.add_access(block, name), batchnorm_node, name, {}, norm_tensor);
    }
    builder
        .add_computational_memlet(block, builder.add_constant(block, "0.00001", desc), batchnorm_node, "epsilon", {}, desc);
    builder
        .add_computational_memlet(block, builder.add_access(block, "B_out"), batchnorm_node, "B_out", {}, b_out_tensor);
    builder.subject().validate();

    // The pointer metadata does not rely on the memlet types: B_out is written with an unknown extent, ...
    auto meta = batchnorm_node.pointer_access_type(6);
    ASSERT_NE(meta, nullptr);
    EXPECT_TRUE(meta->may_contain_writes());
    EXPECT_FALSE(meta->may_contain_reads());
    EXPECT_EQ(meta->access_write_pattern(), nullptr);
    // ... while the per-channel parameters are 10 floats each.
    for (int idx = 1; idx <= 4; idx++) {
        auto param = batchnorm_node.pointer_access_type(idx);
        ASSERT_NE(param, nullptr);
        auto read = param->access_read_pattern();
        auto* convex = dynamic_cast<data_flow::ConvexAccessPattern*>(read.get());
        ASSERT_NE(convex, nullptr);
        EXPECT_TRUE(symbolic::eq(convex->size(), symbolic::integer(40)));
    }

    // The expansion writes B_out through its own memlet layout, not through the one of Batch.
    analysis::AnalysisManager ana(builder.subject());
    passes::expansion::expand_single_math_node(builder, ana, block, batchnorm_node);
    builder.subject().validate();

    std::vector<const data_flow::Memlet*> writes;
    collect_writes_to(builder.subject().root(), "B_out", writes);
    ASSERT_EQ(writes.size(), 1);
    EXPECT_EQ(writes.front()->base_type(), b_out_tensor);
}
