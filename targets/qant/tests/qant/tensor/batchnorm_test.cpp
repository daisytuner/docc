#include <gtest/gtest.h>

#include <cmath>
#include <dlfcn.h>
#include <string>
#include <tuple>
#include <vector>

#include <sdfg/passes/dataflow/tensor_to_pointer_conversion.h>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/math/tensor/batchnorm_node.h"
#include "sdfg/passes/pipeline.h"
#include "sdfg_debug_dump.h"
#include "so_compile.h"

#include "docc/qant/passes/remapping_pass.h"
#include "docc/qant/plugin.h"
#include "docc/qant/qant.h"

using namespace sdfg;


TEST(BatchNormTest, BatchNorm2D_QANT_Simple) {
    // Test simple 2D batch normalization via QANT: Batch[1, 2, 4, 4] with 2 channels
    builder::StructuredSDFGBuilder builder("batchnorm2d_qant_simple", FunctionType_CPU);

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

    const int N = 1, C = 2, H = 4, W = 4;

    sdfg::symbolic::MultiExpression batch_shape = {
        sdfg::symbolic::integer(N), sdfg::symbolic::integer(C), sdfg::symbolic::integer(H), sdfg::symbolic::integer(W)
    };
    sdfg::symbolic::MultiExpression feature_shape = {sdfg::symbolic::integer(C)};

    types::Tensor batch_tensor(desc.primitive_type(), batch_shape);
    types::Tensor var_tensor(desc.primitive_type(), feature_shape);
    types::Tensor e_tensor(desc.primitive_type(), feature_shape);
    types::Tensor gamma_tensor(desc.primitive_type(), feature_shape);
    types::Tensor beta_tensor(desc.primitive_type(), feature_shape);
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

    sdfg.validate();

    analysis::AnalysisManager analysis_manager(sdfg);

    // Run remapping pass: BatchNormNode → QantBatchNormNode
    sdfg::passes::Pipeline remapping("QantRemapping");
    remapping.register_pass<sdfg::passes::QantRemappingPass>();
    remapping.run(builder, analysis_manager);

    sdfg.validate();

    auto library_nodes = block.dataflow().library_nodes();
    EXPECT_EQ(library_nodes.size(), 1);
    auto* new_node = dynamic_cast<sdfg::math::tensor::BatchNormNode*>(*library_nodes.begin());
    EXPECT_TRUE(new_node);
    EXPECT_EQ(new_node->implementation_type(), docc::qant::ImplementationType_QANT);

    sdfg::passes::TensorToPointerConversionPass tensor_to_pointer_conversion_pass;
    tensor_to_pointer_conversion_pass.run(builder, analysis_manager);

    sdfg.validate();

    docc::qant::schedule(sdfg, "qant");

    sdfg.validate();

    std::string lib_path = docc::qant::so_compile(sdfg);
}


TEST(BatchNormTest, BatchNorm2D_QANT_BFloat) {
    // Batched bf16 batch normalization via QANT: Batch[2, 3, 4, 4] with 3 channels
    builder::StructuredSDFGBuilder builder("batchnorm2d_qant_bfloat", FunctionType_CPU);

    auto& sdfg = builder.subject();

    types::Scalar desc(types::PrimitiveType::BFloat);
    types::Pointer desc_ptr(desc);

    // Container names must differ from the connector names, else the generated code shadows the arguments
    builder.add_container("batch", desc_ptr, true);
    builder.add_container("var", desc_ptr, true);
    builder.add_container("mean", desc_ptr, true);
    builder.add_container("gamma", desc_ptr, true);
    builder.add_container("beta", desc_ptr, true);
    builder.add_container("out", desc_ptr, true);

    auto& block = builder.add_block(sdfg.root());

    auto& batch_node = builder.add_access(block, "batch");
    auto& var_node = builder.add_access(block, "var");
    auto& e_node = builder.add_access(block, "mean");
    auto& gamma_node = builder.add_access(block, "gamma");
    auto& beta_node = builder.add_access(block, "beta");
    auto& b_out_node = builder.add_access(block, "out");
    auto& epsilon_node = builder.add_constant(block, "0.00001", desc);

    const int N = 2, C = 3, H = 4, W = 4;

    sdfg::symbolic::MultiExpression batch_shape = {
        sdfg::symbolic::integer(N), sdfg::symbolic::integer(C), sdfg::symbolic::integer(H), sdfg::symbolic::integer(W)
    };
    sdfg::symbolic::MultiExpression feature_shape = {sdfg::symbolic::integer(C)};

    types::Tensor batch_tensor(desc.primitive_type(), batch_shape);
    types::Tensor var_tensor(desc.primitive_type(), feature_shape);
    types::Tensor e_tensor(desc.primitive_type(), feature_shape);
    types::Tensor gamma_tensor(desc.primitive_type(), feature_shape);
    types::Tensor beta_tensor(desc.primitive_type(), feature_shape);
    types::Tensor b_out_tensor(desc.primitive_type(), batch_shape);

    auto& batchnorm_node =
        dynamic_cast<math::tensor::BatchNormNode&>(builder.add_library_node<math::tensor::BatchNormNode>(
            block, DebugInfo(), math::tensor::TensorLayout(batch_shape), types::BFloat
        ));

    builder.add_computational_memlet(block, batch_node, batchnorm_node, "Batch", {}, batch_tensor, block.debug_info());
    builder.add_computational_memlet(block, var_node, batchnorm_node, "Var", {}, var_tensor, block.debug_info());
    builder.add_computational_memlet(block, e_node, batchnorm_node, "E", {}, e_tensor, block.debug_info());
    builder.add_computational_memlet(block, gamma_node, batchnorm_node, "Gamma", {}, gamma_tensor, block.debug_info());
    builder.add_computational_memlet(block, beta_node, batchnorm_node, "Beta", {}, beta_tensor, block.debug_info());
    builder.add_computational_memlet(block, epsilon_node, batchnorm_node, "epsilon", {}, desc, block.debug_info());
    builder.add_computational_memlet(block, b_out_node, batchnorm_node, "B_out", {}, b_out_tensor, block.debug_info());

    sdfg.validate();

    analysis::AnalysisManager analysis_manager(sdfg);

    sdfg::passes::Pipeline remapping("QantRemapping");
    remapping.register_pass<sdfg::passes::QantRemappingPass>();
    remapping.run(builder, analysis_manager);

    sdfg.validate();

    auto library_nodes = block.dataflow().library_nodes();
    ASSERT_EQ(library_nodes.size(), 1);
    auto* new_node = dynamic_cast<sdfg::math::tensor::BatchNormNode*>(*library_nodes.begin());
    ASSERT_TRUE(new_node);
    EXPECT_EQ(new_node->implementation_type(), docc::qant::ImplementationType_QANT);

    sdfg::passes::TensorToPointerConversionPass tensor_to_pointer_conversion_pass;
    tensor_to_pointer_conversion_pass.run(builder, analysis_manager);

    sdfg.validate();

    docc::qant::schedule(sdfg, "qant");

    sdfg.validate();

    std::string lib_path = docc::qant::so_compile(sdfg);

    void* h = dlopen(lib_path.c_str(), RTLD_LAZY);
    ASSERT_NE(h, nullptr) << dlerror();

    using Fn = void (*)(__bf16*, __bf16*, __bf16*, __bf16*, __bf16*, __bf16*);
    auto fn = reinterpret_cast<Fn>(dlsym(h, sdfg.name().c_str()));
    ASSERT_NE(fn, nullptr) << dlerror();

    std::vector<__bf16> batch(N * C * H * W), out(N * C * H * W, (__bf16) 0.0f);
    std::vector<__bf16> var(C), mean(C), gamma(C), beta(C);
    for (int i = 0; i < N * C * H * W; ++i) batch[i] = (__bf16) (static_cast<float>(i % 11) * 0.25f - 1.0f);
    for (int c = 0; c < C; ++c) {
        var[c] = (__bf16) (0.5f + 0.5f * c);
        mean[c] = (__bf16) (0.25f * c - 0.25f);
        gamma[c] = (__bf16) (1.0f + 0.5f * c);
        beta[c] = (__bf16) (0.5f - 0.5f * c);
    }

    fn(batch.data(), var.data(), mean.data(), gamma.data(), beta.data(), out.data());

    for (int n = 0; n < N; ++n) {
        for (int c = 0; c < C; ++c) {
            float scale = static_cast<float>(gamma[c]) / std::sqrt(static_cast<float>(var[c]) + 1e-5f);
            for (int i = 0; i < H * W; ++i) {
                int idx = (n * C + c) * H * W + i;
                float ref = (static_cast<float>(batch[idx]) - static_cast<float>(mean[c])) * scale +
                            static_cast<float>(beta[c]);
                EXPECT_NEAR(static_cast<float>(out[idx]), ref, 3e-2f) << "Mismatch at index " << idx;
            }
        }
    }

    dlclose(h);
}


TEST(BatchNormTest, BatchNorm2D_QANT_Batched) {
    // Test batched 2D batch normalization via QANT: Batch[4, 2, 3, 3] with 2 channels, 4 batches
    builder::StructuredSDFGBuilder builder("batchnorm2d_qant_batched", FunctionType_CPU);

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

    const int N = 4, C = 2, H = 3, W = 3;

    sdfg::symbolic::MultiExpression batch_shape = {
        sdfg::symbolic::integer(N), sdfg::symbolic::integer(C), sdfg::symbolic::integer(H), sdfg::symbolic::integer(W)
    };
    sdfg::symbolic::MultiExpression feature_shape = {sdfg::symbolic::integer(C)};

    types::Tensor batch_tensor(desc.primitive_type(), batch_shape);
    types::Tensor var_tensor(desc.primitive_type(), feature_shape);
    types::Tensor e_tensor(desc.primitive_type(), feature_shape);
    types::Tensor gamma_tensor(desc.primitive_type(), feature_shape);
    types::Tensor beta_tensor(desc.primitive_type(), feature_shape);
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

    sdfg.validate();

    analysis::AnalysisManager analysis_manager(sdfg);

    // Run remapping pass
    sdfg::passes::Pipeline remapping("QantRemapping");
    remapping.register_pass<sdfg::passes::QantRemappingPass>();
    remapping.run(builder, analysis_manager);

    sdfg.validate();

    auto library_nodes = block.dataflow().library_nodes();
    EXPECT_EQ(library_nodes.size(), 1);
    auto* new_node = dynamic_cast<sdfg::math::tensor::BatchNormNode*>(*library_nodes.begin());
    EXPECT_TRUE(new_node);
    EXPECT_EQ(new_node->implementation_type(), docc::qant::ImplementationType_QANT);

    sdfg::passes::TensorToPointerConversionPass tensor_to_pointer_conversion_pass;
    tensor_to_pointer_conversion_pass.run(builder, analysis_manager);

    sdfg.validate();

    docc::qant::schedule(sdfg, "qant");

    sdfg.validate();

    std::string lib_path = docc::qant::so_compile(sdfg);
}


namespace {

// Remaps a bf16 BatchNorm2D over Batch[2, 3, 4, 4] with the given strides and returns its implementation type
data_flow::ImplementationType remap_strided_batchnorm(
    const sdfg::symbolic::MultiExpression& batch_strides, const sdfg::symbolic::MultiExpression& param_strides
) {
    builder::StructuredSDFGBuilder builder("batchnorm2d_qant_strided", FunctionType_CPU);
    auto& sdfg = builder.subject();

    types::Scalar desc(types::PrimitiveType::BFloat);
    types::Pointer desc_ptr(desc);
    for (auto* name : {"batch", "var", "mean", "gamma", "beta", "out"}) {
        builder.add_container(name, desc_ptr, true);
    }

    auto& block = builder.add_block(sdfg.root());

    sdfg::symbolic::MultiExpression batch_shape = {
        sdfg::symbolic::integer(2), sdfg::symbolic::integer(3), sdfg::symbolic::integer(4), sdfg::symbolic::integer(4)
    };
    math::tensor::TensorLayout batch_layout(batch_shape, batch_strides);
    math::tensor::TensorLayout param_layout({sdfg::symbolic::integer(3)}, param_strides);
    types::Tensor batch_tensor(desc, batch_layout);
    types::Tensor param_tensor(desc, param_layout);

    auto& node = builder.add_library_node<math::tensor::BatchNormNode>(block, DebugInfo(), batch_layout, types::BFloat);

    std::vector<std::tuple<std::string, std::string, const types::IType*>> inputs = {
        {"batch", "Batch", &batch_tensor},
        {"var", "Var", &param_tensor},
        {"mean", "E", &param_tensor},
        {"gamma", "Gamma", &param_tensor},
        {"beta", "Beta", &param_tensor},
        {"out", "B_out", &batch_tensor}
    };
    for (auto& [container, conn, type] : inputs) {
        auto& access = builder.add_access(block, container);
        builder.add_computational_memlet(block, access, node, conn, {}, *type, block.debug_info());
    }
    auto& epsilon_node = builder.add_constant(block, "0.00001", desc);
    builder.add_computational_memlet(block, epsilon_node, node, "epsilon", {}, desc, block.debug_info());

    sdfg.validate();

    analysis::AnalysisManager analysis_manager(sdfg);
    sdfg::passes::Pipeline remapping("QantRemapping");
    remapping.register_pass<sdfg::passes::QantRemappingPass>();
    remapping.run(builder, analysis_manager);

    auto library_nodes = block.dataflow().library_nodes();
    EXPECT_EQ(library_nodes.size(), 1);
    return (*library_nodes.begin())->implementation_type();
}

} // namespace

TEST(BatchNormTest, BatchNorm2D_QANT_ChannelsLast_NotOffloaded) {
    // NHWC memory of an NCHW tensor
    sdfg::symbolic::MultiExpression channels_last = {
        sdfg::symbolic::integer(48), sdfg::symbolic::integer(1), sdfg::symbolic::integer(12), sdfg::symbolic::integer(3)
    };
    EXPECT_EQ(remap_strided_batchnorm(channels_last, {}), data_flow::ImplementationType_NONE);
}

TEST(BatchNormTest, BatchNorm2D_QANT_StridedParams_NotOffloaded) {
    EXPECT_EQ(remap_strided_batchnorm({}, {sdfg::symbolic::integer(2)}), data_flow::ImplementationType_NONE);
}

TEST(BatchNormTest, BatchNorm2D_QANT_Contiguous_Offloaded) {
    EXPECT_EQ(remap_strided_batchnorm({}, {}), docc::qant::ImplementationType_QANT);
}
