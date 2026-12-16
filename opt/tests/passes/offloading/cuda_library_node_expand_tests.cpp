#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "sdfg/analysis/analysis.h"
#include "sdfg/analysis/type_analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/math/tensor/concat_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/conv_node.h"
#include "sdfg/passes/expansion/library_node_expansion_pass.h"
#include "sdfg/targets/cuda/math/tensor/concat_expander.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/tensor.h"

#include "sdfg/targets/gpu/math/tensor/conv_expander.h"
#include "sdfg_debug_dump.h"

using namespace sdfg;

// Test that CudaConvExpander successfully expands a valid 2D ConvNode with group==1 with im2row expansion
TEST(CudaConvExpanderTest, ExpandsValidConv2D_Group1) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& sdfg = builder.subject();

    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer desc_ptr(desc);

    builder.add_container("input", desc_ptr);
    builder.add_container("weights", desc_ptr);
    builder.add_container("output", desc_ptr);

    auto& block = builder.add_block(sdfg.root());

    auto& input_node = builder.add_access(block, "input");
    auto& weights_node = builder.add_access(block, "weights");
    auto& output_node = builder.add_access(block, "output");

    std::vector<symbolic::Expression> kernel_shape = {symbolic::integer(3), symbolic::integer(3)};
    std::vector<symbolic::Expression> strides = {symbolic::integer(1), symbolic::integer(1)};
    std::vector<symbolic::Expression> pads = {
        symbolic::integer(0), symbolic::integer(0), symbolic::integer(0), symbolic::integer(0)
    };
    std::vector<symbolic::Expression> dilations = {symbolic::integer(1), symbolic::integer(1)};
    auto group = symbolic::integer(1);

    // X shape: [N, C_in, H, W] = [1, 1, 4, 4]
    std::vector<symbolic::Expression> shape = {
        symbolic::integer(1), symbolic::integer(1), symbolic::integer(4), symbolic::integer(4)
    };
    types::Tensor desc_tensor_input(desc, shape);
    types::Tensor desc_tensor_weights(
        desc, {symbolic::integer(1), symbolic::integer(1), symbolic::integer(3), symbolic::integer(3)}
    );
    types::Tensor
        desc_tensor_output(desc, {symbolic::integer(1), symbolic::integer(1), symbolic::integer(2), symbolic::integer(2)});

    auto& conv_node = static_cast<math::tensor::ConvNode&>(builder.add_library_node<math::tensor::ConvNode>(
        block, DebugInfo(), shape, kernel_shape, strides, pads, dilations, symbolic::one(), group
    ));

    builder.add_computational_memlet(block, input_node, conv_node, "X", {}, desc_tensor_input, block.debug_info());
    builder.add_computational_memlet(block, weights_node, conv_node, "W", {}, desc_tensor_weights, block.debug_info());
    builder.add_computational_memlet(block, output_node, conv_node, "Y", {}, desc_tensor_output, block.debug_info());

    EXPECT_NO_THROW(sdfg.validate());
    dump_sdfg(sdfg, "0.before");

    offloading::GPUConvExpander expander;
    analysis::AnalysisManager analysis_manager(builder.subject());
    auto outcome = passes::expansion::expand_single_node(builder, analysis_manager, block, conv_node, expander);
    EXPECT_TRUE(outcome.expanded);

    EXPECT_NO_THROW(sdfg.validate());
    dump_sdfg(sdfg, "1.after");

    ASSERT_EQ(sdfg.root().size(), 1);
    auto* new_sequence = dyn_cast<structured_control_flow::Sequence*>(&sdfg.root().at(0));
    ASSERT_NE(new_sequence, nullptr);
    EXPECT_EQ(new_sequence->size(), 7) << "Expecting im2row expansion";
}

// Test that CudaConvExpander successfully expands a valid 2D ConvNode with group!=1 with naïve expansion
TEST(CudaConvExpanderTest, ExpandsValidConv2D_GroupNotOne) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& sdfg = builder.subject();

    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer desc_ptr(desc);

    builder.add_container("input", desc_ptr);
    builder.add_container("weights", desc_ptr);
    builder.add_container("output", desc_ptr);

    auto& block = builder.add_block(sdfg.root());

    auto& input_node = builder.add_access(block, "input");
    auto& weights_node = builder.add_access(block, "weights");
    auto& output_node = builder.add_access(block, "output");

    std::vector<symbolic::Expression> kernel_shape = {symbolic::integer(3), symbolic::integer(3)};
    std::vector<symbolic::Expression> strides = {symbolic::integer(1), symbolic::integer(1)};
    std::vector<symbolic::Expression> pads = {
        symbolic::integer(1), symbolic::integer(1), symbolic::integer(1), symbolic::integer(1)
    };
    std::vector<symbolic::Expression> dilations = {symbolic::integer(1), symbolic::integer(1)};
    auto group = symbolic::integer(2); // group != 1

    // X shape: [N, C_in, H, W] = [1, 4, 8, 8]
    std::vector<symbolic::Expression> shape = {
        symbolic::integer(1), symbolic::integer(4), symbolic::integer(8), symbolic::integer(8)
    };
    types::Tensor desc_tensor_input(desc, shape);
    types::Tensor desc_tensor_weights(
        desc, {symbolic::integer(4), symbolic::integer(2), symbolic::integer(3), symbolic::integer(3)}
    );
    types::Tensor
        desc_tensor_output(desc, {symbolic::integer(1), symbolic::integer(4), symbolic::integer(8), symbolic::integer(8)});

    auto& conv_node = static_cast<math::tensor::ConvNode&>(builder.add_library_node<math::tensor::ConvNode>(
        block, DebugInfo(), shape, kernel_shape, strides, pads, dilations, symbolic::integer(4), group, false
    ));

    builder.add_computational_memlet(block, input_node, conv_node, "X", {}, desc_tensor_input, block.debug_info());
    builder.add_computational_memlet(block, weights_node, conv_node, "W", {}, desc_tensor_weights, block.debug_info());
    builder.add_computational_memlet(block, output_node, conv_node, "Y", {}, desc_tensor_output, block.debug_info());

    EXPECT_NO_THROW(sdfg.validate());

    offloading::GPUConvExpander expander;
    analysis::AnalysisManager analysis_manager(builder.subject());
    auto outcome = passes::expansion::expand_single_node(builder, analysis_manager, block, conv_node, expander);
    EXPECT_FALSE(outcome.expanded);
}

// Test that CudaConvExpander successfully expands a valid 2D ConvNode with group==1 with im2row expansion
TEST(CudaConvExpanderTest, ExpandsValidConv2DWithBias_Group1) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& sdfg = builder.subject();

    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer desc_ptr(desc);

    builder.add_container("input", desc_ptr);
    builder.add_container("weights", desc_ptr);
    builder.add_container("bias", desc_ptr);
    builder.add_container("output", desc_ptr);

    auto& block = builder.add_block(sdfg.root());

    auto& input_node = builder.add_access(block, "input");
    auto& weights_node = builder.add_access(block, "weights");
    auto& bias_node = builder.add_access(block, "bias");
    auto& output_node = builder.add_access(block, "output");

    std::vector<symbolic::Expression> kernel_shape = {symbolic::integer(3), symbolic::integer(3)};
    std::vector<symbolic::Expression> strides = {symbolic::integer(1), symbolic::integer(1)};
    std::vector<symbolic::Expression> pads = {
        symbolic::integer(0), symbolic::integer(0), symbolic::integer(0), symbolic::integer(0)
    };
    std::vector<symbolic::Expression> dilations = {symbolic::integer(1), symbolic::integer(1)};
    auto group = symbolic::integer(1);

    // X shape: [N, C_in, H, W] = [1, 1, 4, 4]
    std::vector<symbolic::Expression> shape = {
        symbolic::integer(1), symbolic::integer(1), symbolic::integer(4), symbolic::integer(4)
    };
    types::Tensor desc_tensor_input(desc, shape);
    types::Tensor desc_tensor_weights(
        desc, {symbolic::integer(1), symbolic::integer(1), symbolic::integer(3), symbolic::integer(3)}
    );
    types::Tensor desc_tensor_bias(desc, {symbolic::one()});
    types::Tensor
        desc_tensor_output(desc, {symbolic::integer(1), symbolic::integer(1), symbolic::integer(2), symbolic::integer(2)});

    auto& conv_node = static_cast<math::tensor::ConvNode&>(builder.add_library_node<math::tensor::ConvNode>(
        block, DebugInfo(), shape, kernel_shape, strides, pads, dilations, symbolic::one(), group, true
    ));

    builder.add_computational_memlet(block, input_node, conv_node, "X", {}, desc_tensor_input, block.debug_info());
    builder.add_computational_memlet(block, weights_node, conv_node, "W", {}, desc_tensor_weights, block.debug_info());
    builder.add_computational_memlet(block, bias_node, conv_node, "B", {}, desc_tensor_bias, block.debug_info());
    builder.add_computational_memlet(block, output_node, conv_node, "Y", {}, desc_tensor_output, block.debug_info());

    EXPECT_NO_THROW(sdfg.validate());
    dump_sdfg(sdfg, "0.before");

    offloading::GPUConvExpander expander;
    analysis::AnalysisManager analysis_manager(builder.subject());
    auto outcome = passes::expansion::expand_single_node(builder, analysis_manager, block, conv_node, expander);
    EXPECT_TRUE(outcome.expanded);

    EXPECT_NO_THROW(sdfg.validate());
    dump_sdfg(sdfg, "1.after");

    ASSERT_EQ(sdfg.root().size(), 1);
    auto* new_sequence = dyn_cast<structured_control_flow::Sequence*>(&sdfg.root().at(0));
    ASSERT_NE(new_sequence, nullptr);
    EXPECT_EQ(new_sequence->size(), 7) << "Expecting im2row expansion";
}

// Test that CudaConvExpander successfully expands a valid 2D ConvNode with group!=1 with naïve expansion
TEST(CudaConvExpanderTest, ExpandsValidConv2DWithBias_GroupNotOne) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& sdfg = builder.subject();

    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer desc_ptr(desc);

    builder.add_container("input", desc_ptr);
    builder.add_container("weights", desc_ptr);
    builder.add_container("bias", desc_ptr);
    builder.add_container("output", desc_ptr);

    auto& block = builder.add_block(sdfg.root());

    auto& input_node = builder.add_access(block, "input");
    auto& weights_node = builder.add_access(block, "weights");
    auto& bias_node = builder.add_access(block, "bias");
    auto& output_node = builder.add_access(block, "output");

    std::vector<symbolic::Expression> kernel_shape = {symbolic::integer(3), symbolic::integer(3)};
    std::vector<symbolic::Expression> strides = {symbolic::integer(1), symbolic::integer(1)};
    std::vector<symbolic::Expression> pads = {
        symbolic::integer(1), symbolic::integer(1), symbolic::integer(1), symbolic::integer(1)
    };
    std::vector<symbolic::Expression> dilations = {symbolic::integer(1), symbolic::integer(1)};
    auto group = symbolic::integer(2); // group != 1

    // X shape: [N, C_in, H, W] = [1, 4, 8, 8]
    std::vector<symbolic::Expression> shape = {
        symbolic::integer(1), symbolic::integer(4), symbolic::integer(8), symbolic::integer(8)
    };
    types::Tensor desc_tensor_input(desc, shape);
    types::Tensor desc_tensor_weights(
        desc, {symbolic::integer(4), symbolic::integer(2), symbolic::integer(3), symbolic::integer(3)}
    );
    types::Tensor desc_tensor_bias(desc, {symbolic::integer(4)});
    types::Tensor
        desc_tensor_output(desc, {symbolic::integer(1), symbolic::integer(4), symbolic::integer(8), symbolic::integer(8)});

    auto& conv_node = static_cast<math::tensor::ConvNode&>(builder.add_library_node<math::tensor::ConvNode>(
        block, DebugInfo(), shape, kernel_shape, strides, pads, dilations, symbolic::integer(4), group, true
    ));

    builder.add_computational_memlet(block, input_node, conv_node, "X", {}, desc_tensor_input, block.debug_info());
    builder.add_computational_memlet(block, weights_node, conv_node, "W", {}, desc_tensor_weights, block.debug_info());
    builder.add_computational_memlet(block, bias_node, conv_node, "B", {}, desc_tensor_bias, block.debug_info());
    builder.add_computational_memlet(block, output_node, conv_node, "Y", {}, desc_tensor_output, block.debug_info());

    EXPECT_NO_THROW(sdfg.validate());
    dump_sdfg(sdfg, "0.before");

    offloading::GPUConvExpander expander;
    analysis::AnalysisManager analysis_manager(builder.subject());
    auto outcome = passes::expansion::expand_single_node(builder, analysis_manager, block, conv_node, expander);
    EXPECT_FALSE(outcome.expanded);
}

// Test that CudaConvExpander successfully expands a valid 2D ConvNode with group!=1 with naïve expansion
TEST(CudaConvExpanderTest, ExpandsValidConv2D_GroupNotOne_SymbolicPadding) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& sdfg = builder.subject();

    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer desc_ptr(desc);

    builder.add_container("input", desc_ptr);
    builder.add_container("weights", desc_ptr);
    builder.add_container("output", desc_ptr);

    types::Scalar sym_desc(types::PrimitiveType::Int64);

    builder.add_container("padding", sym_desc, true);
    auto padding = symbolic::symbol("padding");

    auto& block = builder.add_block(sdfg.root());

    auto& input_node = builder.add_access(block, "input");
    auto& weights_node = builder.add_access(block, "weights");
    auto& output_node = builder.add_access(block, "output");

    std::vector<symbolic::Expression> kernel_shape = {symbolic::integer(3), symbolic::integer(3)};
    std::vector<symbolic::Expression> strides = {symbolic::integer(1), symbolic::integer(1)};
    std::vector<symbolic::Expression> pads = {padding, padding, padding, padding};
    std::vector<symbolic::Expression> dilations = {symbolic::integer(1), symbolic::integer(1)};
    auto group = symbolic::integer(2); // group != 1

    // X shape: [N, C_in, H, W] = [1, 4, 8, 8]
    std::vector<symbolic::Expression> shape = {
        symbolic::integer(1), symbolic::integer(4), symbolic::integer(8), symbolic::integer(8)
    };
    types::Tensor desc_tensor_input(desc, shape);
    types::Tensor desc_tensor_weights(
        desc, {symbolic::integer(4), symbolic::integer(2), symbolic::integer(3), symbolic::integer(3)}
    );
    types::Tensor
        desc_tensor_output(desc, {symbolic::integer(1), symbolic::integer(4), symbolic::integer(8), symbolic::integer(8)});

    auto& conv_node = static_cast<math::tensor::ConvNode&>(builder.add_library_node<math::tensor::ConvNode>(
        block, DebugInfo(), shape, kernel_shape, strides, pads, dilations, symbolic::integer(4), group, false
    ));

    builder.add_computational_memlet(block, input_node, conv_node, "X", {}, desc_tensor_input, block.debug_info());
    builder.add_computational_memlet(block, weights_node, conv_node, "W", {}, desc_tensor_weights, block.debug_info());
    builder.add_computational_memlet(block, output_node, conv_node, "Y", {}, desc_tensor_output, block.debug_info());

    EXPECT_NO_THROW(sdfg.validate());

    offloading::GPUConvExpander expander;
    analysis::AnalysisManager analysis_manager(builder.subject());
    auto outcome = passes::expansion::expand_single_node(builder, analysis_manager, block, conv_node, expander);
    EXPECT_FALSE(outcome.expanded);
}

// Test that CudaConvExpander declines when the dataflow graph has extra nodes
// (i.e., check_expandable fails due to unexpected graph structure)
TEST(CudaConvExpanderTest, DeclinesWhenNotExpandable_ExtraNodes) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& sdfg = builder.subject();

    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer desc_ptr(desc);

    builder.add_container("input", desc_ptr);
    builder.add_container("weights", desc_ptr);
    builder.add_container("output", desc_ptr);
    builder.add_container("extra", desc_ptr);

    auto& block = builder.add_block(sdfg.root());

    auto& input_node = builder.add_access(block, "input");
    auto& weights_node = builder.add_access(block, "weights");
    auto& output_node = builder.add_access(block, "output");
    // Add an extra access node that makes the DFG have more nodes than expected
    auto& extra_node = builder.add_access(block, "extra");
    (void) extra_node;

    std::vector<symbolic::Expression> kernel_shape = {symbolic::integer(3), symbolic::integer(3)};
    std::vector<symbolic::Expression> strides = {symbolic::integer(1), symbolic::integer(1)};
    std::vector<symbolic::Expression> pads = {
        symbolic::integer(0), symbolic::integer(0), symbolic::integer(0), symbolic::integer(0)
    };
    std::vector<symbolic::Expression> dilations = {symbolic::integer(1), symbolic::integer(1)};
    auto group = symbolic::integer(1);

    std::vector<symbolic::Expression> shape = {
        symbolic::integer(1), symbolic::integer(1), symbolic::integer(4), symbolic::integer(4)
    };
    types::Tensor desc_tensor_input(desc, shape);
    types::Tensor desc_tensor_weights(
        desc, {symbolic::integer(1), symbolic::integer(1), symbolic::integer(3), symbolic::integer(3)}
    );
    types::Tensor
        desc_tensor_output(desc, {symbolic::integer(1), symbolic::integer(1), symbolic::integer(2), symbolic::integer(2)});

    auto& conv_node = static_cast<math::tensor::ConvNode&>(builder.add_library_node<math::tensor::ConvNode>(
        block, DebugInfo(), shape, kernel_shape, strides, pads, dilations, symbolic::one(), group, false
    ));

    builder.add_computational_memlet(block, input_node, conv_node, "X", {}, desc_tensor_input, block.debug_info());
    builder.add_computational_memlet(block, weights_node, conv_node, "W", {}, desc_tensor_weights, block.debug_info());
    builder.add_computational_memlet(block, output_node, conv_node, "Y", {}, desc_tensor_output, block.debug_info());

    offloading::GPUConvExpander expander;
    analysis::AnalysisManager analysis_manager(builder.subject());
    auto outcome = passes::expansion::expand_single_node(builder, analysis_manager, block, conv_node, expander);

    // Should decline because check_expandable fails (extra node in DFG)
    EXPECT_FALSE(outcome.expanded);
}

// Test that CudaConvExpander successfully expands a valid 1D ConvNode with group==1
TEST(CudaConvExpanderTest, ExpandsValidConv1D_Group1) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& sdfg = builder.subject();

    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer desc_ptr(desc);

    builder.add_container("input", desc_ptr);
    builder.add_container("weights", desc_ptr);
    builder.add_container("output", desc_ptr);

    auto& block = builder.add_block(sdfg.root());

    auto& input_node = builder.add_access(block, "input");
    auto& weights_node = builder.add_access(block, "weights");
    auto& output_node = builder.add_access(block, "output");

    std::vector<symbolic::Expression> kernel_shape = {symbolic::integer(5)};
    std::vector<symbolic::Expression> strides = {symbolic::integer(1)};
    std::vector<symbolic::Expression> pads = {symbolic::integer(2), symbolic::integer(2)};
    std::vector<symbolic::Expression> dilations = {symbolic::integer(1)};
    auto group = symbolic::integer(1);

    // X shape: [N, C_in, L] = [1, 1, 10]
    std::vector<symbolic::Expression> shape = {symbolic::integer(1), symbolic::integer(1), symbolic::integer(10)};
    types::Tensor desc_tensor_input(desc, shape);
    types::Tensor desc_tensor_weights(desc, {symbolic::integer(1), symbolic::integer(1), symbolic::integer(5)});
    types::Tensor desc_tensor_output(desc, {symbolic::integer(1), symbolic::integer(1), symbolic::integer(10)});

    auto& conv_node = static_cast<math::tensor::ConvNode&>(builder.add_library_node<math::tensor::ConvNode>(
        block, DebugInfo(), shape, kernel_shape, strides, pads, dilations, symbolic::one(), group, false
    ));

    builder.add_computational_memlet(block, input_node, conv_node, "X", {}, desc_tensor_input, block.debug_info());
    builder.add_computational_memlet(block, weights_node, conv_node, "W", {}, desc_tensor_weights, block.debug_info());
    builder.add_computational_memlet(block, output_node, conv_node, "Y", {}, desc_tensor_output, block.debug_info());

    EXPECT_NO_THROW(sdfg.validate());

    offloading::GPUConvExpander expander;
    analysis::AnalysisManager analysis_manager(builder.subject());
    auto outcome = passes::expansion::expand_single_node(builder, analysis_manager, block, conv_node, expander);
    EXPECT_TRUE(outcome.expanded);
}

TEST(CudaConcatExpanderTest, expands) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer desc(base_desc);
    builder.add_container("A", desc, true);
    builder.add_container("B", desc, true);
    builder.add_container("C", desc, true);

    math::tensor::TensorLayout A_layout({symbolic::integer(1), symbolic::integer(2), symbolic::integer(3)});
    types::Tensor A_tensor(base_desc, A_layout);
    math::tensor::TensorLayout B_layout({symbolic::integer(1), symbolic::integer(4), symbolic::integer(3)});
    types::Tensor B_tensor(base_desc, B_layout);
    math::tensor::TensorLayout C_layout({symbolic::integer(1), symbolic::integer(6), symbolic::integer(3)});
    types::Tensor C_tensor(base_desc, C_layout);

    auto& block = builder.add_block(root);
    auto& A_access = builder.add_access(block, "A");
    auto& B_access = builder.add_access(block, "B");
    auto& C_access = builder.add_access(block, "C");
    auto& libnode = builder.add_library_node<math::tensor::ConcatNode>(
        block,
        DebugInfo(),
        "Y",
        C_layout,
        std::vector<std::string>({"X0", "X1"}),
        std::vector<math::tensor::TensorLayout>({A_layout, B_layout}),
        1
    );
    builder.add_computational_memlet(block, A_access, libnode, "X0", {}, A_tensor);
    builder.add_computational_memlet(block, B_access, libnode, "X1", {}, B_tensor);
    builder.add_computational_memlet(block, C_access, libnode, "Y", {}, C_tensor);

    ASSERT_NO_THROW(sdfg.validate());
    dump_sdfg(sdfg, "0.before");

    auto& concat_node = static_cast<math::tensor::ConcatNode&>(libnode);
    analysis::AnalysisManager analysis_manager(sdfg);
    offloading::CudaConcatExpander expander(concat_node);
    ASSERT_TRUE(expander.expand(builder, analysis_manager));

    ASSERT_NO_THROW(sdfg.validate());
    dump_sdfg(sdfg, "1.after");
}

namespace {

/// A 2D convolution (1x1x4x4 input, 3x3 kernel, group 1) whose X, W and Y containers are opaque pointers, as
/// lifted from LLVM IR; the memlets carry the float tensor types.
math::tensor::ConvNode& add_opaque_conv(builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& block) {
    types::Scalar desc(types::PrimitiveType::Float);
    for (auto name : {"input", "weights", "output"}) {
        builder.add_container(name, types::Pointer(), true);
    }
    std::vector<symbolic::Expression> shape = {
        symbolic::integer(1), symbolic::integer(1), symbolic::integer(4), symbolic::integer(4)
    };
    auto& conv = static_cast<math::tensor::ConvNode&>(builder.add_library_node<math::tensor::ConvNode>(
        block,
        DebugInfo(),
        shape,
        std::vector<symbolic::Expression>{symbolic::integer(3), symbolic::integer(3)},
        std::vector<symbolic::Expression>{symbolic::integer(1), symbolic::integer(1)},
        std::vector<symbolic::Expression>{symbolic::zero(), symbolic::zero(), symbolic::zero(), symbolic::zero()},
        std::vector<symbolic::Expression>{symbolic::integer(1), symbolic::integer(1)},
        symbolic::one(),
        symbolic::one()
    ));
    types::Tensor input(desc, shape);
    types::Tensor
        weights(desc, {symbolic::integer(1), symbolic::integer(1), symbolic::integer(3), symbolic::integer(3)});
    types::Tensor output(desc, {symbolic::integer(1), symbolic::integer(1), symbolic::integer(2), symbolic::integer(2)});
    builder.add_computational_memlet(block, builder.add_access(block, "input"), conv, "X", {}, input);
    builder.add_computational_memlet(block, builder.add_access(block, "weights"), conv, "W", {}, weights);
    builder.add_computational_memlet(block, builder.add_access(block, "output"), conv, "Y", {}, output);
    return conv;
}

/// Expects every container whose name starts with @p prefix to be a pointer to floats; returns how many exist.
size_t expect_float_pointers(StructuredSDFG& sdfg, const std::string& prefix) {
    analysis::AnalysisManager analysis_manager(sdfg);
    auto& type_analysis = analysis_manager.get<analysis::TypeAnalysis>();
    size_t found = 0;
    for (auto& container : sdfg.containers()) {
        if (!container.starts_with(prefix)) {
            continue;
        }
        found++;
        auto* pointer = dynamic_cast<const types::Pointer*>(&type_analysis.declaration(container));
        EXPECT_TRUE(
            pointer != nullptr && pointer->has_pointee_type() &&
            pointer->pointee_type() == types::Scalar(types::PrimitiveType::Float)
        ) << container
          << ": " << type_analysis.declaration(container).print();
    }
    return found;
}

} // namespace

// The temporary GEMM output takes the conv's element type from its memlets, not from the opaque declarations.
TEST(CudaConvExpanderTest, OpaqueContainersGetTypedTemporaries) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& block = builder.add_block(sdfg.root());
    auto& conv = add_opaque_conv(builder, block);
    ASSERT_NO_THROW(sdfg.validate());

    offloading::GPUConvExpander expander;
    analysis::AnalysisManager analysis_manager(builder.subject());
    ASSERT_TRUE(passes::expansion::expand_single_node(builder, analysis_manager, block, conv, expander).expanded);
    EXPECT_NO_THROW(sdfg.validate());
    EXPECT_EQ(expect_float_pointers(sdfg, "_tmp_Y"), 1u);
}
