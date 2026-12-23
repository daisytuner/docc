#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/math/tensor/arange_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/batchnorm_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/broadcast_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/clamp_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/concat_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/conditional_copy_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/const_padding_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/conv_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/copy_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/add_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/fill_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elu_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/embedding_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/embedding_renorm_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/index_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/layernorm_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/leaky_relu_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/pooling_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/reduce_ops/sum_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h"
#include "sdfg/data_flow/library_nodes/math/tensor/upsample_node.h"
#include "sdfg/data_flow/pointer_metadata.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/types/tensor.h"

using namespace sdfg;
using math::tensor::TensorLayout;

namespace {

// Asserts that no expression of the pattern refers to the __daisy_nullptr placeholder symbol.
void expect_no_nullptr_symbol(const data_flow::MemoryAccessPatternType& pattern) {
    if (auto* convex = dynamic_cast<const data_flow::ConvexAccessPattern*>(pattern.get())) {
        ASSERT_FALSE(convex->size().is_null());
        EXPECT_FALSE(symbolic::uses(convex->size(), symbolic::__nullptr__()));
    }
    if (auto* layout = pattern->layout()) {
        for (auto& e : layout->shape()) {
            EXPECT_FALSE(symbolic::uses(e, symbolic::__nullptr__()));
        }
        for (auto& e : layout->strides()) {
            EXPECT_FALSE(symbolic::uses(e, symbolic::__nullptr__()));
        }
        EXPECT_FALSE(symbolic::uses(layout->offset(), symbolic::__nullptr__()));
    }
}

void expect_layout_pattern(
    const data_flow::MemoryAccessPatternType& pattern, const TensorLayout& expected, bool every_element
) {
    ASSERT_NE(pattern, nullptr);
    ASSERT_NE(dynamic_cast<const data_flow::TensorLayoutPattern*>(pattern.get()), nullptr);
    ASSERT_NE(pattern->layout(), nullptr);
    EXPECT_EQ(*pattern->layout(), expected) << "got " << *pattern->layout() << ", expected " << expected;
    EXPECT_EQ(pattern->every_element_accessed(), every_element);
    expect_no_nullptr_symbol(pattern);
}

// Fully (densely) writes exactly the elements described by `expected`.
void expect_write(const data_flow::LibraryNode& node, int idx, const TensorLayout& expected) {
    SCOPED_TRACE("write operand " + std::to_string(idx));
    auto meta = node.pointer_access_type(idx);
    ASSERT_NE(meta, nullptr);
    EXPECT_TRUE(meta->no_capture());
    EXPECT_FALSE(meta->may_contain_reads());
    EXPECT_TRUE(meta->may_contain_writes());
    EXPECT_FALSE(meta->invalidated_after());
    // Not reading is a known, empty pattern; nullptr would mean "unknown".
    auto read_pattern = meta->access_read_pattern();
    ASSERT_NE(read_pattern, nullptr);
    EXPECT_TRUE(read_pattern->empty());
    expect_layout_pattern(meta->access_write_pattern(), expected, true);
}

// Reads (some or all of) the elements described by `expected`.
void expect_read(const data_flow::LibraryNode& node, int idx, const TensorLayout& expected, bool every_element = true) {
    SCOPED_TRACE("read operand " + std::to_string(idx));
    auto meta = node.pointer_access_type(idx);
    ASSERT_NE(meta, nullptr);
    EXPECT_TRUE(meta->no_capture());
    EXPECT_TRUE(meta->may_contain_reads());
    EXPECT_FALSE(meta->may_contain_writes());
    EXPECT_FALSE(meta->invalidated_after());
    expect_layout_pattern(meta->access_read_pattern(), expected, every_element);
}

// Reads exactly one scalar value.
void expect_scalar_read(const data_flow::LibraryNode& node, int idx) {
    SCOPED_TRACE("scalar operand " + std::to_string(idx));
    auto meta = node.pointer_access_type(idx);
    ASSERT_NE(meta, nullptr);
    EXPECT_TRUE(meta->no_capture());
    EXPECT_TRUE(meta->may_contain_reads());
    EXPECT_FALSE(meta->may_contain_writes());
    EXPECT_FALSE(meta->invalidated_after());
    auto pattern = meta->access_read_pattern();
    ASSERT_NE(pattern, nullptr);
    auto* convex = dynamic_cast<const data_flow::ConvexAccessPattern*>(pattern.get());
    ASSERT_NE(convex, nullptr);
    EXPECT_TRUE(symbolic::eq(convex->size(), symbolic::one()));
    EXPECT_TRUE(pattern->every_element_accessed());
    EXPECT_EQ(pattern->layout(), nullptr);
}

// Reads a tensor operand whose extent is unknown because no tensor-typed memlet is connected.
void expect_unknown_read(const data_flow::LibraryNode& node, int idx) {
    SCOPED_TRACE("unknown read operand " + std::to_string(idx));
    auto meta = node.pointer_access_type(idx);
    ASSERT_NE(meta, nullptr);
    EXPECT_TRUE(meta->may_contain_reads());
    EXPECT_FALSE(meta->may_contain_writes());
    EXPECT_EQ(meta->access_read_pattern(), nullptr);
}

void expect_out_of_range(const data_flow::LibraryNode& node) {
    EXPECT_EQ(node.pointer_access_type(-1), nullptr);
    EXPECT_EQ(node.pointer_access_type(static_cast<int>(node.inputs().size())), nullptr);
}

struct Fixture {
    builder::StructuredSDFGBuilder builder{"sdfg", FunctionType_CPU};
    types::Scalar elem{types::PrimitiveType::Float};
    structured_control_flow::Block& block = builder.add_block(builder.subject().root());
    int counter = 0;

    // Connects a fresh container to input `idx` of `node` with the given memlet base type.
    void connect(data_flow::LibraryNode& node, int idx, const types::IType& type) {
        std::string name = "c" + std::to_string(counter++);
        if (type.type_id() == types::TypeID::Scalar) {
            builder.add_container(name, type, true);
        } else {
            builder.add_container(name, types::Pointer(elem), true);
        }
        auto& access = builder.add_access(block, name);
        builder.add_computational_memlet(block, access, node, node.inputs().at(idx), {}, type);
    }

    void connect(data_flow::LibraryNode& node, int idx, const TensorLayout& layout) {
        connect(node, idx, types::Tensor(elem, layout));
    }
};

// A strided, offset 2D layout covering a [4, 6] window of a bigger [., 10] buffer.
TensorLayout strided_2d() {
    return TensorLayout(
        {symbolic::integer(4), symbolic::integer(6)}, {symbolic::integer(10), symbolic::one()}, symbolic::integer(3)
    );
}

} // namespace

TEST(TensorPointerAccessTypeTest, Helpers_LayoutSpanAndSize) {
    // The layout carries strides and offset which the plain element count would miss.
    auto layout = strided_2d();
    EXPECT_TRUE(symbolic::eq(layout.total_elements(), symbolic::integer(24)));
    EXPECT_TRUE(symbolic::eq(layout.memory_span(), symbolic::integer(3 + 3 * 10 + 5 + 1)));
}

TEST(TensorPointerAccessTypeTest, ElementWise_Add_TensorAndScalarInputs) {
    Fixture f;
    std::vector<symbolic::Expression> shape = {symbolic::integer(4), symbolic::integer(6)};
    auto& node = f.builder.add_library_node<math::tensor::AddNode>(f.block, DebugInfo(), shape);
    ASSERT_EQ(node.inputs().size(), 3);

    auto y = strided_2d();
    TensorLayout a(shape);
    f.connect(node, 0, y);
    f.connect(node, 1, a);
    f.connect(node, 2, f.elem);

    expect_write(node, 0, y);
    expect_read(node, 1, a);
    expect_scalar_read(node, 2);
    expect_out_of_range(node);
}

TEST(TensorPointerAccessTypeTest, ElementWise_Unconnected) {
    Fixture f;
    std::vector<symbolic::Expression> shape = {symbolic::integer(4)};
    auto& node = f.builder.add_library_node<math::tensor::AddNode>(f.block, DebugInfo(), shape);

    // The output must never be unknown, otherwise analyses would not see the write.
    auto y = node.pointer_access_type(0);
    ASSERT_NE(y, nullptr);
    EXPECT_TRUE(y->may_contain_writes());
    EXPECT_FALSE(y->may_contain_reads());
    expect_unknown_read(node, 1);
    expect_unknown_read(node, 2);
}

TEST(TensorPointerAccessTypeTest, ElementWise_Fill) {
    Fixture f;
    std::vector<symbolic::Expression> shape = {symbolic::integer(4), symbolic::integer(6)};
    auto& node = f.builder.add_library_node<math::tensor::FillNode>(f.block, DebugInfo(), shape);
    ASSERT_EQ(node.inputs().size(), 2);

    auto y = strided_2d();
    f.connect(node, 0, y);
    f.connect(node, 1, f.elem);

    expect_write(node, 0, y);
    expect_scalar_read(node, 1);
    expect_out_of_range(node);
}

TEST(TensorPointerAccessTypeTest, Reduce_Sum) {
    Fixture f;
    std::vector<symbolic::Expression> shape = {symbolic::integer(4), symbolic::integer(6)};
    auto& node =
        f.builder.add_library_node<math::tensor::SumNode>(f.block, DebugInfo(), shape, std::vector<int64_t>{1}, false);

    TensorLayout y({symbolic::integer(4)}, {symbolic::integer(2)}, symbolic::integer(1));
    auto x = strided_2d();
    f.connect(node, math::tensor::ReduceNode::RESULT_PTR_IDX, y);
    f.connect(node, math::tensor::ReduceNode::X_INPUT_IDX, x);

    expect_write(node, math::tensor::ReduceNode::RESULT_PTR_IDX, y);
    expect_read(node, math::tensor::ReduceNode::X_INPUT_IDX, x);
    expect_out_of_range(node);
}

TEST(TensorPointerAccessTypeTest, Arange) {
    Fixture f;
    std::vector<symbolic::Expression> shape = {symbolic::integer(8)};
    auto& node = f.builder.add_library_node<math::tensor::ArangeNode>(f.block, DebugInfo(), shape);

    TensorLayout y(shape, {symbolic::integer(2)});
    f.connect(node, math::tensor::ArangeNode::RESULT_PTR_IDX, y);

    expect_write(node, math::tensor::ArangeNode::RESULT_PTR_IDX, y);
    expect_scalar_read(node, math::tensor::ArangeNode::START_IDX);
    expect_scalar_read(node, math::tensor::ArangeNode::END_IDX);
    expect_scalar_read(node, math::tensor::ArangeNode::STEP_IDX);
    expect_out_of_range(node);
}

TEST(TensorPointerAccessTypeTest, Broadcast) {
    Fixture f;
    std::vector<symbolic::Expression> in_shape = {symbolic::one(), symbolic::integer(6)};
    std::vector<symbolic::Expression> out_shape = {symbolic::integer(4), symbolic::integer(6)};
    auto& node = f.builder.add_library_node<math::tensor::BroadcastNode>(f.block, DebugInfo(), in_shape, out_shape);

    auto y = strided_2d();
    TensorLayout x(in_shape);
    f.connect(node, math::tensor::BroadcastNode::RESULT_PTR_IDX, y);
    f.connect(node, math::tensor::BroadcastNode::X_INPUT_IDX, x);

    expect_write(node, math::tensor::BroadcastNode::RESULT_PTR_IDX, y);
    expect_read(node, math::tensor::BroadcastNode::X_INPUT_IDX, x);
    expect_out_of_range(node);
}

TEST(TensorPointerAccessTypeTest, Clamp) {
    Fixture f;
    std::vector<symbolic::Expression> shape = {symbolic::integer(4), symbolic::integer(6)};
    auto& node = f.builder.add_library_node<math::tensor::ClampNode>(f.block, DebugInfo(), shape, true, true);
    ASSERT_EQ(node.inputs().size(), 4);

    auto y = strided_2d();
    TensorLayout x(shape);
    f.connect(node, math::tensor::ClampNode::Y_INPUT_IDX, y);
    f.connect(node, math::tensor::ClampNode::X_INPUT_IDX, x);

    expect_write(node, math::tensor::ClampNode::Y_INPUT_IDX, y);
    expect_read(node, math::tensor::ClampNode::X_INPUT_IDX, x);
    expect_scalar_read(node, 2);
    expect_scalar_read(node, 3);
    expect_out_of_range(node);
}

TEST(TensorPointerAccessTypeTest, Elu) {
    Fixture f;
    std::vector<symbolic::Expression> shape = {symbolic::integer(4), symbolic::integer(6)};
    auto& node = f.builder.add_library_node<math::tensor::EluNode>(f.block, DebugInfo(), shape);

    auto y = strided_2d();
    TensorLayout x(shape);
    f.connect(node, math::tensor::EluNode::Y_INPUT_IDX, y);
    f.connect(node, math::tensor::EluNode::X_INPUT_IDX, x);

    expect_write(node, math::tensor::EluNode::Y_INPUT_IDX, y);
    expect_read(node, math::tensor::EluNode::X_INPUT_IDX, x);
    expect_scalar_read(node, math::tensor::EluNode::ALPHA_INPUT_IDX);
    expect_scalar_read(node, math::tensor::EluNode::SCALE_INPUT_IDX);
    expect_scalar_read(node, math::tensor::EluNode::INPUT_SCALE_INPUT_IDX);
    expect_out_of_range(node);
}

TEST(TensorPointerAccessTypeTest, LeakyReLU) {
    Fixture f;
    std::vector<symbolic::Expression> shape = {symbolic::integer(4), symbolic::integer(6)};
    auto& node = f.builder.add_library_node<math::tensor::LeakyReLUNode>(f.block, DebugInfo(), shape);

    auto y = strided_2d();
    TensorLayout x(shape);
    f.connect(node, math::tensor::LeakyReLUNode::Y_INPUT_IDX, y);
    f.connect(node, math::tensor::LeakyReLUNode::X_INPUT_IDX, x);

    expect_write(node, math::tensor::LeakyReLUNode::Y_INPUT_IDX, y);
    expect_read(node, math::tensor::LeakyReLUNode::X_INPUT_IDX, x);
    expect_scalar_read(node, math::tensor::LeakyReLUNode::ALPHA_INPUT_IDX);
    expect_out_of_range(node);
}

TEST(TensorPointerAccessTypeTest, Conv_WithAndWithoutBias) {
    for (bool with_bias : {false, true}) {
        SCOPED_TRACE(with_bias ? "with bias" : "without bias");
        Fixture f;
        auto one = symbolic::one();
        std::vector<symbolic::Expression> shape = {
            one, symbolic::integer(3), symbolic::integer(8), symbolic::integer(8)
        };
        std::vector<symbolic::Expression> kernel = {symbolic::integer(3), symbolic::integer(3)};
        std::vector<symbolic::Expression> strides = {symbolic::integer(2), symbolic::integer(2)};
        std::vector<symbolic::Expression> pads = {
            symbolic::zero(), symbolic::zero(), symbolic::zero(), symbolic::zero()
        };
        std::vector<symbolic::Expression> dilations = {one, one};
        auto& node = f.builder.add_library_node<math::tensor::ConvNode>(
            f.block, DebugInfo(), shape, kernel, strides, pads, dilations, symbolic::integer(4), one, with_bias
        );

        TensorLayout y({one, symbolic::integer(4), symbolic::integer(3), symbolic::integer(3)});
        TensorLayout x(shape);
        TensorLayout w({symbolic::integer(4), symbolic::integer(3), symbolic::integer(3), symbolic::integer(3)});
        TensorLayout b({symbolic::integer(4)});
        f.connect(node, math::tensor::ConvNode::Y_INPUT_IDX, y);
        f.connect(node, math::tensor::ConvNode::X_INPUT_IDX, x);
        f.connect(node, math::tensor::ConvNode::W_INPUT_IDX, w);
        if (with_bias) {
            f.connect(node, math::tensor::ConvNode::B_INPUT_IDX, b);
        }

        expect_write(node, math::tensor::ConvNode::Y_INPUT_IDX, y);
        // Strided windows may skip input elements.
        expect_read(node, math::tensor::ConvNode::X_INPUT_IDX, x, false);
        expect_read(node, math::tensor::ConvNode::W_INPUT_IDX, w);
        if (with_bias) {
            expect_read(node, math::tensor::ConvNode::B_INPUT_IDX, b);
        } else {
            EXPECT_EQ(node.pointer_access_type(math::tensor::ConvNode::B_INPUT_IDX), nullptr);
        }
        expect_out_of_range(node);
    }
}

TEST(TensorPointerAccessTypeTest, Pooling) {
    Fixture f;
    auto one = symbolic::one();
    std::vector<symbolic::Expression> shape = {one, symbolic::integer(3), symbolic::integer(8), symbolic::integer(8)};
    std::vector<symbolic::Expression> kernel = {symbolic::integer(2), symbolic::integer(2)};
    std::vector<symbolic::Expression> strides = {symbolic::integer(3), symbolic::integer(3)};
    std::vector<symbolic::Expression> pads = {symbolic::zero(), symbolic::zero(), symbolic::zero(), symbolic::zero()};
    std::vector<symbolic::Expression> dilations = {one, one};
    auto& node = f.builder.add_library_node<math::tensor::PoolingNode>(
        f.block, DebugInfo(), math::tensor::PoolingMode::Max, shape, kernel, strides, pads, dilations
    );

    TensorLayout y({one, symbolic::integer(3), symbolic::integer(3), symbolic::integer(3)});
    TensorLayout x(shape);
    f.connect(node, 0, y);
    f.connect(node, 1, x);

    expect_write(node, 0, y);
    expect_read(node, 1, x, false);
    expect_out_of_range(node);
}

TEST(TensorPointerAccessTypeTest, Upsample) {
    Fixture f;
    auto one = symbolic::one();
    std::vector<symbolic::Expression> in_shape = {
        one, symbolic::integer(3), symbolic::integer(4), symbolic::integer(4)
    };
    std::vector<symbolic::Expression> out_shape = {
        one, symbolic::integer(3), symbolic::integer(8), symbolic::integer(8)
    };
    auto& node = f.builder.add_library_node<
        math::tensor::UpsampleBilinear2DNode>(f.block, DebugInfo(), in_shape, out_shape, false, std::vector<double>{});

    TensorLayout y(out_shape);
    TensorLayout x(in_shape);
    f.connect(node, math::tensor::UpsampleBilinear2DNode::Y_OUTPUT_IDX, y);
    f.connect(node, math::tensor::UpsampleBilinear2DNode::X_INPUT_IDX, x);

    expect_write(node, math::tensor::UpsampleBilinear2DNode::Y_OUTPUT_IDX, y);
    expect_read(node, math::tensor::UpsampleBilinear2DNode::X_INPUT_IDX, x, false);
    expect_out_of_range(node);
}

TEST(TensorPointerAccessTypeTest, Embedding) {
    Fixture f;
    std::vector<symbolic::Expression> weight_shape = {symbolic::integer(10), symbolic::integer(4)};
    std::vector<symbolic::Expression> index_shape = {symbolic::integer(3)};
    auto& node =
        f.builder.add_library_node<math::tensor::EmbeddingNode>(f.block, DebugInfo(), weight_shape, index_shape);

    TensorLayout y({symbolic::integer(3), symbolic::integer(4)});
    TensorLayout w(weight_shape);
    TensorLayout idx(index_shape);
    f.connect(node, math::tensor::EmbeddingNode::RESULT_PTR_IDX, y);
    f.connect(node, math::tensor::EmbeddingNode::W_INPUT_IDX, w);
    f.connect(node, math::tensor::EmbeddingNode::INDEX_IDX, types::Tensor(types::Scalar(types::PrimitiveType::Int64), idx));

    expect_write(node, math::tensor::EmbeddingNode::RESULT_PTR_IDX, y);
    // Only the selected rows of the weight are read.
    expect_read(node, math::tensor::EmbeddingNode::W_INPUT_IDX, w, false);
    expect_read(node, math::tensor::EmbeddingNode::INDEX_IDX, idx);
    expect_out_of_range(node);
}

TEST(TensorPointerAccessTypeTest, BatchNorm) {
    auto n = symbolic::integer(2);
    auto c = symbolic::integer(3);
    auto h = symbolic::integer(4);
    auto w = symbolic::integer(5);
    TensorLayout layout({n, c, h, w});

    {
        SCOPED_TRACE("unconnected: falls back to the node layout");
        Fixture f;
        auto& node = f.builder.add_library_node<
            math::tensor::BatchNormNode>(f.block, DebugInfo(), layout, types::PrimitiveType::Float);
        expect_read(node, 0, layout);
        for (int i = 1; i <= 4; i++) {
            expect_read(node, i, TensorLayout({c}));
        }
        expect_scalar_read(node, 5);
        expect_write(node, 6, layout);
        expect_out_of_range(node);
    }
    TensorLayout strided(
        {n, c, h, w},
        {symbolic::integer(200), symbolic::integer(40), symbolic::integer(10), symbolic::one()},
        symbolic::integer(7)
    );
    {
        SCOPED_TRACE("only Batch connected: B_out falls back to the Batch memlet layout");
        Fixture f;
        auto& node = f.builder.add_library_node<
            math::tensor::BatchNormNode>(f.block, DebugInfo(), layout, types::PrimitiveType::Float);
        f.connect(node, 0, strided);
        expect_read(node, 0, strided);
        expect_write(node, 6, strided);
    }
    {
        SCOPED_TRACE("both connected: each operand uses its own memlet layout");
        Fixture f;
        auto& node = f.builder.add_library_node<
            math::tensor::BatchNormNode>(f.block, DebugInfo(), layout, types::PrimitiveType::Float);
        TensorLayout
            out({n, c, h, w},
                {symbolic::integer(60), symbolic::integer(20), symbolic::integer(5), symbolic::one()},
                symbolic::integer(3));
        f.connect(node, 0, strided);
        f.connect(node, 6, out);
        expect_read(node, 0, strided);
        expect_write(node, 6, out);
    }
}

TEST(TensorPointerAccessTypeTest, LayerNorm) {
    auto b = symbolic::integer(2);
    auto d = symbolic::integer(8);
    TensorLayout y({b, d}, {symbolic::integer(16), symbolic::one()}, symbolic::integer(4));
    TensorLayout x({b, d});
    TensorLayout stats({b, symbolic::one()});
    TensorLayout gamma({d});
    TensorLayout beta({d}, {symbolic::integer(2)});

    {
        SCOPED_TRACE("plain");
        Fixture f;
        auto& node = f.builder.add_library_node<
            math::tensor::LayerNormNode>(f.block, DebugInfo(), symbolic::MultiExpression{d}, y, stats, stats, x);
        expect_write(node, math::tensor::LayerNormNode::Y_INPUT_IDX, y);
        expect_write(node, math::tensor::LayerNormNode::MEAN_INPUT_IDX, stats);
        expect_write(node, math::tensor::LayerNormNode::RSTD_INPUT_IDX, stats);
        expect_read(node, math::tensor::LayerNormNode::X_INPUT_IDX, x);
        expect_scalar_read(node, math::tensor::LayerNormNode::EPS_INPUT_IDX);
        EXPECT_EQ(node.pointer_access_type(math::tensor::LayerNormNode::GAMMA_INPUT_IDX), nullptr);
        EXPECT_EQ(node.pointer_access_type(math::tensor::LayerNormNode::BETA_INPUT_IDX), nullptr);
    }
    {
        SCOPED_TRACE("affine with bias");
        Fixture f;
        auto& node = f.builder.add_library_node<math::tensor::LayerNormNode>(
            f.block, DebugInfo(), symbolic::MultiExpression{d}, y, stats, stats, x, gamma, beta
        );
        expect_read(node, math::tensor::LayerNormNode::GAMMA_INPUT_IDX, gamma);
        expect_read(node, math::tensor::LayerNormNode::BETA_INPUT_IDX, beta);
        expect_out_of_range(node);
    }
}

TEST(TensorPointerAccessTypeTest, ConstPadding) {
    Fixture f;
    symbolic::MultiExpression pads = {symbolic::one(), symbolic::one()};
    TensorLayout y({symbolic::integer(6)});
    TensorLayout x({symbolic::integer(4)}, {symbolic::integer(3)}, symbolic::integer(2));
    auto& node = f.builder.add_library_node<math::tensor::ConstPaddingNode>(f.block, DebugInfo(), pads, y, x);

    expect_write(node, math::tensor::ConstPaddingNode::Y_INPUT_IDX, y);
    expect_read(node, math::tensor::ConstPaddingNode::X_INPUT_IDX, x);
    expect_scalar_read(node, math::tensor::ConstPaddingNode::VAL_INPUT_IDX);
    expect_out_of_range(node);
}

TEST(TensorPointerAccessTypeTest, EmbeddingRenorm) {
    Fixture f;
    TensorLayout y({symbolic::integer(10), symbolic::integer(4)});
    TensorLayout weight({symbolic::integer(10), symbolic::integer(4)}, {symbolic::integer(8), symbolic::one()});
    TensorLayout indices({symbolic::integer(3)});
    auto& node =
        f.builder.add_library_node<math::tensor::EmbeddingRenormNode>(f.block, DebugInfo(), y, weight, indices);

    expect_write(node, math::tensor::EmbeddingRenormNode::Y_INPUT_IDX, y);
    expect_read(node, math::tensor::EmbeddingRenormNode::WEIGHT_INPUT_IDX, weight);
    expect_read(node, math::tensor::EmbeddingRenormNode::INDICES_INPUT_IDX, indices);
    expect_scalar_read(node, math::tensor::EmbeddingRenormNode::MAX_NORM_INPUT_IDX);
    expect_scalar_read(node, math::tensor::EmbeddingRenormNode::NORM_TYPE_INPUT_IDX);
    expect_out_of_range(node);
}

TEST(TensorPointerAccessTypeTest, Index) {
    Fixture f;
    auto four = symbolic::integer(4);
    TensorLayout x({four, four, four}, {symbolic::integer(32), symbolic::integer(8), symbolic::one()});
    TensorLayout i1({symbolic::integer(2)});
    TensorLayout i2({symbolic::one()});
    TensorLayout y({four, symbolic::integer(2)});
    auto& node = f.builder.add_library_node<math::tensor::IndexNode>(
        f.block, DebugInfo(), std::vector<long long>{1, 2}, y, x, std::vector<TensorLayout>{i1, i2}
    );

    expect_write(node, math::tensor::IndexNode::Y_INPUT_IDX, y);
    // Only the indexed elements of X are read.
    expect_read(node, math::tensor::IndexNode::X_INPUT_IDX, x, false);
    expect_read(node, math::tensor::IndexNode::INDEX_INPUT_OFFSET, i1);
    expect_read(node, math::tensor::IndexNode::INDEX_INPUT_OFFSET + 1, i2);
    expect_out_of_range(node);
}

TEST(TensorPointerAccessTypeTest, MatMul) {
    Fixture f;
    TensorLayout a({symbolic::integer(4), symbolic::integer(5)}, {symbolic::one(), symbolic::integer(4)});
    TensorLayout
        b({symbolic::integer(5), symbolic::integer(6)}, {symbolic::integer(8), symbolic::one()}, symbolic::integer(2));
    auto& node = static_cast<
        math::tensor::MatMulNode&>(f.builder.add_library_node<math::tensor::MatMulNode>(f.block, DebugInfo(), a, b));

    // Y is written completely, even though the expansion accumulates into it.
    expect_write(node, math::tensor::MatMulNode::Y_INPUT_IDX, node.layout_y());
    expect_read(node, math::tensor::MatMulNode::A_INPUT_IDX, a);
    expect_read(node, math::tensor::MatMulNode::B_INPUT_IDX, b);
    expect_out_of_range(node);
}

TEST(TensorPointerAccessTypeTest, TensorCopy) {
    Fixture f;
    auto x = strided_2d();
    TensorLayout y({symbolic::integer(4), symbolic::integer(6)});
    auto& node = f.builder.add_library_node<math::tensor::TensorCopyNode>(f.block, DebugInfo(), x, y);

    expect_read(node, math::tensor::TensorCopyNode::X_INPUT_IDX, x);
    expect_write(node, math::tensor::TensorCopyNode::Y_INPUT_IDX, y);
    expect_out_of_range(node);
}

TEST(TensorPointerAccessTypeTest, ConditionalCopy) {
    Fixture f;
    TensorLayout mask({symbolic::integer(4), symbolic::integer(6)});
    auto x1 = strided_2d();
    TensorLayout x2({symbolic::integer(4), symbolic::integer(6)}, {symbolic::zero(), symbolic::one()});
    TensorLayout y({symbolic::integer(4), symbolic::integer(6)});
    auto& node =
        f.builder.add_library_node<math::tensor::ConditionalTensorCopyNode>(f.block, DebugInfo(), mask, x1, x2, y);

    expect_read(node, math::tensor::ConditionalTensorCopyNode::MASK_INPUT_IDX, mask);
    // Each element is taken from only one of the two sources.
    expect_read(node, math::tensor::ConditionalTensorCopyNode::X1_INPUT_IDX, x1, false);
    expect_read(node, math::tensor::ConditionalTensorCopyNode::X2_INPUT_IDX, x2, false);
    expect_write(node, math::tensor::ConditionalTensorCopyNode::Y_INPUT_IDX, y);
    expect_out_of_range(node);
}

TEST(TensorPointerAccessTypeTest, Concat) {
    Fixture f;
    TensorLayout t0({symbolic::integer(2), symbolic::integer(3)});
    TensorLayout
        t1({symbolic::integer(4), symbolic::integer(3)}, {symbolic::integer(5), symbolic::one()}, symbolic::one());
    TensorLayout y({symbolic::integer(6), symbolic::integer(3)});
    auto& node = f.builder.add_library_node<math::tensor::ConcatNode>(
        f.block, DebugInfo(), "_y", y, std::vector<std::string>{"_t0", "_t1"}, std::vector<TensorLayout>{t0, t1}, 0
    );
    ASSERT_EQ(node.inputs().size(), 3);

    expect_read(node, 0, t0);
    expect_read(node, 1, t1);
    expect_write(node, 2, y);
    expect_out_of_range(node);
}
