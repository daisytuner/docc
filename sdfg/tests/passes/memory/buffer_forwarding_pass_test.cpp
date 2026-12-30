#include "sdfg/passes/memory/buffer_forwarding_pass.h"

#include <gtest/gtest.h>

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/math/math.h"
#include "sdfg/data_flow/library_nodes/stdlib/stdlib.h"
#include "sdfg/types/pointer.h"

using namespace sdfg;
using math::tensor::TensorLayout;
using types::PrimitiveType;

namespace {

const types::Scalar FLOAT(PrimitiveType::Float);
const types::Pointer POINTER(FLOAT);

TensorLayout row_major(std::vector<int64_t> shape) {
    symbolic::MultiExpression dims;
    for (auto extent : shape) {
        dims.push_back(symbolic::integer(extent));
    }
    return TensorLayout(dims);
}

/// The 8x8 row-major tensor read column by column: its transpose.
TensorLayout transposed() {
    return TensorLayout({symbolic::integer(8), symbolic::integer(8)}, {symbolic::one(), symbolic::integer(8)});
}

struct Program {
    builder::StructuredSDFGBuilder builder{"sdfg", FunctionType_CPU};

    /// Memlets on t and y are typed, whatever their declarations are.
    explicit Program(const types::IType& t_declaration = POINTER, const types::IType& y_declaration = POINTER) {
        builder.add_container("x", POINTER, true);
        builder.add_container("y", y_declaration, true);
        builder.add_container("t", t_declaration);
        builder.add_container("a", POINTER, true);
        builder.add_container("b", POINTER, true);
    }

    structured_control_flow::Sequence& root() {
        return builder.subject().root();
    }

    void allocate(const std::string& name, int64_t bytes) {
        auto& block = builder.add_block(root());
        auto& malloc = builder.add_library_node<stdlib::MallocNode>(block, DebugInfo(), symbolic::integer(bytes));
        builder.add_computational_memlet(block, malloc, "_ret", builder.add_access(block, name), {}, POINTER);
    }

    void free(const std::string& name) {
        auto& block = builder.add_block(root());
        auto& free = builder.add_library_node<stdlib::FreeNode>(block, DebugInfo());
        builder.add_computational_memlet(block, builder.add_access(block, name), free, "_ptr", {}, POINTER);
    }

    /// `to = relu(from)` over @p elements, standing for what computes the intermediate; it writes through its input Y.
    void relu(const std::string& from, const std::string& to, int64_t elements = 64) {
        auto& block = builder.add_block(root());
        std::vector<symbolic::Expression> shape{symbolic::integer(elements)};
        auto& relu = builder.add_library_node<math::tensor::ReLUNode>(block, DebugInfo(), shape);
        types::Tensor tensor(FLOAT, TensorLayout(shape));
        builder.add_computational_memlet(block, builder.add_access(block, from), relu, "X", {}, tensor);
        builder.add_computational_memlet(block, builder.add_access(block, to), relu, "Y", {}, tensor);
    }

    /// `to = a(8x4) @ b(4x8)`.
    math::tensor::MatMulNode& matmul(const std::string& to) {
        auto& block = builder.add_block(root());
        auto& node = static_cast<math::tensor::MatMulNode&>(
            builder.add_library_node<math::tensor::MatMulNode>(block, DebugInfo(), row_major({8, 4}), row_major({4, 8}))
        );
        builder.add_computational_memlet(block, builder.add_access(block, "a"), node, "A", {}, POINTER);
        builder.add_computational_memlet(block, builder.add_access(block, "b"), node, "B", {}, POINTER);
        builder.add_computational_memlet(block, builder.add_access(block, to), node, "Y", {}, POINTER);
        return node;
    }

    /// `to[8i + j] = x[8i + j]` in a loop nest.
    data_flow::Memlet& assign(const std::string& to) {
        auto& sdfg = builder.subject();
        types::Scalar index(PrimitiveType::Int64);
        builder.add_container("i", index);
        builder.add_container("j", index);
        auto i = symbolic::symbol("i"), j = symbolic::symbol("j");
        auto& outer = builder.add_for(
            sdfg.root(), i, symbolic::Lt(i, symbolic::integer(8)), symbolic::zero(), symbolic::add(i, symbolic::one())
        );
        auto& inner = builder.add_for(
            outer.root(), j, symbolic::Lt(j, symbolic::integer(8)), symbolic::zero(), symbolic::add(j, symbolic::one())
        );
        auto& block = builder.add_block(inner.root());
        auto element = symbolic::add(symbolic::mul(i, symbolic::integer(8)), j);
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, builder.add_access(block, "x"), tasklet, "_in", {element}, POINTER);
        return builder
            .add_computational_memlet(block, tasklet, "_out", builder.add_access(block, to), {element}, POINTER);
    }

    void copy(
        const std::string& from, const std::string& to, const TensorLayout& from_layout, const TensorLayout& to_layout
    ) {
        auto& block = builder.add_block(root());
        auto& copy = builder.add_library_node<math::tensor::TensorCopyNode>(block, DebugInfo(), from_layout, to_layout);
        builder.add_computational_memlet(
            block, builder.add_access(block, from), copy, "X", {}, types::Tensor(FLOAT, from_layout)
        );
        builder.add_computational_memlet(
            block, builder.add_access(block, to), copy, "Y", {}, types::Tensor(FLOAT, to_layout)
        );
    }

    /// t is allocated, computed from x by @p compute, copied into y and freed.
    void view(
        const std::function<void()>& compute,
        const TensorLayout& from_layout = row_major({1, 64}),
        const TensorLayout& to_layout = row_major({1, 1, 64})
    ) {
        allocate("t", 256);
        compute();
        copy("t", "y", from_layout, to_layout);
        free("t");
    }

    bool forward(std::set<std::string> results = {"y"}) {
        analysis::AnalysisManager analysis_manager(builder.subject());
        passes::BufferForwardingPass pass(std::move(results));
        return pass.run(builder, analysis_manager);
    }
};

std::set<std::string> accessed(structured_control_flow::ControlFlowNode& node) {
    std::set<std::string> names;
    if (auto* block = dynamic_cast<structured_control_flow::Block*>(&node)) {
        for (auto* access : block->dataflow().data_nodes()) {
            names.insert(access->data());
        }
    }
    return names;
}

} // namespace

TEST(BufferForwardingPassTest, Reshape) {
    Program p;
    p.view([&] {
        p.relu("x", "t");
    });

    EXPECT_TRUE(p.forward());
    ASSERT_EQ(p.root().size(), 1);
    EXPECT_EQ(accessed(p.root().at(0)), (std::set<std::string>{"x", "y"}));
    EXPECT_FALSE(p.builder.subject().exists("t"));
}

TEST(BufferForwardingPassTest, KeepsACopyIntoAnArgumentNotAResult) {
    Program p;
    p.view([&] {
        p.relu("x", "t");
    });
    EXPECT_FALSE(p.forward({}));
}

TEST(BufferForwardingPassTest, KeepsAnIntermediateReadAfterTheCopy) {
    Program p;
    p.builder.add_container("z", POINTER, true);
    p.view([&] {
        p.relu("x", "t");
    });
    p.relu("t", "z");
    EXPECT_FALSE(p.forward());
    EXPECT_TRUE(p.builder.subject().exists("t"));
}

TEST(BufferForwardingPassTest, KeepsAResultUsedBeforeTheCopy) {
    Program p;
    p.relu("x", "y");
    p.view(
        [&] {
            p.relu("y", "t");
        },
        row_major({64}),
        row_major({64})
    );
    EXPECT_FALSE(p.forward());
}

TEST(BufferForwardingPassTest, KeepsWritesBeyondWhatTheCopyReads) {
    Program p;
    p.view(
        [&] {
            p.relu("x", "t", 64);
        },
        row_major({32}),
        row_major({32})
    );
    EXPECT_FALSE(p.forward());
}

TEST(BufferForwardingPassTest, KeepsATransposeOfANodeThatCannotRelocate) {
    Program p;
    p.view(
        [&] {
            p.relu("x", "t");
        },
        transposed(),
        row_major({8, 8})
    );
    EXPECT_FALSE(p.forward());
    EXPECT_EQ(p.root().size(), 4);
}

TEST(BufferForwardingPassTest, MultipliesIntoTheTransposedResult) {
    Program p;
    math::tensor::MatMulNode* node = nullptr;
    p.view(
        [&] {
            node = &p.matmul("t");
        },
        transposed(),
        row_major({8, 8})
    );

    EXPECT_TRUE(p.forward());
    ASSERT_EQ(p.root().size(), 1);
    EXPECT_EQ(accessed(p.root().at(0)), (std::set<std::string>{"a", "b", "y"}));
    auto& layout = node->layout_y();
    EXPECT_TRUE(symbolic::eq(layout.get_stride(0), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(layout.get_stride(1), symbolic::integer(8)));
}

TEST(BufferForwardingPassTest, KeepsATransposeOfAGEMM) {
    Program p;
    p.view(
        [&] {
            auto& block = p.builder.add_block(p.root());
            auto& gemm = p.builder.add_library_node<math::blas::GEMMNode>(
                block,
                DebugInfo(),
                data_flow::ImplementationType_NONE,
                math::blas::BLAS_Precision::s,
                math::blas::BLAS_Layout::RowMajor,
                math::blas::BLAS_Transpose::No,
                math::blas::BLAS_Transpose::No,
                symbolic::integer(8),
                symbolic::integer(8),
                symbolic::integer(4),
                symbolic::integer(4),
                symbolic::integer(8),
                symbolic::integer(8)
            );
            p.builder.add_computational_memlet(block, p.builder.add_access(block, "a"), gemm, "__A", {}, POINTER);
            p.builder.add_computational_memlet(block, p.builder.add_access(block, "b"), gemm, "__B", {}, POINTER);
            p.builder.add_computational_memlet(block, p.builder.add_access(block, "t"), gemm, "__C", {}, POINTER);
            p.builder
                .add_computational_memlet(block, p.builder.add_constant(block, "1.0", FLOAT), gemm, "__alpha", {}, FLOAT);
            p.builder
                .add_computational_memlet(block, p.builder.add_constant(block, "0.0", FLOAT), gemm, "__beta", {}, FLOAT);
        },
        transposed(),
        row_major({8, 8})
    );
    EXPECT_FALSE(p.forward());
    EXPECT_TRUE(p.builder.subject().exists("t"));
}

TEST(BufferForwardingPassTest, WritesElementsIntoTheTransposedResult) {
    Program p;
    data_flow::Memlet* write = nullptr;
    p.view(
        [&] {
            write = &p.assign("t");
        },
        transposed(),
        row_major({8, 8})
    );

    EXPECT_TRUE(p.forward());
    EXPECT_FALSE(p.builder.subject().exists("t"));
    auto i = symbolic::symbol("i"), j = symbolic::symbol("j");
    ASSERT_EQ(write->subset().size(), 1);
    EXPECT_TRUE(symbolic::eq(write->subset().at(0), symbolic::add(i, symbolic::mul(symbolic::integer(8), j))));
    EXPECT_EQ(static_cast<const data_flow::AccessNode&>(write->dst()).data(), "y");
}

// t and y are declared as opaque pointers: their float accesses type the relocated write.
TEST(BufferForwardingPassTest, WritesElementsIntoAnOpaqueTransposedResult) {
    Program p{types::Pointer(), types::Pointer()};
    data_flow::Memlet* write = nullptr;
    p.view(
        [&] {
            write = &p.assign("t");
        },
        transposed(),
        row_major({8, 8})
    );

    EXPECT_TRUE(p.forward());
    EXPECT_FALSE(p.builder.subject().exists("t"));
    EXPECT_EQ(static_cast<const data_flow::AccessNode&>(write->dst()).data(), "y");
    EXPECT_EQ(write->base_type(), POINTER);
}

TEST(BufferForwardingPassTest, KeepsWritesBeyondWhatANarrowerCopyReads) {
    // t = relu(x) writes 64 floats (256 bytes); the copy into y reads t as 64 int8s (64 bytes).
    Program p;
    p.allocate("t", 256);
    p.relu("x", "t");
    auto& block = p.builder.add_block(p.root());
    auto layout = row_major({64});
    auto& copy = p.builder.add_library_node<math::tensor::TensorCopyNode>(block, DebugInfo(), layout, layout);
    types::Tensor bytes(types::Scalar(PrimitiveType::Int8), layout);
    p.builder.add_computational_memlet(block, p.builder.add_access(block, "t"), copy, "X", {}, bytes);
    p.builder.add_computational_memlet(block, p.builder.add_access(block, "y"), copy, "Y", {}, bytes);
    p.free("t");
    EXPECT_FALSE(p.forward());
}
