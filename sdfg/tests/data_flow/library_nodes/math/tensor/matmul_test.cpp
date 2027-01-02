#include <gtest/gtest.h>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/math/blas/dot_node.h"
#include "sdfg/data_flow/library_nodes/math/blas/gemm_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/passes/expansion/library_node_expansion_pass.h"
#include "sdfg/serializer/json_serializer.h"
#include "sdfg_debug_dump.h"

using namespace sdfg;

TEST(MatMulTest, MatMul_2D_SimpleMatrix) {
    // Test simple 2D matrix multiplication: A[M, K] @ B[K, N] = Y[M, N]
    builder::StructuredSDFGBuilder builder("sdfg_matmul_2d", FunctionType_CPU);

    auto& sdfg = builder.subject();

    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer desc_ptr(desc);

    builder.add_container("a", desc_ptr);
    builder.add_container("b", desc_ptr);
    builder.add_container("y", desc_ptr);

    auto& block = builder.add_block(sdfg.root());

    auto& a_node = builder.add_access(block, "a");
    auto& b_node = builder.add_access(block, "b");
    auto& y_node = builder.add_access(block, "y");

    // Shape A: [4, 8] (M=4, K=8)
    // Shape B: [8, 6] (K=8, N=6)
    // Output Y: [4, 6] (M=4, N=6)
    symbolic::MultiExpression shape_a = {symbolic::integer(4), symbolic::integer(8)};
    symbolic::MultiExpression shape_b = {symbolic::integer(8), symbolic::integer(6)};

    types::Tensor input_tensor_a(desc.primitive_type(), shape_a);
    types::Tensor input_tensor_b(desc.primitive_type(), shape_b);
    symbolic::MultiExpression output_shape = {symbolic::integer(4), symbolic::integer(6)};
    types::Tensor output_tensor(desc.primitive_type(), output_shape);

    auto& matmul_node = static_cast<math::tensor::MatMulNode&>(builder.add_library_node<math::tensor::MatMulNode>(
        block, DebugInfo(), math::tensor::TensorLayout(shape_a), math::tensor::TensorLayout(shape_b)
    ));

    builder.add_computational_memlet(block, a_node, matmul_node, "A", {}, input_tensor_a, block.debug_info());
    builder.add_computational_memlet(block, b_node, matmul_node, "B", {}, input_tensor_b, block.debug_info());
    builder.add_computational_memlet(block, y_node, matmul_node, "Y", {}, output_tensor, block.debug_info());

    dump_sdfg(sdfg, "0.before");

    // Check basic properties
    EXPECT_EQ(matmul_node.inputs().size(), 3);
    EXPECT_EQ(matmul_node.inputs()[math::tensor::MatMulNode::Y_INPUT_IDX], "Y");
    EXPECT_EQ(matmul_node.inputs()[math::tensor::MatMulNode::A_INPUT_IDX], "A");
    EXPECT_EQ(matmul_node.inputs()[math::tensor::MatMulNode::B_INPUT_IDX], "B");
    EXPECT_EQ(matmul_node.outputs().size(), 0);

    // Check dimensions
    EXPECT_TRUE(symbolic::eq(matmul_node.m(), symbolic::integer(4)));
    EXPECT_TRUE(symbolic::eq(matmul_node.n(), symbolic::integer(6)));
    EXPECT_TRUE(symbolic::eq(matmul_node.k(), symbolic::integer(8)));

    EXPECT_EQ(block.dataflow().nodes().size(), 4); // a, b, y, matmul

    sdfg.validate();

    // Test expansion
    analysis::AnalysisManager analysis_manager(sdfg);
    auto outcome = passes::expansion::
        expand_single_node(builder, analysis_manager, block, matmul_node, math::tensor::MatMulBlasExpander());
    EXPECT_TRUE(outcome.expanded);
    EXPECT_TRUE(outcome.block_removed);

    dump_sdfg(sdfg, "1.expanded");

    // After expansion, the root should contain a new sequence
    EXPECT_EQ(sdfg.root().size(), 1);
    auto& new_sequence = dyn_cast<structured_control_flow::Sequence&>(sdfg.root().at(0));

    // The sequence should contain:
    // 1. Reference block (creating references for batch offsets)
    // 2. GEMM block
    // Since no batch dimensions, just 2 blocks
    EXPECT_GE(new_sequence.size(), 2);

    // Find the GEMM block - it should contain the GEMMNode
    bool found_gemm = false;
    for (size_t i = 0; i < new_sequence.size(); ++i) {
        auto* blk = dyn_cast<structured_control_flow::Block*>(&new_sequence.at(i));
        if (blk) {
            for (auto& node : blk->dataflow().library_nodes()) {
                if (auto* gemm = dynamic_cast<math::blas::GEMMNode*>(node)) {
                    found_gemm = true;

                    // Check GEMM parameters
                    EXPECT_TRUE(symbolic::eq(gemm->m(), symbolic::integer(4)));
                    EXPECT_TRUE(symbolic::eq(gemm->n(), symbolic::integer(6)));
                    EXPECT_TRUE(symbolic::eq(gemm->k(), symbolic::integer(8)));
                    EXPECT_EQ(gemm->layout(), math::blas::BLAS_Layout::RowMajor);
                    EXPECT_EQ(gemm->trans_a(), math::blas::BLAS_Transpose::No);
                    EXPECT_EQ(gemm->trans_b(), math::blas::BLAS_Transpose::No);
                    EXPECT_EQ(gemm->precision(), math::blas::BLAS_Precision::s);

                    // Check GEMM has correct connections
                    auto& dataflow = gemm->get_parent();
                    EXPECT_EQ(dataflow.in_degree(*gemm), 5); // A, B, C, alpha, beta
                    EXPECT_EQ(dataflow.out_degree(*gemm), 0); // no output edge, C is written via the ptr
                }
            }
        }
    }
    EXPECT_TRUE(found_gemm);
}

TEST(MatMulTest, MatMul_3D_Batched) {
    // Test batched matrix multiplication: A[B, M, K] @ B[B, K, N] = Y[B, M, N]
    builder::StructuredSDFGBuilder builder("sdfg_matmul_3d", FunctionType_CPU);

    auto& sdfg = builder.subject();

    types::Scalar desc(types::PrimitiveType::Double);
    types::Pointer desc_ptr(desc);

    builder.add_container("a", desc_ptr);
    builder.add_container("b", desc_ptr);
    builder.add_container("y", desc_ptr);

    auto& block = builder.add_block(sdfg.root());

    auto& a_node = builder.add_access(block, "a");
    auto& b_node = builder.add_access(block, "b");
    auto& y_node = builder.add_access(block, "y");

    // Shape A: [2, 4, 8] (B=2, M=4, K=8)
    // Shape B: [2, 8, 6] (B=2, K=8, N=6)
    // Output Y: [2, 4, 6] (B=2, M=4, N=6)
    symbolic::MultiExpression shape_a = {symbolic::integer(2), symbolic::integer(4), symbolic::integer(8)};
    symbolic::MultiExpression shape_b = {symbolic::integer(2), symbolic::integer(8), symbolic::integer(6)};

    types::Tensor input_tensor_a(desc.primitive_type(), shape_a);
    types::Tensor input_tensor_b(desc.primitive_type(), shape_b);
    symbolic::MultiExpression output_shape = {symbolic::integer(2), symbolic::integer(4), symbolic::integer(6)};
    types::Tensor output_tensor(desc.primitive_type(), output_shape);

    auto& matmul_node = static_cast<math::tensor::MatMulNode&>(builder.add_library_node<math::tensor::MatMulNode>(
        block, DebugInfo(), math::tensor::TensorLayout(shape_a), math::tensor::TensorLayout(shape_b)
    ));

    builder.add_computational_memlet(block, a_node, matmul_node, "A", {}, input_tensor_a, block.debug_info());
    builder.add_computational_memlet(block, b_node, matmul_node, "B", {}, input_tensor_b, block.debug_info());
    builder.add_computational_memlet(block, y_node, matmul_node, "Y", {}, output_tensor, block.debug_info());

    dump_sdfg(sdfg, "0.init");

    // Check dimensions
    EXPECT_TRUE(symbolic::eq(matmul_node.m(), symbolic::integer(4)));
    EXPECT_TRUE(symbolic::eq(matmul_node.n(), symbolic::integer(6)));
    EXPECT_TRUE(symbolic::eq(matmul_node.k(), symbolic::integer(8)));

    sdfg.validate();

    // Test expansion
    analysis::AnalysisManager analysis_manager(sdfg);
    auto outcome = passes::expansion::
        expand_single_node(builder, analysis_manager, block, matmul_node, math::tensor::MatMulBlasExpander());

    dump_sdfg(sdfg, "1.expanded");
    EXPECT_TRUE(outcome.expanded);
    EXPECT_TRUE(outcome.block_removed);

    // After expansion, should have a map for the batch dimension
    EXPECT_EQ(sdfg.root().size(), 1);
    auto& new_sequence = dyn_cast<structured_control_flow::Sequence&>(sdfg.root().at(0));

    // Look for a Map (batch loop)
    bool found_batch_map = false;
    for (size_t i = 0; i < new_sequence.size(); ++i) {
        if (dyn_cast<structured_control_flow::Map*>(&new_sequence.at(i))) {
            found_batch_map = true;
            break;
        }
    }
    EXPECT_TRUE(found_batch_map);
}

TEST(MatMulTest, MatMul_WithSymbolicDimensions) {
    // Test matmul with symbolic dimensions
    builder::StructuredSDFGBuilder builder("sdfg_matmul_symbolic", FunctionType_CPU);

    auto& sdfg = builder.subject();

    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer desc_ptr(desc);

    builder.add_container("a", desc_ptr);
    builder.add_container("b", desc_ptr);
    builder.add_container("y", desc_ptr);
    builder.add_container("M", types::Scalar(types::PrimitiveType::UInt64));
    builder.add_container("N", types::Scalar(types::PrimitiveType::UInt64));
    builder.add_container("K", types::Scalar(types::PrimitiveType::UInt64));

    auto& block = builder.add_block(sdfg.root());

    auto& a_node = builder.add_access(block, "a");
    auto& b_node = builder.add_access(block, "b");
    auto& y_node = builder.add_access(block, "y");

    auto M = symbolic::symbol("M");
    auto N = symbolic::symbol("N");
    auto K = symbolic::symbol("K");

    symbolic::MultiExpression shape_a = {M, K};
    symbolic::MultiExpression shape_b = {K, N};

    types::Tensor input_tensor_a(desc.primitive_type(), shape_a);
    types::Tensor input_tensor_b(desc.primitive_type(), shape_b);
    symbolic::MultiExpression output_shape = {M, N};
    types::Tensor output_tensor(desc.primitive_type(), output_shape);

    auto& matmul_node = static_cast<math::tensor::MatMulNode&>(builder.add_library_node<math::tensor::MatMulNode>(
        block, DebugInfo(), math::tensor::TensorLayout(shape_a), math::tensor::TensorLayout(shape_b)
    ));

    builder.add_computational_memlet(block, a_node, matmul_node, "A", {}, input_tensor_a, block.debug_info());
    builder.add_computational_memlet(block, b_node, matmul_node, "B", {}, input_tensor_b, block.debug_info());
    builder.add_computational_memlet(block, y_node, matmul_node, "Y", {}, output_tensor, block.debug_info());

    // Check dimensions are symbolic
    EXPECT_TRUE(symbolic::eq(matmul_node.m(), M));
    EXPECT_TRUE(symbolic::eq(matmul_node.n(), N));
    EXPECT_TRUE(symbolic::eq(matmul_node.k(), K));

    // Check symbols() returns all symbolic dimensions
    auto syms = matmul_node.symbols();
    EXPECT_TRUE(syms.find(M) != syms.end());
    EXPECT_TRUE(syms.find(N) != syms.end());
    EXPECT_TRUE(syms.find(K) != syms.end());

    sdfg.validate();

    // Test expansion
    analysis::AnalysisManager analysis_manager(sdfg);
    auto outcome = passes::expansion::
        expand_single_node(builder, analysis_manager, block, matmul_node, math::tensor::MatMulBlasExpander());
    EXPECT_TRUE(outcome.expanded);
    EXPECT_TRUE(outcome.block_removed);

    // Verify GEMM node has symbolic dimensions
    bool found_gemm = false;
    auto& new_sequence = dyn_cast<structured_control_flow::Sequence&>(sdfg.root().at(0));
    for (size_t i = 0; i < new_sequence.size(); ++i) {
        auto* blk = dyn_cast<structured_control_flow::Block*>(&new_sequence.at(i));
        if (blk) {
            for (auto& node : blk->dataflow().library_nodes()) {
                if (auto* gemm = dynamic_cast<math::blas::GEMMNode*>(node)) {
                    found_gemm = true;
                    EXPECT_TRUE(symbolic::eq(gemm->m(), M));
                    EXPECT_TRUE(symbolic::eq(gemm->n(), N));
                    EXPECT_TRUE(symbolic::eq(gemm->k(), K));
                }
            }
        }
    }
    EXPECT_TRUE(found_gemm);
}

TEST(MatMulTest, MatMul_IntegerType_ReturnsFailure) {
    // Test that integer types are not supported (GEMM requires float)
    builder::StructuredSDFGBuilder builder("sdfg_matmul_int", FunctionType_CPU);

    auto& sdfg = builder.subject();

    types::Scalar desc(types::PrimitiveType::Int32);
    types::Pointer desc_ptr(desc);

    builder.add_container("a", desc_ptr);
    builder.add_container("b", desc_ptr);
    builder.add_container("y", desc_ptr);

    auto& block = builder.add_block(sdfg.root());

    auto& a_node = builder.add_access(block, "a");
    auto& b_node = builder.add_access(block, "b");
    auto& y_node = builder.add_access(block, "y");

    symbolic::MultiExpression shape_a = {symbolic::integer(4), symbolic::integer(8)};
    symbolic::MultiExpression shape_b = {symbolic::integer(8), symbolic::integer(6)};

    types::Tensor input_tensor_a(desc.primitive_type(), shape_a);
    types::Tensor input_tensor_b(desc.primitive_type(), shape_b);
    symbolic::MultiExpression output_shape = {symbolic::integer(4), symbolic::integer(6)};
    types::Tensor output_tensor(desc.primitive_type(), output_shape);

    auto& matmul_node = static_cast<math::tensor::MatMulNode&>(builder.add_library_node<math::tensor::MatMulNode>(
        block, DebugInfo(), math::tensor::TensorLayout(shape_a), math::tensor::TensorLayout(shape_b)
    ));

    builder.add_computational_memlet(block, a_node, matmul_node, "A", {}, input_tensor_a, block.debug_info());
    builder.add_computational_memlet(block, b_node, matmul_node, "B", {}, input_tensor_b, block.debug_info());
    builder.add_computational_memlet(block, y_node, matmul_node, "Y", {}, output_tensor, block.debug_info());

    sdfg.validate();

    // Test expansion - should fail for integer types
    analysis::AnalysisManager analysis_manager(sdfg);
    auto outcome = passes::expansion::
        expand_single_node(builder, analysis_manager, block, matmul_node, math::tensor::MatMulBlasExpander());
    EXPECT_FALSE(outcome.expanded);
    EXPECT_FALSE(outcome.block_removed);
}

TEST(MatMulTest, MatMul_NoCopyForDefaultStrides) {
    // Test that no malloc/free are created when strides are default (row-major)
    builder::StructuredSDFGBuilder builder("sdfg_matmul_no_copy", FunctionType_CPU);

    auto& sdfg = builder.subject();

    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer desc_ptr(desc);

    builder.add_container("a", desc_ptr);
    builder.add_container("b", desc_ptr);
    builder.add_container("y", desc_ptr);

    auto& block = builder.add_block(sdfg.root());

    auto& a_node = builder.add_access(block, "a");
    auto& b_node = builder.add_access(block, "b");
    auto& y_node = builder.add_access(block, "y");

    // Shape A: [4, 8], Shape B: [8, 6]
    symbolic::MultiExpression shape_a = {symbolic::integer(4), symbolic::integer(8)};
    symbolic::MultiExpression shape_b = {symbolic::integer(8), symbolic::integer(6)};

    // Default row-major strides (empty = auto-computed)
    symbolic::MultiExpression strides_a = {};
    symbolic::MultiExpression strides_b = {};

    // No offset
    auto offset_a = symbolic::integer(0);
    auto offset_b = symbolic::integer(0);

    types::Tensor input_tensor_a(desc.primitive_type(), shape_a);
    types::Tensor input_tensor_b(desc.primitive_type(), shape_b);
    symbolic::MultiExpression output_shape = {symbolic::integer(4), symbolic::integer(6)};
    types::Tensor output_tensor(desc.primitive_type(), output_shape);

    auto& matmul_node = static_cast<math::tensor::MatMulNode&>(builder.add_library_node<math::tensor::MatMulNode>(
        block,
        DebugInfo(),
        math::tensor::TensorLayout(shape_a, strides_a, offset_a),
        math::tensor::TensorLayout(shape_b, strides_b, offset_b)
    ));

    builder.add_computational_memlet(block, a_node, matmul_node, "A", {}, input_tensor_a, block.debug_info());
    builder.add_computational_memlet(block, b_node, matmul_node, "B", {}, input_tensor_b, block.debug_info());
    builder.add_computational_memlet(block, y_node, matmul_node, "Y", {}, output_tensor, block.debug_info());

    sdfg.validate();

    // Test expansion
    analysis::AnalysisManager analysis_manager(sdfg);
    auto outcome = passes::expansion::
        expand_single_node(builder, analysis_manager, block, matmul_node, math::tensor::MatMulBlasExpander());
    EXPECT_TRUE(outcome.expanded);
    EXPECT_TRUE(outcome.block_removed);

    // Verify no malloc or free nodes exist (no copies needed)
    EXPECT_EQ(sdfg.root().size(), 1);
    auto& new_sequence = dyn_cast<structured_control_flow::Sequence&>(sdfg.root().at(0));

    int malloc_count = 0;
    int free_count = 0;
    bool found_gemm = false;

    for (size_t i = 0; i < new_sequence.size(); ++i) {
        auto* blk = dyn_cast<structured_control_flow::Block*>(&new_sequence.at(i));
        if (blk) {
            for (auto& node : blk->dataflow().library_nodes()) {
                if (dynamic_cast<stdlib::MallocNode*>(node)) {
                    malloc_count++;
                }
                if (dynamic_cast<math::blas::GEMMNode*>(node)) {
                    found_gemm = true;
                }
                if (dynamic_cast<stdlib::FreeNode*>(node)) {
                    free_count++;
                }
            }
        }
    }

    // No malloc or free should be needed for default strides
    EXPECT_EQ(malloc_count, 0) << "No MallocNode expected for default strides";
    EXPECT_EQ(free_count, 0) << "No FreeNode expected for default strides";
    EXPECT_TRUE(found_gemm) << "GEMMNode should still be present";
}

// The MatMul node reports each operand's consumed affine layout through its
// pointer access metadata, so memory::LayoutAnalysis can localize a whole operand.
TEST(MatMulTest, MatMul_ConsumedLayout) {
    builder::StructuredSDFGBuilder builder("matmul_consumed_layout", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& block = builder.add_block(sdfg.root());

    symbolic::MultiExpression shape_a = {symbolic::integer(4), symbolic::integer(8)}; // M=4, K=8
    symbolic::MultiExpression shape_b = {symbolic::integer(8), symbolic::integer(6)}; // K=8, N=6
    auto& mm = static_cast<math::tensor::MatMulNode&>(builder.add_library_node<math::tensor::MatMulNode>(
        block, DebugInfo(), math::tensor::TensorLayout(shape_a), math::tensor::TensorLayout(shape_b)
    ));

    auto a = mm.pointer_access_type(math::tensor::MatMulNode::A_INPUT_IDX);
    ASSERT_NE(a, nullptr);
    EXPECT_TRUE(a->may_contain_reads());
    EXPECT_FALSE(a->may_contain_writes());
    auto a_read = a->access_read_pattern();
    ASSERT_NE(a_read, nullptr);
    ASSERT_NE(a_read->layout(), nullptr);
    EXPECT_TRUE(symbolic::eq(a_read->layout()->get_dim(0), symbolic::integer(4)));
    EXPECT_TRUE(symbolic::eq(a_read->layout()->get_dim(1), symbolic::integer(8)));

    auto b = mm.pointer_access_type(math::tensor::MatMulNode::B_INPUT_IDX);
    auto b_read = b->access_read_pattern();
    ASSERT_NE(b_read, nullptr);
    ASSERT_NE(b_read->layout(), nullptr);
    EXPECT_TRUE(symbolic::eq(b_read->layout()->get_dim(0), symbolic::integer(8)));
    EXPECT_TRUE(symbolic::eq(b_read->layout()->get_dim(1), symbolic::integer(6)));

    auto y = mm.pointer_access_type(math::tensor::MatMulNode::Y_INPUT_IDX);
    ASSERT_NE(y, nullptr);
    EXPECT_TRUE(y->may_contain_writes());
    auto y_write = y->access_write_pattern();
    ASSERT_NE(y_write, nullptr);
    ASSERT_NE(y_write->layout(), nullptr);
    EXPECT_TRUE(symbolic::eq(y_write->layout()->get_dim(0), symbolic::integer(4)));
    EXPECT_TRUE(symbolic::eq(y_write->layout()->get_dim(1), symbolic::integer(6)));
}

namespace {

/// Y = A @ B with A[4, 8], B[8, 6] of element type @p input and Y[4, 6] of @p output.
math::tensor::MatMulNode& add_typed_matmul(
    builder::StructuredSDFGBuilder& builder,
    types::PrimitiveType input,
    types::PrimitiveType output,
    const math::tensor::ContractionTypes& node_types
) {
    auto& sdfg = builder.subject();
    builder.add_container("a", types::Pointer(types::Scalar(input)), true);
    builder.add_container("b", types::Pointer(types::Scalar(input)), true);
    builder.add_container("y", types::Pointer(types::Scalar(output)), true);
    auto& block = builder.add_block(sdfg.root());
    auto& a_node = builder.add_access(block, "a");
    auto& b_node = builder.add_access(block, "b");
    auto& y_node = builder.add_access(block, "y");

    symbolic::MultiExpression shape_a = {symbolic::integer(4), symbolic::integer(8)};
    symbolic::MultiExpression shape_b = {symbolic::integer(8), symbolic::integer(6)};
    symbolic::MultiExpression shape_y = {symbolic::integer(4), symbolic::integer(6)};
    auto& matmul = static_cast<math::tensor::MatMulNode&>(builder.add_library_node<math::tensor::MatMulNode>(
        block, DebugInfo(), math::tensor::TensorLayout(shape_a), math::tensor::TensorLayout(shape_b), node_types
    ));
    builder.add_computational_memlet(block, a_node, matmul, "A", {}, types::Tensor(input, shape_a));
    builder.add_computational_memlet(block, b_node, matmul, "B", {}, types::Tensor(input, shape_b));
    builder.add_computational_memlet(block, y_node, matmul, "Y", {}, types::Tensor(output, shape_y));
    return matmul;
}

structured_control_flow::Block& block_of(math::tensor::MatMulNode& node) {
    return static_cast<structured_control_flow::Block&>(*node.get_parent().get_parent());
}

bool has_tasklet(structured_control_flow::ControlFlowNode& node, data_flow::TaskletCode code) {
    if (auto* block = dynamic_cast<structured_control_flow::Block*>(&node)) {
        for (auto* tasklet : block->dataflow().tasklets()) {
            if (tasklet->code() == code) {
                return true;
            }
        }
    } else if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t i = 0; i < sequence->size(); i++) {
            if (has_tasklet(sequence->at(i), code)) {
                return true;
            }
        }
    } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
        return has_tasklet(loop->root(), code);
    }
    return false;
}

/// The first serialized library node with code @p code in @p j.
nlohmann::json* find_library_node(nlohmann::json& j, const std::string& code) {
    if (j.is_object()) {
        if (j.contains("code") && j["code"].is_string() && j["code"] == code) {
            return &j;
        }
        for (auto& [_, value] : j.items()) {
            if (auto* found = find_library_node(value, code)) {
                return found;
            }
        }
    } else if (j.is_array()) {
        for (auto& value : j) {
            if (auto* found = find_library_node(value, code)) {
                return found;
            }
        }
    }
    return nullptr;
}

math::tensor::MatMulNode* find_matmul(structured_control_flow::Sequence& root) {
    for (size_t i = 0; i < root.size(); i++) {
        if (auto* block = dynamic_cast<structured_control_flow::Block*>(&root.at(i))) {
            for (auto* node : block->dataflow().library_nodes()) {
                if (auto* matmul = dynamic_cast<math::tensor::MatMulNode*>(node)) {
                    return matmul;
                }
            }
        }
    }
    return nullptr;
}

} // namespace

TEST(MatMulTest, MatMul_Int8ToInt32_ExplicitTypes) {
    builder::StructuredSDFGBuilder builder("sdfg_matmul_int8", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& matmul = add_typed_matmul(
        builder,
        types::PrimitiveType::Int8,
        types::PrimitiveType::Int32,
        {types::PrimitiveType::Int8, types::PrimitiveType::Void, types::PrimitiveType::Int32}
    );
    EXPECT_NO_THROW(sdfg.validate());

    EXPECT_EQ(matmul.input_type(), types::PrimitiveType::Int8);
    EXPECT_EQ(matmul.accumulator_type(), types::PrimitiveType::Int32);
    EXPECT_EQ(matmul.output_type(), types::PrimitiveType::Int32);
    EXPECT_FALSE(matmul.uniform_quantization(matmul.get_parent()).has_value());

    // BLAS has no mixed-type GEMM; the naive expansion accumulates in Int32.
    auto& block = block_of(matmul);
    analysis::AnalysisManager analysis_manager(builder.subject());
    auto blas = passes::expansion::
        expand_single_node(builder, analysis_manager, block, matmul, math::tensor::MatMulBlasExpander());
    EXPECT_FALSE(blas.expanded);

    auto naive = passes::expansion::
        expand_single_node(builder, analysis_manager, block, matmul, math::tensor::MatMulNaiveExpander());
    EXPECT_TRUE(naive.expanded);
    EXPECT_NO_THROW(sdfg.validate());
    EXPECT_TRUE(has_tasklet(sdfg.root(), data_flow::TaskletCode::int_mul));
    EXPECT_TRUE(has_tasklet(sdfg.root(), data_flow::TaskletCode::int_add));
}

TEST(MatMulTest, MatMul_MixedTypes_Inferred) {
    builder::StructuredSDFGBuilder builder("sdfg_matmul_inferred", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& matmul = add_typed_matmul(
        builder, types::PrimitiveType::Int8, types::PrimitiveType::Int32, math::tensor::ContractionTypes{}
    );
    EXPECT_NO_THROW(sdfg.validate());

    EXPECT_EQ(matmul.input_type(), types::PrimitiveType::Int8);
    EXPECT_EQ(matmul.accumulator_type(), types::PrimitiveType::Int32);
    EXPECT_EQ(matmul.output_type(), types::PrimitiveType::Int32);
}

TEST(MatMulTest, MatMul_Uniform_Inferred) {
    builder::StructuredSDFGBuilder builder("sdfg_matmul_uniform", FunctionType_CPU);
    auto& matmul = add_typed_matmul(
        builder, types::PrimitiveType::Float, types::PrimitiveType::Float, math::tensor::ContractionTypes{}
    );
    EXPECT_EQ(matmul.uniform_quantization(matmul.get_parent()), types::PrimitiveType::Float);
}

TEST(MatMulTest, MatMul_InputTypeMismatch_Throws) {
    builder::StructuredSDFGBuilder builder("sdfg_matmul_mismatch", FunctionType_CPU);
    auto& sdfg = builder.subject();
    add_typed_matmul(
        builder,
        types::PrimitiveType::Float,
        types::PrimitiveType::Int32,
        {types::PrimitiveType::Int8, types::PrimitiveType::Void, types::PrimitiveType::Int32}
    );
    EXPECT_THROW(sdfg.validate(), InvalidSDFGException);
}

TEST(MatMulTest, MatMul_WiderAccumulator_SumsInABufferOfItsType) {
    builder::StructuredSDFGBuilder builder("sdfg_matmul_wide_acc", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& matmul = add_typed_matmul(
        builder,
        types::PrimitiveType::Half,
        types::PrimitiveType::Half,
        {types::PrimitiveType::Half, types::PrimitiveType::Float, types::PrimitiveType::Half}
    );
    EXPECT_NO_THROW(sdfg.validate());
    EXPECT_EQ(matmul.accumulator_type(), types::PrimitiveType::Float);
    EXPECT_FALSE(matmul.uniform_quantization(matmul.get_parent()).has_value());

    analysis::AnalysisManager analysis_manager(builder.subject());
    auto naive = passes::expansion::
        expand_single_node(builder, analysis_manager, block_of(matmul), matmul, math::tensor::MatMulNaiveExpander());
    EXPECT_TRUE(naive.expanded);
    EXPECT_NO_THROW(sdfg.validate());
}

TEST(MatMulTest, MatMul_Int8SummedInInt32IntoFloat_ConvertsTheBuffer) {
    builder::StructuredSDFGBuilder builder("sdfg_matmul_int8_float", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& matmul = add_typed_matmul(
        builder,
        types::PrimitiveType::Int8,
        types::PrimitiveType::Float,
        {types::PrimitiveType::Int8, types::PrimitiveType::Int32, types::PrimitiveType::Float}
    );
    EXPECT_NO_THROW(sdfg.validate());

    analysis::AnalysisManager analysis_manager(builder.subject());
    auto naive = passes::expansion::
        expand_single_node(builder, analysis_manager, block_of(matmul), matmul, math::tensor::MatMulNaiveExpander());
    ASSERT_TRUE(naive.expanded);
    EXPECT_NO_THROW(sdfg.validate());
    EXPECT_TRUE(has_tasklet(sdfg.root(), data_flow::TaskletCode::int_mul));
    EXPECT_TRUE(has_tasklet(sdfg.root(), data_flow::TaskletCode::int_add));

    // Malloc, init, accumulate, convert into Y, free: the products sum in an Int32 buffer.
    structured_control_flow::Sequence* expansion = nullptr;
    for (size_t i = 0; i < sdfg.root().size(); i++) {
        expansion = expansion ? expansion : dynamic_cast<structured_control_flow::Sequence*>(&sdfg.root().at(i));
    }
    ASSERT_NE(expansion, nullptr);
    ASSERT_EQ(expansion->size(), 5);
    auto library_code = [&](size_t index) {
        auto& block = dynamic_cast<structured_control_flow::Block&>(expansion->at(index));
        return (*block.dataflow().library_nodes().begin())->code().value();
    };
    EXPECT_EQ(library_code(0), "Malloc");
    EXPECT_EQ(library_code(4), "Free");
    std::string buffer;
    for (auto& name : sdfg.containers()) {
        if (name.starts_with("_acc")) {
            buffer = name;
        }
    }
    ASSERT_FALSE(buffer.empty());
    EXPECT_EQ(builder.declared_type(buffer)->primitive_type(), types::PrimitiveType::Int32);
    auto& conversion = dynamic_cast<structured_control_flow::Map&>(expansion->at(3));
    auto& inner = dynamic_cast<structured_control_flow::Map&>(conversion.root().at(0));
    auto& block = dynamic_cast<structured_control_flow::Block&>(inner.root().at(0));
    std::set<std::string> read, written;
    for (auto& memlet : block.dataflow().edges()) {
        if (auto* src = dynamic_cast<const data_flow::AccessNode*>(&memlet.src())) {
            read.insert(src->data());
        }
        if (auto* dst = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst())) {
            written.insert(dst->data());
        }
    }
    EXPECT_EQ(read, std::set<std::string>{buffer});
    EXPECT_EQ(written.size(), 1);
    EXPECT_FALSE(written.contains(buffer));
}

TEST(MatMulTest, MatMul_Types_SerializationRoundTrip) {
    builder::StructuredSDFGBuilder builder("sdfg_matmul_serialize", FunctionType_CPU);
    math::tensor::ContractionTypes node_types{
        types::PrimitiveType::Int8, types::PrimitiveType::Int32, types::PrimitiveType::Int32
    };
    add_typed_matmul(builder, types::PrimitiveType::Int8, types::PrimitiveType::Int32, node_types);

    serializer::JSONSerializer serializer;
    auto j = serializer.serialize(builder.subject());
    auto* node_json = find_library_node(j, math::tensor::LibraryNodeType_MatMul.value());
    ASSERT_NE(node_json, nullptr);
    // Older readers see no single type.
    EXPECT_EQ((*node_json)["result_quant"].get<types::PrimitiveType>(), types::PrimitiveType::Void);

    auto restored = serializer.deserialize(j);
    auto* matmul = find_matmul(restored->root());
    ASSERT_NE(matmul, nullptr);
    EXPECT_EQ(matmul->types(), node_types);
}

TEST(MatMulTest, MatMul_Types_LegacyDeserialization) {
    builder::StructuredSDFGBuilder builder("sdfg_matmul_legacy", FunctionType_CPU);
    add_typed_matmul(
        builder,
        types::PrimitiveType::Float,
        types::PrimitiveType::Float,
        math::tensor::ContractionTypes::uniform(types::PrimitiveType::Float)
    );

    serializer::JSONSerializer serializer;
    auto j = serializer.serialize(builder.subject());
    auto* node_json = find_library_node(j, math::tensor::LibraryNodeType_MatMul.value());
    ASSERT_NE(node_json, nullptr);
    EXPECT_EQ((*node_json)["result_quant"].get<types::PrimitiveType>(), types::PrimitiveType::Float);
    node_json->erase("input_type");
    node_json->erase("accumulator_type");
    node_json->erase("output_type");

    auto restored = serializer.deserialize(j);
    auto* matmul = find_matmul(restored->root());
    ASSERT_NE(matmul, nullptr);
    EXPECT_EQ(matmul->types(), math::tensor::ContractionTypes::uniform(types::PrimitiveType::Float));
}

TEST(MatMulTest, MatMul_Naive_PointerMemletsUseLayouts) {
    // Pointer memlets, as einsum detection creates them: the layouts address the operands, here B transposed.
    builder::StructuredSDFGBuilder builder("sdfg_matmul_naive_pointer", FunctionType_CPU);
    auto& sdfg = builder.subject();
    types::Pointer pointer{types::Scalar(types::PrimitiveType::Int32)};
    builder.add_container("a", pointer, true);
    builder.add_container("b", pointer, true);
    builder.add_container("y", pointer, true);
    auto& block = builder.add_block(sdfg.root());
    auto m = symbolic::integer(4), n = symbolic::integer(6), k = symbolic::integer(8);
    math::tensor::TensorLayout layout_b_transposed({k, n}, {symbolic::one(), k}, symbolic::zero());
    auto& matmul = static_cast<math::tensor::MatMulNode&>(builder.add_library_node<math::tensor::MatMulNode>(
        block, DebugInfo(), math::tensor::TensorLayout({m, k}), layout_b_transposed
    ));
    builder.add_computational_memlet(block, builder.add_access(block, "a"), matmul, "A", {}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "b"), matmul, "B", {}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "y"), matmul, "Y", {}, pointer);
    EXPECT_NO_THROW(sdfg.validate());

    analysis::AnalysisManager analysis_manager(builder.subject());
    auto outcome = passes::expansion::
        expand_single_node(builder, analysis_manager, block, matmul, math::tensor::MatMulNaiveExpander());
    ASSERT_TRUE(outcome.expanded);
    EXPECT_NO_THROW(sdfg.validate());

    // Every access to b is linear, k + 8 j for the transposed layout.
    std::function<void(structured_control_flow::ControlFlowNode&)> check = [&](auto& node) {
        if (auto* inner = dynamic_cast<structured_control_flow::Block*>(&node)) {
            for (auto& memlet : inner->dataflow().edges()) {
                auto* source = dynamic_cast<const data_flow::AccessNode*>(&memlet.src());
                if (source && source->data() == "b") {
                    ASSERT_EQ(memlet.subset().size(), 1);
                    EXPECT_NE(memlet.subset().at(0)->__str__().find("8*"), std::string::npos)
                        << memlet.subset().at(0)->__str__();
                }
            }
        } else if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
            for (size_t i = 0; i < sequence->size(); i++) {
                check(sequence->at(i));
            }
        } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
            check(loop->root());
        }
    };
    check(sdfg.root());
}

TEST(MatMulTest, MatMul_Naive_OuterLoopsExcludedFromFusion) {
    // Y[2, 4, 6] = A[2, 4, 8] @ B[2, 8, 6]: init and accumulate nests each start with a batch map.
    builder::StructuredSDFGBuilder builder("sdfg_matmul_naive_no_fusion", FunctionType_CPU);
    auto& sdfg = builder.subject();
    types::Scalar desc(types::PrimitiveType::Double);
    types::Pointer desc_ptr(desc);
    builder.add_container("a", desc_ptr, true);
    builder.add_container("b", desc_ptr, true);
    builder.add_container("y", desc_ptr, true);
    auto& block = builder.add_block(sdfg.root());

    symbolic::MultiExpression shape_a = {symbolic::integer(2), symbolic::integer(4), symbolic::integer(8)};
    symbolic::MultiExpression shape_b = {symbolic::integer(2), symbolic::integer(8), symbolic::integer(6)};
    symbolic::MultiExpression shape_y = {symbolic::integer(2), symbolic::integer(4), symbolic::integer(6)};
    auto& matmul = static_cast<math::tensor::MatMulNode&>(builder.add_library_node<math::tensor::MatMulNode>(
        block, DebugInfo(), math::tensor::TensorLayout(shape_a), math::tensor::TensorLayout(shape_b)
    ));
    builder.add_computational_memlet(block, builder.add_access(block, "a"), matmul, "A", {}, desc_ptr);
    builder.add_computational_memlet(block, builder.add_access(block, "b"), matmul, "B", {}, desc_ptr);
    builder.add_computational_memlet(block, builder.add_access(block, "y"), matmul, "Y", {}, desc_ptr);
    EXPECT_NO_THROW(sdfg.validate());

    analysis::AnalysisManager analysis_manager(builder.subject());
    auto outcome = passes::expansion::
        expand_single_node(builder, analysis_manager, block, matmul, math::tensor::MatMulNaiveExpander());
    ASSERT_TRUE(outcome.expanded);
    EXPECT_NO_THROW(sdfg.validate());

    ASSERT_EQ(sdfg.root().size(), 1);
    auto& new_sequence = dyn_cast<structured_control_flow::Sequence&>(sdfg.root().at(0));
    ASSERT_EQ(new_sequence.size(), 2);
    for (size_t i = 0; i < new_sequence.size(); i++) {
        auto* batch_map = dyn_cast<structured_control_flow::Map*>(&new_sequence.at(i));
        ASSERT_NE(batch_map, nullptr);
        EXPECT_TRUE(structured_control_flow::ScheduleType_NoFusion::is_set(batch_map->schedule_type()));
        // Only the outermost loop of the init nest (index 0) is certified as zero init.
        EXPECT_EQ(structured_control_flow::ScheduleType_ZeroInit::is_set(batch_map->schedule_type()), i == 0);

        ASSERT_EQ(batch_map->root().size(), 1);
        auto* i_map = dyn_cast<structured_control_flow::Map*>(&batch_map->root().at(0));
        ASSERT_NE(i_map, nullptr);
        EXPECT_FALSE(structured_control_flow::ScheduleType_NoFusion::is_set(i_map->schedule_type()));
        EXPECT_FALSE(structured_control_flow::ScheduleType_ZeroInit::is_set(i_map->schedule_type()));
    }
}

TEST(MatMulTest, MatMul_LayoutYSymbols_CollectedAndReplaced) {
    builder::StructuredSDFGBuilder builder("sdfg_matmul_layout_y_symbols", FunctionType_CPU);
    types::Pointer desc_ptr{types::Scalar(types::PrimitiveType::Float)};
    builder.add_container("a", desc_ptr, true);
    builder.add_container("b", desc_ptr, true);
    builder.add_container("y", desc_ptr, true);
    auto& block = builder.add_block(builder.subject().root());

    auto p = symbolic::symbol("p");
    auto q = symbolic::symbol("q");
    math::tensor::TensorLayout layout_a({symbolic::integer(4), symbolic::integer(8)});
    math::tensor::TensorLayout layout_b({symbolic::integer(8), symbolic::integer(6)});
    math::tensor::TensorLayout layout_y(
        {symbolic::integer(4), symbolic::integer(6)},
        {symbolic::integer(6), symbolic::one()},
        symbolic::mul(p, symbolic::integer(24))
    );
    auto& matmul = static_cast<math::tensor::MatMulNode&>(builder.add_library_node<math::tensor::MatMulNode>(
        block,
        DebugInfo(),
        layout_a,
        layout_b,
        math::tensor::ContractionTypes::uniform(types::PrimitiveType::Float),
        &layout_y
    ));
    EXPECT_TRUE(matmul.symbols().contains(p));

    matmul.replace(p, q);
    EXPECT_TRUE(symbolic::eq(matmul.layout_y().offset(), symbolic::mul(q, symbolic::integer(24))));

    matmul.replace(symbolic::ExpressionMapping{{q, p}});
    EXPECT_TRUE(symbolic::eq(matmul.layout_y().offset(), symbolic::mul(p, symbolic::integer(24))));
}

namespace {

/// The IfElse nodes under @p node, outermost first.
void collect_branches(structured_control_flow::ControlFlowNode& node, std::vector<structured_control_flow::IfElse*>& out) {
    if (auto* branches = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
        out.push_back(branches);
        for (size_t i = 0; i < branches->size(); i++) {
            collect_branches(branches->at(i).first, out);
        }
    } else if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t i = 0; i < sequence->size(); i++) {
            collect_branches(sequence->at(i), out);
        }
    } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
        collect_branches(loop->root(), out);
    }
}

} // namespace

TEST(MatMulTest, MatMul_Accumulate_SerializationRoundTripAndReplace) {
    builder::StructuredSDFGBuilder builder("sdfg_matmul_accumulate", FunctionType_CPU);
    builder.add_container("p", types::Scalar(types::PrimitiveType::Int64));
    auto& matmul = add_typed_matmul(
        builder,
        types::PrimitiveType::Float,
        types::PrimitiveType::Float,
        math::tensor::ContractionTypes::uniform(types::PrimitiveType::Float)
    );
    auto p = symbolic::symbol("p");
    matmul.set_accumulate(symbolic::Lt(symbolic::zero(), p));
    EXPECT_TRUE(matmul.symbols().contains(p));

    serializer::JSONSerializer serializer;
    auto j = serializer.serialize(builder.subject());
    auto restored = serializer.deserialize(j);
    auto* copy = find_matmul(restored->root());
    ASSERT_NE(copy, nullptr);
    EXPECT_TRUE(symbolic::eq(copy->accumulate(), symbolic::Lt(symbolic::zero(), p)));

    auto q = symbolic::symbol("q");
    matmul.replace(p, q);
    EXPECT_TRUE(symbolic::eq(matmul.accumulate(), symbolic::Lt(symbolic::zero(), q)));
}

TEST(MatMulTest, MatMul_Accumulate_NaiveInitializesOnlyWhereItOverwrites) {
    builder::StructuredSDFGBuilder builder("sdfg_matmul_accumulate_naive", FunctionType_CPU);
    auto& sdfg = builder.subject();
    builder.add_container("p", types::Scalar(types::PrimitiveType::Int64), true);
    auto& matmul = add_typed_matmul(
        builder,
        types::PrimitiveType::Float,
        types::PrimitiveType::Float,
        math::tensor::ContractionTypes::uniform(types::PrimitiveType::Float)
    );
    auto accumulate = symbolic::Lt(symbolic::zero(), symbolic::symbol("p"));
    matmul.set_accumulate(accumulate);
    EXPECT_NE(matmul.pointer_access_type(math::tensor::MatMulNode::Y_INPUT_IDX), nullptr);

    analysis::AnalysisManager analysis_manager(sdfg);
    auto& block = block_of(matmul);
    EXPECT_FALSE(
        passes::expansion::expand_single_node(builder, analysis_manager, block, matmul, math::tensor::MatMulBlasExpander())
            .expanded
    );
    ASSERT_TRUE(
        passes::expansion::expand_single_node(builder, analysis_manager, block, matmul, math::tensor::MatMulNaiveExpander())
            .expanded
    );
    EXPECT_NO_THROW(sdfg.validate());

    // The zero init is guarded by !accumulate and no longer certified as ZeroInit.
    std::vector<structured_control_flow::IfElse*> branches;
    collect_branches(sdfg.root(), branches);
    ASSERT_EQ(branches.size(), 1);
    ASSERT_EQ(branches[0]->size(), 1);
    EXPECT_TRUE(symbolic::eq(branches[0]->at(0).second, symbolic::Not(accumulate)));
    auto& sequence = dyn_cast<structured_control_flow::Sequence&>(sdfg.root().at(0));
    auto& init = dyn_cast<structured_control_flow::StructuredLoop&>(sequence.at(0));
    EXPECT_FALSE(structured_control_flow::ScheduleType_ZeroInit::is_set(init.schedule_type()));
}

TEST(MatMulTest, MatMul_Accumulate_AlwaysSkipsTheInit) {
    builder::StructuredSDFGBuilder builder("sdfg_matmul_accumulate_always", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& matmul = add_typed_matmul(
        builder,
        types::PrimitiveType::Float,
        types::PrimitiveType::Float,
        math::tensor::ContractionTypes::uniform(types::PrimitiveType::Float)
    );
    matmul.set_accumulate(symbolic::__true__());

    analysis::AnalysisManager analysis_manager(sdfg);
    ASSERT_TRUE(
        passes::expansion::
            expand_single_node(builder, analysis_manager, block_of(matmul), matmul, math::tensor::MatMulNaiveExpander())
                .expanded
    );
    auto& sequence = dyn_cast<structured_control_flow::Sequence&>(sdfg.root().at(0));
    EXPECT_EQ(sequence.size(), 1);
}

TEST(MatMulTest, MatMul_Accumulate_WiderAccumulatorStartsFromY) {
    builder::StructuredSDFGBuilder builder("sdfg_matmul_accumulate_wide", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& matmul = add_typed_matmul(
        builder,
        types::PrimitiveType::Int8,
        types::PrimitiveType::Float,
        {types::PrimitiveType::Int8, types::PrimitiveType::Int32, types::PrimitiveType::Float}
    );
    matmul.set_accumulate(symbolic::__true__());

    analysis::AnalysisManager analysis_manager(sdfg);
    ASSERT_TRUE(
        passes::expansion::
            expand_single_node(builder, analysis_manager, block_of(matmul), matmul, math::tensor::MatMulNaiveExpander())
                .expanded
    );
    EXPECT_NO_THROW(sdfg.validate());

    // Malloc, init, accumulate, convert, free: the init copies Y into the buffer unconditionally.
    std::vector<structured_control_flow::IfElse*> branches;
    collect_branches(sdfg.root(), branches);
    EXPECT_TRUE(branches.empty());
    auto& sequence = dyn_cast<structured_control_flow::Sequence&>(sdfg.root().at(0));
    ASSERT_EQ(sequence.size(), 5);
    auto& init_i = dyn_cast<structured_control_flow::StructuredLoop&>(sequence.at(1));
    auto& init_j = dyn_cast<structured_control_flow::StructuredLoop&>(init_i.root().at(0));
    auto& init = dyn_cast<structured_control_flow::Block&>(init_j.root().at(0));
    std::set<std::string> read;
    for (auto& memlet : init.dataflow().edges()) {
        if (auto* src = dynamic_cast<const data_flow::AccessNode*>(&memlet.src())) {
            read.insert(src->data());
        }
    }
    EXPECT_EQ(read, std::set<std::string>{"y"});
}

namespace {

/// A double MatMul of a, b into y with the given layouts, expanded for BLAS, lowering dot products if @p lower_dots;
/// the library nodes left, which @p expands tells whether the expander replaced.
std::vector<data_flow::LibraryNode*> expand_for_blas(
    builder::StructuredSDFGBuilder& builder,
    const math::tensor::TensorLayout& a,
    const math::tensor::TensorLayout& b,
    const math::tensor::TensorLayout& y,
    bool accumulate = false,
    bool lower_dots = false,
    bool expands = true
) {
    auto& sdfg = builder.subject();
    types::Pointer pointer{types::Scalar(types::PrimitiveType::Double)};
    for (auto name : {"a", "b", "y"}) {
        builder.add_container(name, pointer, true);
    }
    auto& block = builder.add_block(sdfg.root());
    auto& matmul = static_cast<
        math::tensor::MatMulNode&>(builder.add_library_node<
                                   math::tensor::MatMulNode>(block, DebugInfo(), a, b, types::PrimitiveType::Double, &y));
    if (accumulate) {
        matmul.set_accumulate(symbolic::__true__());
    }
    builder.add_computational_memlet(block, builder.add_access(block, "a"), matmul, "A", {}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "b"), matmul, "B", {}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "y"), matmul, "Y", {}, pointer);

    analysis::AnalysisManager analysis_manager(sdfg);
    math::tensor::MatMulBlasExpander expander(false, false, lower_dots);
    EXPECT_EQ(passes::expansion::expand_single_node(builder, analysis_manager, block, matmul, expander).expanded, expands);
    EXPECT_NO_THROW(sdfg.validate());

    std::vector<data_flow::LibraryNode*> nodes;
    std::function<void(structured_control_flow::ControlFlowNode&)> collect =
        [&](structured_control_flow::ControlFlowNode& node) {
            if (auto* found = dynamic_cast<structured_control_flow::Block*>(&node)) {
                for (auto* library_node : found->dataflow().library_nodes()) {
                    nodes.push_back(library_node);
                }
            } else if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
                for (size_t i = 0; i < sequence->size(); i++) {
                    collect(sequence->at(i));
                }
            }
        };
    collect(sdfg.root());
    return nodes;
}

/// The subset of the reference memlet viewing @p container.
data_flow::Subset view_of(builder::StructuredSDFGBuilder& builder, const std::string& container) {
    auto& sequence = dyn_cast<structured_control_flow::Sequence&>(builder.subject().root().at(0));
    auto& refs = dyn_cast<structured_control_flow::Block&>(sequence.at(0));
    for (auto& memlet : refs.dataflow().edges()) {
        if (static_cast<const data_flow::AccessNode&>(memlet.src()).data() == container) {
            return memlet.subset();
        }
    }
    return {};
}

} // namespace

TEST(MatMulTest, MatMulBlas_AccumulateIsBetaOne) {
    builder::StructuredSDFGBuilder builder("sdfg_matmul_blas_accumulate", FunctionType_CPU);
    auto c4 = symbolic::integer(4), c6 = symbolic::integer(6), c8 = symbolic::integer(8);
    auto nodes = expand_for_blas(
        builder,
        math::tensor::TensorLayout({c4, c8}),
        math::tensor::TensorLayout({c8, c6}),
        math::tensor::TensorLayout({c4, c6}),
        true
    );
    ASSERT_EQ(nodes.size(), 1);
    auto* gemm = dynamic_cast<math::blas::GEMMNode*>(nodes[0]);
    ASSERT_TRUE(gemm);
    auto& dataflow = gemm->get_parent();
    auto* beta = dataflow.in_edge_for_connector(*gemm, "__beta");
    ASSERT_TRUE(beta);
    EXPECT_TRUE(beta->is_src_constant(1.0));
}

TEST(MatMulTest, MatMulBlas_StridedOperandsKeepTheirOffsetsAndLeadingDims) {
    // a is a 4 x 8 block of rows 12 apart, b a transposed 8 x 6 block, y a 4 x 6 block of rows 7 apart.
    builder::StructuredSDFGBuilder builder("sdfg_matmul_blas_strided", FunctionType_CPU);
    auto c4 = symbolic::integer(4), c6 = symbolic::integer(6), c8 = symbolic::integer(8), one = symbolic::one();
    auto nodes = expand_for_blas(
        builder,
        math::tensor::TensorLayout({c4, c8}, {symbolic::integer(12), one}, symbolic::integer(2)),
        math::tensor::TensorLayout({c8, c6}, {one, symbolic::integer(10)}),
        math::tensor::TensorLayout({c4, c6}, {symbolic::integer(7), one}, symbolic::integer(5))
    );
    ASSERT_EQ(nodes.size(), 1);
    auto* gemm = dynamic_cast<math::blas::GEMMNode*>(nodes[0]);
    ASSERT_TRUE(gemm);
    EXPECT_EQ(gemm->trans_a(), math::blas::BLAS_Transpose::No);
    EXPECT_EQ(gemm->trans_b(), math::blas::BLAS_Transpose::Trans);
    EXPECT_TRUE(symbolic::eq(gemm->lda(), symbolic::integer(12)));
    EXPECT_TRUE(symbolic::eq(gemm->ldb(), symbolic::integer(10)));
    EXPECT_TRUE(symbolic::eq(gemm->ldc(), symbolic::integer(7)));
    auto a_view = view_of(builder, "a"), y_view = view_of(builder, "y");
    ASSERT_EQ(a_view.size(), 1);
    ASSERT_EQ(y_view.size(), 1);
    EXPECT_TRUE(symbolic::eq(a_view[0], symbolic::integer(2)));
    EXPECT_TRUE(symbolic::eq(y_view[0], symbolic::integer(5)));
}

TEST(MatMulTest, MatMulBlas_MatrixTimesStridedVectorIsAGemmWithOneColumn) {
    builder::StructuredSDFGBuilder builder("sdfg_matmul_blas_gemv", FunctionType_CPU);
    auto c4 = symbolic::integer(4), c8 = symbolic::integer(8), one = symbolic::one();
    auto nodes = expand_for_blas(
        builder,
        math::tensor::TensorLayout({c4, c8}),
        math::tensor::TensorLayout({c8, one}, {symbolic::integer(5), one}),
        math::tensor::TensorLayout({c4, one}, {one, one})
    );
    ASSERT_EQ(nodes.size(), 1);
    auto* gemm = dynamic_cast<math::blas::GEMMNode*>(nodes[0]);
    ASSERT_TRUE(gemm);
    EXPECT_TRUE(symbolic::eq(gemm->n(), one));
    EXPECT_EQ(gemm->trans_b(), math::blas::BLAS_Transpose::No);
    EXPECT_TRUE(symbolic::eq(gemm->ldb(), symbolic::integer(5)));
    EXPECT_TRUE(symbolic::eq(gemm->ldc(), one));
}

TEST(MatMulTest, MatMulBlas_RowTimesColumnIsADotAddedToY) {
    builder::StructuredSDFGBuilder builder("sdfg_matmul_blas_dot", FunctionType_CPU);
    auto c8 = symbolic::integer(8), one = symbolic::one();
    auto nodes = expand_for_blas(
        builder,
        math::tensor::TensorLayout({one, c8}, {symbolic::integer(16), symbolic::integer(2)}),
        math::tensor::TensorLayout({c8, one}, {symbolic::integer(3), one}),
        math::tensor::TensorLayout({one, one}, {one, one}, symbolic::integer(4)),
        true,
        true
    );
    ASSERT_EQ(nodes.size(), 1);
    auto* dot = dynamic_cast<math::blas::DotNode*>(nodes[0]);
    ASSERT_TRUE(dot);
    EXPECT_TRUE(symbolic::eq(dot->n(), c8));
    EXPECT_TRUE(symbolic::eq(dot->incx(), symbolic::integer(2)));
    EXPECT_TRUE(symbolic::eq(dot->incy(), symbolic::integer(3)));
    EXPECT_TRUE(has_tasklet(builder.subject().root(), data_flow::TaskletCode::fp_add));
    auto y_view = view_of(builder, "y");
    ASSERT_EQ(y_view.size(), 1);
    EXPECT_TRUE(symbolic::eq(y_view[0], symbolic::integer(4)));
}

TEST(MatMulTest, MatMulBlas_DotProductsStayMatMulsUnlessLowered) {
    // A call per dot product rarely beats the loop: only targets that ask for it get DOT nodes.
    builder::StructuredSDFGBuilder builder("sdfg_matmul_blas_no_dot", FunctionType_CPU);
    auto c8 = symbolic::integer(8), one = symbolic::one();
    auto nodes = expand_for_blas(
        builder,
        math::tensor::TensorLayout({one, c8}, {c8, one}),
        math::tensor::TensorLayout({c8, one}, {one, one}),
        math::tensor::TensorLayout({one, one}, {one, one}),
        false,
        false,
        false
    );
    ASSERT_EQ(nodes.size(), 1);
    EXPECT_TRUE(dynamic_cast<math::tensor::MatMulNode*>(nodes[0]));
}
