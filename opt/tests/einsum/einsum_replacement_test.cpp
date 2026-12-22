#include "sdfg/einsum/einsum_replacer.h"
#include "sdfg/einsum/replacers/einsum2matmul.h"

#include <gtest/gtest.h>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/einsum/einsum_detection.h"
#include "sdfg/einsum/passes/einsum_passes.h"
#include "sdfg/function.h"
#include "sdfg/passes/expansion/library_node_expansion_pass.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/for.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/array.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/types/type.h"
#include "sdfg/visitor/for_each.h"
#include "sdfg_debug_dump.h"

using namespace sdfg;

TEST(Einsum2MatMulTest, MatMul) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Loop induction variables and (external) bounds.
    types::Scalar sym_desc(types::PrimitiveType::Int64);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("M", sym_desc, true);
    builder.add_container("N", sym_desc, true);
    builder.add_container("K", sym_desc, true);

    // 2D row-major matrices so that a TensorLayout can be inferred for each operand.
    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Array a_type(types::Array(base_desc, symbolic::symbol("K")), symbolic::symbol("M"));
    types::Array b_type(types::Array(base_desc, symbolic::symbol("N")), symbolic::symbol("K"));
    types::Array c_type(types::Array(base_desc, symbolic::symbol("N")), symbolic::symbol("M"));
    builder.add_container("A", a_type, true);
    builder.add_container("B", b_type, true);
    builder.add_container("C", c_type, true);

    // Symbols
    auto zero = symbolic::zero();
    auto one = symbolic::one();
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto k = symbolic::symbol("k");
    auto M = symbolic::symbol("M");
    auto N = symbolic::symbol("N");
    auto K = symbolic::symbol("K");

    // Loop nest: for i < M, j < N, k < K
    auto& map_i =
        builder.add_map(root, i, symbolic::Lt(i, M), zero, symbolic::add(i, one), ScheduleType_Sequential::create());
    auto& map_j =
        builder
            .add_map(map_i.root(), j, symbolic::Lt(j, N), zero, symbolic::add(j, one), ScheduleType_Sequential::create());
    auto& for_k = builder.add_for(map_j.root(), k, symbolic::Lt(k, K), zero, symbolic::add(k, one));

    // Canonical GEMM core (no alpha): C[i,j] += A[i,k] * B[k,j]
    auto& block = builder.add_block(for_k.root());
    auto& A = builder.add_access(block, "A");
    auto& B = builder.add_access(block, "B");
    auto& C1 = builder.add_access(block, "C");
    auto& C2 = builder.add_access(block, "C");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::fp_fma, "_out", {"_in1", "_in2", "_in3"});
    builder.add_computational_memlet(block, A, tasklet, "_in1", {i, k});
    builder.add_computational_memlet(block, B, tasklet, "_in2", {k, j});
    builder.add_computational_memlet(block, C1, tasklet, "_in3", {i, j});
    builder.add_computational_memlet(block, tasklet, "_out", C2, {i, j});

    dump_sdfg(builder.subject(), "0.init");

    // Detect the single einsum cluster spanning all three loops.
    einsum::EinsumDetection einsum_detection;
    ASSERT_EQ(einsum_detection.run(root), 1);
    auto& cluster = *einsum_detection.einsums().at(0);

    // Replace it with a MatMulNode.
    einsum::Einsum2MatMul replacer;
    ASSERT_TRUE(replacer.can_be_applied(cluster));
    auto outcome = einsum::replace_einsum_cluster(builder, cluster, replacer);
    EXPECT_TRUE(outcome.applied);

    dump_sdfg(builder.subject(), "1.replaced");

    // The original loop nest is gone, replaced by a sequence holding a single MatMul block.
    ASSERT_EQ(root.size(), 1);
    auto* sequence = dyn_cast<structured_control_flow::Sequence*>(&root.at(0));
    ASSERT_TRUE(sequence);
    ASSERT_EQ(sequence->size(), 1);

    auto* matmul_block = dyn_cast<structured_control_flow::Block*>(&sequence->at(0));
    ASSERT_TRUE(matmul_block);
    EXPECT_EQ(matmul_block->dataflow().tasklets().size(), 0);
    ASSERT_EQ(matmul_block->dataflow().library_nodes().size(), 1);

    auto* matmul = dynamic_cast<math::tensor::MatMulNode*>(*matmul_block->dataflow().library_nodes().begin());
    EXPECT_TRUE(matmul);
    EXPECT_EQ(matmul_block->dataflow().data_nodes().size(), 3);
}

namespace {

/// The loops of y[64, 128] = a[64, 256] @ b[256, 128] with element types @p types, as a MatMul expands.
void expanded_matmul(builder::StructuredSDFGBuilder& builder, const math::tensor::ContractionTypes& types) {
    auto& sdfg = builder.subject();
    types::Pointer input{types::Scalar(types.input)};
    types::Pointer output{types::Scalar(types.output)};
    builder.add_container("a", input, true);
    builder.add_container("b", input, true);
    builder.add_container("y", output, true);
    auto& block = builder.add_block(sdfg.root());
    auto m = symbolic::integer(64), n = symbolic::integer(128), k = symbolic::integer(256);
    auto& matmul = builder.add_library_node<math::tensor::MatMulNode>(
        block, DebugInfo(), math::tensor::TensorLayout({m, k}), math::tensor::TensorLayout({k, n}), types
    );
    builder.add_computational_memlet(block, builder.add_access(block, "a"), matmul, "A", {}, input);
    builder.add_computational_memlet(block, builder.add_access(block, "b"), matmul, "B", {}, input);
    builder.add_computational_memlet(block, builder.add_access(block, "y"), matmul, "Y", {}, output);
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::expand_single_math_node(builder, analysis_manager, block, matmul);
}

} // namespace

TEST(Einsum2MatMulTest, WidenedOperandsBecomeContractionTypes) {
    // An Int8 MatMul summed in Int32 expands into loops widening each operand; they lift back into the same MatMul.
    builder::StructuredSDFGBuilder builder("int8_matmul", FunctionType_CPU);
    math::tensor::ContractionTypes types{
        types::PrimitiveType::Int8, types::PrimitiveType::Int32, types::PrimitiveType::Int32
    };
    expanded_matmul(builder, types);
    auto& root = builder.subject().root();

    einsum::EinsumDetection detection;
    ASSERT_EQ(detection.run(root), 1);
    auto& cluster = *detection.einsums().at(0);
    EXPECT_EQ(cluster.compute_type, types::PrimitiveType::Int32);
    ASSERT_TRUE(einsum::Einsum2MatMul().can_be_applied(cluster));
    ASSERT_TRUE(einsum::replace_einsum_cluster(builder, cluster, einsum::Einsum2MatMul()).applied);

    math::tensor::MatMulNode* matmul = nullptr;
    visitor::for_each_block(root, [&](structured_control_flow::Block& block) {
        for (auto* node : block.dataflow().library_nodes()) {
            if (auto* found = dynamic_cast<math::tensor::MatMulNode*>(node)) {
                matmul = found;
                for (auto& memlet : block.dataflow().in_edges(*found)) {
                    auto expected = memlet.dst_conn() == "Y" ? types.output : types.input;
                    EXPECT_EQ(memlet.base_type().primitive_type(), expected) << memlet.dst_conn();
                }
            }
        }
    });
    ASSERT_NE(matmul, nullptr);
    EXPECT_EQ(matmul->types(), types);
}

TEST(Einsum2MatMulTest, NarrowedOperandsStayLoops) {
    // Int32 operands summed in Int8 lose their values when converted: no MatMul of the elements computes the same.
    builder::StructuredSDFGBuilder builder("narrowed_matmul", FunctionType_CPU);
    expanded_matmul(
        builder,
        math::tensor::ContractionTypes{
            types::PrimitiveType::Int32, types::PrimitiveType::Int8, types::PrimitiveType::Int8
        }
    );
    einsum::EinsumDetection detection;
    ASSERT_EQ(detection.run(builder.subject().root()), 1);
    for (auto& cluster : detection.einsums()) {
        EXPECT_EQ(cluster->compute_type, types::PrimitiveType::Void);
        EXPECT_FALSE(einsum::Einsum2MatMul().can_be_applied(*cluster));
    }
}

TEST(Einsum2MatMulTest, ClusterPassKeepsWidenedLoops) {
    // An EinsumNode multiplies its operands as it reads them, so the generic lifting leaves a widened contraction
    // alone.
    builder::StructuredSDFGBuilder builder("int8_cluster_pass", FunctionType_CPU);
    expanded_matmul(
        builder,
        math::tensor::ContractionTypes{
            types::PrimitiveType::Int8, types::PrimitiveType::Int32, types::PrimitiveType::Int32
        }
    );
    analysis::AnalysisManager analysis_manager(builder.subject());
    einsum::EinsumClusterDetectionPass pass;
    EXPECT_FALSE(pass.run(builder, analysis_manager));
}

namespace {

/// Analyzes the single-row matmul clusters Einsum2MatMul leaves to its subclasses.
class SingleRowMatMul : public einsum::Einsum2MatMul {
public:
    bool single_rows() const override {
        return true;
    }
};

} // namespace

TEST(Einsum2MatMulTest, VectorTimesMatrixIsASingleRowForUnitsOfRows) {
    // C[j] += A[k] * B[k, j] for j < 128, k < 64, as a MatMul of one row of A.
    builder::StructuredSDFGBuilder builder("sdfg_vecmat", FunctionType_CPU);
    auto& root = builder.subject().root();
    types::Scalar index(types::PrimitiveType::Int64);
    builder.add_container("j", index);
    builder.add_container("k", index);
    types::Scalar element(types::PrimitiveType::Float);
    builder.add_container("A", types::Array(element, symbolic::integer(64)), true);
    builder.add_container("B", types::Array(types::Array(element, symbolic::integer(128)), symbolic::integer(64)), true);
    builder.add_container("C", types::Array(element, symbolic::integer(128)), true);
    auto j = symbolic::symbol("j");
    auto k = symbolic::symbol("k");
    auto& map_j = builder.add_map(
        root,
        j,
        symbolic::Lt(j, symbolic::integer(128)),
        symbolic::zero(),
        symbolic::add(j, symbolic::one()),
        ScheduleType_Sequential::create()
    );
    auto& for_k = builder.add_for(
        map_j.root(), k, symbolic::Lt(k, symbolic::integer(64)), symbolic::zero(), symbolic::add(k, symbolic::one())
    );
    auto& block = builder.add_block(for_k.root());
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::fp_fma, "_out", {"_in1", "_in2", "_in3"});
    builder.add_computational_memlet(block, builder.add_access(block, "A"), tasklet, "_in1", {k});
    builder.add_computational_memlet(block, builder.add_access(block, "B"), tasklet, "_in2", {k, j});
    builder.add_computational_memlet(block, builder.add_access(block, "C"), tasklet, "_in3", {j});
    builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, "C"), {j});

    einsum::EinsumDetection detection;
    ASSERT_EQ(detection.run(root), 1);
    auto& cluster = *detection.einsums().at(0);
    EXPECT_FALSE(einsum::Einsum2MatMul().can_be_applied(cluster));

    einsum::Einsum2MatMul::MatMulAnalysis analysis;
    ASSERT_TRUE(SingleRowMatMul().analyze(cluster, analysis));
    EXPECT_TRUE(symbolic::eq(analysis.m, symbolic::one()));
    EXPECT_TRUE(symbolic::eq(analysis.n, symbolic::integer(128)));
    EXPECT_TRUE(symbolic::eq(analysis.k, symbolic::integer(64)));
    EXPECT_EQ(analysis.layout_a->toStr(), "TLayout(shape=[1,64,], strides=[64,1,])");
    EXPECT_EQ(analysis.layout_b->toStr(), "TLayout(shape=[64,128,], strides=[128,1,])");
    EXPECT_EQ(analysis.layout_y->toStr(), "TLayout(shape=[1,128,], strides=[128,1,])");
}
