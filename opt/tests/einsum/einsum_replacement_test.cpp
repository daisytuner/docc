#include "sdfg/einsum/einsum_replacer.h"
#include "sdfg/einsum/replacers/einsum2matmul.h"
#include "sdfg/einsum/replacers/einsum2tensor.h"

#include <gtest/gtest.h>

#include <functional>
#include <optional>
#include <random>
#include <vector>

#include "compile_and_load.h"
#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/math/blas/dot_node.h"
#include "sdfg/data_flow/library_nodes/math/blas/gemm_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/tasklet_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/reduce_ops/sum_node.h"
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
    analysis::AnalysisManager einsum_detection_manager(builder.subject());
    einsum::EinsumDetection einsum_detection(einsum_detection_manager);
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
    ASSERT_TRUE(matmul);
    EXPECT_EQ(matmul_block->dataflow().data_nodes().size(), 3);
    // Nothing zeroes C before the loops, so the MatMul adds to it like they did.
    EXPECT_TRUE(symbolic::is_true(matmul->accumulate()));
}

namespace {

/// `for i < M, j < fill_n: C[i, j] = 0`, then `for i < M, j < N, k < K: C[i, j] += A[i, k] * B[k, j]`.
void zero_filled_matmul_nest(builder::StructuredSDFGBuilder& builder, const symbolic::Expression& fill_n) {
    auto& root = builder.subject().root();
    types::Scalar index(types::PrimitiveType::Int64);
    for (auto name : {"i", "j", "k", "fi", "fj"}) {
        builder.add_container(name, index);
    }
    for (auto name : {"M", "N", "K"}) {
        builder.add_container(name, index, true);
    }
    types::Scalar element(types::PrimitiveType::Float);
    auto M = symbolic::symbol("M"), N = symbolic::symbol("N"), K = symbolic::symbol("K");
    builder.add_container("A", types::Array(types::Array(element, K), M), true);
    builder.add_container("B", types::Array(types::Array(element, N), K), true);
    builder.add_container("C", types::Array(types::Array(element, N), M), true);

    auto loop = [&](structured_control_flow::Sequence& scope, const char* name, const symbolic::Expression& bound) {
        auto var = symbolic::symbol(name);
        return &builder
                    .add_for(scope, var, symbolic::Lt(var, bound), symbolic::zero(), symbolic::add(var, symbolic::one()))
                    .root();
    };
    auto fi = symbolic::symbol("fi"), fj = symbolic::symbol("fj");
    auto& fill = builder.add_block(*loop(*loop(root, "fi", M), "fj", fill_n));
    auto& assign = builder.add_tasklet(fill, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(fill, builder.add_constant(fill, "0.0", element), assign, "_in", {});
    builder.add_computational_memlet(fill, assign, "_out", builder.add_access(fill, "C"), {fi, fj});

    auto i = symbolic::symbol("i"), j = symbolic::symbol("j"), k = symbolic::symbol("k");
    auto& block = builder.add_block(*loop(*loop(*loop(root, "i", M), "j", N), "k", K));
    auto& fma = builder.add_tasklet(block, data_flow::TaskletCode::fp_fma, "_out", {"_in1", "_in2", "_in3"});
    builder.add_computational_memlet(block, builder.add_access(block, "A"), fma, "_in1", {i, k});
    builder.add_computational_memlet(block, builder.add_access(block, "B"), fma, "_in2", {k, j});
    builder.add_computational_memlet(block, builder.add_access(block, "C"), fma, "_in3", {i, j});
    builder.add_computational_memlet(block, fma, "_out", builder.add_access(block, "C"), {i, j});
}

math::tensor::MatMulNode* find_matmul(structured_control_flow::Sequence& root) {
    math::tensor::MatMulNode* matmul = nullptr;
    visitor::for_each_block(root, [&](structured_control_flow::Block& block) {
        for (auto* node : block.dataflow().library_nodes()) {
            if (auto* found = dynamic_cast<math::tensor::MatMulNode*>(node)) {
                matmul = found;
            }
        }
    });
    return matmul;
}

} // namespace

TEST(Einsum2MatMulTest, ZeroFilledResultIsOverwritten) {
    builder::StructuredSDFGBuilder builder("zero_filled_matmul", FunctionType_CPU);
    zero_filled_matmul_nest(builder, symbolic::symbol("N"));
    auto& root = builder.subject().root();

    analysis::AnalysisManager detection_manager(builder.subject());

    einsum::EinsumDetection detection(detection_manager);
    ASSERT_EQ(detection.run(root), 1);
    auto& cluster = *detection.einsums().at(0);
    EXPECT_EQ(einsum::find_output_zero_fill(cluster), dynamic_cast<structured_control_flow::StructuredLoop*>(&root.at(0)));
    ASSERT_TRUE(einsum::replace_einsum_cluster(builder, cluster, einsum::Einsum2MatMul()).applied);

    // Both the fill and the loops are gone; the MatMul writes C.
    ASSERT_EQ(root.size(), 1);
    EXPECT_TRUE(dynamic_cast<structured_control_flow::Sequence*>(&root.at(0)));
    auto* matmul = find_matmul(root);
    ASSERT_TRUE(matmul);
    EXPECT_TRUE(symbolic::is_false(matmul->accumulate()));
}

TEST(Einsum2MatMulTest, PartialZeroFillIsKept) {
    // The fill leaves the last column of C as it is, which the loops add to.
    builder::StructuredSDFGBuilder builder("partially_filled_matmul", FunctionType_CPU);
    zero_filled_matmul_nest(builder, symbolic::sub(symbolic::symbol("N"), symbolic::one()));
    auto& root = builder.subject().root();

    analysis::AnalysisManager detection_manager(builder.subject());

    einsum::EinsumDetection detection(detection_manager);
    ASSERT_EQ(detection.run(root), 1);
    auto& cluster = *detection.einsums().at(0);
    EXPECT_EQ(einsum::find_output_zero_fill(cluster), nullptr);
    ASSERT_TRUE(einsum::replace_einsum_cluster(builder, cluster, einsum::Einsum2MatMul()).applied);

    ASSERT_EQ(root.size(), 2);
    EXPECT_TRUE(dynamic_cast<structured_control_flow::StructuredLoop*>(&root.at(0)));
    auto* matmul = find_matmul(root);
    ASSERT_TRUE(matmul);
    EXPECT_TRUE(symbolic::is_true(matmul->accumulate()));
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

    analysis::AnalysisManager detection_manager(builder.subject());

    einsum::EinsumDetection detection(detection_manager);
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
    // The expansion's zero-init nest folds back: the MatMul overwrites its result again.
    EXPECT_TRUE(symbolic::is_false(matmul->accumulate()));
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
    analysis::AnalysisManager detection_manager(builder.subject());
    einsum::EinsumDetection detection(detection_manager);
    ASSERT_EQ(detection.run(builder.subject().root()), 1);
    for (auto& cluster : detection.einsums()) {
        EXPECT_EQ(cluster->compute_type, types::PrimitiveType::Void);
        EXPECT_FALSE(einsum::Einsum2MatMul().can_be_applied(*cluster));
    }
}

TEST(Einsum2MatMulTest, ClusterPassLiftsWidenedContractions) {
    // The MatMul widens its operands as an Int8 x Int8 contraction summed in Int32 does.
    builder::StructuredSDFGBuilder builder("int8_cluster_pass", FunctionType_CPU);
    math::tensor::ContractionTypes types{
        types::PrimitiveType::Int8, types::PrimitiveType::Int32, types::PrimitiveType::Int32
    };
    expanded_matmul(builder, types);
    analysis::AnalysisManager analysis_manager(builder.subject());
    einsum::EinsumClusterDetectionPass pass;
    EXPECT_TRUE(pass.run(builder, analysis_manager));
    auto* matmul = find_matmul(builder.subject().root());
    ASSERT_TRUE(matmul);
    EXPECT_EQ(matmul->types(), types);
}

namespace {

/// `for (name < bound)...: y[y_idx] += a[a_idx] * b[b_idx]` over the loops in order, with a, b and y declared by the
/// caller.
void add_contraction(
    builder::StructuredSDFGBuilder& builder,
    const std::vector<std::pair<std::string, symbolic::Expression>>& loops,
    const data_flow::Subset& a_idx,
    const data_flow::Subset& b_idx,
    const data_flow::Subset& y_idx
) {
    auto* scope = &builder.subject().root();
    for (auto& [name, bound] : loops) {
        builder.add_container(name, types::Scalar(types::PrimitiveType::Int64));
        auto var = symbolic::symbol(name);
        scope =
            &builder
                 .add_for(*scope, var, symbolic::Lt(var, bound), symbolic::zero(), symbolic::add(var, symbolic::one()))
                 .root();
    }
    auto& block = builder.add_block(*scope);
    auto& fma = builder.add_tasklet(block, data_flow::TaskletCode::fp_fma, "_out", {"_in1", "_in2", "_in3"});
    builder.add_computational_memlet(block, builder.add_access(block, "a"), fma, "_in1", a_idx);
    builder.add_computational_memlet(block, builder.add_access(block, "b"), fma, "_in2", b_idx);
    builder.add_computational_memlet(block, builder.add_access(block, "y"), fma, "_in3", y_idx);
    builder.add_computational_memlet(block, fma, "_out", builder.add_access(block, "y"), y_idx);
}

/// add_contraction, then analyzes its single cluster.
bool analyze_contraction(
    builder::StructuredSDFGBuilder& builder,
    const std::vector<std::pair<std::string, symbolic::Expression>>& loops,
    const data_flow::Subset& a_idx,
    const data_flow::Subset& b_idx,
    const data_flow::Subset& y_idx,
    einsum::Einsum2MatMul::MatMulAnalysis& analysis
) {
    add_contraction(builder, loops, a_idx, b_idx, y_idx);
    analysis::AnalysisManager detection_manager(builder.subject());
    einsum::EinsumDetection detection(detection_manager);
    if (detection.run(builder.subject().root()) != 1) {
        return false;
    }
    return einsum::Einsum2MatMul().analyze(*detection.einsums().at(0), analysis);
}

void add_pointers(builder::StructuredSDFGBuilder& builder) {
    types::Pointer pointer{types::Scalar(types::PrimitiveType::Double)};
    for (auto name : {"a", "b", "y"}) {
        builder.add_container(name, pointer, true);
    }
}

void expect_layout(
    const math::tensor::TensorLayout& layout,
    const symbolic::MultiExpression& shape,
    const symbolic::MultiExpression& strides,
    const symbolic::Expression& offset = symbolic::zero()
) {
    ASSERT_EQ(layout.shape().size(), shape.size()) << layout.toStr();
    for (size_t d = 0; d < shape.size(); ++d) {
        EXPECT_TRUE(symbolic::eq(layout.shape()[d], shape[d])) << layout.toStr();
        EXPECT_TRUE(symbolic::eq(layout.strides()[d], strides[d])) << layout.toStr();
    }
    EXPECT_TRUE(symbolic::eq(layout.offset(), offset)) << layout.toStr();
}

} // namespace

TEST(Einsum2MatMulTest, PartialLoopsKeepTheArrayStrides) {
    // Loops covering part of 64 x 64 arrays step through rows of 64 elements, whatever their own extents.
    builder::StructuredSDFGBuilder builder("partial_matmul", FunctionType_CPU);
    types::Scalar element(types::PrimitiveType::Double);
    types::Array matrix(types::Array(element, symbolic::integer(64)), symbolic::integer(64));
    for (auto name : {"a", "b", "y"}) {
        builder.add_container(name, matrix, true);
    }
    auto i = symbolic::symbol("i"), j = symbolic::symbol("j"), k = symbolic::symbol("k");
    einsum::Einsum2MatMul::MatMulAnalysis analysis;
    ASSERT_TRUE(analyze_contraction(
        builder,
        {{"i", symbolic::integer(8)}, {"j", symbolic::integer(16)}, {"k", symbolic::integer(32)}},
        {i, k},
        {k, j},
        {i, j},
        analysis
    ));
    auto c64 = symbolic::integer(64), one = symbolic::one();
    expect_layout(*analysis.layout_a, {symbolic::integer(8), symbolic::integer(32)}, {c64, one});
    expect_layout(*analysis.layout_b, {symbolic::integer(32), symbolic::integer(16)}, {c64, one});
    expect_layout(*analysis.layout_y, {symbolic::integer(8), symbolic::integer(16)}, {c64, one});
}

TEST(Einsum2MatMulTest, MatrixVectorProductHasNoN) {
    builder::StructuredSDFGBuilder builder("gemv", FunctionType_CPU);
    add_pointers(builder);
    symbolic::Expression i = symbolic::symbol("i"), k = symbolic::symbol("k"), M = symbolic::integer(8),
                         K = symbolic::integer(32);
    einsum::Einsum2MatMul::MatMulAnalysis analysis;
    ASSERT_TRUE(
        analyze_contraction(builder, {{"i", M}, {"k", K}}, {symbolic::add(symbolic::mul(i, K), k)}, {k}, {i}, analysis)
    );
    EXPECT_TRUE(analysis.indvar_outer_2.is_null());
    EXPECT_TRUE(symbolic::eq(analysis.n, symbolic::one()));
    auto one = symbolic::one();
    expect_layout(*analysis.layout_a, {M, K}, {K, one});
    expect_layout(*analysis.layout_b, {K, one}, {one, one});
    expect_layout(*analysis.layout_y, {M, one}, {one, one});
}

TEST(Einsum2MatMulTest, MatrixVectorProductsReadTheMatrixRowMajor) {
    // y[j] += A[i][j] * x[i], in either operand order, is x^T A: A row-major as B, not A^T x with A transposed.
    for (bool matrix_first : {true, false}) {
        builder::StructuredSDFGBuilder builder("gevm", FunctionType_CPU);
        add_pointers(builder);
        symbolic::Expression i = symbolic::symbol("i"), j = symbolic::symbol("j"), K = symbolic::integer(32),
                             N = symbolic::integer(16);
        data_flow::Subset matrix = {symbolic::add(symbolic::mul(i, N), j)}, vector = {i};
        einsum::Einsum2MatMul::MatMulAnalysis analysis;
        ASSERT_TRUE(analyze_contraction(
            builder, {{"i", K}, {"j", N}}, matrix_first ? matrix : vector, matrix_first ? vector : matrix, {j}, analysis
        ));
        EXPECT_TRUE(analysis.indvar_outer_1.is_null()) << matrix_first;
        auto one = symbolic::one();
        expect_layout(*analysis.layout_a, {one, K}, {K, one});
        expect_layout(*analysis.layout_b, {K, N}, {N, one});
    }
}

TEST(Einsum2MatMulTest, VectorMatrixProductHasNoM) {
    builder::StructuredSDFGBuilder builder("gevm", FunctionType_CPU);
    add_pointers(builder);
    symbolic::Expression j = symbolic::symbol("j"), k = symbolic::symbol("k"), N = symbolic::integer(16),
                         K = symbolic::integer(32);
    einsum::Einsum2MatMul::MatMulAnalysis analysis;
    ASSERT_TRUE(
        analyze_contraction(builder, {{"j", N}, {"k", K}}, {k}, {symbolic::add(symbolic::mul(k, N), j)}, {j}, analysis)
    );
    EXPECT_TRUE(analysis.indvar_outer_1.is_null());
    auto one = symbolic::one();
    expect_layout(*analysis.layout_a, {one, K}, {K, one});
    expect_layout(*analysis.layout_b, {K, N}, {N, one});
    expect_layout(*analysis.layout_y, {one, N}, {N, one});
}

TEST(Einsum2MatMulTest, DotProductsAreMatMuls) {
    // y[3] += a[k] * b[k] has neither M nor N: a 1 x K by K x 1 MatMul, which targets lower as they see fit.
    builder::StructuredSDFGBuilder builder("dot", FunctionType_CPU);
    add_pointers(builder);
    symbolic::Expression k = symbolic::symbol("k");
    einsum::Einsum2MatMul::MatMulAnalysis analysis;
    ASSERT_TRUE(analyze_contraction(builder, {{"k", symbolic::integer(32)}}, {k}, {k}, {symbolic::integer(3)}, analysis));
    EXPECT_TRUE(analysis.indvar_outer_1.is_null());
    EXPECT_TRUE(analysis.indvar_outer_2.is_null());
    EXPECT_TRUE(symbolic::eq(analysis.k, symbolic::integer(32)));
}

TEST(Einsum2MatMulTest, TriangularLoopsStayAroundTheMatMul) {
    // for i: for k: for j <= i: y[i][j] += a[i][k] * b[j][k], as syrk: each i is a matrix-vector product.
    builder::StructuredSDFGBuilder builder("syrk", FunctionType_CPU);
    add_pointers(builder);
    symbolic::Expression i = symbolic::symbol("i"), j = symbolic::symbol("j"), k = symbolic::symbol("k"),
                         N = symbolic::integer(16), K = symbolic::integer(32);
    einsum::Einsum2MatMul::MatMulAnalysis analysis;
    ASSERT_TRUE(analyze_contraction(
        builder,
        {{"i", N}, {"k", K}, {"j", symbolic::add(i, symbolic::one())}},
        {symbolic::add(symbolic::mul(i, K), k)},
        {symbolic::add(symbolic::mul(j, K), k)},
        {symbolic::add(symbolic::mul(i, N), j)},
        analysis
    ));
    // b is read row-major along k, so it is A, and j its M.
    EXPECT_TRUE(analysis.indvar_outer_2.is_null());
    EXPECT_TRUE(symbolic::eq(analysis.m, symbolic::add(i, symbolic::one())));
}

TEST(Einsum2MatMulTest, BatchedMatMulLeadsWithTheBatch) {
    builder::StructuredSDFGBuilder builder("batched", FunctionType_CPU);
    add_pointers(builder);
    auto l = symbolic::symbol("l"), i = symbolic::symbol("i"), j = symbolic::symbol("j"), k = symbolic::symbol("k");
    auto B = symbolic::integer(4), M = symbolic::integer(8), N = symbolic::integer(16), K = symbolic::integer(32);
    auto at =
        [](const symbolic::Expression& outer, const symbolic::Expression& extent, const symbolic::Expression& inner) {
            return symbolic::expand(symbolic::add(symbolic::mul(outer, extent), inner));
        };
    einsum::Einsum2MatMul::MatMulAnalysis analysis;
    ASSERT_TRUE(analyze_contraction(
        builder,
        {{"l", B}, {"i", M}, {"j", N}, {"k", K}},
        {at(at(l, M, i), K, k)},
        {at(at(l, K, k), N, j)},
        {at(at(l, M, i), N, j)},
        analysis
    ));
    EXPECT_TRUE(symbolic::eq(analysis.indvar_batch, l));
    auto one = symbolic::one();
    expect_layout(*analysis.layout_a, {B, M, K}, {symbolic::integer(256), K, one});
    expect_layout(*analysis.layout_b, {B, K, N}, {symbolic::integer(512), N, one});
    expect_layout(*analysis.layout_y, {B, M, N}, {symbolic::integer(128), N, one});
}

TEST(Einsum2MatMulTest, ColumnMajorResultSwapsTheOperands) {
    // y^T = b^T a^T keeps the result row-major.
    builder::StructuredSDFGBuilder builder("column_major", FunctionType_CPU);
    add_pointers(builder);
    auto i = symbolic::symbol("i"), j = symbolic::symbol("j"), k = symbolic::symbol("k");
    auto M = symbolic::integer(8), N = symbolic::integer(16), K = symbolic::integer(32), one = symbolic::one();
    einsum::Einsum2MatMul::MatMulAnalysis analysis;
    ASSERT_TRUE(analyze_contraction(
        builder,
        {{"i", M}, {"j", N}, {"k", K}},
        {symbolic::add(symbolic::mul(i, K), k)},
        {symbolic::add(symbolic::mul(k, N), j)},
        {symbolic::add(symbolic::mul(j, M), i)},
        analysis
    ));
    EXPECT_EQ(analysis.a_idx, 1);
    EXPECT_TRUE(symbolic::eq(analysis.indvar_outer_1, j));
    expect_layout(*analysis.layout_a, {N, K}, {one, N});
    expect_layout(*analysis.layout_b, {K, M}, {one, K});
    expect_layout(*analysis.layout_y, {N, M}, {M, one});
}

TEST(Einsum2MatMulTest, ProductsWithoutSumAreNoMatMuls) {
    // An outer product sums nothing.
    builder::StructuredSDFGBuilder builder("outer", FunctionType_CPU);
    add_pointers(builder);
    symbolic::Expression i = symbolic::symbol("i"), j = symbolic::symbol("j"), N = symbolic::integer(16);
    einsum::Einsum2MatMul::MatMulAnalysis analysis;
    EXPECT_FALSE(analyze_contraction(
        builder, {{"i", symbolic::integer(8)}, {"j", N}}, {i}, {j}, {symbolic::add(symbolic::mul(i, N), j)}, analysis
    ));
}

TEST(Einsum2MatMulTest, TwoDimsOfOneRoleAreNoMatMul) {
    // i and j both index a and y only; flattening them is left to a later version.
    builder::StructuredSDFGBuilder builder("two_m", FunctionType_CPU);
    add_pointers(builder);
    auto i = symbolic::symbol("i"), j = symbolic::symbol("j"), k = symbolic::symbol("k");
    auto N = symbolic::integer(16), K = symbolic::integer(32);
    auto ij = symbolic::add(symbolic::mul(i, N), j);
    einsum::Einsum2MatMul::MatMulAnalysis analysis;
    EXPECT_FALSE(analyze_contraction(
        builder,
        {{"i", symbolic::integer(8)}, {"j", N}, {"k", K}},
        {symbolic::add(symbolic::mul(ij, K), k)},
        {k},
        {ij},
        analysis
    ));
}

namespace {

using Kernel = void (*)(double*, double*, double*);

/// Lifts the single contraction of @p builder's SDFG into a MatMul, expands that for BLAS into a node of type
/// @p Call and loads the result.
template<typename Call>
Kernel lift_to_blas(builder::StructuredSDFGBuilder& builder) {
    auto& root = builder.subject().root();
    analysis::AnalysisManager detection_manager(builder.subject());
    einsum::EinsumDetection detection(detection_manager);
    EXPECT_EQ(detection.run(root), 1);
    EXPECT_TRUE(einsum::replace_einsum_cluster(builder, *detection.einsums().at(0), einsum::Einsum2MatMul()).applied);
    auto* matmul = find_matmul(root);
    EXPECT_TRUE(matmul);
    if (!matmul) {
        return nullptr;
    }
    analysis::AnalysisManager analysis_manager(builder.subject());
    auto& block = static_cast<structured_control_flow::Block&>(*matmul->get_parent().get_parent());
    EXPECT_TRUE(
        passes::expansion::expand_single_node(builder, analysis_manager, block, *matmul, math::tensor::MatMulBlasExpander())
            .expanded
    );
    bool called = false;
    visitor::for_each_block(root, [&](structured_control_flow::Block& block) {
        for (auto* node : block.dataflow().library_nodes()) {
            called |= dynamic_cast<Call*>(node) != nullptr;
        }
    });
    EXPECT_TRUE(called);
    return reinterpret_cast<Kernel>(test::compile_and_load(builder, test::blas_link_flags));
}

std::vector<double> random_values(size_t count, unsigned seed) {
    std::mt19937 generator(seed);
    std::uniform_real_distribution<double> distribution(-1.0, 1.0);
    std::vector<double> values(count);
    for (auto& value : values) {
        value = distribution(generator);
    }
    return values;
}

void expect_near(const std::vector<double>& actual, const std::vector<double>& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], 1e-12) << "element " << i;
    }
}

} // namespace

TEST(Einsum2MatMulTest, PartialMatMulAddsToTheResultThroughBlas) {
    // An 8 x 16 x 32 block of 64 x 64 row-major matrices, added to what y holds.
    builder::StructuredSDFGBuilder builder("einsum_blas_partial_gemm", FunctionType_CPU);
    add_pointers(builder);
    auto i = symbolic::symbol("i"), j = symbolic::symbol("j"), k = symbolic::symbol("k");
    auto c64 = symbolic::integer(64);
    auto at = [&](const symbolic::Symbol& row, const symbolic::Symbol& column) {
        return symbolic::add(symbolic::mul(row, c64), column);
    };
    add_contraction(
        builder,
        {{"i", symbolic::integer(8)}, {"j", symbolic::integer(16)}, {"k", symbolic::integer(32)}},
        {at(i, k)},
        {at(k, j)},
        {at(i, j)}
    );
    auto kernel = lift_to_blas<math::blas::GEMMNode>(builder);
    ASSERT_TRUE(kernel);

    auto a = random_values(64 * 64, 1), b = random_values(64 * 64, 2), y = random_values(64 * 64, 3);
    auto expected = y;
    for (int ii = 0; ii < 8; ++ii) {
        for (int jj = 0; jj < 16; ++jj) {
            for (int kk = 0; kk < 32; ++kk) {
                expected[ii * 64 + jj] += a[ii * 64 + kk] * b[kk * 64 + jj];
            }
        }
    }
    kernel(a.data(), b.data(), y.data());
    expect_near(y, expected);
}

TEST(Einsum2MatMulTest, MatrixVectorProductRunsAsBlasGemm) {
    builder::StructuredSDFGBuilder builder("einsum_blas_gemv", FunctionType_CPU);
    add_pointers(builder);
    auto i = symbolic::symbol("i"), k = symbolic::symbol("k");
    add_contraction(
        builder,
        {{"i", symbolic::integer(12)}, {"k", symbolic::integer(20)}},
        {symbolic::add(symbolic::mul(i, symbolic::integer(20)), k)},
        {k},
        {i}
    );
    auto kernel = lift_to_blas<math::blas::GEMMNode>(builder);
    ASSERT_TRUE(kernel);

    auto a = random_values(12 * 20, 4), b = random_values(20, 5), y = random_values(12, 6);
    auto expected = y;
    for (int ii = 0; ii < 12; ++ii) {
        for (int kk = 0; kk < 20; ++kk) {
            expected[ii] += a[ii * 20 + kk] * b[kk];
        }
    }
    kernel(a.data(), b.data(), y.data());
    expect_near(y, expected);
}

TEST(Einsum2TensorTest, SumIntoAScalarAddsToIt) {
    // s = 0.5; for k: s += a[k]; y[0] = s
    builder::StructuredSDFGBuilder loops("scalar_sum_loops", FunctionType_CPU);
    builder::StructuredSDFGBuilder lifted("scalar_sum_lifted", FunctionType_CPU);
    for (auto* builder : {&loops, &lifted}) {
        add_pointers(*builder);
        types::Scalar element(types::PrimitiveType::Double);
        builder->add_container("s", element);
        builder->add_container("k", types::Scalar(types::PrimitiveType::Int64));
        auto& root = builder->subject().root();
        auto k = symbolic::symbol("k");

        auto& init = builder->add_block(root);
        auto& set = builder->add_tasklet(init, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder->add_computational_memlet(init, builder->add_constant(init, "0.5", element), set, "_in", {});
        builder->add_computational_memlet(init, set, "_out", builder->add_access(init, "s"), {});

        auto& loop = builder->add_for(
            root, k, symbolic::Lt(k, symbolic::integer(32)), symbolic::zero(), symbolic::add(k, symbolic::one())
        );
        auto& body = builder->add_block(loop.root());
        auto& add = builder->add_tasklet(body, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        builder->add_computational_memlet(body, builder->add_access(body, "s"), add, "_in1", {});
        builder->add_computational_memlet(body, builder->add_access(body, "a"), add, "_in2", {k});
        builder->add_computational_memlet(body, add, "_out", builder->add_access(body, "s"), {});

        auto& store = builder->add_block(root);
        auto& copy = builder->add_tasklet(store, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder->add_computational_memlet(store, builder->add_access(store, "s"), copy, "_in", {});
        builder->add_computational_memlet(store, copy, "_out", builder->add_access(store, "y"), {symbolic::zero()});
    }
    {
        analysis::AnalysisManager analysis_manager(lifted.subject());
        einsum::EinsumClusterDetectionPass pass;
        ASSERT_TRUE(pass.run(lifted, analysis_manager));
    }
    bool sum = false;
    visitor::for_each_block(lifted.subject().root(), [&](structured_control_flow::Block& block) {
        for (auto* node : block.dataflow().library_nodes()) {
            sum |= dynamic_cast<math::tensor::SumNode*>(node) != nullptr;
        }
    });
    ASSERT_TRUE(sum);

    auto reference = reinterpret_cast<Kernel>(test::compile_and_load(loops));
    auto kernel = reinterpret_cast<Kernel>(test::compile_and_load(lifted));
    auto a = random_values(32, 10), b = random_values(32, 11);
    std::vector<double> expected(1, 0.0), y(1, 0.0);
    reference(a.data(), b.data(), expected.data());
    kernel(a.data(), b.data(), y.data());
    expect_near(y, expected);
}

TEST(Einsum2MatMulTest, ClusterPassReplacesEinsumNodes) {
    // y[i, j] += a[i, k] * b[k, j] as an EinsumNode, as NumPy's einsum builds it.
    builder::StructuredSDFGBuilder builder("einsum_node_matmul", FunctionType_CPU);
    add_pointers(builder);
    types::Pointer pointer{types::Scalar(types::PrimitiveType::Double)};
    for (auto name : {"i", "j", "k"}) {
        builder.add_container(name, types::Scalar(types::PrimitiveType::Int64));
    }
    auto i = symbolic::symbol("i"), j = symbolic::symbol("j"), k = symbolic::symbol("k");
    auto M = symbolic::integer(5), N = symbolic::integer(7), K = symbolic::integer(9), zero = symbolic::zero();
    auto at = [](const symbolic::Symbol& row, const symbolic::Expression& width, const symbolic::Symbol& column) {
        return symbolic::add(symbolic::mul(row, width), column);
    };
    auto& block = builder.add_block(builder.subject().root());
    auto& node = builder.add_library_node<
        einsum::EinsumNode,
        const std::vector<std::string>&,
        const std::vector<einsum::EinsumDimension>&,
        const data_flow::Subset&,
        const std::vector<data_flow::Subset>&>(
        block,
        DebugInfo(),
        {"_in1", "_in2"},
        {{i, zero, M}, {j, zero, N}, {k, zero, K}},
        {at(i, N, j)},
        {{at(i, K, k)}, {at(k, N, j)}}
    );
    builder.add_computational_memlet(block, builder.add_access(block, "a"), node, "_in1", {}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "b"), node, "_in2", {}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "y"), node, "__einsum_out", {}, pointer);
    builder.add_computational_memlet(block, node, "__einsum_out", builder.add_access(block, "y"), {}, pointer);

    {
        analysis::AnalysisManager analysis_manager(builder.subject());
        einsum::EinsumClusterDetectionPass pass;
        ASSERT_TRUE(pass.run(builder, analysis_manager));
    }
    // The EinsumNode, and the block that held it, are gone.
    auto& root = builder.subject().root();
    ASSERT_EQ(root.size(), 1);
    EXPECT_TRUE(dynamic_cast<structured_control_flow::Sequence*>(&root.at(0)));
    ASSERT_TRUE(find_matmul(root));

    auto kernel = reinterpret_cast<Kernel>(test::compile_and_load(builder));
    auto a = random_values(5 * 9, 12), b = random_values(9 * 7, 13), y = random_values(5 * 7, 14);
    auto expected = y;
    for (int ii = 0; ii < 5; ++ii) {
        for (int jj = 0; jj < 7; ++jj) {
            for (int kk = 0; kk < 9; ++kk) {
                expected[ii * 7 + jj] += a[ii * 9 + kk] * b[kk * 7 + jj];
            }
        }
    }
    kernel(a.data(), b.data(), y.data());
    expect_near(y, expected);
}

namespace {

/// `for i < 5, j < 7, k < 9: y[i, j] (+/-)= [alpha *] a[i, k] * b[k, j]`, with alpha read from `alpha` if @p scaled
/// and the product subtracted if @p subtract; lifts it into a MatMul and loads it.
using ScaledKernel = void (*)(double*, double*, double*, double);
ScaledKernel lift_scaled(builder::StructuredSDFGBuilder& builder, bool scaled, bool subtract) {
    add_pointers(builder);
    types::Scalar element(types::PrimitiveType::Double);
    builder.add_container("alpha", element, true);
    builder.add_container("p", element);
    auto* scope = &builder.subject().root();
    for (auto [name, bound] : {std::pair{"i", 5}, {"j", 7}, {"k", 9}}) {
        builder.add_container(name, types::Scalar(types::PrimitiveType::Int64));
        auto var = symbolic::symbol(name);
        scope = &builder
                     .add_for(
                         *scope,
                         var,
                         symbolic::Lt(var, symbolic::integer(bound)),
                         symbolic::zero(),
                         symbolic::add(var, symbolic::one())
                     )
                     .root();
    }
    auto i = symbolic::symbol("i"), j = symbolic::symbol("j"), k = symbolic::symbol("k");
    auto at = [](const symbolic::Symbol& row, int width, const symbolic::Symbol& column) {
        return symbolic::add(symbolic::mul(row, symbolic::integer(width)), column);
    };
    auto& block = builder.add_block(*scope);
    auto& a = builder.add_access(block, "a");
    auto& b = builder.add_access(block, "b");
    auto& y_in = builder.add_access(block, "y");
    auto& y_out = builder.add_access(block, "y");
    data_flow::AccessNode* product = nullptr;
    auto& mul = builder.add_tasklet(block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, a, mul, "_in1", {at(i, 9, k)});
    builder.add_computational_memlet(block, b, mul, "_in2", {at(k, 7, j)});
    product = &builder.add_access(block, "p");
    builder.add_computational_memlet(block, mul, "_out", *product, {});
    if (scaled) {
        builder.add_container("q", element);
        auto& scale = builder.add_tasklet(block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block, builder.add_access(block, "alpha"), scale, "_in1", {});
        builder.add_computational_memlet(block, *product, scale, "_in2", {});
        product = &builder.add_access(block, "q");
        builder.add_computational_memlet(block, scale, "_out", *product, {});
    }
    auto code = subtract ? data_flow::TaskletCode::fp_sub : data_flow::TaskletCode::fp_add;
    auto& sum = builder.add_tasklet(block, code, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, y_in, sum, "_in1", {at(i, 7, j)});
    builder.add_computational_memlet(block, *product, sum, "_in2", {});
    builder.add_computational_memlet(block, sum, "_out", y_out, {at(i, 7, j)});

    analysis::AnalysisManager detection_manager(builder.subject());

    einsum::EinsumDetection detection(detection_manager);
    EXPECT_EQ(detection.run(builder.subject().root()), 1);
    if (detection.einsums().size() != 1) {
        return nullptr;
    }
    auto& cluster = *detection.einsums().at(0);
    einsum::Einsum2MatMul::MatMulAnalysis analysis;
    EXPECT_TRUE(einsum::Einsum2MatMul().analyze(cluster, analysis)) << cluster.toStr();
    EXPECT_EQ(analysis.factors.size(), (scaled ? 1u : 0u) + (subtract ? 1u : 0u));
    EXPECT_TRUE(einsum::replace_einsum_cluster(builder, cluster, einsum::Einsum2MatMul()).applied);
    EXPECT_TRUE(find_matmul(builder.subject().root()));
    return reinterpret_cast<ScaledKernel>(test::compile_and_load(builder));
}

void check_scaled(ScaledKernel kernel, double alpha, double sign, unsigned seed) {
    ASSERT_TRUE(kernel);
    auto a = random_values(5 * 9, seed), b = random_values(9 * 7, seed + 1), y = random_values(5 * 7, seed + 2);
    auto expected = y;
    for (int ii = 0; ii < 5; ++ii) {
        for (int jj = 0; jj < 7; ++jj) {
            for (int kk = 0; kk < 9; ++kk) {
                expected[ii * 7 + jj] += sign * alpha * a[ii * 9 + kk] * b[kk * 7 + jj];
            }
        }
    }
    kernel(a.data(), b.data(), y.data(), alpha);
    expect_near(y, expected);
}

} // namespace

TEST(Einsum2MatMulTest, ScaledContractionScalesTheProduct) {
    builder::StructuredSDFGBuilder builder("einsum_scaled", FunctionType_CPU);
    check_scaled(lift_scaled(builder, true, false), 1.5, 1.0, 20);
}

TEST(Einsum2MatMulTest, SubtractedContractionNegatesTheProduct) {
    builder::StructuredSDFGBuilder builder("einsum_subtracted", FunctionType_CPU);
    check_scaled(lift_scaled(builder, false, true), 1.0, -1.0, 30);
}

TEST(Einsum2MatMulTest, ScaledAndSubtractedContraction) {
    builder::StructuredSDFGBuilder builder("einsum_scaled_subtracted", FunctionType_CPU);
    check_scaled(lift_scaled(builder, true, true), 0.75, -1.0, 40);
}

TEST(Einsum2MatMulTest, OverlappingResultsAreNoMatMul) {
    // y[i + j] += a[i, k] * b[k, j]: rows of y overlap.
    builder::StructuredSDFGBuilder builder("overlapping", FunctionType_CPU);
    add_pointers(builder);
    auto i = symbolic::symbol("i"), j = symbolic::symbol("j"), k = symbolic::symbol("k");
    auto N = symbolic::integer(16), K = symbolic::integer(32);
    einsum::Einsum2MatMul::MatMulAnalysis analysis;
    EXPECT_FALSE(analyze_contraction(
        builder,
        {{"i", symbolic::integer(8)}, {"j", N}, {"k", K}},
        {symbolic::add(symbolic::mul(i, K), k)},
        {symbolic::add(symbolic::mul(k, N), j)},
        {symbolic::add(i, j)},
        analysis
    ));
}

namespace {

/// Loops `for (name < bound)...` around a block that @p body fills, after a nest zeroing y[0..zeroed) if @p zeroed is
/// non-zero; a, b, y are pointers of type @p T.
template<typename T>
void build_nest(
    builder::StructuredSDFGBuilder& builder,
    const std::vector<std::pair<std::string, int>>& loops,
    const std::function<void(structured_control_flow::Block&)>& body,
    int zeroed = 0
) {
    auto primitive = std::is_same_v<T, double> ? types::PrimitiveType::Double : types::PrimitiveType::Int32;
    types::Scalar element(primitive);
    types::Pointer pointer(element);
    for (auto name : {"a", "b", "y"}) {
        builder.add_container(name, pointer, true);
    }
    auto& root = builder.subject().root();
    auto loop = [&](structured_control_flow::Sequence& scope, const std::string& name, int bound) {
        if (!builder.subject().exists(name)) {
            builder.add_container(name, types::Scalar(types::PrimitiveType::Int64));
        }
        auto var = symbolic::symbol(name);
        return &builder
                    .add_for(
                        scope,
                        var,
                        symbolic::Lt(var, symbolic::integer(bound)),
                        symbolic::zero(),
                        symbolic::add(var, symbolic::one())
                    )
                    .root();
    };
    if (zeroed) {
        auto& fill = builder.add_block(*loop(root, "z", zeroed));
        auto& assign = builder.add_tasklet(fill, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(fill, builder.add_constant(fill, "0", element), assign, "_in", {});
        builder.add_computational_memlet(fill, assign, "_out", builder.add_access(fill, "y"), {symbolic::symbol("z")});
    }
    auto* scope = &root;
    for (auto& [name, bound] : loops) {
        scope = loop(*scope, name, bound);
    }
    body(builder.add_block(*scope));
}

/// `y[y_idx] += a[a_idx] (* b[b_idx])` of type @p T in @p block.
template<typename T>
void accumulate(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Block& block,
    const data_flow::Subset& y_idx,
    const data_flow::Subset& a_idx,
    const std::optional<data_flow::Subset>& b_idx = std::nullopt
) {
    const bool fp = std::is_same_v<T, double>;
    auto& y_out = builder.add_access(block, "y");
    data_flow::AccessNode* term = &builder.add_access(block, "a");
    data_flow::Subset term_idx = a_idx;
    if (b_idx) {
        auto name = builder.find_new_name("p");
        builder.add_container(name, types::Scalar(fp ? types::PrimitiveType::Double : types::PrimitiveType::Int32));
        auto& mul = builder.add_tasklet(
            block, fp ? data_flow::TaskletCode::fp_mul : data_flow::TaskletCode::int_mul, "_out", {"_in1", "_in2"}
        );
        builder.add_computational_memlet(block, *term, mul, "_in1", a_idx);
        builder.add_computational_memlet(block, builder.add_access(block, "b"), mul, "_in2", *b_idx);
        term = &builder.add_access(block, name);
        builder.add_computational_memlet(block, mul, "_out", *term, {});
        term_idx = {};
    }
    auto& add = builder.add_tasklet(
        block, fp ? data_flow::TaskletCode::fp_add : data_flow::TaskletCode::int_add, "_out", {"_in1", "_in2"}
    );
    builder.add_computational_memlet(block, builder.add_access(block, "y"), add, "_in1", y_idx);
    builder.add_computational_memlet(block, *term, add, "_in2", term_idx);
    builder.add_computational_memlet(block, add, "_out", y_out, y_idx);
}

/// Builds the SDFG @p build makes twice, one lifted by the cluster pass into a node of type @p Node, and expects both
/// to compute the same y from the same a, b and y.
template<typename Node, typename T>
void expect_lifted_like_loops(
    const std::string& name, const std::function<void(builder::StructuredSDFGBuilder&)>& build, size_t size
) {
    builder::StructuredSDFGBuilder loops(name + "_loops", FunctionType_CPU);
    build(loops);
    builder::StructuredSDFGBuilder lifted(name + "_lifted", FunctionType_CPU);
    build(lifted);
    {
        analysis::AnalysisManager analysis_manager(lifted.subject());
        einsum::EinsumClusterDetectionPass pass;
        ASSERT_TRUE(pass.run(lifted, analysis_manager));
    }
    bool found = false;
    visitor::for_each_block(lifted.subject().root(), [&](structured_control_flow::Block& block) {
        for (auto* node : block.dataflow().library_nodes()) {
            found |= dynamic_cast<Node*>(node) != nullptr;
        }
    });
    EXPECT_TRUE(found);

    using Function = void (*)(T*, T*, T*);
    auto reference = reinterpret_cast<Function>(test::compile_and_load(loops));
    auto function = reinterpret_cast<Function>(test::compile_and_load(lifted));
    std::vector<T> a(size), b(size), y(size);
    std::mt19937 generator(7);
    for (size_t i = 0; i < size; ++i) {
        a[i] = static_cast<T>(static_cast<int>(generator() % 19) - 9) / (std::is_same_v<T, double> ? 4 : 1);
        b[i] = static_cast<T>(static_cast<int>(generator() % 13) - 6);
        y[i] = static_cast<T>(static_cast<int>(generator() % 7) - 3);
    }
    auto expected = y;
    auto a_copy = a, b_copy = b;
    reference(a_copy.data(), b_copy.data(), expected.data());
    function(a.data(), b.data(), y.data());
    for (size_t i = 0; i < size; ++i) {
        EXPECT_EQ(y[i], expected[i]) << "element " << i;
    }
}

symbolic::Expression flat(const std::string& row, int width, const std::string& column) {
    return symbolic::add(symbolic::mul(symbolic::symbol(row), symbolic::integer(width)), symbolic::symbol(column));
}

} // namespace

TEST(Einsum2TensorTest, RowSumAddsToY) {
    expect_lifted_like_loops<math::tensor::SumNode, double>(
        "row_sum",
        [](builder::StructuredSDFGBuilder& builder) {
            build_nest<double>(builder, {{"i", 6}, {"j", 9}}, [&](structured_control_flow::Block& block) {
                accumulate<double>(builder, block, {symbolic::symbol("i")}, {flat("i", 9, "j")});
            });
        },
        64
    );
}

TEST(Einsum2TensorTest, ColumnSumOfAZeroedResultWritesY) {
    expect_lifted_like_loops<math::tensor::SumNode, double>(
        "column_sum",
        [](builder::StructuredSDFGBuilder& builder) {
            build_nest<double>(
                builder,
                {{"i", 6}, {"j", 9}},
                [&](structured_control_flow::Block& block) {
                    accumulate<double>(builder, block, {symbolic::symbol("j")}, {flat("i", 9, "j")});
                },
                9
            );
        },
        64
    );
}

TEST(Einsum2TensorTest, SumOfAllElementsIntoOne) {
    expect_lifted_like_loops<math::tensor::SumNode, double>(
        "total_sum",
        [](builder::StructuredSDFGBuilder& builder) {
            build_nest<double>(builder, {{"i", 6}, {"j", 9}}, [&](structured_control_flow::Block& block) {
                accumulate<double>(builder, block, {symbolic::integer(2)}, {flat("i", 9, "j")});
            });
        },
        64
    );
}

TEST(Einsum2TensorTest, OuterProductAddsToY) {
    expect_lifted_like_loops<math::tensor::TaskletTensorNode, double>(
        "outer",
        [](builder::StructuredSDFGBuilder& builder) {
            build_nest<double>(builder, {{"i", 6}, {"j", 9}}, [&](structured_control_flow::Block& block) {
                accumulate<double>(
                    builder,
                    block,
                    {flat("i", 9, "j")},
                    {symbolic::symbol("i")},
                    data_flow::Subset{symbolic::symbol("j")}
                );
            });
        },
        64
    );
}

TEST(Einsum2TensorTest, HadamardProductOfAZeroedResultWritesY) {
    expect_lifted_like_loops<math::tensor::TaskletTensorNode, double>(
        "hadamard",
        [](builder::StructuredSDFGBuilder& builder) {
            build_nest<double>(
                builder,
                {{"i", 40}},
                [&](structured_control_flow::Block& block) {
                    auto i = symbolic::symbol("i");
                    accumulate<double>(builder, block, {i}, {i}, data_flow::Subset{i});
                },
                40
            );
        },
        64
    );
}

TEST(Einsum2TensorTest, IntegerProductAddsThroughABuffer) {
    // A row of b scaled by each element of a, broadcasting b along i.
    expect_lifted_like_loops<math::tensor::TaskletTensorNode, int32_t>(
        "integer_product",
        [](builder::StructuredSDFGBuilder& builder) {
            build_nest<int32_t>(builder, {{"i", 6}, {"j", 9}}, [&](structured_control_flow::Block& block) {
                accumulate<int32_t>(
                    builder,
                    block,
                    {flat("i", 9, "j")},
                    {symbolic::symbol("i")},
                    data_flow::Subset{symbolic::symbol("j")}
                );
            });
        },
        64
    );
}

TEST(Einsum2TensorTest, SymbolicRowLengthsDelinearize) {
    // y[i * N + j] += a[i * N + k] * b[k * N + j] over flat pointers of N x N matrices: the loops stride by N.
    auto build = [](builder::StructuredSDFGBuilder& builder) {
        types::Pointer pointer{types::Scalar(types::PrimitiveType::Double)};
        for (auto name : {"a", "b", "y"}) {
            builder.add_container(name, pointer, true);
        }
        builder.add_container("N", types::Scalar(types::PrimitiveType::Int64), true);
        auto N = symbolic::symbol("N");
        auto* scope = &builder.subject().root();
        for (auto name : {"i", "j", "k"}) {
            builder.add_container(name, types::Scalar(types::PrimitiveType::Int64));
            auto var = symbolic::symbol(name);
            scope =
                &builder
                     .add_for(*scope, var, symbolic::Lt(var, N), symbolic::zero(), symbolic::add(var, symbolic::one()))
                     .root();
        }
        auto flat = [&](const char* row, const char* column) {
            return symbolic::add(symbolic::mul(symbolic::symbol(row), N), symbolic::symbol(column));
        };
        auto& block = builder.add_block(*scope);
        auto& fma = builder.add_tasklet(block, data_flow::TaskletCode::fp_fma, "_out", {"_in1", "_in2", "_in3"});
        builder.add_computational_memlet(block, builder.add_access(block, "a"), fma, "_in1", {flat("i", "k")});
        builder.add_computational_memlet(block, builder.add_access(block, "b"), fma, "_in2", {flat("k", "j")});
        builder.add_computational_memlet(block, builder.add_access(block, "y"), fma, "_in3", {flat("i", "j")});
        builder.add_computational_memlet(block, fma, "_out", builder.add_access(block, "y"), {flat("i", "j")});
    };

    builder::StructuredSDFGBuilder builder("symbolic_delinearized", FunctionType_CPU);
    build(builder);
    {
        analysis::AnalysisManager analysis_manager(builder.subject());
        einsum::EinsumDetection detection(analysis_manager);
        ASSERT_EQ(detection.run(builder.subject().root()), 1);
        einsum::Einsum2MatMul::MatMulAnalysis analysis;
        ASSERT_TRUE(einsum::Einsum2MatMul().analyze(*detection.einsums().at(0), analysis));
        symbolic::Expression N = symbolic::symbol("N"), one = symbolic::one();
        expect_layout(*analysis.layout_a, {N, N}, {N, one});
        expect_layout(*analysis.layout_b, {N, N}, {N, one});
        expect_layout(*analysis.layout_y, {N, N}, {N, one});
        einsum::EinsumClusterDetectionPass pass;
        ASSERT_TRUE(pass.run(builder, analysis_manager));
    }
    ASSERT_TRUE(find_matmul(builder.subject().root()));

    auto kernel = reinterpret_cast<void (*)(double*, double*, double*, int64_t)>(test::compile_and_load(builder));
    const int n = 7;
    auto a = random_values(n * n, 50), b = random_values(n * n, 51), y = random_values(n * n, 52);
    auto expected = y;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            for (int k = 0; k < n; ++k) {
                expected[i * n + j] += a[i * n + k] * b[k * n + j];
            }
        }
    }
    kernel(a.data(), b.data(), y.data(), n);
    expect_near(y, expected);
}

TEST(Einsum2TensorTest, ProductOfAnArrayWithItselfReadsItOnce) {
    // y[i] += a[i * 9 + k] * a[k]: both operands are a, as syrk's A A^T.
    expect_lifted_like_loops<math::tensor::MatMulNode, double>(
        "self_product",
        [](builder::StructuredSDFGBuilder& builder) {
            build_nest<double>(builder, {{"i", 6}, {"k", 9}}, [&](structured_control_flow::Block& block) {
                auto i = symbolic::symbol("i"), k = symbolic::symbol("k");
                builder.add_container("p", types::Scalar(types::PrimitiveType::Double));
                auto& mul = builder.add_tasklet(block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
                auto& a = builder.add_access(block, "a");
                builder.add_computational_memlet(block, a, mul, "_in1", {flat("i", 9, "k")});
                builder.add_computational_memlet(block, a, mul, "_in2", {k});
                auto& p = builder.add_access(block, "p");
                builder.add_computational_memlet(block, mul, "_out", p, {});
                auto& add = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
                builder.add_computational_memlet(block, builder.add_access(block, "y"), add, "_in1", {i});
                builder.add_computational_memlet(block, p, add, "_in2", {});
                builder.add_computational_memlet(block, add, "_out", builder.add_access(block, "y"), {i});
            });
        },
        64
    );
}

TEST(Einsum2TensorTest, SumReadingItsResultStaysLoops) {
    // y[i] += a[i * 9 + k] * y[k] reads elements of y the loops already wrote; a MatMul would read them before.
    builder::StructuredSDFGBuilder builder("reads_result", FunctionType_CPU);
    build_nest<double>(builder, {{"i", 9}, {"k", 9}}, [&](structured_control_flow::Block& block) {
        auto i = symbolic::symbol("i"), k = symbolic::symbol("k");
        builder.add_container("p", types::Scalar(types::PrimitiveType::Double));
        auto& mul = builder.add_tasklet(block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
        auto& y = builder.add_access(block, "y");
        builder.add_computational_memlet(block, builder.add_access(block, "a"), mul, "_in1", {flat("i", 9, "k")});
        builder.add_computational_memlet(block, y, mul, "_in2", {k});
        auto& p = builder.add_access(block, "p");
        builder.add_computational_memlet(block, mul, "_out", p, {});
        auto& add = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block, y, add, "_in1", {i});
        builder.add_computational_memlet(block, p, add, "_in2", {});
        builder.add_computational_memlet(block, add, "_out", builder.add_access(block, "y"), {i});
    });
    analysis::AnalysisManager analysis_manager(builder.subject());
    einsum::EinsumClusterDetectionPass pass;
    EXPECT_FALSE(pass.run(builder, analysis_manager));
    EXPECT_FALSE(find_matmul(builder.subject().root()));
}
