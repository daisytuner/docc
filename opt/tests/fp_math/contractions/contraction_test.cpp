#include "test_context.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <sstream>
#include <tuple>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "compile_and_load.h"
#include "precision_testing.h"
#include "sdfg/analysis/type_analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/math/blas/dot_node.h"
#include "sdfg/data_flow/library_nodes/math/blas/gemm_node.h"
#include "sdfg/data_flow/library_nodes/math/cmath/cmath_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/copy_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/fp_math/library_nodes/ozaki_matmul_node.h"
#include "sdfg/fp_math/passes/contraction_precision.h"
#include "sdfg/fp_math/transformations/ozaki_contraction.h"
#include "sdfg/fp_math/transformations/quantize_contraction.h"
#include "sdfg/structured_control_flow/reduce.h"
#include "sdfg/structured_control_flow/while.h"
#include "sdfg/transformations/transformation_registry.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/visitor/for_each.h"

using namespace sdfg;
using math::tensor::MatMulNode;
using types::PrimitiveType;

namespace {

/// Y[m, n] = A[m, k] @ B[k, n] over the argument pointers a, b, y of element type @p type.
MatMulNode& add_matmul(
    builder::StructuredSDFGBuilder& builder,
    PrimitiveType type,
    const symbolic::Expression& m,
    const symbolic::Expression& n,
    const symbolic::Expression& k
) {
    auto& sdfg = builder.subject();
    types::Pointer pointer{types::Scalar(type)};
    builder.add_container("a", pointer, true);
    builder.add_container("b", pointer, true);
    builder.add_container("y", pointer, true);
    auto& block = builder.add_block(sdfg.root());
    auto& a = builder.add_access(block, "a");
    auto& b = builder.add_access(block, "b");
    auto& y = builder.add_access(block, "y");
    auto& matmul = static_cast<MatMulNode&>(builder.add_library_node<MatMulNode>(
        block, DebugInfo(), math::tensor::TensorLayout({m, k}), math::tensor::TensorLayout({k, n})
    ));
    builder.add_computational_memlet(block, a, matmul, "A", {}, pointer);
    builder.add_computational_memlet(block, b, matmul, "B", {}, pointer);
    builder.add_computational_memlet(block, y, matmul, "Y", {}, pointer);
    return matmul;
}

using test::matmuls;

constexpr int64_t M = 6, N = 9, K = 33;

/// Operands with rows and columns of different magnitudes, negative values and an all-zero row of A.
template<typename T>
void fill(std::vector<T>& a, std::vector<T>& b) {
    test::fill(a, b, M, N, K);
}

/// Largest error of @p transform's result, relative to sum_k |A[i, k] B[k, j]|, with A scaled by @p a_scale.
template<typename T>
double relative_error(
    const std::string& name,
    const std::function<void(data_flow::LibraryNode&, builder::StructuredSDFGBuilder&)>& transform,
    double a_scale = 1.0
) {
    auto type = std::is_same_v<T, float> ? PrimitiveType::Float : PrimitiveType::Double;
    builder::StructuredSDFGBuilder builder(name, FunctionType_CPU);
    auto& matmul = add_matmul(builder, type, symbolic::integer(M), symbolic::integer(N), symbolic::integer(K));
    transform(matmul, builder);
    auto function = reinterpret_cast<void (*)(T*, T*, T*)>(test::compile_and_load(builder));

    std::vector<T> a, b, y(M * N, T(-7));
    fill(a, b);
    for (auto& x : a) {
        x = static_cast<T>(x * a_scale);
    }
    function(a.data(), b.data(), y.data());

    double worst = test::relative_error(a, b, y, M, N, K);
    std::ostringstream text;
    text << std::scientific << worst;
    ::testing::Test::RecordProperty("relative_error_" + name, text.str());
    return worst;
}

template<typename Transformation, typename... Args>
std::function<void(data_flow::LibraryNode&, builder::StructuredSDFGBuilder&)> applying(Args... args) {
    return [=](data_flow::LibraryNode& node, builder::StructuredSDFGBuilder& builder) {
        analysis::AnalysisManager analysis_manager(builder.subject());
        Transformation transformation(node, args...);
        ASSERT_TRUE(transformation.can_be_applied(builder, analysis_manager));
        transformation.apply(builder, analysis_manager);
        EXPECT_NO_THROW(builder.subject().validate());
    };
}

} // namespace

TEST(QuantizeContractionTest, BuildsInt8MatMul) {
    builder::StructuredSDFGBuilder builder("quantize_structure", FunctionType_CPU);
    auto& matmul =
        add_matmul(builder, PrimitiveType::Float, symbolic::integer(M), symbolic::integer(N), symbolic::integer(K));
    applying<fp_math::QuantizeContraction>()(matmul, builder);

    auto found = matmuls(builder.subject().root());
    ASSERT_EQ(found.size(), 1);
    EXPECT_EQ(
        found.front()->types(),
        (math::tensor::ContractionTypes{PrimitiveType::Int8, PrimitiveType::Int32, PrimitiveType::Int32})
    );
}

TEST(QuantizeContractionTest, ComputesInTheContractionsTypeWithMaxReductions) {
    // A Float matmul quantizes and scales in Float, so targets without Double run it; its scales are Max reductions.
    builder::StructuredSDFGBuilder builder("quantize_types", FunctionType_CPU);
    auto& matmul =
        add_matmul(builder, PrimitiveType::Float, symbolic::integer(M), symbolic::integer(N), symbolic::integer(K));
    applying<fp_math::QuantizeContraction>()(matmul, builder);

    auto& sdfg = builder.subject();
    for (auto& name : sdfg.containers()) {
        EXPECT_NE(builder.declared_type(name)->primitive_type(), PrimitiveType::Double) << name;
    }
    size_t reductions = 0;
    std::function<void(structured_control_flow::ControlFlowNode&)> visit =
        [&](structured_control_flow::ControlFlowNode& node) {
            if (auto* reduce = dynamic_cast<structured_control_flow::Reduce*>(&node)) {
                ASSERT_EQ(reduce->reductions().size(), 1);
                EXPECT_EQ(reduce->reductions().front().operation, structured_control_flow::ReductionOperation::Max);
                ++reductions;
            }
            if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
                for (size_t i = 0; i < sequence->size(); i++) {
                    visit(sequence->at(i));
                }
            } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
                visit(loop->root());
            }
        };
    visit(sdfg.root());
    EXPECT_EQ(reductions, 2);
}

TEST(QuantizeContractionTest, Rejects) {
    auto rejected = [](PrimitiveType type, const symbolic::Expression& k, int bits) {
        builder::StructuredSDFGBuilder builder("quantize_rejects", FunctionType_CPU);
        auto& matmul = add_matmul(builder, type, symbolic::integer(M), symbolic::integer(N), k);
        analysis::AnalysisManager analysis_manager(builder.subject());
        return !fp_math::QuantizeContraction(matmul, bits).can_be_applied(builder, analysis_manager);
    };
    EXPECT_TRUE(rejected(PrimitiveType::Int32, symbolic::integer(K), 8));
    EXPECT_TRUE(rejected(PrimitiveType::Float, symbolic::symbol("K"), 8));
    EXPECT_TRUE(rejected(PrimitiveType::Float, symbolic::integer(200000), 8));
    EXPECT_TRUE(rejected(PrimitiveType::Float, symbolic::integer(K), 9));
    EXPECT_FALSE(rejected(PrimitiveType::Float, symbolic::integer(K), 4));
}

TEST(QuantizeContractionTest, Float_WithinQuantizationError) {
    // Each product errs by at most ~1/127 of its row's and column's largest magnitudes; measured 3.6e-3.
    EXPECT_LT(relative_error<float>("quantize_float", applying<fp_math::QuantizeContraction>()), 1e-2);
}

TEST(QuantizeContractionTest, Double_WithinQuantizationError) {
    EXPECT_LT(relative_error<double>("quantize_double", applying<fp_math::QuantizeContraction>()), 1e-2);
}

TEST(QuantizeContractionTest, TinyRowsDoNotOverflow) {
    // Rows whose largest magnitude lies below q / max_finite, where the factor q / s would overflow to infinity.
    EXPECT_LT(relative_error<double>("quantize_double_tiny", applying<fp_math::QuantizeContraction>(), 1e-303), 1e-2);
    EXPECT_LT(relative_error<float>("quantize_float_tiny", applying<fp_math::QuantizeContraction>(), 1e-34), 1e-2);
}

TEST(QuantizeContractionTest, JsonRoundTrip) {
    builder::StructuredSDFGBuilder builder("quantize_json", FunctionType_CPU);
    auto& matmul =
        add_matmul(builder, PrimitiveType::Float, symbolic::integer(M), symbolic::integer(N), symbolic::integer(K));
    nlohmann::json description;
    fp_math::QuantizeContraction(matmul, 6).to_json(description);
    EXPECT_EQ(description["parameters"]["bits"], 6);
    std::string error;
    EXPECT_TRUE(
        transformations::
            verify_transformation_round_trip(test_context().transformation_registry(), builder, description, error)
    ) << error;
    nlohmann::json direct;
    fp_math::QuantizeContraction(matmul, 8, fp_math::Rescaling::Direct).to_json(direct);
    EXPECT_EQ(direct["parameters"]["rescaling"], "direct");
    EXPECT_TRUE(
        transformations::verify_transformation_round_trip(test_context().transformation_registry(), builder, direct, error)
    ) << error;
}

TEST(QuantizeContractionTest, Direct_MultipliesOnly) {
    // Direct rescaling needs no floor and no powers of two, for units that compute neither exactly.
    builder::StructuredSDFGBuilder builder("quantize_direct_structure", FunctionType_CPU);
    auto& matmul =
        add_matmul(builder, PrimitiveType::Float, symbolic::integer(M), symbolic::integer(N), symbolic::integer(K));
    applying<fp_math::QuantizeContraction>(8, fp_math::Rescaling::Direct)(matmul, builder);
    std::function<void(structured_control_flow::ControlFlowNode&)> visit =
        [&](structured_control_flow::ControlFlowNode& node) {
            if (auto* block = dynamic_cast<structured_control_flow::Block*>(&node)) {
                for (auto* library_node : block->dataflow().library_nodes()) {
                    auto* cmath = dynamic_cast<math::cmath::CMathNode*>(library_node);
                    EXPECT_TRUE(
                        !cmath || (cmath->function() != math::cmath::CMathFunction::floor &&
                                   cmath->function() != math::cmath::CMathFunction::exp2)
                    );
                }
            } else if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
                for (size_t i = 0; i < sequence->size(); i++) {
                    visit(sequence->at(i));
                }
            } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
                visit(loop->root());
            }
        };
    visit(builder.subject().root());
}

TEST(QuantizeContractionTest, Direct_WithinQuantizationError) {
    auto direct = applying<fp_math::QuantizeContraction>(8, fp_math::Rescaling::Direct);
    EXPECT_LT(relative_error<float>("quantize_float_direct", direct), 1e-2);
}

namespace {

constexpr int64_t H = 3;

/// Largest error of the quantized Y[h] = A[h] @ B[h] over H matrices relative to sum_k |A[h, i, k] B[h, k, j]|, where
/// matrix h of A is scaled by 2^(20 h), so that scales shared across the batch would lose the smaller ones. B is stored
/// transposed per matrix, as the keys of attention scores are, or is one matrix all of them share if @p shared_b.
double batched_relative_error(
    const std::function<void(data_flow::LibraryNode&, builder::StructuredSDFGBuilder&)>& transform,
    bool shared_b,
    size_t int8_matmuls = 1
) {
    builder::StructuredSDFGBuilder builder(shared_b ? "quantize_broadcast" : "quantize_batched", FunctionType_CPU);
    types::Pointer pointer{types::Scalar(PrimitiveType::Float)};
    for (auto name : {"a", "b", "y"}) {
        builder.add_container(name, pointer, true);
    }
    auto& block = builder.add_block(builder.subject().root());
    using math::tensor::TensorLayout;
    auto i = [](int64_t value) {
        return symbolic::integer(value);
    };
    TensorLayout layout_a({i(H), i(M), i(K)});
    TensorLayout layout_b = shared_b ? TensorLayout({i(K), i(N)})
                                     : TensorLayout({i(H), i(K), i(N)}, {i(K * N), i(1), i(K)});
    TensorLayout layout_y({i(H), i(M), i(N)});
    auto& matmul = static_cast<MatMulNode&>(builder.add_library_node<MatMulNode>(
        block, DebugInfo(), layout_a, layout_b, math::tensor::QUANTIZATION_MATCH_INPUTS, &layout_y
    ));
    builder.add_computational_memlet(block, builder.add_access(block, "a"), matmul, "A", {}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "b"), matmul, "B", {}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "y"), matmul, "Y", {}, pointer);
    transform(matmul, builder);

    auto found = matmuls(builder.subject().root());
    EXPECT_EQ(found.size(), int8_matmuls);
    for (auto* int8 : found) {
        EXPECT_EQ(int8->layout_a().dims(), 3);
        EXPECT_EQ(int8->layout_b().dims(), 3);
    }
    auto function = reinterpret_cast<void (*)(float*, float*, float*)>(test::compile_and_load(builder));

    std::vector<float> a, b, y(H * M * N, -7.0f);
    std::vector<float> a_matrix, b_matrix;
    fill(a_matrix, b_matrix);
    if (shared_b) {
        b = b_matrix;
    }
    for (int64_t h = 0; h < H; h++) {
        for (auto x : a_matrix) {
            a.push_back(std::ldexp(x, static_cast<int>(20 * h)));
        }
        // Stored transposed: element [k, j] of matrix h at h K N + j K + k.
        for (int64_t j = 0; j < N && !shared_b; j++) {
            for (int64_t k = 0; k < K; k++) {
                b.push_back(b_matrix[k * N + j] * static_cast<float>(h + 1));
            }
        }
    }
    function(a.data(), b.data(), y.data());

    double worst = 0;
    for (int64_t h = 0; h < H; h++) {
        for (int64_t row = 0; row < M; row++) {
            for (int64_t column = 0; column < N; column++) {
                long double exact = 0, magnitude = 0;
                for (int64_t k = 0; k < K; k++) {
                    auto b_value = shared_b ? b[k * N + column] : b[h * K * N + column * K + k];
                    auto product = static_cast<long double>(a[h * M * K + row * K + k]) * b_value;
                    exact += product;
                    magnitude += std::fabs(product);
                }
                auto value = y[h * M * N + row * N + column];
                EXPECT_TRUE(std::isfinite(value)) << h << ", " << row << ", " << column;
                if (magnitude != 0) {
                    worst = std::max(worst, static_cast<double>(std::fabs(value - exact) / magnitude));
                }
            }
        }
    }
    return worst;
}

} // namespace

TEST(QuantizeContractionTest, Batched_ScalesEachMatrix) {
    for (auto rescaling : {fp_math::Rescaling::Exponents, fp_math::Rescaling::Direct}) {
        EXPECT_LT(batched_relative_error(applying<fp_math::QuantizeContraction>(8, rescaling), false), 1e-2);
    }
}

TEST(QuantizeContractionTest, Batched_BroadcastsASharedOperand) {
    EXPECT_LT(batched_relative_error(applying<fp_math::QuantizeContraction>(8, fp_math::Rescaling::Direct), true), 1e-2);
}

TEST(OzakiContractionTest, RejectsBatchedMatMuls) {
    builder::StructuredSDFGBuilder builder("ozaki_batched", FunctionType_CPU);
    types::Pointer pointer{types::Scalar(PrimitiveType::Double)};
    for (auto name : {"a", "b", "y"}) {
        builder.add_container(name, pointer, true);
    }
    auto& block = builder.add_block(builder.subject().root());
    auto shape = [](int64_t rows, int64_t columns) {
        return math::tensor::TensorLayout({symbolic::integer(H), symbolic::integer(rows), symbolic::integer(columns)});
    };
    auto& matmul = builder.add_library_node<MatMulNode>(block, DebugInfo(), shape(M, K), shape(K, N));
    builder.add_computational_memlet(block, builder.add_access(block, "a"), matmul, "A", {}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "b"), matmul, "B", {}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "y"), matmul, "Y", {}, pointer);
    analysis::AnalysisManager analysis_manager(builder.subject());
    EXPECT_FALSE(fp_math::OzakiContraction(matmul).can_be_applied(builder, analysis_manager));
    EXPECT_TRUE(fp_math::QuantizeContraction(matmul).can_be_applied(builder, analysis_manager));
}

TEST(OzakiContractionTest, DefaultSplits) {
    builder::StructuredSDFGBuilder builder("ozaki_splits", FunctionType_CPU);
    auto& matmul =
        add_matmul(builder, PrimitiveType::Double, symbolic::integer(M), symbolic::integer(N), symbolic::integer(K));
    fp_math::OzakiContraction slicing(matmul, fp_math::OzakiVariant::Slicing);
    EXPECT_EQ(slicing.effective_splits(), 8);
    EXPECT_EQ(slicing.matmuls(), 36);
    fp_math::OzakiContraction modular(matmul, fp_math::OzakiVariant::Modular);
    EXPECT_EQ(modular.effective_splits(), 16);
    EXPECT_EQ(modular.matmuls(), 16);
    EXPECT_GE(fp_math::OzakiContraction::modular_bits(16, K), 55);
}

TEST(OzakiContractionTest, BuildsOneInt8MatMulPerModulus) {
    builder::StructuredSDFGBuilder builder("ozaki_structure", FunctionType_CPU);
    auto& matmul =
        add_matmul(builder, PrimitiveType::Float, symbolic::integer(M), symbolic::integer(N), symbolic::integer(K));
    applying<fp_math::OzakiContraction>(fp_math::OzakiVariant::Modular, 5)(matmul, builder);

    auto found = matmuls(builder.subject().root());
    ASSERT_EQ(found.size(), 5);
    for (auto* inner : found) {
        EXPECT_EQ(inner->input_type(), PrimitiveType::Int8);
        EXPECT_EQ(inner->output_type(), PrimitiveType::Int32);
    }
}

TEST(OzakiContractionTest, Rejects) {
    builder::StructuredSDFGBuilder builder("ozaki_rejects", FunctionType_CPU);
    auto& matmul =
        add_matmul(builder, PrimitiveType::Double, symbolic::integer(M), symbolic::integer(N), symbolic::symbol("K"));
    analysis::AnalysisManager analysis_manager(builder.subject());
    EXPECT_FALSE(fp_math::OzakiContraction(matmul).can_be_applied(builder, analysis_manager));
    EXPECT_FALSE(
        fp_math::OzakiContraction(matmul, fp_math::OzakiVariant::Slicing).can_be_applied(builder, analysis_manager)
    );
}

TEST(OzakiContractionTest, NativeBaseline) {
    auto native = [](data_flow::LibraryNode&, builder::StructuredSDFGBuilder&) {
    };
    // The Ozaki variants below match these: 1.7e-16 and 5.6e-8 measured.
    EXPECT_LT(relative_error<double>("native_double", native), 5e-16);
    EXPECT_LT(relative_error<float>("native_float", native), 1e-7);
}

TEST(OzakiContractionTest, Slicing_Double_AtDoublePrecision) {
    EXPECT_LT(
        relative_error<
            double>("ozaki_slicing_double", applying<fp_math::OzakiContraction>(fp_math::OzakiVariant::Slicing, 0)),
        5e-16
    );
}

TEST(OzakiContractionTest, Slicing_Float_AtFloatPrecision) {
    EXPECT_LT(
        relative_error<
            float>("ozaki_slicing_float", applying<fp_math::OzakiContraction>(fp_math::OzakiVariant::Slicing, 0)),
        1e-7
    );
}

TEST(OzakiContractionTest, Slicing_FewerSlicesLessAccurate) {
    auto coarse = relative_error<
        double>("ozaki_slicing_2", applying<fp_math::OzakiContraction>(fp_math::OzakiVariant::Slicing, 2));
    EXPECT_GT(coarse, 1e-6);
    EXPECT_LT(coarse, 1e-3);
}

TEST(OzakiContractionTest, Modular_Double_AtDoublePrecision) {
    EXPECT_LT(
        relative_error<
            double>("ozaki_modular_double", applying<fp_math::OzakiContraction>(fp_math::OzakiVariant::Modular, 0)),
        5e-16
    );
}

TEST(OzakiContractionTest, Modular_Float_AtFloatPrecision) {
    EXPECT_LT(
        relative_error<
            float>("ozaki_modular_float", applying<fp_math::OzakiContraction>(fp_math::OzakiVariant::Modular, 0)),
        1e-7
    );
}

TEST(OzakiContractionTest, Modular_FewerModuliLessAccurate) {
    auto coarse = relative_error<
        double>("ozaki_modular_6", applying<fp_math::OzakiContraction>(fp_math::OzakiVariant::Modular, 6));
    EXPECT_GT(coarse, 1e-12);
    EXPECT_LT(coarse, 1e-3);
}

TEST(OzakiContractionTest, JsonRoundTrip) {
    builder::StructuredSDFGBuilder builder("ozaki_json", FunctionType_CPU);
    auto& matmul =
        add_matmul(builder, PrimitiveType::Double, symbolic::integer(M), symbolic::integer(N), symbolic::integer(K));
    for (auto [variant, rescaling] :
         {std::pair{fp_math::OzakiVariant::Slicing, fp_math::Rescaling::Exponents},
          std::pair{fp_math::OzakiVariant::Modular, fp_math::Rescaling::Exponents},
          std::pair{fp_math::OzakiVariant::Slicing, fp_math::Rescaling::Direct}}) {
        nlohmann::json description;
        fp_math::OzakiContraction(matmul, variant, 3, rescaling).to_json(description);
        std::string error;
        EXPECT_TRUE(
            transformations::
                verify_transformation_round_trip(test_context().transformation_registry(), builder, description, error)
        ) << error;
    }
}

namespace {

auto ozaki_direct(int slices) {
    return applying<fp_math::OzakiContraction>(fp_math::OzakiVariant::Slicing, slices, fp_math::Rescaling::Direct);
}

} // namespace

TEST(OzakiContractionTest, Direct_SlicesInTheContractionsTypeByRounding) {
    // For units without Double, floor or exact powers of two: rint, the absolute maxima's fabs and fmax, and
    // multiplications only, and s(s+1)/2 Int8 matmuls.
    builder::StructuredSDFGBuilder builder("ozaki_direct_structure", FunctionType_CPU);
    auto& matmul =
        add_matmul(builder, PrimitiveType::Float, symbolic::integer(M), symbolic::integer(N), symbolic::integer(K));
    ozaki_direct(2)(matmul, builder);

    auto& sdfg = builder.subject();
    for (auto& name : sdfg.containers()) {
        EXPECT_NE(builder.declared_type(name)->primitive_type(), PrimitiveType::Double) << name;
    }
    EXPECT_EQ(matmuls(sdfg.root()).size(), 3);
    std::function<void(structured_control_flow::ControlFlowNode&)> visit =
        [&](structured_control_flow::ControlFlowNode& node) {
            if (auto* block = dynamic_cast<structured_control_flow::Block*>(&node)) {
                for (auto* library_node : block->dataflow().library_nodes()) {
                    if (auto* cmath = dynamic_cast<math::cmath::CMathNode*>(library_node)) {
                        using math::cmath::CMathFunction;
                        auto function = cmath->function();
                        EXPECT_TRUE(
                            function == CMathFunction::rint || function == CMathFunction::fabs ||
                            function == CMathFunction::fmax
                        ) << cmath->name();
                    }
                }
            } else if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
                for (size_t i = 0; i < sequence->size(); i++) {
                    visit(sequence->at(i));
                }
            } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
                visit(loop->root());
            }
        };
    visit(sdfg.root());
}

namespace {

/// The values of the floating-point constants @p sdfg's blocks compute with.
std::vector<double> float_constants(StructuredSDFG& sdfg) {
    std::vector<double> values;
    visitor::for_each_block(sdfg.root(), [&](structured_control_flow::Block& block) {
        for (auto* node : block.dataflow().data_nodes()) {
            auto* constant = dynamic_cast<data_flow::ConstantNode*>(node);
            if (constant && types::is_floating_point(constant->type().primitive_type())) {
                values.push_back(std::stod(constant->data()));
            }
        }
    });
    return values;
}

/// Whether @p sdfg starts the absolute maxima of its scales at @p tiny, and at Float's own smallest normal nowhere.
void expect_least_scale(StructuredSDFG& sdfg, double tiny) {
    auto values = float_constants(sdfg);
    EXPECT_NE(std::find(values.begin(), values.end(), tiny), values.end());
    EXPECT_EQ(
        std::find(values.begin(), values.end(), static_cast<double>(std::numeric_limits<float>::min())), values.end()
    );
}

} // namespace

TEST(OzakiContractionTest, Direct_ScalesAtLeastTheTargetsSmallestNormal) {
    // A target computing in a float of fewer exponent bits flushes Float's smallest normal to zero, which would leave
    // the scale of an all-zero row zero and its reciprocal infinite.
    double tiny = std::ldexp(1.0, -62);
    builder::StructuredSDFGBuilder builder("ozaki_direct_tiny", FunctionType_CPU);
    auto& matmul =
        add_matmul(builder, PrimitiveType::Float, symbolic::integer(M), symbolic::integer(N), symbolic::integer(K));
    applying<fp_math::OzakiContraction>(fp_math::OzakiVariant::Slicing, 2, fp_math::Rescaling::Direct, 0, tiny)(
        matmul, builder
    );
    expect_least_scale(builder.subject(), tiny);
}

TEST(QuantizeContractionTest, Direct_ScalesAtLeastTheTargetsSmallestNormal) {
    double tiny = std::ldexp(1.0, -62);
    builder::StructuredSDFGBuilder builder("quantize_direct_tiny", FunctionType_CPU);
    auto& matmul =
        add_matmul(builder, PrimitiveType::Float, symbolic::integer(M), symbolic::integer(N), symbolic::integer(K));
    applying<fp_math::QuantizeContraction>(8, fp_math::Rescaling::Direct, tiny)(matmul, builder);
    expect_least_scale(builder.subject(), tiny);
}

TEST(OzakiContractionTest, Direct_TwoSlicesBetweenInt8AndFloat) {
    // Two slices keep about 15 bits of each row and column, far beyond int8 quantization, far below Float.
    auto error = relative_error<float>("ozaki_direct_2", ozaki_direct(2));
    EXPECT_LT(error, 1e-4);
    EXPECT_GT(error, 1e-7);
}

TEST(OzakiContractionTest, Direct_Float_AtFloatPrecision) {
    EXPECT_LT(relative_error<float>("ozaki_direct_float", ozaki_direct(0)), 1e-6);
}

TEST(OzakiContractionTest, Direct_Batched_ScalesEachMatrix) {
    EXPECT_LT(batched_relative_error(ozaki_direct(2), false, 3), 1e-4);
}

namespace {

/// B's slices and the absolute maxima of its columns, as slicing with direct rescaling prepares them.
std::pair<std::vector<std::vector<int8_t>>, std::vector<float>> prepare_b(const std::vector<float>& b, int slices) {
    const float q = 127.0f;
    std::vector<float> scales(N, std::numeric_limits<float>::min());
    for (int64_t k = 0; k < K; k++) {
        for (int64_t j = 0; j < N; j++) {
            scales[j] = std::max(scales[j], std::fabs(b[k * N + j]));
        }
    }
    std::vector<std::vector<int8_t>> digits(slices, std::vector<int8_t>(K * N));
    for (int64_t e = 0; e < K * N; e++) {
        float rest = b[e] / scales[e % N] * q;
        for (int t = 0; t < slices; t++) {
            if (t > 0) {
                rest = (rest - digits[t - 1][e]) * (2 * q);
            }
            digits[t][e] = static_cast<int8_t>(std::rint(rest));
        }
    }
    return {digits, scales};
}

/// y = a @ b through an OzakiMatMul node, with b's two slices prepared by prepare_b.
std::vector<float> prepared_product(const std::vector<float>& a, const std::vector<float>& b) {
    builder::StructuredSDFGBuilder builder("ozaki_matmul_prepared", FunctionType_CPU);
    auto& sdfg = builder.subject();
    types::Pointer f32{types::Scalar(PrimitiveType::Float)};
    types::Pointer i8{types::Scalar(PrimitiveType::Int8)};
    for (auto name : {"a", "sb", "y"}) {
        builder.add_container(name, f32, true);
    }
    builder.add_container("b0", i8, true);
    builder.add_container("b1", i8, true);
    auto& block = builder.add_block(sdfg.root());
    auto& node = builder.add_library_node<fp_math::OzakiMatMulNode>(
        block,
        DebugInfo(),
        math::tensor::TensorLayout({symbolic::integer(M), symbolic::integer(K)}),
        math::tensor::TensorLayout({symbolic::integer(M), symbolic::integer(N)}),
        PrimitiveType::Float,
        2
    );
    for (auto [container, connector] : {std::pair{"y", "Y"}, {"a", "A"}, {"sb", "SB"}, {"b0", "B0"}, {"b1", "B1"}}) {
        auto& type = container[0] == 'b' ? i8 : f32;
        builder.add_computational_memlet(block, builder.add_access(block, container), node, connector, {}, type);
    }

    analysis::AnalysisManager analysis_manager(sdfg);
    EXPECT_TRUE(fp_math::expand_ozaki_matmuls(builder, analysis_manager));
    EXPECT_EQ(matmuls(sdfg.root()).size(), 3);
    auto function =
        reinterpret_cast<void (*)(float*, float*, float*, int8_t*, int8_t*)>(test::compile_and_load(builder));
    auto [digits, scales] = prepare_b(b, 2);
    std::vector<float> a_copy = a, y(M * N, -7.0f);
    function(a_copy.data(), scales.data(), y.data(), digits[0].data(), digits[1].data());
    return y;
}

} // namespace

TEST(OzakiContractionTest, Prepared_MatchesSlicingInTheGraph) {
    // B sliced before, once, computes what slicing it with A computes.
    std::vector<float> a, b;
    fill(a, b);
    auto prepared = prepared_product(a, b);

    builder::StructuredSDFGBuilder builder("ozaki_direct_reference", FunctionType_CPU);
    auto& matmul =
        add_matmul(builder, PrimitiveType::Float, symbolic::integer(M), symbolic::integer(N), symbolic::integer(K));
    ozaki_direct(2)(matmul, builder);
    auto function = reinterpret_cast<void (*)(float*, float*, float*)>(test::compile_and_load(builder));
    std::vector<float> direct(M * N, -7.0f);
    function(a.data(), b.data(), direct.data());

    for (int64_t e = 0; e < M * N; e++) {
        EXPECT_NEAR(prepared[e], direct[e], 1e-6f * std::max(1.0f, std::fabs(direct[e]))) << "element " << e;
    }
}

TEST(OzakiContractionTest, Prepared_BatchedTransposed) {
    // Two matrices, B stored transposed, its N rows of K, as a cache holds a row per token per head.
    constexpr int64_t BATCH = 2;
    builder::StructuredSDFGBuilder builder("ozaki_matmul_prepared_batched", FunctionType_CPU);
    auto& sdfg = builder.subject();
    types::Pointer f32{types::Scalar(PrimitiveType::Float)};
    types::Pointer i8{types::Scalar(PrimitiveType::Int8)};
    for (auto name : {"a", "sb", "y"}) {
        builder.add_container(name, f32, true);
    }
    builder.add_container("b0", i8, true);
    builder.add_container("b1", i8, true);
    auto& block = builder.add_block(sdfg.root());
    auto batched = [](int64_t rows, int64_t columns) {
        return math::tensor::TensorLayout({symbolic::integer(BATCH), symbolic::integer(rows), symbolic::integer(columns)});
    };
    auto& node = builder.add_library_node<
        fp_math::OzakiMatMulNode>(block, DebugInfo(), batched(M, K), batched(M, N), PrimitiveType::Float, 2, true);
    for (auto [container, connector] : {std::pair{"y", "Y"}, {"a", "A"}, {"sb", "SB"}, {"b0", "B0"}, {"b1", "B1"}}) {
        auto& type = container[0] == 'b' ? i8 : f32;
        builder.add_computational_memlet(block, builder.add_access(block, container), node, connector, {}, type);
    }
    analysis::AnalysisManager analysis_manager(sdfg);
    EXPECT_TRUE(fp_math::expand_ozaki_matmuls(builder, analysis_manager));
    auto function =
        reinterpret_cast<void (*)(float*, float*, float*, int8_t*, int8_t*)>(test::compile_and_load(builder));

    std::vector<float> a, scales;
    std::vector<std::vector<float>> b(BATCH);
    std::vector<int8_t> digits0, digits1;
    for (int64_t e = 0; e < BATCH; e++) {
        std::vector<float> a_e;
        fill(a_e, b[e]);
        for (auto& value : b[e]) {
            value *= static_cast<float>(e + 1);
        }
        a.insert(a.end(), a_e.begin(), a_e.end());
        auto [d, s] = prepare_b(b[e], 2);
        scales.insert(scales.end(), s.begin(), s.end());
        // Transposed: element (k, j) of B at j * K + k.
        for (int64_t j = 0; j < N; j++) {
            for (int64_t k = 0; k < K; k++) {
                digits0.push_back(d[0][k * N + j]);
                digits1.push_back(d[1][k * N + j]);
            }
        }
    }
    std::vector<float> y(BATCH * M * N, -7.0f);
    function(a.data(), scales.data(), y.data(), digits0.data(), digits1.data());
    for (int64_t e = 0; e < BATCH; e++) {
        for (int64_t i = 0; i < M; i++) {
            for (int64_t j = 0; j < N; j++) {
                long double exact = 0, magnitude = 0;
                for (int64_t k = 0; k < K; k++) {
                    long double term = static_cast<long double>(a[(e * M + i) * K + k]) * b[e][k * N + j];
                    exact += term;
                    magnitude += std::fabs(term);
                }
                // Two slices keep about 14 bits of each operand.
                EXPECT_LE(std::fabs(y[(e * M + i) * N + j] - exact), 1e-4 * magnitude) << e << " " << i << " " << j;
            }
        }
    }
}

TEST(OzakiContractionTest, Prepared_SlicedRows) {
    // q @ K^T from K's rows sliced by OzakiSlice, as a cache slices each token's keys when it stores them.
    constexpr int64_t BATCH = 2;
    builder::StructuredSDFGBuilder builder("ozaki_slice_rows", FunctionType_CPU);
    auto& sdfg = builder.subject();
    types::Pointer f32{types::Scalar(PrimitiveType::Float)};
    types::Pointer i8{types::Scalar(PrimitiveType::Int8)};
    for (auto name : {"q", "keys", "y"}) {
        builder.add_container(name, f32, true);
    }
    for (auto name : {"s", "d0", "d1"}) {
        builder.add_container(name, name[0] == 's' ? static_cast<const types::IType&>(f32) : i8, true);
    }
    auto batched = [](int64_t rows, int64_t columns) {
        return math::tensor::TensorLayout({symbolic::integer(BATCH), symbolic::integer(rows), symbolic::integer(columns)});
    };
    auto& slice_block = builder.add_block(sdfg.root());
    auto& slice =
        builder
            .add_library_node<fp_math::OzakiSliceNode>(slice_block, DebugInfo(), batched(N, K), PrimitiveType::Float, 2);
    for (auto [container, connector] : {std::pair{"keys", "X"}, {"s", "S"}, {"d0", "D0"}, {"d1", "D1"}}) {
        auto& type = container[0] == 'd' ? i8 : f32;
        builder
            .add_computational_memlet(slice_block, builder.add_access(slice_block, container), slice, connector, {}, type);
    }
    auto& block = builder.add_block(sdfg.root());
    auto& node = builder.add_library_node<
        fp_math::OzakiMatMulNode>(block, DebugInfo(), batched(M, K), batched(M, N), PrimitiveType::Float, 2, true);
    for (auto [container, connector] : {std::pair{"y", "Y"}, {"q", "A"}, {"s", "SB"}, {"d0", "B0"}, {"d1", "B1"}}) {
        auto& type = container[0] == 'd' ? i8 : f32;
        builder.add_computational_memlet(block, builder.add_access(block, container), node, connector, {}, type);
    }
    analysis::AnalysisManager analysis_manager(sdfg);
    EXPECT_TRUE(fp_math::expand_ozaki_matmuls(builder, analysis_manager));
    auto function =
        reinterpret_cast<void (*)(float*, float*, float*, float*, int8_t*, int8_t*)>(test::compile_and_load(builder));

    std::vector<float> q, keys;
    for (int64_t e = 0; e < BATCH; e++) {
        std::vector<float> a, b;
        fill(a, b);
        q.insert(q.end(), a.begin(), a.end());
        // Keys as rows: element (j, k) of the cache is B's (k, j).
        for (int64_t j = 0; j < N; j++) {
            for (int64_t k = 0; k < K; k++) {
                keys.push_back(b[k * N + j] * static_cast<float>(e + 1));
            }
        }
    }
    std::vector<float> y(BATCH * M * N, -7.0f), scales(BATCH * N);
    std::vector<int8_t> d0(BATCH * N * K), d1(BATCH * N * K);
    function(q.data(), keys.data(), y.data(), scales.data(), d0.data(), d1.data());
    for (int64_t e = 0; e < BATCH; e++) {
        for (int64_t i = 0; i < M; i++) {
            for (int64_t j = 0; j < N; j++) {
                long double exact = 0, magnitude = 0;
                for (int64_t k = 0; k < K; k++) {
                    long double term = static_cast<long double>(q[(e * M + i) * K + k]) * keys[(e * N + j) * K + k];
                    exact += term;
                    magnitude += std::fabs(term);
                }
                EXPECT_LE(std::fabs(y[(e * M + i) * N + j] - exact), 1e-4 * magnitude) << e << " " << i << " " << j;
            }
        }
    }
}

TEST(OzakiContractionTest, Prepared_OneSliceB) {
    // B prepared in one slice, as FP8 weights are; for a target computing in 13 bits, Float A takes two, and the two
    // products A_1 B_1 and A_2 B_1 compute A times B's slice to about A's two-slice precision.
    builder::StructuredSDFGBuilder builder("ozaki_matmul_prepared_one_slice", FunctionType_CPU);
    auto& sdfg = builder.subject();
    types::Pointer f32{types::Scalar(PrimitiveType::Float)};
    types::Pointer i8{types::Scalar(PrimitiveType::Int8)};
    for (auto name : {"a", "sb", "y"}) {
        builder.add_container(name, f32, true);
    }
    builder.add_container("b0", i8, true);
    auto& block = builder.add_block(sdfg.root());
    auto& node = builder.add_library_node<fp_math::OzakiMatMulNode>(
        block,
        DebugInfo(),
        math::tensor::TensorLayout({symbolic::integer(M), symbolic::integer(K)}),
        math::tensor::TensorLayout({symbolic::integer(M), symbolic::integer(N)}),
        PrimitiveType::Float,
        1
    );
    for (auto [container, connector] : {std::pair{"y", "Y"}, {"a", "A"}, {"sb", "SB"}, {"b0", "B0"}}) {
        auto& type = container[0] == 'b' ? i8 : f32;
        builder.add_computational_memlet(block, builder.add_access(block, container), node, connector, {}, type);
    }
    analysis::AnalysisManager analysis_manager(sdfg);
    EXPECT_TRUE(fp_math::expand_ozaki_matmuls(builder, analysis_manager, 13));
    EXPECT_EQ(matmuls(sdfg.root()).size(), 2);

    auto function = reinterpret_cast<void (*)(float*, float*, float*, int8_t*)>(test::compile_and_load(builder));
    std::vector<float> a, b;
    fill(a, b);
    auto [digits, scales] = prepare_b(b, 1);
    std::vector<float> y(M * N, -7.0f);
    function(a.data(), scales.data(), y.data(), digits[0].data());
    double worst = 0;
    for (int64_t i = 0; i < M; i++) {
        for (int64_t j = 0; j < N; j++) {
            long double exact = 0, magnitude = 0;
            for (int64_t k = 0; k < K; k++) {
                long double term = static_cast<long double>(a[i * K + k]) * digits[0][k * N + j] / 127.0L * scales[j];
                exact += term;
                magnitude += std::fabs(term);
            }
            worst = std::max(worst, static_cast<double>(std::fabs(y[i * N + j] - exact) / magnitude));
        }
    }
    // One slice of A would err by about 1e-2; two keep about 14 bits.
    EXPECT_LT(worst, 2e-4);
}

TEST(OzakiContractionTest, Prepared_JsonRoundTrip) {
    builder::StructuredSDFGBuilder builder("ozaki_matmul_json", FunctionType_CPU);
    auto& block = builder.add_block(builder.subject().root());
    auto& node = static_cast<fp_math::OzakiMatMulNode&>(builder.add_library_node<fp_math::OzakiMatMulNode>(
        block,
        DebugInfo(),
        math::tensor::TensorLayout({symbolic::integer(M), symbolic::integer(K)}),
        math::tensor::TensorLayout({symbolic::integer(M), symbolic::integer(N)}),
        PrimitiveType::Float,
        3
    ));
    auto json = fp_math::OzakiMatMulNodeSerializer().serialize(node);
    json["debug_info"] = nlohmann::json::object();
    serializer::JSONSerializer().debug_info_to_json(json["debug_info"], DebugInfo());
    auto& restored =
        static_cast<fp_math::OzakiMatMulNode&>(fp_math::OzakiMatMulNodeSerializer().deserialize(json, builder, block));
    EXPECT_EQ(restored.slices(), 3);
    EXPECT_EQ(restored.inputs().size(), 6);
    EXPECT_TRUE(symbolic::eq(restored.n(), symbolic::integer(N)));
    EXPECT_TRUE(symbolic::eq(restored.k(), symbolic::integer(K)));
}

namespace {

/// Y = A @ B as add_matmul, with A, B and Y of element types of their own.
MatMulNode& add_typed_matmul(
    builder::StructuredSDFGBuilder& builder, PrimitiveType a_type, PrimitiveType b_type, PrimitiveType y_type
) {
    auto& sdfg = builder.subject();
    types::Pointer a_pointer{types::Scalar(a_type)}, b_pointer{types::Scalar(b_type)}, y_pointer{types::Scalar(y_type)};
    builder.add_container("a", a_pointer, true);
    builder.add_container("b", b_pointer, true);
    builder.add_container("y", y_pointer, true);
    auto& block = builder.add_block(sdfg.root());
    auto& a = builder.add_access(block, "a");
    auto& b = builder.add_access(block, "b");
    auto& y = builder.add_access(block, "y");
    auto& matmul = static_cast<MatMulNode&>(builder.add_library_node<MatMulNode>(
        block,
        DebugInfo(),
        math::tensor::TensorLayout({symbolic::integer(M), symbolic::integer(K)}),
        math::tensor::TensorLayout({symbolic::integer(K), symbolic::integer(N)})
    ));
    builder.add_computational_memlet(block, a, matmul, "A", {}, a_pointer);
    builder.add_computational_memlet(block, b, matmul, "B", {}, b_pointer);
    builder.add_computational_memlet(block, y, matmul, "Y", {}, y_pointer);
    return matmul;
}

/// The slices of A and B and the Int8 matmuls slicing picks by precision for operands of @p a_type and @p b_type into
/// Float, for a target computing in @p max_bits.
std::tuple<int, int, int> slices_by_precision(
    PrimitiveType a_type, PrimitiveType b_type, int max_bits, fp_math::Rescaling rescaling = fp_math::Rescaling::Direct
) {
    builder::StructuredSDFGBuilder builder("ozaki_by_precision", FunctionType_CPU);
    auto& matmul = add_typed_matmul(builder, a_type, b_type, PrimitiveType::Float);
    fp_math::OzakiContraction ozaki(matmul, fp_math::OzakiVariant::Slicing, 0, rescaling, max_bits);
    auto [a, b] = ozaki.operand_splits();
    return {a, b, ozaki.matmuls()};
}

} // namespace

TEST(OzakiContractionTest, Slices_ByPrecision) {
    // ceil((significand + 2 guard bits) / 7) per operand, at most what the Float result keeps (26 bits).
    EXPECT_EQ(slices_by_precision(PrimitiveType::Float, PrimitiveType::Float, 0), std::make_tuple(4, 4, 10));
    EXPECT_EQ(slices_by_precision(PrimitiveType::Half, PrimitiveType::Half, 0), std::make_tuple(2, 2, 3));
    EXPECT_EQ(slices_by_precision(PrimitiveType::BFloat, PrimitiveType::BFloat, 0), std::make_tuple(2, 2, 3));
    EXPECT_EQ(slices_by_precision(PrimitiveType::Float8E4M3, PrimitiveType::Float8E4M3, 0), std::make_tuple(1, 1, 1));
    EXPECT_EQ(slices_by_precision(PrimitiveType::Float8E5M2, PrimitiveType::Float8E5M2, 0), std::make_tuple(1, 1, 1));
    EXPECT_EQ(slices_by_precision(PrimitiveType::Int8, PrimitiveType::Int8, 0), std::make_tuple(1, 1, 1));
}

TEST(OzakiContractionTest, Slices_TargetCap) {
    // A target computing in a float of 11 significand bits, as a float18 unit: 13 bits with guard bits.
    EXPECT_EQ(slices_by_precision(PrimitiveType::Float, PrimitiveType::Float, 13), std::make_tuple(2, 2, 3));
    EXPECT_EQ(slices_by_precision(PrimitiveType::BFloat, PrimitiveType::BFloat, 13), std::make_tuple(2, 2, 3));
    EXPECT_EQ(slices_by_precision(PrimitiveType::Float8E4M3, PrimitiveType::Float8E4M3, 13), std::make_tuple(1, 1, 1));
}

TEST(OzakiContractionTest, Slices_Mixed) {
    // Products (t, u) with t <= 2, u <= 1, t + u <= 3: B's single slice keeps its bytes, and two Int8 matmuls.
    EXPECT_EQ(slices_by_precision(PrimitiveType::BFloat, PrimitiveType::Float8E4M3, 13), std::make_tuple(2, 1, 2));
    EXPECT_EQ(slices_by_precision(PrimitiveType::Float, PrimitiveType::Float8E4M3, 0), std::make_tuple(4, 1, 4));
    // Rescaling by exponents slices both operands alike.
    EXPECT_EQ(
        std::get<
            2>(slices_by_precision(PrimitiveType::BFloat, PrimitiveType::Float8E4M3, 13, fp_math::Rescaling::Exponents)),
        3
    );
}

TEST(OzakiContractionTest, Slices_Explicit) {
    builder::StructuredSDFGBuilder builder("ozaki_given_slices", FunctionType_CPU);
    auto& matmul =
        add_typed_matmul(builder, PrimitiveType::Float8E4M3, PrimitiveType::Float8E4M3, PrimitiveType::Float);
    fp_math::OzakiContraction ozaki(matmul, fp_math::OzakiVariant::Slicing, 2, fp_math::Rescaling::Direct, 13);
    EXPECT_EQ(ozaki.operand_splits(), std::make_pair(2, 2));
    EXPECT_EQ(ozaki.matmuls(), 3);
}

namespace {
/// @p value rounded to bfloat16's bits, to nearest, ties to even (for finite values).
uint16_t to_bfloat(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
}

float from_bfloat(uint16_t bits) {
    uint32_t widened = static_cast<uint32_t>(bits) << 16;
    float value;
    std::memcpy(&value, &widened, sizeof(value));
    return value;
}
} // namespace

TEST(OzakiContractionTest, Direct_BFloat) {
    // Two slices by precision, three Int8 matmuls, accurate to about bfloat16's own rounding (2^-8).
    if (!DOCC_TEST_CXX_HAS_BF16) {
        GTEST_SKIP() << "the compiler of the generated code has no __bf16";
    }
    builder::StructuredSDFGBuilder builder("ozaki_bfloat", FunctionType_CPU);
    auto& matmul = add_typed_matmul(builder, PrimitiveType::BFloat, PrimitiveType::BFloat, PrimitiveType::BFloat);
    applying<
        fp_math::OzakiContraction>(fp_math::OzakiVariant::Slicing, 0, fp_math::Rescaling::Direct, 0)(matmul, builder);
    EXPECT_EQ(matmuls(builder.subject().root()).size(), 3);

    // The host holds bfloat16 as its bits, which the generated code reads as __bf16.
    auto function = reinterpret_cast<void (*)(uint16_t*, uint16_t*, uint16_t*)>(test::compile_and_load(builder));
    std::vector<float> a_values, b_values;
    fill(a_values, b_values);
    std::vector<uint16_t> a(a_values.size()), b(b_values.size()), y(M * N);
    for (size_t i = 0; i < a.size(); i++) {
        a[i] = to_bfloat(a_values[i]);
    }
    for (size_t i = 0; i < b.size(); i++) {
        b[i] = to_bfloat(b_values[i]);
    }
    function(a.data(), b.data(), y.data());
    double worst = 0;
    for (int64_t i = 0; i < M; i++) {
        for (int64_t j = 0; j < N; j++) {
            long double exact = 0, magnitude = 0;
            for (int64_t k = 0; k < K; k++) {
                long double term = static_cast<long double>(from_bfloat(a[i * K + k])) * from_bfloat(b[k * N + j]);
                exact += term;
                magnitude += std::fabs(term);
            }
            worst = std::max(worst, static_cast<double>(std::fabs(from_bfloat(y[i * N + j]) - exact) / magnitude));
        }
    }
    EXPECT_LT(worst, 2e-2);
}

TEST(OzakiContractionTest, Direct_RejectsModular) {
    builder::StructuredSDFGBuilder builder("ozaki_direct_modular", FunctionType_CPU);
    auto& matmul =
        add_matmul(builder, PrimitiveType::Float, symbolic::integer(M), symbolic::integer(N), symbolic::integer(K));
    analysis::AnalysisManager analysis_manager(builder.subject());
    fp_math::OzakiContraction modular(matmul, fp_math::OzakiVariant::Modular, 0, fp_math::Rescaling::Direct);
    EXPECT_FALSE(modular.can_be_applied(builder, analysis_manager));
}

namespace {

/// C = alpha A @ B^T + beta C over the argument pointers a[M, K], b[N, K], c[M, N] of Double, as a GEMM node; beta
/// "runtime" reads beta from an argument instead of a constant.
math::blas::GEMMNode& add_gemm(builder::StructuredSDFGBuilder& builder, const std::string& alpha, const std::string& beta) {
    auto& sdfg = builder.subject();
    types::Scalar element(PrimitiveType::Double);
    types::Pointer pointer(element);
    builder.add_container("a", pointer, true);
    builder.add_container("b", pointer, true);
    builder.add_container("c", pointer, true);
    auto& block = builder.add_block(sdfg.root());
    auto& gemm = static_cast<math::blas::GEMMNode&>(builder.add_library_node<math::blas::GEMMNode>(
        block,
        DebugInfo(),
        data_flow::ImplementationType_NONE,
        math::blas::BLAS_Precision::d,
        math::blas::BLAS_Layout::RowMajor,
        math::blas::BLAS_Transpose::No,
        math::blas::BLAS_Transpose::Trans,
        symbolic::integer(M),
        symbolic::integer(N),
        symbolic::integer(K),
        symbolic::integer(K),
        symbolic::integer(K),
        symbolic::integer(N)
    ));
    builder.add_computational_memlet(block, builder.add_access(block, "a"), gemm, "__A", {}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "b"), gemm, "__B", {}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "c"), gemm, "__C", {}, pointer);
    builder.add_computational_memlet(block, builder.add_constant(block, alpha, element), gemm, "__alpha", {}, element);
    if (beta == "runtime") {
        builder.add_container("beta", element, true);
        builder.add_computational_memlet(block, builder.add_access(block, "beta"), gemm, "__beta", {}, element);
    } else {
        builder.add_computational_memlet(block, builder.add_constant(block, beta, element), gemm, "__beta", {}, element);
    }
    return gemm;
}

/// Largest error of the transformed GEMM, relative to |alpha| sum_k |A B| + |beta C|.
double gemm_relative_error(
    const std::string& name,
    double alpha,
    double beta,
    const std::function<void(data_flow::LibraryNode&, builder::StructuredSDFGBuilder&)>& transform
) {
    builder::StructuredSDFGBuilder builder(name, FunctionType_CPU);
    auto& gemm = add_gemm(builder, std::to_string(alpha), std::to_string(beta));
    transform(gemm, builder);
    auto function = reinterpret_cast<void (*)(double*, double*, double*)>(test::compile_and_load(builder));

    std::vector<double> a, b_row_major;
    fill(a, b_row_major);
    std::vector<double> b(N * K), c(M * N), initial(M * N);
    for (int64_t k = 0; k < K; k++) {
        for (int64_t j = 0; j < N; j++) {
            b[j * K + k] = b_row_major[k * N + j];
        }
    }
    for (int64_t e = 0; e < M * N; e++) {
        // BLAS ignores C if beta is 0, even NaNs.
        initial[e] = c[e] = beta == 0 ? std::nan("")
                                      : std::ldexp(static_cast<double>(e % 7) - 3.0, static_cast<int>(e % 5));
    }
    function(a.data(), b.data(), c.data());

    double worst = 0;
    for (int64_t i = 0; i < M; i++) {
        for (int64_t j = 0; j < N; j++) {
            long double exact = 0, magnitude = 0;
            for (int64_t k = 0; k < K; k++) {
                exact += static_cast<long double>(a[i * K + k]) * b[j * K + k];
                magnitude += std::fabs(static_cast<long double>(a[i * K + k]) * b[j * K + k]);
            }
            exact *= alpha;
            magnitude *= std::fabs(alpha);
            if (beta != 0) {
                exact += beta * static_cast<long double>(initial[i * N + j]);
                magnitude += std::fabs(beta * static_cast<long double>(initial[i * N + j]));
            }
            EXPECT_TRUE(std::isfinite(c[i * N + j])) << "row " << i << ", column " << j;
            if (magnitude > 0) {
                worst = std::max(worst, static_cast<double>(std::fabs(c[i * N + j] - exact) / magnitude));
            }
        }
    }
    return worst;
}

} // namespace

TEST(OzakiContractionTest, Gemm_AlphaBetaTransposed) {
    auto ozaki = applying<fp_math::OzakiContraction>(fp_math::OzakiVariant::Modular, 0);
    EXPECT_LT(gemm_relative_error("ozaki_gemm", 2.0, 0.5, ozaki), 5e-16);
}

TEST(OzakiContractionTest, Gemm_BetaZeroIgnoresC) {
    auto ozaki = applying<fp_math::OzakiContraction>(fp_math::OzakiVariant::Slicing, 0);
    EXPECT_LT(gemm_relative_error("ozaki_gemm_beta0", 1.0, 0.0, ozaki), 5e-16);
}

TEST(QuantizeContractionTest, Gemm_AlphaBetaTransposed) {
    EXPECT_LT(gemm_relative_error("quantize_gemm", -1.5, 1.0, applying<fp_math::QuantizeContraction>()), 1e-2);
    auto direct = applying<fp_math::QuantizeContraction>(8, fp_math::Rescaling::Direct);
    EXPECT_LT(gemm_relative_error("quantize_gemm_direct", -1.5, 1.0, direct), 1e-2);
}

TEST(QuantizeContractionTest, Gemm_QuantizesInStorageOrder) {
    // B is stored transposed (b[N, K]): its quantization reads along its rows and keeps it so, and the Int8 matmul
    // takes B in that order.
    builder::StructuredSDFGBuilder builder("quantize_storage", FunctionType_CPU);
    auto& gemm = add_gemm(builder, "1.0", "0.0");
    applying<fp_math::QuantizeContraction>()(gemm, builder);

    auto found = matmuls(builder.subject().root());
    ASSERT_EQ(found.size(), 1);
    auto& layout_b = found.front()->layout_b();
    EXPECT_EQ(layout_b.is_2d_col_or_row_major(), math::tensor::TensorLayout::LAYOUT_COL_MAJOR);
    EXPECT_TRUE(symbolic::eq(layout_b.get_stride(1), symbolic::integer(K)));
    EXPECT_EQ(found.front()->layout_a().is_2d_col_or_row_major(), math::tensor::TensorLayout::LAYOUT_ROW_MAJOR);
}

TEST(OzakiContractionTest, Gemm_DirectTransposed) {
    EXPECT_LT(gemm_relative_error("ozaki_gemm_direct", 2.0, 0.5, ozaki_direct(2)), 1e-4);
}

TEST(ContractionTest, Direct_ReadsRowMajorCopyOfTransposedB) {
    // B is stored transposed (b[N, K]): a TensorCopy makes it row-major first, so that the scales of its columns
    // reduce along rows and every Int8 matmul takes B row-major.
    for (auto transform : {applying<fp_math::QuantizeContraction>(8, fp_math::Rescaling::Direct), ozaki_direct(2)}) {
        builder::StructuredSDFGBuilder builder("direct_row_major_b", FunctionType_CPU);
        auto& gemm = add_gemm(builder, "1.0", "0.0");
        transform(gemm, builder);

        int copies = 0;
        visitor::for_each_block(builder.subject().root(), [&](structured_control_flow::Block& block) {
            for (auto* node : block.dataflow().library_nodes()) {
                copies += dynamic_cast<math::tensor::TensorCopyNode*>(node) != nullptr;
            }
        });
        EXPECT_EQ(copies, 1);
        auto found = matmuls(builder.subject().root());
        ASSERT_FALSE(found.empty());
        for (auto* matmul : found) {
            EXPECT_EQ(matmul->layout_b().is_2d_col_or_row_major(), math::tensor::TensorLayout::LAYOUT_ROW_MAJOR);
        }
    }
}

TEST(ContractionPrecisionTest, Parse) {
    using fp_math::ContractionPrecision;
    for (auto spec : {"native", "int8", "int4", "ozaki1", "ozaki2", "ozaki1:6", "ozaki2:12"}) {
        EXPECT_EQ(ContractionPrecision::parse(spec).str(), spec);
    }
    auto ozaki = ContractionPrecision::parse("ozaki");
    EXPECT_EQ(ozaki.kind, ContractionPrecision::Kind::Ozaki);
    EXPECT_EQ(ozaki.variant, fp_math::OzakiVariant::Modular);
    EXPECT_EQ(ozaki.parameter, 0);
    auto slicing = ContractionPrecision::parse("ozaki1:6");
    EXPECT_EQ(slicing.variant, fp_math::OzakiVariant::Slicing);
    EXPECT_EQ(slicing.parameter, 6);
    for (auto spec : {"", "int9", "int1", "ozaki3", "ozaki1:", "ozaki:4", "ozaki2:0", "fp16"}) {
        EXPECT_THROW(ContractionPrecision::parse(spec), std::invalid_argument) << spec;
    }
}

TEST(ContractionPrecisionTest, PassReplacesSupportedContractions) {
    builder::StructuredSDFGBuilder builder("precision_pass", FunctionType_CPU);
    auto& sdfg = builder.subject();
    add_gemm(builder, "1.0", "0.0");
    // A second, integer matmul that no precision applies to.
    types::Pointer int_pointer{types::Scalar(PrimitiveType::Int32)};
    builder.add_container("x", int_pointer, true);
    builder.add_container("w", int_pointer, true);
    builder.add_container("z", int_pointer, true);
    auto& block = builder.add_block(sdfg.root());
    auto& integer = builder.add_library_node<MatMulNode>(
        block,
        DebugInfo(),
        math::tensor::TensorLayout({symbolic::integer(M), symbolic::integer(K)}),
        math::tensor::TensorLayout({symbolic::integer(K), symbolic::integer(N)})
    );
    builder.add_computational_memlet(block, builder.add_access(block, "x"), integer, "A", {}, int_pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "w"), integer, "B", {}, int_pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "z"), integer, "Y", {}, int_pointer);

    analysis::AnalysisManager analysis_manager(sdfg);
    fp_math::ContractionPrecisionPass pass(fp_math::ContractionPrecision::parse("ozaki2:4"));
    EXPECT_TRUE(pass.run(builder, analysis_manager));
    EXPECT_NO_THROW(sdfg.validate());

    // The GEMM became 4 Int8 matmuls; the integer matmul stays.
    auto found = matmuls(sdfg.root());
    ASSERT_EQ(found.size(), 5);
    int int8 = 0;
    for (auto* matmul : found) {
        int8 += matmul->input_type() == PrimitiveType::Int8;
    }
    EXPECT_EQ(int8, 4);
    EXPECT_FALSE(pass.run(builder, analysis_manager));
}

TEST(ContractionPrecisionTest, NativeChangesNothing) {
    builder::StructuredSDFGBuilder builder("precision_native", FunctionType_CPU);
    add_gemm(builder, "1.0", "0.0");
    analysis::AnalysisManager analysis_manager(builder.subject());
    fp_math::ContractionPrecisionPass pass(fp_math::ContractionPrecision::parse("native"));
    EXPECT_FALSE(pass.run(builder, analysis_manager));
}

TEST(ContractionPrecisionTest, SharedLoweringUsesTheSamePrecisionForPreparedAndOrdinaryMatmuls) {
    for (auto [spec, bits, products] :
         {std::tuple{"ozaki1", 0, 14}, std::tuple{"ozaki1", 13, 5}, std::tuple{"ozaki1:1", 13, 2}}) {
        builder::StructuredSDFGBuilder builder("shared_precision", FunctionType_CPU);
        auto& sdfg = builder.subject();
        add_matmul(builder, PrimitiveType::Float, symbolic::integer(M), symbolic::integer(N), symbolic::integer(K));
        types::Pointer f32{types::Scalar(PrimitiveType::Float)};
        types::Pointer i8{types::Scalar(PrimitiveType::Int8)};
        for (auto name : {"ap", "sp", "yp"}) {
            builder.add_container(name, f32, true);
        }
        builder.add_container("bp", i8, true);
        auto& block = builder.add_block(sdfg.root());
        auto& prepared = builder.add_library_node<fp_math::OzakiMatMulNode>(
            block,
            DebugInfo(),
            math::tensor::TensorLayout({symbolic::integer(M), symbolic::integer(K)}),
            math::tensor::TensorLayout({symbolic::integer(M), symbolic::integer(N)}),
            PrimitiveType::Float,
            1
        );
        for (auto [container, connector] : {std::pair{"yp", "Y"}, {"ap", "A"}, {"sp", "SB"}, {"bp", "B0"}}) {
            builder.add_computational_memlet(
                block, builder.add_access(block, container), prepared, connector, {}, container[0] == 'b' ? i8 : f32
            );
        }
        analysis::AnalysisManager analysis_manager(sdfg);
        docc::target::TargetPrecision target;
        target.direct_rescaling = true;
        target.contraction_bits = bits;
        EXPECT_TRUE(fp_math::lower_contractions(builder, analysis_manager, spec, target));
        EXPECT_EQ(matmuls(sdfg.root()).size(), products) << spec << " " << bits;
        EXPECT_FALSE(fp_math::lower_contractions(builder, analysis_manager, spec, target));
        EXPECT_NO_THROW(sdfg.validate());
    }
}

TEST(ContractionPrecisionTest, SharedLoweringReportsUnsupportedPrecision) {
    builder::StructuredSDFGBuilder builder("unsupported_precision", FunctionType_CPU);
    add_matmul(builder, PrimitiveType::Float, symbolic::integer(M), symbolic::integer(N), symbolic::symbol("K"));
    analysis::AnalysisManager analysis_manager(builder.subject());
    docc::target::TargetPrecision target;
    EXPECT_THROW(fp_math::lower_contractions(builder, analysis_manager, "ozaki1", target), std::runtime_error);
    target.direct_rescaling = true;
    EXPECT_THROW(fp_math::lower_contractions(builder, analysis_manager, "ozaki2:4", target), std::invalid_argument);
}

TEST(ContractionPrecisionTest, SharedLoweringRejectsUncoveredContractions) {
    builder::StructuredSDFGBuilder builder("uncovered_precision", FunctionType_CPU);
    auto& sdfg = builder.subject();
    types::Scalar f64(PrimitiveType::Double);
    types::Pointer pointer(f64);
    builder.add_container("x", pointer, true);
    builder.add_container("z", pointer, true);
    builder.add_container("out", f64, true);
    auto& block = builder.add_block(sdfg.root());
    auto& dot = builder.add_library_node<math::blas::DotNode>(
        block, DebugInfo(), math::blas::ImplementationType_BLAS, math::blas::BLAS_Precision::d, symbolic::integer(K)
    );
    builder.add_computational_memlet(block, builder.add_access(block, "x"), dot, "__x", {}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "z"), dot, "__y", {}, pointer);
    builder.add_computational_memlet(block, dot, "__out", builder.add_access(block, "out"), {}, f64);
    analysis::AnalysisManager analysis_manager(sdfg);
    docc::target::TargetPrecision target;
    EXPECT_FALSE(fp_math::lower_contractions(builder, analysis_manager, "native", target));
    EXPECT_THROW(fp_math::lower_contractions(builder, analysis_manager, "ozaki", target), std::runtime_error);
}

TEST(ContractionPrecisionTest, LowerPrecisionFlattensSharedWeightBatchesFirst) {
    // Exponent rescaling emulates no batches, but a batch of rows with a shared B is one matrix.
    builder::StructuredSDFGBuilder builder("flattened_precision", FunctionType_CPU);
    auto& sdfg = builder.subject();
    types::Pointer pointer{types::Scalar(PrimitiveType::Double)};
    for (auto name : {"a", "b", "y"}) {
        builder.add_container(name, pointer, true);
    }
    auto& block = builder.add_block(sdfg.root());
    auto m = symbolic::integer(M), n = symbolic::integer(N), k = symbolic::integer(K), batch = symbolic::integer(2);
    auto& matmul = builder.add_library_node<
        MatMulNode>(block, DebugInfo(), math::tensor::TensorLayout({batch, m, k}), math::tensor::TensorLayout({k, n}));
    for (auto [container, connector] : {std::pair{"a", "A"}, {"b", "B"}, {"y", "Y"}}) {
        builder.add_computational_memlet(block, builder.add_access(block, container), matmul, connector, {}, pointer);
    }
    analysis::AnalysisManager analysis_manager(sdfg);
    {
        auto clone = sdfg.clone();
        builder::StructuredSDFGBuilder copy(clone);
        analysis::AnalysisManager copy_analysis(copy.subject());
        EXPECT_THROW(
            fp_math::lower_contractions(copy, copy_analysis, "ozaki2", docc::target::TargetPrecision()),
            std::runtime_error
        );
    }
    docc::target::TargetOptions options{.target = "none", .category = "", .remote_tuning = false};
    options.contraction_precision = fp_math::resolve_contraction_precision(nullptr, "ozaki2");
    EXPECT_TRUE(fp_math::lower_precision(builder, analysis_manager, options, nullptr, true));
    for (auto* product : matmuls(sdfg.root())) {
        EXPECT_EQ(product->input_type(), PrimitiveType::Int8);
    }
    EXPECT_NO_THROW(sdfg.validate());
}

TEST(ContractionPrecisionTest, ResolvesTheTargetDefault) {
    docc::target::DoccTarget target;
    target.precision.default_contraction = "ozaki1";
    EXPECT_EQ(fp_math::resolve_contraction_precision(&target, ""), "ozaki1");
    EXPECT_EQ(fp_math::resolve_contraction_precision(&target, "int8"), "int8");
    EXPECT_EQ(fp_math::resolve_contraction_precision(nullptr, ""), "native");
    EXPECT_THROW(fp_math::resolve_contraction_precision(nullptr, "ozaki3"), std::invalid_argument);
}

TEST(OzakiContractionTest, Gemm_RequiresConstantCoefficients) {
    // BLAS skips C for beta = 0 and A @ B for alpha = 0, which only constants reveal.
    auto applies = [](const std::string& alpha, const std::string& beta) {
        builder::StructuredSDFGBuilder builder("gemm_coefficients", FunctionType_CPU);
        auto& gemm = add_gemm(builder, alpha, beta);
        analysis::AnalysisManager analysis_manager(builder.subject());
        bool quantize = fp_math::QuantizeContraction(gemm).can_be_applied(builder, analysis_manager);
        bool ozaki = fp_math::OzakiContraction(gemm).can_be_applied(builder, analysis_manager);
        EXPECT_EQ(quantize, ozaki);
        return ozaki;
    };
    EXPECT_TRUE(applies("2.0", "0.5"));
    EXPECT_FALSE(applies("1.0", "runtime"));
    EXPECT_FALSE(applies("0.0", "1.0"));
}

namespace {

/// Y = A @ B for A = 2^1022 and B = 2^-1022 everywhere: Y = K exactly, although 2^1022 * K overflows.
void expect_extreme_exponents_exact(
    const std::string& name,
    const std::function<void(data_flow::LibraryNode&, builder::StructuredSDFGBuilder&)>& transform
) {
    builder::StructuredSDFGBuilder builder(name, FunctionType_CPU);
    auto& matmul =
        add_matmul(builder, PrimitiveType::Double, symbolic::integer(M), symbolic::integer(N), symbolic::integer(K));
    transform(matmul, builder);
    auto function = reinterpret_cast<void (*)(double*, double*, double*)>(test::compile_and_load(builder));
    std::vector<double> a(M * K, std::ldexp(1.0, 1022)), b(K * N, std::ldexp(1.0, -1022)), y(M * N, -1.0);
    function(a.data(), b.data(), y.data());
    for (auto value : y) {
        EXPECT_EQ(value, static_cast<double>(K)) << name;
    }
}

} // namespace

TEST(OzakiContractionTest, ExtremeExponentsDoNotOverflow) {
    expect_extreme_exponents_exact(
        "ozaki_extreme_slicing", applying<fp_math::OzakiContraction>(fp_math::OzakiVariant::Slicing, 0)
    );
    expect_extreme_exponents_exact(
        "ozaki_extreme_modular", applying<fp_math::OzakiContraction>(fp_math::OzakiVariant::Modular, 0)
    );
}

TEST(QuantizeContractionTest, ExtremeExponentsDoNotOverflow) {
    expect_extreme_exponents_exact("quantize_extreme", applying<fp_math::QuantizeContraction>());
}

namespace {

using test::PrecisionTestTargets;

/// Y = A @ B of @p type over the arguments @p prefix + "a", "b", "y", in a block of @p parent.
MatMulNode& add_product(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Sequence& parent,
    PrimitiveType type,
    const std::string& prefix = ""
) {
    types::Pointer pointer{types::Scalar(type)};
    for (auto name : {"a", "b", "y"}) {
        builder.add_container(prefix + name, pointer, true);
    }
    auto& block = builder.add_block(parent);
    auto& matmul = static_cast<MatMulNode&>(builder.add_library_node<MatMulNode>(
        block,
        DebugInfo(),
        math::tensor::TensorLayout({symbolic::integer(M), symbolic::integer(K)}),
        math::tensor::TensorLayout({symbolic::integer(K), symbolic::integer(N)})
    ));
    for (auto [name, connector] : {std::pair{"a", "A"}, {"b", "B"}, {"y", "Y"}}) {
        builder
            .add_computational_memlet(block, builder.add_access(block, prefix + name), matmul, connector, {}, pointer);
    }
    return matmul;
}

/// The CMath nodes computing with exponents, which direct rescaling avoids.
size_t exponent_operations(StructuredSDFG& sdfg) {
    size_t count = 0;
    visitor::for_each_block(
        sdfg.root(),
        [&](structured_control_flow::Block& block) {
            for (auto* node : block.dataflow().library_nodes()) {
                if (auto* cmath = dynamic_cast<math::cmath::CMathNode*>(node)) {
                    using math::cmath::CMathFunction;
                    auto function = cmath->function();
                    count += function == CMathFunction::floor || function == CMathFunction::ceil ||
                             function == CMathFunction::trunc || function == CMathFunction::exp2 ||
                             function == CMathFunction::log2 || function == CMathFunction::ldexp ||
                             function == CMathFunction::frexp || function == CMathFunction::scalbn;
                }
            }
        },
        true
    );
    return count;
}

bool holds_double(StructuredSDFG& sdfg) {
    analysis::AnalysisManager analysis_manager(sdfg);
    auto& type_analysis = analysis_manager.get<analysis::TypeAnalysis>();
    for (auto& name : sdfg.containers()) {
        if (type_analysis.declaration(name).primitive_type() == PrimitiveType::Double) {
            return true;
        }
    }
    return false;
}

/// Runs lower_precision for the artificial target @p name with @p spec, or the target's default if empty.
bool lower_for(builder::StructuredSDFGBuilder& builder, const std::string& name, const std::string& spec = "") {
    auto context = plugins::Context::global_context();
    PrecisionTestTargets::register_in(context);
    auto* target = context.get_target_handler(name);
    docc::target::TargetOptions options{.target = name, .category = "", .remote_tuning = false};
    options.contraction_precision = fp_math::resolve_contraction_precision(target, spec);
    analysis::AnalysisManager analysis_manager(builder.subject());
    return fp_math::lower_precision(builder, analysis_manager, options, target, true);
}

} // namespace

TEST(PrecisionCheckTest, FindsFloatContractionsUnlessNative) {
    builder::StructuredSDFGBuilder builder("check_contractions", FunctionType_CPU);
    add_product(builder, builder.subject().root(), PrimitiveType::Float);
    docc::target::TargetPrecision target;
    auto& sdfg = builder.subject();
    analysis::AnalysisManager analysis_manager(sdfg);
    EXPECT_TRUE(
        fp_math::check_precision(sdfg, analysis_manager, target, fp_math::ContractionPrecision::parse("native")).empty()
    );
    EXPECT_EQ(
        fp_math::check_precision(sdfg, analysis_manager, target, fp_math::ContractionPrecision::parse("ozaki")).size(),
        1
    );
}

TEST(PrecisionCheckTest, FindsTypesTheTargetDoesNotStore) {
    builder::StructuredSDFGBuilder builder("check_types", FunctionType_CPU);
    add_product(builder, builder.subject().root(), PrimitiveType::Half);
    auto& sdfg = builder.subject();
    analysis::AnalysisManager analysis_manager(sdfg);
    auto native = fp_math::ContractionPrecision::parse("native");
    docc::target::TargetPrecision cpu;
    EXPECT_TRUE(fp_math::check_precision(sdfg, analysis_manager, cpu, native).empty());
    // Containers, memlets and the matmul's own types.
    auto low = PrecisionTestTargets::precision(PrecisionTestTargets::LOW_PRECISION);
    EXPECT_GE(fp_math::check_precision(sdfg, analysis_manager, low, native).size(), 5);

    builder::StructuredSDFGBuilder fp8("check_fp8", FunctionType_CPU);
    add_product(fp8, fp8.subject().root(), PrimitiveType::Float8E4M3);
    analysis::AnalysisManager fp8_analysis_manager(fp8.subject());
    EXPECT_FALSE(fp_math::check_precision(fp8.subject(), fp8_analysis_manager, cpu, native).empty());
}

TEST(PrecisionCheckTest, LooksIntoWhileLoops) {
    builder::StructuredSDFGBuilder builder("check_while", FunctionType_CPU);
    auto& loop = builder.add_while(builder.subject().root());
    add_product(builder, loop.root(), PrimitiveType::Double);
    docc::target::TargetPrecision target;
    analysis::AnalysisManager analysis_manager(builder.subject());
    EXPECT_EQ(
        fp_math::
            check_precision(builder.subject(), analysis_manager, target, fp_math::ContractionPrecision::parse("ozaki1"))
                .size(),
        1
    );
}

/// Base cases: one contraction of each element type, lowered for each artificial target with its default precision.
class LowerPrecisionTest : public ::testing::TestWithParam<std::tuple<PrimitiveType, std::string>> {};

TEST_P(LowerPrecisionTest, ComputesInTheTargetsPrecision) {
    auto [type, target] = GetParam();
    builder::StructuredSDFGBuilder builder("base_case", FunctionType_CPU);
    add_product(builder, builder.subject().root(), type);
    auto& sdfg = builder.subject();
    auto precision = PrecisionTestTargets::precision(target);
    bool native = precision.default_contraction == "native";

    // lower_precision asserts check_precision.
    EXPECT_EQ(lower_for(builder, target), !native || type == PrimitiveType::Float8E4M3);
    EXPECT_NO_THROW(sdfg.validate());
    auto products = matmuls(sdfg.root());
    if (native) {
        ASSERT_EQ(products.size(), 1);
        bool widened = type == PrimitiveType::Float8E4M3;
        EXPECT_EQ(products.front()->input_type(), widened ? PrimitiveType::Float : type);
    } else {
        EXPECT_GT(products.size(), 0);
        EXPECT_EQ(test::int8_products(sdfg.root()), products.size());
    }
    if (precision.direct_rescaling) {
        EXPECT_EQ(exponent_operations(sdfg), 0);
        EXPECT_EQ(holds_double(sdfg), type == PrimitiveType::Double);
    }
    // A second lowering finds nothing left to do.
    EXPECT_FALSE(lower_for(builder, target));
}

INSTANTIATE_TEST_SUITE_P(
    TypesAndTargets,
    LowerPrecisionTest,
    ::testing::Combine(
        ::testing::Values(
            PrimitiveType::Double,
            PrimitiveType::Float,
            PrimitiveType::Half,
            PrimitiveType::BFloat,
            PrimitiveType::Float8E4M3
        ),
        ::testing::Values(
            std::string(PrecisionTestTargets::CPU),
            std::string(PrecisionTestTargets::INT8),
            std::string(PrecisionTestTargets::LOW_PRECISION)
        )
    ),
    [](const auto& info) {
        return types::primitive_type_to_string(std::get<0>(info.param)) + std::string("_") +
               std::string(std::get<1>(info.param)).substr(std::string("precision_test_").size());
    }
);

TEST(LowerPrecisionTest, LeavesIntegerContractions) {
    for (auto target : {PrecisionTestTargets::CPU, PrecisionTestTargets::INT8, PrecisionTestTargets::LOW_PRECISION}) {
        builder::StructuredSDFGBuilder builder("integer", FunctionType_CPU);
        auto& matmul = add_product(builder, builder.subject().root(), PrimitiveType::Int8);
        auto element = matmul.element_id();
        EXPECT_FALSE(lower_for(builder, target)) << target;
        auto products = matmuls(builder.subject().root());
        ASSERT_EQ(products.size(), 1) << target;
        EXPECT_EQ(products.front()->element_id(), element) << target;
    }
}

// Inductive steps: what holds for one contraction holds for several, of different types, and under loops.

TEST(LowerPrecisionTest, LowersEachContractionByItsOwnType) {
    // Slicing Ozaki without a target's cap slices each operand by its own type: Half by fewer slices than Double.
    auto products = [](std::vector<PrimitiveType> types, const std::string& target, const std::string& spec) {
        builder::StructuredSDFGBuilder builder("mixed", FunctionType_CPU);
        for (size_t i = 0; i < types.size(); ++i) {
            add_product(builder, builder.subject().root(), types[i], std::to_string(i));
        }
        EXPECT_TRUE(lower_for(builder, target, spec));
        return test::int8_products(builder.subject().root());
    };
    auto half = products({PrimitiveType::Half}, PrecisionTestTargets::CPU, "ozaki1");
    auto dbl = products({PrimitiveType::Double}, PrecisionTestTargets::CPU, "ozaki1");
    EXPECT_LT(half, dbl);
    EXPECT_EQ(products({PrimitiveType::Double, PrimitiveType::Half}, PrecisionTestTargets::CPU, "ozaki1"), half + dbl);
    // The low-precision target computes no finer than 13 bits: two slices for either type.
    auto low = PrecisionTestTargets::LOW_PRECISION;
    EXPECT_EQ(products({PrimitiveType::Half}, low, ""), products({PrimitiveType::Double}, low, ""));
    EXPECT_EQ(
        products({PrimitiveType::Double, PrimitiveType::Half}, low, ""), 2 * products({PrimitiveType::Half}, low, "")
    );
}

TEST(LowerPrecisionTest, LowersContractionsInLoops) {
    for (bool structured : {true, false}) {
        builder::StructuredSDFGBuilder builder("in_loop", FunctionType_CPU);
        auto& sdfg = builder.subject();
        structured_control_flow::Sequence* body = nullptr;
        if (structured) {
            builder.add_container("i", types::Scalar(PrimitiveType::Int64));
            auto i = symbolic::symbol("i");
            body = &builder
                        .add_for(
                            sdfg.root(),
                            i,
                            symbolic::Lt(i, symbolic::integer(3)),
                            symbolic::zero(),
                            symbolic::add(i, symbolic::one())
                        )
                        .root();
        } else {
            body = &builder.add_while(sdfg.root()).root();
        }
        add_product(builder, *body, PrimitiveType::Float);
        EXPECT_TRUE(lower_for(builder, PrecisionTestTargets::INT8)) << structured;
        EXPECT_GT(test::int8_products(sdfg.root()), 0) << structured;
    }
}

TEST(LowerPrecisionTest, RejectsUncoveredContractionsInWhileLoops) {
    builder::StructuredSDFGBuilder builder("dot_in_while", FunctionType_CPU);
    auto& sdfg = builder.subject();
    types::Scalar f64(PrimitiveType::Double);
    types::Pointer pointer(f64);
    builder.add_container("x", pointer, true);
    builder.add_container("z", pointer, true);
    builder.add_container("out", f64, true);
    auto& block = builder.add_block(builder.add_while(sdfg.root()).root());
    auto& dot = builder.add_library_node<math::blas::DotNode>(
        block, DebugInfo(), math::blas::ImplementationType_BLAS, math::blas::BLAS_Precision::d, symbolic::integer(K)
    );
    builder.add_computational_memlet(block, builder.add_access(block, "x"), dot, "__x", {}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "z"), dot, "__y", {}, pointer);
    builder.add_computational_memlet(block, dot, "__out", builder.add_access(block, "out"), {}, f64);
    EXPECT_THROW(lower_for(builder, PrecisionTestTargets::INT8), std::runtime_error);
}

TEST(OzakiContractionTest, AccumulatingMatMulAddsToY) {
    builder::StructuredSDFGBuilder builder("ozaki_accumulate", FunctionType_CPU);
    auto& matmul =
        add_matmul(builder, PrimitiveType::Double, symbolic::integer(M), symbolic::integer(N), symbolic::integer(K));
    matmul.set_accumulate(symbolic::__true__());
    applying<fp_math::OzakiContraction>(fp_math::OzakiVariant::Slicing, 0)(matmul, builder);
    auto function = reinterpret_cast<void (*)(double*, double*, double*)>(test::compile_and_load(builder));

    std::vector<double> a, b, y(M * N);
    fill(a, b);
    for (size_t i = 0; i < y.size(); ++i) {
        y[i] = 0.25 * static_cast<double>(i);
    }
    auto start = y;
    function(a.data(), b.data(), y.data());
    // Relative to the magnitudes summed, as the start of Y is one of them.
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            long double exact = start[i * N + j], magnitude = std::abs(start[i * N + j]);
            for (int64_t k = 0; k < K; ++k) {
                exact += static_cast<long double>(a[i * K + k]) * b[k * N + j];
                magnitude += std::abs(static_cast<long double>(a[i * K + k]) * b[k * N + j]);
            }
            EXPECT_LE(std::abs(y[i * N + j] - exact), 5e-16 * magnitude) << i << ", " << j;
        }
    }
}
