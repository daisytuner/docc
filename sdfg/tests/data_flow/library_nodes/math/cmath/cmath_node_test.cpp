#include "gtest/gtest.h"

#include <functional>
#include <tuple>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/codegen/code_snippet_factory.h"
#include "sdfg/codegen/language_extensions/c_language_extension.h"
#include "sdfg/codegen/utils.h"
#include "sdfg/data_flow/library_nodes/math/cmath/cmath_node.h"
#include "sdfg/serializer/json_serializer.h"
#include "sdfg/structured_control_flow/block.h"

using namespace sdfg;

// Connects every connector of a cmath node to its own scalar container, typed as the C signature expects:
// integer exponents and integer results are Int32, everything else uses the node's primitive type.
math::cmath::CMathNode& build_cmath_node(
    builder::StructuredSDFGBuilder& builder, math::cmath::CMathFunction function, types::PrimitiveType primitive_type
) {
    auto& block = builder.add_block(builder.subject().root());
    auto& node =
        static_cast<math::cmath::CMathNode&>(builder.add_library_node<
                                             math::cmath::CMathNode>(block, DebugInfo(), function, primitive_type));

    for (size_t i = 0; i < node.inputs().size(); i++) {
        types::Scalar
            desc(math::cmath::cmath_function_input_is_integer(function, i) ? types::PrimitiveType::Int32 : primitive_type);
        auto name = "I_" + std::to_string(i + 1);
        builder.add_container(name, desc);
        builder.add_computational_memlet(block, builder.add_access(block, name), node, node.inputs().at(i), {}, desc);
    }
    for (size_t i = 0; i < node.outputs().size(); i++) {
        types::Scalar desc(
            math::cmath::cmath_function_output_is_integer(function, i) ? types::PrimitiveType::Int32 : primitive_type
        );
        auto name = "O_" + std::to_string(i);
        builder.add_container(name, desc);
        builder.add_computational_memlet(block, node, node.outputs().at(i), builder.add_access(block, name), {}, desc);
    }
    return node;
}

void TestCMathNodePositive(math::cmath::CMathFunction function, types::PrimitiveType primitive_type) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& node = build_cmath_node(builder, function, primitive_type);
    EXPECT_NO_THROW(node.validate(builder.subject()));
}

void TestCMathNodeNegative(math::cmath::CMathFunction function, types::PrimitiveType primitive_type) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& node = build_cmath_node(builder, function, primitive_type);
    EXPECT_THROW(node.validate(builder.subject()), InvalidSDFGException);
}

#define REGISTER_POSITIVE_TEST(Function, PType)                                                   \
    TEST(CMathNodeTest, Function##_##PType) {                                                     \
        TestCMathNodePositive(math::cmath::CMathFunction::Function, types::PrimitiveType::PType); \
    }

#define REGISTER_NEGATIVE_TEST(Function, PType)                                                   \
    TEST(CMathNodeTest, Function##_##PType##_Negative) {                                          \
        TestCMathNodeNegative(math::cmath::CMathFunction::Function, types::PrimitiveType::PType); \
    }

// Positive Tests
REGISTER_POSITIVE_TEST(acos, Float)
REGISTER_POSITIVE_TEST(sin, Float)
REGISTER_POSITIVE_TEST(cos, Float)
REGISTER_POSITIVE_TEST(tan, Float)
REGISTER_POSITIVE_TEST(asin, Float)
REGISTER_POSITIVE_TEST(atan, Float)
REGISTER_POSITIVE_TEST(atan2, Float)
REGISTER_POSITIVE_TEST(sinh, Float)
REGISTER_POSITIVE_TEST(cosh, Float)
REGISTER_POSITIVE_TEST(tanh, Float)
REGISTER_POSITIVE_TEST(asinh, Float)
REGISTER_POSITIVE_TEST(acosh, Float)
REGISTER_POSITIVE_TEST(atanh, Float)
REGISTER_POSITIVE_TEST(exp, Float)
REGISTER_POSITIVE_TEST(exp2, Float)
REGISTER_POSITIVE_TEST(exp10, Float)
REGISTER_POSITIVE_TEST(expm1, Float)
REGISTER_POSITIVE_TEST(log, Float)
REGISTER_POSITIVE_TEST(log10, Float)
REGISTER_POSITIVE_TEST(log2, Float)
REGISTER_POSITIVE_TEST(log1p, Float)
REGISTER_POSITIVE_TEST(pow, Float)
REGISTER_POSITIVE_TEST(sqrt, Float)
REGISTER_POSITIVE_TEST(cbrt, Float)
REGISTER_POSITIVE_TEST(hypot, Float)
REGISTER_POSITIVE_TEST(erf, Float)
REGISTER_POSITIVE_TEST(erfc, Float)
REGISTER_POSITIVE_TEST(tgamma, Float)
REGISTER_POSITIVE_TEST(lgamma, Float)
REGISTER_POSITIVE_TEST(fabs, Float)
REGISTER_POSITIVE_TEST(ceil, Float)
REGISTER_POSITIVE_TEST(floor, Float)
REGISTER_POSITIVE_TEST(trunc, Float)
REGISTER_POSITIVE_TEST(round, Float)
REGISTER_POSITIVE_TEST(lround, Float)
REGISTER_POSITIVE_TEST(llround, Float)
REGISTER_POSITIVE_TEST(nearbyint, Float)
REGISTER_POSITIVE_TEST(rint, Float)
REGISTER_POSITIVE_TEST(lrint, Float)
REGISTER_POSITIVE_TEST(llrint, Float)
REGISTER_POSITIVE_TEST(fmod, Float)
REGISTER_POSITIVE_TEST(remainder, Float)
REGISTER_POSITIVE_TEST(frexp, Float)
REGISTER_POSITIVE_TEST(ldexp, Float)
REGISTER_POSITIVE_TEST(modf, Float)
REGISTER_POSITIVE_TEST(scalbn, Float)
REGISTER_POSITIVE_TEST(scalbln, Float)
REGISTER_POSITIVE_TEST(ilogb, Float)
REGISTER_POSITIVE_TEST(logb, Float)
REGISTER_POSITIVE_TEST(nextafter, Float)
REGISTER_POSITIVE_TEST(nexttoward, Float)
REGISTER_POSITIVE_TEST(copysign, Float)
REGISTER_POSITIVE_TEST(fmax, Float)
REGISTER_POSITIVE_TEST(fmin, Float)
REGISTER_POSITIVE_TEST(fdim, Float)

REGISTER_POSITIVE_TEST(acos, Double)
REGISTER_POSITIVE_TEST(frexp, Double)
REGISTER_POSITIVE_TEST(modf, Double)
REGISTER_POSITIVE_TEST(ldexp, Double)
REGISTER_NEGATIVE_TEST(acos, Int32)

// frexp and modf return a second result through a pointer, exposed as a second output connector.
TEST(CMathNodeTest, SecondOutputConnectors) {
    using math::cmath::CMathFunction;
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& block = builder.add_block(builder.subject().root());
    auto& frexp = builder.add_library_node<
        math::cmath::CMathNode>(block, DebugInfo(), CMathFunction::frexp, types::PrimitiveType::Float);
    EXPECT_EQ(frexp.inputs(), (std::vector<std::string>{"_in1"}));
    EXPECT_EQ(frexp.outputs(), (std::vector<std::string>{"_out", "_exp"}));
    auto& modf = builder.add_library_node<
        math::cmath::CMathNode>(block, DebugInfo(), CMathFunction::modf, types::PrimitiveType::Float);
    EXPECT_EQ(modf.inputs(), (std::vector<std::string>{"_in1"}));
    EXPECT_EQ(modf.outputs(), (std::vector<std::string>{"_out", "_ipart"}));
    for (auto function : {CMathFunction::ldexp, CMathFunction::scalbn, CMathFunction::scalbln}) {
        auto& node =
            builder.add_library_node<math::cmath::CMathNode>(block, DebugInfo(), function, types::PrimitiveType::Float);
        EXPECT_EQ(node.inputs(), (std::vector<std::string>{"_in1", "_in2"}));
        EXPECT_EQ(node.outputs(), (std::vector<std::string>{"_out"}));
    }
}

// The exponent of ldexp, scalbn and scalbln is an int (long for scalbln): a floating-point one is rejected.
TEST(CMathNodeTest, ExponentInputMustBeInteger) {
    using math::cmath::CMathFunction;
    for (auto function : {CMathFunction::ldexp, CMathFunction::scalbn, CMathFunction::scalbln}) {
        builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
        types::Scalar desc(types::PrimitiveType::Float);
        builder.add_container("x", desc);
        builder.add_container("e", desc);
        builder.add_container("y", desc);
        auto& block = builder.add_block(builder.subject().root());
        auto& node =
            builder.add_library_node<math::cmath::CMathNode>(block, DebugInfo(), function, types::PrimitiveType::Float);
        builder.add_computational_memlet(block, builder.add_access(block, "x"), node, "_in1", {}, desc);
        builder.add_computational_memlet(block, builder.add_access(block, "e"), node, "_in2", {}, desc);
        builder.add_computational_memlet(block, node, "_out", builder.add_access(block, "y"), {}, desc);
        EXPECT_THROW(node.validate(builder.subject()), InvalidSDFGException);
    }
}

// frexp's exponent is an int: writing it into a floating-point container is rejected.
TEST(CMathNodeTest, FrexpExponentOutputMustBeInteger) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    types::Scalar desc(types::PrimitiveType::Float);
    builder.add_container("x", desc);
    builder.add_container("m", desc);
    builder.add_container("e", desc);
    auto& block = builder.add_block(builder.subject().root());
    auto& node = builder.add_library_node<
        math::cmath::CMathNode>(block, DebugInfo(), math::cmath::CMathFunction::frexp, types::PrimitiveType::Float);
    builder.add_computational_memlet(block, builder.add_access(block, "x"), node, "_in1", {}, desc);
    builder.add_computational_memlet(block, node, "_out", builder.add_access(block, "m"), {}, desc);
    builder.add_computational_memlet(block, node, "_exp", builder.add_access(block, "e"), {}, desc);
    EXPECT_THROW(node.validate(builder.subject()), InvalidSDFGException);
}

// Both results of frexp must be connected.
TEST(CMathNodeTest, FrexpRequiresBothOutputs) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    types::Scalar desc(types::PrimitiveType::Float);
    builder.add_container("x", desc);
    builder.add_container("m", desc);
    auto& block = builder.add_block(builder.subject().root());
    auto& node = builder.add_library_node<
        math::cmath::CMathNode>(block, DebugInfo(), math::cmath::CMathFunction::frexp, types::PrimitiveType::Float);
    builder.add_computational_memlet(block, builder.add_access(block, "x"), node, "_in1", {}, desc);
    builder.add_computational_memlet(block, node, "_out", builder.add_access(block, "m"), {}, desc);
    EXPECT_THROW(node.validate(builder.subject()), InvalidSDFGException);
}

// Every cmath input is a read-only value read that never captures the pointer,
// so transforms (e.g. LocalStorage) can localize a container a cmath reads.
TEST(CMathNodeTest, PointerAccessType_ReadOnlyNoCapture) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& block = builder.add_block(builder.subject().root());
    auto& node = static_cast<math::cmath::CMathNode&>(builder.add_library_node<math::cmath::CMathNode>(
        block, DebugInfo(), math::cmath::CMathFunction::fmax, types::PrimitiveType::Float
    ));

    const int arity = static_cast<int>(math::cmath::cmath_function_to_arity(math::cmath::CMathFunction::fmax));
    ASSERT_EQ(arity, 2);
    types::Scalar desc(types::PrimitiveType::Float);
    for (int i = 1; i <= arity; i++) {
        builder.add_container("I_" + std::to_string(i), desc);
        auto& in_node = builder.add_access(block, "I_" + std::to_string(i));
        builder.add_computational_memlet(block, in_node, node, "_in" + std::to_string(i), {}, desc);
    }
    for (int i = 0; i < arity; i++) {
        auto access = node.pointer_access_type(i);
        ASSERT_NE(access, nullptr);
        EXPECT_TRUE(access->no_capture());
        EXPECT_TRUE(access->may_contain_reads());
        EXPECT_FALSE(access->may_contain_writes());
        // Each input is a single scalar value: the 4 bytes of a float.
        auto read = access->access_read_pattern();
        ASSERT_NE(read, nullptr);
        auto* convex = dynamic_cast<data_flow::ConvexAccessPattern*>(read.get());
        ASSERT_NE(convex, nullptr);
        EXPECT_TRUE(symbolic::eq(convex->size(), symbolic::integer(4)));
        EXPECT_TRUE(read->every_element_accessed());
    }
    // Out-of-range indices fall back to the base (no metadata).
    EXPECT_EQ(node.pointer_access_type(arity), nullptr);
}

// Per-category flop-equivalent weights for the libm lookup.
TEST(CMathNodeTest, FlopEquivalents) {
    using math::cmath::cmath_function_to_flop;
    using math::cmath::CMathFunction;

    // Rounding / sign / manipulation / min-max / remainder / sqrt: one fp op.
    EXPECT_EQ(cmath_function_to_flop(CMathFunction::fabs), 1u);
    EXPECT_EQ(cmath_function_to_flop(CMathFunction::floor), 1u);
    EXPECT_EQ(cmath_function_to_flop(CMathFunction::fmax), 1u);
    EXPECT_EQ(cmath_function_to_flop(CMathFunction::copysign), 1u);
    EXPECT_EQ(cmath_function_to_flop(CMathFunction::sqrt), 1u);
    // Fused multiply-add.
    EXPECT_EQ(cmath_function_to_flop(CMathFunction::fma), 2u);
    // Exponential / logarithmic / root.
    EXPECT_EQ(cmath_function_to_flop(CMathFunction::exp), 10u);
    EXPECT_EQ(cmath_function_to_flop(CMathFunction::log), 10u);
    EXPECT_EQ(cmath_function_to_flop(CMathFunction::cbrt), 10u);
    EXPECT_EQ(cmath_function_to_flop(CMathFunction::hypot), 10u);
    // Trig / hyperbolic / power / error / gamma.
    EXPECT_EQ(cmath_function_to_flop(CMathFunction::sin), 20u);
    EXPECT_EQ(cmath_function_to_flop(CMathFunction::tanh), 20u);
    EXPECT_EQ(cmath_function_to_flop(CMathFunction::pow), 20u);
    EXPECT_EQ(cmath_function_to_flop(CMathFunction::tgamma), 20u);
}

namespace {

class DeviceLanguageExtension : public codegen::CLanguageExtension {
public:
    DeviceLanguageExtension(Function& function, std::string language)
        : codegen::CLanguageExtension(function), language_(std::move(language)) {
    }

    const std::string language() const override {
        return language_;
    }

private:
    std::string language_;
};

math::cmath::CMathNode& add_unary_cmath(
    builder::StructuredSDFGBuilder& builder, math::cmath::CMathFunction function, types::PrimitiveType prim_type
) {
    types::Scalar desc(prim_type);
    builder.add_container("x", desc);
    builder.add_container("y", desc);
    auto& block = builder.add_block(builder.subject().root());
    auto& node = static_cast<math::cmath::CMathNode&>(builder.add_library_node<
                                                      math::cmath::CMathNode>(block, DebugInfo(), function, prim_type));
    builder.add_computational_memlet(block, builder.add_access(block, "x"), node, "_in1", {}, desc);
    builder.add_computational_memlet(block, node, "_out", builder.add_access(block, "y"), {}, desc);
    return node;
}

std::string dispatch_cmath(
    builder::StructuredSDFGBuilder& builder, const math::cmath::CMathNode& node, const std::string& language
) {
    DeviceLanguageExtension language_extension(builder.subject(), language);
    sdfg::analysis::AnalysisManager analysis_manager(builder.subject());
    math::cmath::CMathNodeDispatcher
        dispatcher(language_extension, builder.subject(), analysis_manager, node.get_parent(), node);
    codegen::PrettyPrinter stream;
    codegen::PrettyPrinter globals;
    codegen::CodeSnippetFactory snippets;
    dispatcher.dispatch_code(stream, globals, snippets);
    return stream.str();
}

} // namespace

TEST(CMathNodeTest, RoundEvenDispatchUsesDeviceRint) {
    for (const auto& [type, host_name, device_name] :
         {std::tuple{types::PrimitiveType::Float, "roundevenf(", "rintf("},
          std::tuple{types::PrimitiveType::Double, "roundeven(", "rint("}}) {
        builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
        auto& node = add_unary_cmath(builder, math::cmath::CMathFunction::roundeven, type);
        EXPECT_NE(dispatch_cmath(builder, node, "C").find(host_name), std::string::npos);
        for (const auto& language : {"CUDA", "ROCM"}) {
            EXPECT_NE(dispatch_cmath(builder, node, language).find(device_name), std::string::npos);
        }
    }
}

TEST(CMathNodeTest, Approximate_SerializationRoundTrip) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& node = add_unary_cmath(builder, math::cmath::CMathFunction::exp, types::PrimitiveType::Float);
    node.approximate(true);

    serializer::JSONSerializer serializer;
    auto j = serializer.serialize(builder.subject());
    auto restored = serializer.deserialize(j);

    auto& block = static_cast<structured_control_flow::Block&>(restored->root().at(0));
    auto libs = block.dataflow().library_nodes();
    ASSERT_EQ(libs.size(), 1u);
    auto* restored_node = dynamic_cast<const math::cmath::CMathNode*>(*libs.begin());
    ASSERT_NE(restored_node, nullptr);
    EXPECT_TRUE(restored_node->approximate());

    // Clones keep the flag.
    auto cloned = restored->clone();
    auto& clone_block = static_cast<structured_control_flow::Block&>(cloned->root().at(0));
    auto* clone_node = dynamic_cast<const math::cmath::CMathNode*>(*clone_block.dataflow().library_nodes().begin());
    ASSERT_NE(clone_node, nullptr);
    EXPECT_TRUE(clone_node->approximate());
}

TEST(CMathNodeTest, Approximate_DefaultsToPreciseWhenMissing) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    add_unary_cmath(builder, math::cmath::CMathFunction::exp, types::PrimitiveType::Float);

    serializer::JSONSerializer serializer;
    auto j = serializer.serialize(builder.subject());
    std::function<void(nlohmann::json&)> strip = [&](nlohmann::json& node) {
        if (node.is_object()) {
            node.erase("approximate");
            for (auto& [_, value] : node.items()) {
                strip(value);
            }
        } else if (node.is_array()) {
            for (auto& value : node) {
                strip(value);
            }
        }
    };
    strip(j);
    auto restored = serializer.deserialize(j);

    auto& block = static_cast<structured_control_flow::Block&>(restored->root().at(0));
    auto* restored_node = dynamic_cast<const math::cmath::CMathNode*>(*block.dataflow().library_nodes().begin());
    ASSERT_NE(restored_node, nullptr);
    EXPECT_FALSE(restored_node->approximate());
}

TEST(CMathNodeTest, Approximate_DispatchUsesDeviceIntrinsic) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& node = add_unary_cmath(builder, math::cmath::CMathFunction::exp, types::PrimitiveType::Float);

    // Precise by default on every target.
    EXPECT_NE(dispatch_cmath(builder, node, "ROCM").find("expf("), std::string::npos);
    EXPECT_EQ(dispatch_cmath(builder, node, "ROCM").find("__expf("), std::string::npos);

    node.approximate(true);
    EXPECT_NE(dispatch_cmath(builder, node, "ROCM").find("__expf("), std::string::npos);
    EXPECT_NE(dispatch_cmath(builder, node, "CUDA").find("__expf("), std::string::npos);
    // Host code has no fast intrinsics: stays on libm.
    EXPECT_EQ(dispatch_cmath(builder, node, "C").find("__expf("), std::string::npos);
}

TEST(CMathNodeTest, Approximate_NoIntrinsicFallsBackToPrecise) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& node = add_unary_cmath(builder, math::cmath::CMathFunction::exp, types::PrimitiveType::Double);
    node.approximate(true);
    auto code = dispatch_cmath(builder, node, "CUDA");
    EXPECT_NE(code.find("exp("), std::string::npos);
    EXPECT_EQ(code.find("__exp"), std::string::npos);
}

TEST(CMathNodeTest, Approximate_PowPreservesNegativeBaseDomain) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    types::Scalar desc(types::PrimitiveType::Float);
    builder.add_container("x", desc);
    builder.add_container("y", desc);
    auto& block = builder.add_block(builder.subject().root());
    auto& node = static_cast<math::cmath::CMathNode&>(builder.add_library_node<math::cmath::CMathNode>(
        block, DebugInfo(), math::cmath::CMathFunction::pow, types::PrimitiveType::Float, true
    ));
    builder.add_computational_memlet(block, builder.add_access(block, "x"), node, "_in1", {}, desc);
    builder.add_computational_memlet(block, builder.add_constant(block, "2.0", desc), node, "_in2", {}, desc);
    builder.add_computational_memlet(block, node, "_out", builder.add_access(block, "y"), {}, desc);

    for (const auto& language : {"CUDA", "ROCM"}) {
        auto code = dispatch_cmath(builder, node, language);
        EXPECT_NE(code.find("= powf("), std::string::npos);
        EXPECT_EQ(code.find("__powf("), std::string::npos);
    }
}

// The pointer argument of frexp/modf targets a local of the exact C parameter type, copied into the connector.
TEST(CMathNodeTest, SecondOutputDispatch) {
    using math::cmath::CMathFunction;
    for (const auto& [function, type, call, local_type, copy] :
         {std::tuple{
              CMathFunction::frexp,
              types::PrimitiveType::Float,
              "_out = frexpf(_in1, &_frexp_exp);",
              "int",
              "_exp = _frexp_exp;"
          },
          std::tuple{
              CMathFunction::frexp,
              types::PrimitiveType::Double,
              "_out = frexp(_in1, &_frexp_exp);",
              "int",
              "_exp = _frexp_exp;"
          },
          std::tuple{
              CMathFunction::modf,
              types::PrimitiveType::Float,
              "_out = modff(_in1, &_modf_ipart);",
              "float",
              "_ipart = _modf_ipart;"
          },
          std::tuple{
              CMathFunction::modf,
              types::PrimitiveType::Double,
              "_out = modf(_in1, &_modf_ipart);",
              "double",
              "_ipart = _modf_ipart;"
          }}) {
        builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
        auto& node = build_cmath_node(builder, function, type);
        auto code = dispatch_cmath(builder, node, "C");
        EXPECT_NE(code.find(call), std::string::npos) << code;
        EXPECT_NE(
            code.find(std::string(local_type) + " _" + math::cmath::cmath_function_to_stem(function)), std::string::npos
        ) << code;
        EXPECT_NE(code.find(copy), std::string::npos) << code;
    }
}

TEST(CMathNodeTest, ExponentInputDispatch) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& node = build_cmath_node(builder, math::cmath::CMathFunction::scalbn, types::PrimitiveType::Float);
    EXPECT_NO_THROW(node.validate(builder.subject()));
    auto code = dispatch_cmath(builder, node, "C");
    EXPECT_NE(code.find("_out = scalbnf(_in1, _in2);"), std::string::npos) << code;
}
