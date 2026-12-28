#pragma once

#include "sdfg/data_flow/library_node.h"
#include "sdfg/types/type.h"

#include "sdfg/codegen/dispatchers/block_dispatcher.h"
#include "sdfg/serializer/json_serializer.h"
#include "sdfg/symbolic/symbolic.h"

namespace sdfg {
namespace math {
namespace cmath {

inline data_flow::LibraryNodeCode LibraryNodeType_CMath("CMath");
inline data_flow::LibraryNodeCode LibraryNodeType_CMath_Deprecated("Intrinsic");

/**
 * @enum CMathFunction
 * @brief Enumeration of C math library functions
 */
enum class CMathFunction {
    // Trigonometric functions
    sin,
    cos,
    tan,
    asin,
    acos,
    atan,
    atan2,

    // Hyperbolic functions
    sinh,
    cosh,
    tanh,
    asinh,
    acosh,
    atanh,

    // Exponential and logarithmic functions
    exp,
    exp2,
    exp10,
    expm1,
    log,
    log10,
    log2,
    log1p,

    // Power functions
    pow,
    sqrt,
    cbrt,
    hypot,

    // Error and gamma functions
    erf,
    erfc,
    tgamma,
    lgamma,

    // Rounding and remainder functions
    fabs,
    ceil,
    floor,
    trunc,
    round,
    lround,
    llround,
    roundeven,
    nearbyint,
    rint,
    lrint,
    llrint,
    fmod,
    remainder,

    // Floating-point manipulation functions
    frexp,
    ldexp,
    modf,
    scalbn,
    scalbln,
    ilogb,
    logb,
    nextafter,
    nexttoward,
    copysign,

    // Minimum, maximum, difference functions
    fmax,
    fmin,
    fdim,

    // Other functions
    fma
};

/**
 * @brief Get arity of CMathFunction enum
 * @param func The CMathFunction enum value
 * @return The number of value inputs `_in1`..`_inN`; pointer arguments of C (frexp, modf) are outputs instead
 */
constexpr size_t cmath_function_to_arity(CMathFunction func) {
    switch (func) {
        case CMathFunction::sin:
            return 1;
        case CMathFunction::cos:
            return 1;
        case CMathFunction::tan:
            return 1;
        case CMathFunction::asin:
            return 1;
        case CMathFunction::acos:
            return 1;
        case CMathFunction::atan:
            return 1;
        case CMathFunction::atan2:
            return 2;
        case CMathFunction::sinh:
            return 1;
        case CMathFunction::cosh:
            return 1;
        case CMathFunction::tanh:
            return 1;
        case CMathFunction::asinh:
            return 1;
        case CMathFunction::acosh:
            return 1;
        case CMathFunction::atanh:
            return 1;
        case CMathFunction::exp:
            return 1;
        case CMathFunction::exp2:
            return 1;
        case CMathFunction::exp10:
            return 1;
        case CMathFunction::expm1:
            return 1;
        case CMathFunction::log:
            return 1;
        case CMathFunction::log10:
            return 1;
        case CMathFunction::log2:
            return 1;
        case CMathFunction::log1p:
            return 1;
        case CMathFunction::pow:
            return 2;
        case CMathFunction::sqrt:
            return 1;
        case CMathFunction::cbrt:
            return 1;
        case CMathFunction::hypot:
            return 2;
        case CMathFunction::erf:
            return 1;
        case CMathFunction::erfc:
            return 1;
        case CMathFunction::tgamma:
            return 1;
        case CMathFunction::lgamma:
            return 1;
        case CMathFunction::fabs:
            return 1;
        case CMathFunction::ceil:
            return 1;
        case CMathFunction::floor:
            return 1;
        case CMathFunction::trunc:
            return 1;
        case CMathFunction::round:
            return 1;
        case CMathFunction::lround:
            return 1;
        case CMathFunction::llround:
            return 1;
        case CMathFunction::roundeven:
            return 1;
        case CMathFunction::nearbyint:
            return 1;
        case CMathFunction::rint:
            return 1;
        case CMathFunction::lrint:
            return 1;
        case CMathFunction::llrint:
            return 1;
        case CMathFunction::fmod:
            return 2;
        case CMathFunction::remainder:
            return 2;
        case CMathFunction::frexp:
            return 1;
        case CMathFunction::ldexp:
            return 2;
        case CMathFunction::modf:
            return 1;
        case CMathFunction::scalbn:
            return 2;
        case CMathFunction::scalbln:
            return 2;
        case CMathFunction::ilogb:
            return 1;
        case CMathFunction::logb:
            return 1;
        case CMathFunction::nextafter:
            return 2;
        case CMathFunction::nexttoward:
            return 2;
        case CMathFunction::copysign:
            return 2;
        case CMathFunction::fmax:
            return 2;
        case CMathFunction::fmin:
            return 2;
        case CMathFunction::fdim:
            return 2;
        case CMathFunction::fma:
            return 3;
    }
}

/**
 * @brief Connector of the second result, which C stores through a pointer argument
 * @return "_exp" for frexp's exponent, "_ipart" for modf's integral part, nullptr for all other functions
 */
constexpr const char* cmath_function_second_output(CMathFunction func) {
    switch (func) {
        case CMathFunction::frexp:
            return "_exp";
        case CMathFunction::modf:
            return "_ipart";
        default:
            return nullptr;
    }
}

/// Whether input @p idx is an integer operand: the exponent of ldexp, scalbn and scalbln.
constexpr bool cmath_function_input_is_integer(CMathFunction func, size_t idx) {
    return idx == 1 &&
           (func == CMathFunction::ldexp || func == CMathFunction::scalbn || func == CMathFunction::scalbln);
}

/// Whether output @p idx is an integer: the result of lrint, llrint, lround and llround, frexp's exponent.
constexpr bool cmath_function_output_is_integer(CMathFunction func, size_t idx) {
    if (idx == 0) {
        return func == CMathFunction::lrint || func == CMathFunction::llrint || func == CMathFunction::lround ||
               func == CMathFunction::llround;
    }
    return idx == 1 && func == CMathFunction::frexp;
}

/**
 * @brief Approximate flop-equivalent cost of a libm call.
 *
 * Elementwise math lowers to a single library call whose polynomial implementation retires
 * several floating-point instructions; FLOPAnalysis weights the node with this instead of
 * counting it as one flop. Values are coarse tiers, not exact per-libm counts. The switch is
 * exhaustive (no default), so adding a CMathFunction without a cost here fails to compile.
 */
constexpr uint64_t cmath_function_to_flop(CMathFunction func) {
    switch (func) {
        // Rounding, sign, classification, manipulation, min/max, remainder, sqrt: one fp op.
        case CMathFunction::fabs:
        case CMathFunction::ceil:
        case CMathFunction::floor:
        case CMathFunction::trunc:
        case CMathFunction::round:
        case CMathFunction::lround:
        case CMathFunction::llround:
        case CMathFunction::roundeven:
        case CMathFunction::nearbyint:
        case CMathFunction::rint:
        case CMathFunction::lrint:
        case CMathFunction::llrint:
        case CMathFunction::fmod:
        case CMathFunction::remainder:
        case CMathFunction::frexp:
        case CMathFunction::ldexp:
        case CMathFunction::modf:
        case CMathFunction::scalbn:
        case CMathFunction::scalbln:
        case CMathFunction::ilogb:
        case CMathFunction::logb:
        case CMathFunction::nextafter:
        case CMathFunction::nexttoward:
        case CMathFunction::copysign:
        case CMathFunction::fmax:
        case CMathFunction::fmin:
        case CMathFunction::fdim:
        case CMathFunction::sqrt:
            return 1;
        // Fused multiply-add.
        case CMathFunction::fma:
            return 2;
        // Exponential / logarithmic / root: a short polynomial evaluation.
        case CMathFunction::exp:
        case CMathFunction::exp2:
        case CMathFunction::exp10:
        case CMathFunction::expm1:
        case CMathFunction::log:
        case CMathFunction::log10:
        case CMathFunction::log2:
        case CMathFunction::log1p:
        case CMathFunction::cbrt:
        case CMathFunction::hypot:
            return 10;
        // Trig / hyperbolic / inverse, power, error and gamma: range reduction plus a longer
        // polynomial.
        case CMathFunction::sin:
        case CMathFunction::cos:
        case CMathFunction::tan:
        case CMathFunction::asin:
        case CMathFunction::acos:
        case CMathFunction::atan:
        case CMathFunction::atan2:
        case CMathFunction::sinh:
        case CMathFunction::cosh:
        case CMathFunction::tanh:
        case CMathFunction::asinh:
        case CMathFunction::acosh:
        case CMathFunction::atanh:
        case CMathFunction::pow:
        case CMathFunction::erf:
        case CMathFunction::erfc:
        case CMathFunction::tgamma:
        case CMathFunction::lgamma:
            return 20;
    }
}

/**
 * @brief Convert CMathFunction enum to function name stem (without type suffix)
 * @param func The CMathFunction enum value
 * @return The function name stem as a string
 */
constexpr const char* cmath_function_to_stem(CMathFunction func) {
    switch (func) {
        case CMathFunction::sin:
            return "sin";
        case CMathFunction::cos:
            return "cos";
        case CMathFunction::tan:
            return "tan";
        case CMathFunction::asin:
            return "asin";
        case CMathFunction::acos:
            return "acos";
        case CMathFunction::atan:
            return "atan";
        case CMathFunction::atan2:
            return "atan2";
        case CMathFunction::sinh:
            return "sinh";
        case CMathFunction::cosh:
            return "cosh";
        case CMathFunction::tanh:
            return "tanh";
        case CMathFunction::asinh:
            return "asinh";
        case CMathFunction::acosh:
            return "acosh";
        case CMathFunction::atanh:
            return "atanh";
        case CMathFunction::exp:
            return "exp";
        case CMathFunction::exp2:
            return "exp2";
        case CMathFunction::exp10:
            return "exp10";
        case CMathFunction::expm1:
            return "expm1";
        case CMathFunction::log:
            return "log";
        case CMathFunction::log10:
            return "log10";
        case CMathFunction::log2:
            return "log2";
        case CMathFunction::log1p:
            return "log1p";
        case CMathFunction::pow:
            return "pow";
        case CMathFunction::sqrt:
            return "sqrt";
        case CMathFunction::cbrt:
            return "cbrt";
        case CMathFunction::hypot:
            return "hypot";
        case CMathFunction::erf:
            return "erf";
        case CMathFunction::erfc:
            return "erfc";
        case CMathFunction::tgamma:
            return "tgamma";
        case CMathFunction::lgamma:
            return "lgamma";
        case CMathFunction::fabs:
            return "fabs";
        case CMathFunction::ceil:
            return "ceil";
        case CMathFunction::floor:
            return "floor";
        case CMathFunction::trunc:
            return "trunc";
        case CMathFunction::round:
            return "round";
        case CMathFunction::lround:
            return "lround";
        case CMathFunction::llround:
            return "llround";
        case CMathFunction::roundeven:
            return "roundeven";
        case CMathFunction::nearbyint:
            return "nearbyint";
        case CMathFunction::rint:
            return "rint";
        case CMathFunction::lrint:
            return "lrint";
        case CMathFunction::llrint:
            return "llrint";
        case CMathFunction::fmod:
            return "fmod";
        case CMathFunction::remainder:
            return "remainder";
        case CMathFunction::frexp:
            return "frexp";
        case CMathFunction::ldexp:
            return "ldexp";
        case CMathFunction::modf:
            return "modf";
        case CMathFunction::scalbn:
            return "scalbn";
        case CMathFunction::scalbln:
            return "scalbln";
        case CMathFunction::ilogb:
            return "ilogb";
        case CMathFunction::logb:
            return "logb";
        case CMathFunction::nextafter:
            return "nextafter";
        case CMathFunction::nexttoward:
            return "nexttoward";
        case CMathFunction::copysign:
            return "copysign";
        case CMathFunction::fmax:
            return "fmax";
        case CMathFunction::fmin:
            return "fmin";
        case CMathFunction::fdim:
            return "fdim";
        case CMathFunction::fma:
            return "fma";
    }
}

CMathFunction string_to_cmath_function(const std::string& name);

/**
 * @brief Get the correct C math intrinsic name for a given function and primitive type
 *
 * Returns the appropriate intrinsic function name based on the primitive type:
 * - Float: adds 'f' suffix (e.g., "fmax" -> "fmaxf")
 * - Double: uses base name (e.g., "fmax" -> "fmax")
 * - Long Double/X86_FP80: adds 'l' suffix (e.g., "fmax" -> "fmaxl")
 *
 * @param func The CMathFunction enum value
 * @param prim_type The primitive type to generate the intrinsic for
 * @return The correct intrinsic function name
 */
inline std::string get_cmath_intrinsic_name(CMathFunction func, types::PrimitiveType prim_type) {
    std::string base_name = cmath_function_to_stem(func);

    switch (prim_type) {
        case types::PrimitiveType::Float:
            return base_name + "f";
        case types::PrimitiveType::Double:
            return base_name;
        case types::PrimitiveType::X86_FP80:
        case types::PrimitiveType::FP128:
        case types::PrimitiveType::PPC_FP128:
            return base_name + "l";
        case types::PrimitiveType::Half:
        case types::PrimitiveType::BFloat:
        case types::PrimitiveType::Float8E4M3:
        case types::PrimitiveType::Float8E5M2:
            // Half and BFloat are typically promoted to float for C math operations
            // as there are no standard Half/BFloat intrinsics in C math library
            return base_name + "f";
        default:
            throw InvalidSDFGException("Unsupported primitive type for C math intrinsic name generation.");
    }
}

/**
 * @brief Fast, approximate CUDA/HIP device intrinsic with the same input domain, if one exists
 * @return The intrinsic name (e.g. "__expf"), or an empty string if there is none for this type
 */
inline std::string get_cmath_approximate_intrinsic_name(CMathFunction func, types::PrimitiveType prim_type) {
    if (prim_type != types::PrimitiveType::Float) {
        return "";
    }
    // __powf uses log2(x), losing valid negative-base integer powers.
    switch (func) {
        case CMathFunction::exp:
        case CMathFunction::exp10:
        case CMathFunction::log:
        case CMathFunction::log2:
        case CMathFunction::log10:
        case CMathFunction::sin:
        case CMathFunction::cos:
        case CMathFunction::tan:
            return std::string("__") + cmath_function_to_stem(func) + "f";
        default:
            return "";
    }
}

class CMathNode : public data_flow::LibraryNode {
private:
    CMathFunction function_;
    types::PrimitiveType primitive_type_;
    // Permits a faster, less accurate device intrinsic (e.g. __expf) where the target has one.
    bool approximate_ = false;

public:
    CMathNode(
        size_t element_id,
        const DebugInfo& debug_info,
        const graph::Vertex vertex,
        data_flow::DataFlowGraph& parent,
        CMathFunction function,
        types::PrimitiveType primitive_type,
        bool approximate = false
    );

    CMathFunction function() const;
    types::PrimitiveType primitive_type() const;
    void set_primitive_type(types::PrimitiveType primitive_type);
    std::string name() const;

    bool approximate() const;
    void approximate(bool approximate);

    void validate(const Function& function) const override;

    symbolic::SymbolSet symbols() const override;

    // Elementwise math reads scalar values from its inputs and never captures a pointer.
    data_flow::PointerAccessType pointer_access_type(int input_idx) const override;

    void replace(const symbolic::Expression old_expression, const symbolic::Expression new_expression) override;

    void replace(const symbolic::ExpressionMapping& replacements) override;

    std::unique_ptr<data_flow::DataFlowNode>
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const override;

    virtual symbolic::Expression flop() const override;

    std::string toStr() const override;
};

class CMathNodeSerializer : public serializer::LibraryNodeSerializer {
public:
    nlohmann::json serialize(const data_flow::LibraryNode& library_node) override;

    data_flow::LibraryNode& deserialize(
        const nlohmann::json& j, builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& parent
    ) override;
};

class CMathNodeDispatcher : public codegen::LibraryNodeDispatcher {
public:
    CMathNodeDispatcher(
        codegen::LanguageExtension& language_extension,
        const Function& function,
        analysis::AnalysisManager& analysis_manager,
        const data_flow::DataFlowGraph& data_flow_graph,
        const CMathNode& node
    );

    void dispatch_code(
        codegen::PrettyPrinter& stream,
        codegen::PrettyPrinter& globals_stream,
        codegen::CodeSnippetFactory& library_snippet_factory
    ) override;
};

} // namespace cmath
} // namespace math
} // namespace sdfg
