#pragma once

#include <string>
#include <vector>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/fp_math/transformations/ozaki_contraction.h"
#include "sdfg/passes/pass.h"
#include "sdfg/plugins/targets.h"

namespace sdfg {
namespace fp_math {

/**
 * @brief How contractions (MatMul and GEMM nodes) of Float and Double compute, as users select it.
 *
 * | Spec           | Computation                                                             |
 * |----------------|-------------------------------------------------------------------------|
 * | `native`       | unchanged                                                               |
 * | `int8`         | QuantizeContraction with 8 bits (lossy); `int2` ... `int7` use fewer      |
 * | `ozaki`        | OzakiContraction, modular, as many moduli as the output precision needs  |
 * | `ozaki1[:s]`   | OzakiContraction, slicing with s slices (default: each operand by its type) |
 * | `ozaki2[:L]`   | OzakiContraction, modular with L moduli (default: by precision)          |
 */
struct ContractionPrecision {
    enum class Kind { Native, Quantize, Ozaki };

    Kind kind = Kind::Native;
    OzakiVariant variant = OzakiVariant::Modular;
    /// Bits for Quantize, slices or moduli for Ozaki; 0 picks the default.
    int parameter = 0;
    /// How the transformations apply the scales; not part of the spec, but chosen by the target, as Direct for
    /// targets without Double, floor or exact powers of two (Ozaki then slices).
    Rescaling rescaling = Rescaling::Exponents;
    /// The significand bits, guard bits included, the target computes results in, which bound the slices Ozaki picks
    /// by precision; not part of the spec, but chosen by the target; 0 for the result type's own.
    int max_bits = 0;
    /// The smallest normal value of the float the target computes direct rescaling in, the least scale a row or
    /// column takes; not part of the spec, but chosen by the target; 0 for the contraction type's own.
    double min_normal = 0;

    /// @throws std::invalid_argument for a malformed spec
    static ContractionPrecision parse(const std::string& spec);

    std::string str() const;
};

/// Applies the transformation @p precision selects to every contraction it can; others stay native.
class ContractionPrecisionPass : public passes::Pass {
private:
    ContractionPrecision precision_;
    bool require_precision_;

public:
    explicit ContractionPrecisionPass(const ContractionPrecision& precision, bool require_precision = false);

    virtual std::string name() override;

    virtual bool run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;
};

/// Lower prepared Ozaki nodes and ordinary contractions before target mapping and float widening.
/// Throws if a floating-point contraction cannot use the requested precision, including contractions no precision
/// covers yet (dot products, batched GEMMs, convolutions and einsums that reduce), unless the spec is native.
bool lower_contractions(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    const std::string& spec,
    const docc::target::TargetPrecision& target
);

/// The contraction precision a compilation for @p target uses: @p spec if not empty, else the target's default
/// (native without a target).
/// @throws std::invalid_argument for a malformed spec
std::string resolve_contraction_precision(const docc::target::DoccTarget* target, const std::string& spec);

/**
 * @brief Where @p sdfg computes outside what @p target and @p precision allow, one message each; empty if nowhere.
 *
 * Two properties hold after lower_precision, whatever the program:
 * - unless @p precision is native, no contraction multiplies floats: every MatMul and GEMM left multiplies integers
 *   (the Int8 products of the emulations), and no Ozaki node is left unexpanded;
 * - no container (by analysis::TypeAnalysis::declaration), memlet, constant or library node holds FP8 or a type of
 *   TargetPrecision::widened_float_types.
 */
std::vector<std::string> check_precision(
    StructuredSDFG& sdfg,
    analysis::AnalysisManager& analysis_manager,
    const docc::target::TargetPrecision& target,
    const ContractionPrecision& precision
);

/**
 * @brief Brings an SDFG to the precision @p target computes in, as every frontend does before expansion.
 *
 * In order: folds the batches of matmuls with a shared right operand into one matrix, which precisions emulate where
 * they do not emulate batches; runs the target's pre-precision mapping; lowers the contractions to
 * @p options.contraction_precision (see lower_contractions); then, if @p widen_floats, widens FP8, which no code
 * generator stores, and the float types the target does not store to Float (fp_math::FloatWidening), after the
 * precision, which slices operands by their own types. Finally asserts check_precision.
 *
 * @param widen_floats whether the frontend converts arguments of the widened types at the boundary, as the Python
 * runtime does (see fp_math::FloatWidening::ARGUMENT_TYPES). Without, widening would read the caller's buffers in
 * another type, so a program storing such a type fails check_precision instead.
 * @return whether the SDFG changed
 * @throws std::runtime_error if check_precision finds a violation
 */
bool lower_precision(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    const docc::target::TargetOptions& options,
    const docc::target::DoccTarget* target,
    bool widen_floats
);

} // namespace fp_math
} // namespace sdfg
