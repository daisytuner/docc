#include "sdfg/fp_math/passes/contraction_precision.h"

#include <list>
#include <regex>
#include <set>
#include <stdexcept>
#include <unordered_set>

#include "sdfg/analysis/type_analysis.h"
#include "sdfg/data_flow/library_nodes/math/blas/batched_gemm_node.h"
#include "sdfg/data_flow/library_nodes/math/blas/dot_node.h"
#include "sdfg/data_flow/library_nodes/math/blas/gemm_node.h"
#include "sdfg/data_flow/library_nodes/math/cmath/cmath_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/batchnorm_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/conv_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/layernorm_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/spatial_tensor_node.h"
#include "sdfg/einsum/einsum_node.h"
#include "sdfg/fp_math/library_nodes/ozaki_matmul_node.h"
#include "sdfg/fp_math/passes/float_widening.h"
#include "sdfg/fp_math/transformations/quantize_contraction.h"
#include "sdfg/passes/dataflow/matmul_batch_flattening.h"
#include "sdfg/types/array.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/tensor.h"
#include "sdfg/visitor/for_each.h"
#include "sdfg/visitor/structured_sdfg_visitor.h"

#include "../contractions/contraction_kernels.h"

namespace sdfg {
namespace fp_math {

ContractionPrecision ContractionPrecision::parse(const std::string& spec) {
    static const std::regex pattern(R"(native|int([2-8])|ozaki|ozaki([12])(?::([1-9][0-9]*))?)");
    std::smatch match;
    if (!std::regex_match(spec, match, pattern)) {
        throw std::invalid_argument(
            "Invalid contraction precision '" + spec +
            "': expected native, int2 ... int8, ozaki, ozaki1[:s] or ozaki2[:L]"
        );
    }
    ContractionPrecision precision;
    if (spec == "native") {
        return precision;
    }
    if (match[1].matched) {
        precision.kind = Kind::Quantize;
        precision.parameter = std::stoi(match[1].str());
        return precision;
    }
    precision.kind = Kind::Ozaki;
    if (match[2].matched) {
        precision.variant = match[2].str() == "1" ? OzakiVariant::Slicing : OzakiVariant::Modular;
    }
    if (match[3].matched) {
        precision.parameter = std::stoi(match[3].str());
    }
    return precision;
}

std::string ContractionPrecision::str() const {
    switch (kind) {
        case Kind::Native:
            return "native";
        case Kind::Quantize:
            return "int" + std::to_string(parameter);
        case Kind::Ozaki: {
            std::string spec = variant == OzakiVariant::Slicing ? "ozaki1" : "ozaki2";
            return parameter == 0 ? spec : spec + ":" + std::to_string(parameter);
        }
    }
    return "native";
}

namespace {

class BlockCollector : public visitor::NonStoppingStructuredSDFGVisitor {
public:
    std::list<structured_control_flow::Block*> blocks;

    BlockCollector(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager)
        : visitor::NonStoppingStructuredSDFGVisitor(builder, analysis_manager) {
    }

    static std::string name() {
        return "BlockCollector";
    }

    bool accept(structured_control_flow::Block& block) override {
        blocks.push_back(&block);
        return false;
    }
};

bool reduces(const einsum::EinsumNode& node) {
    for (size_t i = 0; i < node.dims().size(); ++i) {
        bool kept = false;
        for (auto& index : node.out_indices()) {
            kept |= symbolic::uses(index, node.indvar(i));
        }
        if (!kept) {
            return true;
        }
    }
    return false;
}

/// What kind of floating-point contraction @p node is that no precision covers; empty if it is none.
std::string uncovered_contraction(const data_flow::LibraryNode& node) {
    auto& graph = node.get_parent();
    std::string kind;
    if (dynamic_cast<const math::blas::DotNode*>(&node)) {
        kind = "dot products";
    } else if (dynamic_cast<const math::blas::BatchedGEMMNode*>(&node)) {
        kind = "batched GEMMs";
    } else if (dynamic_cast<const math::tensor::ConvNode*>(&node)) {
        kind = "convolutions";
    } else if (auto* einsum = dynamic_cast<const einsum::EinsumNode*>(&node)) {
        // A product of at least two operands that are not constants, such as the -1 of a subtraction, summed.
        size_t factors = 0;
        for (auto& edge : graph.in_edges(node)) {
            factors += edge.dst_conn() != "__einsum_out" && !dynamic_cast<const data_flow::ConstantNode*>(&edge.src());
        }
        if (factors >= 2 && reduces(*einsum)) {
            kind = "einsums that are no matmuls";
        }
    }
    if (kind.empty()) {
        return kind;
    }
    for (auto& edge : graph.out_edges(node)) {
        if (types::is_floating_point(edge.base_type().primitive_type())) {
            return kind;
        }
    }
    return "";
}

} // namespace

ContractionPrecisionPass::ContractionPrecisionPass(const ContractionPrecision& precision, bool require_precision)
    : precision_(precision), require_precision_(require_precision) {
}

std::string ContractionPrecisionPass::name() {
    return "ContractionPrecision";
}

bool ContractionPrecisionPass::
    run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    if (precision_.kind == ContractionPrecision::Kind::Native) {
        return false;
    }
    // Each application replaces a block by a sequence, so look for the next contraction afresh every time.
    std::unordered_set<size_t> rejected;
    bool applied = false;
    for (bool found = true; found;) {
        found = false;
        BlockCollector collector(builder, analysis_manager);
        collector.visit();
        for (auto* block : collector.blocks) {
            for (auto* node : block->dataflow().library_nodes()) {
                if (!detail::is_contraction(*node) || rejected.count(node->element_id())) {
                    continue;
                }
                if (!types::is_floating_point(detail::contraction_type(*node))) {
                    continue;
                }
                auto description = require_precision_ ? node->toStr() : std::string();
                bool done = false;
                try {
                    if (precision_.kind == ContractionPrecision::Kind::Quantize) {
                        QuantizeContraction
                            transformation(*node, precision_.parameter, precision_.rescaling, precision_.min_normal);
                        done = transformation.try_apply(builder, analysis_manager);
                    } else {
                        OzakiContraction transformation(
                            *node,
                            precision_.variant,
                            precision_.parameter,
                            precision_.rescaling,
                            precision_.max_bits,
                            precision_.min_normal
                        );
                        done = transformation.try_apply(builder, analysis_manager);
                    }
                } catch (const transformations::InvalidTransformationException& error) {
                    if (require_precision_) {
                        throw std::runtime_error(
                            "Cannot apply contraction precision " + precision_.str() + " to " + description + ": " +
                            error.what()
                        );
                    }
                    // Operands that could not be isolated leave the contraction native.
                    done = false;
                }
                if (!done) {
                    if (require_precision_) {
                        std::string reason;
                        if (precision_.kind != ContractionPrecision::Kind::Quantize ||
                            (precision_.parameter >= 2 && precision_.parameter <= 8)) {
                            int magnitude = precision_.kind == ContractionPrecision::Kind::Quantize
                                                ? (1 << (precision_.parameter - 1)) - 1
                                                : (precision_.variant == OzakiVariant::Slicing ? 127 : 125);
                            reason = detail::unsupported_contraction(
                                *node,
                                detail::exact_int32_reduction(magnitude),
                                precision_.kind == ContractionPrecision::Kind::Quantize ||
                                    precision_.rescaling == Rescaling::Direct
                            );
                        }
                        throw std::runtime_error(
                            "Cannot apply contraction precision " + precision_.str() + " to " + description +
                            (reason.empty() ? ": unsupported precision parameters" : ": " + reason)
                        );
                    }
                    rejected.insert(node->element_id());
                    continue;
                }
                applied = found = true;
                break;
            }
            if (found) {
                break;
            }
        }
    }
    return applied;
}

bool lower_contractions(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    const std::string& spec,
    const docc::target::TargetPrecision& target
) {
    auto precision = ContractionPrecision::parse(spec);
    if (precision.kind != ContractionPrecision::Kind::Native) {
        // Before lowering, so that what the emulations build is not mistaken for them.
        visitor::for_each_block(
            builder.subject().root(),
            [&](structured_control_flow::Block& block) {
                for (auto* node : block.dataflow().library_nodes()) {
                    auto kind = uncovered_contraction(*node);
                    if (!kind.empty()) {
                        throw std::runtime_error(
                            "Cannot apply contraction precision " + spec + " to " + node->toStr() + ": " + kind +
                            " are not supported"
                        );
                    }
                }
            },
            true
        );
    }
    if (target.direct_rescaling) {
        if (spec.starts_with("ozaki2")) {
            throw std::invalid_argument("ozaki2 requires exponent rescaling, which the target does not support");
        }
        precision.rescaling = Rescaling::Direct;
        if (precision.kind == ContractionPrecision::Kind::Ozaki) {
            precision.variant = OzakiVariant::Slicing;
        }
    }
    precision.max_bits = target.contraction_bits;
    precision.min_normal = target.contraction_min_normal;

    bool ozaki = precision.kind == ContractionPrecision::Kind::Ozaki;
    bool changed = expand_ozaki_matmuls(
        builder,
        analysis_manager,
        ozaki && precision.parameter > 0 ? 0 : precision.max_bits,
        precision.min_normal,
        ozaki ? precision.parameter : 0,
        ozaki && precision.parameter == 0
    );
    ContractionPrecisionPass pass(precision, true);
    return pass.run(builder, analysis_manager) || changed;
}

std::string resolve_contraction_precision(const docc::target::DoccTarget* target, const std::string& spec) {
    auto resolved = spec.empty() ? (target ? target->safe_get_precision().default_contraction : "native") : spec;
    ContractionPrecision::parse(resolved);
    return resolved;
}

namespace {

/// Whether @p type or its elements are of one of @p types.
bool holds(const types::IType& type, const std::set<types::PrimitiveType>& types) {
    if (auto* scalar = dynamic_cast<const types::Scalar*>(&type)) {
        return types.contains(scalar->primitive_type());
    }
    if (auto* tensor = dynamic_cast<const types::Tensor*>(&type)) {
        return holds(tensor->element_type(), types);
    }
    if (auto* pointer = dynamic_cast<const types::Pointer*>(&type)) {
        return pointer->has_pointee_type() && holds(pointer->pointee_type(), types);
    }
    if (auto* array = dynamic_cast<const types::Array*>(&type)) {
        return holds(array->element_type(), types);
    }
    return false;
}

/// The element types @p node stores itself, as fp_math::FloatWidening widens them.
std::vector<types::PrimitiveType> stored_types(const data_flow::LibraryNode& node) {
    if (auto* elementwise = dynamic_cast<const math::tensor::ElementWiseDataflowTensorNode*>(&node)) {
        return {elementwise->fixed_quantization()};
    }
    if (auto* matmul = dynamic_cast<const math::tensor::MatMulNode*>(&node)) {
        return {matmul->input_type(), matmul->accumulator_type(), matmul->output_type()};
    }
    if (auto* spatial = dynamic_cast<const math::tensor::SpatialTensorNode*>(&node)) {
        return {spatial->fixed_quantization()};
    }
    if (auto* layernorm = dynamic_cast<const math::tensor::LayerNormNode*>(&node)) {
        return {layernorm->quantization()};
    }
    if (auto* batchnorm = dynamic_cast<const math::tensor::BatchNormNode*>(&node)) {
        return {batchnorm->quantization()};
    }
    if (auto* cmath = dynamic_cast<const math::cmath::CMathNode*>(&node)) {
        return {cmath->primitive_type()};
    }
    return {};
}

/// Whether @p node is a contraction that multiplies floats.
bool multiplies_floats(const data_flow::LibraryNode& node) {
    if (auto* matmul = dynamic_cast<const math::tensor::MatMulNode*>(&node)) {
        // Inferred from the memlets where the node configures none.
        return types::is_floating_point(matmul->input_type()) || types::is_floating_point(matmul->accumulator_type()) ||
               types::is_floating_point(matmul->output_type());
    }
    return detail::is_contraction(node) && types::is_floating_point(detail::contraction_type(node));
}

} // namespace

std::vector<std::string> check_precision(
    StructuredSDFG& sdfg,
    analysis::AnalysisManager& analysis_manager,
    const docc::target::TargetPrecision& target,
    const ContractionPrecision& precision
) {
    std::set<types::PrimitiveType> unstored(target.widened_float_types.begin(), target.widened_float_types.end());
    unstored.insert({types::PrimitiveType::Float8E4M3, types::PrimitiveType::Float8E5M2});
    auto unstored_name = [](const types::IType& type) {
        return std::string(types::primitive_type_to_string(type.primitive_type()));
    };

    std::vector<std::string> violations;
    auto& type_analysis = analysis_manager.get<analysis::TypeAnalysis>();
    for (auto& name : sdfg.containers()) {
        auto& declaration = type_analysis.declaration(name);
        if (holds(declaration, unstored)) {
            violations.push_back("container " + name + " holds " + unstored_name(declaration));
        }
    }
    bool native = precision.kind == ContractionPrecision::Kind::Native;
    visitor::for_each_block(
        sdfg.root(),
        [&](structured_control_flow::Block& block) {
            for (auto& memlet : block.dataflow().edges()) {
                if (holds(memlet.base_type(), unstored)) {
                    violations
                        .push_back("a memlet into " + memlet.dst_conn() + " holds " + unstored_name(memlet.base_type()));
                }
            }
            for (auto& node : block.dataflow().nodes()) {
                if (auto* constant = dynamic_cast<const data_flow::ConstantNode*>(&node);
                    constant && holds(constant->type(), unstored)) {
                    violations.push_back("constant " + constant->data() + " holds " + unstored_name(constant->type()));
                }
                auto* library_node = dynamic_cast<const data_flow::LibraryNode*>(&node);
                if (!library_node) {
                    continue;
                }
                for (auto type : stored_types(*library_node)) {
                    if (unstored.contains(type)) {
                        violations
                            .push_back(library_node->toStr() + " computes in " + types::primitive_type_to_string(type));
                    }
                }
                if (native) {
                    continue;
                }
                if (dynamic_cast<const OzakiMatMulNode*>(library_node) ||
                    dynamic_cast<const OzakiSliceNode*>(library_node)) {
                    violations.push_back(library_node->toStr() + " is not expanded");
                } else if (multiplies_floats(*library_node) || !uncovered_contraction(*library_node).empty()) {
                    violations.push_back(
                        library_node->toStr() + " multiplies floats natively despite precision " + precision.str()
                    );
                }
            }
        },
        true
    );
    return violations;
}

bool lower_precision(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    const docc::target::TargetOptions& options,
    const docc::target::DoccTarget* target,
    bool widen_floats
) {
    static const docc::target::TargetPrecision native;
    const auto& target_precision = target ? target->safe_get_precision() : native;

    passes::MatMulBatchFlatteningPass matmul_batch_flattening;
    bool changed = matmul_batch_flattening.run(builder, analysis_manager);

    if (target) {
        if (auto prepare = target->safe_apply_pre_precision_mapping_fn_get()) {
            changed |= prepare(builder, analysis_manager, options);
        }
    }

    changed |= lower_contractions(builder, analysis_manager, options.contraction_precision, target_precision);

    std::set<types::PrimitiveType>
        widened(target_precision.widened_float_types.begin(), target_precision.widened_float_types.end());
    widened.insert({types::PrimitiveType::Float8E4M3, types::PrimitiveType::Float8E5M2});
    if (widen_floats) {
        fp_math::FloatWidening widening(widened);
        changed |= widening.run(builder, analysis_manager);
    }

    auto violations = check_precision(
        builder.subject(), analysis_manager, target_precision, ContractionPrecision::parse(options.contraction_precision)
    );
    if (!violations.empty()) {
        std::string message = "The SDFG does not compute in the precision of target '" + options.target + "'" +
                              (widen_floats ? "" : ", and this frontend does not widen the floats it does not store") +
                              ":";
        for (auto& violation : violations) {
            message += "\n  " + violation;
        }
        throw std::runtime_error(message);
    }
    return changed;
}

} // namespace fp_math
} // namespace sdfg
