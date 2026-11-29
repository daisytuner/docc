#include "sdfg/fp_math/passes/contraction_precision.h"

#include <list>
#include <regex>
#include <stdexcept>
#include <unordered_set>

#include "sdfg/fp_math/library_nodes/ozaki_matmul_node.h"
#include "sdfg/fp_math/transformations/quantize_contraction.h"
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

} // namespace fp_math
} // namespace sdfg
