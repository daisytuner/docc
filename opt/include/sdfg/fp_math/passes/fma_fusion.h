#pragma once

#include <string>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/passes/pass.h"
#include "sdfg/plugins/targets.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/visitor/structured_sdfg_visitor.h"

namespace sdfg {
namespace fp_math {

/**
 * @brief FMA fusion (like `-ffp-contract=fast`): applies @ref FuseFMA in every block until no multiplication feeding
 * an addition is left to fuse.
 */
class FMAFusion : public visitor::NonStoppingStructuredSDFGVisitor {
public:
    FMAFusion(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager);

    static std::string name() {
        return "FMAFusion";
    }

    virtual bool visit() override;

    virtual bool accept(structured_control_flow::Block& block) override;
};

typedef passes::VisitorPass<FMAFusion> FMAFusionPass;

/**
 * @brief The inverse of @ref FMAFusion: applies @ref UnfuseFMA to every fp_fma, so that every product is rounded.
 * Explicit fma calls (CMathFunction::fma) are kept, as they require a single rounding.
 */
class FMAUnfusion : public visitor::NonStoppingStructuredSDFGVisitor {
public:
    FMAUnfusion(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager);

    static std::string name() {
        return "FMAUnfusion";
    }

    virtual bool accept(structured_control_flow::Block& block) override;
};

typedef passes::VisitorPass<FMAUnfusion> FMAUnfusionPass;

/// Fuses every multiplication feeding an addition into an fp_fma if docc::target::resolve_fuse_fma holds for
/// @p options and @p target, and splits every fp_fma otherwise; run by every frontend before scheduling.
bool fuse_fmas(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    const docc::target::TargetOptions& options,
    const docc::target::DoccTarget* target
);

} // namespace fp_math
} // namespace sdfg
