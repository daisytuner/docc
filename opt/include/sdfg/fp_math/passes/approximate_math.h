#pragma once

#include <string>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/passes/pass.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/visitor/structured_sdfg_visitor.h"

namespace sdfg {
namespace fp_math {

/// Marks every CMathNode as approximate, permitting fast device intrinsics (e.g. __expf) and, on CPUs, vector math
/// libraries (e.g. glibc's libmvec).
class ApproximateMath : public visitor::NonStoppingStructuredSDFGVisitor {
public:
    ApproximateMath(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager);

    static std::string name() {
        return "ApproximateMath";
    }

    virtual bool accept(structured_control_flow::Block& block) override;
};

typedef passes::VisitorPass<ApproximateMath> ApproximateMathPass;

/// Whether a CMathNode of @p sdfg is approximate.
bool uses_approximate_math(StructuredSDFG& sdfg);

} // namespace fp_math
} // namespace sdfg
