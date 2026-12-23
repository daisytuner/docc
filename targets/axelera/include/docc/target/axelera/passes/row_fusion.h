#pragma once

#include <map>
#include <optional>
#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/passes/pass.h>
#include <sdfg/structured_control_flow/sequence.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <set>
#include <string>
#include <vector>

namespace docc::target::axelera::passes {

using namespace sdfg;

/**
 * Fuses consecutive Row loops of each AI-core program into row programs (see row_program) with OuterMapFusion,
 * first moving the tile copies between them that the program needs not ahead of it and letting the reads of those
 * it forwards take the values it computes.
 */
class RowFusionPass : public sdfg::passes::Pass {
public:
    std::string name() override {
        return "AxeleraRowFusion";
    }
    bool run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
};

} // namespace docc::target::axelera::passes
