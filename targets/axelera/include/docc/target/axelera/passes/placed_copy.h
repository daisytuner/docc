#pragma once

#include <optional>
#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/passes/pass.h>
#include <sdfg/passes/pipeline.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <string>
#include <vector>

namespace docc::target::axelera::passes {

using namespace sdfg;

/**
 * Sequential loops the AI cores replay rather than have unrolled (multiplying matrices, using their counter only to
 * load scalars and to place block copies) get their placed block copies as TensorCopyNodes, which the RISC-V runs at
 * the offset of the trip.
 */
class PlacedCopyPass : public sdfg::passes::Pass {
public:
    std::string name() override {
        return "AxeleraPlacedCopy";
    }
    bool run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
};

} // namespace docc::target::axelera::passes
