#pragma once

#include <string>

#include "sdfg/passes/pass.h"

namespace sdfg {
namespace passes {

/**
 * @brief Allocates the buffers sequential loops' bodies allocate and free in every iteration once around the loops
 * (code_motion::transformations::HoistAllocation), as far out as legal, as a scan's body lowered from
 * PyTorch allocates its intermediates. Targets run it in their normal form.
 */
class LoopAllocationHoistingPass : public Pass {
public:
    ~LoopAllocationHoistingPass() override = default;

    bool run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    std::string name() override {
        return "LoopAllocationHoistingPass";
    }
};

} // namespace passes
} // namespace sdfg
