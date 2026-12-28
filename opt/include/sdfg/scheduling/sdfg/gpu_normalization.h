#pragma once

#include "sdfg/passes/scheduler/sdfg_scheduler.h"

namespace sdfg {
namespace scheduling {
namespace sdfg {

/**
 * @brief Brings the SDFG into a normal form before loop scheduling for GPU targets.
 *
 * Minimizes the strides of the loop nests and fuses them (reordering::fuse_loop_nests), without distributing them
 * first: every nest a GPU target offloads is a kernel of its own.
 */
class GPUNormalization : public passes::scheduler::SDFGScheduler {
public:
    bool schedule(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;
};

} // namespace sdfg
} // namespace scheduling
} // namespace sdfg
