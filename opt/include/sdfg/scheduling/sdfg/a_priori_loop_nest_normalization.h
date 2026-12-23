#pragma once

#include "sdfg/passes/scheduler/sdfg_scheduler.h"

namespace sdfg {
namespace scheduling {
namespace sdfg {

/**
 * @brief Brings the SDFG into a normal form before loop scheduling for CPU targets.
 *
 * Normalizing loop nests a priori lets simple loop schedulers find the parallelism of complex applications: loops are
 * distributed as far as legal (reordering::loop_normalization), their strides minimized and the nests fused again
 * (reordering::fuse_loop_nests).
 *
 * L. Trümper, P. Schaad, B. Ates, A. Calotoiu, M. Copik and T. Hoefler, "A Priori Loop Nest Normalization: Automatic
 * Loop Scheduling in Complex Applications", CGO 2025, https://doi.org/10.1145/3696443.3708951
 */
class APrioriLoopNestNormalization : public passes::scheduler::SDFGScheduler {
public:
    bool schedule(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;
};

} // namespace sdfg
} // namespace scheduling
} // namespace sdfg
