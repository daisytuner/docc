#pragma once

#include <functional>
#include <memory>
#include <vector>
#include "sdfg/passes/pass.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/targets/gpu/gpu_offload_schedule_type.h"
#include "sdfg/targets/gpu/passes/gpu_nested_parallelization_pass.h"
#include "sdfg/transformations/transformation.h"

namespace sdfg {
namespace gpu {

/**
 * @brief Depth-aware nested GPU offload pass.
 *
 * For each already grid-offloaded (X_GRID) outer loop, inspects the maximum nesting
 * depth of its loop nest and offloads the nested loops via GPUOffloadNestedLoop:
 *   - depth 2:    X_BLOCK
 *   - depth 3:    Y_GRID, X_BLOCK
 *   - depth >= 4: Y_GRID, X_BLOCK, Y_BLOCK
 *
 * Grid/block sizes derive from each loop's iteration count: a known integer count
 * is used directly for grid dimensions and capped at the default for block
 * dimensions; a symbolic count falls back to the default.
 */
class GPUNestedOffloadPass : public passes::Pass {
private:
    const std::vector<structured_control_flow::StructuredLoop*>& loops_;
    GPUTarget target_;

public:
    using TransformFactory = std::function<std::unique_ptr<
        transformations::Transformation>(structured_control_flow::StructuredLoop&, gpu::TargetLevel, symbolic::Integer)>;

    static void register_transform_factory(GPUTarget target, TransformFactory factory);

    GPUNestedOffloadPass(const std::vector<structured_control_flow::StructuredLoop*>& loops, GPUTarget target);
    ~GPUNestedOffloadPass() override = default;

    bool run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    std::string name() override {
        return "GPUNestedOffloadPass";
    }
};

} // namespace gpu
} // namespace sdfg
