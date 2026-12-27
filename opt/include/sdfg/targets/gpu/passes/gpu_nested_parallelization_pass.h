#pragma once

#include <functional>
#include <memory>
#include <vector>
#include "sdfg/passes/pass.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/transformations/transformation.h"

namespace sdfg {
namespace gpu {

enum class GPUTarget {
    CUDA,
    ROCM,
};

/**
 * @brief Phased GPU nested map parallelization pass.
 *
 * Given a set of outer loops, finds all nested loops within them and applies
 * nested parallelization (CUDA or ROCM) in two phases:
 * 1. can_be_applied phase: collects all nested loops where parallelization is applicable
 * 2. apply phase: applies parallelization to all collected loops
 */
class GPUNestedParallelizationPass : public passes::Pass {
private:
    const std::vector<structured_control_flow::StructuredLoop*>& loops_;
    GPUTarget target_;
    size_t block_size_;

public:
    using TransformFactory = std::function<
        std::unique_ptr<transformations::Transformation>(structured_control_flow::StructuredLoop&, size_t)>;

    static void register_transform_factory(GPUTarget target, TransformFactory factory);

    GPUNestedParallelizationPass(
        const std::vector<structured_control_flow::StructuredLoop*>& loops, GPUTarget target, size_t block_size
    );
    ~GPUNestedParallelizationPass() override = default;

    bool run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    std::string name() override {
        return "GPUNestedParallelizationPass";
    }
};

} // namespace gpu
} // namespace sdfg
