#include "sdfg/targets/gpu/passes/gpu_nested_parallelization_pass.h"

#include <mutex>
#include <stdexcept>
#include <unordered_map>

#include "sdfg/analysis/loop_analysis.h"
#include "sdfg/structured_control_flow/reduce.h"
#include "sdfg/structured_control_flow/structured_loop.h"

namespace sdfg {
namespace gpu {

using namespace sdfg::passes;

namespace {

std::mutex& nested_parallel_mutex() {
    static std::mutex mutex;
    return mutex;
}

std::unordered_map<GPUTarget, GPUNestedParallelizationPass::TransformFactory>& nested_parallel_factories() {
    static std::unordered_map<GPUTarget, GPUNestedParallelizationPass::TransformFactory> factories;
    return factories;
}

GPUNestedParallelizationPass::TransformFactory get_nested_parallel_factory(GPUTarget target) {
    std::lock_guard<std::mutex> lock(nested_parallel_mutex());
    auto& factories = nested_parallel_factories();
    auto it = factories.find(target);
    if (it == factories.end()) {
        throw std::runtime_error("No nested parallelization transform registered for requested GPU target");
    }
    return it->second;
}

} // namespace

void GPUNestedParallelizationPass::register_transform_factory(GPUTarget target, TransformFactory factory) {
    std::lock_guard<std::mutex> lock(nested_parallel_mutex());
    nested_parallel_factories()[target] = std::move(factory);
}

GPUNestedParallelizationPass::GPUNestedParallelizationPass(
    const std::vector<structured_control_flow::StructuredLoop*>& loops, GPUTarget target, size_t block_size
)
    : loops_(loops), target_(target), block_size_(block_size) {
}

bool GPUNestedParallelizationPass::
    run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    if (loops_.empty()) {
        return false;
    }

    auto& loop_analysis = analysis_manager.get<analysis::LoopAnalysis>();
    const auto& factory = get_nested_parallel_factory(target_);

    // Phase 1: Collect all applicable nested loops (loops or reduces)
    std::vector<structured_control_flow::StructuredLoop*> candidates;

    for (auto* loop : loops_) {
        auto descendants = loop_analysis.descendants(loop);
        for (auto* descendant : descendants) {
            if (auto* nested_loop = dyn_cast<structured_control_flow::StructuredLoop*>(descendant)) {
                auto transform = factory(*nested_loop, block_size_);
                if (transform->can_be_applied(builder, analysis_manager)) {
                    candidates.push_back(nested_loop);
                }
            }
        }
    }

    if (candidates.empty()) {
        return false;
    }

    // Phase 2: Apply all parallelizations
    for (auto* nested_loop : candidates) {
        auto transform = factory(*nested_loop, block_size_);
        transform->apply(builder, analysis_manager);
    }

    return true;
}

} // namespace gpu
} // namespace sdfg
