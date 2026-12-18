#include "sdfg/loops/passes/loop_unroll_pass.h"

#include "sdfg/analysis/loop_analysis.h"
#include "sdfg/loops/transformations/loop_unroll.h"
#include "sdfg/passes/dataflow/constant_propagation.h"

namespace sdfg {
namespace loops {

LoopUnrollPass::LoopUnrollPass(int64_t max_iterations, bool privatize)
    : LoopUnrollPass(
          [](builder::StructuredSDFGBuilder&, analysis::AnalysisManager&, structured_control_flow::StructuredLoop&) {
              return true;
          },
          max_iterations,
          privatize
      ) {
}

LoopUnrollPass::LoopUnrollPass(Policy policy, int64_t max_iterations, bool privatize)
    : policy_(std::move(policy)), max_iterations_(max_iterations), privatize_(privatize) {
}

bool LoopUnrollPass::run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    bool applied = false;
    // Unrolling replaces the loop and copies those inside it, so look again after each.
    for (bool unrolled = true; unrolled;) {
        unrolled = false;
        for (auto* node : analysis_manager.get<analysis::LoopAnalysis>().loops()) {
            auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(node);
            if (!loop) {
                continue;
            }
            auto iterations = symbolic::expand(loop->num_iterations());
            if (iterations.is_null() || !SymEngine::is_a<SymEngine::Integer>(*iterations) ||
                SymEngine::down_cast<const SymEngine::Integer&>(*iterations).as_int() > max_iterations_ ||
                !policy_(builder, analysis_manager, *loop)) {
                continue;
            }
            transformations::LoopUnroll unroll(*loop, privatize_);
            if (unroll.can_be_applied(builder, analysis_manager)) {
                unroll.apply(builder, analysis_manager);
                applied = unrolled = true;
                break;
            }
        }
    }
    // The counters the copies read as values are constants now, such as one converted to a float.
    if (applied) {
        passes::ConstantPropagation().run(builder, analysis_manager);
    }
    return applied;
}

} // namespace loops
} // namespace sdfg
