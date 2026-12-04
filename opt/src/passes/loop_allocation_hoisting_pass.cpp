#include "sdfg/passes/loop_allocation_hoisting_pass.h"

#include <vector>

#include "sdfg/analysis/loop_analysis.h"
#include "sdfg/code_motion/transformations/hoist_allocation.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/for.h"

namespace sdfg {
namespace passes {
namespace {

using code_motion::transformations::HoistAllocation;

/// Hoists one buffer of @p loop's body around it; whether it found one.
bool hoist_one(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    structured_control_flow::For& loop
) {
    auto& body = loop.root();
    for (size_t i = 0; i < body.size(); ++i) {
        auto* allocation = dynamic_cast<structured_control_flow::Block*>(&body.at(i));
        if (allocation == nullptr || stdlib::MallocNode::allocated(allocation->dataflow()).empty()) {
            continue;
        }
        for (size_t j = i + 1; j < body.size(); ++j) {
            auto* release = dynamic_cast<structured_control_flow::Block*>(&body.at(j));
            if (release == nullptr || stdlib::FreeNode::released(release->dataflow()) !=
                                          stdlib::MallocNode::allocated(allocation->dataflow())) {
                continue;
            }
            HoistAllocation hoist(loop, *allocation, *release);
            if (hoist.can_be_applied(builder, analysis_manager)) {
                hoist.apply(builder, analysis_manager);
                return true;
            }
            break;
        }
    }
    return false;
}

} // namespace

bool LoopAllocationHoistingPass::
    run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    bool applied = false;
    // Hoisting changes the loops' bodies, and may expose a buffer to the loop around, so look again after each.
    for (bool hoisted = true; hoisted;) {
        hoisted = false;
        std::vector<structured_control_flow::For*> loops;
        for (auto* node : analysis_manager.get<analysis::LoopAnalysis>().loops()) {
            if (auto* loop = dynamic_cast<structured_control_flow::For*>(node)) {
                loops.push_back(loop);
            }
        }
        for (auto* loop : loops) {
            if (hoist_one(builder, analysis_manager, *loop)) {
                applied = hoisted = true;
                break;
            }
        }
    }
    return applied;
}

} // namespace passes
} // namespace sdfg
