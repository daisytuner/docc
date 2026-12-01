#include "sdfg/reordering/passes/component_distribution.h"

#include "sdfg/code_motion/transformations/block_fission.h"
#include "sdfg/reordering/transformations/loop_distribute.h"
#include "sdfg/structured_control_flow/if_else.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/structured_control_flow/while.h"

namespace sdfg {
namespace reordering {

namespace {

void loop_blocks(
    structured_control_flow::ControlFlowNode& node, bool in_loop, std::vector<structured_control_flow::Block*>& blocks
) {
    if (auto* block = dynamic_cast<structured_control_flow::Block*>(&node)) {
        if (in_loop) {
            blocks.push_back(block);
        }
    } else if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t i = 0; i < sequence->size(); ++i) {
            loop_blocks(sequence->at(i), in_loop, blocks);
        }
    } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
        loop_blocks(loop->root(), true, blocks);
    } else if (auto* loop = dynamic_cast<structured_control_flow::While*>(&node)) {
        loop_blocks(loop->root(), in_loop, blocks);
    } else if (auto* if_else = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
        for (size_t i = 0; i < if_else->size(); ++i) {
            loop_blocks(if_else->at(i).first, in_loop, blocks);
        }
    }
}

/// Distributes the loop whose body is @p body into one loop per child, then the loops around it.
void distribute(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Sequence* body
) {
    while (body->size() > 1) {
        auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(body->get_parent());
        auto* outer = loop ? dynamic_cast<structured_control_flow::Sequence*>(loop->get_parent()) : nullptr;
        if (!outer) {
            return;
        }
        size_t first = outer->index(*loop);
        while (loop->root().size() > 1) {
            transformations::LoopDistribute distribute(*loop, loop->root().at(0));
            if (!distribute.can_be_applied(builder, analysis_manager)) {
                break;
            }
            distribute.apply(builder, analysis_manager);
            loop = static_cast<structured_control_flow::StructuredLoop*>(&outer->at(outer->index(*loop) + 1));
        }
        if (static_cast<size_t>(outer->index(*loop)) == first) {
            return;
        }
        body = outer;
    }
}

} // namespace

bool ComponentDistributionPass::
    run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    std::vector<structured_control_flow::Block*> blocks;
    loop_blocks(builder.subject().root(), false, blocks);
    bool changed = false;
    for (auto* block : blocks) {
        code_motion::transformations::BlockFission fission(*block);
        if (!fission.can_be_applied(builder, analysis_manager)) {
            continue;
        }
        auto* body = static_cast<structured_control_flow::Sequence*>(block->get_parent());
        fission.apply(builder, analysis_manager);
        distribute(builder, analysis_manager, body);
        changed = true;
    }
    return changed;
}

} // namespace reordering
} // namespace sdfg
