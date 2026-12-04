#include "sdfg/code_motion/movable.h"

#include <vector>

#include "sdfg/data_flow/library_node.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/if_else.h"
#include "sdfg/structured_control_flow/return.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/structured_control_flow/while.h"

namespace sdfg {
namespace code_motion {

namespace {

void collect_blocks(structured_control_flow::ControlFlowNode& node, std::vector<structured_control_flow::Block*>& blocks) {
    if (auto* block = dynamic_cast<structured_control_flow::Block*>(&node)) {
        blocks.push_back(block);
    } else if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t i = 0; i < sequence->size(); ++i) {
            collect_blocks(sequence->at(i), blocks);
        }
    } else if (auto* branches = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
        for (size_t i = 0; i < branches->size(); ++i) {
            collect_blocks(branches->at(i).first, blocks);
        }
    } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
        collect_blocks(loop->root(), blocks);
    } else if (auto* loop = dynamic_cast<structured_control_flow::While*>(&node)) {
        collect_blocks(loop->root(), blocks);
    }
}

/// Whether @p node transfers control out of itself: a return leaves the function, a break or continue the loop around,
/// unless a while loop within @p node holds it.
bool transfers_control(structured_control_flow::ControlFlowNode& node, bool in_while = false) {
    if (dynamic_cast<structured_control_flow::Return*>(&node)) {
        return true;
    }
    if (dynamic_cast<structured_control_flow::Break*>(&node) ||
        dynamic_cast<structured_control_flow::Continue*>(&node)) {
        return !in_while;
    }
    if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t i = 0; i < sequence->size(); ++i) {
            if (transfers_control(sequence->at(i), in_while)) {
                return true;
            }
        }
    } else if (auto* branches = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
        for (size_t i = 0; i < branches->size(); ++i) {
            if (transfers_control(branches->at(i).first, in_while)) {
                return true;
            }
        }
    } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
        return transfers_control(loop->root(), in_while);
    } else if (auto* loop = dynamic_cast<structured_control_flow::While*>(&node)) {
        return transfers_control(loop->root(), true);
    }
    return false;
}

} // namespace

bool movable(StructuredSDFG& sdfg, structured_control_flow::ControlFlowNode& node) {
    if (transfers_control(node)) {
        return false;
    }
    std::vector<structured_control_flow::Block*> blocks;
    collect_blocks(node, blocks);
    for (auto* block : blocks) {
        for (auto* library : block->dataflow().library_nodes()) {
            // A library node's side effects are accesses the dependences account for if it accesses memory only
            // through memlets, every pointer it takes described: an allocation, a free or a tile copy. One without
            // memlets, as a barrier, has effects of its own.
            if (!library->side_effect()) {
                continue;
            }
            auto& dataflow = block->dataflow();
            bool connected = dataflow.in_degree(*library) > 0 || dataflow.out_degree(*library) > 0;
            if (!connected || library->pointer_use_creates_side_effects(dataflow, sdfg)) {
                return false;
            }
        }
    }
    return true;
}

} // namespace code_motion
} // namespace sdfg
