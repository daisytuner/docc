#include "sdfg/fp_math/passes/approximate_math.h"

#include "sdfg/data_flow/library_nodes/math/cmath/cmath_node.h"
#include "sdfg/structured_control_flow/if_else.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/structured_control_flow/while.h"

namespace sdfg {
namespace fp_math {

ApproximateMath::ApproximateMath(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager)
    : visitor::NonStoppingStructuredSDFGVisitor(builder, analysis_manager) {
}

bool ApproximateMath::accept(structured_control_flow::Block& block) {
    bool applied = false;
    for (auto* lib_node : block.dataflow().library_nodes()) {
        auto* cmath = dynamic_cast<math::cmath::CMathNode*>(lib_node);
        if (cmath == nullptr || cmath->approximate()) {
            continue;
        }
        cmath->approximate(true);
        applied = true;
    }
    return applied;
}

namespace {

bool approximates(structured_control_flow::ControlFlowNode& node) {
    if (auto* block = dynamic_cast<structured_control_flow::Block*>(&node)) {
        for (auto* lib_node : block->dataflow().library_nodes()) {
            auto* cmath = dynamic_cast<math::cmath::CMathNode*>(lib_node);
            if (cmath != nullptr && cmath->approximate()) {
                return true;
            }
        }
    } else if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t i = 0; i < sequence->size(); ++i) {
            if (approximates(sequence->at(i))) {
                return true;
            }
        }
    } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
        return approximates(loop->root());
    } else if (auto* loop = dynamic_cast<structured_control_flow::While*>(&node)) {
        return approximates(loop->root());
    } else if (auto* branches = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
        for (size_t i = 0; i < branches->size(); ++i) {
            if (approximates(branches->at(i).first)) {
                return true;
            }
        }
    }
    return false;
}

} // namespace

bool uses_approximate_math(StructuredSDFG& sdfg) {
    return approximates(sdfg.root());
}

} // namespace fp_math
} // namespace sdfg
