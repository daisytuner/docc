#include "sdfg/einsum/passes/einsum_passes.h"

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/einsum/einsum_detection.h"
#include "sdfg/einsum/einsum_node.h"
#include "sdfg/einsum/einsum_replacer.h"
#include "sdfg/einsum/replacers/einsum2tensor.h"
#include "sdfg/exceptions.h"
#include "sdfg/helpers/helpers.h"
#include "sdfg/loops/passes/loop_branches.h"
#include "sdfg/passes/pipeline.h"
#include "sdfg/passes/symbolic/symbol_promotion.h"
#include "sdfg/reordering/passes/component_distribution.h"
#include "sdfg/reordering/passes/perfect_loop_distribution.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/types/scalar.h"
#include "sdfg/users/users.h"
#include "sdfg/visitor/structured_sdfg_visitor.h"

namespace sdfg {
namespace einsum {

bool EinsumClusterDetectionPass::
    run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    EinsumDetection detector(analysis_manager);
    detector.run(builder.subject().root());
    auto& users = analysis_manager.get<users::Users>();
    std::unordered_set<const EinsumCluster*> shared_intermediates;
    for (auto& found : detector.einsums()) {
        for (auto* consumed : found->consumed_nodes) {
            auto* access = dynamic_cast<data_flow::AccessNode*>(consumed);
            if (!access) {
                continue;
            }
            // Local dataflow degree does not account for reads in other blocks.
            if (builder.subject().is_argument(access->data())) {
                shared_intermediates.insert(found.get());
            }
            for (auto* user : users.uses(access->data())) {
                if (user->element() != access) {
                    shared_intermediates.insert(found.get());
                }
            }
        }
    }
    Einsum2Tensor replacer;
    bool applied = false;
    for (auto& found : detector.einsums()) {
        if (shared_intermediates.contains(found.get()) || !replacer.can_be_applied(*found)) {
            continue;
        }
        applied |= replace_einsum_cluster(builder, *found, replacer).applied;
    }
    if (applied) {
        analysis_manager.invalidate_all();
    }
    return applied;
}

EinsumExpansion::EinsumExpansion(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager)
    : visitor::StructuredSDFGVisitor(builder, analysis_manager) {
}

bool EinsumExpansion::accept(structured_control_flow::Block& node) {
    auto& dataflow = node.dataflow();

    bool applied = false;
    for (auto* library_node : dataflow.library_nodes()) {
        if (library_node->implementation_type() != data_flow::ImplementationType_NONE) {
            continue;
        }

        if (library_node->code() == LibraryNodeType_Einsum) {
            auto enode = dynamic_cast<einsum::EinsumNode*>(library_node);
            if (enode->expand(this->builder_, this->analysis_manager_)) {
                return true;
            }
        }
    }
    return applied;
}

bool lift_contractions(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    passes::SymbolPromotion symbol_promotion;
    bool changed = symbol_promotion.run(builder, analysis_manager);

    passes::Pipeline dataflow_simplification = passes::Pipeline::dataflow_simplification(true);
    changed |= dataflow_simplification.run(builder, analysis_manager);

    // Statements sharing a loop with a contraction, e.g. the zero fill of its result, block detection.
    passes::Pipeline distribution("EinsumLoopDistribution");
    distribution.register_pass<loops::LoopBranchFoldingPass>();
    distribution.register_pass<loops::BranchLoopSplitPass>();
    distribution.register_pass<reordering::PerfectLoopDistributionPass>();
    distribution.register_pass<reordering::ComponentDistributionPass>();
    changed |= distribution.run(builder, analysis_manager);
    analysis_manager.invalidate_all();

    EinsumClusterDetectionPass detection;
    changed |= detection.run(builder, analysis_manager);
    return changed;
}

} // namespace einsum
} // namespace sdfg
