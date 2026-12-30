#include "sdfg/simplification/simplification.h"

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/code_motion/code_motion.h"
#include "sdfg/fp_math/passes/fma_fusion.h"
#include "sdfg/fp_math/passes/reciprocal_math.h"
#include "sdfg/loops/passes/loop_normal_form.h"
#include "sdfg/parallelization/passes/auto_parallelization.h"
#include "sdfg/passes/dataflow/dead_data_elimination.h"
#include "sdfg/passes/dataflow/tasklet_fusion.h"
#include "sdfg/passes/memory/scalar_replacement.h"
#include "sdfg/passes/pipeline.h"
#include "sdfg/passes/redundant_load_elimination_pass.h"
#include "sdfg/passes/structured_control_flow/block_fusion.h"
#include "sdfg/passes/structured_control_flow/common_assignment_elimination.h"
#include "sdfg/passes/structured_control_flow/condition_elimination.h"
#include "sdfg/passes/structured_control_flow/pointer_evolution.h"
#include "sdfg/passes/structured_control_flow/while_to_for_conversion.h"
#include "sdfg/passes/symbolic/symbol_evolution.h"
#include "sdfg/passes/symbolic/symbol_promotion.h"
#include "sdfg/passes/symbolic/symbol_propagation.h"
#include "sdfg/plugins/plugins.h"
#include "sdfg/plugins/targets.h"
#include "sdfg/reordering/passes/loop_fusion/loop_fusion_pass.h"
#include "sdfg/reordering/reordering.h"

namespace sdfg {
namespace simplification {

bool simplify(
    const plugins::Context& context,
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    const docc::target::TargetOptions& options,
    const SimplifyConfig& config
) {
    bool changed = false;

    // Optimization Pipelines
    sdfg::passes::Pipeline dataflow_simplification = sdfg::passes::Pipeline::dataflow_simplification();
    sdfg::passes::Pipeline symbolic_simplification = sdfg::passes::Pipeline::symbolic_simplification();
    sdfg::passes::Pipeline dce = sdfg::passes::Pipeline::dead_code_elimination();
    sdfg::passes::Pipeline memlet_combine = sdfg::passes::Pipeline::memlet_combine();
    sdfg::passes::Pipeline ce = sdfg::passes::Pipeline::constant_elimination();
    sdfg::passes::DeadDataElimination dde;
    sdfg::passes::SymbolPropagation symbol_propagation_pass;

    // Promote tasklets into symbolic assignments
    sdfg::passes::SymbolPromotion symbol_promotion_pass;
    changed |= symbol_promotion_pass.run(builder, analysis_manager);

    // Minimize SDFG by fusing blocks, tasklets and sequences
    changed |= dataflow_simplification.run(builder, analysis_manager);
    changed |= dde.run(builder, analysis_manager);
    changed |= dce.run(builder, analysis_manager);
    if (config.use_const_elimination) {
        changed |= ce.run(builder, analysis_manager);
    }

    // Minimize SDFG by fusing symbolic expressions
    changed |= symbolic_simplification.run(builder, analysis_manager);
    changed |= dde.run(builder, analysis_manager);
    changed |= dce.run(builder, analysis_manager);
    if (config.use_const_elimination) {
        changed |= ce.run(builder, analysis_manager);
    }

    /***** Structured Loops *****/

    // Unify continue/break inside branches
    {
        sdfg::passes::CommonAssignmentElimination common_assignment_elimination;
        bool applies = false;
        do {
            applies = false;
            applies |= common_assignment_elimination.run(builder, analysis_manager);
            changed |= applies;
        } while (applies);
        changed |= dde.run(builder, analysis_manager);
        changed |= dce.run(builder, analysis_manager);
        if (config.use_const_elimination) {
            changed |= ce.run(builder, analysis_manager);
        }
        changed |= symbolic_simplification.run(builder, analysis_manager);
    }

    // Convert loops into structured loops
    sdfg::passes::WhileToForConversion for_conversion_pass;
    changed |= for_conversion_pass.run(builder, analysis_manager);

    // Propagate for simpler indvar usage
    changed |= symbol_propagation_pass.run(builder, analysis_manager);

    // Eliminate redundant branches
    {
        bool applies = false;
        sdfg::passes::ConditionEliminationPass condition_elimination_pass;
        do {
            applies = false;
            applies |= condition_elimination_pass.run(builder, analysis_manager);
            changed |= applies;
        } while (applies);
    }

    // Normalize loop condition and update (run twice)
    sdfg::loops::LoopNormalFormPass loop_normalization_pass;
    changed |= loop_normalization_pass.run(builder, analysis_manager);

    // Dead code elimination
    changed |= symbol_propagation_pass.run(builder, analysis_manager);
    changed |= dde.run(builder, analysis_manager);
    changed |= dce.run(builder, analysis_manager);
    if (config.use_const_elimination) {
        changed |= ce.run(builder, analysis_manager);
    }

    if (config.run_symbol_evolution) {
        // Eliminate symbols correlated to loop iterators
        sdfg::passes::SymbolEvolution symbol_evolution_pass;
        changed |= symbol_evolution_pass.run(builder, analysis_manager);
        changed |= symbol_propagation_pass.run(builder, analysis_manager);
        changed |= dde.run(builder, analysis_manager);
        changed |= dce.run(builder, analysis_manager);
        if (config.use_const_elimination) {
            changed |= ce.run(builder, analysis_manager);
        }
    }


    /***** Data Parallelism *****/

    // Combine address calculations in memlets
    changed |= memlet_combine.run(builder, analysis_manager);

    // Replace small heap allocations with scalars, now that views of them are folded into their memlets, and fold the
    // copies of the new scalars, such as a selector loaded through one, into the symbols they are
    sdfg::passes::ScalarReplacement scalar_replacement_pass;
    if (scalar_replacement_pass.run(builder, analysis_manager)) {
        changed |= true;
        changed |= symbol_promotion_pass.run(builder, analysis_manager);
        changed |= symbol_propagation_pass.run(builder, analysis_manager);
        changed |= dde.run(builder, analysis_manager);
        changed |= dce.run(builder, analysis_manager);
    }

    // Move code out of loops where possible
    auto code_motion = sdfg::code_motion::pipeline();
    changed |= code_motion.run(builder, analysis_manager);

    // Convert pointer-based iterators to indvar usage
    sdfg::passes::PointerEvolution pointer_evolution_pass;
    changed |= pointer_evolution_pass.run(builder, analysis_manager);
    changed |= loop_normalization_pass.run(builder, analysis_manager);

    // Dead code elimination
    changed |= symbol_propagation_pass.run(builder, analysis_manager);
    changed |= dce.run(builder, analysis_manager);
    changed |= dde.run(builder, analysis_manager);
    if (config.use_const_elimination) {
        changed |= ce.run(builder, analysis_manager);
    }

    // Convert for loops into maps and reductions
    sdfg::parallelization::AutoParallelization map_conversion_pass;
    changed |= map_conversion_pass.run(builder, analysis_manager);

    // Move code out of maps where possible
    changed |= code_motion.run(builder, analysis_manager);

    // Dead code elimination
    changed |= dde.run(builder, analysis_manager);
    changed |= dce.run(builder, analysis_manager);
    if (config.use_const_elimination) {
        changed |= ce.run(builder, analysis_manager);
    }
    changed |= dataflow_simplification.run(builder, analysis_manager);

    if (options.use_new_fusion_in_simplify) {
        if (config.on_pre_new_fusion) {
            config.on_pre_new_fusion(builder.subject());
        }

        // New Map Fusion, simpler than previous, but what it can do should be cheaper to do
        sdfg::reordering::loop_fusion::LoopFusionPass map_fusion_by_domain_pass({.allow_init_hoist = false});
        changed |= map_fusion_by_domain_pass.run(builder, analysis_manager);

        if (config.on_post_new_fusion) {
            config.on_post_new_fusion(builder.subject());
        }

        // Cleanup of artifacts of MapFusion
        changed |= dde.run(builder, analysis_manager);
        changed |= dce.run(builder, analysis_manager);
        if (config.use_const_elimination) {
            changed |= ce.run(builder, analysis_manager);
        }
        sdfg::passes::Pipeline block_fusion("BlockFusion");
        block_fusion.register_pass<sdfg::passes::BlockFusionPass>();
        changed |= block_fusion.run(builder, analysis_manager);

        sdfg::passes::RedundantLoadEliminationPass rle;
        changed |= rle.run(builder, analysis_manager);
        changed |= dde.run(builder, analysis_manager);
        if (config.use_const_elimination) {
            changed |= ce.run(builder, analysis_manager);
        }
        sdfg::passes::TaskletFusionPass task_fuse_pass;
        changed |= task_fuse_pass.run(builder, analysis_manager);
    }

    if (config.run_old_map_fusion) {
        // Fuse maps (no init-into-reduction hoisting in simplify)
        auto map_fusion = sdfg::reordering::map_fusion(false, false);
        changed |= map_fusion.run(builder, analysis_manager);

        // Fusion places producers inside their consumers' loops, and its clean-up removes the temporaries between them:
        // code that does not depend on a loop may move out of it now
        changed |= code_motion.run(builder, analysis_manager);

        // Fuse multiplications feeding additions into FMAs, or split all FMAs, as the user or the target chooses
        auto* target = context.get_target_handler(options.target);
        changed |= sdfg::fp_math::fuse_fmas(builder, analysis_manager, options, target);
        // Divide by reciprocals, as the user or the target chooses
        changed |= sdfg::fp_math::reciprocal_math(builder, analysis_manager, options, target);
    }

    return changed;
}

} // namespace simplification
} // namespace sdfg
