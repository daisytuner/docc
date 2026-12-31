#include "sdfg/scheduling/target_scheduling.h"

#include <stdexcept>

#include "sdfg/analysis/loop_analysis.h"
#include "sdfg/cutouts/cutouts.h"
#include "sdfg/data_flow/library_nodes/mpi_node.h"

#include "sdfg/loops/passes/loop_unroll_pass.h"
#include "sdfg/scheduling/loops/loop_scheduling_pass.h"
#include "sdfg/scheduling/sdfg/passthrough_scheduler.h"

namespace sdfg {
namespace scheduling {

bool schedule(
    const plugins::Context& context,
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    const docc::target::TargetOptions& options,
    const ScheduleConfig& config
) {
    auto* target = context.get_target_handler(options.target);
    if (target == nullptr) {
        throw std::invalid_argument("Unknown target '" + options.target + "'");
    }

    bool changed = false;
    if (data_flow::contains_blocking_mpi(builder.subject())) {
        // Only hand isolated compute nests to nonlocal schedulers. Cutouts
        // preserve live inputs and outputs, including scalar references.
        // Collect IDs first because applying a schedule invalidates analyses.
        std::vector<ElementId> regions;
        auto& loops = analysis_manager.get<analysis::LoopAnalysis>();
        for (auto* loop : loops.loops()) {
            if (loops.loop_info(loop).has_side_effects) {
                continue;
            }
            if (!dyn_cast<structured_control_flow::StructuredLoop*>(loop)) {
                continue;
            }
            // While loops are not standalone scheduling candidates. Look
            // through them for an enclosing compute nest already selected.
            auto* parent = loops.parent_loop(loop);
            while (parent && !dyn_cast<structured_control_flow::StructuredLoop*>(parent)) {
                parent = loops.parent_loop(parent);
            }
            if (!parent || loops.loop_info(parent).has_side_effects) {
                regions.push_back(loop->element_id());
            }
        }
        auto local_config = config;
        local_config.on_normal_form = {};
        local_config.recorder = nullptr;
        local_config.report = nullptr;
        for (auto id : regions) {
            auto* node = dynamic_cast<structured_control_flow::ControlFlowNode*>(builder.find_element_by_id(id));
            if (!node || data_flow::contains_blocking_mpi(*node)) {
                continue;
            }
            auto region = util::cutout(builder.subject(), analysis_manager, *node);
            builder::StructuredSDFGBuilder local(*region);
            analysis::AnalysisManager analyses(*region);
            if (schedule(context, local, analyses, options, local_config)) {
                util::apply_cutout(builder, id, *region);
                analysis_manager.invalidate_all();
                changed = true;
            }
        }
        if (config.on_normal_form) {
            config.on_normal_form(builder.subject());
        }
        return changed;
    }
    if (config.normalize && target->scheduling.unroll) {
        changed |= ::sdfg::loops::LoopUnrollPass(target->scheduling.unroll, target->scheduling.max_unroll)
                       .run(builder, analysis_manager);
    }
    std::unique_ptr<passes::scheduler::SDFGScheduler> sdfg_scheduler =
        config.normalize ? target->scheduling.create_sdfg_scheduler(options)
                         : std::make_unique<sdfg::PassthroughScheduler>();
    changed |= sdfg_scheduler->schedule(builder, analysis_manager);
    if (config.on_normal_form) {
        config.on_normal_form(builder.subject());
    }

    if (target->apply_sched_time_mapping) {
        changed |= target->apply_sched_time_mapping(builder, analysis_manager, options);
    }

    if (config.remote_tuning) {
        changed |= config.remote_tuning()->run(builder, analysis_manager);
    }

    if (!config.schedule_loops) {
        return changed;
    }

    auto loop_schedulers = target->scheduling.create_loop_schedulers(options);
    std::vector<passes::scheduler::LoopScheduler*> schedulers;
    for (auto& loop_scheduler : loop_schedulers) {
        schedulers.push_back(loop_scheduler.get());
    }
    loops::LoopSchedulingPass loop_scheduling_pass(schedulers, config.report, config.offload_unknown_sizes);
    loop_scheduling_pass.set_recorder(config.recorder);
    changed |= loop_scheduling_pass.run(builder, analysis_manager);
    return changed;
}

} // namespace scheduling
} // namespace sdfg
