#include "sdfg/scheduling/target_scheduling.h"

#include <stdexcept>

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
        // The remote side normalizes whatever the client did not.
        bool remote_normalize = !config.normalize || target->scheduling.remote_normalization;
        changed |= config.remote_tuning(remote_normalize)->run(builder, analysis_manager);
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
