#pragma once

#include "sdfg/passes/scheduler/loop_scheduler.h"

namespace docc::target::omp {

class OMPScheduler : public sdfg::passes::scheduler::LoopScheduler {
public:
    sdfg::passes::scheduler::SchedulerAction find(
        sdfg::builder::StructuredSDFGBuilder& builder,
        sdfg::analysis::AnalysisManager& analysis_manager,
        sdfg::structured_control_flow::StructuredLoop& loop,
        bool offload_unknown_sizes = false
    ) override;

    sdfg::passes::scheduler::SchedulerAction find(
        sdfg::builder::StructuredSDFGBuilder& builder,
        sdfg::analysis::AnalysisManager& analysis_manager,
        sdfg::structured_control_flow::While& loop,
        bool offload_unknown_sizes = false
    ) override;

    bool can_apply_schedule(
        sdfg::builder::StructuredSDFGBuilder& builder,
        sdfg::analysis::AnalysisManager& analysis_manager,
        sdfg::structured_control_flow::StructuredLoop& loop,
        bool offload_unknown_sizes = false
    ) override;

    void apply_schedule(
        sdfg::builder::StructuredSDFGBuilder& builder,
        sdfg::analysis::AnalysisManager& analysis_manager,
        sdfg::structured_control_flow::StructuredLoop& loop,
        bool offload_unknown_sizes = false
    ) override;

    void pre_schedule(
        sdfg::builder::StructuredSDFGBuilder& builder,
        sdfg::analysis::AnalysisManager& analysis_manager,
        std::vector<sdfg::structured_control_flow::StructuredLoop*>& applicable_loops
    ) override;

    bool post_schedule(
        sdfg::builder::StructuredSDFGBuilder& builder,
        sdfg::analysis::AnalysisManager& analysis_manager,
        std::vector<sdfg::structured_control_flow::StructuredLoop*>& scheduled_loops
    ) override;

    static std::string target() {
        return "openmp";
    };

    std::unordered_set<sdfg::structured_control_flow::ScheduleTypeCategory> compatible_types() override;
};

} // namespace docc::target::omp
