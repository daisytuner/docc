#include "sdfg/scheduling/target_scheduling.h"

#include <gtest/gtest.h>

#include "sdfg/data_flow/library_nodes/mpi_node.h"
#include "sdfg/structured_control_flow/for.h"
#include "sdfg/types/function.h"
#include "sdfg/types/scalar.h"

#include <optional>
#include <string>
#include <vector>

using namespace sdfg;

namespace {

std::vector<std::string> steps;

class StepSDFGScheduler : public passes::scheduler::SDFGScheduler {
public:
    bool schedule(builder::StructuredSDFGBuilder&, analysis::AnalysisManager&) override {
        steps.push_back("sdfg_scheduler");
        return false;
    }
};

class StepLoopScheduler : public passes::scheduler::LoopScheduler {
public:
    passes::scheduler::SchedulerAction find(
        builder::StructuredSDFGBuilder&, analysis::AnalysisManager&, structured_control_flow::StructuredLoop&, bool
    ) override {
        return passes::scheduler::NEXT;
    }
    passes::scheduler::SchedulerAction
    find(builder::StructuredSDFGBuilder&, analysis::AnalysisManager&, structured_control_flow::While&, bool) override {
        return passes::scheduler::NEXT;
    }
    bool can_apply_schedule(
        builder::StructuredSDFGBuilder&, analysis::AnalysisManager&, structured_control_flow::StructuredLoop&, bool
    ) override {
        return false;
    }
    void apply_schedule(
        builder::StructuredSDFGBuilder&, analysis::AnalysisManager&, structured_control_flow::StructuredLoop&, bool
    ) override {
    }
    bool post_schedule(
        builder::StructuredSDFGBuilder&,
        analysis::AnalysisManager&,
        std::vector<structured_control_flow::StructuredLoop*>&
    ) override {
        steps.push_back("loop_scheduler");
        return false;
    }
    std::unordered_set<structured_control_flow::ScheduleTypeCategory> compatible_types() override {
        return {structured_control_flow::ScheduleTypeCategory::None};
    }
};

class StepRemoteTuning : public passes::Pass {
public:
    std::string name() override {
        return "StepRemoteTuning";
    }
    bool run_pass(builder::StructuredSDFGBuilder&, analysis::AnalysisManager&) override {
        steps.push_back("remote_tuning");
        return false;
    }
};

docc::target::DoccTarget step_target = {
    .short_name = "steps",
    .apply_sched_time_mapping =
        [](builder::StructuredSDFGBuilder&, analysis::AnalysisManager&, const docc::target::TargetOptions&) -> bool {
        steps.push_back("mapping");
        return false;
    },
    .scheduling = {
        .create_sdfg_scheduler =
            [](const docc::target::TargetOptions&) -> std::unique_ptr<passes::scheduler::SDFGScheduler> {
            return std::make_unique<StepSDFGScheduler>();
        },
        .create_loop_schedulers =
            [](const docc::target::TargetOptions&) -> std::vector<std::shared_ptr<passes::scheduler::LoopScheduler>> {
            return {std::make_shared<StepLoopScheduler>()};
        }
    }
};

} // namespace

TEST(TargetSchedulingTest, RunsStepsInPipelineOrder) {
    auto context = plugins::Context::global_context();
    context.add_target(&step_target);
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    analysis::AnalysisManager analysis_manager(builder.subject());

    steps.clear();
    scheduling::ScheduleConfig config{
        .on_normal_form =
            [](const StructuredSDFG&) {
                steps.push_back("normal_form");
            },
        .remote_tuning =
            []() {
                return std::make_unique<StepRemoteTuning>();
            }
    };
    scheduling::schedule(context, builder, analysis_manager, {.target = "steps"}, config);
    EXPECT_EQ(
        steps, (std::vector<std::string>{"sdfg_scheduler", "normal_form", "mapping", "remote_tuning", "loop_scheduler"})
    );

    steps.clear();
    scheduling::schedule(context, builder, analysis_manager, {.target = "steps"}, {.schedule_loops = false});
    EXPECT_EQ(steps, (std::vector<std::string>{"sdfg_scheduler", "mapping"}));
}

TEST(TargetSchedulingTest, WithoutNormalizationSkipsTheTargetsSDFGScheduler) {
    auto context = plugins::Context::global_context();
    context.add_target(&step_target);
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    analysis::AnalysisManager analysis_manager(builder.subject());

    steps.clear();
    scheduling::schedule(context, builder, analysis_manager, {.target = "steps"}, {.normalize = false});
    EXPECT_EQ(steps, (std::vector<std::string>{"mapping", "loop_scheduler"}));
}

TEST(TargetSchedulingTest, UnrollsTheLoopsOfTheTargetsPolicyBeforeItsSDFGScheduler) {
    auto context = plugins::Context::global_context();
    docc::target::DoccTarget unrolling_target = step_target;
    unrolling_target.short_name = "unrolling_steps";
    unrolling_target.scheduling.unroll =
        [](builder::StructuredSDFGBuilder&, analysis::AnalysisManager&, structured_control_flow::StructuredLoop& loop) {
            return loop.indvar()->get_name() == "i";
        };
    unrolling_target.scheduling.max_unroll = 4;
    context.add_target(&unrolling_target);
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    types::Scalar index(types::PrimitiveType::Int64);
    auto& root = builder.subject().root();
    for (auto* counter : {"i", "j"}) {
        builder.add_container(counter, index);
        auto indvar = symbolic::symbol(counter);
        auto& loop = builder.add_for(
            root,
            indvar,
            symbolic::Lt(indvar, symbolic::integer(2)),
            symbolic::zero(),
            symbolic::add(indvar, symbolic::one())
        );
        builder.add_block(loop.root());
    }
    analysis::AnalysisManager analysis_manager(builder.subject());

    scheduling::schedule(context, builder, analysis_manager, {.target = "unrolling_steps"}, {.normalize = false});
    EXPECT_EQ(root.size(), 2);
    scheduling::schedule(context, builder, analysis_manager, {.target = "unrolling_steps"});
    ASSERT_EQ(root.size(), 3);
    EXPECT_NE(dynamic_cast<structured_control_flow::For*>(&root.at(2)), nullptr);
}

TEST(TargetSchedulingTest, UnknownTargetThrows) {
    auto context = plugins::Context::global_context();
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    analysis::AnalysisManager analysis_manager(builder.subject());

    EXPECT_THROW(scheduling::schedule(context, builder, analysis_manager, {.target = "unknown"}), std::invalid_argument);
}

TEST(TargetSchedulingTest, TargetWithoutSchedulingIsRejected) {
    auto context = plugins::Context::global_context();
    docc::target::DoccTarget target = {.short_name = "incomplete"};

    EXPECT_THROW(context.add_target(&target), std::invalid_argument);
    EXPECT_EQ(context.get_target_handler("incomplete"), nullptr);
}

TEST(TargetSchedulingTest, UnrollsOnlyTheComputeLoopsAroundMPI) {
    auto context = plugins::Context::global_context();
    auto target = step_target;
    target.short_name = "mpi_unrolling";
    target.scheduling.unroll = [](auto&, auto&, auto&) {
        return true;
    };
    target.scheduling.max_unroll = 4;
    context.add_target(&target);
    builder::StructuredSDFGBuilder builder("mpi_caller", FunctionType_CPU);
    types::Scalar integer(types::PrimitiveType::Int32);
    types::Function barrier(integer);
    barrier.add_param(integer);
    builder.add_external("MPI_Barrier", barrier, LinkageType_External);
    builder.add_container("comm", integer, true, false);
    builder.add_container("rc", integer);
    auto& root = builder.subject().root();
    for (std::string counter : {"i", "j", "k"}) {
        builder.add_container(counter, types::Scalar(types::PrimitiveType::Int64));
        auto iv = symbolic::symbol(counter);
        auto& loop = builder.add_for(
            root, iv, symbolic::Lt(iv, symbolic::integer(2)), symbolic::zero(), symbolic::add(iv, symbolic::one())
        );
        auto& block = builder.add_block(loop.root());
        if (counter == "j") {
            auto& comm = builder.add_access(block, "comm");
            auto& rc = builder.add_access(block, "rc");
            auto& node = builder.add_library_node<data_flow::MPINode>(
                block, {}, "MPI_Barrier", std::vector<std::string>{"out"}, std::vector<std::string>{"in"}
            );
            builder.add_computational_memlet(block, comm, node, "in", {}, integer);
            builder.add_computational_memlet(block, node, "out", rc, {}, integer);
        }
    }
    analysis::AnalysisManager analyses(builder.subject());
    EXPECT_TRUE(scheduling::schedule(context, builder, analyses, {.target = "mpi_unrolling"}));
    builder.subject().validate();
    ASSERT_EQ(root.size(), 5u);
    auto* middle = dynamic_cast<structured_control_flow::For*>(&root.at(2));
    ASSERT_NE(middle, nullptr);
    EXPECT_TRUE(data_flow::contains_blocking_mpi(*middle));
    EXPECT_EQ(middle->indvar()->get_name(), "j");
}
