#pragma once

#include <string>
#include <unordered_set>
#include <vector>

#include <sdfg/passes/scheduler/loop_scheduler.h>


namespace docc::target::axelera::scheduling {

using namespace sdfg;

/**
 * Maps innermost elementwise maps and reductions, and maps over rows of them, onto Axelera datapaths (see
 * transformations::AxeleraTransform, which it applies through the recorder as docc's offload schedulers do). Maps that
 * fusion filled with several steps over the same rows get one map per step (see distribute_rows), maps streaming more
 * arrays than a datapath can are split (see split_streams), and dense nests of maps are flattened into one map (see
 * transformations::flatten_dense_nest). The steps of the programs the scheduler's realize staged run as datapaths
 * within their tiles, or on the MVM (see einsum::MvmEinsumTransform). Afterwards, post_schedule realizes the rest of
 * the plan with the passes in axelera::passes, once each: the programs of steps the plan fuses merge
 * (ProgramFusionPass), passes over the same rows run as one datapath per row (RowFusionPass), and the buffers steps
 * hand each other move to L2 (L2PlacementPass).
 */
/**
 * The stages that realize the plan, all of them by default, as the target runs them. Unit tests switch some off to
 * check the others in isolation; no user option does.
 */
struct Stages {
    /// The steps the plan fuses share an AI-core program (see passes::ProgramFusionPass).
    bool fuse_programs = true;
    /// Consecutive passes over the same rows of a program run as one datapath per row (see
    /// passes::RowFusionPass).
    bool fuse_rows = true;
    /// The buffers steps hand each other move to L2 (see passes::L2PlacementPass).
    bool l2_handoffs = true;
    /// The cores' RISC-V replays the loops of programs that differ between iterations only in where their tiles are
    /// copied from and to (see LoopScheduler::schedule_replays).
    bool replay_tiles = true;
};

class LoopScheduler : public sdfg::passes::scheduler::LoopScheduler {
    Stages stages_;

public:
    explicit LoopScheduler(Stages stages = {}) : stages_(stages) {
    }

    sdfg::passes::scheduler::SchedulerAction find(
        builder::StructuredSDFGBuilder& builder,
        sdfg::analysis::AnalysisManager& analysis_manager,
        structured_control_flow::StructuredLoop& loop,
        bool offload_unknown_sizes = false
    ) override;

    sdfg::passes::scheduler::SchedulerAction find(
        builder::StructuredSDFGBuilder& builder,
        sdfg::analysis::AnalysisManager& analysis_manager,
        structured_control_flow::While& loop,
        bool offload_unknown_sizes = false
    ) override;

    void pre_schedule(
        builder::StructuredSDFGBuilder& builder,
        sdfg::analysis::AnalysisManager& analysis_manager,
        std::vector<structured_control_flow::StructuredLoop*>& applicable_loops
    ) override;

    /// Splits @p applicable_loops into the steps datapaths run: initializations folded into their reductions, a map
    /// per step over the same rows, row epilogues fused back, streams split, and dense nests flattened where staging
    /// cannot tile them. @p applicable_loops becomes the steps.
    void split_steps(
        builder::StructuredSDFGBuilder& builder,
        sdfg::analysis::AnalysisManager& analysis_manager,
        std::vector<structured_control_flow::StructuredLoop*>& applicable_loops
    );

    bool can_apply_schedule(
        builder::StructuredSDFGBuilder& builder,
        sdfg::analysis::AnalysisManager& analysis_manager,
        structured_control_flow::StructuredLoop& loop,
        bool offload_unknown_sizes = false
    ) override;

    void apply_schedule(
        builder::StructuredSDFGBuilder& builder,
        sdfg::analysis::AnalysisManager& analysis_manager,
        structured_control_flow::StructuredLoop& loop,
        bool offload_unknown_sizes = false
    ) override;

    /// Merges the AI-core programs of steps the plan fuses and moves handoffs to L2.
    /**
     * Gives the cores to replay each loop inside a program whose iterations differ only in where the tiles their
     * copies move between DDR or L2 and L1 lie (see ScheduleType_AxeleraReplay): a sequential loop of a constant count
     * whose counter only offsets the global side of tile copies, affinely, and neither bounds a ragged tile nor
     * reaches any other node. Its body is then emitted once.
     * @return whether it scheduled any loop
     */
    static bool schedule_replays(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager);

    bool post_schedule(
        builder::StructuredSDFGBuilder& builder,
        sdfg::analysis::AnalysisManager& analysis_manager,
        std::vector<structured_control_flow::StructuredLoop*>& scheduled_loops
    ) override;

    static std::string target() {
        return "axelera";
    }

    std::unordered_set<structured_control_flow::ScheduleTypeCategory> compatible_types() override;
};

} // namespace docc::target::axelera::scheduling
