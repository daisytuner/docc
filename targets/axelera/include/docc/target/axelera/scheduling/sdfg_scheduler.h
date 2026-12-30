#pragma once

#include <set>
#include <string>

#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/scheduling/sdfg/remote_sdfg_scheduler.h>

namespace docc::target::axelera::scheduling {

using namespace sdfg;

/**
 * The Axelera target's SDFG scheduler (see docc::target::TargetScheduling), which runs before its sched-time mapping
 * and docc's loop scheduling. It runs once each, in order:
 *
 * 1. Normal form (NormalFormPass): rewrites that decide nothing, so that the later phases see statements over
 *    box domains with affine accesses.
 * 2. Layout (passes::LaneLayoutPass): which loop of each nest runs along the lanes, and the containers' layouts that
 *    follow from it, with the transposes they cost.
 * 3. Plan: the schedule of the program over the L1s of the AI cores axelera.num_cores enables, with stencils on one
 *    core (see legality::stencil_obstacle), recorded in the SDFG. The Int8 MatMuls stay library nodes; only the copy
 * the scheduler plans sees them as loops (see lower_for_planning).
 *
 * The plan comes from the planning endpoint (see sdfg::scheduling::planning_rpc_context); realize() then cuts and
 * stages the steps on the recorded schedule's grids with docc's transformations,
 * LoopScheduler maps the steps in each staged tile onto the MVM and datapaths, and the
 * remaining nests onto streaming datapaths (pre_schedule, apply), and the post-scheduling phase merges and places the
 * programs (post_schedule).
 */
class SDFGScheduler : public sdfg::scheduling::sdfg::RemoteSDFGScheduler {
public:
    /// Requests plans from the planning endpoint sdfg::scheduling::planning_rpc_context configures.
    SDFGScheduler() : RemoteSDFGScheduler(sdfg::scheduling::planning_rpc_context()) {
    }

protected:
    bool normalize(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;

    /// Realizes the plan, then splits the nests that fusing its steps left writing several arrays again: a datapath, or
    /// a neighborhood's halo schedule, stores one output.
    bool realize(
        builder::StructuredSDFGBuilder& builder,
        sdfg::analysis::AnalysisManager& analysis_manager,
        const sdfg::scheduling::SDFGSchedule& schedule
    ) const override;

    std::optional<sdfg::scheduling::machine_model::MachineModel>
    processor(const sdfg::analysis::AnalysisManager& analysis_manager) const override;

    void refine(
        builder::StructuredSDFGBuilder& builder,
        sdfg::analysis::AnalysisManager& analysis_manager,
        sdfg::scheduling::SDFGSchedule& schedule
    ) const override;

    std::set<std::string> lower_for_planning(builder::StructuredSDFGBuilder& copy, const Expand& expand) const override;

    /// An AI core moves a result per row, a vector indexed by a loop that also runs over the rows of a matrix, as a
    /// PWORD of its own: each element of such a vector moves at PWORD_LANES times its size.
    std::unordered_map<std::string, std::int64_t> element_bytes(StructuredSDFG& copy) const override;

    /// The outputs of the stencils, which run their halo schedule on one core (see legality::stencil_obstacle).
    std::set<std::string> one_processor(StructuredSDFG& copy) const override;

    /// A core's program replays the body of a sequential loop as the same tasks in every iteration.
    bool replays_loops() const override {
        return true;
    }

    /// Subgraphs keep all the cores axelera.num_cores enables where they can, so that the option chooses them.
    bool all_processors() const override {
        return true;
    }

    /// The constant arguments (axelera.constant_arguments), such as prepared weights: the codegen stores each tile
    /// after tile when its accesses all read tiles of one shape, so the cores load their blocks of it in single runs.
    std::set<std::string> laid_out(const StructuredSDFG& copy) const override;

    /// The staging budget of L1 (see Arch::staging_budget): the rest holds the partials and the other steps of a
    /// program.
    std::int64_t tile_bytes(const sdfg::scheduling::ScheduleLevel& level) const override;

    /// Runs the cores' blocks as an AI-core program.
    void parallelize(
        builder::StructuredSDFGBuilder& builder,
        structured_control_flow::Map& blocks,
        const sdfg::scheduling::ScheduleLevel& level
    ) const override;

    /// The AI cores' memory of @p level's tier (see TileTarget::tier_storage).
    std::optional<types::StorageType> staging_storage(const sdfg::scheduling::ScheduleLevel& level) const override;
};

} // namespace docc::target::axelera::scheduling
