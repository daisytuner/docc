#pragma once

/**
 * @file remote_sdfg_scheduler.h
 * @brief Schedules a whole SDFG on a plan a planning service makes (see PlanningRequest): which steps run together as
 *        a subgraph, and how each subgraph distributes and tiles what it writes over the processors that own a level
 *        of the machine's fast memories.
 */

#include "sdfg/tiles/transformations/overlapped_tiling.h"
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "sdfg/analysis/analysis.h"
#include "sdfg/data_flow/library_nodes/math/math_node.h"
#include "sdfg/passes/rpc/rpc_context.h"
#include "sdfg/passes/scheduler/sdfg_scheduler.h"
#include "sdfg/scheduling/machine_model/machine_model.h"
#include "sdfg/scheduling/sdfg/sdfg_schedule.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/structured_sdfg.h"
#include "sdfg/types/type.h"

namespace sdfg {
namespace scheduling {

/**
 * @brief What a planning service plans: a copy of the SDFG as the target lowers it for planning, the machine and the
 *        target's constraints. It is all data, sent as JSON (see to_json).
 *
 * The service answers with an SDFGSchedule whose subgraphs name the steps of the SDFG it is realized on (see origins),
 * whose properties name that SDFG's loops and whose placement names the transients its subgraphs hand on in fast
 * memory (see sdfg_schedule.schema.json).
 */
struct PlanningRequest {
    /// The version of the JSON format this docc writes; from_json rejects newer ones.
    static constexpr int VERSION = 1;

    /// The SDFG to plan, with the library nodes the target lowers for planning expanded into loops. Its nodes keep the
    /// element ids of the SDFG the schedule is realized on; those an expansion adds are new.
    std::unique_ptr<StructuredSDFG> sdfg;
    /// Per step of @ref sdfg, the children of its sequences, by element id: the step of the SDFG it is part of. A step
    /// expanding a library node put in its block's place maps to the block.
    std::unordered_map<size_t, size_t> origins;
    /// The machine to plan for.
    machine_model::MachineModel model;
    /// The levels of the machine's memory hierarchy the schedule plans over (see levels_of).
    std::vector<ScheduleLevel> levels;
    /// Per level, the bytes of its memory a processor's tiles may take, the rest left for buffering.
    std::vector<std::int64_t> tile_bytes;
    /// Containers no subgraph may keep in fast memory, such as those a unit outside the processors accesses.
    std::set<std::string> in_memory;
    /// Containers the target stores tile after tile in the blocks and tiles the plan moves, such as constant weights
    /// it lays out before they are uploaded, so that moving one is a single run.
    std::set<std::string> laid_out;
    /// The bytes per element of the containers that move at another size than their element type's.
    std::unordered_map<std::string, std::int64_t> element_bytes;
    /// Whether subgraphs keep all processors where they can.
    bool all_processors = false;
    /// Containers the steps that write them run on one processor, such as the target's stencils: no other processor
    /// writes what they read, so their subgraphs may keep a time loop inside their blocks.
    std::set<std::string> one_processor;

    nlohmann::json to_json() const;
    static PlanningRequest from_json(const nlohmann::json& j);
};

namespace sdfg {

/**
 * @brief An SDFG scheduler that realizes the plan of a planning service with docc's transformations.
 *
 * It brings the SDFG into the target's normal form (see normalize), sends the planning endpoint a request for a
 * schedule of a copy the target lowers for planning (see request, plan), lets the target refine the schedule (see
 * refine), records it in the SDFG (see record_schedule) and realizes it (see realize).
 *
 * Targets subclass it: they name the machine model and adapt planning and realization to their constraints through
 * the protected hooks.
 */
class RemoteSDFGScheduler : public passes::scheduler::SDFGScheduler {
public:
    /// The planning endpoint, relative to the server.
    static constexpr const char* ENDPOINT = "plan_sdfg";

    /// Requests plans through @p rpc_context, whose remote address is the planning endpoint (see
    /// planning_rpc_context); without one, it brings the SDFG into normal form and plans nothing.
    explicit RemoteSDFGScheduler(std::shared_ptr<passes::rpc::RpcContext> rpc_context)
        : rpc_context_(std::move(rpc_context)) {
    }

    /// Brings the SDFG into normal form (see normalize), plans it (see plan_into) and realizes the plan (see realize).
    bool schedule(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    /**
     * Realizes @p schedule with docc's loop transformations: in each top-level loop nest of a subgraph, as far as it
     * nests perfectly, cuts each loop into the processors' blocks the subgraph splits it into and then into the tiles
     * of each level from the distributed one inwards (LoopTiling), moves each level's tile loops outside the loops
     * within (LoopInterchange), and runs the processors' blocks as one map (MapCollapse) the target parallelizes (see
     * parallelize). The tile loops of a subgraph's steps fuse (TileFusion). In the innermost level whose memory the
     * target stages tiles in (see staging_storage), the loops of each tile copy the subgraph's tiles of that level into
     * it (LocalStorage), and a step's copy of a tile an earlier step of the tile copied takes that one
     * (TileForwarding). A step a transformation cannot take leaves that nest as far as it got.
     * @return whether the SDFG changed
     */
    virtual bool realize(
        builder::StructuredSDFGBuilder& builder,
        analysis::AnalysisManager& analysis_manager,
        const SDFGSchedule& schedule
    ) const;

    /// Plans the SDFG as it is for the machine model (see processor), refines the plan (see refine) and records it in
    /// the SDFG (see record_schedule).
    /// @return the schedule recorded, none if there is no planning endpoint or machine model to plan for
    std::optional<SDFGSchedule>
    plan_into(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager);

    /// The request for a plan of @p sdfg for @p model, which leaves @p sdfg unchanged: a copy the target lowers for
    /// planning (see lower_for_planning) and the target's constraints.
    PlanningRequest request(const StructuredSDFG& sdfg, const machine_model::MachineModel& model) const;

    /// The schedule the planning endpoint answers @ref request with.
    /// @throws std::runtime_error if the endpoint cannot be reached or reports an error
    SDFGSchedule plan(const StructuredSDFG& sdfg, const machine_model::MachineModel& model) const;

    /// The context of the planning endpoint, nullptr if there is none.
    const passes::rpc::RpcContext* rpc_context() const {
        return rpc_context_.get();
    }

protected:
    /// A band's map over overlapping tiles (see OverlappedTiling) whose tiles the target stages: the rows each tile
    /// owns, and per piece of the map (see MapPieces), in the order of its branches, its range of the map's counter.
    struct BandedTiles {
        std::vector<transformations::OverlappedTiling::Owned> owned;
        std::vector<std::pair<int64_t, int64_t>> pieces;
    };

    /// Stages the tiles of the tile loops @p tags names in the memories the target stages (see realize); a tile of a
    /// band in @p banded writes back only the rows it owns. Each array of @p expanded, which realize gave a scalar the
    /// plan names an element per iteration (see ScalarExpansion), stays where the scalar does.
    bool stage(
        builder::StructuredSDFGBuilder& builder,
        analysis::AnalysisManager& analysis_manager,
        const SDFGSchedule& schedule,
        const std::unordered_map<size_t, std::string>& tags,
        const std::unordered_map<const Subgraph*, std::vector<size_t>>& cut_levels,
        const std::unordered_map<size_t, BandedTiles>& banded = {},
        const std::unordered_map<std::string, std::string>& expanded = {}
    ) const;

    /// Expands the library node @p node of @p block into loops on the planning copy.
    using Expand = std::function<void(structured_control_flow::Block& block, math::MathNode& node)>;

    /// Brings the SDFG into the normal form the plan is made for. None by default.
    /// @return whether the SDFG changed
    virtual bool normalize(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
        return false;
    }

    /// The machine model to plan for, none to plan nothing.
    virtual std::optional<machine_model::MachineModel>
    processor(const analysis::AnalysisManager& analysis_manager) const = 0;

    /// Adjusts the schedule before it is recorded, e.g. for steps the target schedules apart. Nothing by default.
    virtual void refine(
        builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager, SDFGSchedule& schedule
    ) const {
    }

    /// Lowers the library nodes of the planning copy @p copy whose loops the plan should see with @p expand.
    /// @return containers no subgraph may keep in fast memory, such as those a unit outside the processors accesses
    virtual std::set<std::string> lower_for_planning(builder::StructuredSDFGBuilder& copy, const Expand& expand) const {
        return {};
    }

    /// The bytes per element of the containers of the planning copy @p copy that move at another size than their
    /// element type's; it leaves @p copy unchanged. None by default.
    virtual std::unordered_map<std::string, std::int64_t> element_bytes(StructuredSDFG& copy) const {
        return {};
    }

    /// Runs @p blocks, a map over the processors' blocks of a nest, on the processors of @p level, e.g. as an OpenMP
    /// parallel loop. Nothing by default.
    virtual void parallelize(
        builder::StructuredSDFGBuilder& builder, structured_control_flow::Map& blocks, const ScheduleLevel& level
    ) const {
    }

    /// Whether the target runs the iterations of a sequential loop in a processor's block as the same tasks, so that
    /// a time loop's bands of overlapping tiles (the "time_tiling" of a plan, see OverlappedTiling) must run every step
    /// over the same rows. False by default.
    virtual bool replays_loops() const {
        return false;
    }

    /// The containers of the planning copy @p copy that the target stores tile after tile in the blocks and tiles the
    /// plan moves (see PlanningRequest::laid_out). None by default.
    virtual std::set<std::string> laid_out(const StructuredSDFG& copy) const {
        return {};
    }

    /// The storage the target keeps a processor's tiles of @p level in, if it stages them there explicitly, as in a
    /// scratchpad (see realize); none, the default, leaves the level's tiles to its caches.
    virtual std::optional<types::StorageType> staging_storage(const ScheduleLevel& level) const {
        return std::nullopt;
    }

    /// Bytes of the memory of @p level a processor's tiles may take, the rest left for buffering. All by default.
    virtual std::int64_t tile_bytes(const ScheduleLevel& level) const {
        return level.bytes;
    }

    /// Whether subgraphs keep all processors where they can. Off by default.
    virtual bool all_processors() const {
        return false;
    }

    /// The containers of the planning copy @p copy whose writers the target runs on one processor (see
    /// PlanningRequest::one_processor); it leaves @p copy unchanged. None by default.
    virtual std::set<std::string> one_processor(StructuredSDFG& copy) const {
        return {};
    }

private:
    std::shared_ptr<passes::rpc::RpcContext> rpc_context_;
};

} // namespace sdfg

/// The context of the planning endpoint RemoteSDFGScheduler::ENDPOINT: with a docc access token (DOCC_JOB_TOKEN,
/// DOCC_ACCESS_TOKEN, $HOME/.config/docc/token or the runner's session), on the docc backend with the token, as remote
/// tuning (RPC_SERVER overrides the server); else on the local server (http://localhost:8080/docc). The JSON file the
/// environment variable SDFG_PLAN_RPC_CONFIG names (SERVER, ENDPOINT, HEADERS) overrides either; RPC_HEADER adds a
/// header.
std::shared_ptr<passes::rpc::RpcContext> planning_rpc_context();

} // namespace scheduling
} // namespace sdfg
