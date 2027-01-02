#include "docc/target/axelera/transformations/axelera_transform.h"

#include <algorithm>
#include <optional>
#include <sdfg/analysis/loop_analysis.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/loops/transformations/loop_tiling.h>
#include <sdfg/serializer/json_serializer.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/if_else.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/types/pointer.h>
#include <sdfg/visitor/for_each.h>
#include <set>
#include <vector>
#include "docc/target/axelera/analysis/datapath_nest.h"
#include "docc/target/axelera/legality/datapath.h"
#include "docc/target/axelera/legality/stencil.h"
#include "docc/target/axelera/machine.h"
#include "docc/target/axelera/plugin.h"
#include "docc/target/axelera/tiles/stencil_tiling.h"

namespace docc::target::axelera::transformations {

using namespace sdfg;

AxeleraTransform::AxeleraTransform(structured_control_flow::StructuredLoop& loop, int64_t cores)
    : loop_(loop), cores_(cores) {
}

std::string AxeleraTransform::name() const {
    return "AxeleraTransform";
}

bool AxeleraTransform::
    can_be_applied(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    if (auto* map = dynamic_cast<structured_control_flow::Map*>(&loop_);
        map && legality::stencil_obstacle(builder.subject(), analysis_manager, *map).empty()) {
        return true;
    }
    if (cores_ < 1 || !analysis::batched_nest(loop_).batch.empty() ||
        !legality::datapath_obstacle(builder.subject(), analysis_manager, loop_, cores_).empty()) {
        return false;
    }
    auto nest = analysis::datapath_nest(builder.subject(), analysis_manager, loop_);
    return loops::transformations::LoopTiling(*nest.lanes, PWORD_LANES).can_be_applied(builder, analysis_manager);
}

void schedule_datapath(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& loop,
    int64_t cores
) {
    if (!analysis::batched_nest(loop).batch.empty()) {
        throw sdfg::transformations::InvalidTransformationException(
            "Axelera scheduling: the maps around the datapath nest of " + loop.indvar()->get_name() +
            " run only in a program the scheduler's realize staged"
        );
    }
    auto nest = analysis::datapath_nest(builder.subject(), analysis_manager, loop);
    // LoopTiling needs unit-stride loops, so cut core chunks before PWORDs; the tiled loops stay the inner ones.
    auto* split = nest.rows ? nest.rows : nest.lanes;
    if (cores > 1) {
        auto iterations = SymEngine::down_cast<const SymEngine::Integer&>(*split->num_iterations()).as_int();
        loops::transformations::LoopTiling chunks(*split, iterations / cores);
        chunks.apply(builder, analysis_manager);
        builder.update_schedule_type(*chunks.outer_loop(), ScheduleType_Axelera::create(Level::Core, cores));
    }
    if (nest.rows) {
        builder.update_schedule_type(*nest.rows, ScheduleType_Axelera::create(Level::Row));
    }

    // A last PWORD of fewer lanes is a shorter last tile, which the datapath runs whole: the stream loop records how
    // many lanes are valid, which a reduction masks the others of (see datapath_obstacle). Rows end in one only where
    // every buffer they stream holds whole PWORDs past it.
    std::optional<int64_t> valid;
    auto iterations = nest.lanes->num_iterations();
    if (SymEngine::is_a<SymEngine::Integer>(*iterations) &&
        SymEngine::down_cast<const SymEngine::Integer&>(*iterations).as_int() % PWORD_LANES != 0) {
        valid = SymEngine::down_cast<const SymEngine::Integer&>(*iterations).as_int();
    }

    loops::transformations::LoopTiling pwords(*nest.lanes, PWORD_LANES);
    pwords.apply(builder, analysis_manager);
    builder.update_schedule_type(
        *pwords.outer_loop(),
        valid ? ScheduleType_Axelera::create_partial_stream(*valid) : ScheduleType_Axelera::create(Level::Stream)
    );
    builder.update_schedule_type(*pwords.inner_loop(), ScheduleType_Axelera::create(Level::Lane));
}

void AxeleraTransform::apply(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    if (auto* map = dynamic_cast<structured_control_flow::Map*>(&loop_)) {
        analysis::StencilPlan plan;
        if (legality::stencil_obstacle(builder.subject(), analysis_manager, *map, plan).empty()) {
            tiles::tile_stencil(builder, analysis_manager, *map, plan);
            return;
        }
    }
    schedule_datapath(builder, analysis_manager, loop_, cores_);
}

void AxeleraTransform::to_json(nlohmann::json& j) const {
    j["transformation_type"] = this->name();
    j["parameters"] = {{"cores", cores_}};
    serializer::JSONSerializer serializer(false);
    j["subgraph"] = nlohmann::json::object();
    j["subgraph"]["0"] = nlohmann::json::object();
    serializer.serialize_node(j["subgraph"]["0"], loop_);
}

AxeleraTransform AxeleraTransform::from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) {
    auto id = desc["subgraph"]["0"]["element_id"].get<size_t>();
    auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(builder.find_element_by_id(id));
    if (!loop) {
        throw sdfg::transformations::
            InvalidTransformationDescriptionException("AxeleraTransform: no loop with ID " + std::to_string(id));
    }
    return AxeleraTransform(*loop, desc["parameters"].value("cores", int64_t{1}));
}

} // namespace docc::target::axelera::transformations
