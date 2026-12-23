#pragma once

#include <cstdint>
#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <sdfg/transformations/transformation.h>

namespace docc::target::axelera::transformations {

using namespace sdfg;

/**
 * @brief Runs the datapath loop @p loop on the AI cores' datapaths, as docc's offload transforms run a loop on a GPU.
 *
 * The loop whose iterations are lanes is tiled by the PWORD width into a Stream loop over a Lane loop, a loop over
 * rows around it becomes a Row loop, and with more than one core the rows, or else the lanes, are first tiled into a
 * Core loop of chunks. A map around a reduction walks rows if the reduction runs along the lanes, and is the lane loop
 * if it does. A last PWORD of fewer lanes runs whole, its Stream loop recording the valid lanes. A rectangular
 * neighborhood (see legality::stencil_obstacle) instead runs its halo schedule on one core, whatever @p cores, its
 * tiles staged in L1 and realigned through local transposes (see tiles::tile_stencil).
 *
 * Applicable to such a neighborhood, or if the loop can run as datapaths on @p cores AI cores (see
 * legality::datapath_obstacle) without maps around its datapath nest, which only a program the scheduler's realize
 * staged runs, and its lane loop can be tiled.
 */
class AxeleraTransform : public sdfg::transformations::Transformation {
    structured_control_flow::StructuredLoop& loop_;
    int64_t cores_;

public:
    AxeleraTransform(structured_control_flow::StructuredLoop& loop, int64_t cores);

    std::string name() const override;

    bool can_be_applied(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;

    void apply(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;

    void to_json(nlohmann::json& j) const override;

    static AxeleraTransform from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc);
};

/**
 * The datapath schedule of AxeleraTransform, for loops a staging routine builds within its own program, such as the
 * datapaths over a stencil's or an MVM's tiles: unlike the transform, it never runs a neighborhood's halo schedule.
 */
void schedule_datapath(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& loop,
    int64_t cores
);

} // namespace docc::target::axelera::transformations
