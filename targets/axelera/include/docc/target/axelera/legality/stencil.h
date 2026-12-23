#pragma once

#include <string>

#include <sdfg/analysis/analysis.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_sdfg.h>

#include "docc/target/axelera/analysis/stencils.h"

namespace docc::target::axelera::legality {

using namespace sdfg;

/**
 * Why @p map cannot run the single-core halo schedule of a rectangular neighborhood (see AxeleraTransform), whose
 * shifted lanes become aligned streams through tile-local transposes. Its ParallelPatterns stencil must have one
 * output over at most two axes of constant unit steps, its iterations must be independent on its SCoP
 * (independence_obstacle, as for every datapath schedule), it must stream Float32 rectangles of rows that are not all
 * aligned already (a single aligned row is an ordinary datapath), and a tile of it must fit half of L1.
 * @return empty if it can, with its schedule in @p plan
 */
std::string stencil_obstacle(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& manager,
    structured_control_flow::Map& map,
    analysis::StencilPlan& plan
);

/// Why @p map cannot run the halo schedule of a neighborhood (see above), for callers that do not need its plan.
std::string
stencil_obstacle(StructuredSDFG& sdfg, sdfg::analysis::AnalysisManager& manager, structured_control_flow::Map& map);

} // namespace docc::target::axelera::legality
