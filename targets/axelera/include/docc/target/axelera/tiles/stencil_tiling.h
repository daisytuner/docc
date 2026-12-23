#pragma once

#include <sdfg/builder/structured_sdfg_builder.h>

#include "docc/target/axelera/analysis/stencils.h"

namespace docc::target::axelera::tiles {

/// Realizes the halo schedule as tile copies, local transposes and ordinary datapath maps.
void tile_stencil(
    sdfg::builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& manager,
    sdfg::structured_control_flow::Map& map,
    const analysis::StencilPlan& plan
);

} // namespace docc::target::axelera::tiles
