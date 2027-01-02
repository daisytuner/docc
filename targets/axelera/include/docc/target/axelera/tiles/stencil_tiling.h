#pragma once

#include <sdfg/builder/structured_sdfg_builder.h>

#include "docc/target/axelera/analysis/stencils.h"

namespace docc::target::axelera::tiles {

/**
 * Realizes the halo schedule as tile copies, local transposes and ordinary datapath maps, in place in the program that
 * stages its arrays in L1 (see SDFGScheduler::realize): it reads them where they are, and writes its rows as whole
 * PWORDs, putting back the columns they reach past its rectangle. A stencil outside such a program is not supported.
 */
void tile_stencil(
    sdfg::builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& manager,
    sdfg::structured_control_flow::Map& map,
    const analysis::StencilPlan& plan
);

} // namespace docc::target::axelera::tiles
