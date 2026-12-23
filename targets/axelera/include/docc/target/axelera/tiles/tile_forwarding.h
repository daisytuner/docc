#pragma once

#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/passes/pass.h>
#include <sdfg/structured_control_flow/sequence.h>

namespace docc::target::axelera::tiles {

using namespace sdfg;

/// Lets copies into L1 in @p body take the tile the latest earlier copy of the same container left in L1 (see
/// TileForwarding).
void forward_tiles(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Sequence& body
);

} // namespace docc::target::axelera::tiles
