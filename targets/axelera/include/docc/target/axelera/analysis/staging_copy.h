#pragma once

#include <cstdint>
#include <optional>
#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <string>

namespace docc::target::axelera::analysis {

using namespace sdfg;

/// A block holding just a tile copy, with the containers it copies between.
struct StagingCopy {
    const sdfg::tiles::TileCopyNode* node;
    std::string global;
    std::string local;
};

/// The tile copy @p node consists of, if any.
std::optional<StagingCopy> staging_copy(structured_control_flow::ControlFlowNode& node);


} // namespace docc::target::axelera::analysis
