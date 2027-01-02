#pragma once

#include <cstdint>
#include <optional>
#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <set>
#include <string>
#include <vector>
#include "docc/target/axelera/analysis/mvm.h"

namespace docc::target::axelera::analysis {

using namespace sdfg;

/// The loops of a datapath nest: the one whose iterations become lanes, and the one over rows, if any.
struct DatapathNest {
    structured_control_flow::StructuredLoop* lanes;
    structured_control_flow::StructuredLoop* rows = nullptr;
};

/// The map a loop over rows consists of, if @p loop is one.
structured_control_flow::Map* row_body(structured_control_flow::StructuredLoop& loop);

/// The reduction @p map consists of, between the initialization of its accumulator and the blocks storing its result,
/// if it is one.
structured_control_flow::Reduce* nested_reduction(structured_control_flow::Map& map);

/// The datapath nest @p loop forms: a map around a reduction per row, a map over rows around a map, or a single loop.
DatapathNest datapath_nest(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& loop
);

/// A nest at most two loops deep, a datapath's rows and lanes, inside maps that run one after another in its program.
struct BatchedNest {
    std::vector<structured_control_flow::Map*> batch; ///< Outermost first, each consisting of the next.
    structured_control_flow::StructuredLoop* nest;
};

/// @p loop split into the maps around its datapath nest and the nest.
BatchedNest batched_nest(structured_control_flow::StructuredLoop& loop);

/// The outermost map of @p batched whose iterations split evenly over @p cores, if more than one.
structured_control_flow::Map* batch_split(const BatchedNest& batched, int64_t cores);

/// The pointers whose elements vary with both the row and the lane of @p nest, which staging copies tile by tile, and
/// in @p planned the grid the partition planned for the first one it writes.
std::set<std::string>
staged_matrices(StructuredSDFG& sdfg, const DatapathNest& nest, std::optional<MvmGrid>* planned = nullptr);

} // namespace docc::target::axelera::analysis
