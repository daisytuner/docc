#pragma once

#include <set>

#include <cstdint>
#include <string>

#include <sdfg/analysis/analysis.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <sdfg/structured_sdfg.h>

namespace docc::target::axelera::legality {

using namespace sdfg;

/// Why @p loop (a map or a reduction, a map over rows around an innermost map, or a map around a reduction storing
/// one result per iteration, possibly inside maps that each consist of the next) cannot become a datapath loop split
/// over @p cores; empty if it can. The plan stages the containers in @p staged around it: those it accesses other
/// than at PWORDs it reads and writes through tiles realigned in L1.
std::string datapath_obstacle(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& loop,
    int64_t cores,
    const std::set<std::string>& staged = {}
);

/// The most cores up to @p cores that @p loop splits over evenly: its rows, PWORDs, or a map around it.
int64_t datapath_cores(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& loop,
    int64_t cores
);

} // namespace docc::target::axelera::legality
