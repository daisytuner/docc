#pragma once

#include <map>
#include <optional>
#include <string>
#include <vector>

#include "sdfg/structured_control_flow/control_flow_node.h"
#include "sdfg/symbolic/symbolic.h"

namespace docc::target::axelera::transformations {

using namespace sdfg;

/// The values [min, max] of the induction variables of the loops around @p node with constant ranges.
std::map<std::string, std::pair<int64_t, int64_t>> ranges_around(structured_control_flow::ControlFlowNode& node);

/// The coordinates of flat @p index in a row-major tensor of @p shape, if every term of the affine index, and its
/// constant, falls into one dimension and stays within its extent over @p ranges.
std::optional<std::vector<sdfg::symbolic::Expression>> coordinates(
    const sdfg::symbolic::Expression& index,
    const std::vector<int64_t>& shape,
    const std::map<std::string, std::pair<int64_t, int64_t>>& ranges
);

} // namespace docc::target::axelera::transformations
