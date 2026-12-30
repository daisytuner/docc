#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include <sdfg/analysis/analysis.h>
#include <sdfg/structured_sdfg.h>
#include <sdfg/types/scalar.h>

namespace docc::target::axelera::analysis {

using namespace sdfg;

/// Elements of @p element type that a malloc of a constant size into @p name allocates, anywhere in the SDFG, or else
/// its storage type (see argument_elements), if either does.
std::optional<int64_t>
allocated_elements(const StructuredSDFG& sdfg, const std::string& name, const types::Scalar& element);

/// Elements of the caller's array the argument @p name points to, as the frontend records its byte size in the
/// pointer's StorageType::allocation_size; nullopt if it records none or not a constant one.
std::optional<int64_t> argument_elements(const StructuredSDFG& sdfg, const std::string& name);

/**
 * The elements of the device buffer of the array or pointer @p container, as the code generator sizes it: a local
 * array's extent, a local pointer's malloc; an argument's as the frontend gives the caller's array (see
 * argument_elements), else a matrix argument's rows (see matrix_arguments) or docc's arguments analysis; nullopt if
 * none does.
 */
std::optional<int64_t> container_elements(
    StructuredSDFG& sdfg, sdfg::analysis::AnalysisManager& analysis_manager, const std::string& container
);

} // namespace docc::target::axelera::analysis
