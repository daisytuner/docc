#pragma once

#include <memory>
#include <string>

#include <sdfg/structured_sdfg.h>
#include <sdfg/types/type.h>

namespace docc::target::axelera::analysis {

using namespace sdfg;

/**
 * The declaration of @p container with the pointee its pointer was declared with (see
 * sdfg::analysis::TypeAnalysis::declaration): the element type the target streams, sizes and allocates by. The SDFG
 * itself keeps pointers opaque.
 */
std::unique_ptr<types::IType> declaration(const StructuredSDFG& sdfg, const std::string& container);

} // namespace docc::target::axelera::analysis
