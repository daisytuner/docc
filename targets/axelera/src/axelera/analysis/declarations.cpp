#include "docc/target/axelera/analysis/declarations.h"

#include <sdfg/analysis/type_analysis.h>

namespace docc::target::axelera::analysis {

std::unique_ptr<types::IType> declaration(const StructuredSDFG& sdfg, const std::string& container) {
    // Restoring a declaration reads only what the SDFG stores of it.
    sdfg::analysis::TypeAnalysis types(const_cast<StructuredSDFG&>(sdfg));
    return types.declaration(container).clone();
}

} // namespace docc::target::axelera::analysis
