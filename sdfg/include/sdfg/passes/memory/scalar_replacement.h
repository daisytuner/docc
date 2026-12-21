#pragma once

#include <string>

#include "sdfg/passes/pass.h"

namespace sdfg {
namespace passes {

/**
 * @brief Turns small heap allocations into scalars, currently limited to single elements
 *
 * Like SROA: a transient pointer to scalars, such as a reduction's result with its kept
 * dimensions, becomes a scalar of the element type if it is only ever accessed at element 0: at an index that the
 * ranges of the loops around the access prove 0, such as the counter of a map of one iteration. One walk over the SDFG
 * classifies each such pointer with the memory analyzers. It stays a pointer if
 * - its value escapes: it is referenced, read as a symbol or returned,
 * - it is assigned other than by a malloc or alloca, whose memory is uninitialized as a scalar's is,
 * - a library node takes the pointer itself, other than a free,
 * - a memlet accesses it at an element not proven to be 0, or
 * - its accesses do not all use the same scalar element (analysis::TypeClass::Homogeneous), such as a float slot
 *   read as an int.
 * Its accesses then lose their subset, and its allocations and frees go away.
 */
class ScalarReplacement : public Pass {
public:
    std::string name() override {
        return "ScalarReplacement";
    }

    bool run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;
};

} // namespace passes
} // namespace sdfg
