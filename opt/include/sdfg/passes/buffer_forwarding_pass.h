#pragma once

#include <set>
#include <string>

#include "sdfg/passes/pass.h"

namespace sdfg {
namespace passes {

/**
 * @brief Computes an intermediate in the result a copy of it fills
 *
 * Frontends return a view of an intermediate T, such as a reshape or transpose of a product, by copying T into a
 * result R. When a block of the root sequence only copies a transient T into one of @p results, everything before the
 * copy accesses R instead of T, at the element the copy moves it to: the copy, T's allocation and its free go away.
 * Legal if
 * - R is dense and the copy reads each element of T at most once,
 * - nothing before the copy touches R, nothing before T's allocation or after the copy but T's free touches T,
 * - every access of T before the copy is to an element the copy reads, through no alias of T, and
 * - the copy moves elements where they are (a reshape of dense layouts), and T is renamed; or it permutes or squeezes
 *   their indices, and every access is a tasklet's or a library operand the node can take at its new layout
 *   (LibraryNode::relocalize_operand).
 *
 * @param results Arguments the caller allocates for the results, aliasing no other container.
 */
class BufferForwardingPass : public Pass {
    std::set<std::string> results_;

public:
    explicit BufferForwardingPass(std::set<std::string> results);

    std::string name() override;

    bool run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;
};

} // namespace passes
} // namespace sdfg
