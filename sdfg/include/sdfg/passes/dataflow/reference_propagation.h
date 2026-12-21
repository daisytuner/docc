#pragma once

#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/data_flow_graph.h"
#include "sdfg/passes/pass.h"

namespace sdfg {
namespace passes {

class ReferencePropagation : public Pass {
public:
    ReferencePropagation();

    std::string name() override;

    virtual bool run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    /**
     * @brief Whether @p target, an access through the pointer @p reference defines, can be rewritten to access the
     * reference's source directly: the reference must view an array or structure and the target a scalar, reached
     * with trailing zero indices. Opaque pointers are never compatible.
     */
    static bool
    compatible_type(const Function& function, const data_flow::Memlet& reference, const data_flow::Memlet& target);
};

} // namespace passes
} // namespace sdfg
