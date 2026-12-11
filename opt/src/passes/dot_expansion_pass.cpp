#include "sdfg/passes/dot_expansion_pass.h"

#include <iostream>

#include "sdfg/data_flow/library_nodes/math/blas/dot_node.h"
#include "sdfg/data_flow/library_nodes/math/math_node.h"
#include "sdfg/passes/expansion/library_node_expansion_pass.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/structured_control_flow/while.h"


namespace sdfg {
namespace passes {

DotExpansion::DotExpansion(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager)
    : visitor::NonStoppingStructuredSDFGVisitor(builder, analysis_manager) {
}

bool DotExpansion::visit() {
    DEBUG_PRINTLN("Running DotExpansionPass on " << this->builder_.subject().name());
    std::cout << "Starting dot expansion\n";
    const bool expanded = visitor::NonStoppingStructuredSDFGVisitor::visit();
    std::cerr << "Dot expansion changed the graph: " << (expanded ? "yes" : "no") << '\n';
    DEBUG_PRINTLN("Finished dot expansion");
    return expanded;
}

bool DotExpansion::accept(structured_control_flow::Block& block) {
    return expand_first_dot(block);
}

bool DotExpansion::expand_first_dot(structured_control_flow::Block& block) {
    for (auto lib_node : block.dataflow().library_nodes()) {
        if (lib_node->code() == math::blas::LibraryNodeType_DOT) {
            auto dot_node = static_cast<math::blas::DotNode*>(lib_node);
            if (expansion::expand_single_math_node(builder_, block, *dot_node).expanded) {
                return true;
            }
        }
    }

    return false;
}

} // namespace passes
} // namespace sdfg
