#include "sdfg/passes/dataflow/type_inference.h"

#include <memory>
#include <utility>
#include <vector>

#include "sdfg/analysis/type_analysis.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/memlet.h"
#include "sdfg/visitor/for_each.h"

namespace sdfg {
namespace passes {

std::string TypeInferencePass::name() {
    return "TypeInference";
}

bool TypeInferencePass::run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& type_analysis = analysis_manager.get<analysis::TypeAnalysis>();

    // The analysis refers to memlet base types, so all refinements are computed before any is applied.
    std::vector<std::pair<data_flow::Memlet*, std::unique_ptr<types::IType>>> refinements;
    visitor::for_each_block(
        builder.subject().root(),
        [&](structured_control_flow::Block& block) {
            for (auto& memlet : block.dataflow().edges()) {
                const data_flow::DataFlowNode* container_side;
                switch (memlet.type()) {
                    case data_flow::MemletType::Computational:
                        container_side = dynamic_cast<const data_flow::AccessNode*>(&memlet.src()) ? &memlet.src()
                                                                                                   : &memlet.dst();
                        break;
                    case data_flow::MemletType::Reference:
                    case data_flow::MemletType::Dereference_Src:
                        container_side = &memlet.src();
                        break;
                    case data_flow::MemletType::Dereference_Dst:
                        container_side = &memlet.dst();
                        break;
                    default:
                        continue;
                }
                auto* access_node = dynamic_cast<const data_flow::AccessNode*>(container_side);
                if (access_node == nullptr || dynamic_cast<const data_flow::ConstantNode*>(access_node)) {
                    continue;
                }
                if (auto refined = type_analysis.refined_type(access_node->data(), memlet.base_type())) {
                    refinements.emplace_back(&memlet, std::move(refined));
                }
            }
        },
        true
    );

    for (auto& [memlet, refined] : refinements) {
        memlet->set_base_type(*refined);
    }
    return !refinements.empty();
}

} // namespace passes
} // namespace sdfg
