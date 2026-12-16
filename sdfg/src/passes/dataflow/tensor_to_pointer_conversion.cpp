#include "sdfg/passes/dataflow/tensor_to_pointer_conversion.h"
#include "sdfg/analysis/type_analysis.h"

#include "sdfg/data_flow/data_flow_graph.h"
#include "sdfg/data_flow/memlet.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/array.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/utils.h"
#include "sdfg/visitor/structured_sdfg_visitor.h"

namespace sdfg {
namespace passes {

TensorToPointerConversion::
    TensorToPointerConversion(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager)
    : visitor::NonStoppingStructuredSDFGVisitor(builder, analysis_manager) {
}

bool TensorToPointerConversion::accept(structured_control_flow::Block& block) {
    bool applied = false;
    auto& dfg = block.dataflow();

    for (auto& memlet : dfg.edges()) {
        auto& base_type = memlet.base_type();
        if (base_type.type_id() != types::TypeID::Tensor) {
            continue;
        }
        auto& tensor_type = static_cast<const types::Tensor&>(base_type);

        // The access node of the memlet: its destination if the source is a code node
        auto* data_node = dynamic_cast<const data_flow::AccessNode*>(&memlet.src());
        if (data_node == nullptr) {
            data_node = &static_cast<const data_flow::AccessNode&>(memlet.dst());
        }

        // Handle scalar containers (including scalar tensor memlets with empty subset)
        if (tensor_type.shape().empty()) {
            assert(memlet.subset().empty());
            memlet.set_base_type(tensor_type.element_type());
            applied = true;
            continue;
        }

        // For pointer containers, we need a non-empty subset to linearize. Without one, the memlet passes the whole
        // container: a pointer to the tensor's elements, a value container or constant as declared.
        if (memlet.subset().empty()) {
            auto& sdfg = builder_.subject();
            if (auto const_node = dynamic_cast<const data_flow::ConstantNode*>(data_node)) {
                memlet.set_base_type(const_node->type());
            } else if (sdfg.kind(data_node->data()) == types::TypeID::Pointer) {
                auto& declaration = analysis_manager_.get<analysis::TypeAnalysis>().declaration(data_node->data());
                memlet.set_base_type(*types::with_pointee(declaration, &tensor_type.element_type()));
            } else {
                memlet.set_base_type(sdfg.value_type(data_node->data()));
            }
            applied = true;
            continue;
        }

        auto& element_type = tensor_type.element_type();
        auto linearized = tensor_type.layout().resolve_element(memlet.subset(), true);

        data_flow::Subset pointer_subset = {linearized};
        memlet.set_subset(pointer_subset);

        types::Pointer pointer_type(element_type);
        memlet.set_base_type(pointer_type);

        applied = true;
    }

    return applied;
}

} // namespace passes
} // namespace sdfg
