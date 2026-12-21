#include "sdfg/data_flow/library_nodes/math/blas/blas_node.h"

#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/data_flow_graph.h"
#include "sdfg/exceptions.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/types/utils.h"

namespace sdfg::math::blas {

BLASNode::BLASNode(
    size_t element_id,
    const DebugInfo& debug_info,
    const graph::Vertex vertex,
    data_flow::DataFlowGraph& parent,
    const data_flow::LibraryNodeCode& code,
    const std::vector<std::string>& outputs,
    const std::vector<std::string>& inputs,
    const data_flow::ImplementationType& implementation_type,
    const BLAS_Precision& precision
)
    : MathNode(element_id, debug_info, vertex, parent, code, outputs, inputs, implementation_type, true),
      precision_(precision) {
}

types::PrimitiveType BLASNode::scalar_primitive() const {
    return BLAS_Precision_to_primitive_type(this->precision_);
}

void BLASNode::validate(const Function& function) const {
    MathNode::validate(function);

    auto primitive = scalar_primitive();
    if (primitive == types::PrimitiveType::Void) {
        return;
    }
    types::Scalar computed(primitive);
    auto check = [&](const data_flow::Memlet& memlet) {
        auto& base_type = memlet.base_type();
        if (base_type.type_id() != types::TypeID::Pointer && base_type.type_id() != types::TypeID::Tensor &&
            base_type.type_id() != types::TypeID::Array) {
            return;
        }
        auto& accessed = types::peel_to_innermost_element(base_type);
        if (auto pointer = dynamic_cast<const types::Pointer*>(&accessed); pointer && !pointer->has_pointee_type()) {
            return;
        }
        if (!types::width_compatible(accessed, computed)) {
            throw InvalidSDFGException(
                "BLASNode: operand memlet accesses " + accessed.print() + ", which does not match the precision " +
                computed.print()
            );
        }
    };
    auto& graph = this->get_parent();
    for (auto& memlet : graph.in_edges(*this)) {
        check(memlet);
    }
    for (auto& memlet : graph.out_edges(*this)) {
        check(memlet);
    }
}

BLAS_Precision BLASNode::precision() const {
    return this->precision_;
};

std::optional<double> BLASNode::constant_input(const std::string& conn) const {
    auto* edge = this->get_parent().in_edge_for_connector(*this, conn);
    auto* constant = edge ? dynamic_cast<const data_flow::ConstantNode*>(&edge->src()) : nullptr;
    if (!constant) {
        return std::nullopt;
    }
    try {
        return std::stod(constant->data());
    } catch (const std::exception&) {
        return std::nullopt;
    }
}


} // namespace sdfg::math::blas
