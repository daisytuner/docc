#include "sdfg/data_flow/library_nodes/math/tensor/tensor_node.h"

#include "daisy_rtl/primitive_types.h"
#include "sdfg/symbolic/extreme_values.h"
#include "sdfg/types/tensor.h"

namespace sdfg {
namespace math {
namespace tensor {

types::PrimitiveType
deserialize_quantization(const nlohmann::json& j, const std::string& field_name, types::PrimitiveType default_value) {
    auto it = j.find(field_name);
    QuantizationType quantization = default_value;
    if (it != j.end()) {
        quantization = it->get<types::PrimitiveType>();
    }
    return quantization;
}

void ContractionTypes::serialize_to_json(nlohmann::json& j) const {
    j["input_type"] = input;
    j["accumulator_type"] = accumulator;
    j["output_type"] = output;
}

ContractionTypes ContractionTypes::deserialize_from_json(const nlohmann::json& j, const std::string& legacy_field) {
    if (!j.contains("input_type")) {
        return uniform(deserialize_quantization(j, legacy_field, QUANTIZATION_MATCH_INPUTS));
    }
    return {
        j.at("input_type").get<types::PrimitiveType>(),
        j.at("accumulator_type").get<types::PrimitiveType>(),
        j.at("output_type").get<types::PrimitiveType>()
    };
}

TensorNode::TensorNode(
    size_t element_id,
    const DebugInfo& debug_info,
    const graph::Vertex vertex,
    data_flow::DataFlowGraph& parent,
    const data_flow::LibraryNodeCode& code,
    const std::vector<std::string>& outputs,
    const std::vector<std::string>& inputs,
    const data_flow::ImplementationType& impl_type
)
    : MathNode(element_id, debug_info, vertex, parent, code, outputs, inputs, impl_type, true) {
}

void TensorNode::verify_data_types(const data_flow::DataFlowGraph& graph) const {
    // Validate that all memlets have the same primitive type
    types::PrimitiveType prim_type = primitive_type(graph);

    // Check if this operation supports integer types
    if (!supports_integer_types() && types::is_integer(prim_type)) {
        throw InvalidSDFGException(
            "TensorNode: This operation does not support integer types. Found type: " +
            std::string(types::primitive_type_to_string(prim_type))
        );
    }
}

void TensorNode::validate(const Function& function) const {
    MathNode::validate(function);

    auto& graph = this->get_parent();

    verify_data_types(graph);
}

types::PrimitiveType TensorNode::primitive_type(const data_flow::DataFlowGraph& graph) const {
    types::PrimitiveType result_type = types::PrimitiveType::Void;
    bool first = true;

    // Check all input edges
    for (auto& iedge : graph.in_edges(*this)) {
        types::PrimitiveType edge_type;
        edge_type = iedge.base_type().primitive_type();

        if (first) {
            result_type = edge_type;
            first = false;
        } else if (result_type != edge_type) {
            throw InvalidSDFGException(
                "TensorNode: All input memlets must have the same primitive type. Found " +
                std::string(types::primitive_type_to_string(result_type)) + " and " +
                std::string(types::primitive_type_to_string(edge_type))
            );
        }
    }

    // Check all output edges
    for (auto& oedge : graph.out_edges(*this)) {
        types::PrimitiveType edge_type;
        edge_type = oedge.base_type().primitive_type();

        if (first) {
            result_type = edge_type;
            first = false;
        } else if (result_type != edge_type) {
            throw InvalidSDFGException(
                "TensorNode: All output memlets must have the same primitive type. Found " +
                std::string(types::primitive_type_to_string(result_type)) + " and " +
                std::string(types::primitive_type_to_string(edge_type))
            );
        }
    }

    if (first) {
        throw InvalidSDFGException("TensorNode: No edges found to determine primitive type");
    }

    return result_type;
}

data_flow::TaskletCode TensorNode::get_integer_minmax_tasklet(types::PrimitiveType prim_type, bool is_max) {
    bool is_signed = types::is_signed(prim_type);
    if (is_max) {
        return is_signed ? data_flow::TaskletCode::int_smax : data_flow::TaskletCode::int_umax;
    } else {
        return is_signed ? data_flow::TaskletCode::int_smin : data_flow::TaskletCode::int_umin;
    }
}

void TensorNode::validate_shape_matches(
    const std::vector<symbolic::Expression>& required_shape, const TensorLayout& layout, const std::string& name
) const {
    if (layout.shape().size() != required_shape.size()) {
        throw InvalidSDFGException(
            "On libNode #" + std::to_string(element_id()) + ": " + name +
            " tensor shape must match node shape dims: Given: " + std::to_string(layout.shape().size()) +
            " Required: " + std::to_string(required_shape.size())
        );
    }
    auto& given_shape = layout.shape();
    for (size_t i = 0; i < required_shape.size(); ++i) {
        if (!symbolic::eq(layout.shape().at(i), required_shape.at(i))) {
            throw InvalidSDFGException(
                "On libNode #" + std::to_string(element_id()) + ": " + name +
                " tensor shape must match shape: Given: " + layout.shape().at(i)->__str__() +
                " Expected shape: " + required_shape.at(i)->__str__()
            );
        }
    }
}

data_flow::PointerAccessType TensorNode::pointer_access_type(int input_idx) const {
    return nullptr;
}

data_flow::PointerAccessType TensorNode::
    read_input(int input_idx, const symbolic::Expression& num_elements, bool every_element_read) const {
    if (input_idx >= 0 && input_idx < static_cast<int>(inputs_.size())) {
        auto* edge = get_parent().in_edge_for_connector(*this, inputs_.at(input_idx));
        if (edge && edge->base_type().type_id() == types::TypeID::Scalar) {
            return data_flow::PointerAccessMeta::
                create_read_only(operand_bytes(input_idx, symbolic::one()), true, std::nullopt, true);
        }
    }
    return data_flow::PointerAccessMeta::
        create_read_only(operand_bytes(input_idx, num_elements), true, std::nullopt, every_element_read);
}

data_flow::PointerAccessType TensorNode::write_input(int input_idx, const symbolic::Expression& num_elements) const {
    return data_flow::PointerAccessMeta::create_full_write_only(operand_bytes(input_idx, num_elements), true);
}

data_flow::PointerAccessType TensorNode::
    read_input(int input_idx, const TensorLayout& layout, bool every_element_read) const {
    return data_flow::PointerAccessMeta::create_read_only(
        operand_bytes(input_idx, layout.memory_span()),
        true,
        std::nullopt,
        every_element_read && layout.has_linear_accesses_no_padding()
    );
}

data_flow::PointerAccessType TensorNode::write_input(int input_idx, const TensorLayout& layout) const {
    auto bytes = operand_bytes(input_idx, layout.memory_span());
    if (layout.has_linear_accesses_no_padding()) {
        return data_flow::PointerAccessMeta::create_full_write_only(bytes, true);
    }
    // Strided or offset: the span bounds the writes, but not every byte in it is overwritten.
    return data_flow::PointerAccessMeta::create_generic(
        data_flow::NoAccessPattern::instance(),
        bytes.is_null() ? nullptr : data_flow::ConvexAccessPattern::create(bytes, false),
        true
    );
}

} // namespace tensor
} // namespace math
} // namespace sdfg
