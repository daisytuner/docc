/**
 * @file elementwise_base_serializer.h
 * @brief Shared serializer for QANT elementwise library nodes (ReLU, Sigmoid, …)
 *
 * All QANT elementwise nodes share the same serialization layout (code, shape,
 * result_quant, layout_x, layout_y).
 */

#pragma once

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h"
#include "sdfg/serializer/json_serializer.h"

namespace sdfg {
namespace math {
namespace tensor {

/**
 * @class QantElementWiseBaseSerializer
 * @brief Serializer shared by all QANT elementwise nodes
 *
 * Handles serialize/deserialize for any elementwise QANT node whose
 * persistent state is (code, shape, result_quant, layout_x, layout_y).
 */
template<typename T>
class QantElementWiseBaseSerializer : public BaseElementWiseDataflowTensorNodeSerializer {
public:
    nlohmann::json serialize(const data_flow::LibraryNode& library_node) override {
        auto j = BaseElementWiseDataflowTensorNodeSerializer::serialize(library_node);

        const auto& q_node = static_cast<const T&>(library_node);
        q_node.layout_x().serialize_to_json(j["layout_x"]);
        q_node.layout_y().serialize_to_json(j["layout_y"]);

        return j;
    }

    data_flow::LibraryNode& deserialize(
        const nlohmann::json& j, builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& parent
    ) override {
        auto base = deserialize_base_values(j);
        auto layout_x = TensorLayout::deserialize_from_json(j.at("layout_x"));
        auto layout_y = TensorLayout::deserialize_from_json(j.at("layout_y"));

        return builder.add_library_node<T>(parent, base.debug_info, base.quantization, base.shape, layout_x, layout_y);
    }
};

} // namespace tensor
} // namespace math
} // namespace sdfg
