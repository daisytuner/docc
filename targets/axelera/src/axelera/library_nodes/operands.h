#pragma once

#include <algorithm>
#include <nlohmann/json.hpp>
#include <sdfg/data_flow/data_flow_graph.h>
#include <sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h>
#include <sdfg/data_flow/pointer_metadata.h>
#include <sdfg/exceptions.h>

namespace docc::target::axelera::library_nodes {

using namespace sdfg;

// Helpers the Axelera library nodes share.

inline void expect_operand(
    const data_flow::LibraryNode& node,
    const std::string& connector,
    types::PrimitiveType expected,
    const std::string& what
) {
    auto* edge = node.get_parent().in_edge_for_connector(node, connector);
    if (!edge) {
        throw InvalidSDFGException(what + ": missing operand " + connector);
    }
    auto actual = edge->base_type().primitive_type();
    if (actual != expected) {
        throw InvalidSDFGException(
            what + ": operand " + connector + " must be " + types::primitive_type_to_string(expected) + ", got " +
            types::primitive_type_to_string(actual)
        );
    }
}

inline nlohmann::json layout_to_json(const math::tensor::TensorLayout& layout) {
    nlohmann::json j;
    layout.serialize_to_json(j);
    return j;
}

} // namespace docc::target::axelera::library_nodes
