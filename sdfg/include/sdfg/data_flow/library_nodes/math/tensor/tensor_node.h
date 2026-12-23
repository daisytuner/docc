/**
 * @file tensor_node.h
 * @brief Abstract base class for tensor library nodes
 *
 * This file defines the abstract base class TensorNode which provides common
 * validation and type determination functionality for all tensor operations.
 *
 * ## Type Requirements
 *
 * Tensor nodes require that:
 * - All memlets are scalar or pointer of scalar types
 * - All connected memlets have the same primitive type (e.g., all Float or all Int32)
 * - The primitive type is consistent across inputs and outputs
 */

#pragma once

#include "sdfg/data_flow/library_nodes/math/math_node.h"
#include "sdfg/types/type.h"

namespace sdfg {
namespace math {
namespace tensor {
class TensorLayout;

typedef types::PrimitiveType QuantizationType;
constexpr QuantizationType QUANTIZATION_MATCH_INPUTS = types::PrimitiveType::Void;

/**
 * @brief Element types of a contraction such as a matmul.
 *
 * The inputs are multiplied and the products summed in the accumulator type, which is then converted to the output
 * type, e.g. Int8 inputs accumulated and stored as Int32, or Half inputs accumulated in Float. `Void` infers a type:
 * input and output from the memlets, the accumulator as the output type.
 */
struct ContractionTypes {
    types::PrimitiveType input = types::PrimitiveType::Void;
    types::PrimitiveType accumulator = types::PrimitiveType::Void;
    types::PrimitiveType output = types::PrimitiveType::Void;

    /// The same type for inputs and output, accumulated in it; `Void` infers all of them.
    static ContractionTypes uniform(types::PrimitiveType type) {
        return {type, types::PrimitiveType::Void, type};
    }

    bool operator==(const ContractionTypes& other) const = default;

    void serialize_to_json(nlohmann::json& j) const;

    /// Reads the types written by serialize_to_json(), or a legacy single quantization @p legacy_field.
    static ContractionTypes deserialize_from_json(const nlohmann::json& j, const std::string& legacy_field);
};

types::PrimitiveType deserialize_quantization(
    const nlohmann::json& j,
    const std::string& field_name,
    types::PrimitiveType default_value = QUANTIZATION_MATCH_INPUTS
);

/**
 * @class TensorNode
 * @brief Abstract base class for all tensor operations
 *
 * TensorNode provides common functionality for tensor library nodes including:
 * - Validation that all memlets are scalar or pointer of scalar
 * - Validation that all memlets have the same primitive type
 * - Method to determine the primitive type of the operation
 *
 * Derived classes must specify whether they support integer types via
 * supports_integer_types().
 */
class TensorNode : public math::MathNode {
public:
    /**
     * @brief Construct a tensor node
     * @param element_id Unique element identifier
     * @param debug_info Debug information
     * @param vertex Graph vertex
     * @param parent Parent dataflow graph
     * @param code Operation code
     * @param outputs Output connector names
     * @param inputs Input connector names
     * @param impl_type Implementation type
     */
    TensorNode(
        size_t element_id,
        const DebugInfo& debug_info,
        const graph::Vertex vertex,
        data_flow::DataFlowGraph& parent,
        const data_flow::LibraryNodeCode& code,
        const std::vector<std::string>& outputs,
        const std::vector<std::string>& inputs,
        const data_flow::ImplementationType& impl_type
    );

    /**
     * Called as part of validate. By default checks that all primitive types match (TODO do not do this for all
     * TensorOps, too restrictive)
     * @param graph
     */
    virtual void verify_data_types(const data_flow::DataFlowGraph& graph) const;

    /**
     * @brief Validate tensor node constraints
     *
     * Validates that:
     * - All input/output memlets are scalar or pointer of scalar
     * - All memlets have the same primitive type
     * - If the operation doesn't support integers, the type is floating-point
     *
     * @param function The function containing this node
     * @throws InvalidSDFGException if validation fails
     */
    void validate(const Function& function) const override;

    /**
     * @brief Get the primitive type of this tensor operation
     *
     * Determines the primitive type by examining connected memlets.
     * All memlets must have the same primitive type.
     *
     * TODO this may not be true for all operations and will require a filter for which inputs to check
     *
     * @param graph The dataflow graph containing this node
     * @return The primitive type used by this operation
     * @throws InvalidSDFGException if types are inconsistent
     */
    types::PrimitiveType primitive_type(const data_flow::DataFlowGraph& graph) const;

    /**
     * @brief Check if this operation supports integer types
     *
     * Operations like add, sub, mul, div, min, max support both floating-point
     * and integer types. Operations like exp, log, tanh, sigmoid only support
     * floating-point types.
     *
     * @return true if integer types are supported, false otherwise
     */
    virtual bool supports_integer_types() const = 0;

protected:
    /**
     * @brief Get the appropriate tasklet code for min/max operations on integers
     *
     * Selects between signed and unsigned variants based on the primitive type.
     *
     * @param prim_type The primitive type
     * @param is_max True for max operation, false for min operation
     * @return The appropriate tasklet code
     */
    static data_flow::TaskletCode get_integer_minmax_tasklet(types::PrimitiveType prim_type, bool is_max);

    void validate_shape_matches(
        const std::vector<symbolic::Expression>& required_shape, const TensorLayout& layout, const std::string& name
    ) const;

    /// The memlet connected to input @p input_idx, or nullptr if it is out of range or not connected.
    const data_flow::Memlet* connected_edge(int input_idx) const;

    /// The layout of the Tensor-typed memlet connected to input @p input_idx, if any.
    std::optional<TensorLayout> connected_layout(int input_idx) const;

    /// A scalar operand: a single value is read, the pointer is not captured.
    static data_flow::PointerAccessType read_scalar();

    /**
     * A tensor operand that is only read through @p layout. Without a layout, the accessed extent is unknown.
     * @param every_element_read whether every element of @p layout is read (false for gathers or strided windows)
     */
    static data_flow::PointerAccessType read_tensor(std::optional<TensorLayout> layout, bool every_element_read = true);

    /// A tensor operand whose every element of @p layout is overwritten, without being read before.
    static data_flow::PointerAccessType write_tensor(std::optional<TensorLayout> layout);

    /// Input @p input_idx is only read: a single value if connected as a Scalar, else through the connected layout.
    data_flow::PointerAccessType read_input(int input_idx, bool every_element_read = true) const;
};

} // namespace tensor
} // namespace math
} // namespace sdfg
