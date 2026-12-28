#pragma once

#include <map>
#include <optional>
#include <string>
#include <vector>

#include <sdfg/passes/expansion/lib_node_expander.h>

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h"
#include "sdfg/einsum/einsum_detection.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/types/type.h"

namespace sdfg::einsum {

/// The inputs of a cluster as replacers see them: operands, which the dims index, and scalar factors, which they do
/// not, as alpha or the -1 of a subtraction.
struct EinsumOperands {
    /// The cluster inputs that are operands, and their accesses.
    std::vector<int> operands;
    std::vector<LinearAccess> accesses;
    /// The cluster inputs that are factors.
    std::vector<int> factors;
    /// The access of the result.
    LinearAccess y;
};

/// The operands and factors of @p cluster; nullopt if it has no result, its iteration space is not rectangular (a dim
/// starting or ending depending on another), an access is not linear in the dims, or an input reads the result's
/// container: the loops may read elements they wrote, which a tensor node reads before it writes any.
std::optional<EinsumOperands> split_operands(const EinsumCluster& cluster);

/// Accesses to the inputs of a cluster in one block, one per container: a node reads a container through a single
/// access node, even as two operands, as `x[i] * x[j]`.
class EinsumInputAccesses {
    const EinsumCluster& cluster_;
    passes::LibNodeExpander::AccessNodeExpand& standalone_;
    structured_control_flow::Block& block_;
    std::map<std::string, data_flow::AccessNode*> accesses_;

public:
    EinsumInputAccesses(
        const EinsumCluster& cluster,
        passes::LibNodeExpander::AccessNodeExpand& standalone,
        structured_control_flow::Block& block
    )
        : cluster_(cluster), standalone_(standalone), block_(block) {
    }

    /// The access to cluster input @p input_idx.
    data_flow::AccessNode& operator()(int input_idx);
};

/// The layout of an access over @p dims, cluster dims or -1 for a dim of extent 1, with @p shape.
math::tensor::TensorLayout
dims_layout(const LinearAccess& access, const std::vector<int>& dims, const symbolic::MultiExpression& shape);

/// Whether @p access reaches a distinct element for every point of @p dims, cluster dims with the given extents: some
/// order of them nests, each stride spanning the ones inside it.
bool injective(const LinearAccess& access, const std::vector<int>& dims, const std::vector<symbolic::Expression>& extents);

/// Whether the factors of @p cluster have @p type, which they scale the result in.
bool factors_of_type(const EinsumCluster& cluster, const std::vector<int>& factors, types::PrimitiveType type);

/**
 * @brief Where a tensor node replacing a cluster writes, and how that reaches the cluster's result Y.
 *
 * The loops add to Y. The node writes Y itself if Y is memory, no factors scale the sum, and either the node can add
 * to what it writes (@p node_accumulates) or a fill zeroing exactly Y precedes the loops (find_output_zero_fill),
 * which is then removed. Otherwise the node writes a dense buffer, which finish() scales by the factors and adds to Y,
 * or stores into Y if it was zeroed.
 *
 * Create it on the replacement sequence before the node's block, which follows the buffer's allocation, and call
 * finish() after.
 */
class EinsumResult {
    builder::StructuredSDFGBuilder& builder_;
    structured_control_flow::Sequence& sequence_;
    const EinsumCluster& cluster_;
    std::vector<int> factors_;
    math::tensor::TensorLayout layout_y_;
    types::PrimitiveType element_;
    structured_control_flow::StructuredLoop* zero_fill_;
    bool direct_;
    std::string buffer_;
    bool local_buffer_ = false;
    /// A result without dims, as a total, is buffered in a scalar, which tensors of no dims address.
    bool scalar_buffer_ = false;

public:
    EinsumResult(
        builder::StructuredSDFGBuilder& builder,
        structured_control_flow::Sequence& sequence,
        const EinsumCluster& cluster,
        std::vector<int> factors,
        math::tensor::TensorLayout layout_y,
        types::PrimitiveType element,
        bool node_accumulates
    );

    /// Whether the node writes Y itself.
    bool direct() const {
        return direct_;
    }

    /// Whether the node adds to what it writes rather than overwriting it.
    bool accumulate() const {
        return direct_ && zero_fill_ == nullptr;
    }

    /// The layout the node writes: Y's, or the buffer's, dense over the same shape.
    math::tensor::TensorLayout layout() const;

    /// An access to what the node writes in @p block.
    data_flow::AccessNode&
    access(structured_control_flow::Block& block, passes::LibNodeExpander::AccessNodeExpand& standalone);

    /// Moves the buffer into Y, frees it and removes the zero fill.
    void finish();
};

} // namespace sdfg::einsum
