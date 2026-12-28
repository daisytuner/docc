#pragma once

#include <optional>
#include <string>
#include <vector>

#include <sdfg/passes/expansion/lib_node_expander.h>

#include "sdfg/einsum/einsum_detection.h"
#include "sdfg/einsum/einsum_replacer.h"
#include "sdfg/types/type.h"

namespace sdfg::einsum {

/**
 * @brief Replaces a contraction of two operands, `Y[b, m, n] += A[b, m, k] * B[b, k, n]`, with a MatMulNode.
 *
 * Each dim of the cluster takes the role its operands give it: a batch dim indexes A, B and Y, an M dim A and Y, an N
 * dim B and Y, and a K dim A and B. Each role holds at most one dim. A missing M, N or K becomes a dim of extent 1, so
 * matrix-vector products, vector-matrix products and dot products are MatMuls as well; targets decide how far they
 * lower them. Without a batch dim the operands are matrices, otherwise they carry a leading batch dim.
 *
 * Operands are read through their linear accesses (EinsumCluster::linear_access), so any strides and offsets the
 * loops address them with carry over into the layouts. If Y's N dim is not contiguous but its M dim is, A and B swap,
 * so Y stays row-major where possible. Both operands share an element type; operands widened before they multiply,
 * as an Int8 x Int8 contraction summed in Int32, become the MatMul's ContractionTypes.
 *
 * Inputs the dims do not index are scalar factors, as alpha or the -1 of a subtraction: the MatMul then writes a dense
 * buffer, which a map over Y scales into it.
 *
 * The MatMul accumulates into Y like the loops do, unless a fill zeroing exactly Y directly precedes them
 * (find_output_zero_fill): then the fill is removed and the MatMul overwrites Y.
 */
class Einsum2MatMul : public EinsumReplacer {
public:
    std::string name() const override {
        return "Einsum2MatMul";
    }

    ReplaceOutcome replace(EinsumReplacementContext& context, const EinsumCluster& cluster) const override;

    /**
     * @brief Checks whether this replacer could be applied to the given cluster.
     *
     * Runs the same applicability analysis as replace() but discards the result.
     */
    virtual bool can_be_applied(const EinsumCluster& cluster) const;

    /// Results of the applicability analysis that are reused by the replacement step.
    struct MatMulAnalysis {
        /// The dim of each role: batch, M, N and K; null if the role has none.
        symbolic::Symbol indvar_batch = SymEngine::null;
        symbolic::Symbol indvar_outer_1 = SymEngine::null;
        symbolic::Symbol indvar_outer_2 = SymEngine::null;
        symbolic::Symbol indvar_inner = SymEngine::null;
        /// The extent of each role, 1 if it has no dim.
        symbolic::Expression batch = SymEngine::null;
        symbolic::Expression m = SymEngine::null;
        symbolic::Expression n = SymEngine::null;
        symbolic::Expression k = SymEngine::null;
        /// The cluster inputs that are A and B.
        int a_idx = -1;
        int b_idx = -1;
        /// The cluster inputs that scale the sum, which index no dim: as alpha, or the -1 of a subtraction.
        std::vector<int> factors;
        /// [M, K], [K, N] and [M, N], each led by the batch dim if there is one.
        std::optional<math::tensor::TensorLayout> layout_a;
        std::optional<math::tensor::TensorLayout> layout_b;
        std::optional<math::tensor::TensorLayout> layout_y;
        types::PrimitiveType input_type = types::PrimitiveType::Void;
        types::PrimitiveType output_type = types::PrimitiveType::Void;
        /// The type the products are summed in if the operands are widened first (EinsumCluster::compute_type), the
        /// output's; Void if they are multiplied as they are read.
        types::PrimitiveType accumulator_type = types::PrimitiveType::Void;

        /// The type the MatMul writes and the factors scale in.
        types::PrimitiveType element_type() const {
            return accumulator_type == types::PrimitiveType::Void ? input_type : output_type;
        }
    };

    /// Assigns the cluster's dims their roles and derives the MatMul's layouts and types; false if it is no MatMul.
    bool analyze(const EinsumCluster& cluster, MatMulAnalysis& result) const;

private:
    /// Adds @p product, the MatMul's dense result, times the factors to Y, or stores it if not @p accumulate.
    void scale_into_result(
        builder::StructuredSDFGBuilder& builder,
        structured_control_flow::Sequence& sequence,
        const EinsumCluster& cluster,
        const MatMulAnalysis& analysis,
        const std::string& product,
        bool accumulate
    ) const;
};

} // namespace sdfg::einsum
