#pragma once

#include <string>
#include <vector>

#include "sdfg/einsum/einsum_detection.h"
#include "sdfg/einsum/einsum_replacer.h"

namespace sdfg::einsum {

/**
 * @brief Replaces a sum over one operand, `Y[i] += X[i, j]`, with a SumNode.
 *
 * Every dim indexes X; those that do not index Y are summed, at least one. The sum keeps the summed dims as extent 1,
 * so Y's layout lists its dims first and the summed ones after. Y and X share their element type; scalar factors
 * scale the sum (EinsumResult).
 */
class Einsum2Sum : public EinsumReplacer {
public:
    std::string name() const override {
        return "Einsum2Sum";
    }

    ReplaceOutcome replace(EinsumReplacementContext& context, const EinsumCluster& cluster) const override;

    bool can_be_applied(const EinsumCluster& cluster) const;
};

/**
 * @brief Replaces a product summing nothing, `Y[i, j] += A[i] * B[j]` or `Y[i] += A[i] * B[i]`, with an elementwise
 * TaskletTensorNode.
 *
 * Every dim indexes Y, which an operand not indexed by a dim broadcasts along. Floating-point products add to Y in the
 * node, as a fused multiply-add; integer products and scaled ones go through a buffer (EinsumResult).
 */
class Einsum2Elementwise : public EinsumReplacer {
public:
    std::string name() const override {
        return "Einsum2Elementwise";
    }

    ReplaceOutcome replace(EinsumReplacementContext& context, const EinsumCluster& cluster) const override;

    bool can_be_applied(const EinsumCluster& cluster) const;
};

/// Replaces a cluster with the first tensor node that fits: a MatMul, a Sum or an elementwise product.
class Einsum2Tensor : public EinsumReplacer {
public:
    std::string name() const override {
        return "Einsum2Tensor";
    }

    ReplaceOutcome replace(EinsumReplacementContext& context, const EinsumCluster& cluster) const override;

    bool can_be_applied(const EinsumCluster& cluster) const;
};

} // namespace sdfg::einsum
