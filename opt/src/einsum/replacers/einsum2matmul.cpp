#include "sdfg/einsum/replacers/einsum2matmul.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <vector>

#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/tensor.h"
#include "sdfg/types/type.h"

namespace sdfg::einsum {

namespace {

enum Role { Batch = 0, M = 1, N = 2, K = 3 };

/// The layout of an operand over @p dims, cluster dims or -1 for a dim of extent 1, with @p shape.
math::tensor::TensorLayout
operand_layout(const LinearAccess& access, const std::vector<int>& dims, const symbolic::MultiExpression& shape) {
    // A dim of extent 1 takes the stride a row-major layout gives it, which keeps contiguous operands linear.
    symbolic::MultiExpression strides(dims.size());
    symbolic::Expression inner = symbolic::one();
    for (size_t p = dims.size(); p-- > 0;) {
        strides[p] = dims[p] >= 0 ? access.strides.at(dims[p]) : inner;
        inner = symbolic::mul(strides[p], shape[p]);
    }
    return math::tensor::TensorLayout(shape, strides, access.offset);
}

} // namespace

bool Einsum2MatMul::analyze(const EinsumCluster& cluster, MatMulAnalysis& analysis) const {
    // Two operands multiplied, without scaling or subtraction, into an element of memory.
    if (cluster.inputs.size() != 2 || cluster.subtraction || !cluster.output_node ||
        cluster.output_edge->base_type().type_id() == types::TypeID::Scalar) {
        return false;
    }
    // A rectangular iteration space: no dim's start or end depends on another dim (triangular access).
    for (auto& dim : cluster.dims) {
        for (auto& other : cluster.dims) {
            if (symbolic::uses(dim.init, other.indvar) || symbolic::uses(dim.bound, other.indvar)) {
                return false;
            }
        }
    }
    std::array<std::optional<LinearAccess>, 2> inputs = {cluster.linear_access(0), cluster.linear_access(1)};
    auto y = cluster.linear_access(-1);
    if (!inputs[0] || !inputs[1] || !y) {
        return false;
    }

    // Roles with A as the first input and B as the second.
    std::array<int, 4> role_dims = {-1, -1, -1, -1};
    for (size_t d = 0; d < cluster.dims.size(); ++d) {
        bool a = inputs[0]->uses(d), b = inputs[1]->uses(d), c = y->uses(d);
        Role role;
        if (a && b && c) {
            role = Batch;
        } else if (a && c) {
            role = M;
        } else if (b && c) {
            role = N;
        } else if (a && b) {
            role = K;
        } else {
            return false;
        }
        if (role_dims[role] != -1) {
            return false;
        }
        role_dims[role] = static_cast<int>(d);
    }
    // Products that sum nothing are elementwise.
    if (role_dims[K] == -1) {
        return false;
    }
    analysis.a_idx = 0;
    analysis.b_idx = 1;
    // Y = A B is Y^T = B^T A^T: keep Y row-major where possible.
    if (role_dims[M] != -1 && role_dims[N] != -1 && !symbolic::eq(y->strides.at(role_dims[N]), symbolic::one()) &&
        symbolic::eq(y->strides.at(role_dims[M]), symbolic::one())) {
        std::swap(analysis.a_idx, analysis.b_idx);
        std::swap(role_dims[M], role_dims[N]);
    }

    std::array<symbolic::Symbol, 4> indvars;
    std::array<symbolic::Expression, 4> extents;
    for (int role = Batch; role <= K; ++role) {
        if (role_dims[role] == -1) {
            indvars[role] = SymEngine::null;
            extents[role] = symbolic::one();
        } else {
            auto& dim = cluster.dims.at(role_dims[role]);
            indvars[role] = dim.indvar;
            extents[role] = symbolic::sub(dim.bound, dim.init);
        }
    }
    analysis.indvar_batch = indvars[Batch];
    analysis.indvar_outer_1 = indvars[M];
    analysis.indvar_outer_2 = indvars[N];
    analysis.indvar_inner = indvars[K];
    analysis.batch = extents[Batch];
    analysis.m = extents[M];
    analysis.n = extents[N];
    analysis.k = extents[K];

    auto layout = [&](const LinearAccess& access, Role outer, Role inner) {
        std::vector<int> dims = {role_dims[outer], role_dims[inner]};
        symbolic::MultiExpression shape = {extents[outer], extents[inner]};
        if (role_dims[Batch] != -1) {
            dims.insert(dims.begin(), role_dims[Batch]);
            shape.insert(shape.begin(), extents[Batch]);
        }
        return operand_layout(access, dims, shape);
    };
    analysis.layout_a = layout(*inputs[analysis.a_idx], M, K);
    analysis.layout_b = layout(*inputs[analysis.b_idx], K, N);
    analysis.layout_y = layout(*y, M, N);

    // Determine and check the element types from the reduction core.
    analysis.input_type = cluster.in_edges.at(analysis.a_idx)->base_type().primitive_type();
    if (analysis.input_type == types::PrimitiveType::Void ||
        cluster.in_edges.at(analysis.b_idx)->base_type().primitive_type() != analysis.input_type) {
        return false;
    }
    analysis.output_type = cluster.output_edge->base_type().primitive_type();
    if (analysis.output_type == types::PrimitiveType::Void) {
        return false;
    }
    // Widened operands sum in the type they are widened to, which must be the output's.
    if (cluster.compute_type != types::PrimitiveType::Void) {
        if (cluster.compute_type != analysis.output_type) {
            return false;
        }
        analysis.accumulator_type = cluster.compute_type;
    }
    return true;
}

bool Einsum2MatMul::can_be_applied(const EinsumCluster& cluster) const {
    MatMulAnalysis analysis;
    return this->analyze(cluster, analysis);
}

ReplaceOutcome Einsum2MatMul::replace(EinsumReplacementContext& context, const EinsumCluster& cluster) const {
    using Dir = passes::LibNodeExpander::InputUse;

    // --- Applicability (mirrors Einsum2Gemm, restricted to the canonical MatMul form) ---

    MatMulAnalysis analysis;
    if (!this->analyze(cluster, analysis)) {
        return context.unapplicable();
    }

    // --- Replacement ---

    // The loops add to Y; a fill zeroing exactly Y right before them makes the MatMul overwrite it instead.
    auto* zero_fill = find_output_zero_fill(cluster);

    std::vector<Dir> access_dirs(cluster.inputs.size(), Dir::IndirectRead);
    access_dirs.at(access_dirs.size() - 1) = Dir::IndirectReadWrite;
    auto standalone = context.replacement_requires_access_nodes(access_dirs, true);
    if (!standalone) {
        return context.unable();
    }

    auto& builder = standalone->builder();
    auto& sequence = standalone->replace_with_sequence();
    auto& block = builder.add_block(sequence, cluster.block->debug_info());

    auto& a_access = standalone->add_indirect_read_access(block, static_cast<size_t>(analysis.a_idx));
    auto& b_access = standalone->add_indirect_read_access(block, static_cast<size_t>(analysis.b_idx));
    auto& y_access = standalone->add_output_access(block, 0);

    auto& matmul_node =
        analysis.accumulator_type == types::PrimitiveType::Void
            ? builder.add_library_node<math::tensor::MatMulNode>(
                  block,
                  cluster.block->debug_info(),
                  analysis.layout_a.value(),
                  analysis.layout_b.value(),
                  analysis.input_type,
                  &analysis.layout_y.value()
              )
            : builder.add_library_node<math::tensor::MatMulNode>(
                  block,
                  cluster.block->debug_info(),
                  analysis.layout_a.value(),
                  analysis.layout_b.value(),
                  math::tensor::ContractionTypes{analysis.input_type, analysis.accumulator_type, analysis.output_type},
                  &analysis.layout_y.value()
              );

    types::Scalar scalar_type = types::Scalar(analysis.input_type);
    types::Pointer tensor_a(scalar_type);
    types::Pointer tensor_b(scalar_type);
    types::Pointer tensor_y(
        types::Scalar(analysis.accumulator_type == types::PrimitiveType::Void ? analysis.input_type : analysis.output_type)
    );
    builder.add_computational_memlet(block, y_access, matmul_node, "Y", {}, tensor_y, cluster.block->debug_info());
    builder.add_computational_memlet(block, a_access, matmul_node, "A", {}, tensor_a, cluster.block->debug_info());
    builder.add_computational_memlet(block, b_access, matmul_node, "B", {}, tensor_b, cluster.block->debug_info());

    if (zero_fill) {
        auto& parent = static_cast<structured_control_flow::Sequence&>(*zero_fill->get_parent());
        builder.remove_child(parent, parent.index(*zero_fill));
    } else {
        static_cast<math::tensor::MatMulNode&>(matmul_node).set_accumulate(symbolic::__true__());
    }

    return standalone->successfully_expanded();
}

} // namespace sdfg::einsum
