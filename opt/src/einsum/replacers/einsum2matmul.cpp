#include "sdfg/einsum/replacers/einsum2matmul.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <vector>

#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h"
#include "sdfg/einsum/replacers/einsum_result.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/tensor.h"
#include "sdfg/types/type.h"
#include "sdfg/types/utils.h"

namespace sdfg::einsum {

namespace {

enum Role { Batch = 0, M = 1, N = 2, K = 3 };

} // namespace

bool Einsum2MatMul::analyze(const EinsumCluster& cluster, MatMulAnalysis& analysis) const {
    auto split = split_operands(cluster);
    if (!split || split->operands.size() != 2) {
        return false;
    }
    analysis.factors = split->factors;
    std::vector<int> operands = split->operands;
    std::vector<LinearAccess> inputs = split->accesses;
    auto* y = &split->y;

    // Roles with A as the first operand and B as the second.
    std::array<int, 4> role_dims = {-1, -1, -1, -1};
    for (size_t d = 0; d < cluster.dims.size(); ++d) {
        bool a = inputs[0].uses(d), b = inputs[1].uses(d), c = y->uses(d);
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
    // Products that sum nothing are elementwise; dot products, without M and N, are worth no call and stay loops.
    if (role_dims[K] == -1 || (role_dims[M] == -1 && role_dims[N] == -1)) {
        return false;
    }
    // Y = A B is Y^T = B^T A^T: keep Y row-major where possible.
    auto unit = [](const LinearAccess& access, int dim) {
        return symbolic::eq(access.strides.at(dim), symbolic::one());
    };
    bool swap = false;
    if (role_dims[M] != -1 && role_dims[N] != -1) {
        swap = !unit(*y, role_dims[N]) && unit(*y, role_dims[M]);
    } else {
        // A matrix-vector product multiplies from either side, whichever order detection found the operands in: read
        // the matrix row-major, as A with K or as B with N contiguous.
        bool matrix_is_a = role_dims[M] != -1;
        auto& matrix = inputs[matrix_is_a ? 0 : 1];
        int other = role_dims[matrix_is_a ? M : N];
        int contiguous = matrix_is_a ? role_dims[K] : other;
        int strided = matrix_is_a ? other : role_dims[K];
        swap = !unit(matrix, contiguous) && unit(matrix, strided);
    }
    if (swap) {
        std::swap(operands[0], operands[1]);
        std::swap(inputs[0], inputs[1]);
        std::swap(role_dims[M], role_dims[N]);
    }
    analysis.a_idx = operands[0];
    analysis.b_idx = operands[1];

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
        return dims_layout(access, dims, shape);
    };
    analysis.layout_a = layout(inputs[0], M, K);
    analysis.layout_b = layout(inputs[1], K, N);
    analysis.layout_y = layout(*y, M, N);
    // Every point of Y's dims is its own element of Y.
    std::vector<int> y_dims;
    std::vector<symbolic::Expression> y_extents;
    for (Role role : {Batch, M, N}) {
        if (role_dims[role] != -1) {
            y_dims.push_back(role_dims[role]);
            y_extents.push_back(extents[role]);
        }
    }
    if (!injective(*y, y_dims, y_extents)) {
        return false;
    }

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
    // Factors scale the sum in its own type.
    return factors_of_type(cluster, analysis.factors, analysis.element_type());
}

bool Einsum2MatMul::can_be_applied(const EinsumCluster& cluster) const {
    MatMulAnalysis analysis;
    return this->analyze(cluster, analysis);
}

ReplaceOutcome Einsum2MatMul::replace(EinsumReplacementContext& context, const EinsumCluster& cluster) const {
    using Dir = passes::LibNodeExpander::InputUse;

    MatMulAnalysis analysis;
    if (!this->analyze(cluster, analysis)) {
        return context.unapplicable();
    }

    // A and B, and Y after the inputs; factors are read from the cluster's inputs as they are.
    std::vector<Dir> access_dirs(cluster.inputs.size() + 1, Dir::Skip);
    access_dirs.at(analysis.a_idx) = Dir::IndirectRead;
    access_dirs.at(analysis.b_idx) = Dir::IndirectRead;
    access_dirs.back() = Dir::IndirectReadWrite;
    auto standalone = context.replacement_requires_access_nodes(access_dirs, true);
    if (!standalone) {
        return context.unable();
    }

    auto& builder = standalone->builder();
    auto& sequence = standalone->replace_with_sequence();
    auto debug_info = cluster.block->debug_info();
    EinsumResult
        result(builder, sequence, cluster, analysis.factors, analysis.layout_y.value(), analysis.element_type(), true);
    auto layout_y = result.layout();

    auto& block = builder.add_block(sequence, debug_info);
    EinsumInputAccesses inputs(cluster, *standalone, block);
    auto& a_access = inputs(analysis.a_idx);
    auto& b_access = inputs(analysis.b_idx);
    auto& y_access = result.access(block, *standalone);
    auto& matmul = static_cast<math::tensor::MatMulNode&>(
        analysis.accumulator_type == types::PrimitiveType::Void
            ? builder.add_library_node<math::tensor::MatMulNode>(
                  block, debug_info, analysis.layout_a.value(), analysis.layout_b.value(), analysis.input_type, &layout_y
              )
            : builder.add_library_node<math::tensor::MatMulNode>(
                  block,
                  debug_info,
                  analysis.layout_a.value(),
                  analysis.layout_b.value(),
                  math::tensor::ContractionTypes{analysis.input_type, analysis.accumulator_type, analysis.output_type},
                  &layout_y
              )
    );
    types::Pointer input_pointer{types::Scalar(analysis.input_type)};
    types::Pointer y_pointer{types::Scalar(analysis.element_type())};
    builder.add_computational_memlet(block, y_access, matmul, "Y", {}, y_pointer, debug_info);
    builder.add_computational_memlet(block, a_access, matmul, "A", {}, input_pointer, debug_info);
    builder.add_computational_memlet(block, b_access, matmul, "B", {}, input_pointer, debug_info);
    if (result.accumulate()) {
        matmul.set_accumulate(symbolic::__true__());
    }
    result.finish();
    return standalone->successfully_expanded();
}

} // namespace sdfg::einsum
