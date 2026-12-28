#include "sdfg/einsum/replacers/einsum2matmul.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <vector>

#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/tensor.h"
#include "sdfg/types/type.h"
#include "sdfg/types/utils.h"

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
    if (!cluster.output_node) {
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
    // Two operands, which the dims index, and any scalar factors, as alpha or the -1 of a subtraction.
    std::vector<int> operands;
    std::vector<LinearAccess> inputs;
    analysis.factors.clear();
    for (size_t i = 0; i < cluster.inputs.size(); ++i) {
        auto access = cluster.linear_access(static_cast<int>(i));
        if (!access) {
            return false;
        }
        bool indexed = false;
        for (size_t d = 0; d < cluster.dims.size(); ++d) {
            indexed |= access->uses(d);
        }
        if (indexed) {
            operands.push_back(static_cast<int>(i));
            inputs.push_back(*access);
        } else {
            analysis.factors.push_back(static_cast<int>(i));
        }
    }
    auto y = cluster.linear_access(-1);
    if (operands.size() != 2 || !y) {
        return false;
    }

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
    // Products that sum nothing are elementwise.
    if (role_dims[K] == -1) {
        return false;
    }
    // Y = A B is Y^T = B^T A^T: keep Y row-major where possible.
    if (role_dims[M] != -1 && role_dims[N] != -1 && !symbolic::eq(y->strides.at(role_dims[N]), symbolic::one()) &&
        symbolic::eq(y->strides.at(role_dims[M]), symbolic::one())) {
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
        return operand_layout(access, dims, shape);
    };
    analysis.layout_a = layout(inputs[0], M, K);
    analysis.layout_b = layout(inputs[1], K, N);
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
    // Factors scale the sum in its own type.
    for (int factor : analysis.factors) {
        auto& edge = cluster.in_edges.at(factor);
        if (edge && edge->base_type().primitive_type() != analysis.element_type()) {
            return false;
        }
    }
    return true;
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

    // The loops add to Y; a fill zeroing exactly Y right before them makes the MatMul overwrite it instead.
    auto* zero_fill = find_output_zero_fill(cluster);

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
    types::Scalar y_element(analysis.element_type());
    types::Pointer y_pointer(y_element);
    const auto& result = cluster.output_node->data();
    const bool scalar_y = builder.subject().type(result).type_id() == types::TypeID::Scalar;
    const bool scaled = !analysis.factors.empty();

    // What the MatMul writes: Y itself; with factors, a dense buffer they scale into Y after; for a scalar Y, which
    // has no memory, an array of one element.
    std::string target = result;
    auto layout_y = analysis.layout_y.value();
    if (scaled) {
        target = builder.find_new_name("_einsum_product");
        builder.add_container(target, y_pointer);
        layout_y = math::tensor::TensorLayout(layout_y.shape());
        stdlib::add_malloc_block(
            builder,
            sequence,
            target,
            symbolic::mul(layout_y.total_elements(), types::get_type_size(y_element, false)),
            y_pointer,
            debug_info
        );
    } else if (scalar_y) {
        target = builder.find_new_name("_einsum_y");
        builder.add_container(target, types::Array(y_element, symbolic::one()));
    }
    auto& block = builder.add_block(sequence, debug_info);
    auto& a_access = standalone->add_indirect_read_access(block, static_cast<size_t>(analysis.a_idx));
    auto& b_access = standalone->add_indirect_read_access(block, static_cast<size_t>(analysis.b_idx));
    auto& y_access = target == result ? standalone->add_output_access(block, 0) : builder.add_access(block, target);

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
    builder.add_computational_memlet(block, y_access, matmul, "Y", {}, y_pointer, debug_info);
    builder.add_computational_memlet(block, a_access, matmul, "A", {}, input_pointer, debug_info);
    builder.add_computational_memlet(block, b_access, matmul, "B", {}, input_pointer, debug_info);
    const bool accumulate = zero_fill == nullptr;
    if (accumulate && !scaled) {
        matmul.set_accumulate(symbolic::__true__());
    }

    if (scaled) {
        scale_into_result(builder, sequence, cluster, analysis, target, accumulate);
        stdlib::add_free_block(builder, sequence, target, y_pointer, debug_info);
    } else if (scalar_y) {
        auto copy = [&](const std::string& from, const std::string& to, bool before) {
            auto& copy_block = before ? builder.add_block_before(sequence, block, debug_info)
                                      : builder.add_block(sequence, debug_info);
            auto& assign = builder.add_tasklet(copy_block, data_flow::TaskletCode::assign, "_out", {"_in"});
            types::Array array(y_element, symbolic::one());
            auto subset = [&](const std::string& name) {
                return name == result ? data_flow::Subset{} : data_flow::Subset{symbolic::zero()};
            };
            auto type = [&](const std::string& name) -> const types::IType& {
                return name == result ? static_cast<const types::IType&>(y_element) : array;
            };
            builder.add_computational_memlet(
                copy_block, builder.add_access(copy_block, from), assign, "_in", subset(from), type(from)
            );
            builder.add_computational_memlet(
                copy_block, assign, "_out", builder.add_access(copy_block, to), subset(to), type(to)
            );
        };
        copy(result, target, true);
        copy(target, result, false);
    }

    if (zero_fill) {
        auto& parent = static_cast<structured_control_flow::Sequence&>(*zero_fill->get_parent());
        builder.remove_child(parent, parent.index(*zero_fill));
    }
    return standalone->successfully_expanded();
}

void Einsum2MatMul::scale_into_result(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Sequence& sequence,
    const EinsumCluster& cluster,
    const MatMulAnalysis& analysis,
    const std::string& product,
    bool accumulate
) const {
    auto debug_info = cluster.block->debug_info();
    types::Scalar element(analysis.element_type());
    types::Pointer pointer(element);
    const bool fp = types::is_floating_point(element.primitive_type());
    const auto& result = cluster.output_node->data();
    const bool scalar_y = builder.subject().type(result).type_id() == types::TypeID::Scalar;

    // for each element of Y: Y (+)= f_1 * ... * f_n * product
    auto& layout_y = analysis.layout_y.value();
    auto* scope = &sequence;
    symbolic::MultiExpression index;
    for (auto& extent : layout_y.shape()) {
        auto indvar = symbolic::symbol(builder.find_new_name("_e"));
        builder.add_container(indvar->get_name(), types::Scalar(types::PrimitiveType::Int64));
        scope = &builder
                     .add_map(
                         *scope,
                         indvar,
                         symbolic::Lt(indvar, extent),
                         symbolic::zero(),
                         symbolic::add(indvar, symbolic::one()),
                         structured_control_flow::ScheduleType_Sequential::create(),
                         debug_info
                     )
                     .root();
        index.push_back(indvar);
    }
    auto& block = builder.add_block(*scope, debug_info);

    struct Value {
        data_flow::AccessNode* node;
        data_flow::Subset subset;
        std::unique_ptr<types::IType> type;
    };
    auto temporary = [&]() -> Value {
        auto name = builder.find_new_name("_einsum_scaled");
        builder.add_container(name, element);
        return {&builder.add_access(block, name, debug_info), {}, element.clone()};
    };
    auto binary = [&](data_flow::TaskletCode code, const Value& lhs, const Value& rhs) {
        auto& tasklet = builder.add_tasklet(block, code, "_out", {"_in1", "_in2"}, debug_info);
        builder.add_computational_memlet(block, *lhs.node, tasklet, "_in1", lhs.subset, *lhs.type, debug_info);
        builder.add_computational_memlet(block, *rhs.node, tasklet, "_in2", rhs.subset, *rhs.type, debug_info);
        auto out = temporary();
        builder.add_computational_memlet(block, tasklet, "_out", *out.node, {}, element, debug_info);
        return out;
    };

    math::tensor::TensorLayout dense(layout_y.shape());
    Value value{&builder.add_access(block, product, debug_info), {dense.resolve_element(index)}, pointer.clone()};
    for (int factor : analysis.factors) {
        auto* source = cluster.input_nodes.at(cluster.inputs.at(factor));
        Value scale;
        if (!source) {
            // The -1 of a subtraction.
            scale = {&builder.add_constant(block, fp ? "-1.0" : "-1", element, debug_info), {}, element.clone()};
        } else if (auto* constant = dynamic_cast<data_flow::ConstantNode*>(source)) {
            scale = {&builder.add_constant(block, constant->data(), constant->type(), debug_info), {}, element.clone()};
        } else {
            auto& edge = *cluster.in_edges.at(factor);
            scale = {
                &builder.add_access(block, static_cast<data_flow::AccessNode*>(source)->data(), debug_info),
                edge.subset(),
                edge.base_type().clone()
            };
        }
        value = binary(fp ? data_flow::TaskletCode::fp_mul : data_flow::TaskletCode::int_mul, value, scale);
    }

    data_flow::Subset y_subset = scalar_y ? data_flow::Subset{} : data_flow::Subset{layout_y.resolve_element(index)};
    const types::IType& y_type = scalar_y ? static_cast<const types::IType&>(element) : pointer;
    if (accumulate) {
        Value y{&builder.add_access(block, result, debug_info), y_subset, y_type.clone()};
        value = binary(fp ? data_flow::TaskletCode::fp_add : data_flow::TaskletCode::int_add, y, value);
    }
    auto& store = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"}, debug_info);
    builder.add_computational_memlet(block, *value.node, store, "_in", value.subset, *value.type, debug_info);
    builder.add_computational_memlet(
        block, store, "_out", builder.add_access(block, result, debug_info), y_subset, y_type, debug_info
    );
}

} // namespace sdfg::einsum
