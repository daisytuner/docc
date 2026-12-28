#include "sdfg/einsum/replacers/einsum_result.h"

#include <algorithm>
#include <numeric>

#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/array.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/types/utils.h"

namespace sdfg::einsum {

std::optional<EinsumOperands> split_operands(const EinsumCluster& cluster) {
    if (!cluster.output_node) {
        return std::nullopt;
    }
    for (auto& dim : cluster.dims) {
        for (auto& other : cluster.dims) {
            if (symbolic::uses(dim.init, other.indvar) || symbolic::uses(dim.bound, other.indvar)) {
                return std::nullopt;
            }
        }
    }
    for (auto& [connector, node] : cluster.input_nodes) {
        auto* access = dynamic_cast<const data_flow::AccessNode*>(node);
        if (access && !dynamic_cast<const data_flow::ConstantNode*>(access) &&
            access->data() == cluster.output_node->data()) {
            return std::nullopt;
        }
    }
    EinsumOperands result;
    for (size_t i = 0; i < cluster.inputs.size(); ++i) {
        auto access = cluster.linear_access(static_cast<int>(i));
        if (!access) {
            return std::nullopt;
        }
        bool indexed = false;
        for (size_t d = 0; d < cluster.dims.size(); ++d) {
            indexed |= access->uses(d);
        }
        if (indexed) {
            result.operands.push_back(static_cast<int>(i));
            result.accesses.push_back(*access);
        } else {
            result.factors.push_back(static_cast<int>(i));
        }
    }
    auto y = cluster.linear_access(-1);
    if (!y) {
        return std::nullopt;
    }
    result.y = *y;
    return result;
}

data_flow::AccessNode& EinsumInputAccesses::operator()(int input_idx) {
    auto* source = dynamic_cast<const data_flow::AccessNode*>(cluster_.input_nodes.at(cluster_.inputs.at(input_idx)));
    if (!source || dynamic_cast<const data_flow::ConstantNode*>(source)) {
        return standalone_.add_indirect_read_access(block_, static_cast<size_t>(input_idx));
    }
    auto& access = accesses_[source->data()];
    if (!access) {
        access = &standalone_.add_indirect_read_access(block_, static_cast<size_t>(input_idx));
    }
    return *access;
}

math::tensor::TensorLayout
dims_layout(const LinearAccess& access, const std::vector<int>& dims, const symbolic::MultiExpression& shape) {
    // A dim of extent 1 takes the stride a row-major layout gives it, which keeps contiguous operands linear.
    symbolic::MultiExpression strides(dims.size());
    symbolic::Expression inner = symbolic::one();
    for (size_t p = dims.size(); p-- > 0;) {
        strides[p] = dims[p] >= 0 ? access.strides.at(dims[p]) : inner;
        inner = symbolic::mul(strides[p], shape[p]);
    }
    return math::tensor::TensorLayout(shape, strides, access.offset);
}

namespace {

/// Whether @p lhs >= @p rhs holds for sure: they are equal, or differ by a non-negative integer.
bool at_least(const symbolic::Expression& lhs, const symbolic::Expression& rhs) {
    auto slack = symbolic::expand(symbolic::sub(lhs, rhs));
    return symbolic::eq(slack, symbolic::zero()) ||
           (SymEngine::is_a<SymEngine::Integer>(*slack) &&
            !SymEngine::rcp_static_cast<const SymEngine::Integer>(slack)->is_negative());
}

} // namespace

bool injective(const LinearAccess& access, const std::vector<int>& dims, const std::vector<symbolic::Expression>& extents) {
    std::vector<size_t> order(dims.size());
    std::iota(order.begin(), order.end(), 0);
    auto magnitude = [](const symbolic::Expression& stride) {
        auto expanded = symbolic::expand(stride);
        if (SymEngine::is_a<SymEngine::Integer>(*expanded) &&
            SymEngine::rcp_static_cast<const SymEngine::Integer>(expanded)->is_negative()) {
            return symbolic::expand(symbolic::mul(symbolic::integer(-1), expanded));
        }
        return expanded;
    };
    do {
        // Innermost first: each stride at least spans the dims inside it.
        symbolic::Expression span = symbolic::one();
        bool nests = true;
        for (size_t p = 0; p < order.size() && nests; ++p) {
            auto stride = magnitude(access.strides.at(dims[order[p]]));
            nests = !symbolic::eq(stride, symbolic::zero()) && at_least(stride, span);
            span = symbolic::mul(stride, extents[order[p]]);
        }
        if (nests) {
            return true;
        }
    } while (std::next_permutation(order.begin(), order.end()));
    return false;
}

bool factors_of_type(const EinsumCluster& cluster, const std::vector<int>& factors, types::PrimitiveType type) {
    for (int factor : factors) {
        auto& edge = cluster.in_edges.at(factor);
        if (edge && edge->base_type().primitive_type() != type) {
            return false;
        }
    }
    return true;
}

namespace {

bool scalar_result(builder::StructuredSDFGBuilder& builder, const EinsumCluster& cluster) {
    return builder.subject().type(cluster.output_node->data()).type_id() == types::TypeID::Scalar;
}

} // namespace

EinsumResult::EinsumResult(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Sequence& sequence,
    const EinsumCluster& cluster,
    std::vector<int> factors,
    math::tensor::TensorLayout layout_y,
    types::PrimitiveType element,
    bool node_accumulates
)
    : builder_(builder), sequence_(sequence), cluster_(cluster), factors_(std::move(factors)),
      layout_y_(std::move(layout_y)), element_(element), zero_fill_(find_output_zero_fill(cluster)) {
    direct_ = !scalar_result(builder, cluster) && factors_.empty() && (node_accumulates || zero_fill_);
    if (direct_) {
        return;
    }
    types::Scalar scalar(element_);
    buffer_ = builder_.find_new_name("_einsum_result");
    if (layout_y_.shape().empty()) {
        scalar_buffer_ = true;
        builder_.add_container(buffer_, scalar);
        return;
    }
    auto elements = layout_y_.total_elements();
    // A single element lives on the stack, as the sum of a dot product.
    if (symbolic::eq(elements, symbolic::one())) {
        local_buffer_ = true;
        builder_.add_container(buffer_, types::Array(scalar, symbolic::one()));
        return;
    }
    types::Pointer pointer(scalar);
    builder_.add_container(buffer_, pointer);
    stdlib::add_malloc_block(
        builder_,
        sequence_,
        buffer_,
        symbolic::mul(elements, types::get_type_size(scalar, false)),
        pointer,
        cluster_.block->debug_info()
    );
}

math::tensor::TensorLayout EinsumResult::layout() const {
    return direct_ ? layout_y_ : math::tensor::TensorLayout(layout_y_.shape());
}

data_flow::AccessNode& EinsumResult::
    access(structured_control_flow::Block& block, passes::LibNodeExpander::AccessNodeExpand& standalone) {
    if (direct_) {
        return standalone.add_output_access(block, 0);
    }
    return builder_.add_access(block, buffer_, cluster_.block->debug_info());
}

void EinsumResult::finish() {
    auto debug_info = cluster_.block->debug_info();
    if (!direct_) {
        // for each element of Y: Y (+)= f_1 * ... * f_n * buffer
        types::Scalar element(element_);
        types::Pointer pointer(element);
        types::Array local(element, symbolic::one());
        const bool fp = types::is_floating_point(element_);
        const auto& result = cluster_.output_node->data();
        const bool scalar_y = scalar_result(builder_, cluster_);

        auto* scope = &sequence_;
        symbolic::MultiExpression index;
        for (auto& extent : layout_y_.shape()) {
            auto indvar = symbolic::symbol(builder_.find_new_name("_e"));
            builder_.add_container(indvar->get_name(), types::Scalar(types::PrimitiveType::Int64));
            scope = &builder_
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
        auto& block = builder_.add_block(*scope, debug_info);

        struct Value {
            data_flow::AccessNode* node;
            data_flow::Subset subset;
            std::unique_ptr<types::IType> type;
        };
        auto binary = [&](data_flow::TaskletCode code, const Value& lhs, const Value& rhs) {
            auto& tasklet = builder_.add_tasklet(block, code, "_out", {"_in1", "_in2"}, debug_info);
            builder_.add_computational_memlet(block, *lhs.node, tasklet, "_in1", lhs.subset, *lhs.type, debug_info);
            builder_.add_computational_memlet(block, *rhs.node, tasklet, "_in2", rhs.subset, *rhs.type, debug_info);
            auto name = builder_.find_new_name("_einsum_scaled");
            builder_.add_container(name, element);
            Value out{&builder_.add_access(block, name, debug_info), {}, element.clone()};
            builder_.add_computational_memlet(block, tasklet, "_out", *out.node, {}, element, debug_info);
            return out;
        };

        Value value = scalar_buffer_ ? Value{&builder_.add_access(block, buffer_, debug_info), {}, element.clone()}
                      : local_buffer_
                          ? Value{&builder_.add_access(block, buffer_, debug_info), {symbolic::zero()}, local.clone()}
                          : Value{
                                &builder_.add_access(block, buffer_, debug_info),
                                {math::tensor::TensorLayout(layout_y_.shape()).resolve_element(index)},
                                pointer.clone()
                            };
        for (int factor : factors_) {
            auto* source = cluster_.input_nodes.at(cluster_.inputs.at(factor));
            Value scale;
            if (!source) {
                // The -1 of a subtraction.
                scale = {&builder_.add_constant(block, fp ? "-1.0" : "-1", element, debug_info), {}, element.clone()};
            } else if (auto* constant = dynamic_cast<data_flow::ConstantNode*>(source)) {
                scale = {
                    &builder_.add_constant(block, constant->data(), constant->type(), debug_info), {}, element.clone()
                };
            } else {
                auto& edge = *cluster_.in_edges.at(factor);
                scale = {
                    &builder_.add_access(block, static_cast<data_flow::AccessNode*>(source)->data(), debug_info),
                    edge.subset(),
                    edge.base_type().clone()
                };
            }
            value = binary(fp ? data_flow::TaskletCode::fp_mul : data_flow::TaskletCode::int_mul, value, scale);
        }

        data_flow::Subset y_subset = scalar_y ? data_flow::Subset{}
                                              : data_flow::Subset{layout_y_.resolve_element(index)};
        const types::IType& y_type = scalar_y ? static_cast<const types::IType&>(element) : pointer;
        if (!zero_fill_) {
            Value y{&builder_.add_access(block, result, debug_info), y_subset, y_type.clone()};
            value = binary(fp ? data_flow::TaskletCode::fp_add : data_flow::TaskletCode::int_add, y, value);
        }
        auto& store = builder_.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"}, debug_info);
        builder_.add_computational_memlet(block, *value.node, store, "_in", value.subset, *value.type, debug_info);
        builder_.add_computational_memlet(
            block, store, "_out", builder_.add_access(block, result, debug_info), y_subset, y_type, debug_info
        );

        if (!local_buffer_ && !scalar_buffer_) {
            stdlib::add_free_block(builder_, sequence_, buffer_, pointer, debug_info);
        }
    }

    if (zero_fill_) {
        auto& parent = static_cast<structured_control_flow::Sequence&>(*zero_fill_->get_parent());
        builder_.remove_child(parent, parent.index(*zero_fill_));
    }
}

} // namespace sdfg::einsum
