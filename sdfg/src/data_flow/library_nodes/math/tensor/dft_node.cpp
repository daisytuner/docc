#include "sdfg/data_flow/library_nodes/math/tensor/dft_node.h"

#include <iomanip>
#include <numbers>
#include <sstream>
#include <string>

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/library_nodes/math/cmath/cmath_node.h"
#include "sdfg/data_flow/pointer_metadata.h"
#include "sdfg/exceptions.h"
#include "sdfg/structured_control_flow/for.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/types/type.h"
#include "sdfg/types/utils.h"

namespace sdfg {
namespace math {
namespace tensor {

DFTNode::DFTNode(
    size_t element_id,
    const DebugInfo& debug_info,
    const graph::Vertex vertex,
    data_flow::DataFlowGraph& parent,
    const TensorLayout& y_layout,
    const TensorLayout& x_layout,
    const data_flow::ImplementationType& impl_type
)
    : TensorNode(element_id, debug_info, vertex, parent, LibraryNodeType_DFT, {}, {"Y", "X"}, impl_type),
      y_layout_(y_layout), x_layout_(x_layout) {}

const TensorLayout& DFTNode::y_layout() const { return this->y_layout_; }

const TensorLayout& DFTNode::x_layout() const { return this->x_layout_; }

symbolic::Expression DFTNode::dft_size() const { return this->y_layout_.get_dim(this->y_layout_.dims() - 2); }

symbolic::Expression DFTNode::num_dfts() const {
    symbolic::Expression n = symbolic::one();
    for (size_t i = 0; i + 2 < this->y_layout_.dims(); ++i) {
        n = symbolic::mul(n, this->y_layout_.get_dim(i));
    }
    return n;
}

bool DFTNode::supports_integer_types() const { return false; }

void DFTNode::validate(const Function& function) const {
    TensorNode::validate(function);

    auto& graph = this->get_parent();
    const auto* y_edge = graph.in_edge_for_connector(*this, "Y");
    const auto* x_edge = graph.in_edge_for_connector(*this, "X");
    if (!y_edge || !x_edge) {
        throw InvalidSDFGException("DFTNode: Expected memlets at connectors Y and X");
    }

    if (this->y_layout_.dims() < 2) {
        throw InvalidSDFGException(
            "DFTNode: Expected rank >= 2 ([..., L, 2]) but got rank " + std::to_string(this->y_layout_.dims())
        );
    }
    if (this->x_layout_.shape().size() != this->y_layout_.shape().size()) {
        throw InvalidSDFGException("DFTNode: X and Y must have the same rank");
    }
    for (size_t i = 0; i < this->y_layout_.dims(); ++i) {
        if (!symbolic::eq(this->x_layout_.get_dim(i), this->y_layout_.get_dim(i))) {
            throw InvalidSDFGException(
                "DFTNode: Shapes of X and Y differ: " + this->x_layout_.toStr() + " vs " + this->y_layout_.toStr()
            );
        }
    }
    if (!symbolic::eq(this->y_layout_.get_dim(this->y_layout_.dims() - 1), symbolic::integer(2))) {
        throw InvalidSDFGException("DFTNode: Last dimension must hold (real, imag) pairs and have size 2");
    }
    if (!SymEngine::is_a<SymEngine::Integer>(*this->dft_size())) {
        throw InvalidSDFGException("DFTNode: The DFT size must be a constant but got " + this->dft_size()->__str__());
    }

    auto prim = y_edge->base_type().primitive_type();
    if (!types::is_floating_point(prim)) {
        throw InvalidSDFGException(
            "DFTNode: Expected floating point data but got: " + std::string(types::primitive_type_to_string(prim))
        );
    }
}

symbolic::SymbolSet DFTNode::symbols() const {
    symbolic::SymbolSet syms;
    this->y_layout_.collect_symbols(syms);
    this->x_layout_.collect_symbols(syms);
    return syms;
}

void DFTNode::replace(const symbolic::Expression old_expression, const symbolic::Expression new_expression) {
    this->y_layout_.replace_symbols(old_expression, new_expression);
    this->x_layout_.replace_symbols(old_expression, new_expression);
}

void DFTNode::replace(const symbolic::ExpressionMapping& replacements) {
    this->y_layout_.replace_symbols(replacements);
    this->x_layout_.replace_symbols(replacements);
}

passes::LibNodeExpander::ExpandOutcome DFTNode::
    expand(passes::LibNodeExpander::ExpandContext& context, structured_control_flow::Block& block) {
    auto& dataflow = this->get_parent();
    if (dataflow.in_degree(*this) != 2 || dataflow.out_degree(*this) != 0) {
        return context.unable();
    }
    if (!SymEngine::is_a<SymEngine::Integer>(*this->dft_size())) {
        return context.unable();
    }

    auto edges = dataflow.in_edges_by_connector(*this);
    auto& y_edge = *edges.at(Y_INPUT_IDX);
    auto& x_edge = *edges.at(X_INPUT_IDX);

    using Use = passes::LibNodeExpander::InputUse;
    auto standalone = context.replacement_requires_access_nodes({Use::IndirectReadWrite, Use::IndirectRead});
    if (!standalone) {
        return context.unable();
    }

    auto& builder = standalone->builder();
    auto& new_sequence = standalone->replace_with_sequence();
    const auto& dbg = this->debug_info();

    const types::PrimitiveType prim = y_edge.base_type().primitive_type();
    const types::Scalar scalar_type(prim);
    const types::Scalar double_type(types::PrimitiveType::Double);
    const types::Scalar index_type(types::PrimitiveType::Int64);
    const types::Pointer y_pointer{types::Scalar{prim}};
    const types::Pointer x_pointer{types::Scalar{x_edge.base_type().primitive_type()}};

    const auto length = this->dft_size();
    const auto length_int = SymEngine::rcp_static_cast<const SymEngine::Integer>(length)->as_int();
    std::ostringstream angle_scale;
    angle_scale << std::setprecision(17) << (-2.0 * std::numbers::pi / static_cast<double>(length_int));

    auto fresh = [&](const std::string& prefix, const types::Scalar& type) {
        std::string name = builder.find_new_name(prefix);
        builder.add_container(name, type);
        return name;
    };

    auto add_loop = [&](structured_control_flow::Sequence& scope,
                        const symbolic::Expression& bound,
                        const std::string& prefix,
                        bool as_map) -> structured_control_flow::StructuredLoop& {
        auto sym = symbolic::symbol(fresh(prefix, index_type));
        auto cond = symbolic::Lt(sym, bound);
        auto update = symbolic::add(sym, symbolic::one());
        if (as_map) {
            return builder.add_map(
                scope, sym, cond, symbolic::zero(), update, structured_control_flow::ScheduleType_Sequential::create(), dbg
            );
        }
        return builder.add_for(scope, sym, cond, symbolic::zero(), update, dbg);
    };

    // Parallel maps over the batch dimensions and the output frequency k.
    structured_control_flow::Sequence* scope = &new_sequence;
    symbolic::MultiExpression batch_vars;
    for (size_t i = 0; i + 2 < this->y_layout_.dims(); ++i) {
        auto& loop = add_loop(*scope, this->y_layout_.get_dim(i), "_b", true);
        scope = &loop.root();
        batch_vars.push_back(loop.indvar());
    }
    auto& k_loop = add_loop(*scope, length, "_k", true);
    auto k_sym = k_loop.indvar();

    auto y_index = [&](const symbolic::Expression& component) {
        symbolic::MultiExpression idx(batch_vars);
        idx.push_back(k_sym);
        idx.push_back(component);
        return data_flow::Subset{this->y_layout_.resolve_element(idx)};
    };
    const auto y_re = y_index(symbolic::zero());
    const auto y_im = y_index(symbolic::one());

    // Y[..., k, :] = 0
    for (const auto& subset : {y_re, y_im}) {
        auto& init_block = builder.add_block(k_loop.root(), {}, dbg);
        auto& zero = builder.add_constant(init_block, "0.0", scalar_type, dbg);
        auto& assign = builder.add_tasklet(init_block, data_flow::TaskletCode::assign, "_out", {"_in"}, dbg);
        auto& y_write = standalone->add_indirect_write_access(init_block, Y_INPUT_IDX);
        builder.add_computational_memlet(init_block, zero, assign, "_in", {}, scalar_type, dbg);
        builder.add_computational_memlet(init_block, assign, "_out", y_write, subset, y_pointer, y_edge.debug_info());
    }

    // Sequential reduction over the input samples j.
    auto& j_loop = add_loop(k_loop.root(), length, "_j", false);
    auto j_sym = j_loop.indvar();
    auto x_index = [&](const symbolic::Expression& component) {
        symbolic::MultiExpression idx(batch_vars);
        idx.push_back(j_sym);
        idx.push_back(component);
        return data_flow::Subset{this->x_layout_.resolve_element(idx)};
    };

    // Twiddle factor w = exp(-2*pi*i*k*j/L) = c + i*s, computed in double precision.
    std::string c_name = fresh("_dft_c", scalar_type);
    std::string s_name = fresh("_dft_s", scalar_type);
    std::string neg_s_name = fresh("_dft_neg_s", scalar_type);
    {
        auto& tw_block = builder.add_block(j_loop.root(), {}, dbg);
        auto to_double = [&](const symbolic::Expression& var) -> data_flow::AccessNode& {
            auto& var_access = builder.add_access(tw_block, var->__str__(), dbg);
            auto& out = builder.add_access(tw_block, fresh("_dft_idx", double_type), dbg);
            auto& cast = builder.add_tasklet(tw_block, data_flow::TaskletCode::assign, "_out", {"_in"}, dbg);
            builder.add_computational_memlet(tw_block, var_access, cast, "_in", {}, index_type, dbg);
            builder.add_computational_memlet(tw_block, cast, "_out", out, {}, double_type, dbg);
            return out;
        };
        auto binary = [&](data_flow::TaskletCode code, data_flow::AccessNode& a, data_flow::AccessNode& b
                      ) -> data_flow::AccessNode& {
            auto& out = builder.add_access(tw_block, fresh("_dft_tmp", double_type), dbg);
            auto& op = builder.add_tasklet(tw_block, code, "_out", {"_in1", "_in2"}, dbg);
            builder.add_computational_memlet(tw_block, a, op, "_in1", {}, double_type, dbg);
            builder.add_computational_memlet(tw_block, b, op, "_in2", {}, double_type, dbg);
            builder.add_computational_memlet(tw_block, op, "_out", out, {}, double_type, dbg);
            return out;
        };
        auto unary = [&](data_flow::LibraryNode& op, data_flow::AccessNode& in, data_flow::AccessNode& out) {
            builder.add_computational_memlet(tw_block, in, op, "_in1", {}, double_type, dbg);
            builder.add_computational_memlet(tw_block, op, "_out", out, {}, double_type, dbg);
        };
        auto narrow = [&](data_flow::AccessNode& in, const std::string& out_name, bool negate) {
            auto& out = builder.add_access(tw_block, out_name, dbg);
            auto code = negate ? data_flow::TaskletCode::fp_neg : data_flow::TaskletCode::assign;
            auto& op = builder.add_tasklet(tw_block, code, "_out", {"_in"}, dbg);
            builder.add_computational_memlet(tw_block, in, op, "_in", {}, double_type, dbg);
            builder.add_computational_memlet(tw_block, op, "_out", out, {}, scalar_type, dbg);
        };

        auto& kd = to_double(k_sym);
        auto& jd = to_double(j_sym);
        auto& kj = binary(data_flow::TaskletCode::fp_mul, kd, jd);
        auto& scale = builder.add_constant(tw_block, angle_scale.str(), double_type, dbg);
        auto& angle = binary(data_flow::TaskletCode::fp_mul, kj, scale);

        auto& cos_op = builder.add_library_node<cmath::CMathNode>(
            tw_block, dbg, cmath::CMathFunction::cos, types::PrimitiveType::Double
        );
        auto& cos_out = builder.add_access(tw_block, fresh("_dft_cos", double_type), dbg);
        unary(cos_op, angle, cos_out);
        auto& sin_op = builder.add_library_node<cmath::CMathNode>(
            tw_block, dbg, cmath::CMathFunction::sin, types::PrimitiveType::Double
        );
        auto& sin_out = builder.add_access(tw_block, fresh("_dft_sin", double_type), dbg);
        unary(sin_op, angle, sin_out);

        narrow(cos_out, c_name, false);
        narrow(sin_out, s_name, false);
        narrow(sin_out, neg_s_name, true);
    }

    // (xr + i*xi) * (c + i*s) = (xr*c - xi*s) + i*(xr*s + xi*c), accumulated one term per block.
    auto accumulate = [&](const data_flow::Subset& x_subset, const std::string& factor, const data_flow::Subset& y_subset) {
        auto& acc_block = builder.add_block(j_loop.root(), {}, dbg);
        auto& x_read = standalone->add_indirect_read_access(acc_block, X_INPUT_IDX);
        auto& f_read = builder.add_access(acc_block, factor, dbg);
        auto& y_read = standalone->add_indirect_read_access(acc_block, Y_INPUT_IDX);
        auto& y_write = standalone->add_indirect_write_access(acc_block, Y_INPUT_IDX);
        auto [multiply, addition] = builder.add_multiply_add(acc_block, prim, dbg);
        builder.add_computational_memlet(acc_block, x_read, multiply, "_in1", x_subset, x_pointer, x_edge.debug_info());
        builder.add_computational_memlet(acc_block, f_read, multiply, "_in2", {}, scalar_type, dbg);
        builder.add_computational_memlet(acc_block, y_read, addition, "_in2", y_subset, y_pointer, y_edge.debug_info());
        builder.add_computational_memlet(acc_block, addition, "_out", y_write, y_subset, y_pointer, y_edge.debug_info());
    };
    const auto x_re = x_index(symbolic::zero());
    const auto x_im = x_index(symbolic::one());
    accumulate(x_re, c_name, y_re);
    accumulate(x_im, neg_s_name, y_re);
    accumulate(x_re, s_name, y_im);
    accumulate(x_im, c_name, y_im);

    return standalone->successfully_expanded();
}

std::unique_ptr<data_flow::DataFlowNode> DFTNode::
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const {
    return std::unique_ptr<data_flow::DataFlowNode>(new DFTNode(
        element_id, this->debug_info_, vertex, parent, this->y_layout_, this->x_layout_, this->implementation_type_
    ));
}

data_flow::PointerAccessType DFTNode::pointer_access_type(int input_idx) const {
    switch (input_idx) {
        case Y_INPUT_IDX:
            return data_flow::PointerAccessMeta::create_full_write_only(this->y_layout_.total_elements(), true);
        case X_INPUT_IDX:
            return data_flow::PointerAccessMeta::create_read_only(this->x_layout_.total_elements(), true);
        default:
            return TensorNode::pointer_access_type(input_idx);
    }
}

nlohmann::json DFTNodeSerializer::serialize(const data_flow::LibraryNode& library_node) {
    const DFTNode& node = static_cast<const DFTNode&>(library_node);
    nlohmann::json j;
    j["code"] = node.code().value();
    node.y_layout().serialize_to_json(j["y_layout"]);
    node.x_layout().serialize_to_json(j["x_layout"]);
    return j;
}

data_flow::LibraryNode& DFTNodeSerializer::deserialize(
    const nlohmann::json& j, builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& parent
) {
    assert(j.contains("element_id"));
    assert(j.contains("code"));
    assert(j.contains("debug_info"));
    assert(j.contains("y_layout"));
    assert(j.contains("x_layout"));

    auto y_layout = TensorLayout::deserialize_from_json(j.at("y_layout"));
    auto x_layout = TensorLayout::deserialize_from_json(j.at("x_layout"));

    sdfg::serializer::JSONSerializer serializer;
    DebugInfo debug_info = serializer.json_to_debug_info(j["debug_info"]);

    return builder.add_library_node<DFTNode>(parent, debug_info, y_layout, x_layout);
}

} // namespace tensor
} // namespace math
} // namespace sdfg
