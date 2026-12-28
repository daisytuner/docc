#include "sdfg/einsum/replacers/einsum2tensor.h"

#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/tasklet_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/reduce_ops/sum_node.h"
#include "sdfg/einsum/replacers/einsum2matmul.h"
#include "sdfg/einsum/replacers/einsum_result.h"
#include "sdfg/types/tensor.h"

namespace sdfg::einsum {

namespace {

using Dir = passes::LibNodeExpander::InputUse;

symbolic::Expression extent(const EinsumDimension& dim) {
    return symbolic::sub(dim.bound, dim.init);
}

/// The element type of a cluster's inputs and result, if they share one and nothing widens before multiplying.
types::PrimitiveType shared_type(const EinsumCluster& cluster, const EinsumOperands& split) {
    auto type = cluster.output_edge->base_type().primitive_type();
    if (type == types::PrimitiveType::Void || cluster.compute_type != types::PrimitiveType::Void) {
        return types::PrimitiveType::Void;
    }
    for (int operand : split.operands) {
        if (cluster.in_edges.at(operand)->base_type().primitive_type() != type) {
            return types::PrimitiveType::Void;
        }
    }
    return factors_of_type(cluster, split.factors, type) ? type : types::PrimitiveType::Void;
}

struct SumAnalysis {
    EinsumOperands split;
    types::PrimitiveType type;
    /// The dims indexing Y, then the summed ones; and X's shape over them.
    std::vector<int> dims;
    symbolic::MultiExpression shape;
    std::vector<int64_t> axes;
    math::tensor::TensorLayout layout_x{{}};
    math::tensor::TensorLayout layout_y{{}};
};

std::optional<SumAnalysis> analyze_sum(const EinsumCluster& cluster) {
    auto split = split_operands(cluster);
    if (!split || split->operands.size() != 1) {
        return std::nullopt;
    }
    SumAnalysis analysis{*split, shared_type(cluster, *split)};
    if (analysis.type == types::PrimitiveType::Void) {
        return std::nullopt;
    }
    auto& x = analysis.split.accesses.at(0);
    auto& y = analysis.split.y;
    std::vector<int> kept, summed;
    std::vector<symbolic::Expression> kept_extents;
    for (size_t d = 0; d < cluster.dims.size(); ++d) {
        if (!x.uses(d)) {
            return std::nullopt;
        }
        if (y.uses(d)) {
            kept.push_back(static_cast<int>(d));
            kept_extents.push_back(extent(cluster.dims[d]));
        } else {
            summed.push_back(static_cast<int>(d));
        }
    }
    if (summed.empty() || !injective(y, kept, kept_extents)) {
        return std::nullopt;
    }
    analysis.dims = kept;
    analysis.dims.insert(analysis.dims.end(), summed.begin(), summed.end());
    std::vector<int> y_dims = kept;
    symbolic::MultiExpression y_shape(kept_extents.begin(), kept_extents.end());
    for (size_t p = 0; p < analysis.dims.size(); ++p) {
        analysis.shape.push_back(extent(cluster.dims[analysis.dims[p]]));
        if (p >= kept.size()) {
            analysis.axes.push_back(static_cast<int64_t>(p));
            y_dims.push_back(-1);
            y_shape.push_back(symbolic::one());
        }
    }
    analysis.layout_x = dims_layout(x, analysis.dims, analysis.shape);
    analysis.layout_y = dims_layout(y, y_dims, y_shape);
    return analysis;
}

struct ElementwiseAnalysis {
    EinsumOperands split;
    types::PrimitiveType type;
    symbolic::MultiExpression shape;
    math::tensor::TensorLayout layout_a{{}};
    math::tensor::TensorLayout layout_b{{}};
    math::tensor::TensorLayout layout_y{{}};
};

std::optional<ElementwiseAnalysis> analyze_elementwise(const EinsumCluster& cluster) {
    auto split = split_operands(cluster);
    if (!split || split->operands.size() != 2 || cluster.dims.empty()) {
        return std::nullopt;
    }
    ElementwiseAnalysis analysis{*split, shared_type(cluster, *split)};
    if (analysis.type == types::PrimitiveType::Void) {
        return std::nullopt;
    }
    std::vector<int> dims;
    std::vector<symbolic::Expression> extents;
    for (size_t d = 0; d < cluster.dims.size(); ++d) {
        if (!analysis.split.y.uses(d)) {
            return std::nullopt;
        }
        dims.push_back(static_cast<int>(d));
        extents.push_back(extent(cluster.dims[d]));
    }
    if (!injective(analysis.split.y, dims, extents)) {
        return std::nullopt;
    }
    analysis.shape.assign(extents.begin(), extents.end());
    // Strides of 0 broadcast an operand along the dims it does not use.
    analysis.layout_a = dims_layout(analysis.split.accesses[0], dims, analysis.shape);
    analysis.layout_b = dims_layout(analysis.split.accesses[1], dims, analysis.shape);
    analysis.layout_y = dims_layout(analysis.split.y, dims, analysis.shape);
    return analysis;
}

/// Reads the operands @p operands and writes Y, skipping the factors.
std::vector<Dir> uses(const EinsumCluster& cluster, const std::vector<int>& operands) {
    std::vector<Dir> access_dirs(cluster.inputs.size() + 1, Dir::Skip);
    for (int operand : operands) {
        access_dirs.at(operand) = Dir::IndirectRead;
    }
    access_dirs.back() = Dir::IndirectReadWrite;
    return access_dirs;
}

} // namespace

bool Einsum2Sum::can_be_applied(const EinsumCluster& cluster) const {
    return analyze_sum(cluster).has_value();
}

ReplaceOutcome Einsum2Sum::replace(EinsumReplacementContext& context, const EinsumCluster& cluster) const {
    auto analysis = analyze_sum(cluster);
    if (!analysis) {
        return context.unapplicable();
    }
    auto standalone = context.replacement_requires_access_nodes(uses(cluster, analysis->split.operands), true);
    if (!standalone) {
        return context.unable();
    }
    auto& builder = standalone->builder();
    auto& sequence = standalone->replace_with_sequence();
    auto debug_info = cluster.block->debug_info();
    EinsumResult result(builder, sequence, cluster, analysis->split.factors, analysis->layout_y, analysis->type, false);

    auto& block = builder.add_block(sequence, debug_info);
    auto& sum =
        builder.add_library_node<math::tensor::SumNode>(block, debug_info, analysis->shape, analysis->axes, true);
    types::Scalar element(analysis->type);
    builder.add_computational_memlet(
        block,
        standalone->add_indirect_read_access(block, static_cast<size_t>(analysis->split.operands.at(0))),
        sum,
        "X",
        {},
        types::Tensor(element, analysis->layout_x),
        debug_info
    );
    builder.add_computational_memlet(
        block, result.access(block, *standalone), sum, "Y", {}, types::Tensor(element, result.layout()), debug_info
    );
    result.finish();
    return standalone->successfully_expanded();
}

bool Einsum2Elementwise::can_be_applied(const EinsumCluster& cluster) const {
    return analyze_elementwise(cluster).has_value();
}

ReplaceOutcome Einsum2Elementwise::replace(EinsumReplacementContext& context, const EinsumCluster& cluster) const {
    auto analysis = analyze_elementwise(cluster);
    if (!analysis) {
        return context.unapplicable();
    }
    auto standalone = context.replacement_requires_access_nodes(uses(cluster, analysis->split.operands), true);
    if (!standalone) {
        return context.unable();
    }
    auto& builder = standalone->builder();
    auto& sequence = standalone->replace_with_sequence();
    auto debug_info = cluster.block->debug_info();
    const bool fp = types::is_floating_point(analysis->type);
    EinsumResult result(builder, sequence, cluster, analysis->split.factors, analysis->layout_y, analysis->type, fp);

    // _out = _in1 * _in2, or fma(_in1, _in2, _in3) with _in3 reading what _out writes.
    auto& block = builder.add_block(sequence, debug_info);
    const bool fma = result.accumulate();
    std::vector<std::string> inputs = {"_in1", "_in2"};
    if (fma) {
        inputs.push_back("_in3");
    }
    auto code = fma ? data_flow::TaskletCode::fp_fma
                    : (fp ? data_flow::TaskletCode::fp_mul : data_flow::TaskletCode::int_mul);
    auto& node =
        builder
            .add_library_node<math::tensor::TaskletTensorNode>(block, debug_info, code, "_out", inputs, analysis->shape);
    types::Scalar element(analysis->type);
    EinsumInputAccesses inputs_of(cluster, *standalone, block);
    auto operand = [&](size_t i, const std::string& connector, const math::tensor::TensorLayout& layout) {
        builder.add_computational_memlet(
            block,
            inputs_of(analysis->split.operands.at(i)),
            node,
            connector,
            {},
            types::Tensor(element, layout),
            debug_info
        );
    };
    operand(0, "_in1", analysis->layout_a);
    operand(1, "_in2", analysis->layout_b);
    types::Tensor y_type(element, result.layout());
    if (fma) {
        builder.add_computational_memlet(
            block,
            standalone->add_indirect_read_access(block, cluster.inputs.size()),
            node,
            "_in3",
            {},
            y_type,
            debug_info
        );
    }
    builder.add_computational_memlet(block, result.access(block, *standalone), node, "_out", {}, y_type, debug_info);
    result.finish();
    return standalone->successfully_expanded();
}

bool Einsum2Tensor::can_be_applied(const EinsumCluster& cluster) const {
    return Einsum2MatMul().can_be_applied(cluster) || Einsum2Sum().can_be_applied(cluster) ||
           Einsum2Elementwise().can_be_applied(cluster);
}

ReplaceOutcome Einsum2Tensor::replace(EinsumReplacementContext& context, const EinsumCluster& cluster) const {
    if (Einsum2MatMul().can_be_applied(cluster)) {
        return Einsum2MatMul().replace(context, cluster);
    }
    if (Einsum2Sum().can_be_applied(cluster)) {
        return Einsum2Sum().replace(context, cluster);
    }
    if (Einsum2Elementwise().can_be_applied(cluster)) {
        return Einsum2Elementwise().replace(context, cluster);
    }
    return context.unapplicable();
}

} // namespace sdfg::einsum
