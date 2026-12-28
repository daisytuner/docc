#include "sdfg/fp_math/library_nodes/ozaki_matmul_node.h"

#include <algorithm>
#include <sstream>

#include <nlohmann/json.hpp>

#include "../contractions/contraction_kernels.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/exceptions.h"
#include "sdfg/fp_math/transformations/ozaki_contraction.h"
#include "sdfg/passes/expansion/library_node_expansion_pass.h"
#include "sdfg/visitor/for_each.h"

namespace sdfg {
namespace fp_math {

using math::tensor::TensorLayout;

namespace {

std::vector<std::string> inputs_of(int slices) {
    std::vector<std::string> inputs{"Y", "A", "SB"};
    for (int t = 0; t < slices; t++) {
        inputs.push_back("B" + std::to_string(t));
    }
    return inputs;
}

std::vector<std::string> slice_inputs_of(int slices) {
    std::vector<std::string> inputs{"X", "S"};
    for (int t = 0; t < slices; t++) {
        inputs.push_back("D" + std::to_string(t));
    }
    return inputs;
}

/// Reads A and writes Y through the node's layouts; B is read through its prepared slices only.
class PreparedOperands : public detail::ContractionOperands {
    passes::LibNodeExpander::AccessNodeExpand& standalone_;
    TensorLayout layout_a_, layout_y_;
    types::Pointer pointer_;
    /// A's and the result's element type, which the emulation computes in compute_type of.
    types::PrimitiveType storage_;

public:
    PreparedOperands(passes::LibNodeExpander::AccessNodeExpand& standalone, const OzakiMatMulNode& node)
        : standalone_(standalone), layout_a_(node.layout_a()), layout_y_(node.layout_y()),
          pointer_(types::Scalar(node.element())), storage_(node.element()) {
        m = node.m();
        n = node.n();
        k = node.k();
        batch.extents = node.batch();
        b_transposed = node.b_transposed();
        // Narrower floats, such as bfloat16 activations, compute in Float.
        element = detail::compute_type(storage_);
        a_transposed = TensorLayout::is_last_dims_col_or_row_major(layout_a_.strides()) ==
                       TensorLayout::LAYOUT_COL_MAJOR;
    }

    KernelValue
    a(BlockBuilder& block,
      const symbolic::MultiExpression& entry,
      const symbolic::Expression& row,
      const symbolic::Expression& column) override {
        auto& access = standalone_.add_indirect_read_access(block.block(), OzakiMatMulNode::A_INPUT_IDX);
        auto value = block.read(access, {layout_a_.resolve_element(at(entry, row, column))}, pointer_);
        return storage_ == element ? value : block.convert(value, element);
    }

    KernelValue b(
        BlockBuilder&, const symbolic::MultiExpression&, const symbolic::Expression&, const symbolic::Expression&
    ) override {
        throw InvalidSDFGException("OzakiMatMul: B is read through its prepared slices only");
    }

    void store(
        BlockBuilder& block,
        const KernelValue& value,
        const symbolic::MultiExpression& entry,
        const symbolic::Expression& row,
        const symbolic::Expression& column
    ) override {
        auto& access = standalone_.add_indirect_write_access(block.block(), OzakiMatMulNode::Y_INPUT_IDX);
        block
            .store(block.convert(value, storage_), access, {layout_y_.resolve_element(at(entry, row, column))}, pointer_);
    }

private:
    static symbolic::MultiExpression
    at(const symbolic::MultiExpression& entry, const symbolic::Expression& row, const symbolic::Expression& column) {
        symbolic::MultiExpression indices(entry.begin(), entry.end());
        indices.push_back(row);
        indices.push_back(column);
        return indices;
    }
};

} // namespace

OzakiMatMulNode::OzakiMatMulNode(
    size_t element_id,
    const DebugInfo& debug_info,
    const graph::Vertex vertex,
    data_flow::DataFlowGraph& parent,
    const TensorLayout& layout_a,
    const TensorLayout& layout_y,
    types::PrimitiveType element,
    int slices,
    bool b_transposed,
    const data_flow::ImplementationType& impl_type
)
    : LibraryNode(
          element_id, debug_info, vertex, parent, LibraryNodeType_OzakiMatMul, {}, inputs_of(slices), false, impl_type
      ),
      layout_a_(layout_a), layout_y_(layout_y), element_(element), slices_(slices), b_transposed_(b_transposed) {
    if (slices < 1) {
        throw std::invalid_argument("OzakiMatMulNode: at least one slice is needed");
    }
}

symbolic::Expression OzakiMatMulNode::m() const {
    return layout_a_.get_dim(layout_a_.dims() - 2);
}

symbolic::Expression OzakiMatMulNode::n() const {
    return layout_y_.get_dim(layout_y_.dims() - 1);
}

symbolic::Expression OzakiMatMulNode::k() const {
    return layout_a_.get_dim(layout_a_.dims() - 1);
}

symbolic::MultiExpression OzakiMatMulNode::batch() const {
    symbolic::MultiExpression extents;
    for (int d = 0; d + 2 < layout_y_.dims(); d++) {
        extents.push_back(layout_y_.get_dim(d));
    }
    return extents;
}

void OzakiMatMulNode::validate(const Function& function) const {
    LibraryNode::validate(function);
    if (layout_y_.dims() < 2 || layout_a_.dims() != layout_y_.dims()) {
        throw InvalidSDFGException("OzakiMatMul: A and Y must be matrices, or batches of the same dimensions");
    }
    for (int d = 0; d + 2 < layout_y_.dims(); d++) {
        if (!symbolic::eq(layout_a_.get_dim(d), layout_y_.get_dim(d))) {
            throw InvalidSDFGException("OzakiMatMul: A and Y must have the same batch dimensions");
        }
    }
    // Floats narrower than Float compute in it (see detail::compute_type).
    if (!types::is_floating_point(element_) ||
        types::significand_bits(element_) > types::significand_bits(types::PrimitiveType::Double)) {
        throw InvalidSDFGException("OzakiMatMul: A and Y must be floats of at most Double's precision");
    }
    auto& graph = get_parent();
    if (graph.in_degree(*this) != inputs_.size() || graph.out_degree(*this) != 0) {
        throw InvalidSDFGException("OzakiMatMul: expected the inputs Y, A, SB, B0 ... and no outputs");
    }
}

symbolic::SymbolSet OzakiMatMulNode::symbols() const {
    symbolic::SymbolSet syms;
    layout_a_.collect_symbols(syms);
    layout_y_.collect_symbols(syms);
    return syms;
}

void OzakiMatMulNode::replace(const symbolic::Expression old_expression, const symbolic::Expression new_expression) {
    layout_a_.replace_symbols(old_expression, new_expression);
    layout_y_.replace_symbols(old_expression, new_expression);
}

void OzakiMatMulNode::replace(const symbolic::ExpressionMapping& replacements) {
    layout_a_.replace_symbols(replacements);
    layout_y_.replace_symbols(replacements);
}

std::unique_ptr<data_flow::DataFlowNode> OzakiMatMulNode::
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const {
    return std::make_unique<OzakiMatMulNode>(
        element_id,
        debug_info(),
        vertex,
        parent,
        layout_a_,
        layout_y_,
        element_,
        slices_,
        b_transposed_,
        implementation_type_
    );
}

std::string OzakiMatMulNode::toStr() const {
    std::stringstream ss;
    ss << "OzakiMatMul(" << m()->__str__() << " x " << k()->__str__() << " @ " << k()->__str__() << " x "
       << n()->__str__() << ", " << slices_ << " slices" << (b_transposed_ ? ", B transposed" : "") << ")";
    return ss.str();
}

data_flow::PointerAccessType OzakiMatMulNode::pointer_access_type(int input_idx) const {
    if (input_idx == Y_INPUT_IDX) {
        return data_flow::PointerAccessMeta::
            create_full_write_only(operand_bytes(input_idx, layout_y_.memory_span()), true, layout_y_);
    }
    if (input_idx == A_INPUT_IDX) {
        return data_flow::PointerAccessMeta::
            create_read_only(operand_bytes(input_idx, layout_a_.memory_span()), true, layout_a_);
    }
    detail::Batch batch{this->batch()};
    if (input_idx == SCALES_INPUT_IDX) {
        return data_flow::PointerAccessMeta::
            create_read_only(operand_bytes(input_idx, symbolic::mul(batch.count(), n())), true);
    }
    if (input_idx >= static_cast<int>(FIRST_SLICE_INPUT_IDX) &&
        input_idx < static_cast<int>(FIRST_SLICE_INPUT_IDX) + slices_) {
        return data_flow::PointerAccessMeta::
            create_read_only(operand_bytes(input_idx, symbolic::mul(batch.count(), symbolic::mul(k(), n()))), true);
    }
    throw std::invalid_argument("OzakiMatMulNode: invalid input index for pointer access type");
}

nlohmann::json OzakiMatMulNodeSerializer::serialize(const data_flow::LibraryNode& library_node) {
    const auto& node = static_cast<const OzakiMatMulNode&>(library_node);
    nlohmann::json j;
    j["code"] = node.code().value();
    node.layout_a().serialize_to_json(j["layout_a"]);
    node.layout_y().serialize_to_json(j["layout_y"]);
    j["element"] = node.element();
    j["slices"] = node.slices();
    j["b_transposed"] = node.b_transposed();
    return j;
}

data_flow::LibraryNode& OzakiMatMulNodeSerializer::deserialize(
    const nlohmann::json& j, builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& parent
) {
    serializer::JSONSerializer serializer;
    DebugInfo debug_info = serializer.json_to_debug_info(j["debug_info"]);
    return builder.add_library_node<OzakiMatMulNode>(
        parent,
        debug_info,
        TensorLayout::deserialize_from_json(j.at("layout_a")),
        TensorLayout::deserialize_from_json(j.at("layout_y")),
        j.at("element").get<types::PrimitiveType>(),
        j.at("slices").get<int>(),
        j.value("b_transposed", false)
    );
}

passes::LibNodeExpander::ExpandOutcome OzakiMatMulExpander::handle_expand(
    passes::LibNodeExpander::ExpandContext& context, structured_control_flow::Block&, OzakiMatMulNode& node
) const {
    // The slices and scales are read by name, so they are taken from the node's inputs before it is replaced.
    std::vector<std::string> slices(node.slices());
    std::string scales;
    for (auto& memlet : node.get_parent().in_edges(node)) {
        auto& source = static_cast<const data_flow::AccessNode&>(memlet.src());
        if (memlet.dst_conn() == "SB") {
            scales = source.data();
        } else if (memlet.dst_conn().starts_with("B")) {
            slices.at(std::stoi(memlet.dst_conn().substr(1))) = source.data();
        }
    }

    using Use = passes::LibNodeExpander::InputUse;
    std::vector<Use> uses{Use::IndirectWrite, Use::IndirectRead};
    uses.resize(node.inputs().size(), Use::Skip);
    auto standalone = context.replacement_requires_access_nodes(uses);
    if (!standalone) {
        return context.unable();
    }
    PreparedOperands operands(*standalone, node);
    auto& sequence = standalone->replace_with_sequence();
    KernelBuilder kb(standalone->builder(), context.analysis_manager(), sequence, node.debug_info());
    int a_slices = a_slices_;
    if (a_slices == 0 && (max_bits_ > 0 || by_operand_precision_)) {
        a_slices = OzakiContraction::slices_for_type(node.element(), max_bits_);
    }
    detail::build_slicing_direct_prepared(kb, operands, slices, scales, a_slices, min_normal_);
    kb.finish();
    return standalone->successfully_expanded();
}

OzakiSliceNode::OzakiSliceNode(
    size_t element_id,
    const DebugInfo& debug_info,
    const graph::Vertex vertex,
    data_flow::DataFlowGraph& parent,
    const TensorLayout& layout_x,
    types::PrimitiveType element,
    int slices,
    const data_flow::ImplementationType& impl_type
)
    : LibraryNode(
          element_id, debug_info, vertex, parent, LibraryNodeType_OzakiSlice, {}, slice_inputs_of(slices), false, impl_type
      ),
      layout_x_(layout_x), element_(element), slices_(slices) {
    if (slices < 1) {
        throw std::invalid_argument("OzakiSliceNode: at least one slice is needed");
    }
}

symbolic::Expression OzakiSliceNode::rows() const {
    return layout_x_.get_dim(layout_x_.dims() - 2);
}

symbolic::Expression OzakiSliceNode::columns() const {
    return layout_x_.get_dim(layout_x_.dims() - 1);
}

symbolic::MultiExpression OzakiSliceNode::batch() const {
    symbolic::MultiExpression extents;
    for (int d = 0; d + 2 < layout_x_.dims(); d++) {
        extents.push_back(layout_x_.get_dim(d));
    }
    return extents;
}

void OzakiSliceNode::validate(const Function& function) const {
    LibraryNode::validate(function);
    if (layout_x_.dims() < 2) {
        throw InvalidSDFGException("OzakiSlice: X must be a matrix or a batch of them");
    }
    if (!types::is_floating_point(element_) ||
        types::significand_bits(element_) > types::significand_bits(types::PrimitiveType::Double)) {
        throw InvalidSDFGException("OzakiSlice: X must be a float of at most Double's precision");
    }
    auto& graph = get_parent();
    if (graph.in_degree(*this) != inputs_.size() || graph.out_degree(*this) != 0) {
        throw InvalidSDFGException("OzakiSlice: expected the inputs X, S, D0 ... and no outputs");
    }
}

symbolic::SymbolSet OzakiSliceNode::symbols() const {
    symbolic::SymbolSet syms;
    layout_x_.collect_symbols(syms);
    return syms;
}

void OzakiSliceNode::replace(const symbolic::Expression old_expression, const symbolic::Expression new_expression) {
    layout_x_.replace_symbols(old_expression, new_expression);
}

void OzakiSliceNode::replace(const symbolic::ExpressionMapping& replacements) {
    layout_x_.replace_symbols(replacements);
}

std::unique_ptr<data_flow::DataFlowNode> OzakiSliceNode::
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const {
    return std::make_unique<
        OzakiSliceNode>(element_id, debug_info(), vertex, parent, layout_x_, element_, slices_, implementation_type_);
}

std::string OzakiSliceNode::toStr() const {
    std::stringstream ss;
    ss << "OzakiSlice(" << rows()->__str__() << " x " << columns()->__str__() << ", " << slices_ << " slices)";
    return ss.str();
}

data_flow::PointerAccessType OzakiSliceNode::pointer_access_type(int input_idx) const {
    detail::Batch batch{this->batch()};
    if (input_idx == X_INPUT_IDX) {
        return data_flow::PointerAccessMeta::
            create_read_only(operand_bytes(input_idx, layout_x_.memory_span()), true, layout_x_);
    }
    if (input_idx == SCALES_INPUT_IDX) {
        return data_flow::PointerAccessMeta::
            create_full_write_only(operand_bytes(input_idx, symbolic::mul(batch.count(), rows())), true);
    }
    if (input_idx >= static_cast<int>(FIRST_SLICE_INPUT_IDX) &&
        input_idx < static_cast<int>(FIRST_SLICE_INPUT_IDX) + slices_) {
        return data_flow::PointerAccessMeta::create_full_write_only(
            operand_bytes(input_idx, symbolic::mul(batch.count(), symbolic::mul(rows(), columns()))), true
        );
    }
    throw std::invalid_argument("OzakiSliceNode: invalid input index for pointer access type");
}

nlohmann::json OzakiSliceNodeSerializer::serialize(const data_flow::LibraryNode& library_node) {
    const auto& node = static_cast<const OzakiSliceNode&>(library_node);
    nlohmann::json j;
    j["code"] = node.code().value();
    node.layout_x().serialize_to_json(j["layout_x"]);
    j["element"] = node.element();
    j["slices"] = node.slices();
    return j;
}

data_flow::LibraryNode& OzakiSliceNodeSerializer::deserialize(
    const nlohmann::json& j, builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& parent
) {
    serializer::JSONSerializer serializer;
    DebugInfo debug_info = serializer.json_to_debug_info(j["debug_info"]);
    return builder.add_library_node<OzakiSliceNode>(
        parent,
        debug_info,
        TensorLayout::deserialize_from_json(j.at("layout_x")),
        j.at("element").get<types::PrimitiveType>(),
        j.at("slices").get<int>()
    );
}

passes::LibNodeExpander::ExpandOutcome OzakiSliceExpander::handle_expand(
    passes::LibNodeExpander::ExpandContext& context, structured_control_flow::Block&, OzakiSliceNode& node
) const {
    // The scales and slices are written by name, so they are taken from the node's inputs before it is replaced.
    std::vector<std::string> slices(node.slices());
    std::string scales;
    for (auto& memlet : node.get_parent().in_edges(node)) {
        auto& target = static_cast<const data_flow::AccessNode&>(memlet.src());
        if (memlet.dst_conn() == "S") {
            scales = target.data();
        } else if (memlet.dst_conn().starts_with("D")) {
            slices.at(std::stoi(memlet.dst_conn().substr(1))) = target.data();
        }
    }
    using Use = passes::LibNodeExpander::InputUse;
    std::vector<Use> uses{Use::IndirectRead};
    uses.resize(node.inputs().size(), Use::Skip);
    auto standalone = context.replacement_requires_access_nodes(uses);
    if (!standalone) {
        return context.unable();
    }
    auto layout = node.layout_x();
    auto element = node.element();
    auto type = detail::compute_type(element);
    types::Pointer pointer{types::Scalar(element)};
    auto& sequence = standalone->replace_with_sequence();
    KernelBuilder kb(standalone->builder(), context.analysis_manager(), sequence, node.debug_info());
    auto read = [&](BlockBuilder& block,
                    const symbolic::MultiExpression& entry,
                    const symbolic::Expression& row,
                    const symbolic::Expression& column) {
        symbolic::MultiExpression indices(entry.begin(), entry.end());
        indices.push_back(row);
        indices.push_back(column);
        auto& access = standalone->add_indirect_read_access(block.block(), OzakiSliceNode::X_INPUT_IDX);
        auto value = block.read(access, {layout.resolve_element(indices)}, pointer);
        return element == type ? value : block.convert(value, type);
    };
    detail::build_row_slices(
        kb, detail::Batch{node.batch()}, type, node.rows(), node.columns(), read, scales, slices, min_normal_
    );
    kb.finish();
    return standalone->successfully_expanded();
}

bool expand_ozaki_matmuls(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    int max_bits,
    double min_normal,
    int a_slices,
    bool by_operand_precision
) {
    std::vector<std::pair<structured_control_flow::Block*, data_flow::LibraryNode*>> found;
    visitor::for_each_block(
        builder.subject().root(),
        [&](structured_control_flow::Block& block) {
            for (auto* node : block.dataflow().library_nodes()) {
                if (dynamic_cast<OzakiMatMulNode*>(node) || dynamic_cast<OzakiSliceNode*>(node)) {
                    found.emplace_back(&block, node);
                }
            }
        },
        true
    );
    OzakiMatMulExpander expander(max_bits, min_normal, a_slices, by_operand_precision);
    OzakiSliceExpander slice_expander(min_normal);
    for (auto& [block, node] : found) {
        bool expanded =
            dynamic_cast<OzakiSliceNode*>(node)
                ? passes::expansion::expand_single_node(builder, analysis_manager, *block, *node, slice_expander)
                      .expanded
                : passes::expansion::expand_single_node(builder, analysis_manager, *block, *node, expander).expanded;
        if (!expanded) {
            throw InvalidSDFGException(
                node->code().value() + ": the node's operands could not be isolated from its block"
            );
        }
    }
    if (!found.empty()) {
        analysis_manager.invalidate_all();
    }
    return !found.empty();
}

} // namespace fp_math
} // namespace sdfg
