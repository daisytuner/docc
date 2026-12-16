#include "sdfg/passes/memory/buffer_forwarding_pass.h"
#include "sdfg/analysis/type_analysis.h"
#include "sdfg/types/utils.h"

#include <functional>
#include <optional>
#include <vector>

#include "sdfg/analysis/assumptions_analysis.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/code_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/copy_node.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/memory/accesses.h"
#include "sdfg/memory/layout.h"
#include "sdfg/memory/region.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/symbolic/extreme_values.h"
#include "sdfg/types/pointer.h"
#include "sdfg/visitor/for_each.h"

namespace sdfg {
namespace passes {

namespace {

using math::tensor::TensorLayout;

/// A block copying the transient `source`, laid out as `from`, into the result `target`, laid out as `to`.
struct Copy {
    std::string source;
    std::string target;
    TensorLayout from;
    TensorLayout to;
};

/// Whether @p layout is the row-major order of its shape from element 0.
bool dense(const TensorLayout& layout) {
    if (!symbolic::eq(layout.offset(), symbolic::zero())) {
        return false;
    }
    symbolic::Expression stride = symbolic::one();
    for (int i = static_cast<int>(layout.dims()) - 1; i >= 0; --i) {
        if (!symbolic::eq(layout.get_dim(i), symbolic::one()) &&
            !symbolic::eq(symbolic::expand(layout.get_stride(i)), symbolic::expand(stride))) {
            return false;
        }
        stride = symbolic::mul(stride, layout.get_dim(i));
    }
    return true;
}

/// @p layout without its extent-one dimensions.
TensorLayout squeezed(const TensorLayout& layout) {
    symbolic::MultiExpression shape, strides;
    for (size_t d = 0; d < layout.dims(); ++d) {
        if (!symbolic::eq(layout.get_dim(d), symbolic::one())) {
            shape.push_back(layout.get_dim(d));
            strides.push_back(layout.get_stride(d));
        }
    }
    return TensorLayout(shape, strides, layout.offset());
}

/// Whether @p first and @p second have one shape.
bool same_shape(const TensorLayout& first, const TensorLayout& second) {
    if (first.dims() != second.dims()) {
        return false;
    }
    for (size_t d = 0; d < first.dims(); ++d) {
        if (!symbolic::eq(first.get_dim(d), second.get_dim(d))) {
            return false;
        }
    }
    return true;
}

/// Whether distinct indices of @p layout address distinct elements: ordered by stride, each dimension strides past
/// the elements the ones before span.
bool injective(const TensorLayout& layout, const symbolic::Assumptions& scope) {
    auto ge = [&](const symbolic::Expression& a, const symbolic::Expression& b) {
        return symbolic::is_ge(a, b, {}, scope, true) || symbolic::is_ge(a, b, {}, scope, false);
    };
    auto dims = squeezed(layout);
    std::vector<size_t> rest;
    for (size_t d = 0; d < dims.dims(); ++d) {
        rest.push_back(d);
    }
    symbolic::Expression span = symbolic::one();
    while (!rest.empty()) {
        auto next = rest.end();
        for (auto r = rest.begin(); r != rest.end() && next == rest.end(); ++r) {
            bool least = ge(dims.get_stride(*r), span);
            for (auto q = rest.begin(); least && q != rest.end(); ++q) {
                least = q == r || ge(dims.get_stride(*q), dims.get_stride(*r));
            }
            if (least) {
                next = r;
            }
        }
        if (next == rest.end()) {
            return false;
        }
        span = symbolic::mul(dims.get_stride(*next), dims.get_dim(*next));
        rest.erase(next);
    }
    return true;
}

/// The box of all elements @p layout lays out, in its index space.
memory::Box whole(const TensorLayout& layout) {
    memory::Box box{layout, {}, {}};
    for (auto& extent : layout.shape()) {
        box.lower.push_back(symbolic::zero());
        box.upper.push_back(symbolic::sub(extent, symbolic::one()));
    }
    return box;
}

/// The copy @p node is, if it is a block that only copies a transient into one of @p results.
std::optional<Copy> view_copy(
    const Function& function,
    const analysis::TypeAnalysis& type_analysis,
    structured_control_flow::ControlFlowNode& node,
    const std::set<std::string>& results
) {
    auto* block = dynamic_cast<structured_control_flow::Block*>(&node);
    if (!block) {
        return std::nullopt;
    }
    auto& graph = block->dataflow();
    math::tensor::TensorCopyNode* copy = nullptr;
    for (auto& dataflow_node : graph.nodes()) {
        if (auto* library_node = dynamic_cast<math::tensor::TensorCopyNode*>(&dataflow_node); library_node && !copy) {
            copy = library_node;
        } else if (!dynamic_cast<data_flow::AccessNode*>(&dataflow_node) ||
                   dynamic_cast<data_flow::ConstantNode*>(&dataflow_node)) {
            return std::nullopt;
        }
    }
    if (!copy) {
        return std::nullopt;
    }
    // The copy reads X and writes through the pointer Y, both inputs.
    std::string source, target;
    for (auto& memlet : graph.in_edges(*copy)) {
        auto& data = static_cast<const data_flow::AccessNode&>(memlet.src()).data();
        if (memlet.dst_conn() == copy->inputs().at(math::tensor::TensorCopyNode::X_INPUT_IDX)) {
            source = data;
        } else if (memlet.dst_conn() == copy->inputs().at(math::tensor::TensorCopyNode::Y_INPUT_IDX)) {
            target = data;
        }
    }
    if (source.empty() || target.empty() || source == target || !function.is_transient(source) ||
        !results.contains(target)) {
        return std::nullopt;
    }
    auto* source_element = type_analysis.element_type_or_hint(source);
    auto* target_element = type_analysis.element_type_or_hint(target);
    if (function.kind(source) != types::TypeID::Pointer || function.kind(target) != types::TypeID::Pointer ||
        !source_element || !target_element || source_element->primitive_type() != target_element->primitive_type()) {
        return std::nullopt;
    }
    return Copy{source, target, copy->layout_x(), copy->layout_y()};
}

/**
 * Queues in @p rewrites what makes the memlet @p memlet of @p copy's source access the target where the copy moves
 * the element, the copy laying out its elements as @p from in the source and @p to in the target; whether it can.
 */
bool relocate(
    memory::LayoutAnalysis& layouts,
    data_flow::Memlet& memlet,
    const TensorLayout& from,
    const TensorLayout& to,
    const types::IType& pointer,
    const symbolic::Assumptions& scope,
    std::vector<std::function<void()>>& rewrites
) {
    auto region = whole(from);
    // The box in the copy's index space of the elements an access reaches from @p lower to @p upper.
    auto box = [&](const std::vector<std::optional<size_t>>& dimensions,
                   const data_flow::Subset& lower,
                   const data_flow::Subset& upper) {
        memory::Box result{from, data_flow::Subset(from.dims(), symbolic::zero()), {}};
        result.upper = result.lower;
        for (size_t d = 0; d < dimensions.size(); ++d) {
            if (dimensions[d]) {
                result.lower[*dimensions[d]] = lower.at(d);
                result.upper[*dimensions[d]] = upper.at(d);
            }
        }
        return result;
    };

    // A library node's operand: a bare pointer the node addresses with its own layout.
    auto* library = dynamic_cast<data_flow::LibraryNode*>(&memlet.dst());
    if (library && memlet.subset().empty()) {
        const auto& inputs = library->inputs();
        auto input = std::find(inputs.begin(), inputs.end(), memlet.dst_conn());
        auto layout = memory::operand_layout(memlet, memory::OperandAccess::Any);
        if (input == inputs.end() || !layout) {
            return false;
        }
        auto dimensions = memory::dimensions_in(*layout, from);
        if (!dimensions) {
            return false;
        }
        data_flow::Subset lower(layout->dims(), symbolic::zero()), upper;
        for (auto& extent : layout->shape()) {
            upper.push_back(symbolic::sub(extent, symbolic::one()));
        }
        auto view = memory::relocate(*layout, *dimensions, to);
        int index = static_cast<int>(input - inputs.begin());
        if (!memory::contains(region, box(*dimensions, lower, upper), scope) ||
            !library->can_relocalize_operand(index, view)) {
            return false;
        }
        rewrites.push_back([library, index, view, &memlet, &pointer]() {
            library->relocalize_operand(index, view);
            memlet.set_base_type(pointer);
        });
        return true;
    }

    // An element a code node reads or writes.
    if (!dynamic_cast<data_flow::CodeNode*>(&memlet.dst()) && !dynamic_cast<data_flow::CodeNode*>(&memlet.src())) {
        return false;
    }
    auto* access = layouts.access(memlet);
    if (!access || !access->is_point()) {
        return false;
    }
    auto dimensions = memory::dimensions_in(access->layout, from);
    if (!dimensions) {
        return false;
    }
    for (size_t d = 0; d < dimensions->size(); ++d) {
        if (!(*dimensions)[d] && !symbolic::eq(access->min_subset.at(d), symbolic::zero())) {
            return false;
        }
    }
    if (!memory::contains(region, box(*dimensions, access->min_subset, access->min_subset), scope)) {
        return false;
    }
    auto address = memory::relocate(access->min_subset, *dimensions, to);
    rewrites.push_back([address, &memlet, &pointer]() {
        memlet.set_subset({address});
        memlet.set_base_type(pointer);
    });
    return true;
}

/// Forwards @p copy, the child at @p position of the root; whether it could.
bool forward(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    size_t position,
    const Copy& copy
) {
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();
    auto scope = analysis_manager.get<analysis::AssumptionsAnalysis>().get(root, true);
    if (!dense(copy.to) || !injective(copy.from, scope)) {
        return false;
    }
    // A reshape of dense layouts leaves each element where it is; a copy permuting or squeezing indices moves them.
    bool rename = dense(copy.from);
    auto from = squeezed(copy.from), to = squeezed(copy.to);
    if (!rename && !same_shape(from, to)) {
        return false;
    }

    std::optional<size_t> allocation, release;
    std::vector<size_t> users;
    for (size_t i = 0; i < root.size(); ++i) {
        if (i == position) {
            continue;
        }
        auto& child = root.at(i);
        auto* block = dynamic_cast<structured_control_flow::Block*>(&child);
        if (block && stdlib::MallocNode::allocated(block->dataflow()) == copy.source) {
            if (allocation || i > position) {
                return false;
            }
            allocation = i;
            continue;
        }
        if (block && stdlib::FreeNode::released(block->dataflow()) == copy.source) {
            if (release || i < position) {
                return false;
            }
            release = i;
            continue;
        }
        auto accesses = analysis_manager.get<memory::AccessAnalysis>().accesses(child);
        if (i > position) {
            if (accesses.contains(copy.source)) {
                return false;
            }
            continue;
        }
        if (accesses.contains(copy.target)) {
            return false;
        }
        auto found = accesses.find(copy.source);
        if (found == accesses.end()) {
            continue;
        }
        if (!allocation || !found->second.boxes) {
            return false;
        }
        if (rename) {
            for (auto& box : *found->second.boxes) {
                if (!memory::contains(whole(copy.from), box, scope)) {
                    return false;
                }
            }
        }
        users.push_back(i);
    }
    if (!allocation) {
        return false;
    }

    // The rewrites run below and keep a reference to the type of the relocated accesses.
    std::unique_ptr<types::IType> pointer_type;
    std::vector<std::function<void()>> rewrites;
    if (!rename) {
        auto& layouts = analysis_manager.get<memory::LayoutAnalysis>();
        auto& assumptions = analysis_manager.get<analysis::AssumptionsAnalysis>();
        // Relocated accesses address the target's elements linearly.
        auto& type_analysis = analysis_manager.get<analysis::TypeAnalysis>();
        auto* element = type_analysis.element_type_or_hint(copy.target);
        if (!element) {
            return false;
        }
        pointer_type = types::with_pointee(type_analysis.declaration(copy.target), element);
        auto& pointer = *pointer_type;
        bool relocatable = true;
        for (auto i : users) {
            visitor::for_each_block(
                root.at(i),
                [&](structured_control_flow::Block& block) {
                    auto& graph = block.dataflow();
                    // The loops around the block bound its indices.
                    auto& scope = assumptions.get(block, true);
                    for (auto* access : graph.data_nodes()) {
                        if (!relocatable || access->data() != copy.source) {
                            continue;
                        }
                        for (auto& memlet : graph.out_edges(*access)) {
                            relocatable = relocatable && relocate(layouts, memlet, from, to, pointer, scope, rewrites);
                        }
                        for (auto& memlet : graph.in_edges(*access)) {
                            relocatable = relocatable && relocate(layouts, memlet, from, to, pointer, scope, rewrites);
                        }
                        rewrites.push_back([access, &copy]() {
                            access->data(copy.target);
                        });
                    }
                },
                /*include_while=*/true
            );
        }
        if (!relocatable) {
            return false;
        }
    }

    if (rename) {
        for (auto i : users) {
            root.at(i).replace(symbolic::symbol(copy.source), symbolic::symbol(copy.target));
        }
    }
    for (auto& rewrite : rewrites) {
        rewrite();
    }
    if (release) {
        builder.remove_child(root, *release);
    }
    builder.remove_child(root, position);
    builder.remove_child(root, *allocation);
    builder.remove_container(copy.source);
    return true;
}

} // namespace

BufferForwardingPass::BufferForwardingPass(std::set<std::string> results) : results_(std::move(results)) {
}

std::string BufferForwardingPass::name() {
    return "BufferForwardingPass";
}

bool BufferForwardingPass::run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& root = builder.subject().root();
    bool changed = false;
    for (size_t position = 0; position < root.size();) {
        auto copy =
            view_copy(builder.subject(), analysis_manager.get<analysis::TypeAnalysis>(), root.at(position), results_);
        if (copy && forward(builder, analysis_manager, position, *copy)) {
            analysis_manager.invalidate_all();
            changed = true;
            position = 0;
        } else {
            ++position;
        }
    }
    return changed;
}

} // namespace passes
} // namespace sdfg
