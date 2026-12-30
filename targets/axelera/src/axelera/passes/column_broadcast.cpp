#include "docc/target/axelera/passes/column_broadcast.h"

#include <tuple>

#include <sdfg/data_flow/library_nodes/math/tensor/copy_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/elementwise_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/reduce_ops/argmax_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/reduce_ops/argsort_node.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/types/array.h>
#include <sdfg/types/tensor.h>
#include <sdfg/visitor/for_each.h>

#include "docc/target/axelera/analysis/programs.h"
#include "docc/target/axelera/machine.h"
#include "docc/target/axelera/plugin.h"

namespace docc::target::axelera::passes {

namespace {

/// Whether @p container, as the root's blocks before @p position compute it, is a reduction over the last axis of
/// a matrix of @p rows rows, or follows from one by elementwise operations: one value per row, which a row program
/// stores per row and reads in all lanes of the row. Tensor nodes write the tensor at their first input.
bool per_row_result(
    const StructuredSDFG& sdfg,
    structured_control_flow::Sequence& root,
    size_t position,
    std::string container,
    const sdfg::symbolic::Expression& rows
) {
    using namespace math::tensor;
    for (size_t k = position; k-- > 0;) {
        auto* block = dynamic_cast<structured_control_flow::Block*>(&root.at(k));
        if (!block) {
            return false;
        }
        auto& dataflow = block->dataflow();
        bool reads = false;
        for (auto* node : dataflow.data_nodes()) {
            reads |= node->data() == container;
        }
        if (!reads) {
            continue;
        }
        // A variable bound to it, as `mean = np.mean(...)` binds the frontend's temporary: an edge from it alone.
        if (dataflow.library_nodes().empty() && dataflow.tasklets().empty() && dataflow.edges().size() == 1) {
            auto& edge = *dataflow.edges().begin();
            auto* source = dynamic_cast<const data_flow::AccessNode*>(&edge.src());
            auto* target = dynamic_cast<const data_flow::AccessNode*>(&edge.dst());
            if (source && target && target->data() == container &&
                !dynamic_cast<const data_flow::ConstantNode*>(source)) {
                container = source->data();
                continue;
            }
        }
        if (dataflow.library_nodes().size() != 1) {
            return false;
        }
        auto* writer = *dataflow.library_nodes().begin();
        for (auto& edge : dataflow.out_edges(*writer)) {
            auto* target = dynamic_cast<data_flow::AccessNode*>(&edge.dst());
            if (target && target->data() == container) {
                // Its allocation: nothing before computes it.
                return false;
            }
        }
        std::vector<std::string> inputs;
        bool writes = false;
        for (auto& edge : dataflow.in_edges(*writer)) {
            auto* source = dynamic_cast<data_flow::AccessNode*>(&edge.src());
            // Constants and scalars, such as an epsilon the frontend casts, are the same in every row.
            if (!source || dynamic_cast<data_flow::ConstantNode*>(source) ||
                dynamic_cast<const types::Scalar*>(&sdfg.type(source->data()))) {
                continue;
            }
            if (edge.dst_conn() == writer->input(0)) {
                writes = source->data() == container;
            } else {
                inputs.push_back(source->data());
            }
        }
        if (!writes) {
            continue;
        }
        if (auto* reduce = dynamic_cast<ReduceNode*>(writer)) {
            auto& shape = reduce->shape();
            auto last = static_cast<int64_t>(shape.size()) - 1;
            return shape.size() == 2 && reduce->axes().size() == 1 &&
                   (reduce->axes()[0] == last || reduce->axes()[0] == -1) && sdfg::symbolic::eq(shape[0], rows);
        }
        if (!dynamic_cast<ElementWiseDataflowTensorNode*>(writer) || inputs.size() != 1) {
            return false;
        }
        container = inputs.front();
    }
    return false;
}

} // namespace

bool ColumnBroadcastPass::run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis) {
    using namespace math::tensor;
    auto& sdfg = builder.subject();
    using Site = std::tuple<structured_control_flow::Sequence*, structured_control_flow::Block*, data_flow::Memlet*>;
    std::vector<Site> candidates;
    // Columns of fewer than a PWORD's rows, or not of whole PWORDs, which the transposer cannot turn.
    std::vector<Site> spreads;
    // The program's steps, also those a sequential loop's body runs.
    for (auto* scope : analysis::sequential_scopes(sdfg.root())) {
        auto& root = *scope;
        for (size_t i = 0; i < root.size(); ++i) {
            auto* block = dynamic_cast<structured_control_flow::Block*>(&root.at(i));
            if (!block || block->dataflow().library_nodes().size() != 1) {
                continue;
            }
            auto* node = dynamic_cast<ElementWiseDataflowTensorNode*>(*block->dataflow().library_nodes().begin());
            if (!node) {
                continue;
            }
            for (auto& edge : block->dataflow().in_edges(*node)) {
                auto* tensor = dynamic_cast<const types::Tensor*>(&edge.base_type());
                auto* source = dynamic_cast<data_flow::AccessNode*>(&edge.src());
                if (!tensor || !source || dynamic_cast<data_flow::ConstantNode*>(source) ||
                    block->dataflow().in_degree(*source) || edge.dst_conn() == node->input(0) ||
                    !edge.subset().empty() || tensor->element_type().primitive_type() != types::PrimitiveType::Float) {
                    continue;
                }
                const auto& layout = tensor->layout();
                if (layout.dims() != 2 || !sdfg::symbolic::eq(layout.offset(), sdfg::symbolic::zero()) ||
                    !sdfg::symbolic::eq(layout.get_stride(0), sdfg::symbolic::one()) ||
                    !sdfg::symbolic::eq(layout.get_stride(1), sdfg::symbolic::zero())) {
                    continue;
                }
                auto size = [](const sdfg::symbolic::Expression& dimension) -> int64_t {
                    return SymEngine::is_a<SymEngine::Integer>(*dimension)
                               ? SymEngine::down_cast<const SymEngine::Integer&>(*dimension).as_int()
                               : 0;
                };
                auto lanes = static_cast<int64_t>(PWORD_LANES);
                auto rows = size(layout.get_dim(0)), columns = size(layout.get_dim(1));
                if (rows <= 0 || columns <= 0 || columns % lanes != 0 ||
                    per_row_result(sdfg, root, i, source->data(), layout.get_dim(0))) {
                    continue;
                }
                (rows % lanes == 0 ? candidates : spreads).emplace_back(scope, block, &edge);
            }
        }
    }
    for (auto& [root, block, edge] : candidates) {
        const auto& tensor = static_cast<const types::Tensor&>(edge->base_type());
        auto& source = static_cast<data_flow::AccessNode&>(edge->src());
        auto m = tensor.layout().get_dim(0);
        auto n = tensor.layout().get_dim(1);
        auto rows = builder.find_new_name(source.data() + "_broadcast_rows");
        builder.add_container(rows, types::Array(tensor.element_type(), sdfg::symbolic::mul(m, n)));
        auto columns = builder.find_new_name(source.data() + "_broadcast_columns");
        builder.add_container(columns, types::Array(tensor.element_type(), sdfg::symbolic::mul(m, n)));
        auto copy = [&](const std::string& input,
                        const std::string& output,
                        const TensorLayout& layout_x,
                        const TensorLayout& layout_y) {
            auto& stage = builder.add_block_before(*root, *block);
            auto& node = builder.add_library_node<TensorCopyNode>(stage, DebugInfo(), layout_x, layout_y);
            auto& x = builder.add_access(stage, input);
            auto& y = builder.add_access(stage, output);
            builder.add_computational_memlet(stage, x, node, "X", {}, types::Tensor(tensor.element_type(), layout_x));
            builder.add_computational_memlet(stage, y, node, "Y", {}, types::Tensor(tensor.element_type(), layout_y));
        };
        copy(source.data(), rows, TensorLayout({n, m}, {sdfg::symbolic::zero(), sdfg::symbolic::one()}), TensorLayout({n, m}));
        copy(rows, columns, TensorLayout({m, n}, {sdfg::symbolic::one(), m}), TensorLayout({m, n}));
        auto& input = builder.add_access(*block, columns);
        builder.add_memlet(
            *block,
            input,
            edge->src_conn(),
            edge->dst(),
            edge->dst_conn(),
            {},
            types::Tensor(tensor.element_type(), TensorLayout({m, n})),
            edge->debug_info()
        );
        builder.remove_memlet(*block, *edge);
        if (block->dataflow().out_degree(source) == 0) {
            builder.remove_node(*block, source);
        }
    }
    // The rows read their elements from a vector of results per row instead, as they read a reduction's (see
    // per_row_result): the RISC-V spreads each element into every lane of its own PWORD.
    for (auto& [root, block, edge] : spreads) {
        const auto& tensor = static_cast<const types::Tensor&>(edge->base_type());
        auto& source = static_cast<data_flow::AccessNode&>(edge->src());
        auto m = tensor.layout().get_dim(0);
        auto spread = builder.find_new_name(source.data() + "_per_row");
        builder.add_container(spread, types::Array(tensor.element_type(), m));
        auto& stage = builder.add_block_before(*root, *block);
        TensorLayout vector({m});
        auto& node = builder.add_library_node<TensorCopyNode>(stage, DebugInfo(), vector, vector);
        node.set_implementation_type(ImplementationType_AxeleraRowSpread);
        auto& x = builder.add_access(stage, source.data());
        auto& y = builder.add_access(stage, spread);
        builder.add_computational_memlet(stage, x, node, "X", {}, types::Tensor(tensor.element_type(), vector));
        builder.add_computational_memlet(stage, y, node, "Y", {}, types::Tensor(tensor.element_type(), vector));
        auto& input = builder.add_access(*block, spread);
        builder
            .add_memlet(*block, input, edge->src_conn(), edge->dst(), edge->dst_conn(), {}, tensor, edge->debug_info());
        builder.remove_memlet(*block, *edge);
        if (block->dataflow().out_degree(source) == 0) {
            builder.remove_node(*block, source);
        }
    }
    if (!candidates.empty() || !spreads.empty()) {
        analysis.invalidate_all();
    }
    return !candidates.empty() || !spreads.empty();
}

} // namespace docc::target::axelera::passes
