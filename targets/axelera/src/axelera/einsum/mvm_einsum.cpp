#include "docc/target/axelera/einsum/mvm_einsum.h"
#include "docc/target/axelera/analysis/declarations.h"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/matmul_node.h>
#include <sdfg/einsum/einsum_replacer.h>
#include <sdfg/serializer/json_serializer.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <sdfg/visitor/for_each.h>
#include <set>
#include <string>
#include "docc/target/axelera/einsum/mvm_build.h"

namespace docc::target::axelera::einsum {

using namespace sdfg;

std::optional<analysis::MvmProblem> MvmEinsumReplacer::
    problem(const sdfg::einsum::EinsumCluster& cluster, MatMulAnalysis& analysis) const {
    if (!analyze(cluster, analysis) || analysis.input_type != types::PrimitiveType::Int8 ||
        analysis.accumulator_type != types::PrimitiveType::Int32 ||
        (analysis.output_type != types::PrimitiveType::Int32 && analysis.output_type != types::PrimitiveType::Float)) {
        return std::nullopt;
    }
    auto m = sdfg::symbolic::constant(analysis.m), n = sdfg::symbolic::constant(analysis.n), k = sdfg::symbolic::constant(analysis.k);
    // Each operand is one dense matrix, wherever it starts in its container (see MvmOperands).
    auto dense = [](const math::tensor::TensorLayout& layout, int64_t rows, int64_t columns) {
        math::tensor::TensorLayout at_start(layout.shape(), layout.strides(), sdfg::symbolic::zero());
        return analysis::dense_matrices(at_start, rows, columns) == 1;
    };
    if (!m || !n || !k || !dense(*analysis.layout_a, *m, *k) || !dense(*analysis.layout_b, *k, *n) ||
        !dense(*analysis.layout_y, *m, *n)) {
        return std::nullopt;
    }
    return analysis::tile_problem(target_, *m, *n, *k);
}

bool MvmEinsumReplacer::can_be_applied(const sdfg::einsum::EinsumCluster& cluster) const {
    MatMulAnalysis analysis;
    return problem(cluster, analysis).has_value();
}

sdfg::einsum::ReplaceOutcome MvmEinsumReplacer::
    replace(sdfg::einsum::EinsumReplacementContext& context, const sdfg::einsum::EinsumCluster& cluster) const {
    MatMulAnalysis analysis;
    auto mvm = problem(cluster, analysis);
    if (!mvm) {
        return context.unapplicable();
    }
    using InputUse = sdfg::passes::LibNodeExpander::InputUse;
    // The cluster's inputs, then its output.
    auto access =
        context.replacement_requires_access_nodes({InputUse::Scalar, InputUse::Scalar, InputUse::Scalar}, true);
    if (!access) {
        return context.unable();
    }
    auto& sequence = access->replace_with_sequence();
    MvmOperands operands{
        .y = cluster.inputs.size(),
        .a = static_cast<size_t>(analysis.a_idx),
        .b = static_cast<size_t>(analysis.b_idx),
        .in_program = true,
        .accumulate = true,
        .y_offset = analysis.layout_y->offset(),
        .a_offset = analysis.layout_a->offset(),
        .b_offset = analysis.layout_b->offset(),
    };
    build_mvm(*access, sequence, *mvm, cluster.consumed_loops.front()->debug_info(), operands);
    return access->successfully_expanded();
}

namespace {

/// A step that assigns elements of one container to another, or a constant: a nest of maps around one block with one
/// assignment.
struct Assignment {
    std::vector<structured_control_flow::Map*> maps;
    const data_flow::AccessNode* src = nullptr;
    const data_flow::Memlet* read = nullptr;
    const data_flow::AccessNode* dst = nullptr;
    const data_flow::Memlet* write = nullptr;
};

std::optional<Assignment> assignment(structured_control_flow::ControlFlowNode& step) {
    Assignment result;
    auto* node = &step;
    while (auto* map = dynamic_cast<structured_control_flow::Map*>(node)) {
        if (map->root().size() != 1) {
            return std::nullopt;
        }
        result.maps.push_back(map);
        node = &map->root().at(0);
    }
    auto* block = dynamic_cast<structured_control_flow::Block*>(node);
    if (result.maps.empty() || !block || block->dataflow().tasklets().size() != 1 ||
        !block->dataflow().library_nodes().empty()) {
        return std::nullopt;
    }
    auto* tasklet = *block->dataflow().tasklets().begin();
    if (tasklet->code() != data_flow::TaskletCode::assign) {
        return std::nullopt;
    }
    for (auto& memlet : block->dataflow().in_edges(*tasklet)) {
        result.src = dynamic_cast<const data_flow::AccessNode*>(&memlet.src());
        result.read = &memlet;
    }
    for (auto& memlet : block->dataflow().out_edges(*tasklet)) {
        result.dst = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
        result.write = &memlet;
    }
    if (!result.src || !result.dst) {
        return std::nullopt;
    }
    return result;
}

/// Whether @p subset addresses each element of an @p m x @p n tile once, row by row, as the counters of @p maps run:
/// [i][j] of a nested array, or i * n + j of a pointer.
bool whole_tile(
    const data_flow::Subset& subset, const std::vector<structured_control_flow::Map*>& maps, int64_t m, int64_t n
) {
    if (maps.size() != 2 || sdfg::symbolic::constant(maps[0]->num_iterations()) != m ||
        sdfg::symbolic::constant(maps[1]->num_iterations()) != n || !sdfg::symbolic::eq(maps[0]->init(), sdfg::symbolic::zero()) ||
        !sdfg::symbolic::eq(maps[1]->init(), sdfg::symbolic::zero())) {
        return false;
    }
    auto i = maps[0]->indvar(), j = maps[1]->indvar();
    if (subset.size() == 2) {
        return sdfg::symbolic::eq(subset[0], i) && sdfg::symbolic::eq(subset[1], j);
    }
    // A tile of one row may have no index for it.
    if (m == 1 && subset.size() == 1 && sdfg::symbolic::eq(subset[0], j)) {
        return true;
    }
    return subset.size() == 1 && sdfg::symbolic::
                                     eq(sdfg::symbolic::expand(subset[0]),
                                        sdfg::symbolic::expand(sdfg::symbolic::add(sdfg::symbolic::mul(i, sdfg::symbolic::integer(n)), j)));
}

/// Whether @p step accesses @p container.
bool accesses(structured_control_flow::ControlFlowNode& step, const std::string& container) {
    bool found = false;
    visitor::for_each_block(step, [&](structured_control_flow::Block& block) {
        for (auto* node : block.dataflow().data_nodes()) {
            found |= node->data() == container;
        }
    });
    return found;
}

/// @p products and the buffers tile copies move them between, transitively, such as the buffer of sums in DDR a
/// local tile of it is copied from and back to.
std::set<std::string> copies_of(StructuredSDFG& sdfg, const std::string& products) {
    std::set<std::string> chain{products};
    for (bool grown = true; grown;) {
        grown = false;
        visitor::for_each_block(sdfg.root(), [&](structured_control_flow::Block& block) {
            auto& graph = block.dataflow();
            for (auto* node : graph.library_nodes()) {
                if (!dynamic_cast<const tiles::TileCopyNode*>(node)) {
                    continue;
                }
                std::vector<std::string> ends;
                for (auto& edge : graph.in_edges(*node)) {
                    if (auto* access = dynamic_cast<const data_flow::AccessNode*>(&edge.src())) {
                        ends.push_back(access->data());
                    }
                }
                for (auto& edge : graph.out_edges(*node)) {
                    if (auto* access = dynamic_cast<const data_flow::AccessNode*>(&edge.dst())) {
                        ends.push_back(access->data());
                    }
                }
                if (std::ranges::any_of(ends, [&](auto& end) {
                        return chain.contains(end);
                    })) {
                    for (auto& end : ends) {
                        grown |= chain.insert(end).second;
                    }
                }
            }
        });
    }
    return chain;
}

/**
 * Folds the steps around the MVM at @p at of @p parent, which sums into the @p m x @p n tile @p products, into it: a
 * zeroing of the tile before goes, and the MVM overwrites it; a copy of the tile after into another one of the same
 * type goes, if nothing reads the tile afterwards, and the MVM writes that one.
 */
void fold_products(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Sequence& parent,
    size_t at,
    const std::string& products,
    int64_t m,
    int64_t n
) {
    auto& sdfg = builder.subject();
    auto& mvm = parent.at(at);
    for (size_t k = at; k-- > 0;) {
        if (!accesses(parent.at(k), products)) {
            continue;
        }
        auto zeroing = assignment(parent.at(k));
        auto zero = zeroing && dynamic_cast<const data_flow::ConstantNode*>(zeroing->src) &&
                    std::stod(zeroing->src->data()) == 0.0;
        if (zero && zeroing->dst->data() == products && whole_tile(zeroing->write->subset(), zeroing->maps, m, n)) {
            // The first panel of K overwrites the products, the later ones add to them.
            visitor::for_each_block(mvm, [&](structured_control_flow::Block& block) {
                sdfg::symbolic::Condition accumulate = sdfg::symbolic::__false__();
                for (auto* node : structured_control_flow::ControlFlowNode::parent_chain(block)) {
                    auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(node);
                    if (loop && loop->indvar()->get_name().starts_with("mvm_panel")) {
                        accumulate = sdfg::symbolic::Lt(sdfg::symbolic::zero(), loop->indvar());
                    }
                }
                for (auto* node : block.dataflow().library_nodes()) {
                    if (auto* matmul = dynamic_cast<math::tensor::MatMulNode*>(node)) {
                        matmul->set_accumulate(accumulate);
                    }
                }
            });
            builder.remove_child(parent, k);
            --at;
        }
        break;
    }
    for (size_t k = at + 1; k < parent.size(); ++k) {
        if (!accesses(parent.at(k), products)) {
            continue;
        }
        auto copy = assignment(parent.at(k));
        if (!copy || copy->src->data() != products || copy->dst->data() == products ||
            !whole_tile(copy->read->subset(), copy->maps, m, n) ||
            !std::ranges::equal(copy->write->subset(), copy->read->subset(), sdfg::symbolic::eq) ||
            analysis::declaration(sdfg, copy->dst->data())->print() != analysis::declaration(sdfg, products)->print()) {
            break;
        }
        bool read_later = false;
        for (size_t later = k + 1; later < parent.size(); ++later) {
            read_later |= accesses(parent.at(later), products);
        }
        if (read_later) {
            break;
        }
        auto result = copy->dst->data();
        builder.remove_child(parent, k);
        static_cast<structured_control_flow::Sequence&>(parent.at(at))
            .replace(sdfg::symbolic::symbol(products), sdfg::symbolic::symbol(result));
        break;
    }
}

} // namespace

bool MvmEinsumTransform::
    run(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager, bool apply) {
    MvmEinsumReplacer replacer(arch(analysis_manager.options()));
    sdfg::einsum::EinsumDetection detector(analysis_manager);
    detector.run(loop_);
    for (auto& cluster : detector.einsums()) {
        // The einsum is the whole nest.
        if (cluster->consumed_loops.empty() || cluster->consumed_loops.front() != &loop_ ||
            !replacer.can_be_applied(*cluster)) {
            continue;
        }
        if (!apply) {
            return true;
        }
        auto products = cluster->output_node->data();
        MvmEinsumReplacer::MatMulAnalysis analysis;
        auto problem = replacer.problem(*cluster, analysis);
        auto& parent = static_cast<structured_control_flow::Sequence&>(*loop_.get_parent());
        auto at = parent.index(loop_);
        if (!sdfg::einsum::replace_einsum_cluster(builder, *cluster, replacer).applied) {
            return false;
        }
        // The MVM sums into floats: so do the buffers its sums move through.
        for (auto& container : copies_of(builder.subject(), products)) {
            retype_to_float(builder, container);
        }
        fold_products(builder, parent, at, products, problem->m, problem->n);
        analysis_manager.invalidate_all();
        return true;
    }
    return false;
}

bool MvmEinsumTransform::
    can_be_applied(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    return run(builder, analysis_manager, false);
}

void MvmEinsumTransform::apply(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    if (!run(builder, analysis_manager, true)) {
        throw sdfg::transformations::
            InvalidTransformationException("AxeleraMvmEinsumTransform: the MVM does not run this nest");
    }
}

void MvmEinsumTransform::to_json(nlohmann::json& j) const {
    j["transformation_type"] = name();
    j["parameters"] = nlohmann::json::object();
    serializer::JSONSerializer serializer(false);
    j["subgraph"] = nlohmann::json::object();
    j["subgraph"]["0"] = nlohmann::json::object();
    serializer.serialize_node(j["subgraph"]["0"], loop_);
}

MvmEinsumTransform MvmEinsumTransform::from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) {
    auto id = desc["subgraph"]["0"]["element_id"].get<size_t>();
    auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(builder.find_element_by_id(id));
    if (!loop) {
        throw sdfg::transformations::InvalidTransformationDescriptionException(
            "AxeleraMvmEinsumTransform: no loop with ID " + std::to_string(id)
        );
    }
    return MvmEinsumTransform(*loop);
}

} // namespace docc::target::axelera::einsum
