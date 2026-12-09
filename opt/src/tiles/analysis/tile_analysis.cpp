#include "sdfg/tiles/analysis/tile_analysis.h"

#include <functional>
#include <map>
#include <optional>
#include <unordered_set>
#include <utility>

#include "sdfg/data_flow/data_flow_graph.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/memory/layout.h"
#include "sdfg/memory/pointer.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/if_else.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/structured_sdfg.h"
#include "sdfg/symbolic/symbolic.h"

namespace sdfg {
namespace tiles {

using structured_control_flow::ControlFlowNode;
using structured_control_flow::StructuredLoop;

TileAnalysis::TileAnalysis(StructuredSDFG& sdfg) : analysis::Analysis(sdfg) {
}

namespace {

std::optional<tiles::Tile>
build_tile(const StructuredSDFG& sdfg, StructuredLoop& loop, const std::string& container, const memory::Access& mt) {
    // Source layout: tile-local coordinate -> global element. The over-approximated
    // extents must be constant-bounded (non-null) to form a Layout.
    auto extents = mt.extents_approx();
    if (extents.empty()) {
        return std::nullopt;
    }
    for (const auto& e : extents) {
        if (e.is_null()) {
            return std::nullopt;
        }
    }
    const memory::Layout& ml = mt.layout;
    if (ml.strides().size() != extents.size() || mt.min_subset.size() != extents.size()) {
        return std::nullopt;
    }
    // Fold the tile base into the offset: g(local) = off + sum_d stride_d * local_d,
    // off = ml.offset + sum_d stride_d * min_d.
    symbolic::Expression off = ml.offset();
    for (size_t d = 0; d < extents.size(); ++d) {
        off = symbolic::add(off, symbolic::mul(ml.strides()[d], mt.min_subset[d]));
    }
    math::tensor::TensorLayout tl(extents, ml.strides(), off);

    auto axes = tiles::TileAxis::enclosing(loop, mt.min_subset, ml.offset());
    const auto summary = memory::body_uses(sdfg, loop, container);
    // TensorLayout is row-major (dim 0 outermost); the tiles geometry is colex
    // (dim 0 fastest), so reverse the mode order at the boundary.
    symbolic::MultiExpression shape(tl.shape().rbegin(), tl.shape().rend());
    symbolic::MultiExpression stride(tl.strides().rbegin(), tl.strides().rend());
    tiles::Layout source(shape, stride, tl.offset());
    return tiles::Tile(container, source, std::move(axes), summary.reads, summary.writes);
}

} // namespace

void TileAnalysis::run(analysis::AnalysisManager& analysis_manager) {
    // Lazy/local model: no eager enumeration of loops x containers. Capture the
    // manager and resolve each tile on demand in tile(), so cost scales with the
    // queried subset (and follows MemoryLayoutAnalysis once it, too, is local).
    tiles_.clear();
    analysis_manager_ = &analysis_manager;
}

std::optional<tiles::Tile> TileAnalysis::compute_tile(const ControlFlowNode& scope, const std::string& container) const {
    if (analysis_manager_ == nullptr) {
        return std::nullopt;
    }
    auto* loop = dynamic_cast<StructuredLoop*>(const_cast<ControlFlowNode*>(&scope));
    if (loop == nullptr) {
        return std::nullopt;
    }
    auto& mla = analysis_manager_->get<memory::LayoutAnalysis>();
    const memory::Access* mt = mla.tile(*loop, container);
    if (mt == nullptr) {
        return std::nullopt;
    }
    return build_tile(sdfg_, *loop, container, *mt);
}

const tiles::Tile* TileAnalysis::tile(const ControlFlowNode& scope, const std::string& container) const {
    auto key = std::make_pair(&scope, container);
    auto it = tiles_.find(key);
    if (it == tiles_.end()) {
        it = tiles_.emplace(std::move(key), compute_tile(scope, container)).first;
    }
    return it->second ? &*it->second : nullptr;
}

bool is_constant_bounded(const memory::AccessGroup* group) {
    if (!group) {
        return false;
    }
    auto extents = group->tile.extents_approx();
    if (extents.empty()) {
        return false;
    }
    for (auto& extent : extents) {
        if (extent.is_null() || !SymEngine::is_a<SymEngine::Integer>(*extent)) {
            return false;
        }
    }
    return true;
}

const std::vector<memory::AccessGroup>* tile_groups(
    structured_control_flow::StructuredLoop& loop,
    const std::string& container,
    analysis::AnalysisManager& analysis_manager
) {
    return analysis_manager.get<memory::LayoutAnalysis>().tile_groups(loop, container);
}

symbolic::Expression tile_element_count(const memory::AccessGroup* group) {
    if (!group) {
        return symbolic::integer(0);
    }
    symbolic::Expression count = symbolic::integer(1);
    for (auto& extent : group->tile.extents_approx()) {
        if (extent.is_null()) {
            return SymEngine::null;
        }
        count = symbolic::mul(count, extent);
    }
    return symbolic::simplify(count);
}

const memory::AccessGroup* localizable_tile(
    structured_control_flow::StructuredLoop& loop,
    const std::string& container,
    analysis::AnalysisManager& analysis_manager
) {
    auto* groups = analysis_manager.get<memory::LayoutAnalysis>().tile_groups(loop, container);
    if (!groups || groups->size() != 1) {
        return nullptr;
    }
    const auto& group = groups->front();
    std::unordered_set<const data_flow::Memlet*> members(group.memlets.begin(), group.memlets.end());

    // Every memlet of the container in the loop body must belong to the group;
    // an unanalyzable (ungrouped) or split memlet makes wholesale rewriting unsafe.
    bool covered = true;
    std::function<void(structured_control_flow::ControlFlowNode&)> walk;
    walk = [&](structured_control_flow::ControlFlowNode& node) {
        if (!covered) {
            return;
        }
        if (auto* block = dyn_cast<structured_control_flow::Block*>(&node)) {
            auto& dfg = block->dataflow();
            for (auto* access : dfg.data_nodes()) {
                if (access->data() != container) {
                    continue;
                }
                for (auto& memlet : dfg.out_edges(*access)) {
                    if (members.count(&memlet) == 0) {
                        covered = false;
                        return;
                    }
                }
                for (auto& memlet : dfg.in_edges(*access)) {
                    if (members.count(&memlet) == 0) {
                        covered = false;
                        return;
                    }
                }
            }
        } else if (auto* seq = dyn_cast<structured_control_flow::Sequence*>(&node)) {
            for (size_t i = 0; i < seq->size(); i++) {
                walk(seq->at(i));
            }
        } else if (auto* inner = dyn_cast<structured_control_flow::StructuredLoop*>(&node)) {
            walk(inner->root());
        } else if (auto* if_else = dyn_cast<structured_control_flow::IfElse*>(&node)) {
            for (size_t i = 0; i < if_else->size(); i++) {
                walk(if_else->at(i).first);
            }
        }
    };
    walk(loop.root());

    return covered ? &group : nullptr;
}

} // namespace tiles
} // namespace sdfg
