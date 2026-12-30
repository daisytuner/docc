#include "sdfg/tiles/transformations/local_storage.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <unordered_set>

#include "sdfg/analysis/assumptions_analysis.h"
#include "sdfg/analysis/loop_analysis.h"
#include "sdfg/analysis/type_analysis.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/data_flow/library_nodes/atomic_op_node.h"
#include "sdfg/data_flow/library_nodes/barrier_local_node.h"
#include "sdfg/data_flow/library_nodes/math/cmath/cmath_node.h"
#include "sdfg/data_flow/library_nodes/math/math_node.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/memory/layout.h"
#include "sdfg/memory/pointer.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/if_else.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/structured_control_flow/reduce.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/structured_sdfg.h"
#include "sdfg/symbolic/extreme_values.h"
#include "sdfg/tiles/analysis/reduction_buffer_analysis.h"
#include "sdfg/tiles/analysis/tile_analysis.h"
#include "sdfg/tiles/bank_conflicts.h"
#include "sdfg/tiles/library_nodes/tile_copy_node.h"
#include "sdfg/tiles/locality.h"
#include "sdfg/tiles/tile.h"
#include "sdfg/tiles/tile_target_registry.h"
#include "sdfg/types/array.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/types/type.h"
#include "sdfg/types/utils.h"
#include "sdfg/users/users.h"
#include "sdfg/visitor/for_each.h"

namespace sdfg {
namespace transformations {

namespace {

bool is_col_major_operand(const std::vector<symbolic::Expression>& strides) {
    return strides.size() == 2 && symbolic::eq(strides[0], symbolic::one()) &&
           !symbolic::eq(strides[1], symbolic::one());
}

bool has_library_operand(const std::unordered_set<const data_flow::Memlet*>& memlets) {
    for (const auto* m : memlets) {
        if (dynamic_cast<const data_flow::LibraryNode*>(&m->dst())) {
            return true;
        }
    }
    return false;
}

// Assumptions for discharging a copy's boundary guard: the enclosing scope's
// assumptions (tile-tight bounds + coupled constraints on the grid/block
// indvars) plus the freshly-created copy indvars pinned to their own [0, size-1]
// range. `is_le` then proves `base + idx <= max` for a fully-covering tile.
symbolic::Assumptions build_copy_discharge_assumptions(
    analysis::AnalysisManager& analysis_manager,
    structured_control_flow::ControlFlowNode& scope,
    const std::vector<symbolic::Expression>& indvars,
    const std::vector<symbolic::Expression>& inclusive_uppers
) {
    auto& aa = analysis_manager.get<analysis::AssumptionsAnalysis>();
    symbolic::Assumptions assums = aa.get(scope, /*include_trivial_bounds=*/true);
    for (size_t i = 0; i < indvars.size() && i < inclusive_uppers.size(); ++i) {
        if (!SymEngine::is_a<SymEngine::Symbol>(*indvars[i]) || inclusive_uppers[i].is_null()) {
            continue;
        }
        auto sym = SymEngine::rcp_static_cast<const SymEngine::Symbol>(indvars[i]);
        symbolic::Assumption a(sym);
        a.add_lower_bound(symbolic::integer(0));
        a.tight_lower_bound(symbolic::integer(0));
        a.add_upper_bound(inclusive_uppers[i]);
        a.tight_upper_bound(inclusive_uppers[i]);
        assums.insert_or_assign(sym, a);
    }
    return assums;
}

/// Build the nested-array buffer type `elem[axes[0]][axes[1]]...` (outermost
/// first). Only the outermost array carries @p storage; the inner arrays and the
/// scalar element keep default storage so the declaration emits a single storage
/// qualifier. Each array level's num_elements is the per-axis stride source, so
/// codegen recovers multi-dimensional strides directly from the type. A
/// degenerate (no-axis) tile becomes a single-element [1] buffer.
std::unique_ptr<types::IType> make_nested_array(
    const std::vector<symbolic::Expression>& axes, const types::IType& scalar, const types::StorageType& storage
) {
    // 16-byte alignment on the tile buffer lets the cooperative float4 cp.async /
    // LDS.128 addresses (shared) and the per-thread int4 vector copy (register,
    // emitted by the reference TileCopyNode dispatcher under VectorSync) be
    // provably aligned (emitted as __attribute__((aligned(16)))).
    const size_t align = 16;
    if (axes.empty()) {
        return std::make_unique<types::Array>(storage, align, "", scalar, symbolic::integer(1));
    }
    std::unique_ptr<types::IType> inner = scalar.clone();
    for (size_t a = axes.size() - 1; a >= 1; a--) {
        inner = std::make_unique<types::Array>(*inner, axes[a]);
    }
    return std::make_unique<types::Array>(storage, align, "", *inner, axes[0]);
}

/// True if @p scope's body reads @p container in any block.
bool scope_reads_container(structured_control_flow::ControlFlowNode& scope, const std::string& container) {
    bool reads = false;
    visitor::for_each_block(scope, [&](structured_control_flow::Block& block) {
        for (auto* access : block.dataflow().data_nodes()) {
            if (access->data() == container) {
                reads = true;
            }
        }
    });
    return reads;
}

/// Block-level GPU-offloaded loops in @p loop's body that access @p container.
std::vector<structured_control_flow::StructuredLoop*> block_scheduled_consumers(
    structured_control_flow::StructuredLoop& loop,
    const std::string& container,
    analysis::AnalysisManager& analysis_manager
) {
    auto& loop_analysis = analysis_manager.get<analysis::LoopAnalysis>();
    std::vector<structured_control_flow::StructuredLoop*> consumers;
    for (auto* descendant : loop_analysis.descendants(&loop)) {
        auto* descendant_loop = dynamic_cast<structured_control_flow::StructuredLoop*>(descendant);
        if (!descendant_loop) {
            continue;
        }
        if (tiles::AxisSchedule::drives_cooperative_copy(descendant_loop->schedule_type()) &&
            scope_reads_container(descendant_loop->root(), container)) {
            consumers.push_back(descendant_loop);
        }
    }
    // Keep only the outermost consumers. Dropping a nested consumer loses no
    // footprint: memory::LayoutAnalysis builds a loop's tile bottom-up, unfolding
    // every loop at or below it to its full range, and localizable_tile accepts the
    // outer consumer only if its single tile group owns every memlet of the
    // container in its body. The nested consumer's accesses are thus members of
    // the outer group, inside its bounds, and rewritten with it. Resolving the
    // shared tile at a nested consumer instead would leak indvars of the loops
    // between it and @p loop into the copy emitted at @p loop.
    std::unordered_set<structured_control_flow::ControlFlowNode*> consumer_set(consumers.begin(), consumers.end());
    std::vector<structured_control_flow::StructuredLoop*> outermost;
    for (auto* consumer : consumers) {
        bool nested = false;
        for (auto* ancestor : structured_control_flow::ControlFlowNode::parent_chain(*consumer)) {
            if (ancestor != consumer && consumer_set.count(ancestor)) {
                nested = true;
                break;
            }
        }
        if (!nested) {
            outermost.push_back(consumer);
        }
    }
    return outermost;
}

/// True if every symbol of @p expr is defined on entry to @p loop's body, i.e.
/// nothing inside the body (an inner loop's indvar, a scalar assignment) writes
/// it. A copy emitted at the top of the body can only use such symbols.
bool is_defined_at_body_entry(
    const symbolic::Expression& expr,
    structured_control_flow::StructuredLoop& loop,
    analysis::AnalysisManager& analysis_manager
) {
    if (expr.is_null()) {
        return false;
    }
    auto& users = analysis_manager.get<users::Users>();
    users::UsersView body_users(users, loop.root());
    for (const auto& symbol : symbolic::atoms(expr)) {
        if (!body_users.writes(symbol->get_name()).empty()) {
            return false;
        }
    }
    return true;
}

/// True if the source window of a copy of @p tile emitted at the top of @p loop's
/// body is expressible there: every base, stride and the layout offset (which
/// tensor-typed memlets and library-node operands without immediate strides keep
/// instead of folding it into the bases). The extents need no check;
/// is_constant_bounded makes them integer constants.
bool is_tile_window_defined_at_body_entry(
    const memory::Access& tile,
    structured_control_flow::StructuredLoop& loop,
    analysis::AnalysisManager& analysis_manager
) {
    for (const auto& base : tile.min_subset) {
        if (!is_defined_at_body_entry(base, loop, analysis_manager)) {
            return false;
        }
    }
    for (const auto& stride : tile.layout.strides()) {
        if (!is_defined_at_body_entry(stride, loop, analysis_manager)) {
            return false;
        }
    }
    return is_defined_at_body_entry(tile.layout.offset(), loop, analysis_manager);
}

/// True if two tiles have the same per-dimension base and extent.
bool same_tile_shape(const memory::Access& a, const memory::Access& b) {
    if (a.min_subset.size() != b.min_subset.size()) {
        return false;
    }
    for (size_t d = 0; d < a.min_subset.size(); d++) {
        if (!symbolic::eq(a.min_subset[d], b.min_subset[d])) {
            return false;
        }
    }
    auto ea = a.extents_approx();
    auto eb = b.extents_approx();
    if (ea.size() != eb.size()) {
        return false;
    }
    for (size_t d = 0; d < ea.size(); d++) {
        if (ea[d].is_null() != eb[d].is_null()) {
            return false;
        }
        if (!ea[d].is_null() && !symbolic::eq(ea[d], eb[d])) {
            return false;
        }
    }
    return true;
}

/// The enclosing block-level *_Offload Map along one of @p coop_dims — the axis
/// whose threads cooperatively stage the shared tile. Unlike the immediate
/// enclosing map, this is a *genuine* cooperative axis: in a mixed
/// per-thread+cooperative tile the immediate parent is a per-thread axis, and
/// parallelizing the copy along it would stride over the slot axis and leave each
/// slot only partially filled. Returns nullptr if no cooperative dim resolves to
/// an enclosing offload Map.
structured_control_flow::Map* find_cooperative_offload_map(
    structured_control_flow::StructuredLoop& loop, const std::vector<tiles::TileAxis>& coop_dims
) {
    for (auto* node : structured_control_flow::ControlFlowNode::parent_chain(loop)) {
        auto* map = dynamic_cast<structured_control_flow::Map*>(node);
        if (!map) {
            continue;
        }
        // The cooperative copy is performed by the threads of a block, so only a
        // block-level (Group) offload schedule can drive it (a grid axis selects the
        // block; a legacy fused schedule cannot host a separate copy Map).
        if (!tiles::AxisSchedule::drives_cooperative_copy(map->schedule_type())) {
            continue;
        }
        for (const auto& d : coop_dims) {
            if (symbolic::eq(map->indvar(), d.indvar())) {
                return map;
            }
        }
    }
    return nullptr;
}

/// Resolve the tile target that owns @p loop: the innermost enclosing scheduled
/// Map. Returns nullptr when the loop is not inside any registered Map schedule.
const tiles::TileTarget* enclosing_tile_target(structured_control_flow::StructuredLoop& loop) {
    for (auto* node : structured_control_flow::ControlFlowNode::parent_chain(loop)) {
        if (auto* map = dynamic_cast<structured_control_flow::Map*>(node)) {
            if (auto* target = tiles::TileTargetRegistry::instance().get(map->schedule_type().value())) {
                return target;
            }
        }
    }
    return nullptr;
}

bool is_barrier_block(const structured_control_flow::ControlFlowNode& node) {
    auto* block = dynamic_cast<const structured_control_flow::Block*>(&node);
    if (!block || block->dataflow().nodes().size() != 1) {
        return false;
    }
    auto libs = block->dataflow().library_nodes();
    return libs.size() == 1 && dynamic_cast<const data_flow::BarrierLocalNode*>(*libs.begin()) != nullptr;
}

bool is_copy_in_block(const structured_control_flow::ControlFlowNode& node) {
    auto* block = dynamic_cast<const structured_control_flow::Block*>(&node);
    if (!block) {
        return false;
    }
    auto libs = block->dataflow().library_nodes();
    if (libs.size() != 1) {
        return false;
    }
    auto* copy = dynamic_cast<const tiles::TileCopyNode*>(*libs.begin());
    return copy && copy->direction() == tiles::CopyDirection::In;
}

/// The trailing barrier of a staging group `[barrier?] copy-in+ barrier` directly before
/// @p anchor, or nullptr. Each copy-in writes its own fresh buffer and only reads global
/// memory, so another copy-in can join the group without a fence between them.
structured_control_flow::ControlFlowNode* staging_group_trailing_barrier(
    structured_control_flow::Sequence& parent, structured_control_flow::ControlFlowNode& anchor, bool needs_leading
) {
    const int pos = parent.index(anchor);
    if (pos < 2 || !is_barrier_block(parent.at(pos - 1))) {
        return nullptr;
    }
    int first = pos - 2;
    if (!is_copy_in_block(parent.at(first))) {
        return nullptr;
    }
    while (first > 0 && is_copy_in_block(parent.at(first - 1))) {
        --first;
    }
    if (needs_leading && (first == 0 || !is_barrier_block(parent.at(first - 1)))) {
        return nullptr;
    }
    return &parent.at(pos - 1);
}

/// True if a sequential loop between @p loop and @p coop_map re-runs the staging copy.
bool restaged_per_iteration(structured_control_flow::StructuredLoop& loop, structured_control_flow::Map* coop_map) {
    for (auto* node : structured_control_flow::ControlFlowNode::parent_chain(loop)) {
        if (node == coop_map) {
            return false;
        }
        if (dynamic_cast<structured_control_flow::StructuredLoop*>(node) != nullptr &&
            dynamic_cast<structured_control_flow::Map*>(node) == nullptr) {
            return true;
        }
    }
    return false;
}

/// Fold the block-level per-thread axes addressing @p info into the tile itself, so one
/// block-wide buffer holds the union of the per-slot tiles. Each folded axis must span
/// exactly one block (its Map runs `parallel_size` iterations) and address the bases
/// affinely with a non-negative constant coefficient; the union must not exceed the
/// slots' total size. Returns false (leaving @p info unchanged) when nothing folds.
bool fold_block_slots(structured_control_flow::StructuredLoop& loop, LocalStorage::TileInfo& info) {
    LocalStorage::TileInfo folded = info;
    symbolic::Expression slots = symbolic::integer(1);
    bool any = false;
    auto chain = structured_control_flow::ControlFlowNode::parent_chain(loop);
    for (const auto& axis : tiles::TileAxis::enclosing(loop, info.bases, info.offset)) {
        if (axis.cooperative() || !axis.schedule().has_scratchpad() || axis.schedule().level() != tiles::Level::Group) {
            continue;
        }
        const auto& d = axis.indvar();
        const auto p = axis.schedule().parallel_size()->as_int();
        if (p <= 0 || symbolic::uses(info.offset, d)) {
            return false;
        }
        structured_control_flow::Map* map = nullptr;
        for (auto* node : chain) {
            auto* m = dynamic_cast<structured_control_flow::Map*>(node);
            if (m != nullptr && symbolic::eq(m->indvar(), d)) {
                map = m;
                break;
            }
        }
        if (map == nullptr || map->num_iterations().is_null() ||
            !symbolic::eq(map->num_iterations(), symbolic::integer(p))) {
            return false;
        }
        auto last = symbolic::add(axis.init(), symbolic::mul(axis.stride(), symbolic::integer(p - 1)));
        for (size_t k = 0; k < folded.bases.size(); ++k) {
            auto& base = folded.bases[k];
            auto coeff =
                symbolic::expand(symbolic::sub(symbolic::subs(base, d, symbolic::add(d, symbolic::one())), base));
            if (!SymEngine::is_a<SymEngine::Integer>(*coeff) ||
                SymEngine::rcp_static_cast<const SymEngine::Integer>(coeff)->is_negative()) {
                return false;
            }
            folded.dimensions[k] = symbolic::
                add(folded.dimensions[k], symbolic::mul(coeff, symbolic::mul(axis.stride(), symbolic::integer(p - 1))));
            base = symbolic::subs(base, d, axis.init());
            if (k < folded.maxes.size()) {
                folded.maxes[k] = symbolic::subs(folded.maxes[k], d, last);
            }
        }
        slots = symbolic::mul(slots, symbolic::integer(p));
        any = true;
    }
    if (!any) {
        return false;
    }
    symbolic::Expression before = slots;
    symbolic::Expression after = symbolic::integer(1);
    for (size_t k = 0; k < info.dimensions.size(); ++k) {
        before = symbolic::mul(before, info.dimensions[k]);
        after = symbolic::mul(after, folded.dimensions[k]);
    }
    if (!symbolic::is_true(symbolic::Le(after, before))) {
        return false;
    }
    info = std::move(folded);
    return true;
}

} // namespace

std::vector<size_t> LocalStorage::TileInfo::varying_dims() const {
    std::vector<size_t> dims;
    for (size_t d = 0; d < dimensions.size(); d++) {
        if (!symbolic::eq(dimensions.at(d), symbolic::integer(1))) {
            dims.push_back(d);
        }
    }
    return dims;
}

std::vector<symbolic::Expression> LocalStorage::TileInfo::varying_sizes() const {
    std::vector<symbolic::Expression> sizes;
    for (size_t d : varying_dims()) {
        sizes.push_back(dimensions.at(d));
    }
    return sizes;
}

tiles::Layout LocalStorage::TileInfo::source_layout() const {
    // Fold every dim's base*stride into the offset; the varying dims keep their
    // strides as the layout modes (extent-1 dims contribute only their base).
    symbolic::MultiExpression shape, stride;
    symbolic::Expression folded_offset = offset;
    for (size_t d = 0; d < dimensions.size(); d++) {
        folded_offset = symbolic::add(folded_offset, symbolic::mul(strides.at(d), bases.at(d)));
    }
    for (size_t v : varying_dims()) {
        shape.push_back(dimensions.at(v));
        stride.push_back(strides.at(v));
    }
    return tiles::Layout(shape, stride, folded_offset);
}

std::vector<symbolic::Expression> LocalStorage::TileInfo::
    original_subset(const std::vector<symbolic::Expression>& tile_indices) const {
    return {source_layout().resolve_element(tile_indices, /*require_to_element=*/false)};
}

std::vector<symbolic::Expression> LocalStorage::TileInfo::
    local_index(const std::vector<symbolic::Expression>& access_subset) const {
    std::vector<symbolic::Expression> local;
    for (size_t d = 0; d < dimensions.size(); d++) {
        if (!symbolic::eq(dimensions.at(d), symbolic::integer(1))) {
            local.push_back(symbolic::sub(access_subset.at(d), bases.at(d)));
        }
    }
    return local;
}

bool LocalStorage::has_side_effect(structured_control_flow::StructuredLoop& loop) {
    bool found = false;
    visitor::for_each_block(loop.root(), [&](structured_control_flow::Block& block) {
        if (found) {
            return;
        }
        for (auto* lib_node : block.dataflow().library_nodes()) {
            if (dynamic_cast<data_flow::BarrierLocalNode*>(lib_node)) {
                continue;
            }
            if (dynamic_cast<tiles::TileCopyNode*>(lib_node)) {
                continue;
            }
            if (dynamic_cast<math::MathNode*>(lib_node)) {
                continue;
            }
            if (lib_node->side_effect()) {
                found = true;
                return;
            }
        }
    });
    return found;
}

bool LocalStorage::can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    return prepare(builder, analysis_manager) && reduction_buffers_supported(builder, analysis_manager);
}

bool LocalStorage::
    reduction_buffers_supported(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& buffers = analysis_manager.get<tiles::ReductionBufferAnalysis>();
    if (buffers.is_partial_buffer(container_)) {
        return false;
    }
    const auto affected = buffers.affected_reductions(loop_);
    if (affected.empty()) {
        return true;
    }
    for (auto* reduction : affected) {
        if (std::find(grid_reduce_owners_.begin(), grid_reduce_owners_.end(), reduction) != grid_reduce_owners_.end()) {
            if (reduction->reductions().size() != 1 || !reduction->reductions().front().original_index.is_null()) {
                return false;
            }
            continue;
        }
        for (const auto& entry : reduction->reductions()) {
            if (entry.container == container_) {
                return false;
            }
            if (buffers.buffer(*reduction, entry.container).status != tiles::ReductionBufferStatus::Exact) {
                return false;
            }
        }
    }
    return true;
}

bool LocalStorage::resolve_element(analysis::AnalysisManager& analysis_manager) {
    auto* element = dynamic_cast<const types::Scalar*>(analysis_manager.get<analysis::TypeAnalysis>()
                                                           .element_type(container_, &loop_));
    if (element == nullptr) {
        return false;
    }
    element_ = element->primitive_type();
    return true;
}

bool LocalStorage::prepare(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    tile_info_ = TileInfo{};
    group_memlets_.clear();
    container_read_ = false;
    container_written_ = false;

    // Container must exist and be a pointer or an array.
    if (!sdfg.exists(container_)) {
        return false;
    }
    if (sdfg.type(container_).type_id() != types::TypeID::Pointer &&
        sdfg.type(container_).type_id() != types::TypeID::Array) {
        return false;
    }

    // A reduction accumulator may be localized only when the owning Reduce is
    // non-cooperative (sequential / per-thread): LocalStorage privatizes the
    // accumulator and apply() retargets the Reduce's descriptor to the local
    // buffer. A cooperatively-combined (GPU-offloaded) Reduce, or one enclosing
    // the localized scope, is left to the reduce dispatcher.
    reduce_retargets_.clear();
    grid_reduce_owners_.clear();
    atomic_merge_ = false;
    if (tiles::is_reduction_accumulator(loop_, container_, analysis_manager)) {
        if (!tiles::collect_reduction_owners(loop_, container_, analysis_manager, reduce_retargets_)) {
            return false;
        }
        // A grid-parallel ancestor reduce is privatized here (per-block partial) and
        // its cross-block merge becomes an atomic copy-out; record it for apply().
        grid_reduce_owners_ = tiles::collect_grid_reduction_owners(loop_, container_, analysis_manager);
        atomic_merge_ = !grid_reduce_owners_.empty();
    }

    // Classify the container's accesses directly from the dataflow.
    auto summary = memory::body_uses(sdfg, loop_, container_);
    container_read_ = summary.reads;
    container_written_ = summary.writes;

    // Aliasing or side effects can reach the container outside the memlets we
    // rewrite, making localization unsound.
    if (summary.aliased()) {
        return false;
    }
    if (has_side_effect(loop_)) {
        return false;
    }

    // Nothing to localize unless the container is actually used.
    if (!container_read_ && !container_written_) {
        return false;
    }

    // Enclosing-scope cooperative staging: a read-only tile localized at a GPU map
    // whose body has block-scheduled consumers. The tile is per-block (the map's own
    // indvar is fixed per instance), so resolve its shape from the consumers — where
    // that indvar is opaque — rather than at loop_, where it would unfold across the
    // whole grid. Stage once, reuse across every sibling consumer below.
    if (container_read_ && !container_written_) {
        tiles::LocalityPlan topo =
            //     tiles::LocalityPlan{
            //     {},
            //     false,
            //     true,
            //     false,
            //     false
            // };
            tiles::LocalityPlan::analyze(loop_, tiles::TileAxis::enclosing(loop_, {}), analysis_manager);
        if (topo.enclosing_cooperative()) {
            auto consumers = block_scheduled_consumers(loop_, container_, analysis_manager);
            if (consumers.empty()) {
                return false;
            }
            const auto* target = tiles::TileTargetRegistry::instance().get(consumers.front()->schedule_type().value());
            if (!target) {
                return false;
            }
            const memory::AccessGroup* reference_group =
                tiles::localizable_tile(*consumers.front(), container_, analysis_manager);
            if (!reference_group || !tiles::is_constant_bounded(reference_group)) {
                return false;
            }
            const auto& shared_tile = reference_group->tile;
            // The copy is emitted at the top of loop_'s body, so its source window must
            // not depend on anything defined inside it (e.g. an inner loop's indvar).
            if (!is_tile_window_defined_at_body_entry(shared_tile, loop_, analysis_manager)) {
                return false;
            }
            auto count = tiles::tile_element_count(reference_group);
            auto budget = symbolic::integer(static_cast<int64_t>(max_tile_elements()));
            if (count.is_null() || !symbolic::is_true(symbolic::Le(count, budget))) {
                return false;
            }
            // Every block consumer must localize the same per-block tile; union their
            // memlets so rewrite_body repoints all of them to the shared buffer.
            // A ragged tile (e.g. a consumer bounded by `row*16 + lane < N`) is only
            // valid up to its max, so the copy keeps a guard against the largest max
            // over the consumers: every element some consumer reads is in bounds.
            group_memlets_.clear();
            data_flow::Subset staged_maxes;
            for (auto* consumer : consumers) {
                const memory::AccessGroup* consumer_group =
                    tiles::localizable_tile(*consumer, container_, analysis_manager);
                if (!consumer_group || !same_tile_shape(consumer_group->tile, shared_tile)) {
                    return false;
                }
                group_memlets_.insert(consumer_group->memlets.begin(), consumer_group->memlets.end());
                const auto& consumer_maxes = consumer_group->tile.upper_subset();
                if (staged_maxes.empty()) {
                    staged_maxes = consumer_maxes;
                    continue;
                }
                for (size_t dimension = 0; dimension < staged_maxes.size(); ++dimension) {
                    staged_maxes[dimension] = symbolic::max(staged_maxes[dimension], consumer_maxes[dimension]);
                }
            }
            // The guard is evaluated with the copy, so its bounds must be in scope there too.
            for (const auto& max : staged_maxes) {
                if (!is_defined_at_body_entry(max, loop_, analysis_manager)) {
                    return false;
                }
            }
            tile_info_.dimensions = shared_tile.extents_approx();
            tile_info_.bases = shared_tile.min_subset;
            tile_info_.maxes = staged_maxes;
            tile_info_.strides = std::vector<
                symbolic::Expression>(shared_tile.layout.strides().begin(), shared_tile.layout.strides().end());
            tile_info_.offset = shared_tile.layout.offset();
            plan_ = topo;
            storage_type_ = storage_.value_or(target->storage_type(tiles::Space::Shared));
            return resolve_element(analysis_manager);
        }
    }

    // Resolve the single localizable tile for the whole container.
    auto* group = tiles::localizable_tile(loop_, container_, analysis_manager);
    if (!group) {
        return false;
    }

    // Extents must be compile-time integer constants.
    if (!tiles::is_constant_bounded(group)) {
        return false;
    }

    // Physical capacity: the buffer must fit the target budget.
    auto count = tiles::tile_element_count(group);
    if (count.is_null()) {
        return false;
    }
    auto* enclosing = enclosing_tile_target(loop_);
    auto budget =
        symbolic::integer(static_cast<int64_t>(enclosing ? enclosing->max_tile_elements() : max_tile_elements()));
    if (!symbolic::is_true(symbolic::Le(count, budget))) {
        return false;
    }

    // Populate tile info + group memlets for apply().
    auto& t = group->tile;
    tile_info_.dimensions = t.extents_approx();
    tile_info_.bases = t.min_subset;
    tile_info_.maxes = t.max_subset;
    tile_info_.strides = std::vector<symbolic::Expression>(t.layout.strides().begin(), t.layout.strides().end());
    tile_info_.offset = t.layout.offset();
    group_memlets_.insert(group->memlets.begin(), group->memlets.end());
    if (!resolve_element(analysis_manager)) {
        return false;
    }

    // A block-shared library operand (MMA fragments) is staged once per block rather
    // than per wave slot: fewer, wider copy rows and one block-wide copy.
    if (!container_written_ && has_library_operand(group_memlets_)) {
        bool block_shared = false;
        for (const auto& a : tiles::TileAxis::enclosing(loop_, tile_info_.bases, tile_info_.offset)) {
            block_shared |= a.cooperative() && a.schedule().has_scratchpad() &&
                            a.schedule().level() == tiles::Level::Group;
        }
        auto folded = tile_info_;
        if (block_shared && fold_block_slots(loop_, folded)) {
            symbolic::Expression folded_count = symbolic::integer(1);
            for (const auto& e : folded.dimensions) {
                folded_count = symbolic::mul(folded_count, e);
            }
            if (symbolic::is_true(symbolic::Le(folded_count, budget))) {
                tile_info_ = std::move(folded);
            }
        }
    }

    // A library-node operand can only be localized if the node can repoint it at its
    // view of the packed buffer (checked against the slot-free dense placement).
    {
        tiles::PackedBuffer dense{{}, tile_info_.varying_sizes()};
        if (is_col_major_operand(tile_info_.strides)) {
            dense.placement = tiles::Placement::ColMajor;
        }
        auto& mla = analysis_manager.get<memory::LayoutAnalysis>();
        for (const auto* m : group_memlets_) {
            const auto* lib = dynamic_cast<const data_flow::LibraryNode*>(&m->dst());
            // CMath operands are scalar element accesses, rewritten like tasklet inputs.
            if (lib == nullptr || dynamic_cast<const math::cmath::CMathNode*>(lib)) {
                continue;
            }
            const auto& inputs = lib->inputs();
            auto it = std::find(inputs.begin(), inputs.end(), m->dst_conn());
            const auto* acc = mla.access(*m);
            if (it == inputs.end() || acc == nullptr) {
                return false;
            }
            auto view = operand_view(*acc, dense, {});
            if (!view || !lib->can_relocalize_operand(static_cast<int>(it - inputs.begin()), *view)) {
                return false;
            }
        }
    }

    // Derive the storage space from the enclosing parallel schedule.
    plan_ = tiles::LocalityPlan::
        analyze(loop_, tiles::TileAxis::enclosing(loop_, tile_info_.bases, tile_info_.offset), analysis_manager);
    auto space = plan_.required_space(container_written_);
    if (!space) {
        return false;
    }
    switch (*space) {
        case tiles::Space::Register:
            if (const auto* target = enclosing_tile_target(loop_)) {
                storage_type_ = target->storage_type(tiles::Space::Register);
            } else {
                storage_type_ = types::StorageType::CPU_Stack();
            }
            break;
        case tiles::Space::Shared: {
            // Cooperative shared-memory path (also handles a per-thread + cooperative
            // mix, e.g. shared-memory GEMM). v1 gate: all enclosing parallel dims are
            // GPU block-level, exactly one is the cooperative (copy) axis, the tile is
            // read-only, and the cooperative Map is the loop's immediate enclosing loop.
            if (container_written_) {
                return false;
            }
            if (plan_.enclosing_cooperative()) {
                // Enclosing-scope staging: the localized GPU map's body has a
                // block-scheduled consumer supplying the copy schedule; the buffer is
                // per-block shared, loaded once and reused by every sibling below.
                auto* coop = tiles::find_block_scheduled_descendant(loop_, analysis_manager);
                if (!coop) {
                    return false;
                }
                const auto* target = tiles::TileTargetRegistry::instance().get(coop->schedule_type().value());
                if (!target) {
                    return false;
                }
                storage_type_ = target->storage_type(tiles::Space::Shared);
                break;
            }
            // v2: the tile is cooperative across >=1 block axis and may be
            // per-thread across others (each per-thread axis owns a buffer slot,
            // handled by apply()). Grid dims are permitted too: they select the
            // block (fixed per block, folded into the tile bases), so a read tile
            // that is grid-cooperative simply replicates its shared copy per block.
            // At least one cooperative axis must resolve to an enclosing block-level
            // *_Offload Map to drive the cooperative copy. The old v1 constraints
            // (exactly one cooperative axis, and it being the immediate enclosing
            // map) rejected 2D-block GEMM shared tiles.
            for (const auto& d : plan_.axes()) {
                if (!d.schedule().has_scratchpad()) {
                    return false; // no host (global-only) dims in the mix
                }
                if (d.schedule().level() != tiles::Level::Group && d.schedule().level() != tiles::Level::Device) {
                    return false; // no warp dims
                }
            }
            auto coop_dims = plan_.cooperative_axes();
            if (coop_dims.empty()) {
                return false;
            }
            auto* coop_map = find_cooperative_offload_map(loop_, coop_dims);
            if (coop_map == nullptr) {
                return false;
            }
            const auto* target = tiles::TileTargetRegistry::instance().get(coop_map->schedule_type().value());
            if (!target) {
                return false;
            }
            storage_type_ = target->storage_type(tiles::Space::Shared);
            break;
        }
        case tiles::Space::Global:
            // Grid-cooperative tiles need global memory + grid-wide sync, which is
            // not yet implemented.
            return false;
    }
    if (storage_) {
        storage_type_ = *storage_;
    }
    return true;
}

void LocalStorage::apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    if (!can_be_applied(builder, analysis_manager)) {
        throw InvalidTransformationException("LocalStorage: unsupported tile or proposed reduction footprint");
    }
    apply_prepared(builder, analysis_manager);
}

void LocalStorage::apply_prepared(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto* parent = dyn_cast<structured_control_flow::Sequence*>(loop_.get_parent());
    if (!parent) {
        throw InvalidTransformationException("LocalStorage: parent of loop must be a Sequence");
    }
    // The copies go next to the loop, so what changed is the loop and the children of its parent added around it.
    std::unordered_set<const structured_control_flow::ControlFlowNode*> siblings;
    for (size_t i = 0; i < parent->size(); i++) {
        siblings.insert(&parent->at(i));
    }

    types::Scalar scalar_type(element_);
    types::Pointer pointer_type(scalar_type);

    local_name_ = builder.find_new_name("__daisy_local_storage_" + container_);

    // Per-thread buffer-slot prefix (mixed case): one slot dim per GPU per-thread
    // dim, sized by its block width. The within-block thread index is the map
    // indvar modulo the block width (offload maps run from 0, stride 1), which —
    // unlike a raw threadIdx symbol — is a real container the type system knows.
    std::vector<symbolic::Expression> slot_sizes;
    std::vector<symbolic::Expression> slot_indices;
    std::vector<symbolic::Expression> slot_indvars; // offload indvar per slot (flat-gather address)
    std::vector<symbolic::Expression> slot_inits;
    std::vector<symbolic::Expression> slot_strides;
    if (storage_type_.is_nv_shared()) {
        for (const auto& d : plan_.private_axes()) {
            // Only block-level per-thread dims own a buffer slot. A grid per-thread
            // dim selects the block (fixed for all its threads) and is already
            // folded into the tile bases, so it carries no slot.
            if (d.schedule().level() != tiles::Level::Group) {
                continue;
            }
            slot_sizes.push_back(d.schedule().parallel_size());
            // Within-block thread index = (indvar - init) / stride, then wrapped by
            // the block width. Tiled thread-tile offload maps are NOT normalized
            // (init = per-block base, stride = tile step), so a raw indvar % width
            // aliases distinct threads onto the same slot (e.g. stride 8, width 16
            // over a 128-wide block collapses 16 threads to 2 slots).
            symbolic::Expression tid = symbolic::div(symbolic::sub(d.indvar(), d.init()), d.stride());
            slot_indices.push_back(symbolic::mod(tid, d.schedule().parallel_size()));
            slot_indvars.push_back(d.indvar());
            slot_inits.push_back(d.init());
            slot_strides.push_back(d.stride());
        }
    }

    tiles::PackedBuffer buffer{slot_sizes, tile_info_.varying_sizes()};
    // Per-thread slots of a plain shared tile keep the natural order; their banks are
    // spread by the conflict policy below.
    const bool slotted_shared = storage_type_.is_nv_shared() && !slot_sizes.empty() &&
                                !has_library_operand(group_memlets_);
    if (lane_contiguous_ && storage_type_.is_nv_shared()) {
        // Fully flat, thread-linear staging for the CDNA async global->LDS DMA
        // (global_load_lds writes lane-contiguous from a wave-uniform base).
        buffer.placement = tiles::Placement::Flat;
    } else if (transpose_layout_ && storage_type_.is_nv_shared() && slot_sizes.empty()) {
        // Cooperative (no-slot) tile stored column-major, so consumers read it
        // transposed. A pure affine relabelling — no per-thread slot.
        buffer.placement = tiles::Placement::ColMajor;
    } else if (!slotted_shared && is_col_major_operand(tile_info_.strides)) {
        // Column-major operand: store the tile column-major so the node reads it
        // with the same orientation and only a tighter leading dimension.
        buffer.placement = tiles::Placement::ColMajor;
    }
    if (storage_type_.is_nv_shared() && buffer.placement != tiles::Placement::Flat) {
        choose_conflict_policy(analysis_manager, buffer, scalar_type.primitive_type());
    }
    // A dense tile without slots takes the padding its target asks for (see TileTarget::padding), told where the
    // loop's writes start in it: their indices at the first iteration of the loops around them.
    if (slot_sizes.empty() && !storage_type_.is_nv_shared() && buffer.placement == tiles::Placement::RowMajor &&
        buffer.conflict == tiles::ConflictPolicy::None) {
        const auto* target = enclosing_tile_target(loop_);
        std::vector<int64_t> extents;
        for (auto& size : buffer.tile_sizes) {
            if (auto extent = symbolic::constant(size)) {
                extents.push_back(*extent);
            }
        }
        if (target && extents.size() == buffer.tile_sizes.size()) {
            auto& layouts = analysis_manager.get<memory::LayoutAnalysis>();
            std::optional<std::vector<int64_t>> first_write;
            bool known = true;
            // Where the accesses start, read or written: several places are neighbors. A loop that reads any container
            // at several places is a neighborhood, whose operands all count as read at neighbors.
            std::set<std::vector<int64_t>> starts_at;
            std::map<std::string, std::set<std::string>> places;
            visitor::for_each_block(loop_.root(), [&](structured_control_flow::Block& block) {
                symbolic::ExpressionMapping starts;
                // The first iteration of the loop and of the loops inside it.
                for (auto* node : structured_control_flow::ControlFlowNode::parent_chain(block)) {
                    if (auto* inner = dynamic_cast<structured_control_flow::StructuredLoop*>(node)) {
                        starts[inner->indvar()] = inner->init();
                    }
                    if (node == &loop_) {
                        break;
                    }
                }
                for (auto& memlet : block.dataflow().edges()) {
                    auto* written = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
                    auto* read = dynamic_cast<const data_flow::AccessNode*>(&memlet.src());
                    if (read && !memlet.subset().empty()) {
                        std::string place;
                        for (auto& index : memlet.subset()) {
                            place += symbolic::expand(symbolic::subs(index, starts))->__str__() + ",";
                        }
                        places[read->data()].insert(place);
                    }
                    if (read && read->data() == container_ && group_memlets_.count(&memlet) != 0) {
                        if (auto* access = layouts.access(memlet);
                            access && access->min_subset.size() == tile_info_.dimensions.size()) {
                            std::vector<int64_t> at;
                            for (auto& index : tile_info_.local_index(access->min_subset)) {
                                if (auto value = symbolic::constant(symbolic::subs(index, starts))) {
                                    at.push_back(*value);
                                }
                            }
                            if (at.size() == extents.size()) {
                                starts_at.insert(at);
                            }
                        }
                    }
                    if (!written || written->data() != container_ || group_memlets_.count(&memlet) == 0) {
                        continue;
                    }
                    auto* access = layouts.access(memlet);
                    if (!access || access->min_subset.size() != tile_info_.dimensions.size()) {
                        known = false;
                        continue;
                    }
                    std::vector<int64_t> at;
                    for (auto& index : tile_info_.local_index(access->min_subset)) {
                        auto value = symbolic::constant(symbolic::subs(index, starts));
                        if (!value) {
                            known = false;
                            break;
                        }
                        at.push_back(*value);
                    }
                    if (at.size() != extents.size()) {
                        continue;
                    }
                    starts_at.insert(at);
                    if (!first_write) {
                        first_write = at;
                    }
                    for (size_t d = 0; d < at.size(); ++d) {
                        (*first_write)[d] = std::min((*first_write)[d], at[d]);
                    }
                }
            });
            std::vector<symbolic::Expression> origin;
            for (auto d : tile_info_.varying_dims()) {
                origin.push_back(tile_info_.bases.at(d));
            }
            bool neighborhood = std::ranges::any_of(places, [](auto& entry) {
                return entry.second.size() > 1;
            });
            auto padding = target->padding(
                storage_type_, extents, origin, known ? first_write : std::nullopt, starts_at.size() > 1 || neighborhood
            );
            if (padding.before.size() == extents.size() && padding.after.size() == extents.size()) {
                buffer.before = padding.before;
                buffer.after = padding.after;
            }
        }
    }
    // Multi-dimensional (nested-array) buffer: one array level per [slot ++ tile]
    // axis, so every access is a clean per-axis subset and clang recovers the
    // strides from each level's num_elements (instead of a single collapsed
    // linear index with div/mod that defeats load/store vectorization).
    auto buffer_type_ptr = make_nested_array(buffer.axes(), scalar_type, storage_type_);
    auto& buffer_type = *buffer_type_ptr;
    builder.add_container(local_name_, buffer_type);

    if (storage_type_.is_nv_shared()) {
        if (plan_.enclosing_cooperative()) {
            // Stage the row once at the top of the localized GPU map's body; the
            // (sibling) block consumers below read the shared buffer.
            auto* coop = tiles::find_block_scheduled_descendant(loop_, analysis_manager);
            auto impl = tiles::TileTargetRegistry::instance().implementation_type(coop->schedule_type().value());
            auto& body = loop_.root();
            auto copy = build_tiled_copy(
                analysis_manager,
                body,
                buffer,
                pointer_type,
                slot_sizes,
                slot_indices,
                slot_indvars,
                slot_inits,
                slot_strides
            );
            emit_copy_node(
                builder,
                body,
                body.at(0),
                /*after=*/false,
                copy,
                impl,
                pointer_type,
                tiles::CopyDirection::In,
                /*leading_barrier=*/false,
                /*trailing_barrier=*/true
            );
        } else {
            // Cooperative copy-in before the loop. A per-thread slot prefix re-stages
            // the tile each coverage iteration, so a leading barrier guards the
            // overwrite against the previous iteration's outstanding reads.
            auto* coop_map = find_cooperative_offload_map(loop_, plan_.cooperative_axes());
            auto impl = tiles::TileTargetRegistry::instance().implementation_type(coop_map->schedule_type().value());
            auto copy = build_tiled_copy(
                analysis_manager,
                *parent,
                buffer,
                pointer_type,
                slot_sizes,
                slot_indices,
                slot_indvars,
                slot_inits,
                slot_strides
            );
            const bool needs_leading = !slot_indices.empty() || restaged_per_iteration(loop_, coop_map);
            if (auto* group_end = staging_group_trailing_barrier(*parent, loop_, needs_leading)) {
                // Join the preceding staging group: its barriers already fence this copy,
                // so all its loads can be in flight together.
                emit_copy_node(
                    builder,
                    *parent,
                    *group_end,
                    /*after=*/false,
                    copy,
                    impl,
                    pointer_type,
                    tiles::CopyDirection::In,
                    /*leading_barrier=*/false,
                    /*trailing_barrier=*/false
                );
            } else {
                emit_copy_node(
                    builder,
                    *parent,
                    loop_,
                    /*after=*/false,
                    copy,
                    impl,
                    pointer_type,
                    tiles::CopyDirection::In,
                    /*leading_barrier=*/needs_leading,
                    /*trailing_barrier=*/true
                );
            }
        }
    } else {
        if (needs_copy_in()) {
            emit_private_copy(builder, analysis_manager, *parent, buffer, buffer_type, pointer_type, /*writeback=*/false);
        }
        if (needs_copy_out()) {
            emit_private_copy(builder, analysis_manager, *parent, buffer, buffer_type, pointer_type, /*writeback=*/true);
        }
    }

    rewrite_body(builder, analysis_manager, buffer, buffer_type, slot_indices);

    // Privatized reduction accumulator: point each owning (non-cooperative) Reduce
    // at the local buffer so its denormalized descriptor matches the rewritten
    // dataflow. The copy-in seeds it from the original and the copy-out stores back.
    for (auto* reduce : reduce_retargets_) {
        reduce->replace_reduction_container(container_, local_name_);
    }

    // Grid-parallel reductions: the atomic copy-out now performs the cross-block
    // merge, so demote each owning Reduce to a plain Map (the reduce dispatcher no
    // longer handles this accumulator).
    for (auto* reduce : grid_reduce_owners_) {
        if (auto* parent = dynamic_cast<structured_control_flow::Sequence*>(reduce->get_parent())) {
            builder.convert_reduce_to_map(*parent, *reduce);
        }
    }

    // Reductions retargeted or converted elsewhere change more than the loop and its new siblings.
    if (!reduce_retargets_.empty() || !grid_reduce_owners_.empty() || loop_.get_parent() != parent) {
        analysis_manager.invalidate_all();
        return;
    }
    analysis_manager.invalidate_all(loop_);
    for (size_t i = 0; i < parent->size(); i++) {
        if (!siblings.contains(&parent->at(i))) {
            analysis_manager.invalidate_all(parent->at(i));
        }
    }
}

symbolic::Condition LocalStorage::boundary_guard(
    const data_flow::Subset& tile_indices, const symbolic::SymbolSet& params, const symbolic::Assumptions& assums
) const {
    // Compare each delinearized global index (base[d] + tile_index) against the
    // tile's max valid index maxes[d]. tile_indices are per varying dim, aligned
    // with varying_dims(); degenerate (extent-1) dims sit at their base <= max.
    // A conjunct provably always true under the assumptions (a fully-covering
    // tile: `base + idx <= max` holds for every idx) is dropped — sound, and it
    // lets an interior copy vectorize instead of sitting under a predicate.
    symbolic::Condition guard = SymEngine::boolTrue;
    auto vdims = tile_info_.varying_dims();
    auto vsizes = tile_info_.varying_sizes();
    for (size_t v = 0; v < vdims.size() && v < tile_indices.size(); ++v) {
        size_t d = vdims[v];
        if (d >= tile_info_.maxes.size() || tile_info_.maxes[d].is_null()) {
            continue;
        }
        auto global_d = symbolic::add(tile_info_.bases[d], tile_indices[v]);
        // Discharge against the worst-case (fully-covering) coordinate `size-1`
        // rather than the actual index expression: the copy sweeps [0, size-1] and
        // maxes[d] is index-independent, so `base + (size-1) <= max` implies
        // `base + idx <= max` for every idx. This is robust when tile_indices[v] is
        // a non-symbol idiv/imod of a flat coverage indvar (build_copy_discharge
        // only pins plain symbols, so such coordinates are otherwise unbounded and
        // the interior guard never discharges).
        symbolic::Expression probe = global_d;
        if (v < vsizes.size() && !vsizes[v].is_null()) {
            probe = symbolic::add(tile_info_.bases[d], symbolic::sub(vsizes[v], symbolic::integer(1)));
        }
        if (!assums.empty() && symbolic::is_le(probe, tile_info_.maxes[d], params, assums, /*tight=*/true)) {
            continue;
        }
        guard = symbolic::And(guard, symbolic::Le(global_d, tile_info_.maxes[d]));
    }
    return guard;
}

void LocalStorage::emit_private_copy(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Sequence& parent,
    const tiles::PackedBuffer& buffer,
    const types::IType& buffer_type,
    const types::IType& pointer_type,
    bool writeback
) {
    if (!atomic_merge_) {
        // Plain copy: the unified dense whole-block TileCopyNode (its reference
        // dispatcher emits a vectorizable per-mode loop). Copy-in stages before the
        // loop, copy-out writes back after it; no barriers on the private path.
        restricting_ = writeback && write_back_.has_value();
        auto copy = build_tiled_copy(analysis_manager, parent, buffer, pointer_type, {}, {}, {}, {}, {});
        restricting_ = false;
        emit_copy_node(
            builder,
            parent,
            loop_,
            /*after=*/writeback,
            copy,
            data_flow::ImplementationType_NONE,
            pointer_type,
            writeback ? tiles::CopyDirection::Out : tiles::CopyDirection::In,
            /*leading_barrier=*/false,
            /*trailing_barrier=*/false
        );
        return;
    }

    // Atomic-merge path: a per-element gather with atomic accumulation (or a
    // zero-init) that the tile copy node does not yet express, so build it directly.
    auto varying_dims = tile_info_.varying_dims();
    auto varying_dim_sizes = tile_info_.varying_sizes();
    int index = parent.index(loop_) + (writeback ? 1 : 0);
    auto& scope = writeback ? builder.add_sequence_after(parent, loop_, loop_.debug_info())
                            : builder.add_sequence_before(parent, loop_, loop_.debug_info());

    // Element-predicate the global access: the over-approximated tile may address
    // out-of-bounds global memory on ragged blocks. Skip those elements (their buffer
    // slots are never consumed). Provably in-bounds conjuncts (a fully-covering tile)
    // are dropped so the interior copy vectorizes.
    std::vector<symbolic::Expression> incl_uppers;
    for (const auto& s : varying_dim_sizes) {
        incl_uppers
            .push_back(s.is_null() ? symbolic::Expression(SymEngine::null) : symbolic::sub(s, symbolic::integer(1)));
    }
    auto params = analysis_manager.get<analysis::AssumptionsAnalysis>().parameters();
    auto guard_of = [&](const std::vector<symbolic::Expression>& idx) {
        auto discharge = build_copy_discharge_assumptions(analysis_manager, parent, idx, incl_uppers);
        return boundary_guard(idx, params, discharge);
    };

    structured_control_flow::Sequence* current = &scope;
    std::vector<symbolic::Expression> indvars;
    for (size_t i = 0; i < varying_dims.size(); i++) {
        auto name = builder.find_new_name(
            "__daisy_ls_" + std::string(writeback ? "wb" : "ci") + "_" + container_ + "_d" +
            std::to_string(varying_dims[i])
        );
        // Int32: this copy index sweeps [0, tile_dim), a compile-time-constant tile
        // extent (can_be_applied enforces is_constant_bounded + max_tile_elements),
        // so it always fits int32. In the global address it is added to a 64-bit
        // base, so C promotion keeps that arithmetic 64-bit safe for any N.
        builder.add_container(name, types::Scalar(types::PrimitiveType::Int32));
        auto indvar = symbolic::symbol(name);
        indvars.push_back(indvar);
        auto& map = builder.add_map(
            *current,
            indvar,
            symbolic::Lt(indvar, varying_dim_sizes[i]),
            symbolic::integer(0),
            symbolic::add(indvar, symbolic::integer(1)),
            structured_control_flow::ScheduleType_Sequential::create(),
            loop_.debug_info()
        );
        current = &map.root();
    }

    data_flow::Subset original_subset = tile_info_.original_subset(indvars);
    data_flow::Subset buffer_subset = buffer.subset({}, indvars);
    auto guard = guard_of(indvars);
    structured_control_flow::Sequence* body = current;
    if (!symbolic::is_true(guard)) {
        auto& if_else = builder.add_if_else(*current, loop_.debug_info());
        body = &builder.add_case(if_else, guard, loop_.debug_info());
    }

    // Scalar element type of the accumulator (the container pointer's pointee).
    const types::IType* scalar_type = &buffer_type;
    if (auto* p = dynamic_cast<const types::Pointer*>(&pointer_type)) {
        if (p->has_pointee_type()) {
            scalar_type = &p->pointee_type();
        }
    }

    if (writeback) {
        // Atomically merge this block's partial into the global accumulator. Both
        // edges into the atomic node carry no subset: stage the tile element into a
        // scalar, and pre-offset the global slot via a reference memlet.
        const std::string sched_val = grid_reduce_owners_.front()->schedule_type().value();
        const data_flow::AtomicScalarOpImpl* impl;
        if (sched_val == "CUDA_Offload") {
            impl = data_flow::AtomicScalarOpCudaImpl::instance();
        } else if (sched_val == "ROCM_Offload") {
            impl = data_flow::AtomicScalarOpRocmImpl::instance();
        } else {
            impl = data_flow::AtomicScalarOpCPUImpl::instance();
        }

        if (!impl->supports(scalar_type->primitive_type(), data_flow::AtomicOpType::Add)) {
            throw InvalidTransformationException(
                "LocalStorage: atomic merge of type " +
                std::string(types::primitive_type_to_string(scalar_type->primitive_type())) +
                " not supported on impl " + std::string(impl->type_name())
            );
        }

        auto val_name = builder.find_new_name("__daisy_atom_val_" + container_);
        builder.add_container(val_name, *scalar_type);
        auto& b1 = builder.add_block(*body);
        auto& tile_src = builder.add_access(b1, local_name_);
        auto& val_w = builder.add_access(b1, val_name);
        auto& stage = builder.add_tasklet(b1, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(b1, tile_src, stage, "_in", buffer_subset, buffer_type);
        builder.add_computational_memlet(b1, stage, "_out", val_w, {}, *scalar_type);

        auto ptr_name = builder.find_new_name("__daisy_atom_ptr_" + container_);
        builder.add_container(ptr_name, pointer_type);
        auto& b2 = builder.add_block(*body);
        auto& acc_src = builder.add_access(b2, container_);
        auto& dref_w = builder.add_access(b2, ptr_name);
        builder.add_reference_memlet(b2, acc_src, dref_w, original_subset, pointer_type);

        auto& b3 = builder.add_block(*body);
        auto& dref_r = builder.add_access(b3, ptr_name);
        auto& val_r = builder.add_access(b3, val_name);
        auto& node = builder.add_library_node<data_flow::AtomicScalarOpNode>(
            b3, loop_.debug_info(), scalar_type->primitive_type(), data_flow::AtomicOpType::Add, impl
        );
        builder.add_computational_memlet(b3, dref_r, node, "_dst", {}, pointer_type);
        builder.add_computational_memlet(b3, val_r, node, "_src", {}, *scalar_type);
    } else {
        // Zero-init the per-block partial (it accumulates only this block's k-slice).
        auto& block = builder.add_block(*body);
        auto& zero = builder.add_constant(block, "0", *scalar_type);
        auto& dst = builder.add_access(block, local_name_);
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, zero, tasklet, "_in", {}, *scalar_type);
        builder.add_computational_memlet(block, tasklet, "_out", dst, buffer_subset, buffer_type);
    }

    builder.move_children(scope, parent, index + 1);
    builder.remove_child(parent, index);
}

tiles::TileGuard LocalStorage::tile_boundary_guard(
    analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Sequence& guard_scope,
    const std::vector<symbolic::Expression>& vsizes
) {
    // One boundary dim per varying tile axis: `base + tile_coord <= max`. The
    // discharge (against the scope assumptions) drops dims whose worst-case
    // coordinate `base + size - 1` is provably in bounds, so a fully-covering tile
    // carries no guard. A later pass can re-discharge more dims via normalize_guard.
    tiles::TileGuard guard;
    guard.tile_sizes = vsizes;
    auto vdims = tile_info_.varying_dims();
    for (size_t v = 0; v < vdims.size() && v < vsizes.size(); ++v) {
        size_t d = vdims[v];
        if (d >= tile_info_.maxes.size() || tile_info_.maxes[d].is_null()) {
            continue;
        }
        guard.dims.push_back({v, tile_info_.bases[d], tile_info_.maxes[d]});
    }
    auto params = analysis_manager.get<analysis::AssumptionsAnalysis>().parameters();
    auto assums = build_copy_discharge_assumptions(analysis_manager, guard_scope, {}, {});
    guard.discharge(params, assums);
    return guard;
}

LocalStorage::BuiltCopy LocalStorage::build_tiled_copy(
    analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Sequence& guard_scope,
    const tiles::PackedBuffer& buffer,
    const types::IType& pointer_type,
    const std::vector<symbolic::Expression>& slot_sizes,
    const std::vector<symbolic::Expression>& slot_indices,
    const std::vector<symbolic::Expression>& slot_indvars,
    const std::vector<symbolic::Expression>& slot_inits,
    const std::vector<symbolic::Expression>& slot_strides
) {
    BuiltCopy out;
    auto& plan = out.plan;
    auto vsizes = tile_info_.varying_sizes();
    plan.atom = tiles::CopyAtom::ScalarSync;

    if (buffer.placement == tiles::Placement::Flat) {
        // Lane-contiguous flat staging (CDNA async global->LDS). Fold the slot
        // indvars (threadIdx) out of the source offset into leading affine dims, so
        // the whole block sweeps [slot ++ tile] thread-linearly into a flat buffer;
        // the node references no per-thread symbol and codegen emits an unguarded
        // full-block sweep. coop_axes empty => whole block; guard subsumed by the
        // flat bound.
        auto src_tile = tile_info_.source_layout();
        symbolic::ExpressionMapping to_init;
        for (size_t s = 0; s < slot_indvars.size(); ++s) {
            to_init[slot_indvars.at(s)] = slot_inits.at(s);
        }
        auto offset_folded = symbolic::subs(src_tile.offset(), to_init);
        std::vector<symbolic::Expression> slot_folded_strides;
        for (size_t s = 0; s < slot_indvars.size(); ++s) {
            symbolic::ExpressionMapping advance = to_init;
            advance[slot_indvars.at(s)] = symbolic::add(slot_inits.at(s), slot_strides.at(s));
            slot_folded_strides.push_back(symbolic::sub(symbolic::subs(src_tile.offset(), advance), offset_folded));
        }
        symbolic::MultiExpression src_shape = slot_sizes;
        src_shape.insert(src_shape.end(), vsizes.begin(), vsizes.end());
        symbolic::MultiExpression src_stride = slot_folded_strides;
        src_stride.insert(src_stride.end(), src_tile.strides().begin(), src_tile.strides().end());
        symbolic::MultiExpression dst_stride(src_shape.size());
        symbolic::Expression run = symbolic::integer(1);
        for (int d = static_cast<int>(src_shape.size()) - 1; d >= 0; --d) {
            dst_stride[d] = run;
            run = symbolic::mul(run, src_shape[d]);
        }
        plan.src = tiles::Layout(src_shape, src_stride, offset_folded);
        plan.dst = tiles::Layout(src_shape, dst_stride, symbolic::integer(0));
        // Whole-block flat sweep bounded by the flat size — no per-element guard.
        out.guard = {};
    } else if (!slot_indices.empty()) {
        // Per-thread-slot (padded or swizzled slots): each thread stages its own slot (source
        // uses its own thread index; the slot prefix folds into the buffer offset)
        // while the cooperating Group spatial axes split the tile. Referencing the
        // slot index but not the coop index lets codegen guard by `i < N` only, so
        // every coop thread participates even when the coop axis is ragged. A Swizzle
        // buffer XORs the (slot ++ tile) offset, composed on plan.dst via dst_swizzle.
        plan.src = tile_info_.source_layout();
        auto full_dst = buffer.layout().layout;
        std::vector<symbolic::Expression> prefix_coords = slot_indices;
        for (size_t d = 0; d < vsizes.size(); ++d) {
            prefix_coords.push_back(symbolic::integer(0));
        }
        auto slot_prefix = full_dst.resolve_element(prefix_coords, /*require_to_element=*/false);
        std::vector<symbolic::Expression>
            tile_strides(full_dst.strides().begin() + slot_indices.size(), full_dst.strides().end());
        plan.dst = tiles::Layout(vsizes, tile_strides, slot_prefix);
        plan.dst_swizzle = buffer.layout().swizzle;
        for (const auto& d : plan_.cooperative_axes()) {
            if (d.schedule().level() == tiles::Level::Group) {
                out.coop_axes.push_back(static_cast<int>(d.schedule().spatial_axis()));
            }
        }
        std::sort(out.coop_axes.begin(), out.coop_axes.end());
        // A wave-granular slot axis selects the slot per wave, so its lanes share the copy.
        for (const auto& d : plan_.private_axes()) {
            if (d.schedule().level() == tiles::Level::Group) {
                out.coop_lanes = std::max<size_t>(out.coop_lanes, d.schedule().lanes()->as_int());
            }
        }
        out.guard = tile_boundary_guard(analysis_manager, guard_scope, vsizes);
    } else {
        // Dense whole-block (no slots): the buffer's affine layout is the physical tile
        // placement (row- or column-major, rows possibly padded); every block
        // thread strides the flat tile.
        plan.src = tile_info_.source_layout();
        plan.dst = buffer.layout().layout;
        plan.dst_swizzle = buffer.layout().swizzle;
        out.guard = tile_boundary_guard(analysis_manager, guard_scope, vsizes);
        if (restricting_) {
            // Only the write-back region: the tile's axis over its dimension starts at the region's first index,
            // spans its extent, and is guarded by its end.
            auto vdims = tile_info_.varying_dims();
            auto axis = std::find(vdims.begin(), vdims.end(), write_back_->dimension) - vdims.begin();
            if (static_cast<size_t>(axis) < vdims.size()) {
                auto shift = symbolic::sub(write_back_->low, tile_info_.bases.at(write_back_->dimension));
                auto narrowed = [&](const tiles::Layout& layout) {
                    auto shape = layout.shape();
                    shape.at(axis) = write_back_->extent;
                    return tiles::Layout(
                        shape,
                        layout.strides(),
                        symbolic::add(layout.offset(), symbolic::mul(layout.strides().at(axis), shift))
                    );
                };
                plan.src = narrowed(plan.src);
                plan.dst = narrowed(plan.dst);
                out.guard.tile_sizes.at(axis) = write_back_->extent;
                std::erase_if(out.guard.dims, [&](auto& dim) {
                    return dim.axis == static_cast<size_t>(axis);
                });
                out.guard.dims.push_back(
                    {static_cast<size_t>(axis), write_back_->low, symbolic::sub(write_back_->high, symbolic::one())}
                );
            }
        }
    }
    // The flat DMA placement fixes lane order to the buffer, so only the other placements reorder.
    if (buffer.placement != tiles::Placement::Flat) {
        tiles::coalesce_sweep_order(plan, out.guard);
    }

    // Symbolic cooperating thread count over the dispatcher's coop axes (empty =
    // whole block, which also includes the per-thread-slot threads): the schedule's
    // parallel_size product. It folds to a constant so the copy loop gets a constant
    // trip count the backend can unroll; a non-constant (0) parallel_size leaves it
    // null (runtime loop).
    {
        symbolic::Expression threads = symbolic::integer(static_cast<int64_t>(out.coop_lanes));
        bool known = true;
        auto mul_axis = [&](const tiles::TileAxis& d) {
            if (d.schedule().level() != tiles::Level::Group) {
                return;
            }
            auto ps = d.schedule().parallel_size();
            if (symbolic::eq(ps, symbolic::integer(0))) {
                known = false;
            } else {
                threads = symbolic::mul(threads, symbolic::mul(ps, d.schedule().lanes()));
            }
        };
        for (const auto& d : plan_.cooperative_axes()) {
            mul_axis(d);
        }
        if (out.coop_axes.empty() && out.coop_lanes == 1) {
            for (const auto& d : plan_.private_axes()) {
                mul_axis(d);
            }
        }
        // Only a genuine cooperative count (>1 thread) drives the unrollable loop. A
        // product of 1 means no cooperating axis resolved here (e.g. a whole-block
        // copy whose block size is a kernel-global property, not a tile axis) — leave
        // it null so codegen keeps the correct runtime thread-strided loop rather than
        // a degenerate 1-thread sweep.
        if (known && !symbolic::eq(threads, symbolic::integer(1))) {
            out.coop_threads = threads;
        }
    }

    return out;
}

void LocalStorage::emit_copy_node(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Sequence& scope,
    structured_control_flow::ControlFlowNode& anchor,
    bool after,
    const BuiltCopy& copy,
    const data_flow::ImplementationType& impl,
    const types::IType& pointer_type,
    tiles::CopyDirection direction,
    bool leading_barrier,
    bool trailing_barrier
) {
    // Insert each new block adjacent to the anchor; consecutive before-inserts stack
    // in call order (each lands just before the anchor, pushing prior ones up).
    auto add_block = [&]() -> structured_control_flow::Block& {
        return after ? builder.add_block_after(scope, anchor, loop_.debug_info())
                     : builder.add_block_before(scope, anchor, loop_.debug_info());
    };

    if (leading_barrier) {
        builder.add_library_node<data_flow::BarrierLocalNode>(add_block(), DebugInfo());
    }

    const bool copy_in = direction == tiles::CopyDirection::In;
    auto& copy_block = add_block();
    // _dst is the write target (In: buffer, Out: global, or the write-back region's target); _src the read source.
    auto global = !copy_in && write_back_ ? write_back_->target : container_;
    auto& dst_acc = builder.add_access(copy_block, copy_in ? local_name_ : global);
    auto& src_acc = builder.add_access(copy_block, copy_in ? container_ : local_name_);
    const size_t bytes = types::bit_width(pointer_type.primitive_type()) / 8;
    auto& node = builder.add_library_node<tiles::TileCopyNode>(
        copy_block,
        loop_.debug_info(),
        impl,
        copy.plan,
        direction,
        bytes,
        copy.guard,
        copy.coop_axes,
        copy.coop_threads,
        copy.coop_lanes
    );
    builder.add_computational_memlet(copy_block, dst_acc, node, "_dst", {}, pointer_type);
    builder.add_computational_memlet(copy_block, src_acc, node, "_src", {}, pointer_type);

    if (trailing_barrier) {
        builder.add_library_node<data_flow::BarrierLocalNode>(add_block(), DebugInfo());
    }
}

void LocalStorage::rewrite_body(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    const tiles::PackedBuffer& buffer,
    const types::IType& buffer_type,
    const std::vector<symbolic::Expression>& slot_indices
) {
    // v1 guarantees single-group full coverage, so every group memlet is rewritten
    // and its access node renamed (no split-node handling needed).
    auto& mla = analysis_manager.get<memory::LayoutAnalysis>();
    visitor::for_each_block(loop_.root(), [&](structured_control_flow::Block& block) {
        auto& dfg = block.dataflow();
        std::vector<data_flow::AccessNode*> access_nodes;
        for (auto* access_node : dfg.data_nodes()) {
            if (access_node->data() == container_) {
                access_nodes.push_back(access_node);
            }
        }
        for (auto* access : access_nodes) {
            bool rewrote = false;
            auto rewrite_edge = [&](data_flow::Memlet& memlet) {
                if (group_memlets_.count(&memlet) == 0) {
                    return;
                }
                // The scalar this access reads or writes: the buffer element, or a same-width view of it.
                auto* viewed =
                    dynamic_cast<const types::Scalar*>(&types::peel_to_innermost_element(memlet.base_type()));
                auto element = viewed ? viewed->primitive_type() : buffer_type.primitive_type();
                // A library-node operand is a bare base pointer addressed via the
                // node's own layout, not a per-element subset. Repoint it at the
                // local buffer and hand the node its view of that buffer.
                auto* lib = dynamic_cast<data_flow::LibraryNode*>(&memlet.dst());
                if (lib != nullptr && dynamic_cast<math::cmath::CMathNode*>(lib) == nullptr) {
                    const auto& inputs = lib->inputs();
                    auto it = std::find(inputs.begin(), inputs.end(), memlet.dst_conn());
                    const auto* acc = mla.access(memlet);
                    if (it == inputs.end() || acc == nullptr) {
                        return;
                    }
                    auto view = operand_view(*acc, buffer, slot_indices);
                    if (!view || !lib->relocalize_operand(static_cast<int>(it - inputs.begin()), *view)) {
                        return;
                    }
                    types::Pointer pointer_type(types::Scalar{element});
                    memlet.set_subset({});
                    memlet.set_base_type(pointer_type);
                    rewrote = true;
                    return;
                }
                auto* acc = mla.access(memlet);
                if (!acc || acc->min_subset.size() != tile_info_.dimensions.size()) {
                    return;
                }
                memlet.set_subset(buffer.subset(slot_indices, tile_info_.local_index(acc->min_subset)));
                if (element == buffer_type.primitive_type()) {
                    memlet.set_base_type(buffer_type);
                } else {
                    memlet.set_base_type(*make_nested_array(buffer.axes(), types::Scalar(element), storage_type_));
                }
                rewrote = true;
            };
            for (auto& memlet : dfg.out_edges(*access)) {
                rewrite_edge(memlet);
            }
            for (auto& memlet : dfg.in_edges(*access)) {
                rewrite_edge(memlet);
            }
            if (rewrote) {
                access->data(local_name_);
            }
        }
    });
}

void LocalStorage::choose_conflict_policy(
    analysis::AnalysisManager& analysis_manager, tiles::PackedBuffer& buffer, types::PrimitiveType element_type
) {
    auto* coop_map = find_cooperative_offload_map(loop_, plan_.cooperative_axes());
    const tiles::TileTarget* target = coop_map
                                          ? tiles::TileTargetRegistry::instance().get(coop_map->schedule_type().value())
                                          : enclosing_tile_target(loop_);
    if (target == nullptr) {
        if (auto* coop = tiles::find_block_scheduled_descendant(loop_, analysis_manager)) {
            target = tiles::TileTargetRegistry::instance().get(coop->schedule_type().value());
        }
    }
    const auto banks = target ? target->bank_model(tiles::Space::Shared) : std::nullopt;
    if (!banks) {
        return;
    }

    const auto total = buffer.tile_total_size();
    const bool constant_block = SymEngine::is_a<SymEngine::Integer>(*total);
    if (!buffer.slot_sizes.empty() && !has_library_operand(group_memlets_)) {
        // Each thread owns a slot: a warp's per-slot accesses go to distinct banks via a
        // swizzled (opt-in, power-of-two block) or a padded slot stride.
        const long n = constant_block ? SymEngine::rcp_static_cast<const SymEngine::Integer>(total)->as_int() : 0;
        if (swizzle_layout_ && n > 0 && (n & (n - 1)) == 0) {
            buffer.conflict = tiles::ConflictPolicy::Swizzle;
            return;
        }
        buffer.conflict = tiles::ConflictPolicy::PadSlot;
        if (!constant_block) {
            return;
        }
        // The slot stride follows the cooperative copy's per-warp span along its own axis
        // (A tiles are coop over X, B over Y, so a single odd stride would leave one conflicted).
        size_t coop_span = 0;
        if (coop_map != nullptr) {
            auto block_width = [&](unsigned axis) -> size_t {
                for (const auto& d : plan_.axes()) {
                    if (d.schedule().level() == tiles::Level::Group && d.schedule().spatial_axis() == axis &&
                        SymEngine::is_a<SymEngine::Integer>(*d.schedule().parallel_size())) {
                        return static_cast<
                            size_t>(d.schedule().parallel_size()->as_int() * d.schedule().lanes()->as_int());
                    }
                }
                return 1;
            };
            const size_t warp = target->lane_width();
            // Per-warp thread counts, x fastest in the flat thread index.
            const size_t x_per = std::min(block_width(0), warp);
            const size_t rem_y = std::max<size_t>(1, warp / std::max<size_t>(1, x_per));
            const size_t y_per = std::min(block_width(1), rem_y);
            const size_t rem_z = std::max<size_t>(1, rem_y / std::max<size_t>(1, y_per));
            const size_t z_per = std::min(block_width(2), rem_z);
            auto coop_schedule = tiles::AxisSchedule::classify(coop_map->schedule_type());
            const unsigned axis = coop_schedule ? coop_schedule->spatial_axis() : 0;
            coop_span = axis == 0 ? x_per : axis == 1 ? y_per : z_per;
        }
        buffer.pad = tiles::slot_pad(*banks, static_cast<size_t>(n), coop_span);
        return;
    }

    // Library operands read with a declared per-lane pattern: pad rows so those reads spread
    // over the banks.
    const size_t elem_bytes = types::bit_width(element_type) / 8;
    if (elem_bytes == 0) {
        return;
    }
    auto& mla = analysis_manager.get<memory::LayoutAnalysis>();
    std::vector<std::pair<const memory::Access*, data_flow::SubgroupAccess>> reads;
    for (const auto* m : group_memlets_) {
        const auto* lib = dynamic_cast<const data_flow::LibraryNode*>(&m->dst());
        if (lib == nullptr) {
            continue;
        }
        const auto& inputs = lib->inputs();
        auto it = std::find(inputs.begin(), inputs.end(), m->dst_conn());
        const auto* acc = mla.access(*m);
        if (it == inputs.end() || acc == nullptr) {
            continue;
        }
        if (auto access = lib->operand_access(static_cast<int>(it - inputs.begin()), target->lane_width())) {
            reads.emplace_back(acc, std::move(*access));
        }
    }
    if (reads.empty()) {
        return;
    }
    const std::vector<symbolic::Expression> slot_origin(buffer.slot_sizes.size(), symbolic::zero());
    auto cost = [&](const tiles::PackedBuffer& candidate) -> std::optional<size_t> {
        size_t cycles = 0;
        for (const auto& [acc, access] : reads) {
            auto view = operand_view(*acc, candidate, slot_origin);
            if (!view) {
                return std::nullopt;
            }
            std::vector<int64_t> strides;
            for (const auto& s : view->strides()) {
                if (!SymEngine::is_a<SymEngine::Integer>(*s)) {
                    return std::nullopt;
                }
                strides.push_back(SymEngine::rcp_static_cast<const SymEngine::Integer>(s)->as_int());
            }
            cycles += tiles::access_cycles(*banks, elem_bytes, strides, access);
        }
        return cycles;
    };
    // Rows stay aligned to the widest copy vector when that costs no extra cycles.
    buffer.pad = tiles::row_pad(*banks, elem_bytes, buffer, /*align_bytes=*/16, cost);
    buffer.conflict = buffer.pad > 0 ? tiles::ConflictPolicy::PadRow : tiles::ConflictPolicy::None;
}

std::optional<math::tensor::TensorLayout> LocalStorage::operand_view(
    const memory::Access& access,
    const tiles::PackedBuffer& buffer,
    const std::vector<symbolic::Expression>& slot_indices
) const {
    const size_t dims = tile_info_.dimensions.size();
    const auto& op = access.layout;
    if (access.min_subset.size() != dims || op.shape().size() != dims) {
        return std::nullopt;
    }
    // The operand must address the container with the tile's own delinearization.
    if (!symbolic::eq(op.offset(), tile_info_.offset)) {
        return std::nullopt;
    }
    for (size_t d = 0; d < dims; ++d) {
        if (!symbolic::eq(op.strides()[d], tile_info_.strides[d])) {
            return std::nullopt;
        }
    }
    auto composed = buffer.layout();
    if (!composed.is_plain()) {
        return std::nullopt; // an XOR swizzle is not expressible as an affine operand layout
    }
    const auto& buf = composed.layout;

    std::vector<symbolic::Expression> coords = slot_indices;
    auto local = tile_info_.local_index(access.min_subset);
    coords.insert(coords.end(), local.begin(), local.end());
    auto offset = symbolic::expand(buf.resolve_element(coords, /*require_to_element=*/false));

    // Varying dims take the buffer's tile strides; an extent-1 dim gets the dense stride
    // it would have as a size-1 dim, so 2D operands keep their row/column-major shape.
    auto vdims = tile_info_.varying_dims();
    symbolic::MultiExpression strides(dims);
    symbolic::Expression running = symbolic::one();
    for (int d = static_cast<int>(dims) - 1; d >= 0; --d) {
        auto v = std::find(vdims.begin(), vdims.end(), static_cast<size_t>(d));
        if (v == vdims.end()) {
            if (!symbolic::eq(op.shape()[d], symbolic::one())) {
                return std::nullopt;
            }
            strides[d] = running;
            continue;
        }
        strides[d] = buf.strides()[slot_indices.size() + (v - vdims.begin())];
        running = symbolic::mul(strides[d], tile_info_.dimensions[d]);
    }
    return math::tensor::TensorLayout(op.shape(), strides, offset);
}


void LocalStorage::to_json(nlohmann::json& j) const {
    j["transformation_type"] = this->name();
    j["parameters"] = nlohmann::json::object();

    serializer::JSONSerializer serializer_full;
    j["parameters"]["storage_type"] = nlohmann::json::object();
    serializer_full.storage_type_to_json(j["parameters"]["storage_type"], storage_type_);
    j["parameters"]["swizzle_layout"] = swizzle_layout_;
    j["parameters"]["lane_contiguous"] = lane_contiguous_;
    j["parameters"]["transpose_layout"] = transpose_layout_;
    if (storage_) {
        j["parameters"]["storage"] = nlohmann::json::object();
        serializer_full.storage_type_to_json(j["parameters"]["storage"], *storage_);
    }

    serializer::JSONSerializer ser_flat(false);
    j["subgraph"] = nlohmann::json::object();
    j["subgraph"]["0"] = nlohmann::json::object();
    ser_flat.serialize_node(j["subgraph"]["0"], loop_);

    j["subgraph"]["1"] = nlohmann::json::object();
    j["subgraph"]["1"]["element_id"] = access_node_.element_id();
    j["subgraph"]["1"]["type"] = "access_node";

    // Serialize the memlet the access node is attached to (if any), so the
    // data-movement context (subset, base type, endpoints) travels with the
    // recipe. Selection is deterministic (outgoing edge first, then incoming),
    // keeping the from_json/to_json round-trip a stable fixed point.
    const auto& dfg = access_node_.get_parent();
    const data_flow::Memlet* attached_memlet = nullptr;
    for (auto& memlet : dfg.out_edges(access_node_)) {
        attached_memlet = &memlet;
        break;
    }
    if (attached_memlet == nullptr) {
        for (auto& memlet : dfg.in_edges(access_node_)) {
            attached_memlet = &memlet;
            break;
        }
    }
    if (attached_memlet != nullptr) {
        j["subgraph"]["1"]["memlet"] = nlohmann::json::object();
        j["subgraph"]["1"]["memlet"]["element_id"] = attached_memlet->element_id();
        serializer::JSONSerializer::element_metadata_to_json(j["subgraph"]["1"]["memlet"], *attached_memlet);
    }
}

LocalStorage LocalStorage::from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) {
    auto loop_id = desc["subgraph"]["0"]["element_id"].get<size_t>();
    auto element = builder.find_element_by_id(loop_id);
    if (!element) {
        throw InvalidTransformationDescriptionException("Element with ID " + std::to_string(loop_id) + " not found.");
    }
    auto loop = dyn_cast<structured_control_flow::StructuredLoop*>(element);
    if (!loop) {
        throw InvalidTransformationDescriptionException(
            "Element with ID " + std::to_string(loop_id) + " is not a structured loop."
        );
    }

    auto access_node = dynamic_cast<
        data_flow::AccessNode*>(builder.find_element_by_id(desc.at("subgraph").at("1").at("element_id").get<size_t>()));
    if (!access_node) {
        throw InvalidTransformationDescriptionException(
            "Access node with ID " + std::to_string(desc.at("subgraph").at("1").at("element_id").get<size_t>()) +
            " not found."
        );
    }

    bool swizzle_layout = false;
    if (desc.contains("parameters") && desc["parameters"].contains("swizzle_layout")) {
        swizzle_layout = desc["parameters"]["swizzle_layout"].get<bool>();
    }

    bool lane_contiguous = false;
    if (desc.contains("parameters") && desc["parameters"].contains("lane_contiguous")) {
        lane_contiguous = desc["parameters"]["lane_contiguous"].get<bool>();
    }

    bool transpose_layout = false;
    if (desc.contains("parameters") && desc["parameters"].contains("transpose_layout")) {
        transpose_layout = desc["parameters"]["transpose_layout"].get<bool>();
    }

    std::optional<types::StorageType> storage;
    if (desc.contains("parameters") && desc["parameters"].contains("storage")) {
        storage = serializer::JSONSerializer().json_to_storage_type(desc["parameters"]["storage"]);
    }

    return LocalStorage(*loop, *access_node, swizzle_layout, lane_contiguous, transpose_layout, storage);
}

} // namespace transformations
} // namespace sdfg
