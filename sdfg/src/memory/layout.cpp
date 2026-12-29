#include "sdfg/memory/layout.h"

#include "sdfg/analysis/users.h"

#include <algorithm>
#include <optional>
#include <set>
#include <unordered_set>

#include <symengine/integer.h>

#include "sdfg/analysis/assumptions_analysis.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/if_else.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/structured_control_flow/while.h"
#include "sdfg/symbolic/delinearization.h"
#include "sdfg/symbolic/extreme_values.h"
#include "sdfg/symbolic/options.h"
#include "sdfg/symbolic/polynomials.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/tensor.h"
#include "sdfg/types/utils.h"

namespace sdfg {
namespace memory {

using analysis::AnalysisManager;
using analysis::AssumptionsAnalysis;

namespace {

// Sentinel symbol stored in shape[0] of a Layout when the leading dimension's
// extent is unknown (raw pointer accesses). The symbol never escapes the analysis:
// any expression that mentions it must be reported to the caller as `SymEngine::null`
// from the public size accessors (see `Access::extents()` etc.).
constexpr const char* kUnboundedName = "__unbounded__";

bool is_unbounded_dim(const symbolic::Expression& e) {
    if (e.is_null()) {
        return false;
    }
    if (!SymEngine::is_a<SymEngine::Symbol>(*e)) {
        return false;
    }
    return SymEngine::down_cast<const SymEngine::Symbol&>(*e).get_name() == kUnboundedName;
}

bool depends_on_unbounded(const symbolic::Expression& e) {
    if (e.is_null()) {
        return false;
    }
    for (const auto& a : symbolic::atoms(e)) {
        if (is_unbounded_dim(a)) {
            return true;
        }
    }
    return false;
}

bool layout_has_unbounded_first_dim(const Layout& layout) {
    const auto& shape = layout.shape();
    return !shape.empty() && is_unbounded_dim(shape[0]);
}

// Combine a set of accesses into a single [min_subset, max_subset] bounding box.
// A point access (pre_ranged == false) samples one index per dimension and is
// swept with BOTH its lower and upper bound; a pre-ranged access already brackets
// its region, so its min contributes only a lower bound and its max only an upper
// bound. Returns nullopt if any contributing index is unsound or unbounded, or if
// a dimension receives no contribution. This is the single source of truth shared
// by the whole-scope `tile` (all accesses) and each `tile_group` (a subset).
std::optional<std::pair<data_flow::Subset, data_flow::Subset>> bound_accesses(
    const std::vector<const Access*>& accesses,
    size_t ndims,
    symbolic::BoundAnalysis& ba_tight,
    symbolic::BoundAnalysis& ba_loose,
    const std::function<bool(const symbolic::Expression&)>& bounds_are_sound
) {
    auto bound_lb = [&](const symbolic::Expression& e) -> symbolic::Expression {
        auto r = ba_tight.lower_bound(e);
        if (r.is_null()) {
            r = ba_loose.lower_bound(e);
        }
        return r;
    };
    auto bound_ub = [&](const symbolic::Expression& e) -> symbolic::Expression {
        auto r = ba_tight.upper_bound(e);
        if (r.is_null()) {
            r = ba_loose.upper_bound(e);
        }
        return r;
    };

    // point_indices  : sampled indices, swept with both lower and upper bounds.
    // pre_min_indices: lower edge of a pre-ranged access, lower bound only.
    // pre_max_indices: upper edge of a pre-ranged access, upper bound only.
    std::vector<std::vector<symbolic::Expression>> point_indices(ndims);
    std::vector<std::vector<symbolic::Expression>> pre_min_indices(ndims);
    std::vector<std::vector<symbolic::Expression>> pre_max_indices(ndims);
    for (const auto* acc : accesses) {
        if (acc->min_subset.size() != ndims) {
            continue;
        }
        const auto& maxs = acc->upper_subset();
        for (size_t d = 0; d < ndims; ++d) {
            if (acc->pre_ranged) {
                pre_min_indices[d].push_back(acc->min_subset[d]);
                pre_max_indices[d].push_back(maxs[d]);
            } else {
                point_indices[d].push_back(acc->min_subset[d]);
            }
        }
    }

    data_flow::Subset min_subset;
    data_flow::Subset max_subset;
    for (size_t d = 0; d < ndims; ++d) {
        symbolic::Expression dim_min = SymEngine::null;
        symbolic::Expression dim_max = SymEngine::null;

        for (const auto& idx : point_indices[d]) {
            if (!bounds_are_sound(idx)) {
                return std::nullopt;
            }
            auto lb = bound_lb(idx);
            auto ub = bound_ub(idx);
            if (lb.is_null() || ub.is_null()) {
                return std::nullopt;
            }
            dim_min = dim_min.is_null() ? lb : symbolic::min(dim_min, lb);
            dim_max = dim_max.is_null() ? ub : symbolic::max(dim_max, ub);
        }
        for (const auto& idx : pre_min_indices[d]) {
            if (!bounds_are_sound(idx)) {
                return std::nullopt;
            }
            auto lb = bound_lb(idx);
            if (lb.is_null()) {
                return std::nullopt;
            }
            dim_min = dim_min.is_null() ? lb : symbolic::min(dim_min, lb);
        }
        for (const auto& idx : pre_max_indices[d]) {
            if (!bounds_are_sound(idx)) {
                return std::nullopt;
            }
            auto ub = bound_ub(idx);
            if (ub.is_null()) {
                return std::nullopt;
            }
            dim_max = dim_max.is_null() ? ub : symbolic::max(dim_max, ub);
        }

        if (dim_min.is_null() || dim_max.is_null()) {
            return std::nullopt;
        }
        min_subset.push_back(symbolic::simplify(dim_min));
        max_subset.push_back(symbolic::simplify(dim_max));
    }
    return std::make_pair(std::move(min_subset), std::move(max_subset));
}

std::optional<Access> try_library_node_access(const data_flow::Memlet& memlet, symbolic::AssumptionsBounds& bounds) {
    auto layout = operand_layout(memlet, OperandAccess::Any);
    if (!layout || layout->shape().empty()) {
        return std::nullopt;
    }
    const auto* access = static_cast<const data_flow::AccessNode*>(&memlet.src());

    const size_t dims = layout->shape().size();

    data_flow::Subset min_subset;
    data_flow::Subset max_subset;
    min_subset.reserve(dims);
    max_subset.reserve(dims);

    // Fold a non-trivial offset into per-dimension bases so the whole-operand
    // tile carries a loop-dependent range that merge can bound one-sidedly. Only
    // sound when every stride is a positive immediate: that guarantees
    // min_subset <= max_subset for any symbolic base and a monotone
    // coordinate -> address mapping.
    bool positive_immediate_strides = true;
    for (const auto& st : layout->strides()) {
        if (!SymEngine::is_a<SymEngine::Integer>(*st) ||
            SymEngine::rcp_static_cast<const SymEngine::Integer>(st)->as_int() <= 0) {
            positive_immediate_strides = false;
            break;
        }
    }

    std::optional<symbolic::MultiExpression> bases;
    if (positive_immediate_strides) {
        bases = layout->partition_offset_into_dimensions();
    }

    if (bases) {
        for (size_t d = 0; d < dims; ++d) {
            min_subset.push_back((*bases)[d]);
            max_subset.push_back(symbolic::add((*bases)[d], symbolic::sub(layout->shape()[d], symbolic::integer(1))));
        }
        // The offset is now carried entirely by the per-dimension bases.
        layout = Layout(layout->shape(), layout->strides(), symbolic::integer(0));
    } else {
        for (size_t d = 0; d < dims; ++d) {
            min_subset.push_back(symbolic::integer(0));
            max_subset.push_back(symbolic::sub(layout->shape()[d], symbolic::integer(1)));
        }
    }

    Access info{access->data(), min_subset, max_subset, *layout, !layout_has_unbounded_first_dim(*layout)};
    info.pre_ranged = true;
    return info;
}

// Collect immediate child scopes (Sequence/IfElse/While/StructuredLoop) of a given
// scope that carry their own Access entries. Blocks are excluded because their
// per-memlet info is held in `accesses_`, not in `tiles_`/`tile_groups_`.
void collect_direct_child_scopes(
    structured_control_flow::ControlFlowNode& scope, std::set<const structured_control_flow::ControlFlowNode*>& result
) {
    if (auto* loop = dyn_cast<structured_control_flow::StructuredLoop*>(&scope)) {
        result.insert(&loop->root());
    } else if (auto* w = dyn_cast<structured_control_flow::While*>(&scope)) {
        result.insert(&w->root());
    } else if (auto* seq = dyn_cast<structured_control_flow::Sequence*>(&scope)) {
        for (size_t i = 0; i < seq->size(); i++) {
            auto& child = seq->at(i);
            if (!dyn_cast<structured_control_flow::Block*>(&child)) {
                result.insert(&child);
            }
        }
    } else if (auto* ife = dyn_cast<structured_control_flow::IfElse*>(&scope)) {
        for (size_t i = 0; i < ife->size(); i++) {
            result.insert(&ife->at(i).first);
        }
    }
}

// Collect the case conditions of every IfElse nested within `node`'s subtree
// (including `node` itself if it is an IfElse). Used to discover boundary
// guards whose per-symbol refinements must be baked at the current scope.
void collect_descendant_guard_conditions(
    structured_control_flow::ControlFlowNode& node, std::vector<symbolic::Condition>& out
) {
    if (auto* seq = dyn_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t i = 0; i < seq->size(); i++) {
            collect_descendant_guard_conditions(seq->at(i), out);
        }
    } else if (auto* ife = dyn_cast<structured_control_flow::IfElse*>(&node)) {
        for (size_t i = 0; i < ife->size(); i++) {
            out.push_back(ife->at(i).second);
            collect_descendant_guard_conditions(ife->at(i).first, out);
        }
    } else if (auto* loop = dyn_cast<structured_control_flow::StructuredLoop*>(&node)) {
        collect_descendant_guard_conditions(loop->root(), out);
    } else if (auto* w = dyn_cast<structured_control_flow::While*>(&node)) {
        collect_descendant_guard_conditions(w->root(), out);
    }
}
} // namespace

std::optional<std::vector<std::optional<size_t>>> dimensions_in(const Layout& access, const Layout& from) {
    if (!symbolic::eq(symbolic::expand(access.offset()), symbolic::expand(from.offset()))) {
        return std::nullopt;
    }
    std::vector<std::optional<size_t>> dimensions(access.shape().size());
    std::vector<bool> taken(from.shape().size(), false);
    for (size_t d = 0; d < access.shape().size(); ++d) {
        if (symbolic::eq(access.shape().at(d), symbolic::one())) {
            continue;
        }
        for (size_t k = 0; k < from.shape().size() && !dimensions[d]; ++k) {
            if (!taken[k] && !symbolic::eq(from.shape().at(k), symbolic::one()) &&
                symbolic::eq(symbolic::expand(access.strides().at(d)), symbolic::expand(from.strides().at(k)))) {
                taken[k] = true;
                dimensions[d] = k;
            }
        }
        if (!dimensions[d]) {
            return std::nullopt;
        }
    }
    return dimensions;
}

Layout relocate(const Layout& access, const std::vector<std::optional<size_t>>& dimensions, const Layout& to) {
    // An extent-one dimension takes the stride it would have dense, so 2-D operands keep their orientation.
    symbolic::MultiExpression strides(access.shape().size());
    symbolic::Expression running = symbolic::one();
    for (int d = static_cast<int>(access.shape().size()) - 1; d >= 0; --d) {
        strides[d] = dimensions[d] ? to.strides().at(*dimensions[d]) : running;
        running = symbolic::mul(strides[d], access.shape().at(d));
    }
    return Layout(access.shape(), strides, to.offset());
}

symbolic::Expression
relocate(const data_flow::Subset& index, const std::vector<std::optional<size_t>>& dimensions, const Layout& to) {
    auto address = to.offset();
    for (size_t d = 0; d < index.size(); ++d) {
        if (dimensions[d]) {
            address = symbolic::add(address, symbolic::mul(to.strides().at(*dimensions[d]), index.at(d)));
        }
    }
    return symbolic::expand(address);
}

std::optional<Layout> operand_layout(const data_flow::Memlet& memlet, OperandAccess access) {
    // A consumed operand is a bare base pointer: an empty-subset input memlet
    // (AccessNode -> LibraryNode) whose connector selects the operand.
    if (!memlet.subset().empty()) {
        return std::nullopt;
    }
    if (dynamic_cast<const data_flow::AccessNode*>(&memlet.src()) == nullptr) {
        return std::nullopt;
    }
    const auto* lib = dynamic_cast<const data_flow::LibraryNode*>(&memlet.dst());
    if (lib == nullptr) {
        return std::nullopt;
    }
    if (auto meta = lib->pointer_access_type(memlet)) {
        // A structured operand reports the region it accesses through a TensorLayoutPattern.
        auto read = access != OperandAccess::Write ? meta->access_read_pattern() : nullptr;
        auto write = access != OperandAccess::Read ? meta->access_write_pattern() : nullptr;
        if (read && read->layout()) {
            return *read->layout();
        }
        if (write && write->layout()) {
            return *write->layout();
        }
    }
    // Dense fallback: a Tensor-typed operand carries its own affine layout.
    if (const auto* tensor = dynamic_cast<const types::Tensor*>(&memlet.base_type())) {
        return Layout(tensor->shape(), tensor->strides(), tensor->offset());
    }
    return std::nullopt;
}

LayoutAnalysis::LayoutAnalysis(StructuredSDFG& sdfg) : analysis::Analysis(sdfg) {
}
LayoutAnalysis::LayoutAnalysis(StructuredSDFG& sdfg, const Options& options) : analysis::Analysis(sdfg, options) {
}

void LayoutAnalysis::run(analysis::AnalysisManager& analysis_manager) {
    accesses_.clear();
    scope_memlets_.clear();
    unrecorded_containers_.clear();
    data_dependent_symbols_.clear();
    computed_.clear();
    tiles_.clear();
    tile_groups_.clear();
    analysis_manager_ = &analysis_manager;

    // Build a fresh branch-condition-aware assumptions analysis on every
    // run. The manager-cached `AssumptionsAnalysis` deliberately skips
    // IfElse-branch refinement; MLA's per-scope delinearization / bound
    // queries below need the refined coupled constraints (e.g. halo
    // guards).
    detailed_assumptions_ = std::make_unique<AssumptionsAnalysis>(sdfg_, /*with_branch_conditions=*/true);
    detailed_assumptions_->run(analysis_manager);

    // Scopes are traversed when first queried (see ensure), so that recomputing the analysis after a change costs
    // only what is asked for.
    bounds_cache_.clear();
}

bool LayoutAnalysis::invalidate(structured_control_flow::ControlFlowNode& changed) {
    if (!detailed_assumptions_ || !detailed_assumptions_->invalidate(changed)) {
        return false;
    }
    // The subtree changed, and with it the accesses of every scope around it.
    std::vector<structured_control_flow::ControlFlowNode*> stack{&changed};
    while (!stack.empty()) {
        auto* node = stack.back();
        stack.pop_back();
        computed_.erase(node);
        if (auto* sequence = dyn_cast<structured_control_flow::Sequence*>(node)) {
            for (size_t i = 0; i < sequence->size(); i++) {
                stack.push_back(&sequence->at(i));
            }
        } else if (auto* if_else = dyn_cast<structured_control_flow::IfElse*>(node)) {
            for (size_t i = 0; i < if_else->size(); i++) {
                stack.push_back(&if_else->at(i).first);
            }
        } else if (auto* while_stmt = dyn_cast<structured_control_flow::While*>(node)) {
            stack.push_back(&while_stmt->root());
        } else if (auto* loop = dyn_cast<structured_control_flow::StructuredLoop*>(node)) {
            stack.push_back(&loop->root());
        }
    }
    for (auto* node = changed.get_parent(); node; node = node->get_parent()) {
        computed_.erase(node);
    }
    // Keyed by assumptions the invalidated scopes may have dropped.
    bounds_cache_.clear();
    return true;
}

void LayoutAnalysis::ensure(const structured_control_flow::ControlFlowNode& scope) const {
    if (computed_.contains(&scope) || !analysis_manager_) {
        return;
    }
    // Queries are const; computing what they ask for only fills the caches.
    auto& self = const_cast<LayoutAnalysis&>(*this);
    self.traverse(const_cast<structured_control_flow::ControlFlowNode&>(scope), *analysis_manager_);
    self.bounds_cache_.clear();
}

void LayoutAnalysis::traverse(structured_control_flow::ControlFlowNode& node, analysis::AnalysisManager& analysis_manager) {
    if (computed_.contains(&node)) {
        return;
    }
    std::vector<const data_flow::Memlet*> memlets;
    std::unordered_set<std::string> unrecorded;
    std::unordered_set<std::string> written;
    AssumptionsAnalysis::collect_written_containers(node, written);
    auto children = [&](structured_control_flow::ControlFlowNode& child) {
        traverse(child, analysis_manager);
        auto& inner = scope_memlets_[&child];
        memlets.insert(memlets.end(), inner.begin(), inner.end());
        auto& inner_unrecorded = unrecorded_containers_[&child];
        unrecorded.insert(inner_unrecorded.begin(), inner_unrecorded.end());
        auto& inner_written = data_dependent_symbols_[&child];
        written.insert(inner_written.begin(), inner_written.end());
    };

    if (auto block = dyn_cast<structured_control_flow::Block*>(&node)) {
        // Accesses recorded before, of memlets that may have changed since, are recorded again.
        for (auto& memlet : block->dataflow().edges()) {
            accesses_.erase(&memlet);
        }
        process_block(*block, unrecorded, analysis_manager);
        for (auto& memlet : block->dataflow().edges()) {
            if (accesses_.contains(&memlet)) {
                memlets.push_back(&memlet);
            }
        }
    } else if (auto sequence = dyn_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t i = 0; i < sequence->size(); i++) {
            children(sequence->at(i));
        }
    } else if (auto if_else = dyn_cast<structured_control_flow::IfElse*>(&node)) {
        for (size_t i = 0; i < if_else->size(); i++) {
            children(if_else->at(i).first);
        }
    } else if (auto while_stmt = dyn_cast<structured_control_flow::While*>(&node)) {
        children(while_stmt->root());
    } else if (auto loop = dyn_cast<structured_control_flow::StructuredLoop*>(&node)) {
        children(loop->root());
    } else {
        // AssignmentBlock, Break, Continue, Return nodes don't contain blocks
        scope_memlets_[&node].clear();
        unrecorded_containers_[&node].clear();
        data_dependent_symbols_[&node] = std::move(written);
        computed_.insert(&node);
        return;
    }

    // Merge tiles for containers accessed within this scope
    auto drop = [&](auto& by_scope) {
        auto it = by_scope.lower_bound({&node, std::string()});
        while (it != by_scope.end() && it->first.first == &node) {
            it = by_scope.erase(it);
        }
    };
    drop(tiles_);
    drop(tile_groups_);
    unrecorded_containers_[&node] = std::move(unrecorded);
    data_dependent_symbols_[&node] = std::move(written);
    merge_scope_layouts(node, memlets, analysis_manager);
    scope_memlets_[&node] = std::move(memlets);
    computed_.insert(&node);
}

void LayoutAnalysis::record_access(const data_flow::Memlet& memlet, Access access) {
    accesses_.emplace(&memlet, std::move(access));
}

void LayoutAnalysis::process_block(
    structured_control_flow::Block& block,
    std::unordered_set<std::string>& unrecorded,
    analysis::AnalysisManager& analysis_manager
) {
    auto& assumptions_analysis = *this->detailed_assumptions_;
    // Use trivial bounds (type-derived, e.g. unsigned >= 0) so delinearization
    // can soundly discharge non-negativity proof obligations on parameters.
    auto& assumptions = assumptions_analysis.get(block, /*include_trivial_bounds=*/true);
    auto& bounds_slot = bounds_cache_[&assumptions];
    if (!bounds_slot) {
        bounds_slot = std::make_unique<symbolic::AssumptionsBounds>(assumptions);
    }
    auto& bounds = *bounds_slot;

    auto& dfg = block.dataflow();
    for (auto& memlet : dfg.edges()) {
        if (auto lib_access = try_library_node_access(memlet, bounds)) {
            record_access(memlet, std::move(*lib_access));
            continue;
        }

        const auto& subset = memlet.subset();
        if (subset.empty()) {
            continue;
        }

        // Get container name from the AccessNode (either src or dst)
        std::string container_name;
        if (auto* access = dynamic_cast<const data_flow::AccessNode*>(&memlet.src())) {
            container_name = access->data();
        } else if (auto* access = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst())) {
            container_name = access->data();
        } else {
            continue; // Skip memlets without AccessNode
        }

        auto& base_type = memlet.base_type();
        switch (base_type.type_id()) {
            case types::TypeID::Scalar:
            case types::TypeID::Structure:
                continue; // Skip scalars and structures
            case types::TypeID::Tensor: {
                // Tensor types already contain layout information, so we can directly store it without delinearization
                auto& tensor_type = dynamic_cast<const types::Tensor&>(memlet.base_type());

                Layout layout(tensor_type.shape(), tensor_type.strides(), tensor_type.offset());
                Access layout_info{container_name, subset, {}, layout, true};
                record_access(memlet, layout_info);
                continue;
            }
            case types::TypeID::Array: {
                // Arrays are c-like stack array, so we can infer a simple row-major layout without needing
                // delinearization
                auto* array_type = dynamic_cast<const types::Array*>(&memlet.base_type());
                symbolic::MultiExpression shape = {array_type->num_elements()};
                while (array_type->element_type().type_id() == types::TypeID::Array) {
                    array_type = dynamic_cast<const types::Array*>(&array_type->element_type());
                    shape.push_back(array_type->num_elements());
                }
                if (array_type->element_type().type_id() != types::TypeID::Scalar) {
                    unrecorded.insert(container_name);
                    continue; // Skip non-scalar arrays
                }

                Layout layout(shape);
                Access layout_info{container_name, subset, {}, layout, true};
                record_access(memlet, layout_info);
                continue;
            }
            case types::TypeID::Pointer: {
                // For pointers, we attempt to delinearize the access pattern to infer the layout based
                // on assumptions from loop bounds
                auto* pointer_type = dynamic_cast<const types::Pointer*>(&memlet.base_type());
                if (!pointer_type->has_pointee_type()) {
                    unrecorded.insert(container_name);
                    continue; // An opaque pointer has no element layout
                }

                // Typed pointer to a (possibly multi-dim) fixed array of scalar,
                // e.g. `float (*A)[M]`. The pointer adds one unbounded leading
                // dimension; remaining dimensions come from the array shape. The
                // subset is expected to be one index per dimension — no
                // delinearization needed.
                if (pointer_type->pointee_type().type_id() == types::TypeID::Array) {
                    auto* array_type = dynamic_cast<const types::Array*>(&pointer_type->pointee_type());
                    symbolic::MultiExpression array_shape = {array_type->num_elements()};
                    while (array_type->element_type().type_id() == types::TypeID::Array) {
                        array_type = dynamic_cast<const types::Array*>(&array_type->element_type());
                        array_shape.push_back(array_type->num_elements());
                    }
                    if (array_type->element_type().type_id() != types::TypeID::Scalar) {
                        unrecorded.insert(container_name);
                        continue; // Skip non-scalar leaf
                    }
                    if (subset.size() != array_shape.size() + 1) {
                        unrecorded.insert(container_name);
                        continue; // Require one index per dimension (leading pointer + array dims)
                    }

                    symbolic::MultiExpression shape;
                    shape.push_back(symbolic::symbol("__unbounded__"));
                    for (const auto& dim : array_shape) {
                        shape.push_back(dim);
                    }

                    Layout layout(shape);
                    Access layout_info{container_name, subset, {}, layout, false};
                    record_access(memlet, layout_info);
                    continue;
                }

                if (pointer_type->pointee_type().type_id() != types::TypeID::Scalar) {
                    unrecorded.insert(container_name);
                    continue; // Skip non-scalar pointers
                }

                if (subset.size() != 1) {
                    unrecorded.insert(container_name);
                    continue; // Require full linearization
                }
                auto& linearized_expr = subset.at(0);

                auto result = symbolic::delinearize(linearized_expr, bounds);
                if (!result.success) {
                    // Not delinearizable (e.g. a row selected by a loaded index): a flat, unbounded access.
                    Layout layout({symbolic::symbol(kUnboundedName)});
                    record_access(memlet, Access{container_name, {linearized_expr}, {}, layout, false});
                    continue;
                }

                // Delinearization returns N indices but only N-1 dimensions (from stride division)
                // The first dimension is unbounded - insert a placeholder that will be filled in by merge
                // Using a special symbol as placeholder for the first dimension
                symbolic::MultiExpression shape;
                shape.push_back(symbolic::symbol("__unbounded__"));
                for (const auto& dim : result.dimensions) {
                    shape.push_back(dim);
                }

                // Store symbolic indices and dimensions with unbounded first dimension
                // The merge phase will attempt to bound the first dimension using loop assumptions
                Layout layout(shape);
                Access layout_info{container_name, result.indices, {}, layout, false};
                record_access(memlet, layout_info);
                continue;
            }
            default:
                continue; // Skip unsupported types
        }
    }
}

const Access* LayoutAnalysis::access(const data_flow::Memlet& memlet) const {
    if (auto* block = dynamic_cast<const structured_control_flow::Block*>(memlet.get_parent().get_parent())) {
        ensure(*block);
    }
    auto layout_it = accesses_.find(&memlet);
    if (layout_it == accesses_.end()) {
        return nullptr;
    }
    return &layout_it->second;
}

void LayoutAnalysis::merge_scope_layouts(
    structured_control_flow::ControlFlowNode& scope,
    const std::vector<const data_flow::Memlet*>& memlets_in_scope,
    analysis::AnalysisManager& analysis_manager
) {
    // Group the accesses recorded while traversing this scope by container
    std::unordered_map<std::string, std::vector<const data_flow::Memlet*>> all_container_groups;
    for (const auto* memlet_ptr : memlets_in_scope) {
        all_container_groups[accesses_.at(memlet_ptr).container].push_back(memlet_ptr);
    }
    if (all_container_groups.empty()) {
        return;
    }

    // Sort memlets within each container group by element_id for deterministic processing order
    for (auto& [container, memlets] : all_container_groups) {
        std::sort(memlets.begin(), memlets.end(), [](const data_flow::Memlet* a, const data_flow::Memlet* b) {
            return a->element_id() < b->element_id();
        });
    }

    auto* loop = dyn_cast<structured_control_flow::StructuredLoop*>(&scope);

    auto& assumptions_analysis = *this->detailed_assumptions_;
    // For loops, query at the loop body so the induction variable's bounds are visible.
    auto& assumption_node = loop ? static_cast<structured_control_flow::ControlFlowNode&>(loop->root()) : scope;
    // Trivial-bounds view: includes type-derived defaults (e.g. Int32 ∈ [INT_MIN, INT_MAX]).
    // Used as the assumption set passed to symbolic::minimum/maximum so that the
    // resolver has sign information for parameters.
    auto& assumptions = assumptions_analysis.get(assumption_node, /*include_trivial_bounds=*/true);
    // Narrowing-only view: excludes type-derived defaults. A symbol that only
    // appears here (or in neither) has at most its type's intrinsic range — any
    // min/max resolution would collapse to INT_MIN/INT_MAX-style numerics, which
    // is not a sound tile bound. We use this to decide whether to emit a tile.
    auto& narrowing_assumptions = assumptions_analysis.get(assumption_node, /*include_trivial_bounds=*/false);
    // Parameters of a scope are constant symbols that the min/max resolver
    // should treat as opaque (BoundAnalysis short-circuits them to
    // `Interval::exact(sym)`). SDFG-level read-only arguments are constant by
    // construction; for each scope-local entry, the `constant()` flag tells us
    // whether the symbol is invariant within the scope.
    //
    // Loop induction variables are marked `constant()` by AssumptionsAnalysis
    // (they're frozen within one iteration). The decision of *which* indvars
    // to keep bounded vs. opaque at the current scope governs when each
    // ancestor loop's range is unfolded into the tile, and crucially when
    // branch-refined bounds (set by AssumptionsAnalysis on IfElse case
    // sequences) become visible:
    //
    //   * Loop body (`scope == loop->root()`): exclude only the directly
    //     surrounding loop's indvar. Outer ancestor indvars stay opaque so
    //     they are unfolded one level at a time by their own loop's
    //     `merge_scope_layouts` — this is what lets Linearized_2D-style
    //     tiles propagate as `[i, 0]..[i, M-1]` through the inner loop and
    //     get the proper outer-loop range only at the outer-loop merge.
    //
    //   * Other scopes (IfElse node, IfElse case body, plain Sequence): keep
    //     enclosing-loop indvars OPAQUE by default. A coupled boundary guard
    //     (e.g. `i + i_t1 < N`) then projects against an opaque ancestor and
    //     cancels to the tile size in max−min, instead of unfolding that
    //     ancestor to its full grid range (which used to blow the extent up to
    //     ~N for peeled/tiled GEMM). Two exceptions are unfolded here, at the
    //     deepest scope where the guard is visible:
    //       - the nearest enclosing loop's indvar, so a coupled guard has at
    //         least one in-scope generator to project onto (e.g. Circle's
    //         inner `j`, needed to tighten the band);
    //       - ancestor indvars a descendant guard refines with a per-symbol
    //         (single-variable) bound like `1 <= i <= 8` (Halo-style). Such a
    //         refinement lives only on this branch scope and is lost once the
    //         tile bubbles past the IfElse, so it must be baked here.
    symbolic::SymbolSet excluded_indvars;
    const bool scope_is_loop_body = !loop && [&]() {
        auto* parent = scope.get_parent();
        auto* parent_loop = dyn_cast<structured_control_flow::StructuredLoop*>(parent);
        return parent_loop && &parent_loop->root() == &scope;
    }();
    if (loop) {
        excluded_indvars.insert(loop->indvar());
    } else if (scope_is_loop_body) {
        auto* parent_loop = dyn_cast<structured_control_flow::StructuredLoop*>(scope.get_parent());
        excluded_indvars.insert(parent_loop->indvar());
    } else {
        // Nearest enclosing loop indvar: one in-scope generator for coupled
        // guard projection. Also collect the full set of enclosing indvars so
        // per-symbol guard refinements can be restricted to them (a bare `N >= 5`
        // literal must not turn the parameter N into a bounded generator).
        symbolic::SymbolSet enclosing_indvars;
        for (auto* cur = scope.get_parent(); cur; cur = cur->get_parent()) {
            if (auto* l = dyn_cast<structured_control_flow::StructuredLoop*>(cur)) {
                if (enclosing_indvars.empty()) {
                    excluded_indvars.insert(l->indvar()); // nearest
                }
                enclosing_indvars.insert(l->indvar());
            }
        }
        // Ancestor indvars refined per-symbol by a boundary guard visible here
        // (e.g. `1 <= i <= 8`): bake them at this scope. Two sources contribute
        // a visible guard: descendant IfElse branches within the scope, and the
        // case conditions of enclosing IfElse nodes this scope sits under (the
        // latter is what a branch/case body sees in its own assumptions).
        std::vector<symbolic::Condition> guard_conditions;
        collect_descendant_guard_conditions(scope, guard_conditions);
        for (auto* cur = &scope; cur->get_parent() != nullptr; cur = cur->get_parent()) {
            auto* parent = cur->get_parent();
            if (auto* ife = dyn_cast<structured_control_flow::IfElse*>(parent)) {
                for (size_t k = 0; k < ife->size(); ++k) {
                    if (&ife->at(k).first == cur) {
                        guard_conditions.push_back(ife->at(k).second);
                        break;
                    }
                }
            }
        }
        for (const auto& cond : guard_conditions) {
            for (const auto& sym : AssumptionsAnalysis::per_symbol_refined_symbols(cond)) {
                if (enclosing_indvars.contains(sym)) {
                    excluded_indvars.insert(sym);
                }
            }
        }
    }
    symbolic::SymbolSet parameters = assumptions_analysis.parameters();
    for (const auto& sym : assumptions_analysis.constant_symbols(assumption_node, /*include_trivial_bounds=*/true)) {
        if (!excluded_indvars.contains(sym)) {
            parameters.insert(sym); // excluded indvars are unfolded via AA bounds, not treated as opaque
        }
    }
    // Scalars written elsewhere but not in the scope, e.g. a row index loaded before a loop, are opaque in it like
    // parameters.
    const auto& data_dependent = data_dependent_symbols_.at(&scope);
    for (const auto* memlet : memlets_in_scope) {
        for (const auto& index : accesses_.at(memlet).min_subset) {
            for (const auto& sym : symbolic::atoms(index)) {
                auto& name = sym->get_name();
                if (!excluded_indvars.contains(sym) && !data_dependent.contains(name) &&
                    assumptions_analysis.is_written(name) && sdfg_.kind(name) == types::TypeID::Scalar) {
                    parameters.insert(sym);
                }
            }
        }
    }

    // Soundness check: every free (non-parameter) symbol in an index expression
    // must have a narrowing assumption at this scope. Otherwise symbolic::minimum/
    // maximum would fall back to the symbol's type-default range and produce
    // bogus tile bounds (e.g. INT_MAX) that the rest of the pipeline would
    // silently consume as truth.
    auto has_narrowing = [&](const symbolic::Symbol& sym) -> bool {
        auto it = narrowing_assumptions.find(sym);
        if (it == narrowing_assumptions.end()) {
            return false;
        }
        return !it->second.lower_bounds().empty() || !it->second.upper_bounds().empty();
    };
    auto bounds_are_sound = [&](const symbolic::Expression& expr) -> bool {
        for (const auto& sym : symbolic::atoms(expr)) {
            if (parameters.contains(sym)) {
                continue;
            }
            if (excluded_indvars.contains(sym)) {
                continue;
            }
            if (!has_narrowing(sym)) {
                return false;
            }
        }
        return true;
    };

    // Per-scope BoundAnalysis pair (tight + loose-fallback). Both instances
    // memoize their results, so repeated expressions and shared subterms
    // across all per-element lower/upper queries below hit the cache.
    const int64_t bound_budget = this->option(symbolic::BOUND_BUDGET, symbolic::DEFAULT_BOUND_BUDGET);
    symbolic::BoundAnalysis ba_tight(parameters, assumptions, true, bound_budget);
    symbolic::BoundAnalysis ba_loose(parameters, assumptions, false, bound_budget);
    auto bound_lb = [&](const symbolic::Expression& e) -> symbolic::Expression {
        auto r = ba_tight.lower_bound(e);
        if (r.is_null()) {
            r = ba_loose.lower_bound(e);
        }
        return r;
    };

    // Find direct child scopes that may carry tiles for this scope
    std::set<const structured_control_flow::ControlFlowNode*> direct_child_scopes;
    collect_direct_child_scopes(scope, direct_child_scopes);

    auto& unrecorded = unrecorded_containers_[&scope];
    for (auto& [container, memlets] : all_container_groups) {
        if (memlets.empty() || unrecorded.contains(container)) {
            continue;
        }

        std::vector<const Access*> inner_tiles;
        std::unordered_set<const data_flow::Memlet*> covered;
        for (const auto* child : direct_child_scopes) {
            auto it = tiles_.find({child, container});
            if (it != tiles_.end()) {
                inner_tiles.push_back(&it->second);
                auto child_memlets = scope_memlets_.find(child);
                if (child_memlets != scope_memlets_.end()) {
                    covered.insert(child_memlets->second.begin(), child_memlets->second.end());
                }
            }
        }
        // Accesses no child tile covers: those in blocks directly in this scope, and those of child scopes
        // without a tile. They are bounded here as they are.
        std::vector<const data_flow::Memlet*> uncovered;
        for (const auto* memlet : memlets) {
            if (!covered.contains(memlet)) {
                uncovered.push_back(memlet);
            }
        }

        size_t ndims = 0;
        Layout reference_layout({symbolic::one()});
        // Accesses feeding this scope's whole-container tile. Point accesses are
        // swept with both bounds, pre-ranged ones (library operands and every
        // propagated child tile) one-sidedly; bound_accesses applies both rules.
        std::vector<const Access*> tile_accesses;

        // Adds the raw accesses of @p accesses_to_add to tile_accesses; false if one does not address the container
        // like reference_layout.
        auto add_accesses = [&](const std::vector<const data_flow::Memlet*>& accesses_to_add) {
            auto& reference_shape = reference_layout.shape();
            for (const auto* memlet_ptr : accesses_to_add) {
                auto& acc = accesses_.at(memlet_ptr);
                if (acc.min_subset.size() != ndims) {
                    return false;
                }
                if (acc.pre_ranged) {
                    // Pre-ranged tiles may span different shapes per access; what
                    // must agree is the addressing stride, not the extent.
                    auto& strides = acc.layout.strides();
                    if (strides.size() != ndims) {
                        return false;
                    }
                    for (size_t d = 0; d < ndims; ++d) {
                        if (!symbolic::eq(strides[d], reference_layout.strides()[d])) {
                            return false;
                        }
                    }
                } else {
                    // Point accesses must share the reference shape on all inner
                    // dimensions (the first may be the unbounded sentinel).
                    auto& shape = acc.layout.shape();
                    if (shape.size() != ndims) {
                        return false;
                    }
                    for (size_t d = 1; d < ndims; ++d) {
                        if (!symbolic::eq(shape[d], reference_shape[d])) {
                            return false;
                        }
                    }
                }
                tile_accesses.push_back(&acc);
            }
            return true;
        };

        if (!inner_tiles.empty()) {
            // Inner tiles have already resolved inner loop variables to their bounds;
            // each is a resolved range (pre_ranged) bounded one-sidedly here.
            ndims = inner_tiles[0]->min_subset.size();
            reference_layout = inner_tiles[0]->layout;
            tile_accesses = inner_tiles;
            if (!add_accesses(uncovered)) {
                continue;
            }

            // Propagate tile groups from child scopes upward using the same
            // base-partitioning logic: group inner groups by their min_subset
            // base at this scope level, then merge each partition.
            // Same direct-lookup optimization as above for inner_tiles.
            std::vector<const AccessGroup*> inner_groups;
            for (const auto* child : direct_child_scopes) {
                auto it = tile_groups_.find({child, container});
                if (it == tile_groups_.end()) {
                    continue;
                }
                for (const auto& g : it->second) {
                    inner_groups.push_back(&g);
                }
            }

            // The child groups miss the uncovered accesses, so groups are only propagated without them.
            if (!inner_groups.empty() && uncovered.empty()) {
                // Group inner groups by their base at this level
                struct OuterGroupEntry {
                    data_flow::Subset base;
                    std::vector<const AccessGroup*> constituents;
                };
                std::vector<OuterGroupEntry> outer_partitions;

                for (const auto* ig : inner_groups) {
                    if (ig->tile.min_subset.size() != ndims) {
                        continue;
                    }

                    // Compute base: minimum of the inner group's min_subset per dim
                    data_flow::Subset base;
                    bool base_ok = true;
                    for (size_t d = 0; d < ndims; ++d) {
                        auto lb = bound_lb(ig->tile.min_subset[d]);
                        if (lb.is_null()) {
                            base_ok = false;
                            break;
                        }
                        base.push_back(symbolic::simplify(lb));
                    }
                    if (!base_ok) {
                        continue;
                    }

                    // Find matching partition (same base OR constant-offset base)
                    bool found = false;
                    for (auto& op : outer_partitions) {
                        bool const_diff = true;
                        for (size_t d = 0; d < ndims; ++d) {
                            auto diff = symbolic::expand(symbolic::sub(base[d], op.base[d]));
                            if (!SymEngine::is_a<SymEngine::Integer>(*diff)) {
                                const_diff = false;
                                break;
                            }
                        }
                        if (const_diff) {
                            op.constituents.push_back(ig);
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        outer_partitions.push_back({base, {ig}});
                    }
                }

                // For each partition, merge constituent tile bounds and collect memlets
                std::vector<AccessGroup> result_groups;
                for (auto& op : outer_partitions) {
                    std::vector<const Access*> constituent_tiles;
                    for (const auto* c : op.constituents) {
                        constituent_tiles.push_back(&c->tile);
                    }
                    auto gb = bound_accesses(constituent_tiles, ndims, ba_tight, ba_loose, bounds_are_sound);
                    if (!gb) {
                        continue;
                    }

                    // Collect all memlets from constituent groups
                    std::vector<const data_flow::Memlet*> grp_memlets;
                    for (const auto* c : op.constituents) {
                        grp_memlets.insert(grp_memlets.end(), c->memlets.begin(), c->memlets.end());
                    }

                    Access grp_tile{
                        container,
                        gb->first,
                        gb->second,
                        reference_layout,
                        !layout_has_unbounded_first_dim(reference_layout)
                    };
                    grp_tile.pre_ranged = true;
                    result_groups.push_back({grp_tile, std::move(grp_memlets)});
                }

                if (!result_groups.empty()) {
                    tile_groups_.insert({{&scope, container}, std::move(result_groups)});
                }
            }
        } else {
            // Use raw access indices (no inner tiles available)
            auto& first_access = accesses_.at(memlets[0]);
            ndims = first_access.layout.shape().size();
            reference_layout = first_access.layout;
            if (!add_accesses(memlets)) {
                continue;
            }

            // Compute tile groups for raw memlets
            compute_tile_groups(scope, container, memlets, reference_layout, ndims, ba_tight, ba_loose, bounds_are_sound);
        }

        if (ndims == 0) {
            continue;
        }

        auto merged = bound_accesses(tile_accesses, ndims, ba_tight, ba_loose, bounds_are_sound);
        if (!merged) {
            continue;
        }

        // Store this scope's tile with the original memory layout. `first_dim_bounded`
        // mirrors the underlying layout: false whenever shape[0] is the unbounded sentinel.
        // A stored tile is itself a resolved range, so parents treat it as pre-ranged.
        Access merged_tile{
            container, merged->first, merged->second, reference_layout, !layout_has_unbounded_first_dim(reference_layout)
        };
        merged_tile.pre_ranged = true;
        tiles_.insert({{&scope, container}, merged_tile});
    }
}

const Access* LayoutAnalysis::
    tile(const structured_control_flow::ControlFlowNode& scope, const std::string& container) const {
    ensure(scope);
    auto key = std::make_pair(&scope, container);
    auto it = tiles_.find(key);
    if (it == tiles_.end()) {
        return nullptr;
    }
    return &it->second;
}

void LayoutAnalysis::compute_tile_groups(
    structured_control_flow::ControlFlowNode& scope,
    const std::string& container,
    const std::vector<const data_flow::Memlet*>& memlets,
    const Layout& reference_layout,
    size_t ndims,
    symbolic::BoundAnalysis& ba_tight,
    symbolic::BoundAnalysis& ba_loose,
    const std::function<bool(const symbolic::Expression&)>& bounds_are_sound
) {
    // Bound helper reusing the caller's BoundAnalysis instances. These share
    // their memoization cache with merge_scope_layouts for the same scope, so
    // expressions bounded there hit instantly when re-encountered here.
    auto bound_lb = [&](const symbolic::Expression& e) -> symbolic::Expression {
        auto r = ba_tight.lower_bound(e);
        if (r.is_null()) {
            r = ba_loose.lower_bound(e);
        }
        return r;
    };

    // For each memlet, compute per-dimension base (minimum of index expression)
    // Group memlets whose bases are symbolically equal in all dimensions
    struct GroupEntry {
        data_flow::Subset base; // per-dim minimum
        std::vector<const data_flow::Memlet*> group_memlets;
    };

    std::vector<GroupEntry> groups;

    for (const auto* memlet_ptr : memlets) {
        auto& acc = accesses_.at(memlet_ptr);
        if (acc.min_subset.size() != ndims) {
            continue;
        }

        // Compute per-dimension base (minimum)
        data_flow::Subset base;
        bool base_ok = true;
        for (size_t d = 0; d < ndims; ++d) {
            // A range access (library operand) knows its base directly; an
            // ordinary point resolves its single index through BoundAnalysis.
            auto lb = acc.is_point() ? bound_lb(acc.min_subset[d]) : acc.min_subset[d];
            if (lb.is_null()) {
                base_ok = false;
                break;
            }
            base.push_back(symbolic::simplify(lb));
        }
        if (!base_ok) {
            continue;
        }

        // Find existing group with same base
        bool found = false;
        for (auto& group : groups) {
            if (group.base.size() != ndims) {
                continue;
            }
            bool match = true;
            for (size_t d = 0; d < ndims; ++d) {
                if (!symbolic::eq(group.base[d], base[d])) {
                    match = false;
                    break;
                }
            }
            if (match) {
                group.group_memlets.push_back(memlet_ptr);
                found = true;
                break;
            }
        }
        if (!found) {
            groups.push_back({base, {memlet_ptr}});
        }
    }

    if (groups.empty()) {
        return;
    }

    // Merge groups whose bases differ only by integer constants.
    // E.g. stencil bases [i-1, j], [i, j], [i+1, j] should merge (constant offsets in dim0).
    // But SYR2K bases [i, 0] vs [j, 0] should NOT merge (symbolic difference).
    std::vector<GroupEntry> merged_groups;
    for (auto& group : groups) {
        bool merged = false;
        for (auto& existing : merged_groups) {
            bool const_diff = true;
            for (size_t d = 0; d < ndims; ++d) {
                auto diff = symbolic::expand(symbolic::sub(group.base[d], existing.base[d]));
                if (!SymEngine::is_a<SymEngine::Integer>(*diff)) {
                    const_diff = false;
                    break;
                }
            }
            if (const_diff) {
                existing.group_memlets
                    .insert(existing.group_memlets.end(), group.group_memlets.begin(), group.group_memlets.end());
                merged = true;
                break;
            }
        }
        if (!merged) {
            merged_groups.push_back(std::move(group));
        }
    }

    // Compute tile for each merged group via the shared bounding helper, so a
    // group's bounds match the whole-scope tile computed from the same accesses.
    std::vector<AccessGroup> result_groups;
    for (auto& group : merged_groups) {
        std::vector<const Access*> group_accesses;
        for (const auto* memlet_ptr : group.group_memlets) {
            group_accesses.push_back(&accesses_.at(memlet_ptr));
        }
        auto gb = bound_accesses(group_accesses, ndims, ba_tight, ba_loose, bounds_are_sound);
        if (!gb) {
            continue;
        }

        Access tile{
            container, gb->first, gb->second, reference_layout, !layout_has_unbounded_first_dim(reference_layout)
        };
        tile.pre_ranged = true;
        result_groups.push_back({tile, group.group_memlets});
    }

    if (!result_groups.empty()) {
        tile_groups_.insert({{&scope, container}, std::move(result_groups)});
    }
}

const std::vector<AccessGroup>* LayoutAnalysis::
    tile_groups(const structured_control_flow::ControlFlowNode& scope, const std::string& container) const {
    ensure(scope);
    auto key = std::make_pair(&scope, container);
    auto it = tile_groups_.find(key);
    if (it == tile_groups_.end()) {
        return nullptr;
    }
    return &it->second;
}

const AccessGroup* LayoutAnalysis::
    tile_group_for(const structured_control_flow::ControlFlowNode& scope, const data_flow::Memlet& memlet) const {
    ensure(scope);
    // Find which container this memlet accesses
    auto acc_it = accesses_.find(&memlet);
    if (acc_it == accesses_.end()) {
        return nullptr;
    }
    auto& container = acc_it->second.container;

    auto key = std::make_pair(&scope, container);
    auto groups_it = tile_groups_.find(key);
    if (groups_it == tile_groups_.end()) {
        return nullptr;
    }

    for (const auto& group : groups_it->second) {
        for (const auto* m : group.memlets) {
            if (m == &memlet) {
                return &group;
            }
        }
    }
    return nullptr;
}

bool Access::is_point() const {
    if (max_subset.empty()) {
        return true; // point tiles omit max_subset (max == min)
    }
    if (min_subset.size() != max_subset.size()) {
        return false;
    }
    for (size_t d = 0; d < min_subset.size(); ++d) {
        if (!symbolic::eq(min_subset[d], max_subset[d])) {
            return false;
        }
    }
    return true;
}

symbolic::MultiExpression Access::extents() const {
    const auto& max = upper_subset();
    symbolic::MultiExpression result;
    for (size_t d = 0; d < min_subset.size(); ++d) {
        auto ext =
            symbolic::simplify(symbolic::expand(symbolic::add(symbolic::sub(max[d], min_subset[d]), symbolic::one())));
        // Defensive: subset values are always proven-bounded, so this should never trigger
        // for row-major layouts. Guards future custom layouts whose subsets could pick up
        // the unbounded sentinel.
        if (depends_on_unbounded(ext)) {
            result.push_back(SymEngine::null);
        } else {
            result.push_back(ext);
        }
    }
    return result;
}

symbolic::MultiExpression Access::extents_approx() const {
    const auto& max = upper_subset();
    symbolic::MultiExpression result;
    for (size_t d = 0; d < min_subset.size(); ++d) {
        auto ext = symbolic::simplify(
            symbolic::
                expand(symbolic::overapproximate(symbolic::add(symbolic::sub(max[d], min_subset[d]), symbolic::one())))
        );
        if (depends_on_unbounded(ext)) {
            result.push_back(SymEngine::null);
        } else {
            result.push_back(ext);
        }
    }
    return result;
}

std::pair<symbolic::Expression, symbolic::Expression> Access::contiguous_range() const {
    auto& strides = layout.strides();
    const auto& max = upper_subset();
    auto first = layout.offset();
    auto last = layout.offset();
    for (size_t d = 0; d < min_subset.size(); ++d) {
        first = symbolic::add(first, symbolic::mul(strides[d], min_subset[d]));
        last = symbolic::add(last, symbolic::mul(strides[d], max[d]));
    }
    first = symbolic::simplify(symbolic::expand(first));
    last = symbolic::simplify(symbolic::expand(last));
    // If either endpoint references the unbounded sentinel, the linear range is undefined
    // (e.g. a non-row-major layout whose stride references shape[0]). Report as unknown
    // rather than leaking the sentinel symbol to callers.
    if (depends_on_unbounded(first) || depends_on_unbounded(last)) {
        return {SymEngine::null, SymEngine::null};
    }
    return {first, last};
}

std::vector<data_flow::Subset> indices(analysis::User& user, const LayoutAnalysis& mla) {
    std::vector<data_flow::Subset> result;
    auto* access_node = dynamic_cast<data_flow::AccessNode*>(user.element());
    if (access_node == nullptr) {
        for (auto& s : user.subsets()) {
            result.push_back(s);
        }
        return result;
    }
    auto& graph = access_node->get_parent();
    if (user.use() == analysis::Use::READ || user.use() == analysis::Use::VIEW) {
        for (auto& edge : graph.out_edges(*access_node)) {
            if (auto* acc = mla.access(edge)) {
                result.push_back(acc->min_subset);
            } else {
                result.push_back(edge.subset());
            }
        }
    } else if (user.use() == analysis::Use::WRITE || user.use() == analysis::Use::MOVE) {
        for (auto& edge : graph.in_edges(*access_node)) {
            if (auto* acc = mla.access(edge)) {
                result.push_back(acc->min_subset);
            } else {
                result.push_back(edge.subset());
            }
        }
    }
    return result;
}

bool mixed_widths(analysis::AnalysisManager& analysis_manager, const std::string& container) {
    const types::IType* first = nullptr;
    for (auto* user : analysis_manager.get<analysis::Users>().uses(container)) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(user->element());
        if (access == nullptr) {
            continue;
        }
        auto& graph = access->get_parent();
        std::vector<const data_flow::Memlet*> memlets;
        for (auto& memlet : graph.in_edges(*access)) {
            memlets.push_back(&memlet);
        }
        for (auto& memlet : graph.out_edges(*access)) {
            memlets.push_back(&memlet);
        }
        for (auto* memlet : memlets) {
            const data_flow::DataFlowNode* side = nullptr;
            switch (memlet->type()) {
                case data_flow::MemletType::Computational: {
                    bool write = dynamic_cast<const data_flow::AccessNode*>(&memlet->src()) == nullptr;
                    side = write ? &memlet->dst() : &memlet->src();
                    auto* library =
                        dynamic_cast<const data_flow::LibraryNode*>(write ? &memlet->src() : &memlet->dst());
                    if (library ? library->is_type_agnostic() : memlet->subset().empty()) {
                        // A tasklet using the pointer (or the whole value) addresses no element.
                        side = nullptr;
                    }
                    break;
                }
                case data_flow::MemletType::Dereference_Src:
                    side = &memlet->src();
                    break;
                case data_flow::MemletType::Dereference_Dst:
                    side = &memlet->dst();
                    break;
                default:
                    break;
            }
            if (side != access) {
                continue;
            }
            auto& base_type = memlet->base_type();
            if (auto* pointer = dynamic_cast<const types::Pointer*>(&base_type);
                pointer && !pointer->has_pointee_type()) {
                continue;
            }
            auto& leaf = types::peel_to_innermost_element(base_type);
            if (leaf.type_id() == types::TypeID::Scalar && leaf.primitive_type() == types::PrimitiveType::Void) {
                continue;
            }
            if (first == nullptr) {
                first = &leaf;
            } else if (!types::width_compatible(*first, leaf)) {
                return true;
            }
        }
    }
    return false;
}

} // namespace memory
} // namespace sdfg
