#include "sdfg/reordering/transformations/loop_distribute.h"

#include <memory>

#include "sdfg/analysis/users.h"
#include "sdfg/deepcopy/structured_sdfg_deep_copy.h"
#include "sdfg/memory/reaching_definitions.h"
#include "sdfg/reordering/analysis/loop_carried_dependency_analysis.h"
#include "sdfg/types/scalar.h"

namespace sdfg {
namespace reordering {
namespace transformations {

LoopDistribute::
    LoopDistribute(structured_control_flow::StructuredLoop& loop, structured_control_flow::ControlFlowNode& child)
    : loop_(loop), child_(child) {};

LoopDistribute::LoopDistribute(structured_control_flow::StructuredLoop& loop)
    : LoopDistribute(loop, loop.root().at(0)) {};

std::string LoopDistribute::name() const {
    return "LoopDistribute";
};

namespace {

// Walk parent_scope chain from `user`'s scope up; return true if `subtree` is
// reached. Mirrors LoopCarriedDependencyAnalysis::pairs_between's containment.
bool user_in_subtree(analysis::User* user, const structured_control_flow::ControlFlowNode& subtree) {
    if (user->element() == nullptr) {
        return false;
    }
    auto* scope = analysis::Users::scope(user);
    while (scope != nullptr) {
        if (scope == &subtree) {
            return true;
        }
        scope = scope->get_parent();
    }
    return false;
}

} // namespace

bool LoopDistribute::can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    // Criterion: Loop must have at least 2 children to distribute.
    auto& body = this->loop_.root();
    if (body.size() < 2) {
        return false;
    }

    // Criterion: child_ must be in loop body; record its index.
    size_t child_idx = body.size();
    for (size_t i = 0; i < body.size(); i++) {
        if (&body.at(i) == &this->child_) {
            child_idx = i;
            break;
        }
    }
    if (child_idx == body.size()) {
        return false;
    }

    // Criterion: subset-aware loop-carried dependence check.
    //
    // apply() performs an in-place 3-way split of `loop_` preserving program
    // order:
    //     prefix loop  : children [0 .. child_idx)
    //     center loop  : { child_ }   (the original loop_)
    //     suffix loop  : children (child_idx .. body.size())
    // Empty pieces are not materialized.
    //
    // For correctness we examine each loop-carried (writer, reader) pair from
    // LoopCarriedDependencyAnalysis. After the split, the body is partitioned
    // into THREE destination groups (prefix / center / suffix) — note that
    // siblings inside the same destination group remain inside ONE shared
    // loop body, so a (writer, reader) pair whose users land in the same
    // destination group is NOT cross-loop after distribution and survives
    // unchanged. Only pairs that straddle two distinct destination groups
    // get split apart.
    //
    // For pairs that straddle destination groups:
    //   - WAW pairs are always safe: program-order between groups is
    //     preserved, so the surviving last-writer to any cell is unchanged.
    //   - RAW pairs are safe iff writer and reader stay in the same group.
    //     A cross-group RAW would force the reader to see a different write
    //     after the groups are serialized.
    auto& lcd = analysis_manager.get<reordering::LoopCarriedDependencyAnalysis>();
    if (!lcd.available(this->loop_)) {
        return false;
    }

    auto indvar_name = this->loop_.indvar()->get_name();

    // Classify a user into its piece (direct child index in body) and from
    // there into its destination group: 0 = prefix, 1 = center, 2 = suffix.
    auto piece_of = [&](analysis::User* u) -> size_t {
        for (size_t i = 0; i < body.size(); i++) {
            if (user_in_subtree(u, body.at(i))) {
                return i;
            }
        }
        return body.size();
    };
    auto group_of = [&](size_t piece) -> int {
        if (piece == body.size()) {
            return -1;
        }
        if (piece < child_idx) {
            return 0; // prefix
        }
        if (piece == child_idx) {
            return 1; // center
        }
        return 2; // suffix
    };

    // (0) Pointers the body reassigns (moves), such as buffers swapped every iteration: which memory every later
    // use addresses depends on the iteration's value, which neither LCDA nor DDA track through views. All uses of
    // such a pointer must stay in one destination group.
    auto& users = analysis_manager.get<analysis::Users>();
    analysis::UsersView body_view(users, this->loop_.root());
    for (auto* move : body_view.moves()) {
        auto& container = move->container();
        int group = group_of(piece_of(move));
        for (auto* use : body_view.uses(container)) {
            if (group_of(piece_of(use)) != group) {
                return false;
            }
        }
    }

    // (0b) Writes whose footprint is unknown, such as a library node writing an array through the pointer it is
    // given: LCDA records no pairs for them, so they count as writing the whole container every iteration. All uses
    // of such a container must stay in the writer's destination group.
    for (auto* write : body_view.writes()) {
        auto& container = write->container();
        if (!write->subsets().empty() || dynamic_cast<const types::Scalar*>(&builder.subject().type(container))) {
            continue;
        }
        int group = group_of(piece_of(write));
        for (auto* use : body_view.uses(container)) {
            if (group_of(piece_of(use)) != group) {
                return false;
            }
        }
    }

    // (1) Cross-iteration loop-carried pairs (from LCDA).
    std::unordered_set<std::string> lc_containers;
    for (auto& pair : lcd.pairs(this->loop_)) {
        lc_containers.insert(pair.writer->container());
    }
    for (auto& pair : lcd.pairs(this->loop_)) {
        const std::string& container = pair.writer->container();
        if (container == indvar_name) {
            continue;
        }
        if (pair.deltas.empty) {
            continue; // defensive; pairs() should not store empties
        }

        size_t w_piece = piece_of(pair.writer);
        size_t r_piece = piece_of(pair.reader);
        if (w_piece == body.size() || r_piece == body.size()) {
            // User not localizable to a direct child piece -- be conservative.
            return false;
        }
        int w_group = group_of(w_piece);
        int r_group = group_of(r_piece);
        if (w_group == r_group) {
            continue; // intra-group, distribution preserves it
        }

        // Cross-group pair.
        if (pair.type == LoopCarriedDependency::LOOP_CARRIED_DEPENDENCY_WRITE_WRITE) {
            continue; // WAW always safe under program-order-preserving split
        }

        // Cross-group RAW: unsafe. After distribution the writer's piece runs
        // to completion across all iterations before the reader's piece, so
        // the reader sees a different (later) value than in the fused order.
        return false;
    }

    // (2) Intra-iteration cross-piece RAW on scalars (from DDA).
    //
    // LCDA captures only loop-carried (cross-iteration) flow. A reader that
    // is satisfied within the same iteration by a writer in a different piece
    // becomes loop-carried after distribution: the writer's piece runs all
    // iterations before the reader's piece.
    //
    // For array containers this is generally safe: if no LC pair exists on
    // the container the writer's per-iter footprint is disjoint, so the
    // intra-iter cell flow is preserved. If LC pairs DO exist on the array,
    // LCDA still distinguishes which specific (writer, reader) pairs flow
    // across iterations via delta-set computation, so the LC pass above
    // catches the unsafe ones.
    //
    // For SCALAR containers (empty subset) every access is to the same single
    // cell. If the scalar has any LC dependence in this loop (i.e. it is
    // overwritten / re-read across iters rather than being a loop-invariant
    // constant), an intra-iter cross-piece RAW becomes unsafe under
    // distribution: the reader's piece would see the writer's last-iteration
    // value instead of the matching iteration's value. DDA's reaching-defs
    // also drop these cross-piece reads from `ue_reads` (they are killed
    // intra-iter by the same-iter writer in the middle piece), so LCDA
    // never sees them as loop-carried -- we must catch them directly.
    // Only reads in the body matter, which only code in the loop defines: the loop's own DDA, computed only for such
    // a scalar, answers as the whole program's would.
    std::unique_ptr<memory::ReachingDefinitions> dda;
    for (auto* writer : body_view.writes()) {
        if (writer->container() == indvar_name) {
            continue;
        }
        if (lc_containers.find(writer->container()) == lc_containers.end()) {
            continue; // no LC dep on this container
        }
        if (!writer->subsets().empty()) {
            // Array-typed access: per-pair LC analysis above is precise enough.
            bool any_nonempty = false;
            for (auto& s : writer->subsets()) {
                if (!s.empty()) {
                    any_nonempty = true;
                    break;
                }
            }
            if (any_nonempty) {
                continue;
            }
        }
        size_t w_piece = piece_of(writer);
        if (w_piece == body.size()) {
            continue;
        }
        if (!dda) {
            dda = std::make_unique<memory::ReachingDefinitions>(builder.subject(), this->loop_);
            dda->run(analysis_manager);
        }
        for (auto* reader : dda->defines(*writer)) {
            size_t r_piece = piece_of(reader);
            if (r_piece == body.size()) {
                continue;
            }
            if (w_piece == r_piece) {
                continue;
            }
            int w_group = group_of(w_piece);
            int r_group = group_of(r_piece);
            if (w_group == r_group) {
                continue;
            }
            // Cross-group intra-iter scalar RAW: unsafe under distribution.
            return false;
        }
    }

    return true;
};

void LoopDistribute::apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();

    auto indvar = this->loop_.indvar();
    auto condition = this->loop_.condition();
    auto update = this->loop_.update();
    auto init = this->loop_.init();

    auto parent = static_cast<structured_control_flow::Sequence*>(this->loop_.get_parent());

    // The pieces of a Map are Maps with its schedule. Those of any other loop are sequential: its iterations may
    // depend on each other, and a Reduce's reductions describe its whole body.
    auto* map_stmt = dyn_cast<structured_control_flow::Map*>(&this->loop_);
    auto add_piece = [&](bool after) -> structured_control_flow::StructuredLoop& {
        auto& debug_info = this->loop_.debug_info();
        if (map_stmt) {
            auto& schedule_type = map_stmt->schedule_type();
            if (after) {
                return builder
                    .add_map_after(*parent, this->loop_, indvar, condition, init, update, schedule_type, debug_info);
            }
            return builder
                .add_map_before(*parent, this->loop_, indvar, condition, init, update, schedule_type, debug_info);
        }
        if (after) {
            return builder.add_for_after(*parent, this->loop_, indvar, condition, init, update, debug_info);
        }
        return builder.add_for_before(*parent, this->loop_, indvar, condition, init, update, debug_info);
    };

    auto& body = this->loop_.root();

    // Locate child_'s current index (guaranteed present by can_be_applied).
    size_t child_idx = body.size();
    for (size_t i = 0; i < body.size(); i++) {
        if (&body.at(i) == &this->child_) {
            child_idx = i;
            break;
        }
    }

    // Create suffix loop FIRST (added after `loop_`) so prefix creation does
    // not shift body indices we still need.
    if (child_idx + 1 < body.size()) {
        auto& suffix_loop = add_piece(true);
        // Move all children after child_ into the suffix loop, preserving
        // their relative order. Each move shifts subsequent indices down by 1.
        size_t to_move = body.size() - (child_idx + 1);
        for (size_t i = 0; i < to_move; i++) {
            builder.move_child(body, child_idx + 1, suffix_loop.root());
        }
        std::string suffix_indvar = builder.find_new_name(indvar->get_name());
        builder.copy_container(sdfg, indvar->get_name(), ContainerRole::Transient, suffix_indvar);
        suffix_loop.replace(indvar, symbolic::symbol(suffix_indvar));
    }

    // Create prefix loop (added before `loop_`).
    if (child_idx > 0) {
        auto& prefix_loop = add_piece(false);
        // Move all children before child_ into the prefix loop. Always move
        // child at index 0 since each move shifts subsequent indices down.
        for (size_t i = 0; i < child_idx; i++) {
            builder.move_child(body, 0, prefix_loop.root());
        }
        std::string prefix_indvar = builder.find_new_name(indvar->get_name());
        builder.copy_container(sdfg, indvar->get_name(), ContainerRole::Transient, prefix_indvar);
        prefix_loop.replace(indvar, symbolic::symbol(prefix_indvar));
    }

    // The new loops are siblings of the loop in its parent.
    analysis_manager.invalidate_all(*parent);
};

void LoopDistribute::to_json(nlohmann::json& j) const {
    j["transformation_type"] = this->name();
    j["parameters"] = nlohmann::json::object();

    serializer::JSONSerializer ser_flat(false);
    j["subgraph"] = nlohmann::json::object();
    j["subgraph"]["0"] = nlohmann::json::object();
    ser_flat.serialize_node(j["subgraph"]["0"], loop_);
};

LoopDistribute LoopDistribute::from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) {
    auto loop_id = desc["subgraph"]["0"]["element_id"].get<size_t>();
    auto element = builder.find_element_by_id(loop_id);
    if (element == nullptr) {
        throw ::sdfg::transformations::
            InvalidTransformationDescriptionException("Element with ID " + std::to_string(loop_id) + " not found.");
    }
    auto loop = dyn_cast<structured_control_flow::StructuredLoop*>(element);
    if (loop == nullptr) {
        throw ::sdfg::transformations::InvalidTransformationDescriptionException(
            "Element with ID " + std::to_string(loop_id) + " is not a StructuredLoop."
        );
    }

    return LoopDistribute(*loop);
};

} // namespace transformations
} // namespace reordering
} // namespace sdfg
