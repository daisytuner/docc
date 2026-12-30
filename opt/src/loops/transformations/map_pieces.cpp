#include "sdfg/loops/transformations/map_pieces.h"

#include "docc/symbolic/expressions/pieces.h"
#include "docc/symbolic/loops/pieces.h"
#include "sdfg/analysis/analysis.h"
#include "sdfg/analysis/users.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/deepcopy/structured_sdfg_deep_copy.h"
#include "sdfg/loops/transformations/loop_shift.h"
#include "sdfg/structured_control_flow/if_else.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/symbolic/symbolic.h"

namespace sdfg {
namespace loops {
namespace transformations {

namespace {

/// The loops nested in @p node, depth first.
void nested_loops(
    structured_control_flow::ControlFlowNode& node, std::vector<structured_control_flow::StructuredLoop*>& loops
) {
    if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
        loops.push_back(loop);
        nested_loops(loop->root(), loops);
    } else if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t i = 0; i < sequence->size(); ++i) {
            nested_loops(sequence->at(i), loops);
        }
    } else if (auto* branches = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
        for (size_t i = 0; i < branches->size(); ++i) {
            nested_loops(branches->at(i).first, loops);
        }
    }
}

bool unmodified(const analysis::UsersView& users, const std::string& name) {
    return users.writes(name).empty() && users.views(name).empty() && users.moves(name).empty();
}

} // namespace

MapPieces::MapPieces(structured_control_flow::Map& map) : map_(map) {
}

std::vector<std::pair<int64_t, int64_t>> MapPieces::ranges() const {
    std::vector<std::pair<int64_t, int64_t>> result;
    for (auto& piece : pieces_) {
        result.push_back({piece.first, piece.end});
    }
    return result;
}

symbolic::Expression MapPieces::
    resolve(const symbolic::Expression& expression, const symbolic::Symbol& counter, int64_t value) {
    return ::docc::symbolic::expressions::resolve_min_max_at(expression, counter, value).expression;
}

std::string MapPieces::name() const {
    return "MapPieces";
}

bool MapPieces::can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    pieces_.clear();
    if (map_.root().size() == 0) {
        return false;
    }
    auto& users = analysis_manager.get<analysis::Users>();
    analysis::UsersView body_users(users, map_.root());
    const auto& counter_name = map_.indvar()->get_name();
    if (!unmodified(body_users, counter_name)) {
        return false;
    }
    std::vector<structured_control_flow::StructuredLoop*> loops;
    nested_loops(map_.root(), loops);
    if (loops.empty()) {
        return false;
    }
    std::vector<symbolic::Expression> expressions;
    for (auto* loop : loops) {
        expressions.push_back(loop->init());
        auto stride = loop->stride();
        analysis::UsersView loop_users(users, loop->root());
        bool invariant = true;
        for (const auto& atom : symbolic::atoms(loop->condition())) {
            if (!symbolic::eq(atom, loop->indvar()) && !unmodified(loop_users, atom->get_name())) {
                invariant = false;
                break;
            }
        }
        invariant = invariant && unmodified(loop_users, loop->indvar()->get_name());
        auto bound = invariant ? loop->canonical_bound() : symbolic::Expression{};
        expressions.push_back(
            !stride.is_null() && stride->as_int() > 0 && !bound.is_null() ? symbolic::Lt(loop->indvar(), bound)
                                                                          : loop->condition()
        );
    }
    constexpr size_t max_iterations = 65536;
    auto partitions = ::docc::symbolic::loops::partition_by_expressions(
        {map_.indvar(), map_.init(), map_.condition(), map_.update()}, expressions, max_iterations
    );
    if (!partitions) {
        return false;
    }
    for (const auto& partition : *partitions) {
        Piece piece{partition.first, partition.end, {}};
        for (size_t i = 0; i < loops.size(); ++i) {
            piece.bounds.push_back(
                {partition.expressions[2 * i].expression,
                 SymEngine::rcp_static_cast<const SymEngine::Boolean>(partition.expressions[2 * i + 1].expression)}
            );
        }
        pieces_.push_back(std::move(piece));
    }
    return pieces_.size() > 1;
}

void MapPieces::apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    if (!can_be_applied(builder, analysis_manager)) {
        throw InvalidSDFGException("MapPieces: not applicable");
    }
    auto& root = map_.root();
    auto counter = map_.indvar();
    auto debug_info = map_.debug_info();
    size_t children = root.size();
    // The transients only the body uses, which each piece's copy takes containers of its own for.
    auto& sdfg = builder.subject();
    auto& users = analysis_manager.get<analysis::Users>();
    std::vector<structured_control_flow::StructuredLoop*> original_loops;
    nested_loops(root, original_loops);
    std::vector<bool> shift_safe;
    for (auto* loop : original_loops) {
        analysis::UsersView body_users(users, loop->root());
        bool invariant = unmodified(body_users, loop->indvar()->get_name());
        for (const auto& atom : symbolic::atoms(loop->init())) {
            invariant = invariant && !symbolic::eq(atom, loop->indvar()) && unmodified(body_users, atom->get_name());
        }
        shift_safe.push_back(invariant);
    }
    std::vector<std::string> locals;
    for (auto& container : users.locals(root)) {
        if (sdfg.is_transient(container) && container != counter->get_name()) {
            locals.push_back(container);
        }
    }
    auto& branches = builder.add_if_else(root, debug_info);
    std::vector<structured_control_flow::Sequence*> bodies;
    for (auto& piece : pieces_) {
        auto condition = symbolic::
            And(symbolic::Le(symbolic::integer(piece.first), counter),
                symbolic::Lt(counter, symbolic::integer(piece.end)));
        bodies.push_back(&builder.add_case(branches, condition, debug_info));
    }
    // The first piece takes the body, the others copies of it.
    for (size_t k = 0; k < children; ++k) {
        builder.move_child(root, 0, *bodies.front());
    }
    for (size_t p = 1; p < bodies.size(); ++p) {
        deepcopy::StructuredSDFGDeepCopy(builder, *bodies[p], *bodies.front()).insert();
    }
    for (size_t p = 0; p < bodies.size(); ++p) {
        std::vector<structured_control_flow::StructuredLoop*> loops;
        nested_loops(*bodies[p], loops);
        auto& bounds = pieces_[p].bounds;
        if (loops.size() != bounds.size()) {
            throw InvalidSDFGException("MapPieces: copied body has a different loop structure");
        }
        for (size_t l = 0; l < loops.size(); ++l) {
            builder.update_loop(*loops[l], loops[l]->indvar(), bounds[l].second, bounds[l].first, loops[l]->update());
        }
        // A piece of one iteration runs at its counter's value.
        if (pieces_[p].end == pieces_[p].first + map_.stride()->as_int()) {
            bodies[p]->replace(counter, symbolic::integer(pieces_[p].first));
        }
        // Maps of unit stride count from zero, their bodies reading the counter shifted by the start, as targets that
        // run a piece's maps as fixed tasks need.
        for (size_t l = 0; l < loops.size(); ++l) {
            auto* loop = loops[l];
            auto* map = dynamic_cast<structured_control_flow::Map*>(loop);
            auto start = loop->init();
            if (!shift_safe[l] || !map || symbolic::eq(start, symbolic::zero()) || loop->stride().is_null() ||
                loop->stride()->as_int() != 1 || !SymEngine::is_a<SymEngine::StrictLessThan>(*loop->condition())) {
                continue;
            }
            auto& bound = SymEngine::down_cast<const SymEngine::StrictLessThan&>(*loop->condition());
            if (!symbolic::eq(bound.get_arg1(), loop->indvar()) || symbolic::uses(bound.get_arg2(), loop->indvar())) {
                continue;
            }
            auto indvar = loop->indvar();
            auto shifted_bound = symbolic::sub(bound.get_arg2(), start);
            LoopShift shift(*loop);
            if (shift.can_be_applied(builder, analysis_manager)) {
                shift.apply(builder, analysis_manager);
                builder
                    .update_loop(*loop, indvar, symbolic::Lt(indvar, shifted_bound), symbolic::zero(), loop->update());
            }
        }
        if (p > 0) {
            for (auto& container : locals) {
                auto renamed = builder.find_new_name(container + "_piece");
                builder.copy_container(sdfg, container, ContainerRole::Transient, renamed);
                bodies[p]->replace(symbolic::symbol(container), symbolic::symbol(renamed));
            }
        }
    }
    analysis_manager.invalidate_all();
}

void MapPieces::to_json(nlohmann::json& j) const {
    j["transformation_type"] = this->name();
    j["parameters"] = nlohmann::json::object();
    j["subgraph"] = {{"0", {{"element_id", map_.element_id()}, {"type", "map"}}}};
}

MapPieces MapPieces::from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) {
    auto id = desc["subgraph"]["0"]["element_id"].get<size_t>();
    auto* map = dynamic_cast<structured_control_flow::Map*>(builder.find_element_by_id(id));
    if (map == nullptr) {
        throw ::sdfg::transformations::
            InvalidTransformationDescriptionException("Element with ID " + std::to_string(id) + " is not a map.");
    }
    return MapPieces(*map);
}

} // namespace transformations
} // namespace loops
} // namespace sdfg
