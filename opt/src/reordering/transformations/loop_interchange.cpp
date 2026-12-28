#include "sdfg/reordering/transformations/loop_interchange.h"

#include <functional>
#include <optional>

#include "docc/symbolic/loops/projections.h"
#include "sdfg/analysis/assumptions_analysis.h"
#include "sdfg/exceptions.h"
#include "sdfg/reordering/analysis/loop_carried_dependency_analysis.h"
#include "sdfg/structured_control_flow/for.h"
#include "sdfg/structured_control_flow/reduce.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/types/scalar.h"

namespace sdfg {
namespace reordering {
namespace transformations {

using NonNegProof = std::function<bool(const symbolic::Expression&)>;

static std::optional<::sdfg::loops::LoopSwap> dependent_interchange(
    structured_control_flow::StructuredLoop& outer_loop,
    structured_control_flow::StructuredLoop& inner_loop,
    const NonNegProof& nonneg
) {
    auto projected = ::docc::symbolic::loops::interchange_dependent_domains(
        {outer_loop.indvar(), outer_loop.init(), outer_loop.condition(), outer_loop.update()},
        {inner_loop.indvar(), inner_loop.init(), inner_loop.condition(), inner_loop.update()},
        nonneg
    );
    if (!projected) {
        return std::nullopt;
    }
    return ::sdfg::loops::LoopSwap{
        outer_loop,
        inner_loop,
        {projected->new_outer.init, projected->new_outer.condition, projected->new_outer.update},
        {projected->new_inner.init, projected->new_inner.condition, projected->new_inner.update}
    };
}

LoopInterchange::LoopInterchange(
    structured_control_flow::StructuredLoop& outer_loop, structured_control_flow::StructuredLoop& inner_loop
)
    : outer_loop_(outer_loop), inner_loop_(inner_loop) {

      };

// Non-negativity under the assumptions of the inner loop body, where both indvars are bounded.
static NonNegProof
nonneg_proof(analysis::AnalysisManager* analysis_manager, structured_control_flow::StructuredLoop& inner_loop) {
    if (analysis_manager == nullptr) {
        return {};
    }
    auto& assumptions_analysis = analysis_manager->get<analysis::AssumptionsAnalysis>();
    const auto& assumptions = assumptions_analysis.get(inner_loop.root(), true);
    const auto& parameters = assumptions_analysis.parameters();
    return [&assumptions, &parameters](const symbolic::Expression& expr) {
        return symbolic::is_nonneg(expr, parameters, assumptions, true);
    };
}

std::string LoopInterchange::name() const {
    return "LoopInterchange";
};

// Build the loop headers shared by footprint preview and apply without mutating the graph.
::sdfg::loops::LoopSwap LoopInterchange::proposal(analysis::AnalysisManager* analysis_manager) const {
    ::sdfg::loops::LoopSwap result{
        outer_loop_,
        inner_loop_,
        {inner_loop_.init(), inner_loop_.condition(), inner_loop_.update()},
        {outer_loop_.init(), outer_loop_.condition(), outer_loop_.update()}
    };
    bool dependent = symbolic::uses(inner_loop_.init(), outer_loop_.indvar()) ||
                     symbolic::uses(inner_loop_.condition(), outer_loop_.indvar());
    if (!dependent) {
        return result;
    }

    auto projected = dependent_interchange(outer_loop_, inner_loop_, nonneg_proof(analysis_manager, inner_loop_));
    if (!projected) {
        throw InvalidSDFGException("LoopInterchange: unsupported dependent-bound proposal");
    }
    return *projected;
}

bool LoopInterchange::can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& outer_indvar = this->outer_loop_.indvar();

    // Check if inner bounds depend on outer loop
    auto inner_loop_init = this->inner_loop_.init();
    auto inner_loop_condition = this->inner_loop_.condition();
    auto inner_loop_update = this->inner_loop_.update();

    // Inner update must never depend on outer
    if (symbolic::uses(inner_loop_update, outer_indvar->get_name())) {
        return false;
    }

    bool inner_depends_on_outer = symbolic::uses(inner_loop_init, outer_indvar->get_name()) ||
                                  symbolic::uses(inner_loop_condition, outer_indvar->get_name());

    if (inner_depends_on_outer) {
        // Fourier-Motzkin elimination: only For-For
        if (dyn_cast<structured_control_flow::Map*>(&outer_loop_) ||
            dyn_cast<structured_control_flow::Map*>(&inner_loop_)) {
            return false;
        }
        if (!dependent_interchange(outer_loop_, inner_loop_, nonneg_proof(&analysis_manager, inner_loop_))) {
            return false;
        }
    }

    // Criterion: Outer loop must not have any outer blocks
    if (outer_loop_.root().size() != 1) {
        return false;
    }
    if (&outer_loop_.root().at(0) != &inner_loop_) {
        return false;
    }

    // Criterion: Any of both loops is a map
    if (dyn_cast<structured_control_flow::Map*>(&outer_loop_) ||
        dyn_cast<structured_control_flow::Map*>(&inner_loop_)) {
        return reduction_buffers_supported(analysis_manager);
    }

    auto& users_analysis = analysis_manager.get<analysis::Users>();
    analysis::UsersView body_users(users_analysis, inner_loop_.root());
    if (!body_users.views().empty() || !body_users.moves().empty()) {
        // Views and moves may have complex semantics that we don't handle yet
        return false;
    }

    // For-For: check legality using dependence delta sets
    auto& lcd = analysis_manager.get<reordering::LoopCarriedDependencyAnalysis>();

    if (!lcd.available(outer_loop_) || !lcd.available(inner_loop_)) {
        return false;
    }

    std::string outer_indvar_name = outer_loop_.indvar()->get_name();
    std::string inner_indvar_name = inner_loop_.indvar()->get_name();

    // Pairs carried by the inner loop share the outer iteration, whose relative order interchange preserves.
    // Pairs carried by the outer loop (d_outer > 0) stay ordered iff d_inner >= 0.
    auto& outer_pairs = lcd.pairs(outer_loop_);

    std::unordered_set<std::string> flow_containers;
    for (auto& pair : outer_pairs) {
        if (pair.type == LOOP_CARRIED_DEPENDENCY_READ_WRITE) {
            flow_containers.insert(pair.writer->container());
        }
    }
    // Scalar temporaries without carried flow that are dead after the nest can be privatized.
    auto locals = users_analysis.locals(outer_loop_);
    auto is_private_scalar = [&](const std::string& container) {
        return !flow_containers.count(container) && locals.count(container) &&
               builder.subject().kind(container) == types::TypeID::Scalar;
    };
    // Reductions are associative and commutative, so any iteration order is valid.
    auto is_reduction = [&](const std::string& container) {
        for (auto& reduction : lcd.reductions(outer_loop_)) {
            if (reduction.container == container) {
                return true;
            }
        }
        // The outer body is exactly the inner loop, so an inner Reduce's accumulator is reduced over the whole nest.
        if (auto* reduce = dyn_cast<structured_control_flow::Reduce*>(&inner_loop_)) {
            for (auto& reduction : reduce->reductions()) {
                if (reduction.container == container) {
                    return true;
                }
            }
        }
        return false;
    };

    for (auto& pair : outer_pairs) {
        const auto& container = pair.writer->container();
        if (container == outer_indvar_name || container == inner_indvar_name) {
            continue;
        }
        auto& deltas = pair.deltas;
        if (deltas.empty) {
            continue;
        }
        if (is_reduction(container) || is_private_scalar(container)) {
            continue;
        }
        if (!symbolic::maps::distance_is_nonnegative(deltas, inner_indvar_name)) {
            return false;
        }
    }

    return reduction_buffers_supported(analysis_manager);
};

// Check affected GPU owners against the proposed nesting before changing the live graph.
bool LoopInterchange::reduction_buffers_supported(analysis::AnalysisManager& analysis_manager) const {
    auto& buffers = analysis_manager.get<tiles::ReductionBufferAnalysis>();
    if (buffers.affected_reductions(outer_loop_).empty()) {
        return true;
    }
    try {
        return buffers.supports_interchange(proposal(&analysis_manager));
    } catch (const InvalidSDFGException&) {
        return false;
    }
}

void LoopInterchange::apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    if (!reduction_buffers_supported(analysis_manager)) {
        throw InvalidSDFGException("LoopInterchange: proposed GPU reduction buffers are not representable");
    }
    auto& outer_scope = static_cast<structured_control_flow::Sequence&>(*outer_loop_.get_parent());
    auto& inner_scope = outer_loop_.root();

    int index = outer_scope.index(this->outer_loop_);

    // Add new outer and inner loops
    structured_control_flow::StructuredLoop* new_outer_loop = nullptr;
    structured_control_flow::StructuredLoop* new_inner_loop = nullptr;

    auto* inner_map = dyn_cast<structured_control_flow::Map*>(&inner_loop_);
    auto* outer_map = dyn_cast<structured_control_flow::Map*>(&outer_loop_);
    auto* inner_reduce = dyn_cast<structured_control_flow::Reduce*>(&inner_loop_);
    auto* outer_reduce = dyn_cast<structured_control_flow::Reduce*>(&outer_loop_);

    const auto geometry = proposal(&analysis_manager);

    bool dependent = !inner_map && !outer_map &&
                     (symbolic::uses(inner_loop_.init(), outer_loop_.indvar()->get_name()) ||
                      symbolic::uses(inner_loop_.condition(), outer_loop_.indvar()->get_name()));

    if (dependent) {
        auto outer_indvar = outer_loop_.indvar();
        auto inner_indvar = inner_loop_.indvar();
        auto new_outer_init = geometry.new_outer.init;
        auto new_outer_cond = geometry.new_outer.condition;
        auto new_inner_init = geometry.new_inner.init;
        auto new_inner_cond = geometry.new_inner.condition;

        if (inner_reduce) {
            new_outer_loop = &builder.add_reduce_after(
                outer_scope,
                this->outer_loop_,
                inner_indvar,
                new_outer_cond,
                new_outer_init,
                this->inner_loop_.update(),
                inner_reduce->reductions(),
                this->inner_loop_.schedule_type(),
                this->inner_loop_.debug_info()
            );
        } else {
            new_outer_loop = &builder.add_for_after(
                outer_scope,
                this->outer_loop_,
                inner_indvar,
                new_outer_cond,
                new_outer_init,
                this->inner_loop_.update(),
                this->inner_loop_.debug_info()
            );
        }

        if (outer_reduce) {
            new_inner_loop = &builder.add_reduce_after(
                inner_scope,
                this->inner_loop_,
                outer_indvar,
                new_inner_cond,
                new_inner_init,
                this->outer_loop_.update(),
                outer_reduce->reductions(),
                this->outer_loop_.schedule_type(),
                this->outer_loop_.debug_info()
            );
        } else {
            new_inner_loop = &builder.add_for_after(
                inner_scope,
                this->inner_loop_,
                outer_indvar,
                new_inner_cond,
                new_inner_init,
                this->outer_loop_.update(),
                this->outer_loop_.debug_info()
            );
        }
    } else {
        // Standard case: just swap loop headers
        if (inner_map) {
            new_outer_loop = &builder.add_map_after(
                outer_scope,
                this->outer_loop_,
                inner_map->indvar(),
                inner_map->condition(),
                inner_map->init(),
                inner_map->update(),
                inner_map->schedule_type(),
                this->inner_loop_.debug_info()
            );
        } else if (inner_reduce) {
            new_outer_loop = &builder.add_reduce_after(
                outer_scope,
                this->outer_loop_,
                this->inner_loop_.indvar(),
                this->inner_loop_.condition(),
                this->inner_loop_.init(),
                this->inner_loop_.update(),
                inner_reduce->reductions(),
                this->inner_loop_.schedule_type(),
                this->inner_loop_.debug_info()
            );
        } else {
            new_outer_loop = &builder.add_for_after(
                outer_scope,
                this->outer_loop_,
                this->inner_loop_.indvar(),
                this->inner_loop_.condition(),
                this->inner_loop_.init(),
                this->inner_loop_.update(),
                this->inner_loop_.debug_info()
            );
        }

        if (outer_map) {
            new_inner_loop = &builder.add_map_after(
                inner_scope,
                this->inner_loop_,
                outer_map->indvar(),
                outer_map->condition(),
                outer_map->init(),
                outer_map->update(),
                outer_map->schedule_type(),
                this->outer_loop_.debug_info()
            );
        } else if (outer_reduce) {
            new_inner_loop = &builder.add_reduce_after(
                inner_scope,
                this->inner_loop_,
                this->outer_loop_.indvar(),
                this->outer_loop_.condition(),
                this->outer_loop_.init(),
                this->outer_loop_.update(),
                outer_reduce->reductions(),
                this->outer_loop_.schedule_type(),
                this->outer_loop_.debug_info()
            );
        } else {
            new_inner_loop = &builder.add_for_after(
                inner_scope,
                this->inner_loop_,
                this->outer_loop_.indvar(),
                this->outer_loop_.condition(),
                this->outer_loop_.init(),
                this->outer_loop_.update(),
                this->outer_loop_.debug_info()
            );
        }
    }

    // Schedules travel with the loop headers, but nest annotations describe the nest and stay on its outermost loop.
    {
        auto outer_schedule = new_outer_loop->schedule_type();
        structured_control_flow::ScheduleType_NestAnnotations::strip(outer_schedule);
        structured_control_flow::ScheduleType_NestAnnotations::copy(this->outer_loop_.schedule_type(), outer_schedule);
        builder.update_schedule_type(*new_outer_loop, outer_schedule, false);

        auto inner_schedule = new_inner_loop->schedule_type();
        structured_control_flow::ScheduleType_NestAnnotations::strip(inner_schedule);
        structured_control_flow::ScheduleType_NestAnnotations::copy(this->inner_loop_.schedule_type(), inner_schedule);
        builder.update_schedule_type(*new_inner_loop, inner_schedule, false);
    }

    // Insert inner loop body into new inner loop
    builder.move_children(this->inner_loop_.root(), new_inner_loop->root());

    // Insert outer loop body into new outer loop
    builder.move_children(this->outer_loop_.root(), new_outer_loop->root());

    // Remove old loops
    builder.remove_child(new_outer_loop->root(), 0);
    builder.remove_child(outer_scope, index);

    // The new loops took the old ones' place and hold all that changed.
    analysis_manager.invalidate_all(*new_outer_loop);
    applied_ = true;
    new_outer_loop_ = new_outer_loop;
    new_inner_loop_ = new_inner_loop;
};

void LoopInterchange::to_json(nlohmann::json& j) const {
    j["transformation_type"] = this->name();
    j["parameters"] = nlohmann::json::object();

    serializer::JSONSerializer ser_flat(false);
    j["subgraph"] = nlohmann::json::object();
    j["subgraph"]["0"] = nlohmann::json::object();
    ser_flat.serialize_node(j["subgraph"]["0"], this->outer_loop_);

    j["subgraph"]["1"] = nlohmann::json::object();
    ser_flat.serialize_node(j["subgraph"]["1"], this->inner_loop_);
};

LoopInterchange LoopInterchange::from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) {
    auto outer_loop_id = desc["subgraph"]["0"]["element_id"].get<size_t>();
    auto inner_loop_id = desc["subgraph"]["1"]["element_id"].get<size_t>();
    auto outer_element = builder.find_element_by_id(outer_loop_id);
    auto inner_element = builder.find_element_by_id(inner_loop_id);
    if (outer_element == nullptr) {
        throw ::sdfg::transformations::InvalidTransformationDescriptionException(
            "Element with ID " + std::to_string(outer_loop_id) + " not found."
        );
    }
    if (inner_element == nullptr) {
        throw ::sdfg::transformations::InvalidTransformationDescriptionException(
            "Element with ID " + std::to_string(inner_loop_id) + " not found."
        );
    }
    auto outer_loop = dyn_cast<structured_control_flow::StructuredLoop*>(outer_element);
    if (outer_loop == nullptr) {
        throw ::sdfg::transformations::InvalidTransformationDescriptionException(
            "Element with ID " + std::to_string(outer_loop_id) + " is not a StructuredLoop."
        );
    }
    auto inner_loop = dyn_cast<structured_control_flow::StructuredLoop*>(inner_element);
    if (inner_loop == nullptr) {
        throw ::sdfg::transformations::InvalidTransformationDescriptionException(
            "Element with ID " + std::to_string(inner_loop_id) + " is not a StructuredLoop."
        );
    }

    return LoopInterchange(*outer_loop, *inner_loop);
};

structured_control_flow::StructuredLoop* LoopInterchange::new_outer_loop() const {
    if (!applied_) {
        throw ::sdfg::transformations::
            InvalidTransformationDescriptionException("Transformation has not been applied yet.");
    }
    return new_outer_loop_;
};

structured_control_flow::StructuredLoop* LoopInterchange::new_inner_loop() const {
    if (!applied_) {
        throw ::sdfg::transformations::
            InvalidTransformationDescriptionException("Transformation has not been applied yet.");
    }
    return new_inner_loop_;
};

} // namespace transformations
} // namespace reordering
} // namespace sdfg
