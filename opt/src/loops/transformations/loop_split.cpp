#include "sdfg/loops/transformations/loop_split.h"

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/deepcopy/structured_sdfg_deep_copy.h"
#include "sdfg/structured_control_flow/for.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/symbolic/symbolic.h"

namespace sdfg {
namespace loops {
namespace transformations {

LoopSplit::LoopSplit(structured_control_flow::StructuredLoop& loop, const symbolic::Expression& split_point)
    : loop_(loop), split_point_(split_point) {};

std::string LoopSplit::name() const {
    return "LoopSplit";
};

bool LoopSplit::can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    // split_point must not be null
    if (split_point_ == SymEngine::null) {
        return false;
    }

    // Loop must have a canonical bound (well-formed upper bound)
    auto bound = loop_.canonical_bound();
    if (bound == SymEngine::null) {
        return false;
    }

    // A strided loop splits on its grid only: the second loop starts at an iteration of the original.
    if (!loop_.is_contiguous()) {
        auto stride = loop_.stride();
        auto offset = symbolic::expand(symbolic::sub(split_point_, loop_.init()));
        if (stride == SymEngine::null || !SymEngine::is_a<SymEngine::Integer>(*offset)) {
            return false;
        }
        auto step = stride->as_int();
        auto distance = SymEngine::down_cast<const SymEngine::Integer&>(*offset).as_int();
        if (step <= 0 || distance % step != 0) {
            return false;
        }
    }

    return true;
};

void LoopSplit::apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();

    auto indvar = loop_.indvar();
    auto condition = loop_.condition();
    auto init = loop_.init();
    auto update = loop_.update();
    auto bound = loop_.canonical_bound();

    // Get parent scope
    auto parent = static_cast<structured_control_flow::Sequence*>(loop_.get_parent());

    // Create the first loop (before the original): for (i = init; i < split_point && original_cond; i++)
    //
    // We conjoin the original loop condition so that downstream symbolic
    // analysis (assumptions, MLA delinearization) sees the FULL bound on the
    // in-panel iteration space, not just the split point. Without this, when
    // `split_point` may exceed the original upper bound (a runtime-dependent
    // case), the in-panel loop's effective range would be unrepresentable in
    // the symbolic model.
    auto first_condition = symbolic::And(symbolic::Lt(indvar, split_point_), condition);

    structured_control_flow::StructuredLoop* first_loop = nullptr;
    if (auto map = dyn_cast<structured_control_flow::Map*>(&loop_)) {
        first_loop = &builder.add_map_before(
            *parent, loop_, indvar, first_condition, init, update, map->schedule_type(), loop_.debug_info()
        );
    } else if (auto reduce = dyn_cast<structured_control_flow::Reduce*>(&loop_)) {
        first_loop = &builder.add_reduce_before(
            *parent,
            loop_,
            indvar,
            first_condition,
            init,
            update,
            reduce->reductions(),
            reduce->schedule_type(),
            loop_.debug_info()
        );
    } else {
        first_loop = &builder.add_for_before(*parent, loop_, indvar, first_condition, init, update, loop_.debug_info());
    }

    // Deep copy the original loop body into the first loop
    deepcopy::StructuredSDFGDeepCopy deep_copy(builder, first_loop->root(), loop_.root());
    deep_copy.insert();

    // Give the first loop a fresh induction variable (to avoid name collision)
    std::string new_indvar_name = builder.find_new_name(indvar->get_name());
    builder.copy_container(sdfg, indvar->get_name(), ContainerRole::Transient, new_indvar_name);
    first_loop->replace(indvar, symbolic::symbol(new_indvar_name));

    // Update the original loop to start at split_point: for (i = split_point; i < bound; i++)
    builder.update_loop(loop_, indvar, condition, split_point_, update);

    analysis_manager.invalidate_all();
};

void LoopSplit::to_json(nlohmann::json& j) const {
    j["transformation_type"] = this->name();
    j["parameters"] = nlohmann::json::object();
    j["parameters"] = {{"split_point", split_point_->__str__()}};

    serializer::JSONSerializer ser_flat(false);
    j["subgraph"] = nlohmann::json::object();
    j["subgraph"]["0"] = nlohmann::json::object();
    ser_flat.serialize_node(j["subgraph"]["0"], loop_);
};

LoopSplit LoopSplit::from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) {
    auto loop_id = desc["subgraph"]["0"]["element_id"].get<size_t>();
    auto split_point_str = desc["parameters"]["split_point"].get<std::string>();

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

    auto split_point = symbolic::parse(split_point_str);
    return LoopSplit(*loop, split_point);
};

} // namespace transformations
} // namespace loops
} // namespace sdfg
