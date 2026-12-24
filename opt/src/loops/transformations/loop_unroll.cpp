#include "sdfg/loops/transformations/loop_unroll.h"

#include <set>
#include <string>
#include <unordered_map>

#include "sdfg/analysis/users.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/deepcopy/structured_sdfg_deep_copy.h"
#include "sdfg/memory/reaching_definitions.h"
#include "sdfg/serializer/json_serializer.h"
#include "sdfg/structured_control_flow/if_else.h"
#include "sdfg/structured_control_flow/while.h"
#include "sdfg/visitor/for_each.h"

namespace sdfg {
namespace loops {
namespace transformations {

namespace {

/// The counters of the structured loops inside @p node.
void nested_counters(structured_control_flow::ControlFlowNode& node, std::set<std::string>& counters) {
    if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t i = 0; i < sequence->size(); ++i) {
            nested_counters(sequence->at(i), counters);
        }
    } else if (auto* if_else = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
        for (size_t i = 0; i < if_else->size(); ++i) {
            nested_counters(if_else->at(i).first, counters);
        }
    } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
        counters.insert(loop->indvar()->get_name());
        nested_counters(loop->root(), counters);
    } else if (auto* loop = dynamic_cast<structured_control_flow::While*>(&node)) {
        nested_counters(loop->root(), counters);
    }
}

std::optional<int64_t> trip_count(structured_control_flow::StructuredLoop& loop) {
    auto iterations = symbolic::expand(loop.num_iterations());
    if (iterations.is_null() || !SymEngine::is_a<SymEngine::Integer>(*iterations)) {
        return std::nullopt;
    }
    return SymEngine::down_cast<const SymEngine::Integer&>(*iterations).as_int();
}

} // namespace

LoopUnroll::LoopUnroll(structured_control_flow::StructuredLoop& loop, bool privatize)
    : loop_(loop), privatize_(privatize) {
}

std::string LoopUnroll::name() const {
    return "LoopUnroll";
}

bool LoopUnroll::can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto count = trip_count(loop_);
    if (!count || *count < 1 || !dynamic_cast<structured_control_flow::Sequence*>(loop_.get_parent())) {
        return false;
    }
    return true;
}

void LoopUnroll::apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    auto& parent = static_cast<structured_control_flow::Sequence&>(*loop_.get_parent());
    auto count = *trip_count(loop_);
    auto indvar = loop_.indvar();
    auto& users = analysis_manager.get<analysis::Users>();
    analysis::UsersView body(users, loop_.root());
    analysis::UsersView whole(users, loop_);

    // Containers every copy but the first gets a fresh one of: the counters of loops inside, and, with privatize_,
    // the transients each iteration defines before it reads them.
    std::set<std::string> fresh;
    nested_counters(loop_.root(), fresh);
    if (privatize_) {
        auto& definitions = analysis_manager.get<memory::ReachingDefinitions>();
        for (auto& name : sdfg.containers()) {
            if (!sdfg.is_transient(name) || name == indvar->get_name() || fresh.contains(name)) {
                continue;
            }
            auto inside = body.uses(name).size();
            if (inside == 0 || inside != users.uses(name).size()) {
                continue;
            }
            bool own = true;
            for (auto* read : body.reads(name)) {
                auto writes = definitions.defined_by(*read);
                own &= !writes.empty();
                for (auto* write : writes) {
                    own &= !definitions.is_undefined_user(*write) && body.contains(*write) &&
                           users.dominates(*write, *read);
                }
            }
            if (own) {
                fresh.insert(name);
            }
        }
    }
    bool used_after = whole.uses(indvar->get_name()).size() != users.uses(indvar->get_name()).size();

    auto& counter_type = sdfg.scalar_type(indvar->get_name());
    auto value_at = [&](int64_t k) {
        return symbolic::expand(symbolic::add(loop_.init(), symbolic::mul(loop_.stride(), symbolic::integer(k))));
    };
    for (int64_t k = 0; k < count; ++k) {
        auto& copy = builder.add_sequence_before(parent, loop_, loop_.debug_info());
        deepcopy::StructuredSDFGDeepCopy(builder, copy, loop_.root()).insert();
        if (k > 0) {
            for (auto& name : fresh) {
                auto renamed = builder.find_new_name(name);
                builder.copy_container(sdfg, name, ContainerRole::Transient, renamed);
                copy.replace(symbolic::symbol(name), symbolic::symbol(renamed));
            }
        }
        auto value = value_at(k);
        // Reads of the counter as data become reads of a constant; replace only rewrites expressions.
        visitor::for_each_block(copy, [&](structured_control_flow::Block& block) {
            std::vector<data_flow::Memlet*> reads;
            for (auto& edge : block.dataflow().edges()) {
                auto source = dynamic_cast<const data_flow::AccessNode*>(&edge.src());
                if (source && !dynamic_cast<const data_flow::ConstantNode*>(source) &&
                    source->data() == indvar->get_name()) {
                    reads.push_back(&edge);
                }
            }
            for (auto* edge : reads) {
                builder.replace_memlet_src_with_constant(block, *edge, value->__str__(), counter_type);
            }
        });
        copy.replace(indvar, value);
        copies_.push_back(&copy);
    }
    if (used_after) {
        builder.add_assignments_after(parent, loop_, {{indvar, value_at(count)}}, loop_.debug_info());
    }
    builder.remove_child(parent, parent.index(loop_));
    analysis_manager.invalidate_all();
}

void LoopUnroll::to_json(nlohmann::json& j) const {
    j["transformation_type"] = this->name();
    j["parameters"] = {{"privatize", privatize_}};
    serializer::JSONSerializer serializer(false);
    j["subgraph"] = nlohmann::json::object();
    j["subgraph"]["0"] = nlohmann::json::object();
    serializer.serialize_node(j["subgraph"]["0"], loop_);
}

LoopUnroll LoopUnroll::from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) {
    auto loop_id = desc["subgraph"]["0"]["element_id"].get<size_t>();
    auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(builder.find_element_by_id(loop_id));
    if (!loop) {
        throw ::sdfg::transformations::InvalidTransformationDescriptionException(
            "Structured loop with ID " + std::to_string(loop_id) + " not found."
        );
    }
    bool privatize = desc.contains("parameters") && desc["parameters"].contains("privatize")
                         ? desc["parameters"]["privatize"].get<bool>()
                         : true;
    return LoopUnroll(*loop, privatize);
}

const std::vector<structured_control_flow::Sequence*>& LoopUnroll::copies() const {
    return copies_;
}

} // namespace transformations
} // namespace loops
} // namespace sdfg
