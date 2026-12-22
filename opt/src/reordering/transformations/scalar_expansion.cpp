#include "sdfg/reordering/transformations/scalar_expansion.h"

#include <algorithm>
#include <vector>

#include "sdfg/analysis/users.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/serializer/json_serializer.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/while.h"
#include "sdfg/types/array.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/visitor/for_each.h"

namespace sdfg {
namespace reordering {
namespace transformations {

namespace {

/// The number of scalar elements of @p type.
symbolic::Expression elements_of(const types::IType& type) {
    if (auto* array = dynamic_cast<const types::Array*>(&type)) {
        auto inner = elements_of(array->element_type());
        return inner.is_null() ? inner : symbolic::mul(array->num_elements(), inner);
    }
    if (dynamic_cast<const types::Scalar*>(&type)) {
        return symbolic::one();
    }
    return SymEngine::null;
}

/// The position of the element @p subset selects in @p type, counted in scalar elements from its start.
symbolic::Expression flat_index(const types::IType& type, const data_flow::Subset& subset) {
    symbolic::Expression index = symbolic::zero();
    const types::IType* current = &type;
    for (auto& dimension : subset) {
        const types::IType* element = nullptr;
        if (auto* pointer = dynamic_cast<const types::Pointer*>(current); pointer && pointer->has_pointee_type()) {
            element = &pointer->pointee_type();
        } else if (auto* array = dynamic_cast<const types::Array*>(current)) {
            element = &array->element_type();
        }
        auto stride = element ? elements_of(*element) : SymEngine::null;
        if (stride.is_null()) {
            return SymEngine::null;
        }
        index = symbolic::add(index, symbolic::mul(dimension, stride));
        current = element;
    }
    if (!dynamic_cast<const types::Scalar*>(current)) {
        return SymEngine::null;
    }
    return symbolic::expand(index);
}


bool same_index(const data_flow::Subset& a, const data_flow::Subset& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t d = 0; d < a.size(); ++d) {
        if (!symbolic::eq(symbolic::expand(a[d]), symbolic::expand(b[d]))) {
            return false;
        }
    }
    return true;
}

/// The assign of @p memlet's source to an element of @p container at @p index, if @p memlet feeds one.
const data_flow::Memlet* store_through(
    const data_flow::DataFlowGraph& dataflow,
    const data_flow::Memlet& memlet,
    const std::string& container,
    const data_flow::Subset& index
) {
    auto* assign = dynamic_cast<const data_flow::Tasklet*>(&memlet.dst());
    if (!assign || assign->code() != data_flow::TaskletCode::assign || dataflow.in_degree(*assign) != 1 ||
        dataflow.out_degree(*assign) != 1) {
        return nullptr;
    }
    auto& store = *dataflow.out_edges(*assign).begin();
    auto* target = dynamic_cast<const data_flow::AccessNode*>(&store.dst());
    return target && target->data() == container && same_index(store.subset(), index) ? &store : nullptr;
}

} // namespace

ScalarExpansion::ScalarExpansion(
    structured_control_flow::StructuredLoop& loop,
    const std::string& scalar,
    const std::string& container,
    const data_flow::Subset& index
)
    : loop_(loop), scalar_(scalar), container_(container), index_(index) {
}

std::string ScalarExpansion::name() const {
    return "ScalarExpansion";
}

bool ScalarExpansion::can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    if (!sdfg.exists(scalar_) || !sdfg.exists(container_) || scalar_ == container_ ||
        !dynamic_cast<const types::Scalar*>(&sdfg.type(scalar_)) || !sdfg.is_transient(scalar_)) {
        return false;
    }
    auto& users = analysis_manager.get<analysis::Users>();
    analysis::UsersView inside(users, loop_);
    if (!users.views(scalar_).empty() || !users.moves(scalar_).empty()) {
        return false;
    }
    // Outside the loop, the scalar is only read where the same block wrote it: the loop leaves no value behind.
    for (auto* read : users.reads(scalar_)) {
        if (inside.contains(*read)) {
            continue;
        }
        auto* access = dynamic_cast<data_flow::AccessNode*>(read->element());
        if (!access || access->get_parent().in_degree(*access) == 0) {
            return false;
        }
    }
    // Each read follows a write of the same iteration.
    auto writes = inside.writes(scalar_);
    for (auto* read : inside.reads(scalar_)) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(read->element());
        if (!access || std::ranges::none_of(writes, [&](auto* write) {
                return users.dominates(*write, *read);
            })) {
            return false;
        }
        // An unwritten access in a block that writes the scalar reads the value from before the block.
        auto& dataflow = access->get_parent();
        if (dataflow.in_degree(*access) == 0 && std::ranges::any_of(dataflow.data_nodes(), [&](auto* other) {
                return other->data() == scalar_ && dataflow.in_degree(*other) > 0;
            })) {
            return false;
        }
    }
    // The container only takes stores of the scalar's value, which become redundant.
    for (auto* use : inside.uses(container_)) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(use->element());
        if (!access || use->use() != analysis::WRITE) {
            return false;
        }
        auto& dataflow = access->get_parent();
        auto& store = *dataflow.in_edges(*access).begin();
        auto& assign = store.src();
        if (dataflow.in_degree(*access) != 1 || dataflow.in_degree(assign) != 1) {
            return false;
        }
        auto* source = dynamic_cast<const data_flow::AccessNode*>(&(*dataflow.in_edges(assign).begin()).src());
        if (!source || source->data() != scalar_ ||
            !store_through(dataflow, *dataflow.in_edges(assign).begin(), container_, index_)) {
            return false;
        }
    }

    // All accesses sit in the same loops, so that each loop's counter is in scope at each of them.
    std::vector<structured_control_flow::StructuredLoop*> loops;
    bool first = true;
    for (auto* use : inside.uses(scalar_)) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(use->element());
        if (!access) {
            return false;
        }
        std::vector<structured_control_flow::StructuredLoop*> around;
        for (auto* node = static_cast<structured_control_flow::ControlFlowNode*>(access->get_parent().get_parent());
             node;
             node = node->get_parent()) {
            if (dynamic_cast<structured_control_flow::While*>(node)) {
                return false;
            }
            if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(node)) {
                around.push_back(loop);
            }
            if (node == &loop_) {
                break;
            }
        }
        if (first) {
            loops = around;
            first = false;
        } else if (loops != around) {
            return false;
        }
    }
    return distinct_elements(sdfg.type(container_), index_, loops, inside);
}

bool ScalarExpansion::distinct_elements(
    const types::IType& type,
    const data_flow::Subset& index,
    const std::vector<structured_control_flow::StructuredLoop*>& loops,
    analysis::UsersView& body
) {
    auto flat = flat_index(type, index);
    if (flat.is_null()) {
        return false;
    }
    std::vector<std::pair<int64_t, int64_t>> digits;
    auto rest = flat;
    for (auto* loop : loops) {
        auto counter = loop->indvar();
        auto step = symbolic::
            constant(symbolic::sub(symbolic::subs(flat, counter, symbolic::add(counter, symbolic::one())), flat));
        auto count = symbolic::constant(loop->num_iterations());
        if (!step || !count || *step == 0 || !symbolic::constant(loop->stride())) {
            return false;
        }
        rest = symbolic::expand(symbolic::sub(rest, symbolic::mul(symbolic::integer(*step), counter)));
        digits.emplace_back(std::abs(*step * *symbolic::constant(loop->stride())), *count);
    }
    for (auto* loop : loops) {
        if (symbolic::uses(rest, loop->indvar())) {
            return false;
        }
    }
    // The rest of the index stays the same throughout the loop.
    for (auto& symbol : symbolic::atoms(rest)) {
        if (!body.writes(symbol->get_name()).empty()) {
            return false;
        }
    }
    std::ranges::sort(digits);
    int64_t span = 1;
    for (auto& [step, count] : digits) {
        if (step < span) {
            return false;
        }
        span = step * count;
    }
    return true;
}

void ScalarExpansion::apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    std::vector<structured_control_flow::Block*> blocks;
    visitor::for_each_block(
        loop_.root(),
        [&](structured_control_flow::Block& block) {
            blocks.push_back(&block);
        },
        true
    );

    // A store of the scalar to the element gives the type addressing it.
    std::unique_ptr<types::IType> type = sdfg.type(container_).clone();
    for (auto* block : blocks) {
        auto& dataflow = block->dataflow();
        for (auto* access : dataflow.data_nodes()) {
            if (access->data() != scalar_) {
                continue;
            }
            for (auto& memlet : dataflow.out_edges(*access)) {
                if (auto* store = store_through(dataflow, memlet, container_, index_)) {
                    type = store->base_type().clone();
                }
            }
        }
    }

    for (auto* block : blocks) {
        auto& dataflow = block->dataflow();
        // The stores of the scalar to the element go.
        std::vector<const data_flow::Memlet*> stores;
        for (auto* access : dataflow.data_nodes()) {
            if (access->data() != scalar_) {
                continue;
            }
            for (auto& memlet : dataflow.out_edges(*access)) {
                if (store_through(dataflow, memlet, container_, index_)) {
                    stores.push_back(&memlet);
                }
            }
        }
        for (auto* memlet : stores) {
            auto& assign = const_cast<data_flow::DataFlowNode&>(memlet->dst());
            auto& store = *dataflow.out_edges(assign).begin();
            auto& target = const_cast<data_flow::DataFlowNode&>(store.dst());
            auto& source = const_cast<data_flow::DataFlowNode&>(memlet->src());
            builder.remove_memlet(*block, store);
            builder.remove_memlet(*block, *memlet);
            builder.remove_node(*block, assign);
            for (auto* node : {&target, &source}) {
                if (dataflow.in_degree(*node) == 0 && dataflow.out_degree(*node) == 0) {
                    builder.remove_node(*block, *node);
                }
            }
        }
        // The other accesses address the element.
        for (auto* access : dataflow.data_nodes()) {
            if (access->data() != scalar_) {
                continue;
            }
            for (auto& memlet : dataflow.in_edges(*access)) {
                memlet.set_subset(index_);
                memlet.set_base_type(*type);
            }
            for (auto& memlet : dataflow.out_edges(*access)) {
                memlet.set_subset(index_);
                memlet.set_base_type(*type);
            }
            access->data(container_);
        }
    }
    analysis_manager.invalidate_all();
}

void ScalarExpansion::to_json(nlohmann::json& j) const {
    j["transformation_type"] = this->name();
    serializer::JSONSerializer serializer(false);
    j["subgraph"] = nlohmann::json::object();
    j["subgraph"]["0"] = nlohmann::json::object();
    serializer.serialize_node(j["subgraph"]["0"], loop_);
    nlohmann::json index = nlohmann::json::array();
    for (auto& dimension : index_) {
        index.push_back(serializer.expression(dimension));
    }
    j["parameters"] = {{"scalar", scalar_}, {"container", container_}, {"index", index}};
}

ScalarExpansion ScalarExpansion::from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) {
    auto loop_id = desc["subgraph"]["0"]["element_id"].get<size_t>();
    auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(builder.find_element_by_id(loop_id));
    if (!loop) {
        throw ::sdfg::transformations::InvalidTransformationDescriptionException(
            "ScalarExpansion: loop " + std::to_string(loop_id) + " not found."
        );
    }
    data_flow::Subset index;
    for (auto& dimension : desc["parameters"]["index"]) {
        index.push_back(symbolic::parse(dimension.get<std::string>()));
    }
    return ScalarExpansion(
        *loop, desc["parameters"]["scalar"].get<std::string>(), desc["parameters"]["container"].get<std::string>(), index
    );
}

} // namespace transformations
} // namespace reordering
} // namespace sdfg
