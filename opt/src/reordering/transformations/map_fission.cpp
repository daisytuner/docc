#include "sdfg/reordering/transformations/map_fission.h"

#include <unordered_set>

#include "sdfg/analysis/users.h"
#include "sdfg/code_motion/transformations/block_split.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/passes/dataflow/tasklet_fusion.h"
#include "sdfg/reordering/transformations/loop_distribute.h"
#include "sdfg/reordering/transformations/scalar_expansion.h"
#include "sdfg/serializer/json_serializer.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/types/scalar.h"

namespace sdfg {
namespace reordering {
namespace transformations {

namespace {

/// The maps of the perfect nest @p map heads, outermost first, and the block they hold; empty if it is none.
std::pair<std::vector<structured_control_flow::Map*>, structured_control_flow::Block*>
perfect_nest(structured_control_flow::Map& map) {
    std::vector<structured_control_flow::Map*> maps{&map};
    while (true) {
        auto& body = maps.back()->root();
        if (body.size() != 1) {
            return {};
        }
        if (auto* inner = dynamic_cast<structured_control_flow::Map*>(&body.at(0))) {
            maps.push_back(inner);
            continue;
        }
        auto* block = dynamic_cast<structured_control_flow::Block*>(&body.at(0));
        return block ? std::make_pair(maps, block) : std::make_pair(decltype(maps){}, block);
    }
}

/// The nodes @p value is computed from, itself excluded.
std::unordered_set<const data_flow::DataFlowNode*>
cone_of(const data_flow::DataFlowGraph& dataflow, const data_flow::DataFlowNode& value) {
    std::unordered_set<const data_flow::DataFlowNode*> cone;
    std::vector<const data_flow::DataFlowNode*> pending{&value};
    while (!pending.empty()) {
        auto* node = pending.back();
        pending.pop_back();
        for (auto& memlet : dataflow.in_edges(*node)) {
            if (cone.insert(&memlet.src()).second) {
                pending.push_back(&memlet.src());
            }
        }
    }
    return cone;
}

/// Whether @p user, outside the dataflow @p of, reads the value its container holds before the user's block: a block
/// that writes the container before reading it, as nests sharing a temporary for each iteration's own value do, does
/// not read what @p of writes.
bool reads_from_before(analysis::User& user, const data_flow::DataFlowGraph& of) {
    auto* element = dynamic_cast<data_flow::AccessNode*>(user.element());
    if (!element) {
        return true;
    }
    auto& graph = element->get_parent();
    return &graph != &of && graph.in_degree(*element) == 0;
}

bool is_scalar(const Function& function, const std::string& name) {
    return dynamic_cast<const types::Scalar*>(&function.type(name)) != nullptr;
}

/// Whether @p memlet, out of @p value, assigns it to element @p index of @p container: what the first nest stores.
const data_flow::Tasklet* store_of(
    const data_flow::DataFlowGraph& dataflow,
    const data_flow::Memlet& memlet,
    const std::string& container,
    const data_flow::Subset& index
) {
    auto* assign = dynamic_cast<const data_flow::Tasklet*>(&memlet.dst());
    if (!assign || assign->code() != data_flow::TaskletCode::assign || dataflow.out_degree(*assign) != 1) {
        return nullptr;
    }
    auto& store = *dataflow.out_edges(*assign).begin();
    auto* target = dynamic_cast<const data_flow::AccessNode*>(&store.dst());
    if (!target || target->data() != container || store.subset().size() != index.size()) {
        return nullptr;
    }
    for (size_t d = 0; d < index.size(); ++d) {
        if (!symbolic::eq(symbolic::expand(store.subset()[d]), symbolic::expand(index[d]))) {
            return nullptr;
        }
    }
    return assign;
}

} // namespace

MapFission::MapFission(
    structured_control_flow::Map& map,
    const data_flow::AccessNode& value,
    const std::string& container,
    const data_flow::Subset& index,
    bool read_back
)
    : map_(map), value_(value), container_(container), index_(index), read_back_(read_back) {
}

std::string MapFission::name() const {
    return "MapFission";
}

bool MapFission::can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    auto [maps, block] = perfect_nest(map_);
    if (!block || &value_.get_parent() != &block->dataflow() ||
        !dynamic_cast<structured_control_flow::Sequence*>(map_.get_parent()) || !sdfg.exists(container_) ||
        dynamic_cast<const data_flow::ConstantNode*>(&value_) || !is_scalar(sdfg, value_.data())) {
        return false;
    }
    auto& dataflow = block->dataflow();
    if (dataflow.in_degree(value_) != 1) {
        return false;
    }
    // The value is written once in the block, and the container only by the store the first nest takes over.
    for (auto* access : dataflow.data_nodes()) {
        if (dynamic_cast<const data_flow::ConstantNode*>(access)) {
            continue;
        }
        if (access != &value_ && access->data() == value_.data() && dataflow.in_degree(*access) > 0) {
            return false;
        }
        if (access->data() != container_) {
            continue;
        }
        if (dataflow.out_degree(*access) > 0 || dataflow.in_degree(*access) != 1) {
            return false;
        }
        auto& store = *dataflow.in_edges(*access).begin();
        auto& assign = store.src();
        if (dataflow.in_degree(assign) != 1 || &(*dataflow.in_edges(assign).begin()).src() != &value_ ||
            !store_of(dataflow, *dataflow.in_edges(assign).begin(), container_, index_)) {
            return false;
        }
    }
    // The value is computed by tasklets and library nodes without side effects from constants, elements of arrays
    // and scalars; no other block reads what the cone writes to scalars, so the first nest may compute them under names
    // of its own.
    auto& users = analysis_manager.get<analysis::Users>();
    // Read back, the value lives in the container: no other block reads it as the nest leaves it.
    if (read_back_) {
        if (!sdfg.is_transient(value_.data())) {
            return false;
        }
        for (auto* user : users.reads(value_.data())) {
            if (reads_from_before(*user, dataflow)) {
                return false;
            }
        }
    }
    for (auto* node : cone_of(dataflow, value_)) {
        if (dynamic_cast<const data_flow::Tasklet*>(node)) {
            continue;
        }
        if (auto* library_node = dynamic_cast<const data_flow::LibraryNode*>(node)) {
            if (library_node->side_effect()) {
                return false;
            }
            continue;
        }
        auto* access = dynamic_cast<const data_flow::AccessNode*>(node);
        if (!access) {
            return false;
        }
        if (dynamic_cast<const data_flow::ConstantNode*>(access) || dataflow.in_degree(*access) == 0) {
            continue;
        }
        if (!is_scalar(sdfg, access->data()) || !sdfg.is_transient(access->data())) {
            return false;
        }
        for (auto* user : users.reads(access->data())) {
            if (reads_from_before(*user, dataflow)) {
                return false;
            }
        }
    }
    return true;
}

void MapFission::apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto [maps, block] = perfect_nest(map_);
    auto& dataflow = block->dataflow();
    auto fail = [](const std::string& step) {
        throw ::sdfg::transformations::InvalidTransformationException("MapFission: " + step + " does not apply.");
    };

    // The block computes the value first, and with it a store of the value, which it computes before the rest of the
    // block. Reading the value back, each iteration keeps its own value in the container; else the store is all
    // the rest no longer does.
    const data_flow::AccessNode* split = &value_;
    if (!read_back_) {
        const data_flow::AccessNode* stored = nullptr;
        for (auto& memlet : dataflow.out_edges(value_)) {
            if (auto* assign = store_of(dataflow, memlet, container_, index_)) {
                stored = dynamic_cast<const data_flow::AccessNode*>(&(*dataflow.out_edges(*assign).begin()).dst());
                break;
            }
        }
        if (!stored) {
            auto& assign = builder.add_tasklet(*block, data_flow::TaskletCode::assign, "_out", {"_in"});
            builder.add_computational_memlet(
                *block,
                const_cast<data_flow::AccessNode&>(value_),
                assign,
                "_in",
                {},
                builder.subject().type(value_.data())
            );
            stored = &builder.add_access(*block, container_, value_.debug_info());
            builder.add_computational_memlet(
                *block,
                assign,
                "_out",
                const_cast<data_flow::AccessNode&>(*stored),
                index_,
                builder.subject().type(container_)
            );
            analysis_manager.invalidate_all();
        }
        split = stored;
    }
    auto value = value_.data();
    code_motion::transformations::BlockSplit block_split(*block, *split);
    if (!block_split.can_be_applied(builder, analysis_manager)) {
        fail("BlockSplit");
    }
    block_split.apply(builder, analysis_manager);
    if (!read_back_) {
        // The first block stores the value as it computes it rather than through a copy.
        passes::TaskletFusion(builder, analysis_manager).accept(*block_split.first());
        analysis_manager.invalidate_all();
    } else {
        ScalarExpansion expansion(map_, value, container_, index_);
        if (!expansion.can_be_applied(builder, analysis_manager)) {
            fail("ScalarExpansion");
        }
        expansion.apply(builder, analysis_manager);
    }

    // The nest computes the value of every iteration first, in a nest of its own; the original nest does the rest.
    structured_control_flow::ControlFlowNode* rest = block;
    for (auto map = maps.rbegin(); map != maps.rend(); ++map) {
        LoopDistribute distribute(**map, *rest);
        if (!distribute.can_be_applied(builder, analysis_manager)) {
            fail("LoopDistribute");
        }
        distribute.apply(builder, analysis_manager);
        rest = *map;
    }
    auto& parent = static_cast<structured_control_flow::Sequence&>(*map_.get_parent());
    first_ = dynamic_cast<structured_control_flow::Map*>(&parent.at(parent.index(map_) - 1));
    analysis_manager.invalidate_all();
}

void MapFission::to_json(nlohmann::json& j) const {
    j["transformation_type"] = this->name();
    serializer::JSONSerializer serializer(false);
    j["subgraph"] = nlohmann::json::object();
    j["subgraph"]["0"] = nlohmann::json::object();
    serializer.serialize_node(j["subgraph"]["0"], map_);
    nlohmann::json index = nlohmann::json::array();
    for (auto& dimension : index_) {
        index.push_back(serializer.expression(dimension));
    }
    j["parameters"] = {
        {"value", value_.element_id()}, {"container", container_}, {"index", index}, {"read_back", read_back_}
    };
}

MapFission MapFission::from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) {
    auto map_id = desc["subgraph"]["0"]["element_id"].get<size_t>();
    auto* map = dynamic_cast<structured_control_flow::Map*>(builder.find_element_by_id(map_id));
    auto value_id = desc["parameters"]["value"].get<size_t>();
    auto* value = dynamic_cast<data_flow::AccessNode*>(builder.find_element_by_id(value_id));
    if (!map || !value) {
        throw ::sdfg::transformations::InvalidTransformationDescriptionException(
            "MapFission: map " + std::to_string(map_id) + " or value " + std::to_string(value_id) + " not found."
        );
    }
    data_flow::Subset index;
    for (auto& dimension : desc["parameters"]["index"]) {
        index.push_back(symbolic::parse(dimension.get<std::string>()));
    }
    return MapFission(
        *map,
        *value,
        desc["parameters"]["container"].get<std::string>(),
        index,
        desc["parameters"].value("read_back", true)
    );
}

structured_control_flow::Map* MapFission::first() const {
    return first_;
}

} // namespace transformations
} // namespace reordering
} // namespace sdfg
