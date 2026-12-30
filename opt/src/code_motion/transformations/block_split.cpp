#include "sdfg/code_motion/transformations/block_split.h"
#include "sdfg/analysis/type_analysis.h"

#include <unordered_map>
#include <unordered_set>

#include "sdfg/analysis/users.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/serializer/json_serializer.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/types/scalar.h"

namespace sdfg {
namespace code_motion {
namespace transformations {

namespace {

/// The nodes @p node is computed from, itself excluded.
std::unordered_set<const data_flow::DataFlowNode*>
cone_of(const data_flow::DataFlowGraph& dataflow, const data_flow::DataFlowNode& node) {
    std::unordered_set<const data_flow::DataFlowNode*> cone;
    std::vector<const data_flow::DataFlowNode*> pending{&node};
    while (!pending.empty()) {
        auto* next = pending.back();
        pending.pop_back();
        for (auto& memlet : dataflow.in_edges(*next)) {
            if (cone.insert(&memlet.src()).second) {
                pending.push_back(&memlet.src());
            }
        }
    }
    return cone;
}

bool is_scalar(const Function& function, const std::string& name) {
    return dynamic_cast<const types::Scalar*>(&function.type(name)) != nullptr;
}

/// Whether @p user, outside the dataflow @p of, may read the value @p of writes, i.e. it does not write the container
/// first.
bool reads_from_before(analysis::User& user, const data_flow::DataFlowGraph& of) {
    auto* element = dynamic_cast<data_flow::AccessNode*>(user.element());
    if (!element) {
        return true;
    }
    auto& graph = element->get_parent();
    return &graph != &of && graph.in_degree(*element) == 0;
}

} // namespace

BlockSplit::BlockSplit(structured_control_flow::Block& block, const data_flow::AccessNode& target)
    : block_(block), target_(target) {
}

std::string BlockSplit::name() const {
    return "BlockSplit";
}

bool BlockSplit::can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    auto& dataflow = block_.dataflow();
    if (!dynamic_cast<structured_control_flow::Sequence*>(block_.get_parent()) || &target_.get_parent() != &dataflow ||
        dynamic_cast<const data_flow::ConstantNode*>(&target_) || dataflow.in_degree(target_) != 1) {
        return false;
    }
    // A scalar target is written once in the block.
    if (is_scalar(sdfg, target_.data())) {
        for (auto* access : dataflow.data_nodes()) {
            if (access != &target_ && access->data() == target_.data() && dataflow.in_degree(*access) > 0) {
                return false;
            }
        }
    }
    // The rest reads the new value of the target, so it must not need the old one.
    auto cone = cone_of(dataflow, target_);
    std::vector<const data_flow::DataFlowNode*> old_reads;
    for (auto* access : dataflow.data_nodes()) {
        if (access->data() == target_.data() && dataflow.in_degree(*access) == 0) {
            old_reads.push_back(access);
        }
    }
    while (!old_reads.empty()) {
        auto* node = old_reads.back();
        old_reads.pop_back();
        for (auto& memlet : dataflow.out_edges(*node)) {
            if (&memlet.dst() == &target_) {
                continue;
            }
            if (!cone.contains(&memlet.dst())) {
                return false;
            }
            old_reads.push_back(&memlet.dst());
        }
    }

    auto& users = analysis_manager.get<analysis::Users>();
    for (auto* node : cone) {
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

void BlockSplit::apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    auto& dataflow = block_.dataflow();
    auto& users = analysis_manager.get<analysis::Users>();

    // Scalars other blocks read, which the block keeps computing.
    std::unordered_set<std::string> read_elsewhere;
    for (auto* access : dataflow.data_nodes()) {
        if (dynamic_cast<const data_flow::ConstantNode*>(access)) {
            continue;
        }
        for (auto* user : users.reads(access->data())) {
            if (reads_from_before(*user, dataflow)) {
                read_elsewhere.insert(access->data());
            }
        }
    }

    // The new block computes the target from copies of its cone, renaming the scalars written on the way.
    auto& parent = static_cast<structured_control_flow::Sequence&>(*block_.get_parent());
    first_ = &builder.add_block_before(parent, block_, block_.debug_info());
    auto cone = cone_of(dataflow, target_);
    std::unordered_map<const data_flow::DataFlowNode*, data_flow::DataFlowNode*> copies;
    std::unordered_map<std::string, std::string> renamed;
    for (auto* node : cone) {
        auto* access = dynamic_cast<const data_flow::AccessNode*>(node);
        if (!access || dynamic_cast<const data_flow::ConstantNode*>(access) || dataflow.in_degree(*access) == 0) {
            copies[node] = &builder.copy_node(*first_, *node);
            continue;
        }
        auto [entry, added] = renamed.try_emplace(access->data());
        if (added) {
            entry->second = builder.find_new_name(access->data() + "_split");
            builder.add_container(
                entry->second, *analysis_manager.get<analysis::TypeAnalysis>().declaration(access->data()).clone()
            );
        }
        copies[node] = &builder.add_access(*first_, entry->second, access->debug_info());
    }
    copies[&target_] = &builder.copy_node(*first_, target_);
    for (auto& memlet : dataflow.edges()) {
        if (!cone.contains(&memlet.src()) || (!cone.contains(&memlet.dst()) && &memlet.dst() != &target_)) {
            continue;
        }
        builder.add_memlet(
            *first_,
            *copies.at(&memlet.src()),
            memlet.src_conn(),
            *copies.at(&memlet.dst()),
            memlet.dst_conn(),
            memlet.subset(),
            memlet.base_type(),
            memlet.debug_info()
        );
    }

    // The block no longer writes the target, and drops what only computed it.
    builder.remove_memlet(block_, *dataflow.in_edges(target_).begin());
    cone.insert(&target_);
    for (bool removed = true; removed;) {
        removed = false;
        for (auto& node : dataflow.nodes()) {
            if (!cone.contains(&node) || dataflow.out_degree(node) != 0) {
                continue;
            }
            auto* access = dynamic_cast<const data_flow::AccessNode*>(&node);
            if (access && dataflow.in_degree(node) > 0 &&
                (!is_scalar(sdfg, access->data()) || !sdfg.is_transient(access->data()) ||
                 read_elsewhere.contains(access->data()))) {
                continue;
            }
            std::vector<const data_flow::Memlet*> inputs;
            for (auto& memlet : dataflow.in_edges(node)) {
                inputs.push_back(&memlet);
            }
            for (auto* memlet : inputs) {
                builder.remove_memlet(block_, *memlet);
            }
            cone.erase(&node);
            builder.remove_node(block_, node);
            removed = true;
            break;
        }
    }
    analysis_manager.invalidate_all();
}

void BlockSplit::to_json(nlohmann::json& j) const {
    j["transformation_type"] = this->name();
    serializer::JSONSerializer serializer(false);
    j["subgraph"] = nlohmann::json::object();
    j["subgraph"]["0"] = nlohmann::json::object();
    serializer.serialize_node(j["subgraph"]["0"], block_);
    j["parameters"] = {{"target", target_.element_id()}};
}

BlockSplit BlockSplit::from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) {
    auto block_id = desc["subgraph"]["0"]["element_id"].get<size_t>();
    auto* block = dynamic_cast<structured_control_flow::Block*>(builder.find_element_by_id(block_id));
    auto target_id = desc["parameters"]["target"].get<size_t>();
    auto* target = dynamic_cast<data_flow::AccessNode*>(builder.find_element_by_id(target_id));
    if (!block || !target) {
        throw ::sdfg::transformations::InvalidTransformationDescriptionException(
            "BlockSplit: block " + std::to_string(block_id) + " or target " + std::to_string(target_id) + " not found."
        );
    }
    return BlockSplit(*block, *target);
}

structured_control_flow::Block* BlockSplit::first() const {
    return first_;
}

} // namespace transformations
} // namespace code_motion
} // namespace sdfg
