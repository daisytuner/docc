#include "sdfg/code_motion/transformations/block_fission.h"

#include <set>
#include <unordered_map>

#include "sdfg/code_motion/conflicts.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/data_flow/pointer_metadata.h"
#include "sdfg/serializer/json_serializer.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/types/scalar.h"

namespace sdfg {
namespace code_motion {
namespace transformations {

namespace {

/// Each non-constant node's component, numbered in the topological order of their first nodes.
std::unordered_map<const data_flow::DataFlowNode*, size_t> components(data_flow::DataFlowGraph& dataflow) {
    std::unordered_map<const data_flow::DataFlowNode*, const data_flow::DataFlowNode*> parent;
    for (auto& node : dataflow.nodes()) {
        if (!dynamic_cast<const data_flow::ConstantNode*>(&node)) {
            parent[&node] = &node;
        }
    }
    auto find = [&](const data_flow::DataFlowNode* node) {
        while (parent.at(node) != node) {
            node = parent[node] = parent.at(parent.at(node));
        }
        return node;
    };
    for (auto& memlet : dataflow.edges()) {
        if (parent.contains(&memlet.src())) {
            parent[find(&memlet.src())] = find(&memlet.dst());
        }
    }
    std::unordered_map<const data_flow::DataFlowNode*, size_t> numbers;
    std::unordered_map<const data_flow::DataFlowNode*, size_t> component;
    for (auto* node : dataflow.topological_sort()) {
        if (parent.contains(node)) {
            auto [number, added] = numbers.try_emplace(find(node), numbers.size());
            component[node] = number->second;
        }
    }
    return component;
}

size_t count(const std::unordered_map<const data_flow::DataFlowNode*, size_t>& component) {
    size_t count = 0;
    for (auto& [node, number] : component) {
        count = std::max(count, number + 1);
    }
    return count;
}

struct Use {
    std::set<std::string> reads;
    std::set<std::string> writes;
};

/// Whether @p memlet from an access node into a library node may write, alias or keep its container.
bool library_may_write(const StructuredSDFG& sdfg, const data_flow::LibraryNode& library, const data_flow::Memlet& memlet) {
    auto meta = library.pointer_access_type(memlet);
    if (!meta) {
        auto& access = static_cast<const data_flow::AccessNode&>(memlet.src());
        return !dynamic_cast<const types::Scalar*>(&sdfg.type(access.data()));
    }
    return meta->may_contain_writes() || meta->invalidated_after() || !meta->no_capture();
}

} // namespace

BlockFission::BlockFission(structured_control_flow::Block& block) : block_(block) {
}

std::string BlockFission::name() const {
    return "BlockFission";
}

bool BlockFission::can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    if (!dynamic_cast<structured_control_flow::Sequence*>(block_.get_parent())) {
        return false;
    }
    auto& sdfg = builder.subject();
    auto& dataflow = block_.dataflow();
    auto component = components(dataflow);
    size_t parts = count(component);
    if (parts < 2 || !movable(sdfg, block_)) {
        return false;
    }
    std::vector<Use> uses(parts);
    auto symbols = [&](const symbolic::Expression& expression, Use& use) {
        for (auto& atom : symbolic::atoms(expression)) {
            if (sdfg.exists(atom->get_name())) {
                use.reads.insert(atom->get_name());
            }
        }
    };
    for (auto& node : dataflow.nodes()) {
        if (auto* library = dynamic_cast<const data_flow::LibraryNode*>(&node)) {
            for (auto& symbol : library->symbols()) {
                symbols(symbol, uses[component.at(&node)]);
            }
        }
    }
    for (auto& memlet : dataflow.edges()) {
        auto& use = uses[component.at(&memlet.dst())];
        for (auto& index : memlet.subset()) {
            symbols(index, use);
        }
        auto* src = dynamic_cast<const data_flow::AccessNode*>(&memlet.src());
        auto* dst = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
        if (dst) {
            use.writes.insert(dst->data());
        }
        if (!src || dynamic_cast<const data_flow::ConstantNode*>(src)) {
            continue;
        }
        auto* library = dynamic_cast<const data_flow::LibraryNode*>(&memlet.dst());
        // References and dereferences alias their source.
        bool writes = dst || memlet.type() != data_flow::MemletType::Computational ||
                      (library && library_may_write(sdfg, *library, memlet));
        (writes ? use.writes : use.reads).insert(src->data());
    }
    for (size_t i = 0; i < parts; ++i) {
        for (auto& container : uses[i].writes) {
            for (size_t j = 0; j < parts; ++j) {
                if (j != i && (uses[j].reads.contains(container) || uses[j].writes.contains(container))) {
                    return false;
                }
            }
        }
    }
    return true;
}

void BlockFission::apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& parent = static_cast<structured_control_flow::Sequence&>(*block_.get_parent());
    auto& dataflow = block_.dataflow();
    auto component = components(dataflow);
    size_t last = count(component) - 1;
    parts_.clear();
    for (size_t k = 0; k < last; ++k) {
        parts_.push_back(&builder.add_block_before(parent, block_, block_.debug_info()));
    }
    parts_.push_back(&block_);

    std::unordered_map<const data_flow::DataFlowNode*, data_flow::DataFlowNode*> copies;
    for (auto* node : dataflow.topological_sort()) {
        auto found = component.find(node);
        if (found != component.end() && found->second != last) {
            copies[node] = &builder.copy_node(*parts_[found->second], *node);
        }
    }
    std::map<std::pair<const data_flow::DataFlowNode*, size_t>, data_flow::DataFlowNode*> constants;
    std::vector<const data_flow::Memlet*> moved;
    for (auto& memlet : dataflow.edges()) {
        size_t k = component.at(&memlet.dst());
        if (k == last) {
            continue;
        }
        data_flow::DataFlowNode* src;
        if (auto found = copies.find(&memlet.src()); found != copies.end()) {
            src = found->second;
        } else {
            auto [copy, added] = constants.try_emplace({&memlet.src(), k}, nullptr);
            if (added) {
                copy->second = &builder.copy_node(*parts_[k], memlet.src());
            }
            src = copy->second;
        }
        builder.add_memlet(
            *parts_[k],
            *src,
            memlet.src_conn(),
            *copies.at(&memlet.dst()),
            memlet.dst_conn(),
            memlet.subset(),
            memlet.base_type(),
            memlet.debug_info()
        );
        moved.push_back(&memlet);
    }

    std::vector<const data_flow::DataFlowNode*> shared;
    for (auto& [constant, k] : constants) {
        if (std::ranges::find(shared, constant.first) == shared.end()) {
            shared.push_back(constant.first);
        }
    }
    for (auto* memlet : moved) {
        builder.remove_memlet(block_, *memlet);
    }
    for (auto& [node, copy] : copies) {
        builder.remove_node(block_, *node);
    }
    for (auto* constant : shared) {
        if (dataflow.out_degree(*constant) == 0) {
            builder.remove_node(block_, *constant);
        }
    }
    analysis_manager.invalidate_all(parent);
}

void BlockFission::to_json(nlohmann::json& j) const {
    j["transformation_type"] = this->name();
    j["parameters"] = nlohmann::json::object();
    serializer::JSONSerializer serializer(false);
    j["subgraph"] = nlohmann::json::object();
    j["subgraph"]["0"] = nlohmann::json::object();
    serializer.serialize_node(j["subgraph"]["0"], block_);
}

BlockFission BlockFission::from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& j) {
    auto id = j["subgraph"]["0"]["element_id"].get<size_t>();
    auto* block = dynamic_cast<structured_control_flow::Block*>(builder.find_element_by_id(id));
    if (block == nullptr) {
        throw ::sdfg::transformations::
            InvalidTransformationDescriptionException("Element with ID " + std::to_string(id) + " is not a block.");
    }
    return BlockFission(*block);
}

} // namespace transformations
} // namespace code_motion
} // namespace sdfg
