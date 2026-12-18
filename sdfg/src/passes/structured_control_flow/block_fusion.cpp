#include "sdfg/passes/structured_control_flow/block_fusion.h"
#include <cstddef>
#include <unordered_set>
#include <utility>
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/data_flow_node.h"

namespace sdfg {
namespace passes {

namespace {

/// Whether @p container of @p function is a symbol: a pointer, or a value whose type is one (an integer scalar).
bool is_symbol(const Function& function, const std::string& container) {
    return function.kind(container) == types::TypeID::Pointer || function.value_type(container).is_symbol();
}

} // namespace

BlockFusion::BlockFusion(
    builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager, bool ignore_libnodes
)
    : visitor::NonStoppingStructuredSDFGVisitor(builder, analysis_manager), ignore_libnodes_(ignore_libnodes) {
}

struct ComponentState {
    std::unordered_set<const data_flow::AccessNode*> members;
    std::unordered_set<const data_flow::AccessNode*> exposed_access_nodes; // upwards / downwards depending on which
                                                                           // block
};

bool BlockFusion::can_be_applied(data_flow::DataFlowGraph& first_graph, data_flow::DataFlowGraph& second_graph) {
    // Criterion: No side-effect nodes
    std::unordered_set<std::string> first_write_symbols;
    for (auto& node : first_graph.nodes()) {
        if (auto lib_node = dynamic_cast<const data_flow::LibraryNode*>(&node)) {
            if (this->ignore_libnodes_ || lib_node->side_effect()) {
                return false;
            }
        } else if (auto access_node = dynamic_cast<const data_flow::AccessNode*>(&node)) {
            if (first_graph.in_degree(*access_node) > 0) {
                if (is_symbol(builder_.subject(), access_node->data())) {
                    first_write_symbols.insert(access_node->data());
                }
            }
        }
    }
    std::unordered_set<std::string> second_write_symbols;
    for (auto& node : second_graph.nodes()) {
        if (auto lib_node = dynamic_cast<const data_flow::LibraryNode*>(&node)) {
            if (this->ignore_libnodes_ || lib_node->side_effect()) {
                return false;
            }
        } else if (auto access_node = dynamic_cast<const data_flow::AccessNode*>(&node)) {
            if (second_graph.in_degree(*access_node) > 0) {
                if (is_symbol(builder_.subject(), access_node->data())) {
                    second_write_symbols.insert(access_node->data());
                }
            }
        }
    }

    // Criterion: Subsets and library node symbols may not use written symbols
    for (auto& edge : first_graph.edges()) {
        for (auto& dim : edge.subset()) {
            for (auto& sym : symbolic::atoms(dim)) {
                if (second_write_symbols.find(sym->get_name()) != second_write_symbols.end()) {
                    return false;
                }
            }
        }
    }
    for (auto* libnode : first_graph.library_nodes()) {
        for (auto& sym : libnode->symbols()) {
            if (second_write_symbols.find(sym->get_name()) != second_write_symbols.end()) {
                return false;
            }
        }
    }
    for (auto& edge : second_graph.edges()) {
        for (auto& dim : edge.subset()) {
            for (auto& sym : symbolic::atoms(dim)) {
                if (first_write_symbols.find(sym->get_name()) != first_write_symbols.end()) {
                    return false;
                }
            }
        }
    }
    for (auto* libnode : second_graph.library_nodes()) {
        for (auto& sym : libnode->symbols()) {
            if (first_write_symbols.find(sym->get_name()) != first_write_symbols.end()) {
                return false;
            }
        }
    }

    // Criterion: Keep references and dereference in separate blocks
    for (auto& edge : first_graph.edges()) {
        if (edge.type() != data_flow::MemletType::Computational) {
            return false;
        }
    }
    for (auto& edge : second_graph.edges()) {
        if (edge.type() != data_flow::MemletType::Computational) {
            return false;
        }
    }

    // Determine sets of weakly connected components for first graph
    auto [first_num_components, first_components] = first_graph.weakly_connected_components();
    std::vector<ComponentState> first_weakly_connected(first_num_components);
    for (auto comp : first_components) {
        // Only handle access nodes of the first graph
        if (dynamic_cast<const data_flow::ConstantNode*>(comp.first)) {
            continue;
        } else if (auto* access_node = dynamic_cast<const data_flow::AccessNode*>(comp.first)) {
            auto& state = first_weakly_connected[comp.second];
            state.members.insert(access_node);
            if (first_graph.out_degree(*access_node) == 0) {
                state.exposed_access_nodes.insert(access_node);
            }
        }
    }

    // Determine sets of weakly connected components for second graph
    auto [second_num_components, second_components] = second_graph.weakly_connected_components();
    std::vector<ComponentState> second_weakly_connected(second_num_components);
    for (auto comp : second_components) {
        // Only handle access nodes of the second graph
        if (dynamic_cast<const data_flow::ConstantNode*>(comp.first)) {
            continue;
        } else if (auto* access_node = dynamic_cast<const data_flow::AccessNode*>(comp.first)) {
            auto& state = second_weakly_connected[comp.second];
            state.members.insert(access_node);
            if (second_graph.in_degree(*access_node) == 0) {
                // Some form of write
                state.exposed_access_nodes.insert(access_node);
            }
        }
    }

    // For each combination of weakly connected components:
    for (size_t first = 0; first < first_num_components; first++) {
        auto& first_state = first_weakly_connected[first];
        for (size_t second = 0; second < second_num_components; second++) {
            auto& second_state = second_weakly_connected[second];
            // Match all access nodes with the same container
            std::vector<std::pair<const data_flow::AccessNode*, const data_flow::AccessNode*>> matches;
            for (auto* first_access_node : first_state.members) {
                for (auto* second_access_node : second_state.members) {
                    if (first_access_node->data() == second_access_node->data()) {
                        matches.push_back({first_access_node, second_access_node});
                    }
                }
            }
            // Skip if there are no matches
            if (matches.empty()) {
                continue;
            }
            size_t connections = 0, excused_connections = 0;

            for (auto [first_access_node, second_access_node] : matches) {
                auto first_is_leaf_read = first_graph.in_degree(*first_access_node) == 0;
                auto first_is_leaf_write = first_graph.out_degree(*first_access_node) == 0;
                auto second_is_leaf_read = second_graph.in_degree(*second_access_node) == 0;
                if (first_is_leaf_write && second_is_leaf_read) {
                    ++connections;
                } else if (first_is_leaf_read && second_is_leaf_read) {
                    ++excused_connections;
                }
            }
            if (first_state.exposed_access_nodes.size() == 1) {
                if (connections == 0 && excused_connections == 0) {
                    return false;
                }
            } else {
                if ((connections + excused_connections) != matches.size()) {
                    return false;
                }
            }
        }
    }

    return true;
};

void BlockFusion::apply(structured_control_flow::Block& first_block, structured_control_flow::Block& second_block) {
    data_flow::DataFlowGraph& first_graph = first_block.dataflow();
    data_flow::DataFlowGraph& second_graph = second_block.dataflow();

    // Collect nodes to connect to
    auto pdoms = first_graph.post_dominators();
    std::unordered_map<data_flow::AccessNode*, data_flow::AccessNode*> connectors;
    for (auto& node : second_graph.sources()) {
        if (!dynamic_cast<data_flow::AccessNode*>(node)) {
            continue;
        }
        auto access_node = static_cast<data_flow::AccessNode*>(node);

        // Not used in first graph
        if (!pdoms.contains(access_node->data())) {
            continue;
        }

        connectors[access_node] = pdoms.at(access_node->data());
    }

    // Copy nodes from second to first
    std::unordered_map<data_flow::DataFlowNode*, data_flow::DataFlowNode*> node_mapping;
    for (auto& node : second_graph.nodes()) {
        if (auto access_node = dynamic_cast<data_flow::AccessNode*>(&node)) {
            if (connectors.contains(access_node)) {
                // Connect by replacement
                node_mapping[access_node] = connectors[access_node];
            } else {
                node_mapping[access_node] = &builder_.copy_node(first_block, *access_node);
            }
        } else {
            node_mapping[&node] = &builder_.copy_node(first_block, node);
        }
    }

    // Connect new nodes according to edges of second graph
    for (auto& edge : second_graph.edges()) {
        auto& src_node = edge.src();
        auto& dst_node = edge.dst();

        builder_.add_memlet(
            first_block,
            *node_mapping[&src_node],
            edge.src_conn(),
            *node_mapping[&dst_node],
            edge.dst_conn(),
            edge.subset(),
            edge.base_type(),
            edge.debug_info()
        );
    }

    builder_.merge_sinks(first_block);
};

bool BlockFusion::accept(structured_control_flow::Sequence& node) {
    bool applied = false;

    if (node.size() == 0) {
        return applied;
    }

    // Traverse node to find pairs of blocks
    size_t i = 0;
    while (i < (node.size() - 1)) {
        auto& current_entry = node.at(i);
        if (dyn_cast<structured_control_flow::Block*>(&current_entry) == nullptr) {
            i++;
            continue;
        }
        auto current_block = static_cast<structured_control_flow::Block*>(&current_entry);

        auto& next_entry = node.at(i + 1);
        if (dyn_cast<structured_control_flow::Block*>(&next_entry) == nullptr) {
            i++;
            continue;
        }
        auto next_block = static_cast<structured_control_flow::Block*>(&next_entry);

        if (this->can_be_applied(current_block->dataflow(), next_block->dataflow())) {
            this->apply(*current_block, *next_block);
            builder_.remove_child(node, i + 1);
            applied = true;

            continue;
        }

        i++;
    }

    return applied;
};

} // namespace passes
} // namespace sdfg
