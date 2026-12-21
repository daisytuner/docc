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

    // Criterion: Accesses to the same container, unless both are reads, must stay ordered.
    auto first_pdoms = first_graph.post_dominators();
    auto second_sources = second_graph.sources();
    auto ordered = [&](const data_flow::DataFlowNode* before, const data_flow::DataFlowNode* after) {
        for (auto* source : second_sources) {
            auto* source_access = dynamic_cast<const data_flow::AccessNode*>(source);
            if (!source_access || !first_pdoms.contains(source_access->data())) {
                continue;
            }
            if (first_graph.reaches(*before, *first_pdoms.at(source_access->data())) &&
                second_graph.reaches(*source_access, *after)) {
                return true;
            }
        }
        return false;
    };
    auto is_container_access = [](const data_flow::DataFlowNode& node) {
        return dynamic_cast<const data_flow::AccessNode*>(&node) &&
               !dynamic_cast<const data_flow::ConstantNode*>(&node);
    };
    for (auto& first_node : first_graph.nodes()) {
        if (!is_container_access(first_node)) {
            continue;
        }
        auto& first_access = static_cast<const data_flow::AccessNode&>(first_node);
        bool first_writes = first_graph.in_degree(first_access) > 0;
        bool first_reads = first_graph.in_degree(first_access) == 0;
        for (auto& second_node : second_graph.nodes()) {
            if (!is_container_access(second_node)) {
                continue;
            }
            auto& second_access = static_cast<const data_flow::AccessNode&>(second_node);
            if (second_access.data() != first_access.data()) {
                continue;
            }
            bool second_writes = second_graph.in_degree(second_access) > 0;
            bool second_reads = second_graph.in_degree(second_access) == 0;

            if (first_writes && second_writes && !ordered(&first_access, &second_access)) {
                return false;
            }
            if (first_writes && second_reads) {
                for (auto& edge : second_graph.out_edges(second_access)) {
                    if (!ordered(&first_access, &edge.dst())) {
                        return false;
                    }
                }
            }
            if (first_reads && second_writes) {
                for (auto& edge : first_graph.out_edges(first_access)) {
                    if (!ordered(&edge.dst(), &second_access)) {
                        return false;
                    }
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
