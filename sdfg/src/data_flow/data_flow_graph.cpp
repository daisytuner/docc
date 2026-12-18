#include "sdfg/data_flow/data_flow_graph.h"

#include <algorithm>
#include <boost/graph/exception.hpp>
#include <cstddef>
#include <list>
#include <map>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/code_node.h"
#include "sdfg/data_flow/data_flow_node.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/data_flow/memlet.h"
#include "sdfg/graph/graph.h"

namespace sdfg {
namespace data_flow {

DataFlowGraph::DataFlowGraph(Element* parent) : parent_(parent) {
}

void DataFlowGraph::validate(const Function& function) const {
    for (auto& node : this->nodes_) {
        node.second->validate(function);
        if (&node.second->get_parent() != this) {
            throw InvalidSDFGException("DataFlowGraph: Node parent mismatch.");
        }
    }
    for (auto& edge : this->edges_) {
        edge.second->validate(function);
    }
};

const Element* DataFlowGraph::get_parent() const {
    return this->parent_;
};

Element* DataFlowGraph::get_parent() {
    return this->parent_;
};

const data_flow::Memlet* DataFlowGraph::
    in_edge_for_connector(const data_flow::CodeNode& node, const std::string& conn) const {
    for (auto& edge : this->in_edges(node)) {
        if (edge.dst_conn() == conn) {
            return &edge;
        }
    }
    return nullptr;
}

data_flow::Memlet* DataFlowGraph::in_edge_for_connector(const data_flow::CodeNode& node, const std::string& conn) {
    for (auto& edge : this->in_edges(node)) {
        if (edge.dst_conn() == conn) {
            return &edge;
        }
    }
    return nullptr;
}

const data_flow::Memlet* DataFlowGraph::in_edge(const data_flow::AccessNode& node) const {
    auto edges = in_edges(node);
    auto it = edges.begin();
    if (it == edges.end()) {
        return nullptr;
    }
    auto& edge = *it;
    if (++it != edges.end()) {
        throw InvalidSDFGException("Access node " + node.data() + " has multiple incoming edges.");
    }
    return &edge;
}

const data_flow::Memlet* DataFlowGraph::in_edge_if_single(const data_flow::AccessNode& node) const {
    auto edges = in_edges(node);
    auto it = edges.begin();
    if (it == edges.end()) {
        return nullptr;
    }
    auto& edge = *it;
    if (++it != edges.end()) {
        return nullptr;
    }
    return &edge;
}

data_flow::Memlet* DataFlowGraph::in_edge_if_single(const data_flow::AccessNode& node) {
    auto edges = in_edges(node);
    auto it = edges.begin();
    if (it == edges.end()) {
        return nullptr;
    }
    auto& edge = *it;
    if (++it != edges.end()) {
        return nullptr;
    }
    return &edge;
}

std::vector<data_flow::Memlet*> DataFlowGraph::in_edges_by_connector(const data_flow::CodeNode& node) {
    std::vector<data_flow::Memlet*> in_edges(node.inputs().size(), nullptr);
    for (auto& iedge : this->in_edges(node)) {
        for (size_t i = 0; i < node.inputs().size(); i++) {
            if (iedge.dst_conn() == node.input(i)) {
                in_edges[i] = &iedge;
                break;
            }
        }
    }
    return in_edges;
}

std::vector<const data_flow::Memlet*> DataFlowGraph::in_edges_by_connector(const data_flow::CodeNode& node) const {
    std::vector<const data_flow::Memlet*> in_edges(node.inputs().size(), nullptr);
    for (const auto& iedge : this->in_edges(node)) {
        for (size_t i = 0; i < node.inputs().size(); i++) {
            if (iedge.dst_conn() == node.input(i)) {
                in_edges[i] = &iedge;
                break;
            }
        }
    }
    return in_edges;
}

std::vector<data_flow::Memlet*> DataFlowGraph::out_edges_by_connector(const data_flow::CodeNode& node) {
    std::vector<data_flow::Memlet*> out_edges(node.outputs().size(), nullptr);
    for (auto& oedge : this->out_edges(node)) {
        for (size_t i = 0; i < node.outputs().size(); i++) {
            if (oedge.src_conn() == node.output(i)) {
                out_edges[i] = &oedge;
                break;
            }
        }
    }
    return out_edges;
}

std::vector<const data_flow::Memlet*> DataFlowGraph::out_edges_by_connector(const data_flow::CodeNode& node) const {
    std::vector<const data_flow::Memlet*> out_edges(node.outputs().size(), nullptr);
    for (const auto& oedge : this->out_edges(node)) {
        for (size_t i = 0; i < node.outputs().size(); i++) {
            if (oedge.src_conn() == node.output(i)) {
                out_edges[i] = &oedge;
                break;
            }
        }
    }
    return out_edges;
}

std::vector<const data_flow::Memlet*> DataFlowGraph::
    out_edges_for_connector(const data_flow::CodeNode& node, const std::string& conn) const {
    std::vector<const data_flow::Memlet*> outs;
    for (auto& edge : out_edges(node)) {
        if (edge.src_conn() == conn) {
            outs.push_back(&edge);
        }
    }
    return outs;
}

std::vector<data_flow::Memlet*> DataFlowGraph::
    out_edges_for_connector(const data_flow::CodeNode& node, const std::string& conn) {
    std::vector<data_flow::Memlet*> outs;
    for (auto& edge : out_edges(node)) {
        if (edge.src_conn() == conn) {
            outs.push_back(&edge);
        }
    }
    return outs;
}

size_t DataFlowGraph::in_degree(const data_flow::DataFlowNode& node) const {
    return boost::in_degree(node.vertex(), this->graph_);
};

size_t DataFlowGraph::out_degree(const data_flow::DataFlowNode& node) const {
    return boost::out_degree(node.vertex(), this->graph_);
};

void DataFlowGraph::replace(const symbolic::Expression old_expression, const symbolic::Expression new_expression) {
    for (auto& node : this->nodes_) {
        node.second->replace(old_expression, new_expression);
    }

    for (auto& edge : this->edges_) {
        edge.second->replace(old_expression, new_expression);
    }
}

void DataFlowGraph::replace(const symbolic::ExpressionMapping& replacements) {
    for (auto& node : this->nodes_) {
        node.second->replace(replacements);
    }

    for (auto& edge : this->edges_) {
        edge.second->replace(replacements);
    }
}

/***** Section: Analysis *****/

std::unordered_set<const data_flow::Tasklet*> DataFlowGraph::tasklets() const {
    std::unordered_set<const data_flow::Tasklet*> ts;
    for (auto& node : this->nodes_) {
        if (auto tasklet = dynamic_cast<const data_flow::Tasklet*>(node.second.get())) {
            ts.insert(tasklet);
        }
    }

    return ts;
};

std::unordered_set<data_flow::Tasklet*> DataFlowGraph::tasklets() {
    std::unordered_set<data_flow::Tasklet*> ts;
    for (auto& node : this->nodes_) {
        if (auto tasklet = dynamic_cast<data_flow::Tasklet*>(node.second.get())) {
            ts.insert(tasklet);
        }
    }

    return ts;
};

std::unordered_set<const data_flow::LibraryNode*> DataFlowGraph::library_nodes() const {
    std::unordered_set<const data_flow::LibraryNode*> ls;
    for (auto& node : this->nodes_) {
        if (auto lib_node = dynamic_cast<const data_flow::LibraryNode*>(node.second.get())) {
            ls.insert(lib_node);
        }
    }

    return ls;
};

std::unordered_set<data_flow::LibraryNode*> DataFlowGraph::library_nodes() {
    std::unordered_set<data_flow::LibraryNode*> ls;
    for (auto& node : this->nodes_) {
        if (auto lib_node = dynamic_cast<data_flow::LibraryNode*>(node.second.get())) {
            ls.insert(lib_node);
        }
    }

    return ls;
};

std::unordered_set<const data_flow::AccessNode*> DataFlowGraph::data_nodes() const {
    std::unordered_set<const data_flow::AccessNode*> dnodes;
    for (auto& node : this->nodes_) {
        if (auto access_node = dynamic_cast<const data_flow::AccessNode*>(node.second.get())) {
            dnodes.insert(access_node);
        }
    }

    return dnodes;
};

std::unordered_set<data_flow::AccessNode*> DataFlowGraph::data_nodes() {
    std::unordered_set<data_flow::AccessNode*> dnodes;
    for (auto& node : this->nodes_) {
        if (auto access_node = dynamic_cast<data_flow::AccessNode*>(node.second.get())) {
            dnodes.insert(access_node);
        }
    }

    return dnodes;
};

std::unordered_set<const data_flow::AccessNode*> DataFlowGraph::reads() const {
    std::unordered_set<const data_flow::AccessNode*> rs;
    for (auto& node : this->nodes_) {
        if (auto access_node = dynamic_cast<const data_flow::AccessNode*>(node.second.get())) {
            if (this->out_degree(*access_node) > 0) {
                rs.insert(access_node);
            }
        }
    }

    return rs;
};

std::unordered_set<const data_flow::AccessNode*> DataFlowGraph::writes() const {
    std::unordered_set<const data_flow::AccessNode*> ws;
    for (auto& node : this->nodes_) {
        if (auto access_node = dynamic_cast<const data_flow::AccessNode*>(node.second.get())) {
            if (this->in_degree(*access_node) > 0) {
                ws.insert(access_node);
            }
        }
    }

    return ws;
};

std::unordered_set<const data_flow::DataFlowNode*> DataFlowGraph::sources() const {
    std::unordered_set<const data_flow::DataFlowNode*> ss;
    for (auto& node : this->nodes_) {
        if (this->in_degree(*node.second) == 0) {
            ss.insert(node.second.get());
        }
    }

    return ss;
};

std::unordered_set<data_flow::DataFlowNode*> DataFlowGraph::sources() {
    std::unordered_set<data_flow::DataFlowNode*> ss;
    for (auto& node : this->nodes_) {
        if (this->in_degree(*node.second) == 0) {
            ss.insert(node.second.get());
        }
    }

    return ss;
};

std::unordered_set<const data_flow::DataFlowNode*> DataFlowGraph::sinks() const {
    std::unordered_set<const data_flow::DataFlowNode*> ss;
    for (auto& node : this->nodes_) {
        if (this->out_degree(*node.second) == 0) {
            ss.insert(node.second.get());
        }
    }

    return ss;
};

std::unordered_set<data_flow::DataFlowNode*> DataFlowGraph::sinks() {
    std::unordered_set<data_flow::DataFlowNode*> ss;
    for (auto& node : this->nodes_) {
        if (this->out_degree(*node.second) == 0) {
            ss.insert(node.second.get());
        }
    }

    return ss;
};

std::unordered_set<const data_flow::DataFlowNode*> DataFlowGraph::predecessors(const data_flow::DataFlowNode& node) const {
    std::unordered_set<const data_flow::DataFlowNode*> ss;
    for (auto& edge : this->in_edges(node)) {
        ss.insert(&edge.src());
    }

    return ss;
};

std::unordered_set<const data_flow::DataFlowNode*> DataFlowGraph::successors(const data_flow::DataFlowNode& node) const {
    std::unordered_set<const data_flow::DataFlowNode*> ss;
    for (auto& edge : this->out_edges(node)) {
        ss.insert(&edge.dst());
    }

    return ss;
};

bool DataFlowGraph::reaches(const data_flow::DataFlowNode& from, const data_flow::DataFlowNode& to) const {
    std::vector<const data_flow::DataFlowNode*> stack{&from};
    std::unordered_set<const data_flow::DataFlowNode*> seen{&from};
    while (!stack.empty()) {
        const auto* current = stack.back();
        stack.pop_back();
        if (current == &to) {
            return true;
        }
        for (const auto& edge : this->out_edges(*current)) {
            if (seen.insert(&edge.dst()).second) {
                stack.push_back(&edge.dst());
            }
        }
    }
    return false;
}

bool DataFlowGraph::is_valid_topological_order(const std::list<const DataFlowNode*>& order) const {
    std::unordered_map<const DataFlowNode*, size_t> pos;
    size_t idx = 0;
    for (const auto* node : order) {
        pos[node] = idx++;
    }
    for (const auto& edge : this->edges()) {
        auto src_it = pos.find(&edge.src());
        auto dst_it = pos.find(&edge.dst());
        if (src_it == pos.end() || dst_it == pos.end() || src_it->second >= dst_it->second) {
            return false;
        }
    }
    return true;
}

// Total order on nodes, using the following rules: tasklets, then library nodes, then access nodes; within a kind by
// code or data name. Element id breaks the remaining ties.
static bool node_precedes(const DataFlowNode* a, const DataFlowNode* b) {
    auto kind = [](const DataFlowNode* node) {
        if (dynamic_cast<const Tasklet*>(node)) {
            return 0;
        }
        if (dynamic_cast<const LibraryNode*>(node)) {
            return 1;
        }
        if (dynamic_cast<const AccessNode*>(node)) {
            return 2;
        }
        return 3;
    };
    if (kind(a) != kind(b)) {
        return kind(a) < kind(b);
    }
    if (const auto* tasklet_a = dynamic_cast<const Tasklet*>(a)) {
        const auto* tasklet_b = static_cast<const Tasklet*>(b);
        if (tasklet_a->code() != tasklet_b->code()) {
            return tasklet_a->code() < tasklet_b->code();
        }
    } else if (const auto* libnode_a = dynamic_cast<const LibraryNode*>(a)) {
        const auto* libnode_b = static_cast<const LibraryNode*>(b);
        if (libnode_a->code().value() != libnode_b->code().value()) {
            return libnode_a->code().value() < libnode_b->code().value();
        }
    } else if (const auto* access_a = dynamic_cast<const AccessNode*>(a)) {
        const auto* access_b = static_cast<const AccessNode*>(b);
        if (access_a->data() != access_b->data()) {
            return access_a->data() < access_b->data();
        }
    }
    return a->element_id() < b->element_id();
}

// Kahn's algorithm using deterministic ordering dictated by `node_precedes`.
std::list<const DataFlowNode*> DataFlowGraph::kahn_topological_sort() const {
    std::unordered_map<const DataFlowNode*, size_t> unplaced_producers;
    auto later = [](const DataFlowNode* a, const DataFlowNode* b) {
        return node_precedes(b, a);
    };
    std::priority_queue<const DataFlowNode*, std::vector<const DataFlowNode*>, decltype(later)> ready(later);
    for (const auto& node : this->nodes()) {
        unplaced_producers[&node] = this->in_degree(node);
        if (unplaced_producers[&node] == 0) {
            ready.push(&node);
        }
    }

    std::list<const DataFlowNode*> order;
    while (!ready.empty()) {
        const auto* node = ready.top();
        ready.pop();
        order.push_back(node);

        for (const auto& edge : this->out_edges(*node)) {
            if (--unplaced_producers.at(&edge.dst()) == 0) {
                ready.push(&edge.dst());
            }
        }
    }
    if (order.size() != unplaced_producers.size()) {
        throw boost::not_a_dag();
    }
    return order;
}

const std::list<const DataFlowNode*>& DataFlowGraph::cached_topological_order() const {
    if (!this->topological_order_) {
        this->topological_order_ = kahn_topological_sort();
        assert(is_valid_topological_order(*this->topological_order_) && "Topological sort produced invalid order");
    }
    return *this->topological_order_;
}

void DataFlowGraph::invalidate_topological_order() {
    this->topological_order_.reset();
}

std::list<const DataFlowNode*> DataFlowGraph::topological_sort() const {
    return cached_topological_order();
}

const std::list<const DataFlowNode*>& DataFlowGraph::topological_order() const {
    return cached_topological_order();
}

std::list<DataFlowNode*> DataFlowGraph::topological_sort() {
    std::list<DataFlowNode*> order;
    for (const auto* node : cached_topological_order()) {
        order.push_back(const_cast<DataFlowNode*>(node));
    }
    return order;
}

std::unordered_map<std::string, const data_flow::AccessNode*> DataFlowGraph::dominators() const {
    std::unordered_map<std::string, const data_flow::AccessNode*> frontier;
    for (auto& node : this->topological_sort()) {
        if (auto access_node = dynamic_cast<const data_flow::AccessNode*>(node)) {
            if (frontier.find(access_node->data()) == frontier.end()) {
                frontier[access_node->data()] = access_node;
            }
        }
    }

    return frontier;
};

std::unordered_map<std::string, const data_flow::AccessNode*> DataFlowGraph::post_dominators() const {
    std::unordered_map<std::string, const data_flow::AccessNode*> frontier;
    for (auto& node : this->topological_sort()) {
        if (auto access_node = dynamic_cast<const data_flow::AccessNode*>(node)) {
            frontier[access_node->data()] = access_node;
        }
    }

    return frontier;
};

std::unordered_map<std::string, data_flow::AccessNode*> DataFlowGraph::post_dominators() {
    std::unordered_map<std::string, data_flow::AccessNode*> frontier;
    for (auto& node : this->topological_sort()) {
        if (auto access_node = dynamic_cast<data_flow::AccessNode*>(node)) {
            frontier[access_node->data()] = access_node;
        }
    }

    return frontier;
};

auto DataFlowGraph::all_simple_paths(const data_flow::DataFlowNode& src, const data_flow::DataFlowNode& dst) const {
    std::list<std::list<graph::Edge>> all_paths_raw = graph::all_simple_paths(this->graph_, src.vertex(), dst.vertex());

    std::list<std::list<std::reference_wrapper<data_flow::Memlet>>> all_paths;
    for (auto& path_raw : all_paths_raw) {
        std::list<std::reference_wrapper<data_flow::Memlet>> path;
        for (auto& edge : path_raw) {
            path.push_back(*this->edges_.at(edge));
        }
        all_paths.push_back(path);
    }

    return all_paths;
};

const std::pair<size_t, const std::unordered_map<const data_flow::DataFlowNode*, size_t>> DataFlowGraph::
    weakly_connected_components() const {
    auto ccs_vertex = graph::weakly_connected_components(this->graph_);

    std::unordered_map<const data_flow::DataFlowNode*, size_t> ccs;
    for (auto& entry : ccs_vertex.second) {
        ccs[this->nodes_.at(entry.first).get()] = entry.second;
    }

    return {ccs_vertex.first, ccs};
}

const AccessNode* DataFlowGraph::find_standalone_entry(const Memlet* input_edge) const {
    if (!input_edge) {
        return nullptr;
    }
    auto* access_node = dynamic_cast<const data_flow::AccessNode*>(&input_edge->src());
    if (access_node && in_degree(*access_node) == 0) {
        return access_node;
    } else {
        return nullptr;
    }
}

const AccessNode* DataFlowGraph::find_standalone_exit(const Memlet* output_edge) const {
    if (!output_edge) {
        return nullptr;
    }
    auto* access_node = dynamic_cast<const data_flow::AccessNode*>(&output_edge->dst());
    if (access_node && out_degree(*access_node) == 0) {
        return access_node;
    } else {
        return nullptr;
    }
}


} // namespace data_flow
} // namespace sdfg
