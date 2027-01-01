#pragma once

#include <string_view>
#include <type_traits>

#include "sdfg/data_flow/library_nodes/call_node.h"
#include "sdfg/data_flow/library_nodes/invoke_node.h"

namespace sdfg::data_flow {

// Match the C and profiling interfaces explicitly. Request-based operations
// require lifetime tracking and must not be classified as blocking.
inline bool is_blocking_mpi(std::string_view name) {
    if (name.starts_with("P")) {
        name.remove_prefix(1);
    }
    if (!name.starts_with("MPI_")) {
        return false;
    }
    name.remove_prefix(4);
    if (name.ends_with("_c")) {
        name.remove_suffix(2);
    }
    static constexpr std::string_view operations[] = {
        "Send",
        "Recv",
        "Sendrecv",
        "Sendrecv_replace",
        "Ssend",
        "Bsend",
        "Rsend",
        "Probe",
        "Mprobe",
        "Mrecv",
        "Barrier",
        "Bcast",
        "Reduce",
        "Allreduce",
        "Reduce_scatter",
        "Reduce_scatter_block",
        "Scan",
        "Exscan",
        "Gather",
        "Gatherv",
        "Scatter",
        "Scatterv",
        "Allgather",
        "Allgatherv",
        "Alltoall",
        "Alltoallv",
        "Alltoallw",
        "Neighbor_allgather",
        "Neighbor_allgatherv",
        "Neighbor_alltoall",
        "Neighbor_alltoallv",
        "Neighbor_alltoallw"
    };
    for (auto operation : operations) {
        if (name == operation) {
            return true;
        }
    }
    return false;
}

// MPI counts are expressed in potentially sparse, user-defined datatypes.
// Never infer a contiguous span or a complete overwrite from a count.
PointerAccessType blocking_mpi_access(std::string_view callee, int index);

// Preserve the ABI and, for invoke, the exceptional control-flow edge.
// Recompute pointer effects from the operation so clones and JSON round trips agree.
template<class Base>
class BlockingMPINode final : public Base {
public:
    inline static const LibraryNodeCode Code{std::is_same_v<Base, CallNode> ? "MPI" : "MPIInvoke"};

    BlockingMPINode(
        size_t id,
        const DebugInfo& debug,
        graph::Vertex vertex,
        DataFlowGraph& parent,
        const std::string& callee,
        const std::vector<std::string>& outputs,
        const std::vector<std::string>& inputs
    )
        : Base(id, debug, vertex, parent, callee, outputs, inputs) {
        if (!is_blocking_mpi(callee)) {
            throw InvalidSDFGException("Invalid blocking MPI operation: " + callee);
        }
        this->code_ = Code;
    }

    PointerAccessType pointer_access_type(int index) const override {
        if (index < 0 || static_cast<size_t>(index) >= this->inputs_.size()) {
            return nullptr;
        }
        return blocking_mpi_access(this->callee_name(), index);
    }

    std::unique_ptr<DataFlowNode> clone(size_t id, graph::Vertex vertex, DataFlowGraph& parent) const override {
        auto outputs = this->outputs_;
        if constexpr (std::is_same_v<Base, InvokeNode>) {
            outputs.pop_back(); // Base appends _unwind.
        }
        return std::make_unique<
            BlockingMPINode>(id, this->debug_info_, vertex, parent, this->callee_name(), outputs, this->inputs_);
    }
};

using MPINode = BlockingMPINode<CallNode>;
using MPIInvokeNode = BlockingMPINode<InvokeNode>;

// Check actual nodes so an unused declaration cannot disable optimization.
bool contains_blocking_mpi(StructuredSDFG& function);
bool contains_blocking_mpi(structured_control_flow::ControlFlowNode& region);

} // namespace sdfg::data_flow
