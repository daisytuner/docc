#pragma once

#include <sdfg/data_flow/library_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h>
#include <sdfg/serializer/json_serializer.h>

namespace docc::target::axelera::library_nodes {

using namespace sdfg;

inline data_flow::LibraryNodeCode LibraryNodeType_AxeleraLaneGather("axelera.LaneGather");

/**
 * `Y[r * n + j] = X[r * source_row + selection[j]]` for each of the `rows` rows, where n is the size of the selection,
 * or 0 where its entry is negative: each row of the float32 matrix Y gathers lanes from the same row of X, whose rows
 * are whole PWORDs too. No datapath moves an element to another lane; the MVM does it exactly, multiplying the bytes
 * of X's rows by a one-hot matrix as alto's `core.swizzle` does.
 */
class LaneGatherNode : public data_flow::LibraryNode {
    int64_t rows_;
    int64_t source_row_;
    std::vector<int64_t> selection_;

public:
    static constexpr int Y_INPUT_IDX = 0;
    static constexpr int X_INPUT_IDX = 1;

    LaneGatherNode(
        size_t element_id,
        const DebugInfo& debug_info,
        const graph::Vertex vertex,
        data_flow::DataFlowGraph& parent,
        int64_t rows,
        int64_t source_row,
        std::vector<int64_t> selection
    );

    int64_t rows() const {
        return rows_;
    }
    int64_t source_row() const {
        return source_row_;
    }
    int64_t target_row() const {
        return static_cast<int64_t>(selection_.size());
    }
    const std::vector<int64_t>& selection() const {
        return selection_;
    }

    void validate(const Function& function) const override;
    sdfg::symbolic::SymbolSet symbols() const override;
    void replace(const sdfg::symbolic::Expression old_expression, const sdfg::symbolic::Expression new_expression) override;
    void replace(const sdfg::symbolic::ExpressionMapping& replacements) override;
    std::unique_ptr<data_flow::DataFlowNode>
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const override;
    std::string toStr() const override;

    data_flow::PointerAccessType pointer_access_type(int input_idx) const override;
};

class LaneGatherNodeSerializer : public serializer::LibraryNodeSerializer {
public:
    nlohmann::json serialize(const data_flow::LibraryNode& library_node) override;
    data_flow::LibraryNode& deserialize(
        const nlohmann::json& j, builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& parent
    ) override;
};

} // namespace docc::target::axelera::library_nodes
