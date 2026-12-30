#include "docc/target/axelera/passes/library_node_mapping.h"
#include "docc/target/axelera/analysis/declarations.h"

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

#include <sdfg/data_flow/library_nodes/math/tensor/copy_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/matmul_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/reduce_ops/argmax_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/reduce_ops/argsort_node.h>
#include <sdfg/passes/targets/target_mapping_pass.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/map.h>

#include "docc/target/axelera/analysis/programs.h"
#include "docc/target/axelera/machine.h"
#include "docc/target/axelera/plugin.h"

namespace docc::target::axelera::passes {

namespace {

/// Whether the device's transposer runs the TensorCopy @p copy of @p block: a step of a program, at the top level or in
/// a sequential loop's body, turning whole PWORDs of int8 or float matrices, also of each matrix's first source row.
bool transposes(StructuredSDFG& sdfg, structured_control_flow::Block& block) {
    auto scopes = analysis::sequential_scopes(sdfg.root());
    if (std::ranges::find(scopes, block.get_parent()) == scopes.end()) {
        return false;
    }
    auto transpose = analysis::transpose_of(block);
    if (!transpose) {
        return false;
    }
    auto element = analysis::declaration(sdfg, transpose->source)->primitive_type();
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    bool aligned = transpose->source_stride % transpose->source_row_length == 0 ||
                   (transpose->source_stride % lanes == 0 &&
                    transpose->source_stride * transpose->matrices <= transpose->source_row_length);
    return (element == types::PrimitiveType::Int8 || element == types::PrimitiveType::Float) &&
           transpose->rows % lanes == 0 && transpose->columns % lanes == 0 &&
           transpose->source_row_length % lanes == 0 && aligned;
}

class Mapper : public plugins::TargetMapper {
public:
    bool try_map(
        builder::StructuredSDFGBuilder& builder,
        sdfg::analysis::AnalysisManager& analysis_manager,
        data_flow::LibraryNode& node
    ) const override;
};

bool Mapper::try_map(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    data_flow::LibraryNode& node
) const {
    if (node.implementation_type() == ImplementationType_Axelera) {
        return false;
    }
    auto& block = static_cast<structured_control_flow::Block&>(*node.get_parent().get_parent());
    bool runs = false;
    if (auto matmul = dynamic_cast<math::tensor::MatMulNode*>(&node)) {
        runs = matmul->input_type() == types::PrimitiveType::Int8;
    } else if (dynamic_cast<math::tensor::TensorCopyNode*>(&node)) {
        runs = transposes(builder.subject(), block);
    } else if (dynamic_cast<math::tensor::ArgMaxNode*>(&node) || dynamic_cast<math::tensor::ArgSortNode*>(&node)) {
        for (auto* ancestor : structured_control_flow::ControlFlowNode::parent_chain(block)) {
            if (dynamic_cast<structured_control_flow::Map*>(ancestor)) {
                throw std::runtime_error(
                    "AxScript codegen: " + node.code().value() +
                    " inside a parallel loop cannot run on Axelera: the vector unit cannot compare and select"
                );
            }
        }
        runs = true;
    }
    if (runs) {
        node.set_implementation_type(ImplementationType_Axelera);
    }
    return runs;
}

} // namespace

bool LibraryNodeMappingPass::
    run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    sdfg::passes::TargetMappingPass mapping({std::make_shared<Mapper>()});
    return mapping.run_pass(builder, analysis_manager);
}

} // namespace docc::target::axelera::passes
