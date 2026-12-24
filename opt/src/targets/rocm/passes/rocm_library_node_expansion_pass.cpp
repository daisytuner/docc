#include "sdfg/targets/rocm/passes/rocm_library_node_expansion_pass.h"

#include "sdfg/data_flow/library_nodes/math/tensor/concat_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/conv_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/passes/expansion/library_node_expansion_pass.h"
#include "sdfg/targets/gpu/math/tensor/conv_expander.h"
#include "sdfg/targets/rocm/math/tensor/batched_matmul_expander.h"
#include "sdfg/targets/rocm/math/tensor/concat_expander.h"

namespace sdfg {
namespace rocm {

using namespace sdfg::passes;

RocmExpansion::RocmExpansion(
    builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager, const Options& options
)
    : visitor::NonStoppingStructuredSDFGVisitor(builder, analysis_manager),
      force_expand_(options.get(LibraryNodeExpansionPass<>::FORCE_EXPAND, false)) {
}

bool RocmExpansion::accept(structured_control_flow::Block& node) {
    auto& dataflow = node.dataflow();

    bool made_changes = false;

    for (auto* library_node : dataflow.library_nodes()) {
        if (library_node->implementation_type() != data_flow::ImplementationType_NONE) {
            continue;
        }

        auto& lib_node_code = library_node->code();

        if (lib_node_code == math::tensor::LibraryNodeType_Conv) {
            gpu::GPUConvExpander conv_expander;
            auto outcome =
                expansion::expand_single_node(builder_, analysis_manager_, node, *library_node, conv_expander);
            made_changes |= outcome.expanded;
        } else if (!force_expand_ && lib_node_code == math::tensor::LibraryNodeType_MatMul) {
            auto& matmul_node = static_cast<math::tensor::MatMulNode&>(*library_node);
            sdfg::rocm::RocmBatchedMatMulExpander expander(matmul_node);
            made_changes |= expander.expand(builder_, analysis_manager_);
        } else if (lib_node_code == math::tensor::LibraryNodeType_TensorConcat) {
            auto& concat_node = static_cast<math::tensor::ConcatNode&>(*library_node);
            sdfg::rocm::RocmConcatExpander expander(concat_node);
            made_changes |= expander.expand(builder_, analysis_manager_);
        } else {
            continue;
        }
    }
    return made_changes;
};


} // namespace rocm
} // namespace sdfg
