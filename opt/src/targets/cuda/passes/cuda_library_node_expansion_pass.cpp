#include "sdfg/targets/cuda/passes/cuda_library_node_expansion_pass.h"

#include "sdfg/data_flow/library_nodes/math/tensor/concat_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/conv_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/reduce_ops/softmax_node.h"
#include "sdfg/passes/expansion/library_node_expansion_pass.h"
#include "sdfg/targets/cuda/cuda.h"
#include "sdfg/targets/cuda/math/tensor/batched_matmul_expander.h"
#include "sdfg/targets/cuda/math/tensor/concat_expander.h"
#include "sdfg/targets/gpu/math/tensor/conv_expander.h"

namespace sdfg {
namespace cuda {

using namespace sdfg::passes;

CudaExpansion::CudaExpansion(
    builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager, const Options& options
)
    : visitor::NonStoppingStructuredSDFGVisitor(builder, analysis_manager),
      force_expand_(options.get(LibraryNodeExpansionPass<>::FORCE_EXPAND, false)) {
}

bool CudaExpansion::accept(structured_control_flow::Block& node) {
    auto& dataflow = node.dataflow();

    bool made_changes = false;

    for (auto* library_node : dataflow.library_nodes()) {
        if (library_node->implementation_type() != data_flow::ImplementationType_NONE) {
            continue;
        }

        auto& lib_node_code = library_node->code();

        if (lib_node_code == math::tensor::LibraryNodeType_Conv) {
            offloading::GPUConvExpander conv_expander;
            auto outcome =
                expansion::expand_single_node(builder_, analysis_manager_, node, *library_node, conv_expander);
            made_changes |= outcome.expanded;
        } else if (!force_expand_ && lib_node_code == math::tensor::LibraryNodeType_MatMul) {
            auto& matmul_node = static_cast<math::tensor::MatMulNode&>(*library_node);
            sdfg::cuda::CudaBatchedMatMulExpander expander(matmul_node);
            made_changes |= expander.expand(builder_, analysis_manager_);
        } else if (lib_node_code == math::tensor::LibraryNodeType_Softmax) {
            library_node->implementation_type() = cuda::ImplementationType_CUDAWithTransfers;
            made_changes = true;
        } else if (lib_node_code == math::tensor::LibraryNodeType_TensorConcat) {
            auto& concat_node = static_cast<math::tensor::ConcatNode&>(*library_node);
            sdfg::cuda::CudaConcatExpander expander(concat_node);
            made_changes |= expander.expand(builder_, analysis_manager_);
        } else {
            continue;
        }
    }
    return made_changes;
};

} // namespace cuda
} // namespace sdfg
