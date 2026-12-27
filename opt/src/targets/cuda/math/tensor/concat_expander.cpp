#include "sdfg/targets/cuda/math/tensor/concat_expander.h"

#include "sdfg/targets/gpu/math/tensor/concat_expander.h"

namespace sdfg {
namespace cuda {

bool CudaConcatExpander::expand(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    return gpu::expand_concat_separately(builder, analysis_manager, this->node_);
}

bool CudaConcatExpander::expand_concat_separately(
    builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager, math::tensor::ConcatNode& node
) {
    return gpu::expand_concat_separately(builder, analysis_manager, node);
}

} // namespace cuda
} // namespace sdfg
