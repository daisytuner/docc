#include "sdfg/targets/rocm/math/tensor/concat_expander.h"

#include "sdfg/targets/gpu/math/tensor/concat_expander.h"

namespace sdfg {
namespace rocm {

bool RocmConcatExpander::expand(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    return gpu::expand_concat_separately(builder, analysis_manager, this->node_);
}

} // namespace rocm
} // namespace sdfg
