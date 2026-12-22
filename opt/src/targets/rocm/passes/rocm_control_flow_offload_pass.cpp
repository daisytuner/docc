#include "sdfg/targets/rocm/passes/rocm_control_flow_offload_pass.h"

#include "sdfg/targets/gpu/passes/gpu_control_flow_offload_pass_impl.h"
#include "sdfg/targets/rocm/rocm.h"

namespace sdfg {
namespace rocm {

bool ROCMControlFlowOffloadTraits::is_gpu_implementation(const data_flow::ImplementationType& implementation_type) {
    return implementation_type == rocm::ImplementationType_ROCM ||
           implementation_type == rocm::ImplementationType_ROCMWithTransfers ||
           implementation_type == rocm::ImplementationType_ROCMWithoutTransfers;
}

} // namespace rocm

namespace gpu {
template class GPUControlFlowOffloadPass<rocm::ROCMControlFlowOffloadTraits>;
} // namespace gpu

} // namespace sdfg
