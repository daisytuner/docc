#include "sdfg/targets/cuda/passes/cuda_control_flow_offload_pass.h"

#include "sdfg/targets/cuda/cuda.h"
#include "sdfg/targets/gpu/passes/gpu_control_flow_offload_pass_impl.h"

namespace sdfg {
namespace cuda {

bool CUDAControlFlowOffloadTraits::is_gpu_implementation(const data_flow::ImplementationType& implementation_type) {
    return implementation_type == cuda::ImplementationType_CUDA ||
           implementation_type == cuda::ImplementationType_CUDAWithTransfers ||
           implementation_type == cuda::ImplementationType_CUDAWithoutTransfers;
}

} // namespace cuda

namespace gpu {
template class GPUControlFlowOffloadPass<cuda::CUDAControlFlowOffloadTraits>;
} // namespace gpu

} // namespace sdfg
