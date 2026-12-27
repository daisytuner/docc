#pragma once

#include <string>

#include "sdfg/data_flow/library_node.h"
#include "sdfg/targets/cuda/transformations/cuda_offload_transform.h"
#include "sdfg/targets/gpu/passes/gpu_control_flow_offload_pass.h"

namespace sdfg {
namespace cuda {

struct CUDAControlFlowOffloadTraits {
    using OffloadTransform = cuda::CUDAOffloadTransform;

    static std::string name() {
        return "CUDAControlFlowOffloadPass";
    }

    static bool is_gpu_implementation(const data_flow::ImplementationType& implementation_type);
};

using CUDAControlFlowOffloadPass = gpu::GPUControlFlowOffloadPass<CUDAControlFlowOffloadTraits>;

} // namespace cuda
} // namespace sdfg
