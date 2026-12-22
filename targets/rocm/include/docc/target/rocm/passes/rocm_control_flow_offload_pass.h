#pragma once

#include <string>

#include "sdfg/data_flow/library_node.h"
#include "sdfg/targets/gpu/passes/gpu_control_flow_offload_pass.h"
#include "sdfg/targets/rocm/transformations/rocm_offload_transform.h"

namespace sdfg {
namespace rocm {

struct ROCMControlFlowOffloadTraits {
    using OffloadTransform = rocm::ROCMOffloadTransform;

    static std::string name() {
        return "ROCMControlFlowOffloadPass";
    }

    static bool is_gpu_implementation(const data_flow::ImplementationType& implementation_type);
};

using ROCMControlFlowOffloadPass = gpu::GPUControlFlowOffloadPass<ROCMControlFlowOffloadTraits>;

} // namespace rocm
} // namespace sdfg
