#include "sdfg/transformations/register_transformations.h"

#include <sdfg/targets/gpu/transformations/gpu_condition_propagation.h>
#include <sdfg/targets/gpu/transformations/gpu_loop_reordering.h>
#include <sdfg/targets/gpu/transformations/gpu_mma_einsum_transform.h>
#include <sdfg/targets/gpu/transformations/gpu_mma_interleave.h>
#include <sdfg/targets/gpu/transformations/gpu_offload_nested_loop.h>
#include <sdfg/transformations/redundant_zero_init_elimination.h>
#include <sdfg/transformations/stream_k.h>
#include "sdfg/plugins/plugins.h"

namespace sdfg::transformations {

void register_transformations(plugins::Context& context) {
    auto& registry = context.transformation_registry();
    registry.add<transformations::RedundantZeroInitElimination>("RedundantZeroInitElimination");
    registry.add<transformations::StreamK>("StreamK");
    registry.add<gpu::GPUConditionPropagation>("GPUConditionPropagation");
    registry.add<gpu::GPUConditionPropagationScope>("GPUConditionPropagationScope");
    registry.add<gpu::GPULoopReordering>("GPULoopReordering");
    registry.add<gpu::GpuMmaEinsumTransform>("GpuMmaEinsumTransform");
    registry.add<gpu::GpuMmaInterleave>("GpuMmaInterleave");
    registry.add(
        "GPUOffloadNestedLoop",
        [](builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) -> std::unique_ptr<Transformation> {
            const std::string gpu_type = desc.contains("parameters") && desc["parameters"].contains("gpu_type")
                                             ? desc["parameters"]["gpu_type"].get<std::string>()
                                             : "CUDA_Offload";
            return gpu::create_gpu_offload_nested_loop(gpu_type, builder, desc);
        }
    );
}

} // namespace sdfg::transformations
