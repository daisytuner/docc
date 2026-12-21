#include "sdfg/transformations/register_transformations.h"

#include <sdfg/targets/gpu/transformations/gpu_mma_einsum_transform.h>
#include <sdfg/targets/gpu/transformations/gpu_mma_interleave.h>
#include <sdfg/targets/gpu/transformations/gpu_condition_propagation.h>
#include <sdfg/targets/gpu/transformations/gpu_loop_reordering.h>
#include <sdfg/targets/gpu/transformations/gpu_offload_nested_loop.h>
#include <sdfg/transformations/redundant_zero_init_elimination.h>
#include <sdfg/transformations/stream_k.h>
#include "sdfg/plugins/plugins.h"
#include "sdfg/targets/cuda/cuda.h"
#include "sdfg/targets/rocm/rocm.h"

namespace sdfg::transformations {

void register_transformations(plugins::Context& context) {
    auto& registry = context.transformation_registry();
    registry.add<transformations::RedundantZeroInitElimination>("RedundantZeroInitElimination");
    registry.add<transformations::StreamK>("StreamK");
    registry.add<transformations::GPUConditionPropagation>("GPUConditionPropagation");
    registry.add<transformations::GPUConditionPropagationScope>("GPUConditionPropagationScope");
    registry.add<transformations::GPULoopReordering>("GPULoopReordering");
    registry.add<gpu::GpuMmaEinsumTransform>("GpuMmaEinsumTransform");
    registry.add<gpu::GpuMmaInterleave>("GpuMmaInterleave");
    static_assert(replayable_transformation_concept<GPUOffloadNestedLoop<rocm::ScheduleType_ROCM_Offload>>);
    static_assert(replayable_transformation_concept<GPUOffloadNestedLoop<cuda::ScheduleType_CUDA_Offload>>);
    registry.add(
        "GPUOffloadNestedLoop",
        [](builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) -> std::unique_ptr<Transformation> {
            const std::string gpu_type = desc.contains("parameters") && desc["parameters"].contains("gpu_type")
                                             ? desc["parameters"]["gpu_type"].get<std::string>()
                                             : cuda::ScheduleType_CUDA_Offload::value();
            if (gpu_type == rocm::ScheduleType_ROCM_Offload::value()) {
                using T = GPUOffloadNestedLoop<rocm::ScheduleType_ROCM_Offload>;
                return std::unique_ptr<Transformation>(new T(T::from_json(builder, desc)));
            }
            using T = GPUOffloadNestedLoop<cuda::ScheduleType_CUDA_Offload>;
            return std::unique_ptr<Transformation>(new T(T::from_json(builder, desc)));
        }
    );
}

} // namespace sdfg::transformations
