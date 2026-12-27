#include "sdfg/targets/cuda/transformations/cuda_offload_transform.h"

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/targets/cuda/cuda.h"
#include "sdfg/targets/gpu/transformations/gpu_offload_transform_impl.h"
#include "sdfg/transformations/transformation.h"
#include "symengine/symengine_rcp.h"

namespace sdfg {
namespace cuda {

std::string CUDAOffloadTransform::name() const {
    return "CUDAOffloadTransform";
}

CUDAOffloadTransform CUDAOffloadTransform::from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) {
    auto loop_id = desc["subgraph"]["0"]["element_id"].get<size_t>();
    auto target_level = gpu::target_level_from_string(desc["parameters"]["target_level"].get<std::string>());
    symbolic::Integer parallel_size =
        SymEngine::rcp_static_cast<const SymEngine::Integer>(symbolic::parse(desc["parameters"]["parallel_size"]));
    auto element = builder.find_element_by_id(loop_id);
    if (!element) {
        throw transformations::
            InvalidTransformationDescriptionException("Element with ID " + std::to_string(loop_id) + " not found.");
    }
    auto loop = dyn_cast<structured_control_flow::StructuredLoop*>(element);
    if (!loop) {
        throw transformations::InvalidTransformationDescriptionException(
            "Element with ID " + std::to_string(loop_id) + " is not a StructuredLoop."
        );
    }

    return CUDAOffloadTransform(*loop, parallel_size, target_level);
}

types::StorageType CUDAOffloadTransform::local_device_storage_type() {
    return types::StorageType::NV_Generic();
}

types::StorageType CUDAOffloadTransform::global_device_storage_type(symbolic::Expression arg_size) {
    return types::StorageType::NV_Generic(arg_size);
}

ScheduleType CUDAOffloadTransform::transformed_schedule_type() {
    return ScheduleType_CUDA_Offload::create<ScheduleType_CUDA_Offload>(target_level_, parallel_size_);
}

std::string CUDAOffloadTransform::copy_prefix() {
    return CUDA_DEVICE_PREFIX;
}

} // namespace cuda

namespace gpu {

template bool GPUOffloadTransform<
    cuda::CUDADataOffloadingNode>::can_be_applied(builder::StructuredSDFGBuilder&, analysis::AnalysisManager&);
template void GPUOffloadTransform<cuda::CUDADataOffloadingNode>::
    add_device_buffer(builder::StructuredSDFGBuilder&, std::string, std::string, symbolic::Expression);
template void GPUOffloadTransform<cuda::CUDADataOffloadingNode>::allocate_device_arg(
    builder::StructuredSDFGBuilder&,
    Block&,
    std::string,
    std::string,
    const types::IType&,
    symbolic::Expression,
    symbolic::Expression
);
template void GPUOffloadTransform<cuda::CUDADataOffloadingNode>::deallocate_device_arg(
    builder::StructuredSDFGBuilder&, Block&, std::string, const types::IType&, symbolic::Expression, symbolic::Expression
);
template void GPUOffloadTransform<cuda::CUDADataOffloadingNode>::copy_to_device(
    builder::StructuredSDFGBuilder&,
    std::string,
    std::string,
    const types::IType&,
    const types::IType&,
    symbolic::Expression,
    symbolic::Expression,
    Block&
);
template void GPUOffloadTransform<cuda::CUDADataOffloadingNode>::copy_to_device_with_allocation(
    builder::StructuredSDFGBuilder&,
    std::string,
    std::string,
    const types::IType&,
    const types::IType&,
    symbolic::Expression,
    symbolic::Expression,
    Block&
);
template void GPUOffloadTransform<cuda::CUDADataOffloadingNode>::copy_from_device(
    builder::StructuredSDFGBuilder&,
    Block&,
    std::string,
    std::string,
    const types::IType&,
    const types::IType&,
    symbolic::Expression,
    symbolic::Expression
);
template void GPUOffloadTransform<cuda::CUDADataOffloadingNode>::copy_from_device_with_free(
    builder::StructuredSDFGBuilder&,
    Block&,
    std::string,
    std::string,
    const types::IType&,
    const types::IType&,
    symbolic::Expression,
    symbolic::Expression
);
template void GPUOffloadTransform<cuda::CUDADataOffloadingNode>::to_json(nlohmann::json&) const;

} // namespace gpu
} // namespace sdfg
