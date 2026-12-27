#include "sdfg/targets/gpu/transformations/gpu_offload_nested_loop.h"

#include <mutex>
#include <unordered_map>

namespace sdfg {
namespace gpu {

namespace {

std::mutex& gpu_offload_nested_loop_mutex() {
    static std::mutex mutex;
    return mutex;
}

std::unordered_map<std::string, GPUOffloadNestedLoopFactory>& gpu_offload_nested_loop_factories() {
    static std::unordered_map<std::string, GPUOffloadNestedLoopFactory> reg;
    return reg;
}

} // namespace

void register_gpu_offload_nested_loop_factory(const std::string& gpu_type, GPUOffloadNestedLoopFactory factory) {
    std::lock_guard<std::mutex> lock(gpu_offload_nested_loop_mutex());
    gpu_offload_nested_loop_factories()[gpu_type] = std::move(factory);
}

std::unique_ptr<transformations::Transformation> create_gpu_offload_nested_loop(
    const std::string& gpu_type, builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc
) {
    GPUOffloadNestedLoopFactory factory;
    {
        std::lock_guard<std::mutex> lock(gpu_offload_nested_loop_mutex());
        auto& factories = gpu_offload_nested_loop_factories();
        auto it = factories.find(gpu_type);
        if (it == factories.end()) {
            throw transformations::InvalidTransformationDescriptionException(
                "No GPUOffloadNestedLoop factory registered for gpu_type: " + gpu_type
            );
        }
        factory = it->second;
    }
    return factory(builder, desc);
}

} // namespace gpu
} // namespace sdfg
