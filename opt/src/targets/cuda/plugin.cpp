#include "sdfg/targets/cuda/plugin.h"

#include <memory>

#include "sdfg/data_flow/library_nodes/barrier_local_node.h"
#include "sdfg/targets/cuda/cuda.h"
#include "sdfg/targets/cuda/cuda_arch.h"
#include "sdfg/targets/cuda/cuda_mma_fragment_dispatcher.h"
#include "sdfg/targets/cuda/cuda_offload_dispatcher_strategy.h"
#include "sdfg/targets/cuda/cuda_offload_scheduler.h"
#include "sdfg/targets/cuda/cuda_reduce_dispatcher.h"
#include "sdfg/targets/cuda/tiles/pipeline_node.h"
#include "sdfg/targets/cuda/tiles/tile_copy_node.h"
#include "sdfg/targets/cuda/transformations/cuda_offload_transform.h"
#include "sdfg/targets/cuda/transformations/cuda_parallelize_nested_map.h"
#include "sdfg/targets/cuda/transformations/cuda_transform.h"
#include "sdfg/targets/gpu/barrier_local_node_dispatcher.h"
#include "sdfg/targets/gpu/gpu_arch.h"
#include "sdfg/targets/gpu/gpu_map_utils.h"
#include "sdfg/targets/gpu/gpu_mma_fill_node.h"
#include "sdfg/targets/gpu/gpu_mma_fragment_eltwise_add_node.h"
#include "sdfg/targets/gpu/gpu_mma_fragment_load_node.h"
#include "sdfg/targets/gpu/gpu_mma_fragment_store_node.h"
#include "sdfg/targets/gpu/gpu_mma_matmul_node.h"
#include "sdfg/targets/gpu/gpu_offload_map_dispatcher.h"
#include "sdfg/targets/gpu/gpu_offload_reduce_dispatcher.h"
#include "sdfg/targets/gpu/gpu_tile_arrival_node.h"
#include "sdfg/targets/gpu/gpu_tile_target.h"
#include "sdfg/targets/gpu/gpu_wave_barrier_node.h"
#include "sdfg/targets/gpu/passes/gpu_nested_offload_pass.h"
#include "sdfg/targets/gpu/passes/gpu_nested_parallelization_pass.h"
#include "sdfg/targets/gpu/transformations/gpu_offload_nested_loop.h"
#include "sdfg/tiles/tile_target_registry.h"


namespace sdfg::cuda {

void register_cuda_plugin(plugins::Context& context) {
    auto& registry = context.transformation_registry();
    registry.add<CUDATransform>("CUDATransform");
    registry.add<CUDAOffloadTransform>("CUDAOffloadTransform");
    registry.add<cuda::CUDAParallelizeNestedMap>("CUDAParallelizeNestedMap");

    static_assert(transformations::replayable_transformation_concept<
                  gpu::GPUOffloadNestedLoop<ScheduleType_CUDA_Offload>>);
    gpu::register_gpu_offload_nested_loop_factory(
        ScheduleType_CUDA_Offload::value(), [](builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) {
            using T = gpu::GPUOffloadNestedLoop<ScheduleType_CUDA_Offload>;
            return std::unique_ptr<transformations::Transformation>(new T(T::from_json(builder, desc)));
        }
    );
    gpu::GpuArch::register_provider(ScheduleType_CUDA_Offload::value(), cuda_arch_from_schedule_type, cuda_arch_parse);
    gpu::register_gpu_warp_size(ScheduleType_CUDA::value(), []() -> int64_t {
        return CUDA_WARP_SIZE;
    });
    gpu::register_gpu_warp_size(ScheduleType_CUDA_Offload::value(), []() -> int64_t {
        return CUDA_WARP_SIZE;
    });
    gpu::GPUNestedParallelizationPass::register_transform_factory(
        gpu::GPUTarget::CUDA, [](structured_control_flow::StructuredLoop& loop, size_t block_size) {
            return std::make_unique<CUDAParallelizeNestedMap>(loop, block_size);
        }
    );
    gpu::GPUNestedOffloadPass::register_transform_factory(
        gpu::GPUTarget::CUDA,
        [](structured_control_flow::StructuredLoop& loop, gpu::TargetLevel level, symbolic::Integer parallel_size) {
            return std::make_unique<gpu::GPUOffloadNestedLoop<ScheduleType_CUDA_Offload>>(loop, level, parallel_size);
        }
    );
    auto& libNodeDispatcherRegistry = context.get_library_node_dispatcher_registry();
    auto& mapDispatcherRegistry = context.get_map_dispatcher_registry();
    auto& reduceDispatcherRegistry = context.get_reduce_dispatcher_registry();
    auto& libNodeSerRegistry = context.get_library_node_serializer_registry();

    // The tile algebra's view of CUDA: warp width + level/storage mapping, shared
    // under both the legacy and the offload schedule value.
    auto cuda_tile_target = std::make_shared<
        ::sdfg::tiles::GPUTileTarget>(CUDA_WARP_SIZE, ScheduleType_CUDA_Offload::value(), ImplementationType_CUDA);
    context.get_tile_target_registry().register_target(ScheduleType_CUDA::value(), cuda_tile_target);
    context.get_tile_target_registry().register_target(ScheduleType_CUDA_Offload::value(), cuda_tile_target);

    mapDispatcherRegistry.register_map_dispatcher(
        ScheduleType_CUDA::value(),
        [](codegen::LanguageExtension& language_extension,
           StructuredSDFG& sdfg,
           analysis::AnalysisManager& analysis_manager,
           structured_control_flow::Map& node,
           codegen::InstrumentationPlan& instrumentation_plan,
           codegen::ArgCapturePlan& arg_capture_plan) {
            return std::make_unique<CUDAMapDispatcher>(
                language_extension, sdfg, analysis_manager, node, instrumentation_plan, arg_capture_plan
            );
        }
    );

    reduceDispatcherRegistry.register_reduce_dispatcher(
        ScheduleType_CUDA::value(),
        [](codegen::LanguageExtension& language_extension,
           StructuredSDFG& sdfg,
           analysis::AnalysisManager& analysis_manager,
           structured_control_flow::Reduce& node,
           codegen::InstrumentationPlan& instrumentation_plan,
           codegen::ArgCapturePlan& arg_capture_plan) {
            return std::make_unique<CUDAReduceDispatcher>(
                language_extension, sdfg, analysis_manager, node, instrumentation_plan, arg_capture_plan
            );
        }
    );

    // Offload (target_level-based) dispatchers. Registration is first-registration-wins, so these
    // are currently shadowed by the deprecated dimension-based CUDA dispatchers registered above
    // and remain inactive until the deprecated registrations are removed.
    mapDispatcherRegistry.register_map_dispatcher(
        ScheduleType_CUDA_Offload::value(),
        [](codegen::LanguageExtension& language_extension,
           StructuredSDFG& sdfg,
           analysis::AnalysisManager& analysis_manager,
           structured_control_flow::Map& node,
           codegen::InstrumentationPlan& instrumentation_plan,
           codegen::ArgCapturePlan& arg_capture_plan) {
            return std::make_unique<gpu::GPUOffloadMapDispatcher>(
                language_extension,
                sdfg,
                analysis_manager,
                node,
                instrumentation_plan,
                arg_capture_plan,
                std::make_unique<CUDAOffloadDispatcherStrategy>()
            );
        }
    );

    reduceDispatcherRegistry.register_reduce_dispatcher(
        ScheduleType_CUDA_Offload::value(),
        [](codegen::LanguageExtension& language_extension,
           StructuredSDFG& sdfg,
           analysis::AnalysisManager& analysis_manager,
           structured_control_flow::Reduce& node,
           codegen::InstrumentationPlan& instrumentation_plan,
           codegen::ArgCapturePlan& arg_capture_plan) {
            return std::make_unique<gpu::GPUOffloadReduceDispatcher>(
                language_extension,
                sdfg,
                analysis_manager,
                node,
                instrumentation_plan,
                arg_capture_plan,
                std::make_unique<CUDAOffloadDispatcherStrategy>()
            );
        }
    );

    libNodeDispatcherRegistry.register_library_node_dispatcher(
        cuda::LibraryNodeType_CUDA_Offloading,
        data_flow::ImplementationType_NONE,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<cuda::CUDADataOffloadingNodeDispatcher>(
                language_extension, function, analysis_manager, data_flow_graph, node
            );
        }
    );

    libNodeSerRegistry.register_library_node_serializer(cuda::LibraryNodeType_CUDA_Offloading.value(), []() {
        return std::make_unique<cuda::CUDADataOffloadingNodeSerializer>();
    });


    // Dot - CUBLAS with data transfers
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        math::blas::LibraryNodeType_DOT,
        cuda::ImplementationType_CUDAWithTransfers,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<blas::DotNodeDispatcher_CUBLASWithTransfers>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const math::blas::DotNode&>(node)
            );
        }
    );
    // Dot - CUBLAS without data transfers
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        math::blas::LibraryNodeType_DOT,
        cuda::ImplementationType_CUDAWithoutTransfers,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<blas::DotNodeDispatcher_CUBLASWithoutTransfers>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const math::blas::DotNode&>(node)
            );
        }
    );

    // GEMM - CUBLAS with data transfers
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        math::blas::LibraryNodeType_GEMM,
        cuda::ImplementationType_CUDAWithTransfers,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<blas::GEMMNodeDispatcher_CUBLASWithTransfers>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const math::blas::GEMMNode&>(node)
            );
        }
    );
    // GEMM - CUBLAS without data transfers
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        math::blas::LibraryNodeType_GEMM,
        cuda::ImplementationType_CUDAWithoutTransfers,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<blas::GEMMNodeDispatcher_CUBLASWithoutTransfers>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const math::blas::GEMMNode&>(node)
            );
        }
    );

    // BatchedGEMM - CUBLAS with data transfers
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        math::blas::LibraryNodeType_BatchedGEMM,
        cuda::ImplementationType_CUDAWithTransfers,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<blas::BatchedGEMMNodeDispatcher_CUBLASWithTransfers>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const math::blas::BatchedGEMMNode&>(node)
            );
        }
    );
    // BatchedGEMM - CUBLAS without data transfers
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        math::blas::LibraryNodeType_BatchedGEMM,
        cuda::ImplementationType_CUDAWithoutTransfers,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<blas::BatchedGEMMNodeDispatcher_CUBLASWithoutTransfers>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const math::blas::BatchedGEMMNode&>(node)
            );
        }
    );


    // Softmax - CUDA with data transfers
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        sdfg::math::tensor::LibraryNodeType_Softmax,
        cuda::ImplementationType_CUDAWithTransfers,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<tensor::SoftmaxNodeDispatcher_CUDAWithTransfers>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const sdfg::math::tensor::SoftmaxNode&>(node)
            );
        }
    );
    // Softmax - CUDA without data transfers
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        sdfg::math::tensor::LibraryNodeType_Softmax,
        cuda::ImplementationType_CUDAWithoutTransfers,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<tensor::SoftmaxNodeDispatcher_CUDAWithoutTransfers>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const sdfg::math::tensor::SoftmaxNode&>(node)
            );
        }
    );


    // Memset - CUDA with data transfers
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        sdfg::stdlib::LibraryNodeType_Memset,
        cuda::ImplementationType_CUDAWithTransfers,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<cuda::stdlib::MemsetNodeDispatcher_CUDAWithTransfers>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const sdfg::stdlib::MemsetNode&>(node)
            );
        }
    );
    // Memset - CUDA without data transfers
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        sdfg::stdlib::LibraryNodeType_Memset,
        cuda::ImplementationType_CUDAWithoutTransfers,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<cuda::stdlib::MemsetNodeDispatcher_CUDAWithoutTransfers>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const sdfg::stdlib::MemsetNode&>(node)
            );
        }
    );


    // Memcpy - CUDA with data transfers
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        sdfg::stdlib::LibraryNodeType_Memcpy,
        cuda::ImplementationType_CUDAWithTransfers,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<cuda::stdlib::MemcpyNodeDispatcher_CUDAWithTransfers>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const sdfg::stdlib::MemcpyNode&>(node)
            );
        }
    );
    // Memcpy - CUDA without data transfers
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        sdfg::stdlib::LibraryNodeType_Memcpy,
        cuda::ImplementationType_CUDAWithoutTransfers,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<cuda::stdlib::MemcpyNodeDispatcher_CUDAWithoutTransfers>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const sdfg::stdlib::MemcpyNode&>(node)
            );
        }
    );

    // MMA
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        gpu::LibraryNodeType_GpuMmaMatmul,
        cuda::ImplementationType_CUDA_MMA_FRAGMENT,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<gpu::GpuMmaMatmulDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                node,
                std::make_unique<cuda::CudaMmaFragmentStrategy>()
            );
        }
    );
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        gpu::LibraryNodeType_GpuMmaFill,
        cuda::ImplementationType_CUDA_MMA_FRAGMENT,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<gpu::GpuMmaFillDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                node,
                std::make_unique<cuda::CudaMmaFragmentStrategy>()
            );
        }
    );
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        gpu::LibraryNodeType_GpuMmaFragmentLoad,
        cuda::ImplementationType_CUDA_MMA_FRAGMENT,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<gpu::GpuMmaFragmentLoadDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                node,
                std::make_unique<cuda::CudaMmaFragmentStrategy>()
            );
        }
    );
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        gpu::LibraryNodeType_GpuMmaFragmentStore,
        cuda::ImplementationType_CUDA_MMA_FRAGMENT,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<gpu::GpuMmaFragmentStoreDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                node,
                std::make_unique<cuda::CudaMmaFragmentStrategy>()
            );
        }
    );
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        gpu::LibraryNodeType_GpuMmaFragmentEltwiseAdd,
        cuda::ImplementationType_CUDA_MMA_FRAGMENT,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<gpu::GpuMmaEltwiseAddDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                node,
                std::make_unique<cuda::CudaMmaFragmentStrategy>()
            );
        }
    );

    libNodeSerRegistry.register_library_node_serializer(gpu::LibraryNodeType_GpuTileArrival.value(), []() {
        return std::make_unique<gpu::GpuTileArrivalNodeSerializer>();
    });
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        gpu::LibraryNodeType_GpuTileArrival,
        data_flow::ImplementationType_NONE,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<
                gpu::GpuTileArrivalDispatcher>(language_extension, function, analysis_manager, data_flow_graph, node);
        }
    );

    libNodeSerRegistry.register_library_node_serializer(gpu::LibraryNodeType_GpuWaveBarrier.value(), []() {
        return std::make_unique<gpu::GpuWaveBarrierNodeSerializer>();
    });
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        gpu::LibraryNodeType_GpuWaveBarrier,
        data_flow::ImplementationType_NONE,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<
                gpu::GpuWaveBarrierDispatcher>(language_extension, function, analysis_manager, data_flow_graph, node);
        }
    );

    // BarrierLocal. Its a generic impl, but it explicitly casts to rocm & cuda types. Both, cuda and rocm register this
    // to ensure it exists. But they register the same impl.
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        data_flow::LibraryNodeType_BarrierLocal,
        data_flow::ImplementationType_NONE,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<gpu::BarrierLocalNodeDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const data_flow::BarrierLocalNode&>(node)
            );
        }
    );

    // Pipeline primitives (software pipelining)
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        ::sdfg::tiles::LibraryNodeType_PipelineCommit,
        ImplementationType_CUDA,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<cuda::tiles::PipelineCommitNodeDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const ::sdfg::tiles::PipelineCommitNode&>(node)
            );
        }
    );
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        ::sdfg::tiles::LibraryNodeType_PipelineSchedule,
        ImplementationType_CUDA,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique< ::sdfg::tiles::PipelineScheduleNodeDispatcher>(
                language_extension, function, analysis_manager, data_flow_graph, node
            );
        }
    );
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        ::sdfg::tiles::LibraryNodeType_PipelineWait,
        ImplementationType_CUDA,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<cuda::tiles::PipelineWaitNodeDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const ::sdfg::tiles::PipelineWaitNode&>(node)
            );
        }
    );

    libNodeDispatcherRegistry.register_library_node_dispatcher(
        ::sdfg::tiles::LibraryNodeType_TileCopy,
        ImplementationType_CUDA,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<cuda::tiles::TileCopyNodeDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const ::sdfg::tiles::TileCopyNode&>(node)
            );
        }
    );
}

} // namespace sdfg::cuda
