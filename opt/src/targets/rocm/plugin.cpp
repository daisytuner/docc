#include "sdfg/targets/rocm/plugin.h"

#include <memory>

#include "sdfg/data_flow/library_nodes/barrier_local_node.h"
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
#include "sdfg/targets/rocm/rocm.h"
#include "sdfg/targets/rocm/rocm_arch.h"
#include "sdfg/targets/rocm/rocm_mma_bare_dispatcher.h"
#include "sdfg/targets/rocm/rocm_mma_fragment_dispatcher.h"
#include "sdfg/targets/rocm/rocm_offload_dispatcher_strategy.h"
#include "sdfg/targets/rocm/rocm_offload_scheduler.h"
#include "sdfg/targets/rocm/rocm_reduce_dispatcher.h"
#include "sdfg/targets/rocm/tiles/pipeline_node.h"
#include "sdfg/targets/rocm/tiles/tile_copy_node.h"
#include "sdfg/targets/rocm/transformations/rocm_offload_transform.h"
#include "sdfg/targets/rocm/transformations/rocm_parallelize_nested_map.h"
#include "sdfg/targets/rocm/transformations/rocm_transform.h"
#include "sdfg/tiles/tile_target_registry.h"

namespace sdfg::rocm {

void register_rocm_plugin(plugins::Context& context) {
    auto& registry = context.transformation_registry();
    registry.add<ROCMTransform>("ROCMTransform");
    registry.add<ROCMOffloadTransform>("ROCMOffloadTransform");
    registry.add<rocm::ROCMParallelizeNestedMap>("ROCMParallelizeNestedMap");

    static_assert(transformations::replayable_transformation_concept<
                  gpu::GPUOffloadNestedLoop<ScheduleType_ROCM_Offload>>);
    gpu::register_gpu_offload_nested_loop_factory(
        ScheduleType_ROCM_Offload::value(), [](builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) {
            using T = gpu::GPUOffloadNestedLoop<ScheduleType_ROCM_Offload>;
            return std::unique_ptr<transformations::Transformation>(new T(T::from_json(builder, desc)));
        }
    );
    gpu::GpuArch::register_provider(ScheduleType_ROCM_Offload::value(), rocm_arch_from_schedule_type, rocm_arch_parse);
    gpu::register_gpu_warp_size(ScheduleType_ROCM::value(), []() -> int64_t {
        return rocm_wavefront_size();
    });
    gpu::register_gpu_warp_size(ScheduleType_ROCM_Offload::value(), []() -> int64_t {
        return rocm_wavefront_size();
    });
    gpu::GPUNestedParallelizationPass::register_transform_factory(
        gpu::GPUTarget::ROCM, [](structured_control_flow::StructuredLoop& loop, size_t block_size) {
            return std::make_unique<ROCMParallelizeNestedMap>(loop, block_size);
        }
    );
    gpu::GPUNestedOffloadPass::register_transform_factory(
        gpu::GPUTarget::ROCM,
        [](structured_control_flow::StructuredLoop& loop, gpu::TargetLevel level, symbolic::Integer parallel_size) {
            return std::make_unique<gpu::GPUOffloadNestedLoop<ScheduleType_ROCM_Offload>>(loop, level, parallel_size);
        }
    );
    auto& libNodeDispatcherRegistry = context.get_library_node_dispatcher_registry();
    auto& mapDispatcherRegistry = context.get_map_dispatcher_registry();
    auto& reduceDispatcherRegistry = context.get_reduce_dispatcher_registry();
    auto& libNodeSerRegistry = context.get_library_node_serializer_registry();

    // The tile algebra's view of ROCm: 64-wide wavefront + level/storage mapping,
    // shared under both the legacy and the offload schedule value. CDNA global_load_lds
    // moves 1/2/4 bytes per lane, so any element width can be staged asynchronously.
    auto rocm_tile_target = std::make_shared<::sdfg::tiles::GPUTileTarget>(
        ROCM_WARP_SIZE, ScheduleType_ROCM_Offload::value(), ImplementationType_ROCM, /*min_async_bytes=*/1
    );
    context.get_tile_target_registry().register_target(ScheduleType_ROCM::value(), rocm_tile_target);
    context.get_tile_target_registry().register_target(ScheduleType_ROCM_Offload::value(), rocm_tile_target);

    mapDispatcherRegistry.register_map_dispatcher(
        ScheduleType_ROCM::value(),
        [](codegen::LanguageExtension& language_extension,
           StructuredSDFG& sdfg,
           analysis::AnalysisManager& analysis_manager,
           structured_control_flow::Map& node,
           codegen::InstrumentationPlan& instrumentation_plan,
           codegen::ArgCapturePlan& arg_capture_plan) {
            return std::make_unique<ROCMMapDispatcher>(
                language_extension, sdfg, analysis_manager, node, instrumentation_plan, arg_capture_plan
            );
        }
    );

    reduceDispatcherRegistry.register_reduce_dispatcher(
        ScheduleType_ROCM::value(),
        [](codegen::LanguageExtension& language_extension,
           StructuredSDFG& sdfg,
           analysis::AnalysisManager& analysis_manager,
           structured_control_flow::Reduce& node,
           codegen::InstrumentationPlan& instrumentation_plan,
           codegen::ArgCapturePlan& arg_capture_plan) {
            return std::make_unique<ROCMReduceDispatcher>(
                language_extension, sdfg, analysis_manager, node, instrumentation_plan, arg_capture_plan
            );
        }
    );

    // Offload (target_level-based) dispatchers. Registration is first-registration-wins, so these
    // are currently shadowed by the deprecated dimension-based ROCm dispatchers registered above
    // and remain inactive until the deprecated registrations are removed.
    mapDispatcherRegistry.register_map_dispatcher(
        ScheduleType_ROCM_Offload::value(),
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
                std::make_unique<rocm::ROCMOffloadDispatcherStrategy>()
            );
        }
    );

    reduceDispatcherRegistry.register_reduce_dispatcher(
        ScheduleType_ROCM_Offload::value(),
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
                std::make_unique<rocm::ROCMOffloadDispatcherStrategy>()
            );
        }
    );

    libNodeDispatcherRegistry.register_library_node_dispatcher(
        rocm::LibraryNodeType_ROCM_Offloading,
        data_flow::ImplementationType_NONE,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<rocm::ROCMDataOffloadingNodeDispatcher>(
                language_extension, function, analysis_manager, data_flow_graph, node
            );
        }
    );

    libNodeSerRegistry.register_library_node_serializer(rocm::LibraryNodeType_ROCM_Offloading.value(), []() {
        return std::make_unique<rocm::ROCMDataOffloadingNodeSerializer>();
    });

    // MMA library nodes
    libNodeSerRegistry.register_library_node_serializer(gpu::LibraryNodeType_GpuMmaMatmul.value(), []() {
        return std::make_unique<gpu::GpuMmaMatmulNodeSerializer>();
    });
    libNodeSerRegistry.register_library_node_serializer(gpu::LibraryNodeType_GpuMmaFill.value(), []() {
        return std::make_unique<gpu::GpuMmaFillNodeSerializer>();
    });
    libNodeSerRegistry.register_library_node_serializer(gpu::LibraryNodeType_GpuMmaFragmentLoad.value(), []() {
        return std::make_unique<gpu::GpuMmaFragmentLoadNodeSerializer>();
    });
    libNodeSerRegistry.register_library_node_serializer(gpu::LibraryNodeType_GpuMmaFragmentStore.value(), []() {
        return std::make_unique<gpu::GpuMmaFragmentStoreNodeSerializer>();
    });
    libNodeSerRegistry.register_library_node_serializer(gpu::LibraryNodeType_GpuMmaFragmentEltwiseAdd.value(), []() {
        return std::make_unique<gpu::GpuMmaFragmentEltwiseAddNodeSerializer>();
    });


    // Dot - ROCMBLAS with data transfers
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        math::blas::LibraryNodeType_DOT,
        rocm::ImplementationType_ROCMWithTransfers,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<blas::DotNodeDispatcher_ROCMBLASWithTransfers>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const math::blas::DotNode&>(node)
            );
        }
    );
    // Dot - ROCMBLAS without data transfers
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        math::blas::LibraryNodeType_DOT,
        rocm::ImplementationType_ROCMWithoutTransfers,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<blas::DotNodeDispatcher_ROCMBLASWithoutTransfers>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const math::blas::DotNode&>(node)
            );
        }
    );

    // GEMM - ROCMBLAS with data transfers
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        math::blas::LibraryNodeType_GEMM,
        rocm::ImplementationType_ROCMWithTransfers,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<blas::GEMMNodeDispatcher_ROCMBLASWithTransfers>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const math::blas::GEMMNode&>(node)
            );
        }
    );

    // GEMM - ROCM hand-tuned kernel (data already on GPU)
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        math::blas::LibraryNodeType_GEMM,
        rocm::ImplementationType_ROCMWithoutTransfers,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) -> std::unique_ptr<codegen::LibraryNodeDispatcher> {
            auto& library_node = dynamic_cast<const math::blas::GEMMNode&>(node);
            return std::make_unique<blas::GEMMNodeDispatcher_ROCMBLASWithoutTransfers>(
                language_extension, function, analysis_manager, data_flow_graph, library_node
            );
        }
    );

    // BatchedGEMM - ROCMBLAS with data transfers
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        math::blas::LibraryNodeType_BatchedGEMM,
        rocm::ImplementationType_ROCMWithTransfers,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<blas::BatchedGEMMNodeDispatcher_ROCMBLASWithTransfers>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const math::blas::BatchedGEMMNode&>(node)
            );
        }
    );
    // BatchedGEMM - ROCMBLAS without data transfers
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        math::blas::LibraryNodeType_BatchedGEMM,
        rocm::ImplementationType_ROCMWithoutTransfers,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<blas::BatchedGEMMNodeDispatcher_ROCMBLASWithoutTransfers>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const math::blas::BatchedGEMMNode&>(node)
            );
        }
    );


    // Memset - ROCM with data transfers
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        sdfg::stdlib::LibraryNodeType_Memset,
        rocm::ImplementationType_ROCMWithTransfers,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<rocm::stdlib::MemsetNodeDispatcher_ROCMWithTransfers>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const sdfg::stdlib::MemsetNode&>(node)
            );
        }
    );
    // Memset - ROCM without data transfers
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        sdfg::stdlib::LibraryNodeType_Memset,
        rocm::ImplementationType_ROCMWithoutTransfers,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<rocm::stdlib::MemsetNodeDispatcher_ROCMWithoutTransfers>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const sdfg::stdlib::MemsetNode&>(node)
            );
        }
    );


    // Memcpy - ROCM with data transfers
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        sdfg::stdlib::LibraryNodeType_Memcpy,
        rocm::ImplementationType_ROCMWithTransfers,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<rocm::stdlib::MemcpyNodeDispatcher_ROCMWithTransfers>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const sdfg::stdlib::MemcpyNode&>(node)
            );
        }
    );
    // Memcpy - ROCM without data transfers
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        sdfg::stdlib::LibraryNodeType_Memcpy,
        rocm::ImplementationType_ROCMWithoutTransfers,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<rocm::stdlib::MemcpyNodeDispatcher_ROCMWithoutTransfers>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const sdfg::stdlib::MemcpyNode&>(node)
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

    // MMA
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        gpu::LibraryNodeType_GpuMmaMatmul,
        rocm::ImplementationType_ROCM_MMA_FRAGMENT,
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
                std::make_unique<rocm::RocmMmaFragmentStrategy>()
            );
        }
    );
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        gpu::LibraryNodeType_GpuMmaMatmul,
        rocm::ImplementationType_ROCM_MMA_BARE,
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
                std::make_unique<rocm::RocmMmaBareStrategy>()
            );
        }
    );
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        gpu::LibraryNodeType_GpuMmaFill,
        rocm::ImplementationType_ROCM_MMA_FRAGMENT,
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
                std::make_unique<rocm::RocmMmaFragmentStrategy>()
            );
        }
    );
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        gpu::LibraryNodeType_GpuMmaFill,
        rocm::ImplementationType_ROCM_MMA_BARE,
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
                std::make_unique<rocm::RocmMmaBareStrategy>()
            );
        }
    );
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        gpu::LibraryNodeType_GpuMmaFragmentLoad,
        rocm::ImplementationType_ROCM_MMA_FRAGMENT,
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
                std::make_unique<rocm::RocmMmaFragmentStrategy>()
            );
        }
    );
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        gpu::LibraryNodeType_GpuMmaFragmentLoad,
        rocm::ImplementationType_ROCM_MMA_BARE,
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
                std::make_unique<rocm::RocmMmaBareStrategy>()
            );
        }
    );
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        gpu::LibraryNodeType_GpuMmaFragmentStore,
        rocm::ImplementationType_ROCM_MMA_FRAGMENT,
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
                std::make_unique<rocm::RocmMmaFragmentStrategy>()
            );
        }
    );
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        gpu::LibraryNodeType_GpuMmaFragmentStore,
        rocm::ImplementationType_ROCM_MMA_BARE,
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
                std::make_unique<rocm::RocmMmaBareStrategy>()
            );
        }
    );
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        gpu::LibraryNodeType_GpuMmaFragmentEltwiseAdd,
        rocm::ImplementationType_ROCM_MMA_FRAGMENT,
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
                std::make_unique<rocm::RocmMmaFragmentStrategy>()
            );
        }
    );
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        gpu::LibraryNodeType_GpuMmaFragmentEltwiseAdd,
        rocm::ImplementationType_ROCM_MMA_BARE,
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
                std::make_unique<rocm::RocmMmaBareStrategy>()
            );
        }
    );

    // Async copy / pipeline primitives (software pipelining)
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        ::sdfg::tiles::LibraryNodeType_TileCopy,
        ImplementationType_ROCM,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<rocm::tiles::TileCopyNodeDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const ::sdfg::tiles::TileCopyNode&>(node)
            );
        }
    );
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        ::sdfg::tiles::LibraryNodeType_PipelineCommit,
        ImplementationType_ROCM,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<rocm::tiles::PipelineCommitNodeDispatcher>(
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
        ImplementationType_ROCM,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<rocm::tiles::PipelineScheduleNodeDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const ::sdfg::tiles::PipelineScheduleNode&>(node)
            );
        }
    );
    libNodeDispatcherRegistry.register_library_node_dispatcher(
        ::sdfg::tiles::LibraryNodeType_PipelineWait,
        ImplementationType_ROCM,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<rocm::tiles::PipelineWaitNodeDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const ::sdfg::tiles::PipelineWaitNode&>(node)
            );
        }
    );
}

} // namespace sdfg::rocm
