# Find SDFG
if(NOT TARGET sdfg::sdfg)
    find_package(sdfg CONFIG REQUIRED)
endif()

# Find ISL
find_package(PkgConfig REQUIRED)
pkg_check_modules(ISL REQUIRED IMPORTED_TARGET isl)

# Embed the transformation serialization schema (documentation + runtime access).
# The schema document is the single source of truth; it is compiled into the
# library so it ships with the binary and cannot drift from the install path.
# Re-run CMake configuration whenever the schema document changes so the embedded
# copy never goes stale (file(READ) is not tracked as a configure dependency).
set_property(
    DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/json/transformation.schema.json"
)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/json/transformation.schema.json" TRANSFORMATION_SCHEMA_JSON_CONTENT)
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/transformation_schema_json.h.in"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/transformation_schema_json.h"
    @ONLY
)

set(SOURCE_FILES
    src/analysis/data_transfer_elimination_analysis.cpp
    src/einsum/einsum_node.cpp
    src/einsum/einsum_detection.cpp
    src/einsum/einsum_replacer.cpp
    src/einsum/replacers/einsum2matmul.cpp
    src/einsum/passes/einsum_passes.cpp
    src/einsum/transformations/einsum_extend.cpp
    src/einsum/transformations/einsum_lift.cpp
    src/einsum/transformations/einsum_promotion.cpp
    src/einsum/transformations/einsum2dot.cpp
    src/einsum/transformations/einsum2gemm.cpp
    src/fp_math/contractions/contraction_kernels.cpp
    src/fp_math/contractions/kernel_builder.cpp
    src/fp_math/contractions/row_major_operand.cpp
    src/fp_math/library_nodes/ozaki_matmul_node.cpp
    src/fp_math/passes/contraction_precision.cpp
    src/fp_math/passes/fp_contraction.cpp
    src/fp_math/transformations/ozaki_contraction.cpp
    src/fp_math/transformations/quantize_contraction.cpp
    src/fp_math/transformations/fuse_fma.cpp
    src/fp_math/transformations/unfuse_fma.cpp
    src/loops/passes/collapse_pass.cpp
    src/loops/passes/loop_normal_form.cpp
    src/loops/passes/map_delinearization.cpp
    src/loops/passes/trivial_loop_elimination_pass.cpp
    src/loops/passes/tiling_pass.cpp
    src/loops/transformations/collapse_to_depth.cpp
    src/loops/transformations/loop_condition_normalize.cpp
    src/loops/transformations/loop_indvar_finalize.cpp
    src/loops/transformations/loop_peeling.cpp
    src/loops/transformations/loop_rotate.cpp
    src/loops/transformations/loop_shift.cpp
    src/loops/transformations/loop_skewing.cpp
    src/loops/transformations/loop_split.cpp
    src/loops/transformations/loop_tiling.cpp
    src/loops/transformations/loop_unit_stride.cpp
    src/loops/transformations/map_collapse.cpp
    src/loops/transformations/map_delinearize.cpp
    src/loops/transformations/multi_level_tiling.cpp
    src/loops/transformations/trivial_loop_elimination.cpp
    src/loops/transformations/unroll_transform.cpp
    src/loops/transformations/vectorize_transform.cpp
    src/code_motion/movable.cpp
    src/code_motion/transformations/block_fission.cpp
    src/code_motion/transformations/hoist_allocation.cpp
    src/code_motion/transformations/hoist_child.cpp
    src/code_motion/transformations/move_child.cpp
    src/parallelization/analysis/parallel_patterns.cpp
    src/parallelization/passes/auto_parallelization.cpp
    src/parallelization/transformations/loop_parallelization.cpp
    src/reordering/analysis/loop_carried_dependency_analysis.cpp
    src/reordering/passes/loop_fusion/loop_fusion_by_access.cpp
    src/reordering/passes/loop_fusion/loop_fusion_pass.cpp
    src/reordering/passes/map_fusion.cpp
    src/reordering/passes/component_distribution.cpp
    src/reordering/passes/perfect_loop_distribution.cpp
    src/reordering/passes/stride_minimization.cpp
    src/reordering/transformations/loop_interchange.cpp
    src/reordering/transformations/loop_distribute.cpp
    src/reordering/transformations/map_fusion.cpp
    src/tiles/analysis/tile_analysis.cpp
    src/tiles/analysis/reduction_analysis.cpp
    src/tiles/analysis/reduction_buffer_analysis.cpp
    src/tiles/locality.cpp
    src/tiles/swizzle.cpp
    src/tiles/tile.cpp
    src/tiles/bank_conflicts.cpp
    src/tiles/buffer_layout.cpp
    src/tiles/tiled_copy.cpp
    src/tiles/library_nodes/pipeline_node.cpp
    src/tiles/library_nodes/tile_copy_node.cpp
    src/tiles/transformations/local_storage.cpp
    src/tiles/transformations/software_pipelining.cpp
    src/tiles/transformations/tile_forwarding.cpp
    src/tiles/transformations/tile_fusion.cpp
    src/tiles/transformations/tile_guard_normalization.cpp
    src/tiles/transformations/tile_streaming_copy.cpp
    src/tiles/transformations/tile_vectorizer.cpp
    src/passes/code_motion/extended_block_hoisting.cpp
    src/passes/code_motion/extended_block_sorting.cpp
    src/passes/loop_allocation_hoisting_pass.cpp
    src/passes/redundant_zero_init_elimination_pass.cpp
    src/passes/buffer_forwarding_pass.cpp
    src/passes/dot_expansion_pass.cpp
    src/passes/offloading/code_motion/block_hoisting.cpp
    src/passes/offloading/code_motion/block_sorting.cpp
    src/passes/offloading/cuda_library_node_expansion_pass.cpp
    src/passes/offloading/cuda_library_node_rewriter_pass.cpp
    src/passes/offloading/cuda_library_node_transfer_extraction_pass.cpp
    src/passes/offloading/data_transfer_minimization_pass.cpp
    src/passes/offloading/device_buffer_reuse_pass.cpp
    src/passes/offloading/device_resident_arg_promotion_pass.cpp
    src/passes/offloading/gpu_control_flow_offload_pass.cpp
    src/passes/offloading/gpu_nested_offload_pass.cpp
    src/passes/offloading/lanes_map_predication.cpp
    src/passes/offloading/reduction_shared_memory_delinearization.cpp
    src/passes/offloading/gpu_nested_parallelization_pass.cpp
    src/passes/offloading/offloading_cleanup_pass.cpp
    src/passes/offloading/rocm_library_node_expansion_pass.cpp
    src/passes/offloading/rocm_library_node_rewriter_pass.cpp
    src/passes/offloading/rocm_library_node_transfer_extraction_pass.cpp
    src/passes/offloading/sync_condition_propagation.cpp
    src/passes/opt_pipeline.cpp
    src/passes/readonly_transfer_hoisting_pass.cpp
    src/passes/redundant_load_elimination_pass.cpp
    src/passes/scalar_promotion_pass.cpp
    src/passes/scheduler/cuda_offload_scheduler.cpp
    src/passes/scheduler/omp_scheduler.cpp
    src/passes/scheduler/rocm_offload_scheduler.cpp
    src/passes/targets/device_residency.cpp
    src/passes/targets/target_mapping_pass.cpp
    src/scheduling/loops/loop_scheduling_pass.cpp
    src/scheduling/a_priori_loop_nest_normalization.cpp
    src/scheduling/passthrough_scheduler.cpp
    src/scheduling/target_scheduling.cpp
    src/targets/cuda/blas/batched_gemm.cpp
    src/targets/cuda/blas/dot.cpp
    src/targets/cuda/blas/gemm.cpp
    src/targets/cuda/blas/utils.cpp
    src/targets/cuda/tiles/pipeline_node.cpp
    src/targets/cuda/tiles/tile_copy_node.cpp
    src/targets/cuda/codegen/cuda_language_extension.cpp
    src/targets/cuda/cuda_arch.cpp
    src/targets/cuda/cuda_data_offloading_node.cpp
    src/targets/cuda/cuda_map_dispatcher.cpp
    src/targets/cuda/cuda_mma_fragment_dispatcher.cpp
    src/targets/cuda/cuda_offload_dispatcher_strategy.cpp
    src/targets/cuda/cuda_reduce_dispatcher.cpp
    src/targets/cuda/cuda.cpp
    src/targets/cuda/math/tensor/batched_matmul_expander.cpp
    src/targets/cuda/math/tensor/concat_expander.cpp
    src/targets/cuda/math/tensor/softmax.cpp
    src/targets/cuda/plugin.cpp
    src/targets/cuda/stdlib/memcpy.cpp
    src/targets/cuda/stdlib/memset.cpp
    src/targets/gpu/barrier_local_node_dispatcher.cpp
    src/targets/gpu/gpu_arch.cpp
    src/targets/gpu/gpu_mma_einsum_transform.cpp
    src/targets/gpu/gpu_map_utils.cpp
    src/targets/gpu/gpu_mma_dispatcher.cpp
    src/targets/gpu/gpu_mma_expander.cpp
    src/targets/gpu/gpu_mma_fill_node.cpp
    src/targets/gpu/gpu_mma_interleave.cpp
    src/targets/gpu/gpu_tile_arrival_node.cpp
    src/targets/gpu/gpu_wave_barrier_node.cpp
    src/targets/gpu/gpu_mma_fragment.cpp
    src/targets/gpu/gpu_mma_fragment_eltwise_add_node.cpp
    src/targets/gpu/gpu_mma_fragment_load_node.cpp
    src/targets/gpu/gpu_mma_fragment_store_node.cpp
    src/targets/gpu/gpu_mma_matmul_node.cpp
    src/targets/gpu/gpu_offload_base_dispatcher.cpp
    src/targets/gpu/gpu_offload_map_dispatcher.cpp
    src/targets/gpu/gpu_offload_reduce_dispatcher.cpp
    src/targets/gpu/gpu_reduce_dispatcher.cpp
    src/targets/gpu/gpu_reduce_layout.cpp
    src/targets/gpu/math/tensor/conv_expander.cpp
    src/targets/offloading/external_offloading_node.cpp
    src/targets/offloading/utils.cpp
    src/targets/omp/codegen/omp_map_dispatcher.cpp
    src/targets/omp/math/tensor/conv_expander.cpp
    src/targets/rocm/blas/batched_gemm.cpp
    src/targets/rocm/blas/dot.cpp
    src/targets/rocm/blas/gemm.cpp
    src/targets/rocm/blas/utils.cpp
    src/targets/rocm/codegen/rocm_language_extension.cpp
    src/targets/rocm/tiles/pipeline_node.cpp
    src/targets/rocm/tiles/tile_copy_node.cpp
    src/targets/rocm/math/tensor/batched_matmul_expander.cpp
    src/targets/rocm/math/tensor/concat_expander.cpp
    src/targets/rocm/plugin.cpp
    src/targets/rocm/rocm_arch.cpp
    src/targets/rocm/rocm_data_offloading_node.cpp
    src/targets/rocm/rocm_map_dispatcher.cpp
    src/targets/rocm/rocm_mma_bare_dispatcher.cpp
    src/targets/rocm/rocm_mma_fragment_dispatcher.cpp
    src/targets/rocm/rocm_mma_transform.cpp
    src/targets/rocm/rocm_offload_dispatcher_strategy.cpp
    src/targets/rocm/rocm_reduce_dispatcher.cpp
    src/targets/rocm/rocm.cpp
    src/targets/rocm/stdlib/memcpy.cpp
    src/targets/rocm/stdlib/memset.cpp
    src/transformations/offloading/cublas_data_transfer_extraction.cpp
    src/transformations/offloading/cuda_offload_transform.cpp
    src/transformations/offloading/cuda_parallelize_nested_map.cpp
    src/transformations/offloading/cuda_softmax_data_transfer_extraction.cpp
    src/transformations/offloading/cuda_stdlib_data_transfer_extraction.cpp
    src/transformations/offloading/cuda_transform.cpp
    src/transformations/offloading/gpu_condition_propagation.cpp
    src/transformations/offloading/gpu_loop_reordering.cpp
    src/transformations/offloading/gpu_offload_nested_loop.cpp
    src/transformations/offloading/gpu_offload_transform.cpp
    src/transformations/offloading/offload_transform.cpp
    src/transformations/offloading/rocblas_data_transfer_extraction.cpp
    src/transformations/offloading/rocm_offload_transform.cpp
    src/transformations/offloading/rocm_parallelize_nested_map.cpp
    src/transformations/offloading/rocm_stdlib_data_transfer_extraction.cpp
    src/transformations/offloading/rocm_transform.cpp
    src/transformations/omp_transform.cpp
    src/transformations/recorder.cpp
    src/transformations/replayer.cpp
    src/transformations/stream_k.cpp
    src/transformations/redundant_zero_init_elimination.cpp
    src/transformations/transformation_schema.cpp
)
add_library(sdfgopt
    ${SOURCE_FILES}
)
add_library(sdfg::opt ALIAS sdfgopt)
add_library(docc::opt ALIAS sdfgopt)
add_library(sdfgopt::sdfgopt ALIAS sdfgopt)
target_include_directories(sdfgopt
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_BINARY_DIR}/generated
)

target_compile_options(sdfgopt PRIVATE ${SDFG_COMPILE_OPTS})
# Sanitizers
if(SDFG_ENABLE_SANITIZER)
  target_compile_options(sdfgopt PUBLIC ${_SAN_COMPILE_OPTS})
  target_link_options   (sdfgopt PUBLIC ${_SAN_LINK_OPTS})
endif()

# Coverage
if(SDFG_ENABLE_COVERAGE)
  target_compile_options(sdfgopt PRIVATE
    -fprofile-instr-generate
    -fcoverage-mapping
    -O0
    -g
    -fno-inline
  )
  target_link_options(sdfgopt PRIVATE
    -fprofile-instr-generate
  )
endif()

target_link_libraries(sdfgopt PUBLIC sdfg::sdfg PkgConfig::ISL)
set_target_properties(sdfgopt PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
)

## INSTALLATION

include(GNUInstallDirs)

install(TARGETS sdfgopt
    EXPORT sdfgoptTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(DIRECTORY include/sdfg DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(FILES json/transformation.schema.json
    DESTINATION ${CMAKE_INSTALL_DATADIR}/docc/schemas
)

## CMAKE CONFIGURATION

install(EXPORT sdfgoptTargets
    NAMESPACE sdfg::
    FILE sdfgoptTargets.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/sdfg
)

include(CMakePackageConfigHelpers)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/sdfgoptConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

configure_package_config_file(
    ${CMAKE_CURRENT_LIST_DIR}/cmake/sdfgoptConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/sdfgoptConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/sdfg
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/sdfgoptConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/sdfgoptConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/sdfg
)

# Helpers shared by the tests of opt and of the frontends: compiling SDFGs and loading them, numeric references and
# artificial targets.
add_library(docc_test_support INTERFACE)
target_include_directories(docc_test_support INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/tests/support)
target_link_libraries(docc_test_support INTERFACE ${CMAKE_DL_LIBS})
# Generated C++ holds bfloat16 as __bf16, which not every compiler has (GCC only from 13).
include(CheckCXXSourceCompiles)
check_cxx_source_compiles("int main() { __bf16 x = 1.0f; return static_cast<float>(x) == 1.0f ? 0 : 1; }"
    DOCC_TEST_CXX_HAS_BF16)
target_compile_definitions(docc_test_support INTERFACE
    DOCC_TEST_CXX_COMPILER="${CMAKE_CXX_COMPILER}"
    DOCC_TEST_RTL_INCLUDE="${CMAKE_CURRENT_SOURCE_DIR}/../rtl/include"
    DOCC_TEST_CXX_HAS_BF16=$<BOOL:${DOCC_TEST_CXX_HAS_BF16}>
)

if(SDFG_BUILD_TESTS)
    set(INSTALL_GTEST OFF)
    add_subdirectory(tests)
endif()
