include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/5376968f6948923e2411081fd9372e71a59d8e77.zip
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

option(DOCC_TESTS_ENABLE_DUMP "Enable dumping intermediary files of test cases" OFF)

set(TEST_FILES
    tiles/layout_test.cpp
    tiles/tile_test.cpp
    tiles/tile_analysis_test.cpp
    tiles/reduction_analysis_test.cpp
    tiles/locality_test.cpp
    tiles/bank_conflicts_test.cpp
    tiles/buffer_layout_test.cpp
    tiles/library_nodes/pipeline_node_test.cpp
    tiles/library_nodes/tile_copy_node_test.cpp
    tiles/transformations/tile_forwarding_test.cpp
    tiles/transformations/tile_fusion_test.cpp
    tiles/transformations/software_pipelining_test.cpp
    tiles/transformations/tile_streaming_copy_test.cpp
    tiles/transformations/tile_vectorizer_test.cpp
    tiles/transformations/local_storage_test.cpp
    einsum/einsum_detection_test.cpp
    einsum/einsum_node_test.cpp
    einsum/einsum_replacement_test.cpp
    einsum/passes/einsum_passes_test.cpp
    einsum/transformations/einsum2gemm_test.cpp
    einsum/transformations/einsum_extend_test.cpp
    einsum/transformations/einsum_lift_test.cpp
    einsum/transformations/einsum_promotion_test.cpp
    fp_math/contractions/contraction_test.cpp
    fp_math/passes/approximate_math_test.cpp
    fp_math/passes/fma_fusion_test.cpp
    fp_math/passes/float_widening_test.cpp
    fp_math/passes/reciprocal_math_test.cpp
    fp_math/transformations/fuse_fma_test.cpp
    fp_math/transformations/unfuse_fma_test.cpp
    loops/passes/loop_branches_test.cpp
    loops/passes/loop_normal_form_test.cpp
    loops/passes/tiling_pass_test.cpp
    loops/transformations/collapse_to_depth_test.cpp
    loops/transformations/map_collapse_test.cpp
    loops/transformations/map_delinearize_test.cpp
    loops/transformations/loop_condition_normalize_test.cpp
    loops/transformations/loop_indvar_finalize_test.cpp
    loops/transformations/loop_rotate_test.cpp
    loops/transformations/loop_shift_test.cpp
    loops/transformations/loop_skewing_test.cpp
    loops/transformations/loop_peeling_test.cpp
    loops/transformations/loop_split_test.cpp
    loops/transformations/map_pieces_test.cpp
    loops/transformations/loop_tiling_test.cpp
    loops/transformations/loop_unroll_test.cpp
    loops/transformations/loop_unit_stride_test.cpp
    loops/transformations/multi_level_tiling_test.cpp
    loops/transformations/trivial_loop_elimination_test.cpp
    loops/transformations/unroll_transform_test.cpp
    loops/transformations/vectorize_transform_test.cpp
    code_motion/transformations/block_fission_test.cpp
    code_motion/transformations/block_split_test.cpp
    code_motion/transformations/hoist_allocation_test.cpp
    code_motion/passes/code_motion_test.cpp
    code_motion/transformations/hoist_child_test.cpp
    code_motion/transformations/move_child_test.cpp
    parallelization/analysis/parallel_patterns_test.cpp
    parallelization/passes/auto_parallelization_test.cpp
    parallelization/transformations/loop_parallelization_test.cpp
    reordering/analysis/loop_carried_dependency_analysis_test.cpp
    reordering/passes/loop_fusion/loop_fusion_by_domain_pass_test.cpp
    reordering/passes/loop_fusion/loop_fusion_pass_test.cpp
    reordering/passes/map_fusion_test.cpp
    reordering/passes/component_distribution_test.cpp
    reordering/passes/perfect_loop_distribution_test.cpp
    reordering/passes/scalar_expansion_test.cpp
    reordering/passes/stride_minimization_test.cpp
    reordering/transformations/map_fusion_test.cpp
    reordering/transformations/loop_distribute_test.cpp
    reordering/transformations/scalar_expansion_test.cpp
    reordering/transformations/loop_interchange_test.cpp
    scop/scop_test.cpp
    scop/scop_builder_test.cpp
    scop/scop_kernels_test.cpp
    passes/expansion/conv_im2col_expander_test.cpp
    passes/expansion/matmul_naive_expansion_test.cpp
    passes/offloading/data_transfer_minimization_pass_test.cpp
    passes/offloading/device_buffer_reuse_pass_test.cpp
    passes/offloading/device_resident_arg_promotion_pass_test.cpp
    analysis/data_dependency_tile_copy_test.cpp
    optimizations/parallelogram_tiling_test.cpp
    passes/redundant_load_elimination_pass_test.cpp
    passes/redundant_zero_init_elimination_pass_test.cpp
    passes/scalar_promotion_pass_test.cpp
    scheduling/target_scheduling_test.cpp
    targets/cuda/blas/cublas_test.cpp
    targets/cuda/math/batched_matmul_expander_test.cpp
    targets/cuda/cuda_graph_capture_test.cpp
    targets/cuda/cuda_kernel_test.cpp
    targets/cuda/cuda_language_extension_test.cpp
    targets/cuda/cuda_lib_dispatcher_test.cpp
    targets/cuda/cuda_library_nodes_test.cpp
    targets/cuda/cuda_offload_reduce_dispatcher_test.cpp
    targets/cuda/cuda_offload_scheduler_test.cpp
    targets/cuda/cuda_reduce_dispatcher_test.cpp
    targets/cuda/passes/cuda_library_node_expand_tests.cpp
    targets/cuda/passes/cuda_library_node_rewriter_pass_test.cpp
    targets/cuda/passes/cuda_library_node_transfer_extraction_pass_test.cpp
    targets/cuda/softmax_dispatcher_test.cpp
    targets/cuda/transformations/cublas_data_transfer_extraction_test.cpp
    targets/cuda/transformations/cuda_offload_transform_test.cpp
    targets/cuda/transformations/cuda_parallelize_nested_map_test.cpp
    targets/cuda/transformations/cuda_stdlib_data_transfer_extraction_test.cpp
    targets/cuda/transformations/cuda_transform_im2col_test.cpp
    targets/gpu/gpu_post_schedule_test.cpp
    targets/gpu/gpu_static_storage_test.cpp
    targets/gpu/gpu_stream_setter_link_test.cpp
    targets/gpu/gpu_mma_pointer_access_test.cpp
    targets/gpu/gpu_tile_arrival_test.cpp
    targets/gpu/passes/gpu_control_flow_offload_pass_test.cpp
    targets/gpu/passes/gpu_embedding_expansion_test.cpp
    targets/gpu/passes/gpu_nested_offload_pass_test.cpp
    targets/gpu/passes/lanes_map_predication_test.cpp
    targets/gpu/transformations/gpu_offload_nested_loop_test.cpp
    targets/gpu/transformations/gpu_tensor_allocation_size_offload_test.cpp
    targets/gpu/wave_convergence_test.cpp
    targets/rocm/rocm_device_query_test.cpp
    targets/gpu/wave_map_test.cpp
    targets/rocm/blas/rocblas_test.cpp
    targets/rocm/passes/rocm_library_node_expand_tests.cpp
    targets/rocm/passes/rocm_library_node_rewriter_pass_test.cpp
    targets/rocm/passes/rocm_library_node_transfer_extraction_pass_test.cpp
    targets/rocm/rocm_language_extension_test.cpp
    targets/rocm/rocm_library_nodes_test.cpp
    targets/rocm/rocm_mma_test.cpp
    targets/rocm/rocm_offload_scheduler_test.cpp
    targets/rocm/rocm_reduce_dispatcher_test.cpp
    targets/rocm/transformations/rocblas_data_transfer_extraction_test.cpp
    targets/rocm/transformations/rocm_offload_transform_test.cpp
    targets/rocm/transformations/rocm_parallelize_nested_map_test.cpp
    targets/rocm/transformations/rocm_stdlib_data_transfer_extraction_test.cpp
    targets/rocm/transformations/rocm_transform_test.cpp
    transformations/nest_annotations_test.cpp
    transformations/redundant_zero_init_elimination_test.cpp
    transformations/stream_k_test.cpp
    transformations/recorder_test.cpp
    transformations/transformation_serialization_test.cpp
    test.cpp
)

# Link against gtest (not gtest_main) because test.cpp already provides a main method
add_executable(sdfgopt_test ${TEST_FILES})
target_include_directories(sdfgopt_test PRIVATE ./)
target_link_libraries(sdfgopt_test gtest sdfg::opt)
# Numeric tests compile generated code with the project's compiler and load it.
target_link_libraries(sdfgopt_test docc_test_support)
if(DOCC_BUILD_TARGET_TENSTORRENT)
    target_link_libraries(sdfgopt_test docc::target::tenstorrent)
endif()
if(SDFG_ENABLE_COVERAGE)
  target_compile_options(sdfgopt_test PRIVATE
    -fprofile-instr-generate
    -fcoverage-mapping
  )
  target_link_options(sdfgopt_test PRIVATE
    -fprofile-instr-generate
  )
endif()
if(DOCC_TESTS_ENABLE_DUMP)
    target_compile_definitions(sdfgopt_test PRIVATE
        DOCC_TESTS_ENABLE_DUMP
    )
endif()

add_test(NAME sdfgopt_test_test COMMAND sdfgopt_test)

include(GoogleTest)
gtest_discover_tests(sdfgopt_test
  PROPERTIES LABELS "sdfgopt"
)
