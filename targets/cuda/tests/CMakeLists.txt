include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/5376968f6948923e2411081fd9372e71a59d8e77.zip
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

set(TEST_FILES
    blas/cublas_test.cpp
    cuda_graph_capture_test.cpp
    cuda_kernel_test.cpp
    cuda_language_extension_test.cpp
    cuda_lib_dispatcher_test.cpp
    cuda_library_nodes_test.cpp
    cuda_offload_reduce_dispatcher_test.cpp
    cuda_offload_scheduler_test.cpp
    cuda_reduce_dispatcher_test.cpp
    passes/cuda_library_node_expand_tests.cpp
    passes/cuda_library_node_rewriter_pass_test.cpp
    passes/cuda_library_node_transfer_extraction_pass_test.cpp
    softmax_dispatcher_test.cpp
    transformations/cublas_data_transfer_extraction_test.cpp
    transformations/cuda_offload_transform_test.cpp
    transformations/cuda_parallelize_nested_map_test.cpp
    transformations/cuda_stdlib_data_transfer_extraction_test.cpp
    transformations/cuda_transform_im2col_test.cpp
    test.cpp
)

# Now simply link against gtest or gtest_main as needed. Eg
add_executable(docc-target-cuda_test ${TEST_FILES})
target_include_directories(docc-target-cuda_test PRIVATE ./)
target_link_libraries(docc-target-cuda_test gtest_main docc::target::cuda)
if(SDFG_ENABLE_COVERAGE)
  target_compile_options(docc-target-cuda_test PRIVATE
    -fprofile-instr-generate
    -fcoverage-mapping
  )
  target_link_options(docc-target-cuda_test PRIVATE
    -fprofile-instr-generate
  )
endif()

add_test(NAME docc-target-cuda_test_test COMMAND docc-target-cuda_test)

include(GoogleTest)
gtest_discover_tests(docc-target-cuda_test
  PROPERTIES LABELS "docc-target-cuda"
)
