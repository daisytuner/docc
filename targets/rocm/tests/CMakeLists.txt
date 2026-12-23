include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/5376968f6948923e2411081fd9372e71a59d8e77.zip
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

set(TEST_FILES
    blas/rocblas_test.cpp
    passes/rocm_library_node_expand_tests.cpp
    passes/rocm_library_node_rewriter_pass_test.cpp
    passes/rocm_library_node_transfer_extraction_pass_test.cpp
    rocm_device_query_test.cpp
    rocm_language_extension_test.cpp
    rocm_library_nodes_test.cpp
    rocm_mma_test.cpp
    rocm_offload_scheduler_test.cpp
    rocm_reduce_dispatcher_test.cpp
    transformations/rocblas_data_transfer_extraction_test.cpp
    transformations/rocm_offload_transform_test.cpp
    transformations/rocm_parallelize_nested_map_test.cpp
    transformations/rocm_stdlib_data_transfer_extraction_test.cpp
    transformations/rocm_transform_test.cpp
    test.cpp
)

# Now simply link against gtest or gtest_main as needed. Eg
add_executable(docc-target-rocm_test ${TEST_FILES})
target_include_directories(docc-target-rocm_test PRIVATE ./)
target_link_libraries(docc-target-rocm_test gtest_main docc::target::rocm)
if(SDFG_ENABLE_COVERAGE)
  target_compile_options(docc-target-rocm_test PRIVATE
    -fprofile-instr-generate
    -fcoverage-mapping
  )
  target_link_options(docc-target-rocm_test PRIVATE
    -fprofile-instr-generate
  )
endif()

add_test(NAME docc-target-rocm_test_test COMMAND docc-target-rocm_test)

include(GoogleTest)
gtest_discover_tests(docc-target-rocm_test
  PROPERTIES LABELS "docc-target-rocm"
)
