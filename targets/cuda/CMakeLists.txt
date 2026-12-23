
set(SOURCE_FILES
    src/cuda/target.cpp
    src/cuda/blas/batched_gemm.cpp
    src/cuda/blas/dot.cpp
    src/cuda/blas/gemm.cpp
    src/cuda/blas/utils.cpp
    src/cuda/codegen/cuda_language_extension.cpp
    src/cuda/cuda_arch.cpp
    src/cuda/cuda.cpp
    src/cuda/cuda_data_offloading_node.cpp
    src/cuda/cuda_map_dispatcher.cpp
    src/cuda/cuda_mma_fragment_dispatcher.cpp
    src/cuda/cuda_offload_dispatcher_strategy.cpp
    src/cuda/cuda_offload_scheduler.cpp
    src/cuda/cuda_reduce_dispatcher.cpp
    src/cuda/math/tensor/batched_matmul_expander.cpp
    src/cuda/math/tensor/batchnorm_expander.cpp
    src/cuda/math/tensor/concat_expander.cpp
    src/cuda/math/tensor/softmax.cpp
    src/cuda/passes/cuda_control_flow_offload_pass.cpp
    src/cuda/passes/cuda_library_node_expansion_pass.cpp
    src/cuda/passes/cuda_library_node_rewriter_pass.cpp
    src/cuda/passes/cuda_library_node_transfer_extraction_pass.cpp
    src/cuda/plugin.cpp
    src/cuda/stdlib/memcpy.cpp
    src/cuda/stdlib/memset.cpp
    src/cuda/tiles/pipeline_node.cpp
    src/cuda/tiles/tile_copy_node.cpp
    src/cuda/transformations/cublas_data_transfer_extraction.cpp
    src/cuda/transformations/cuda_offload_transform.cpp
    src/cuda/transformations/cuda_parallelize_nested_map.cpp
    src/cuda/transformations/cuda_softmax_data_transfer_extraction.cpp
    src/cuda/transformations/cuda_stdlib_data_transfer_extraction.cpp
    src/cuda/transformations/cuda_transform.cpp
    src/cuda/util/cuda_query_compute_capability.cpp
)

add_library(docc-target-cuda
    ${SOURCE_FILES}
)
add_library(docc::target::cuda ALIAS docc-target-cuda)
target_include_directories(docc-target-cuda
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${PARENT_PROJECT_INSTALL_PREFIX}include>
)

target_compile_definitions(docc-target-cuda PUBLIC
    DOCC_HAS_TARGET_CUDA
)

target_compile_options(docc-target-cuda PRIVATE ${SDFG_COMPILE_OPTS})
# Sanitizers
if(SDFG_ENABLE_SANITIZER)
  target_compile_options(docc-target-cuda PUBLIC ${_SAN_COMPILE_OPTS})
  target_link_options   (docc-target-cuda PUBLIC ${_SAN_LINK_OPTS})
endif()

# Coverage
if(SDFG_ENABLE_COVERAGE)
  target_compile_options(docc-target-cuda PRIVATE
    -fprofile-instr-generate
    -fcoverage-mapping
    -O0
    -g
    -fno-inline
  )
  target_link_options(docc-target-cuda PRIVATE
    -fprofile-instr-generate
  )
endif()

target_link_libraries(docc-target-cuda PUBLIC docc::core docc::opt docc::c-compile)
set_target_properties(docc-target-cuda PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
)

## INSTALLATION

install(TARGETS docc-target-cuda
    EXPORT docc-target-cudaTargets
    LIBRARY DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib COMPONENT target-cuda
    ARCHIVE DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib COMPONENT target-cuda
    PUBLIC_HEADER DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}include COMPONENT target-cuda
    INCLUDES DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}include
)
install(DIRECTORY include/docc DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}include COMPONENT target-cuda)

## CMAKE CONFIGURATION

install(EXPORT docc-target-cudaTargets
    NAMESPACE docc::target::
    FILE docc-target-cudaTargets.cmake
    DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib/cmake/docc COMPONENT target-cuda
)

include(CMakePackageConfigHelpers)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/docc-target-cudaConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

configure_package_config_file(
    ${CMAKE_CURRENT_LIST_DIR}/cmake/docc-target-cudaConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/docc-target-cudaConfig.cmake"
    INSTALL_DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib/cmake/docc
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/docc-target-cudaConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/docc-target-cudaConfigVersion.cmake"
    DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib/cmake/docc COMPONENT target-cuda
)

if(SDFG_BUILD_TESTS)
    set(INSTALL_GTEST OFF)
    add_subdirectory(tests)
endif()

#add_subdirectory(util)
