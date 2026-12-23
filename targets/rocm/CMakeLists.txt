
set(SOURCE_FILES
    src/rocm/target.cpp
    src/rocm/blas/batched_gemm.cpp
    src/rocm/blas/dot.cpp
    src/rocm/blas/gemm.cpp
    src/rocm/blas/utils.cpp
    src/rocm/codegen/rocm_language_extension.cpp
    src/rocm/math/tensor/batched_matmul_expander.cpp
    src/rocm/math/tensor/concat_expander.cpp
    src/rocm/passes/rocm_control_flow_offload_pass.cpp
    src/rocm/passes/rocm_library_node_expansion_pass.cpp
    src/rocm/passes/rocm_library_node_rewriter_pass.cpp
    src/rocm/passes/rocm_library_node_transfer_extraction_pass.cpp
    src/rocm/plugin.cpp
    src/rocm/rocm_arch.cpp
    src/rocm/rocm.cpp
    src/rocm/rocm_data_offloading_node.cpp
    src/rocm/rocm_map_dispatcher.cpp
    src/rocm/rocm_mma_bare_dispatcher.cpp
    src/rocm/rocm_mma_fragment_dispatcher.cpp
    src/rocm/rocm_offload_dispatcher_strategy.cpp
    src/rocm/rocm_offload_scheduler.cpp
    src/rocm/rocm_reduce_dispatcher.cpp
    src/rocm/stdlib/memcpy.cpp
    src/rocm/stdlib/memset.cpp
    src/rocm/tiles/pipeline_node.cpp
    src/rocm/tiles/tile_copy_node.cpp
    src/rocm/transformations/rocblas_data_transfer_extraction.cpp
    src/rocm/transformations/rocm_mma_transform.cpp
    src/rocm/transformations/rocm_offload_transform.cpp
    src/rocm/transformations/rocm_parallelize_nested_map.cpp
    src/rocm/transformations/rocm_stdlib_data_transfer_extraction.cpp
    src/rocm/transformations/rocm_transform.cpp
    src/rocm/util/rocm_query_arch.cpp
)

add_library(docc-target-rocm
    ${SOURCE_FILES}
)
add_library(docc::target::rocm ALIAS docc-target-rocm)
target_include_directories(docc-target-rocm
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${PARENT_PROJECT_INSTALL_PREFIX}include>
)

target_compile_definitions(docc-target-rocm PUBLIC
    DOCC_HAS_TARGET_ROCM
)

target_compile_options(docc-target-rocm PRIVATE ${SDFG_COMPILE_OPTS})
# Sanitizers
if(SDFG_ENABLE_SANITIZER)
  target_compile_options(docc-target-rocm PUBLIC ${_SAN_COMPILE_OPTS})
  target_link_options   (docc-target-rocm PUBLIC ${_SAN_LINK_OPTS})
endif()

# Coverage
if(SDFG_ENABLE_COVERAGE)
  target_compile_options(docc-target-rocm PRIVATE
    -fprofile-instr-generate
    -fcoverage-mapping
    -O0
    -g
    -fno-inline
  )
  target_link_options(docc-target-rocm PRIVATE
    -fprofile-instr-generate
  )
endif()

target_link_libraries(docc-target-rocm PUBLIC docc::core docc::opt docc::c-compile)
set_target_properties(docc-target-rocm PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
)

## INSTALLATION

install(TARGETS docc-target-rocm
    EXPORT docc-target-rocmTargets
    LIBRARY DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib COMPONENT target-rocm
    ARCHIVE DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib COMPONENT target-rocm
    PUBLIC_HEADER DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}include COMPONENT target-rocm
    INCLUDES DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}include
)
install(DIRECTORY include/docc DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}include COMPONENT target-rocm)

## CMAKE CONFIGURATION

install(EXPORT docc-target-rocmTargets
    NAMESPACE docc::target::
    FILE docc-target-rocmTargets.cmake
    DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib/cmake/docc COMPONENT target-rocm
)

include(CMakePackageConfigHelpers)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/docc-target-rocmConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

configure_package_config_file(
    ${CMAKE_CURRENT_LIST_DIR}/cmake/docc-target-rocmConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/docc-target-rocmConfig.cmake"
    INSTALL_DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib/cmake/docc
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/docc-target-rocmConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/docc-target-rocmConfigVersion.cmake"
    DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib/cmake/docc COMPONENT target-rocm
)

if(SDFG_BUILD_TESTS)
    set(INSTALL_GTEST OFF)
    add_subdirectory(tests)
endif()

#add_subdirectory(util)
