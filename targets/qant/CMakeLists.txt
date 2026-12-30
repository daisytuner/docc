set(SOURCE_FILES
    src/plugin.cpp
    src/qant/blas/gemm.cpp
    src/qant/dataflow/library_nodes/math/tensor/conv_node.cpp
    src/qant/dataflow/library_nodes/math/tensor/elementwise_ops/relu_node.cpp
    src/qant/dataflow/library_nodes/math/tensor/elementwise_ops/sigmoid_node.cpp
    src/qant/dataflow/library_nodes/math/tensor/matmul_node.cpp
    src/qant/dataflow/library_nodes/math/tensor/pooling_node.cpp
    src/qant/passes/reduce_quantization_pass.cpp
    src/qant/passes/remapping_pass.cpp
    src/qant/qant_offloaded_visitor.cpp
    src/qant/tensor/batchnorm_dispatcher.cpp
    src/qant/tensor/conv.cpp
    src/qant/tensor/matmul.cpp
    src/qant/tensor/qant_tensor_dispatcher.cpp
    src/qant/tensor/pooling.cpp
    src/qant/tensor/relu.cpp
    src/qant/tensor/sigmoid_dispatcher.cpp
    src/qant/tensor/unary_elementwise_base_dispatcher.cpp
    src/qant/toolkit_version.cpp
    # src/qant/transformations/einsum2qant_matmul.cpp
)

add_library(docc-target-qant
    ${SOURCE_FILES}
)
add_library(docc::target::qant ALIAS docc-target-qant)
target_include_directories(docc-target-qant
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${PARENT_PROJECT_INSTALL_PREFIX}include>
)

target_compile_definitions(docc-target-qant PUBLIC
    DOCC_HAS_TARGET_QANT
)

target_compile_options(docc-target-qant PRIVATE ${SDFG_COMPILE_OPTS})
# Sanitizers
if(SDFG_ENABLE_SANITIZER)
  target_compile_options(docc-target-qant PUBLIC ${_SAN_COMPILE_OPTS})
  target_link_options   (docc-target-qant PUBLIC ${_SAN_LINK_OPTS})
endif()

# Coverage
if(SDFG_ENABLE_COVERAGE)
  target_compile_options(docc-target-qant PRIVATE
    -fprofile-instr-generate
    -fcoverage-mapping
    -O0
    -g
    -fno-inline
  )
  target_link_options(docc-target-qant PRIVATE
    -fprofile-instr-generate
  )
endif()

target_link_libraries(docc-target-qant PUBLIC docc::core docc::opt docc::c-compile ${CMAKE_DL_LIBS})
set_target_properties(docc-target-qant PROPERTIES
    EXPORT_NAME qant
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
)

## INSTALLATION

install(TARGETS docc-target-qant
    EXPORT docc-target-qantTargets
    LIBRARY DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib COMPONENT target-qant
    ARCHIVE DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib COMPONENT target-qant
    PUBLIC_HEADER DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}include COMPONENT target-qant
    INCLUDES DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}include
)
install(DIRECTORY include/docc DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}include COMPONENT target-qant)

## CMAKE CONFIGURATION

install(EXPORT docc-target-qantTargets
    NAMESPACE docc::target::
    FILE docc-target-qantTargets.cmake
    DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib/cmake/docc COMPONENT target-qant
)

include(CMakePackageConfigHelpers)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/docc-target-qantConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

configure_package_config_file(
    ${CMAKE_CURRENT_LIST_DIR}/cmake/docc-target-qantConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/docc-target-qantConfig.cmake"
    INSTALL_DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib/cmake/docc
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/docc-target-qantConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/docc-target-qantConfigVersion.cmake"
    DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib/cmake/docc COMPONENT target-qant
)

if(SDFG_BUILD_TESTS)
    add_subdirectory(tests)
endif()

option(QANT_BUILD_PYTHON_BINDINGS "Build the optional docc-qant Python extension" OFF)
if(QANT_BUILD_PYTHON_BINDINGS)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_qant python/bindings.cpp)
    target_link_libraries(_qant PRIVATE docc::target::qant)
    install(TARGETS _qant DESTINATION docc/qant COMPONENT docc_qant)
endif()
