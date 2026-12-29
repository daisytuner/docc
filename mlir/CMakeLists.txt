cmake_minimum_required(VERSION 3.26)

project(mlir-sdfg VERSION 0.0.1 DESCRIPTION "MLIR to SDFG Conversion Library")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Suppress SymEngine compilation warnings
add_compile_options(-Wno-suggest-override)
add_compile_options(-Wno-non-virtual-dtor)
add_compile_options(-Wno-ignored-qualifiers)

# This project is not built by default
# Enable with: cmake -DDOCC_BUILD_MLIR=ON

# Find MLIR and LLVM - canonical way for MLIR projects
find_package(MLIR REQUIRED CONFIG)
find_package(LLVM REQUIRED CONFIG)

message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

# Add MLIR and LLVM CMake module paths - this is the canonical way
# This gives access to AddMLIR, AddLLVM, and other MLIR CMake functions
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

# Include MLIR/LLVM CMake modules
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

# MLIR/LLVM paths
include_directories(SYSTEM ${LLVM_INCLUDE_DIRS})
include_directories(SYSTEM ${MLIR_INCLUDE_DIRS})
include_directories(${PROJECT_SOURCE_DIR}/include)
include_directories(${PROJECT_BINARY_DIR}/include)

link_directories(${LLVM_BUILD_LIBRARY_DIR})
add_definitions(${LLVM_DEFINITIONS})

add_subdirectory(include/mlir)

add_subdirectory(lib)
add_subdirectory(tools)

set(SOURCE_FILES
    src/lifting/module_to_sdfg.cpp
    src/mlir/execution_engine.cpp
    src/mlir/mlir_program.cpp
)

add_library(docc_mlir
    ${SOURCE_FILES}
)
target_include_directories(docc_mlir
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_compile_options(docc_mlir PRIVATE ${SDFG_COMPILE_OPTS})

# Sanitizers
if(SDFG_ENABLE_SANITIZER)
    target_compile_options(docc_mlir PUBLIC ${_SAN_COMPILE_OPTS})
    target_link_options(docc_mlir PUBLIC ${_SAN_LINK_OPTS})
endif()

# Coverage
if(SDFG_ENABLE_COVERAGE)
    target_compile_options(docc_mlir PRIVATE
        -fprofile-instr-generate
        -fcoverage-mapping
        -O0
        -g
        -fno-inline
    )
    target_link_options(docc_mlir PRIVATE
        -fprofile-instr-generate
    )
endif()

target_link_libraries(docc_mlir PUBLIC
    # Core MLIR
    MLIRIR
    MLIRSupport
    MLIRParser
    MLIRPass

    # Only the dialects we use
    MLIRArithDialect
    MLIRControlFlowDialect
    MLIRFuncDialect
    MLIRLinalgCustomDialect
    MLIRLinalgDialect
    MLIRLinalgTransforms
    MLIRMathDialect
    MLIRControlFlowToLLVM
    MLIRMemRefTransforms
    MLIRSCFToControlFlow
    MLIRTensorDialect

    # Linalg passes (for convert())
    MLIRLinalgCustomTransforms

    # SDFG target and libraries
    MLIRTargetSDFG
    sdfg::sdfg
    sdfg::opt
    sdfg::rpc
    docc::c-compile
)
set_target_properties(docc_mlir PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
)

option(MLIR_BUILD_TESTS "Build tests" ON)
if(MLIR_BUILD_TESTS)
    add_subdirectory(tests)
endif()

option(MLIR_BUILD_BINDINGS "Build MLIR bindings" ON)
if(MLIR_BUILD_BINDINGS)
    add_subdirectory(bindings)
endif()
