include(GoogleTest)

find_path(QANT_INCLUDE_DIR qant_native_computing_toolkit.h)
add_executable(docc-qant-version_test qant/toolkit_version_test.cpp)
target_link_libraries(docc-qant-version_test PRIVATE gtest_main docc::target::qant)
gtest_discover_tests(docc-qant-version_test PROPERTIES LABELS "docc-target-qant")

if(NOT QANT_INCLUDE_DIR)
    return()
endif()

target_compile_definitions(docc-qant-version_test PRIVATE DOCC_QANT_TEST_TOOLKIT)
target_include_directories(docc-qant-version_test PRIVATE ${QANT_INCLUDE_DIR})

add_executable(docc-target-qant_test
    qant/tensor/batchnorm_test.cpp
    qant/tensor/conv_test.cpp
    qant/tensor/matmul_test.cpp
    qant/tensor/pooling_test.cpp
    qant/tensor/relu_test.cpp
    qant/tensor/sigmoid_test.cpp
    so_compile.cpp
    test.cpp
)
target_link_libraries(docc-target-qant_test PRIVATE gtest docc::target::qant)
target_include_directories(docc-target-qant_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${QANT_INCLUDE_DIR})
target_compile_definitions(docc-target-qant_test PRIVATE
    DOCC_PATHS_BIN="${PROJECT_BINARY_DIR}"
    DOCC_PATHS_SRC="${PROJECT_SOURCE_DIR}"
)

option(DOCC_TESTS_ENABLE_DUMP "Enable dumping intermediary files of test cases" OFF)
if(DOCC_TESTS_ENABLE_DUMP)
    target_compile_definitions(docc-target-qant_test PRIVATE DOCC_TESTS_ENABLE_DUMP)
endif()

gtest_discover_tests(docc-target-qant_test PROPERTIES LABELS "docc-target-qant")
