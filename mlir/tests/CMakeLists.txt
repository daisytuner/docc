include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/5376968f6948923e2411081fd9372e71a59d8e77.zip
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

option(DOCC_TESTS_ENABLE_DUMP "Enable dumping intermediary files of test cases" OFF)

set(TEST_FILES
    arithmetic.cpp
    basics.cpp
    ml/attention.cpp
    ml/batchnorm.cpp
    ml/conv2d.cpp
    ml/linear.cpp
    test.cpp
    types.cpp
)

# Link against gtest (not gtest_main) because test.cpp already provides a main method
add_executable(docc_mlir_test ${TEST_FILES})
target_include_directories(docc_mlir_test PRIVATE ./)
target_link_libraries(docc_mlir_test
  gtest
  docc_mlir
  MLIRExecutionEngine
  mlir_c_runner_utils
  MLIRArithToLLVM
  MLIRBufferizationPipelines
  MLIRBufferizationToMemRef
  MLIRFuncToLLVM
  MLIRLLVMCommonConversion
  MLIRTargetLLVMIRExport
  MLIRToLLVMIRTranslationRegistration
)
if(DOCC_TESTS_ENABLE_DUMP)
    target_compile_definitions(docc_mlir_test PRIVATE
        DOCC_TESTS_ENABLE_DUMP
    )
endif()
if(SDFG_ENABLE_COVERAGE)
target_compile_options(docc_mlir_test PRIVATE
  -fprofile-instr-generate
  -fcoverage-mapping
)
target_link_options(docc_mlir_test PRIVATE
  -fprofile-instr-generate
)
endif()

add_test(NAME docc_mlir_test_test COMMAND docc_mlir_test)

include(GoogleTest)
gtest_discover_tests(docc_mlir_test
  PROPERTIES LABELS "docc_mlir"
)
