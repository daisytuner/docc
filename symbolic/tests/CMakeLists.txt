include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/5376968f6948923e2411081fd9372e71a59d8e77.zip
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

option(DOCC_TESTS_ENABLE_DUMP "Enable dumping intermediary files of test cases" OFF)

set(TEST_FILES
    symbolic/assumptions_test.cpp
    symbolic/conditions/bounds_test.cpp
    symbolic/conditions/conjunctive_normal_form_test.cpp
    symbolic/conditions/operations_test.cpp
    symbolic/delinearization_test.cpp
    symbolic/extreme_values_test.cpp
    symbolic/integer_division_test.cpp
    symbolic/loops/pieces_test.cpp
    symbolic/loops/projections_test.cpp
    symbolic/isl_maps_test.cpp
    symbolic/maps_test.cpp
    symbolic/polyhedral_test.cpp
    symbolic/polynomials_test.cpp
    symbolic/sets_test.cpp
    symbolic/symbolic_test.cpp
    test.cpp
)

# Link against gtest (not gtest_main) because test.cpp already provides a main method
add_executable(docc-symbolic_test ${TEST_FILES})
target_include_directories(docc-symbolic_test PRIVATE ./)
target_link_libraries(docc-symbolic_test gtest docc::symbolic)
if(DOCC_TESTS_ENABLE_DUMP)
    target_compile_definitions(docc-symbolic_test PRIVATE
        DOCC_TESTS_ENABLE_DUMP
    )
endif()
if(SDFG_ENABLE_COVERAGE)
target_compile_options(docc-symbolic_test PRIVATE
  -fprofile-instr-generate
  -fcoverage-mapping
)
target_link_options(docc-symbolic_test PRIVATE
  -fprofile-instr-generate
)
endif()

add_test(NAME docc-symbolic_test_test COMMAND docc-symbolic_test)

include(GoogleTest)
gtest_discover_tests(docc-symbolic_test
  PROPERTIES LABELS "docc-symbolic"
)
