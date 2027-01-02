include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/5376968f6948923e2411081fd9372e71a59d8e77.zip
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

set(TEST_FILES
    test.cpp
    library_node_mapper_test.cpp
)

# Link against gtest (not gtest_main) because test.cpp already provides a main method
add_executable(docc-target-tenstorrent_test ${TEST_FILES})
target_include_directories(docc-target-tenstorrent_test PRIVATE ./)
target_link_libraries(docc-target-tenstorrent_test gtest sdfg::opt docc::target::tenstorrent)
if(SDFG_ENABLE_COVERAGE)
  target_compile_options(docc-target-tenstorrent_test PRIVATE
    -fprofile-instr-generate
    -fcoverage-mapping
  )
  target_link_options(docc-target-tenstorrent_test PRIVATE
    -fprofile-instr-generate
  )
endif()

add_test(NAME docc-target-tenstorrent_test_test COMMAND docc-target-tenstorrent_test)

include(GoogleTest)
gtest_discover_tests(docc-target-tenstorrent_test
  PROPERTIES LABELS "docc-target-tenstorrent"
)
