include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/5376968f6948923e2411081fd9372e71a59d8e77.zip
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(docc-target-axelera_test
    main.cpp
    analysis/core_plan_test.cpp
    analysis/mvm_test.cpp
    codegen/axscript_test.cpp
    codegen/lookup_tables_test.cpp
    codegen/python_language_extension_test.cpp
    codegen/transpose_test.cpp
    machine_test.cpp
    scheduling/normal_form_test.cpp
    transformations/array_permute_test.cpp
    transformations/axelera_transform_test.cpp
    transformations/outer_map_fusion_test.cpp
)
target_include_directories(docc-target-axelera_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(docc-target-axelera_test gtest docc::target::axelera)

include(GoogleTest)
gtest_discover_tests(docc-target-axelera_test)
