
set(SOURCE_FILES
    src/omp/codegen/omp_map_dispatcher.cpp
    src/omp/transformations/omp_transform.cpp
    src/omp/omp_scheduler.cpp
    src/omp/target.cpp
)

add_library(docc-target-omp
    ${SOURCE_FILES}
)
add_library(docc::target::omp ALIAS docc-target-omp)
target_include_directories(docc-target-omp
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${PARENT_PROJECT_INSTALL_PREFIX}include>
)

target_compile_definitions(docc-target-omp PUBLIC
    DOCC_HAS_TARGET_OMP
)

target_compile_options(docc-target-omp PRIVATE ${SDFG_COMPILE_OPTS})
# Sanitizers
if(SDFG_ENABLE_SANITIZER)
  target_compile_options(docc-target-omp PUBLIC ${_SAN_COMPILE_OPTS})
  target_link_options   (docc-target-omp PUBLIC ${_SAN_LINK_OPTS})
endif()

# Coverage
if(SDFG_ENABLE_COVERAGE)
  target_compile_options(docc-target-omp PRIVATE
    -fprofile-instr-generate
    -fcoverage-mapping
    -O0
    -g
    -fno-inline
  )
  target_link_options(docc-target-omp PRIVATE
    -fprofile-instr-generate
  )
endif()

target_link_libraries(docc-target-omp PUBLIC docc::core docc::opt docc::c-compile)
set_target_properties(docc-target-omp PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
)

## INSTALLATION

install(TARGETS docc-target-omp
    EXPORT docc-target-ompTargets
    LIBRARY DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib COMPONENT target-omp
    ARCHIVE DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib COMPONENT target-omp
    PUBLIC_HEADER DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}include COMPONENT target-omp
    INCLUDES DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}include
)
install(DIRECTORY include/docc DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}include COMPONENT target-omp)

## CMAKE CONFIGURATION

install(EXPORT docc-target-ompTargets
    NAMESPACE docc::target::
    FILE docc-target-ompTargets.cmake
    DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib/cmake/docc COMPONENT target-omp
)

include(CMakePackageConfigHelpers)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/docc-target-ompConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

configure_package_config_file(
    ${CMAKE_CURRENT_LIST_DIR}/cmake/docc-target-ompConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/docc-target-ompConfig.cmake"
    INSTALL_DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib/cmake/docc
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/docc-target-ompConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/docc-target-ompConfigVersion.cmake"
    DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib/cmake/docc COMPONENT target-omp
)

if(SDFG_BUILD_TESTS)
    set(INSTALL_GTEST OFF)
    add_subdirectory(tests)
endif()

#add_subdirectory(rt)
