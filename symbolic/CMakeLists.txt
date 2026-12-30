include(GNUInstallDirs)

# Enable packaging of symengine
set(_CMAKE_INSTALL_DEFAULT_COMPONENT_NAME ${CMAKE_INSTALL_DEFAULT_COMPONENT_NAME})
set(CMAKE_INSTALL_DEFAULT_COMPONENT_NAME sdfglib-development)

set(WITH_SYMENGINE_THREAD_SAFE ON CACHE BOOL "override" FORCE)
set(WITH_SYMENGINE_RCP ON CACHE BOOL "override" FORCE)
set(_BUILD_TESTS ${BUILD_TESTS})
set(BUILD_TESTS OFF)

add_subdirectory(third-party/symengine)
# Restore install dirs for sub-projects to avoid conflicts
set(CMAKE_INSTALL_DEFAULT_COMPONENT_NAME ${_CMAKE_INSTALL_DEFAULT_COMPONENT_NAME})
set(BUILD_TESTS ${_BUILD_TESTS})

# Find the ISL library
find_package(PkgConfig REQUIRED)
pkg_check_modules(ISL REQUIRED IMPORTED_TARGET isl)

set(SOURCE_FILES
    src/symbolic/loops/domain.cpp
    src/symbolic/loops/pieces.cpp
    src/symbolic/loops/projections.cpp
    src/symbolic/expressions/pieces.cpp
    src/symbolic/conditions/bounds.cpp
    src/symbolic/conditions/conjunctive_normal_form.cpp
    src/symbolic/conditions/operations.cpp
    src/symbolic/assumptions.cpp
    src/symbolic/indexing/delinearization.cpp
    src/symbolic/extreme_values.cpp
    src/symbolic/maps.cpp
    src/symbolic/polyhedral.cpp
    src/symbolic/polynomials.cpp
    src/symbolic/sets.cpp
    src/symbolic/symbolic.cpp
    src/symbolic/utils.cpp
)

# Original Library
add_library(docc-symbolic
    ${SOURCE_FILES}
)
target_include_directories(docc-symbolic PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
add_library(docc::symbolic ALIAS docc-symbolic)
target_include_directories(docc-symbolic
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third-party/symengine>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/third-party/symengine>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third-party/symengine/symengine/utilities/cereal/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/third-party/symengine/symengine/utilities/cereal/include>
)

target_compile_options(docc-symbolic PRIVATE ${SDFG_COMPILE_OPTS})
# Sanitizers
if(SDFG_ENABLE_SANITIZER)
  target_compile_options(docc-symbolic PUBLIC ${_SAN_COMPILE_OPTS})
  target_link_options   (docc-symbolic PUBLIC ${_SAN_LINK_OPTS})
endif()

# Add coverage flags if enabled
if(SDFG_ENABLE_COVERAGE)
  target_compile_options(docc-symbolic PRIVATE
    -fprofile-instr-generate
    -fcoverage-mapping
    -O0
    -g
    -fno-inline
  )
  target_link_options(docc-symbolic PRIVATE
    -fprofile-instr-generate
  )
endif()

target_link_libraries(docc-symbolic PUBLIC
    PkgConfig::ISL
    symengine
)
set_target_properties(docc-symbolic PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
)

## INSTALLATION

install(TARGETS docc-symbolic
    EXPORT docc-symbolicTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT sdfglib-development
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT sdfglib-development
    PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} COMPONENT sdfglib-development
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(DIRECTORY include/sdfg DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} COMPONENT sdfglib-development)
install(DIRECTORY include/docc DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} COMPONENT sdfglib-development)

## CMAKE CONFIGURATION

install(EXPORT docc-symbolicTargets
    NAMESPACE docc::
    FILE docc-symbolicTargets.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/docc-symbolic
    COMPONENT sdfglib-development
)

include(CMakePackageConfigHelpers)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/docc-symbolicConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

configure_package_config_file(
    ${CMAKE_CURRENT_LIST_DIR}/cmake/docc-symbolicConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/docc-symbolicConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/docc-symbolic
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/docc-symbolicConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/docc-symbolicConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/docc-symbolic
    COMPONENT sdfglib-development
)

if(SDFG_BUILD_TESTS)
    set(INSTALL_GTEST OFF)
    add_subdirectory(tests)
endif()
