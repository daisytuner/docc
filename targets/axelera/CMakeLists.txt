set(SOURCE_FILES
    src/axelera/analysis/block_copies.cpp
    src/axelera/analysis/container_elements.cpp
    src/axelera/analysis/container_sites.cpp
    src/axelera/analysis/core_plan.cpp
    src/axelera/analysis/declarations.cpp
    src/axelera/analysis/datapath_nest.cpp
    src/axelera/instrumentation/dma_traffic.cpp
    src/axelera/analysis/mvm.cpp
    src/axelera/analysis/programs.cpp
    src/axelera/analysis/row_program.cpp
    src/axelera/analysis/staging_copy.cpp
    src/axelera/codegen/code_generator.cpp
    src/axelera/codegen/datapath.cpp
    src/axelera/codegen/datapath_dispatcher.cpp
    src/axelera/codegen/language_extension.cpp
    src/axelera/codegen/lookup_tables.cpp
    src/axelera/codegen/program_emitter.cpp
    src/axelera/codegen/python_language_extension.cpp
    src/axelera/einsum/mvm_einsum.cpp
    src/axelera/einsum/mvm_build.cpp
    src/axelera/legality/datapath.cpp
    src/axelera/legality/legality.cpp
    src/axelera/legality/stencil.cpp
    src/axelera/library_nodes/imc_load_node.cpp
    src/axelera/library_nodes/lane_gather_node.cpp
    src/axelera/scheduling/loop_scheduler.cpp
    src/axelera/machine.cpp
    src/axelera/passes/column_broadcast.cpp
    src/axelera/passes/float_contraction_check.cpp
    src/axelera/passes/gemm_batching.cpp
    src/axelera/passes/gemm_packing.cpp
    src/axelera/passes/indexed_store.cpp
    src/axelera/passes/indirect_staging.cpp
    src/axelera/passes/initialization_folding.cpp
    src/axelera/passes/l2_placement.cpp
    src/axelera/passes/lane_layout.cpp
    src/axelera/passes/library_node_mapping.cpp
    src/axelera/passes/load_split.cpp
    src/axelera/scheduling/normal_form.cpp
    src/axelera/passes/placed_copy.cpp
    src/axelera/passes/program_fusion.cpp
    src/axelera/passes/reduction_init_split.cpp
    src/axelera/passes/reduction_store.cpp
    src/axelera/passes/row_collapse.cpp
    src/axelera/passes/row_epilogue_fusion.cpp
    src/axelera/passes/row_fusion.cpp
    src/axelera/passes/matvec_expansion.cpp
    src/axelera/passes/short_contraction_unroll.cpp
    src/axelera/plugin.cpp
    src/axelera/scheduling/sdfg_scheduler.cpp
    src/axelera/target.cpp
    src/axelera/tiles/stencil_tiling.cpp
    src/axelera/tiles/tile_forwarding.cpp
    src/axelera/transformations/array_padding.cpp
    src/axelera/transformations/array_permute.cpp
    src/axelera/transformations/axelera_transform.cpp
    src/axelera/transformations/utils.cpp
    src/axelera/transformations/outer_map_fusion.cpp
)

add_library(docc-target-axelera
    ${SOURCE_FILES}
)
add_library(docc::target::axelera ALIAS docc-target-axelera)
target_include_directories(docc-target-axelera
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${PARENT_PROJECT_INSTALL_PREFIX}include>
)
target_compile_definitions(docc-target-axelera PUBLIC
    DOCC_HAS_TARGET_AXELERA
)
target_compile_options(docc-target-axelera PRIVATE ${SDFG_COMPILE_OPTS})
if(SDFG_ENABLE_SANITIZER)
  target_compile_options(docc-target-axelera PUBLIC ${_SAN_COMPILE_OPTS})
  target_link_options   (docc-target-axelera PUBLIC ${_SAN_LINK_OPTS})
endif()

if(SDFG_ENABLE_COVERAGE)
  target_compile_options(docc-target-axelera PRIVATE
    -fprofile-instr-generate
    -fcoverage-mapping
    -O0
    -g
    -fno-inline
  )
  target_link_options(docc-target-axelera PRIVATE
    -fprofile-instr-generate
  )
endif()

target_link_libraries(docc-target-axelera PUBLIC docc::core docc::opt docc::rpc)
set_target_properties(docc-target-axelera PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
)

# The processor models are compiled into the library, so the target never looks for them on disk: one
# processor-models/axelera-<generation>.json per generation the target compiles for (see Arch in machine.h).
set(AXELERA_GENERATIONS metis)
set(AXELERA_PROCESSOR_MODELS "")
foreach(generation IN LISTS AXELERA_GENERATIONS)
    set(model "${CMAKE_CURRENT_SOURCE_DIR}/processor-models/axelera-${generation}.json")
    file(READ "${model}" json)
    string(APPEND AXELERA_PROCESSOR_MODELS "    {\"${generation}\", R\"json(${json})json\"},\n")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${model}")
endforeach()
configure_file(
    src/axelera/processor_models_json.h.in "${CMAKE_CURRENT_BINARY_DIR}/generated/processor_models_json.h" @ONLY
)
target_include_directories(docc-target-axelera PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")

## INSTALLATION

install(TARGETS docc-target-axelera
    EXPORT docc-target-axeleraTargets
    LIBRARY DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib COMPONENT target-axelera
    ARCHIVE DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib COMPONENT target-axelera
    PUBLIC_HEADER DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}include COMPONENT target-axelera
    INCLUDES DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}include
)
install(DIRECTORY include/docc DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}include COMPONENT target-axelera)

## CMAKE CONFIGURATION

install(EXPORT docc-target-axeleraTargets
    NAMESPACE docc::target::
    FILE docc-target-axeleraTargets.cmake
    DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib/cmake/docc COMPONENT target-axelera
)

include(CMakePackageConfigHelpers)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/docc-target-axeleraConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
configure_package_config_file(
    ${CMAKE_CURRENT_LIST_DIR}/cmake/docc-target-axeleraConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/docc-target-axeleraConfig.cmake"
    INSTALL_DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib/cmake/docc
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/docc-target-axeleraConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/docc-target-axeleraConfigVersion.cmake"
    DESTINATION ${PARENT_PROJECT_INSTALL_PREFIX}lib/cmake/docc COMPONENT target-axelera
)

if(SDFG_BUILD_TESTS)
    set(INSTALL_GTEST OFF)
    add_subdirectory(tests)
endif()
