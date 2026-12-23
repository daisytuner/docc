include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/5376968f6948923e2411081fd9372e71a59d8e77.zip
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

option(DOCC_TESTS_ENABLE_DUMP "Enable dumping intermediary files of test cases" OFF)

set(TEST_FILES
    analysis/arguments_analysis_test.cpp
    analysis/assumptions_analysis_test.cpp
    analysis/control_flow_analysis_test.cpp
    memory/reaching_definitions_test.cpp
    analysis/loop_analysis_info_test.cpp
    analysis/loop_analysis_test.cpp
    analysis/type_analysis_test.cpp
    analysis/users_test.cpp
    memory/accesses_test.cpp
    memory/layout_test.cpp
    memory/lifetime_test.cpp
    memory/pointer_test.cpp
    memory/region_test.cpp
    builder/function_builder_test.cpp
    builder/sdfg_builder_test.cpp
    builder/structured_sdfg_builder_test.cpp
    builder/structured_sdfg_conversion_test.cpp
    codegen/code_generators/c_code_generator_test.cpp
    codegen/code_generators/cpp_code_generator_test.cpp
    codegen/dispatchers/block_dispatcher_test.cpp
    codegen/dispatchers/for_dispatcher_test.cpp
    codegen/dispatchers/if_else_dispatcher_test.cpp
    codegen/dispatchers/map_dispatcher_test.cpp
    codegen/dispatchers/node_dispatcher_factory_test.cpp
    codegen/dispatchers/node_dispatcher_test.cpp
    codegen/dispatchers/reduce_dispatcher_test.cpp
    codegen/dispatchers/sequence_dispatcher_test.cpp
    codegen/dispatchers/while_dispatcher_test.cpp
    codegen/instrumentation/arg_capture_plan_test.cpp
    codegen/language_extensions/c_language_extension_test.cpp
    codegen/language_extensions/cpp_language_extension_test.cpp
    codegen/utils_test.cpp
    control_flow/interstate_edge_test.cpp
    control_flow/state_test.cpp
    cutouts/cutouts_test.cpp
    data_flow/access_node_test.cpp
    data_flow/code_node_test.cpp
    data_flow/data_flow_graph_test.cpp
    data_flow/data_flow_node_test.cpp
    data_flow/library_nodes/atomic_node_test.cpp
    data_flow/library_nodes/call_node_test.cpp
    data_flow/library_nodes/load_const_node_test.cpp
    data_flow/library_nodes/math/blas/blas_test.cpp
    data_flow/library_nodes/math/cmath/cmath_node_test.cpp
    data_flow/library_nodes/math/tensor/arange_node_test.cpp
    data_flow/library_nodes/math/tensor/batchnorm_test.cpp
    data_flow/library_nodes/math/tensor/clamp_node_test.cpp
    data_flow/library_nodes/math/tensor/cmath_node_test.cpp
    data_flow/library_nodes/math/tensor/concat_node_test.cpp
    data_flow/library_nodes/math/tensor/conditional_copy_node_test.cpp
    data_flow/library_nodes/math/tensor/const_padding_node_test.cpp
    data_flow/library_nodes/math/tensor/conv_test.cpp
    data_flow/library_nodes/math/tensor/copy_node_test.cpp
    data_flow/library_nodes/math/tensor/elementwise_ops/gelu_node_test.cpp
    data_flow/library_nodes/math/tensor/elementwise_ops/sub_node_test.cpp
    data_flow/library_nodes/math/tensor/elementwise_test.cpp
    data_flow/library_nodes/math/tensor/elu_node_test.cpp
    data_flow/library_nodes/math/tensor/embedding_node_test.cpp
    data_flow/library_nodes/math/tensor/embedding_renorm_node_test.cpp
    data_flow/library_nodes/math/tensor/index_node_test.cpp
    data_flow/library_nodes/math/tensor/layernorm_test.cpp
    data_flow/library_nodes/math/tensor/leaky_relu_node_test.cpp
    data_flow/library_nodes/math/tensor/matmul_test.cpp
    data_flow/library_nodes/math/tensor/pointer_access_type_test.cpp
    data_flow/library_nodes/math/tensor/pooling_test.cpp
    data_flow/library_nodes/math/tensor/primitive_type_test.cpp
    data_flow/library_nodes/math/tensor/reduce_test.cpp
    data_flow/library_nodes/math/tensor/tasklet_node_test.cpp
    data_flow/library_nodes/math/tensor/tensor_layout_test.cpp
    data_flow/library_nodes/math/tensor/upsample_test.cpp
    data_flow/memlet_test.cpp
    data_flow/pointer_metadata_test.cpp
    data_flow/tasklet_test.cpp
    deepcopy/structured_sdfg_deep_copy_test.cpp
    element_test.cpp
    graph/graph_algorithms_test.cpp
    helpers/helpers_test.cpp
    passes/dataflow/bytes_reference_elimination_test.cpp
    passes/dataflow/constant_propagation_test.cpp
    passes/dataflow/dead_data_elimination_test.cpp
    passes/dataflow/memlet_linearization_test.cpp
    passes/dataflow/memlet_simplification_test.cpp
    passes/dataflow/reference_propagation_test.cpp
    passes/dataflow/tasklet_fusion_test.cpp
    passes/dataflow/tensor_to_pointer_conversion_test.cpp
    passes/dataflow/trivial_array_elimination_test.cpp
    passes/dataflow/trivial_reference_conversion_test.cpp
    passes/debug_info_propagation_test.cpp
    passes/expansion/expansion_pass_test.cpp
    passes/memory/buffer_forwarding_pass_test.cpp
    passes/memory/scalar_replacement_test.cpp
    passes/memory/tensor_allocation_size_inference_test.cpp
    passes/pipeline_test.cpp
    passes/structured_control_flow/block_fusion_test.cpp
    passes/structured_control_flow/common_assignment_elimination_test.cpp
    passes/structured_control_flow/condition_elimination_test.cpp
    passes/structured_control_flow/dead_cfg_elimination_test.cpp
    passes/structured_control_flow/pointer_evolution_test.cpp
    passes/structured_control_flow/unique_loop_indvars_test.cpp
    passes/symbolic/symbol_evolution_test.cpp
    passes/symbolic/symbol_promotion_test.cpp
    passes/symbolic/symbol_propagation_test.cpp
    replace/symbol_replace_test.cpp
    sdfg_test.cpp
    serializer/json_serializer_test.cpp
    structured_control_flow/block_test.cpp
    structured_control_flow/if_else_test.cpp
    structured_control_flow/loop_test.cpp
    structured_control_flow/return_test.cpp
    structured_control_flow/sequence_test.cpp
    structured_sdfg_test.cpp
    symbolic/assumptions_test.cpp
    symbolic/conjunctive_normal_form_test.cpp
    symbolic/delinearization_test.cpp
    symbolic/extreme_values_test.cpp
    symbolic/integer_division_test.cpp
    symbolic/isl_maps_test.cpp
    symbolic/maps_test.cpp
    symbolic/polyhedral_test.cpp
    symbolic/polynomials_test.cpp
    symbolic/sets_test.cpp
    symbolic/symbolic_test.cpp
    test.cpp
    types/array_test.cpp
    types/function_test.cpp
    types/pointer_test.cpp
    types/primitive_type_test.cpp
    types/reference_test.cpp
    types/scalar_test.cpp
    types/sizeof_test.cpp
    types/structure_test.cpp
    types/tensor_test.cpp
    types/utils_test.cpp
    visitor/structured_sdfg_visitor_test.cpp
    visitor/structured_sdfg_walker_test.cpp
    visualizer/dot_visualizer_test.cpp
)

# Now simply link against gtest or gtest_main as needed. Eg
add_executable(sdfglib_test ${TEST_FILES})
target_include_directories(sdfglib_test PRIVATE ./)
target_link_libraries(sdfglib_test gtest_main sdfg::sdfg)
if(DOCC_TESTS_ENABLE_DUMP)
    target_compile_definitions(sdfglib_test PRIVATE
        DOCC_TESTS_ENABLE_DUMP
    )
endif()
if(SDFG_ENABLE_COVERAGE)
target_compile_options(sdfglib_test PRIVATE
  -fprofile-instr-generate
  -fcoverage-mapping
)
target_link_options(sdfglib_test PRIVATE
  -fprofile-instr-generate
)
endif()

add_test(NAME sdfglib_test_test COMMAND sdfglib_test)

include(GoogleTest)
gtest_discover_tests(sdfglib_test
  PROPERTIES LABELS "sdfglib"
)
