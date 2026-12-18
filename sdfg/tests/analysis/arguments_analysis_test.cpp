#include "sdfg/analysis/arguments_analysis.h"

#include <gtest/gtest.h>

#include <vector>

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/codegen/utils.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/element.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/array.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/types/type.h"

using namespace sdfg;

TEST(ArgumentsAnalysisTest, GpuBuiltinsAreNotArgumentsOrLocals) {
    builder::StructuredSDFGBuilder builder("gpu_builtin_arguments", FunctionType_NV_GLOBAL);
    types::Scalar scalar(types::PrimitiveType::Int32);
    types::Pointer pointer(scalar);
    builder.add_container("input", pointer, true);
    builder.add_container("output", pointer, true);
    builder.add_container("offset", scalar, true);
    auto index = symbolic::add(symbolic::symbol("offset"), symbolic::threadIdx_x());
    index = symbolic::add(index, symbolic::mul(symbolic::integer(32), symbolic::threadIdx_y()));
    index = symbolic::add(index, symbolic::mul(symbolic::integer(64), symbolic::threadIdx_z()));
    for (size_t block_index = 0; block_index < 2; ++block_index) {
        auto& block = builder.add_block(builder.subject().root());
        auto& input = builder.add_access(block, "input");
        auto& output = builder.add_access(block, "output");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "out", {"in"});
        builder.add_computational_memlet(block, input, tasklet, "in", {index}, pointer);
        builder.add_computational_memlet(block, tasklet, "out", output, {index}, pointer);
    }
    EXPECT_NO_THROW(builder.subject().validate());
    analysis::AnalysisManager manager(builder.subject());
    auto& arguments = manager.get<analysis::ArgumentsAnalysis>();
    auto& block = builder.subject().root().at(0);
    const auto& parameters = arguments.arguments(manager, block);
    EXPECT_EQ(parameters.size(), 3);
    EXPECT_TRUE(parameters.contains("input"));
    EXPECT_TRUE(parameters.contains("output"));
    EXPECT_TRUE(parameters.contains("offset"));
    EXPECT_TRUE(arguments.locals(manager, block).empty());
    EXPECT_TRUE(arguments.inferred_types(manager, block));
    for (const auto& builtin : {symbolic::threadIdx_x(), symbolic::threadIdx_y(), symbolic::threadIdx_z()}) {
        EXPECT_FALSE(builder.subject().exists(builtin->get_name()));
    }
}

TEST(ArgumentsAnalysisTest, Block_Arguments_Empty) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    // Add containers
    types::Scalar desc(types::PrimitiveType::Bool);
    builder.add_container("N", desc);
    builder.add_container("M", desc);

    // Add block
    auto& block = builder.add_block(builder.subject().root());

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Analysis
    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<analysis::ArgumentsAnalysis>();

    // Check
    EXPECT_TRUE(analysis.inferred_types(analysis_manager, block));
    EXPECT_TRUE(analysis.arguments(analysis_manager, block).empty());
    EXPECT_TRUE(analysis.locals(analysis_manager, block).empty());

    EXPECT_TRUE(analysis.argument_size_known(analysis_manager, block, false));
    EXPECT_TRUE(analysis.argument_sizes(analysis_manager, block, false).empty());
    EXPECT_TRUE(analysis.argument_element_sizes(analysis_manager, block, false).empty());
}

TEST(ArgumentsAnalysisTest, Block_Arguments_Scalars) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    // Add containers
    types::Scalar int_type(types::PrimitiveType::Int32);
    builder.add_container("arg1", int_type, true);
    builder.add_container("t1", int_type);

    // Add block
    auto& block = builder.add_block(builder.subject().root());

    auto& access_in = builder.add_access(block, "arg1");
    auto& access_out = builder.add_access(block, "t1");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, access_in, tasklet, "_in", {});
    builder.add_computational_memlet(block, tasklet, "_out", access_out, {});

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Analysis
    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<analysis::ArgumentsAnalysis>();

    // Check
    EXPECT_TRUE(analysis.inferred_types(analysis_manager, block));

    auto arguments = analysis.arguments(analysis_manager, block);
    EXPECT_EQ(arguments.size(), 1);
    EXPECT_TRUE(arguments.contains("arg1"));
    EXPECT_TRUE(arguments.at("arg1").is_input);

    auto locals = analysis.locals(analysis_manager, block);
    EXPECT_EQ(locals.size(), 1);
    EXPECT_TRUE(locals.contains("t1"));

    EXPECT_TRUE(analysis.argument_size_known(analysis_manager, block, false));
    auto arg_sizes = analysis.argument_sizes(analysis_manager, block, false);
    EXPECT_EQ(arg_sizes.size(), 1);
    EXPECT_TRUE(arg_sizes.contains("arg1"));
    EXPECT_TRUE(symbolic::eq(arg_sizes.at("arg1"), symbolic::integer(4)));
}

TEST(ArgumentsAnalysisTest, Block_Arguments_Arrays) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    // Add containers
    types::Scalar float_type(types::PrimitiveType::Float);
    types::Scalar n_type(types::PrimitiveType::Int32);
    types::Array array_type(float_type, {symbolic::symbol("N")});
    builder.add_container("arg1", array_type, true);
    builder.add_container("t1", array_type);
    builder.add_container("i", n_type);

    // Add block
    auto& block = builder.add_block(builder.subject().root());

    auto& access_in = builder.add_access(block, "arg1");
    auto& access_out = builder.add_access(block, "t1");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, access_in, tasklet, "_in", {symbolic::symbol("i")});
    builder.add_computational_memlet(block, tasklet, "_out", access_out, {symbolic::symbol("i")});

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Analysis
    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<analysis::ArgumentsAnalysis>();

    // Check
    EXPECT_TRUE(analysis.inferred_types(analysis_manager, block));

    auto arguments = analysis.arguments(analysis_manager, block);
    EXPECT_EQ(arguments.size(), 1);
    EXPECT_TRUE(arguments.contains("arg1"));
    EXPECT_TRUE(arguments.at("arg1").is_input);

    auto locals = analysis.locals(analysis_manager, block);
    EXPECT_EQ(locals.size(), 2);
    EXPECT_TRUE(locals.contains("t1"));
    EXPECT_TRUE(locals.contains("i"));

    // The index `i` is a local Int32 with no narrowing assumption at the Block
    // scope, so the memory-layout analysis soundly refuses to bound the access
    // (its only bounds would be the type-default INT_MIN..INT_MAX). The argument
    // size is therefore unknown.
    EXPECT_FALSE(analysis.argument_size_known(analysis_manager, block, false));
}

TEST(ArgumentsAnalysisTest, Block_Arguments_Pointers) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    // Add containers
    types::Scalar int_type(types::PrimitiveType::Int32);
    types::Pointer pointer_type(int_type);
    builder.add_container("arg1", pointer_type, true);
    builder.add_container("t1", pointer_type);
    builder.add_container("i", int_type);

    // Add block
    auto& block = builder.add_block(builder.subject().root());

    auto& access_in = builder.add_access(block, "arg1");
    auto& access_out = builder.add_access(block, "t1");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, access_in, tasklet, "_in", {symbolic::symbol("i")});
    builder.add_computational_memlet(block, tasklet, "_out", access_out, {symbolic::symbol("i")});

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Analysis
    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<analysis::ArgumentsAnalysis>();

    // Check
    EXPECT_TRUE(analysis.inferred_types(analysis_manager, block));

    auto arguments = analysis.arguments(analysis_manager, block);
    EXPECT_EQ(arguments.size(), 1);
    EXPECT_TRUE(arguments.contains("arg1"));
    EXPECT_TRUE(arguments.at("arg1").is_input);

    auto locals = analysis.locals(analysis_manager, block);
    EXPECT_EQ(locals.size(), 2);
    EXPECT_TRUE(locals.contains("t1"));
    EXPECT_TRUE(locals.contains("i"));

    // Same as Block_Arguments_Arrays: `i` is a free local Int32 with only
    // type-default bounds, so the tile is correctly not produced and the
    // argument size is unknown.
    EXPECT_FALSE(analysis.argument_size_known(analysis_manager, block, false));
}

TEST(ArgumentsAnalysisTest, Sequence_Blocks) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    // Add containers
    types::Scalar int_type(types::PrimitiveType::Int32);
    builder.add_container("arg1", int_type, true);
    builder.add_container("t1", int_type);
    builder.add_container("t2", int_type);

    // Add blocks
    auto& root = builder.subject().root();
    auto& block1 = builder.add_block(root);
    auto& block2 = builder.add_block(root);

    // Block 1
    {
        auto& access_in = builder.add_access(block1, "arg1");
        auto& access_out = builder.add_access(block1, "t1");
        auto& tasklet = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block1, access_in, tasklet, "_in", {});
        builder.add_computational_memlet(block1, tasklet, "_out", access_out, {});
    }

    // Block 2
    {
        auto& access_in = builder.add_access(block2, "t1");
        auto& access_out = builder.add_access(block2, "t2");
        auto& tasklet = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block2, access_in, tasklet, "_in", {});
        builder.add_computational_memlet(block2, tasklet, "_out", access_out, {});
    }

    auto& sdfg = builder.subject();

    // Analysis
    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<analysis::ArgumentsAnalysis>();

    // Check Block 1
    EXPECT_TRUE(analysis.inferred_types(analysis_manager, block1));

    auto arguments1 = analysis.arguments(analysis_manager, block1);
    EXPECT_EQ(arguments1.size(), 2);
    EXPECT_TRUE(arguments1.contains("arg1"));
    EXPECT_TRUE(arguments1.at("arg1").is_input);
    EXPECT_TRUE(arguments1.contains("t1"));
    EXPECT_TRUE(arguments1.at("t1").is_output);

    auto locals1 = analysis.locals(analysis_manager, block1);
    EXPECT_EQ(locals1.size(), 0);

    // Check Block 2
    EXPECT_TRUE(analysis.inferred_types(analysis_manager, block2));
    auto arguments2 = analysis.arguments(analysis_manager, block2);
    EXPECT_EQ(arguments2.size(), 1);
    EXPECT_TRUE(arguments2.contains("t1"));
    EXPECT_TRUE(arguments2.at("t1").is_input);

    auto locals2 = analysis.locals(analysis_manager, block2);
    EXPECT_EQ(locals2.size(), 1);
    EXPECT_TRUE(locals2.contains("t2"));

    // Check overall
    EXPECT_TRUE(analysis.argument_size_known(analysis_manager, root, false));
    auto arg_sizes = analysis.argument_sizes(analysis_manager, root, false);
    EXPECT_EQ(arg_sizes.size(), 1);
    EXPECT_TRUE(arg_sizes.contains("arg1"));
    EXPECT_TRUE(symbolic::eq(arg_sizes.at("arg1"), symbolic::integer(4)));
}

TEST(ArgumentsAnalysisTest, Loop_Array) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    // Add containers
    types::Scalar float_type(types::PrimitiveType::Float);
    types::Scalar n_type(types::PrimitiveType::Int32);
    types::Array array_type(float_type, {symbolic::symbol("N")});
    builder.add_container("arg1", array_type, true);
    builder.add_container("t1", array_type);
    builder.add_container("i", n_type);
    builder.add_container("N", n_type);

    // Add block
    auto& root = builder.subject().root();

    auto init = symbolic::integer(0);
    auto condition = symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N"));
    auto increment = symbolic::add(symbolic::symbol("i"), symbolic::integer(1));

    auto& loop = builder.add_for(root, symbolic::symbol("i"), condition, init, increment);
    auto& block = builder.add_block(loop.root());

    auto& access_in = builder.add_access(block, "arg1");
    auto& access_out = builder.add_access(block, "t1");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, access_in, tasklet, "_in", {symbolic::symbol("i")});
    builder.add_computational_memlet(block, tasklet, "_out", access_out, {symbolic::symbol("i")});

    auto& sdfg = builder.subject();

    // Analysis
    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<analysis::ArgumentsAnalysis>();

    // Check
    EXPECT_TRUE(analysis.inferred_types(analysis_manager, loop));

    auto arguments = analysis.arguments(analysis_manager, loop);
    EXPECT_EQ(arguments.size(), 1);
    EXPECT_TRUE(arguments.contains("arg1"));
    EXPECT_TRUE(arguments.at("arg1").is_input);

    auto locals = analysis.locals(analysis_manager, loop);
    EXPECT_EQ(locals.size(), 3);
    EXPECT_TRUE(locals.contains("t1"));
    EXPECT_TRUE(locals.contains("i"));
    EXPECT_TRUE(locals.contains("N"));

    EXPECT_TRUE(analysis.argument_size_known(analysis_manager, loop, false));
    auto arg_sizes = analysis.argument_sizes(analysis_manager, loop, false);
    EXPECT_EQ(arg_sizes.size(), 1);
    EXPECT_TRUE(arg_sizes.contains("arg1"));
    EXPECT_TRUE(symbolic::eq(arg_sizes.at("arg1"), symbolic::mul(symbolic::symbol("N"), symbolic::integer(4))));
}

TEST(ArgumentsAnalysisTest, Map_2d_Array_Polybench) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    // Add containers
    types::Scalar float_type(types::PrimitiveType::Float);
    types::Array array_type(float_type, {symbolic::symbol("M")});
    types::Pointer pointer_type(array_type);
    builder.add_container("arg1", pointer_type, true);
    builder.add_container("t1", pointer_type);

    types::Scalar n_type(types::PrimitiveType::Int32);
    builder.add_container("i", n_type);
    builder.add_container("j", n_type);
    builder.add_container("N", n_type, true);
    builder.add_container("M", n_type, true);

    // Add block
    auto& root = builder.subject().root();

    auto init = symbolic::integer(0);
    auto condition_outer = symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N"));
    auto increment_outer = symbolic::add(symbolic::symbol("i"), symbolic::integer(1));

    auto& loop = builder.add_map(
        root, symbolic::symbol("i"), condition_outer, init, increment_outer, ScheduleType_Sequential::create()
    );

    auto condition_inner = symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("M"));
    auto increment_inner = symbolic::add(symbolic::symbol("j"), symbolic::integer(1));
    auto& loop_inner = builder.add_map(
        loop.root(), symbolic::symbol("j"), condition_inner, init, increment_inner, ScheduleType_Sequential::create()
    );

    auto& block = builder.add_block(loop_inner.root());

    auto& access_in = builder.add_access(block, "arg1");
    auto& access_out = builder.add_access(block, "t1");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(
        block, access_in, tasklet, "_in", {symbolic::symbol("i"), symbolic::symbol("j")}, pointer_type
    );
    builder.add_computational_memlet(
        block, tasklet, "_out", access_out, {symbolic::symbol("i"), symbolic::symbol("j")}, pointer_type
    );

    auto& sdfg = builder.subject();

    // Analysis
    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<analysis::ArgumentsAnalysis>();

    // Check
    EXPECT_TRUE(analysis.inferred_types(analysis_manager, loop));

    auto arguments = analysis.arguments(analysis_manager, loop);
    EXPECT_EQ(arguments.size(), 3);
    EXPECT_TRUE(arguments.contains("arg1"));
    EXPECT_TRUE(arguments.contains("N"));
    EXPECT_TRUE(arguments.contains("M"));
    EXPECT_TRUE(arguments.at("arg1").is_input);
    EXPECT_TRUE(arguments.at("N").is_input);
    EXPECT_TRUE(arguments.at("M").is_input);

    auto locals = analysis.locals(analysis_manager, loop);
    EXPECT_EQ(locals.size(), 3);
    EXPECT_TRUE(locals.contains("t1"));
    EXPECT_TRUE(locals.contains("i"));
    EXPECT_TRUE(locals.contains("j"));

    EXPECT_TRUE(analysis.argument_size_known(analysis_manager, loop, false));
    auto arg_sizes = analysis.argument_sizes(analysis_manager, loop, false);
    EXPECT_EQ(arg_sizes.size(), 3);
    EXPECT_TRUE(arg_sizes.contains("arg1"));
    EXPECT_TRUE(
        symbolic::
            eq(arg_sizes.at("arg1"),
               symbolic::mul(symbolic::mul(symbolic::symbol("N"), symbolic::symbol("M")), symbolic::integer(4)))
    );
    EXPECT_TRUE(arg_sizes.contains("N"));
    EXPECT_TRUE(symbolic::eq(arg_sizes.at("N"), symbolic::integer(4)));
    EXPECT_TRUE(arg_sizes.contains("M"));
    EXPECT_TRUE(symbolic::eq(arg_sizes.at("M"), symbolic::integer(4)));
}

TEST(ArgumentsAnalysisTest, Loop_Pointer) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    // Add containers
    types::Scalar float_type(types::PrimitiveType::Float);
    types::Scalar n_type(types::PrimitiveType::Int32);
    types::Pointer array_type(float_type);
    builder.add_container("arg1", array_type, true);
    builder.add_container("t1", array_type);
    builder.add_container("i", n_type);
    builder.add_container("N", n_type);

    // Add block
    auto& root = builder.subject().root();

    auto init = symbolic::integer(0);
    auto condition = symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N"));
    auto increment = symbolic::add(symbolic::symbol("i"), symbolic::integer(1));

    auto& loop = builder.add_for(root, symbolic::symbol("i"), condition, init, increment);
    auto& block = builder.add_block(loop.root());

    auto& access_in = builder.add_access(block, "arg1");
    auto& access_out = builder.add_access(block, "t1");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, access_in, tasklet, "_in", {symbolic::symbol("i")});
    builder.add_computational_memlet(block, tasklet, "_out", access_out, {symbolic::symbol("i")});

    auto& sdfg = builder.subject();

    // Analysis
    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<analysis::ArgumentsAnalysis>();

    // Check
    EXPECT_TRUE(analysis.inferred_types(analysis_manager, loop));

    auto arguments = analysis.arguments(analysis_manager, loop);
    EXPECT_EQ(arguments.size(), 1);
    EXPECT_TRUE(arguments.contains("arg1"));
    EXPECT_TRUE(arguments.at("arg1").is_input);

    auto locals = analysis.locals(analysis_manager, loop);
    EXPECT_EQ(locals.size(), 3);
    EXPECT_TRUE(locals.contains("t1"));
    EXPECT_TRUE(locals.contains("i"));
    EXPECT_TRUE(locals.contains("N"));

    EXPECT_TRUE(analysis.argument_size_known(analysis_manager, loop, false));
    auto arg_sizes = analysis.argument_sizes(analysis_manager, loop, false);
    EXPECT_EQ(arg_sizes.size(), 1);
    EXPECT_TRUE(arg_sizes.contains("arg1"));
    EXPECT_TRUE(symbolic::eq(arg_sizes.at("arg1"), symbolic::mul(symbolic::symbol("N"), symbolic::integer(4))));
}

TEST(ArgumentsAnalysisTest, Map_Pointer) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    // Add containers
    types::Scalar float_type(types::PrimitiveType::Float);
    types::Scalar n_type(types::PrimitiveType::Int32);
    types::Pointer array_type(float_type);
    builder.add_container("arg1", array_type, true);
    builder.add_container("t1", array_type);
    builder.add_container("i", n_type);
    builder.add_container("N", n_type);

    // Add block
    auto& root = builder.subject().root();

    auto init = symbolic::integer(0);
    auto condition = symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N"));
    auto increment = symbolic::add(symbolic::symbol("i"), symbolic::integer(1));

    auto& loop =
        builder.add_map(root, symbolic::symbol("i"), condition, init, increment, ScheduleType_Sequential::create());
    auto& block = builder.add_block(loop.root());

    auto& access_in = builder.add_access(block, "arg1");
    auto& access_out = builder.add_access(block, "t1");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, access_in, tasklet, "_in", {symbolic::symbol("i")});
    builder.add_computational_memlet(block, tasklet, "_out", access_out, {symbolic::symbol("i")});

    auto& sdfg = builder.subject();

    // Analysis
    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<analysis::ArgumentsAnalysis>();

    // Check
    EXPECT_TRUE(analysis.inferred_types(analysis_manager, loop));

    auto arguments = analysis.arguments(analysis_manager, loop);
    EXPECT_EQ(arguments.size(), 1);
    EXPECT_TRUE(arguments.contains("arg1"));
    EXPECT_TRUE(arguments.at("arg1").is_input);

    auto locals = analysis.locals(analysis_manager, loop);
    EXPECT_EQ(locals.size(), 3);
    EXPECT_TRUE(locals.contains("t1"));
    EXPECT_TRUE(locals.contains("i"));
    EXPECT_TRUE(locals.contains("N"));

    EXPECT_TRUE(analysis.argument_size_known(analysis_manager, loop, false));
    auto arg_sizes = analysis.argument_sizes(analysis_manager, loop, false);
    EXPECT_EQ(arg_sizes.size(), 1);
    EXPECT_TRUE(arg_sizes.contains("arg1"));
    EXPECT_TRUE(symbolic::eq(arg_sizes.at("arg1"), symbolic::mul(symbolic::symbol("N"), symbolic::integer(4))));
}

TEST(ArgumentsAnalysisTest, Block_Arguments_ReferenceScalar) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    // Build SDFG with normal scalar types first
    types::Scalar double_type(types::PrimitiveType::Double);
    builder.add_container("arg1", double_type, true);
    builder.add_container("t1", double_type);

    // Add block with dataflow
    auto& block = builder.add_block(builder.subject().root());

    auto& access_in = builder.add_access(block, "arg1");
    auto& access_out = builder.add_access(block, "t1");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, access_in, tasklet, "_in", {});
    builder.add_computational_memlet(block, tasklet, "_out", access_out, {});

    // Change container types to Reference(Scalar) (as produced by CutoutSerializer)
    codegen::Reference ref_type(double_type);
    builder.change_type("arg1", ref_type);
    builder.change_type("t1", ref_type);

    auto& sdfg = builder.subject();

    // Analysis
    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<analysis::ArgumentsAnalysis>();

    // Check: Reference(Scalar) should be treated as scalar
    EXPECT_TRUE(analysis.inferred_types(analysis_manager, block));

    auto arguments = analysis.arguments(analysis_manager, block);
    EXPECT_EQ(arguments.size(), 1);
    EXPECT_TRUE(arguments.contains("arg1"));
    EXPECT_TRUE(arguments.at("arg1").is_scalar);
    EXPECT_FALSE(arguments.at("arg1").is_ptr);

    auto locals = analysis.locals(analysis_manager, block);
    EXPECT_EQ(locals.size(), 1);
    EXPECT_TRUE(locals.contains("t1"));

    EXPECT_TRUE(analysis.argument_size_known(analysis_manager, block, false));
    auto arg_sizes = analysis.argument_sizes(analysis_manager, block, false);
    EXPECT_EQ(arg_sizes.size(), 1);
    EXPECT_TRUE(arg_sizes.contains("arg1"));
    EXPECT_TRUE(symbolic::eq(arg_sizes.at("arg1"), symbolic::integer(8)));
}

TEST(ArgumentsAnalysisTest, Block_Arguments_ReferencePointer) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    // Build SDFG with normal types first
    types::Scalar float_type(types::PrimitiveType::Float);
    types::Scalar n_type(types::PrimitiveType::Int32);
    types::Pointer pointer_type(float_type);
    builder.add_container("arg1", pointer_type, true);
    builder.add_container("t1", pointer_type);
    builder.add_container("i", n_type);

    // Add block with dataflow
    auto& block = builder.add_block(builder.subject().root());

    auto& access_in = builder.add_access(block, "arg1");
    auto& access_out = builder.add_access(block, "t1");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, access_in, tasklet, "_in", {symbolic::symbol("i")});
    builder.add_computational_memlet(block, tasklet, "_out", access_out, {symbolic::symbol("i")});

    // Change container types to Reference(Pointer) (as produced by CutoutSerializer)
    codegen::Reference ref_ptr_type(pointer_type);
    builder.change_type("arg1", ref_ptr_type);
    builder.change_type("t1", ref_ptr_type);

    auto& sdfg = builder.subject();

    // Analysis
    analysis::AnalysisManager analysis_manager(sdfg);
    auto& analysis = analysis_manager.get<analysis::ArgumentsAnalysis>();

    // Check: Reference(Pointer) should be treated as pointer
    EXPECT_TRUE(analysis.inferred_types(analysis_manager, block));

    auto arguments = analysis.arguments(analysis_manager, block);
    EXPECT_EQ(arguments.size(), 1);
    EXPECT_TRUE(arguments.contains("arg1"));
    EXPECT_FALSE(arguments.at("arg1").is_scalar);
    EXPECT_TRUE(arguments.at("arg1").is_ptr);

    auto locals = analysis.locals(analysis_manager, block);
    EXPECT_EQ(locals.size(), 2);
    EXPECT_TRUE(locals.contains("t1"));
    EXPECT_TRUE(locals.contains("i"));
}

namespace {

types::Pointer float_pointer(const symbolic::Expression& allocation_size) {
    types::StorageType storage("CPU_Heap", allocation_size);
    return types::Pointer(storage, 0, "", types::Scalar(types::PrimitiveType::Float));
}

// Y[i] = W[I[i]] for i < 3
structured_control_flow::Map& build_gather(builder::StructuredSDFGBuilder& builder, const symbolic::Expression& w_size) {
    types::Scalar index_type(types::PrimitiveType::Int64);
    builder.add_container("W", float_pointer(w_size), true);
    builder.add_container("I", types::Pointer(index_type), true);
    builder.add_container("Y", float_pointer(SymEngine::null), true);
    builder.add_container("i", index_type);
    builder.add_container("_idx", index_type);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_map(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(3)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1)),
        ScheduleType_Sequential::create()
    );

    auto& load = builder.add_block(loop.root());
    auto& index_in = builder.add_access(load, "I");
    auto& index_out = builder.add_access(load, "_idx");
    auto& load_tasklet = builder.add_tasklet(load, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(load, index_in, load_tasklet, "_in", {i});
    builder.add_computational_memlet(load, load_tasklet, "_out", index_out, {});

    auto& gather = builder.add_block(loop.root());
    auto& weight = builder.add_access(gather, "W");
    auto& result = builder.add_access(gather, "Y");
    auto& gather_tasklet = builder.add_tasklet(gather, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(gather, weight, gather_tasklet, "_in", {symbolic::symbol("_idx")});
    builder.add_computational_memlet(gather, gather_tasklet, "_out", result, {i});

    return loop;
}

} // namespace

TEST(ArgumentsAnalysisTest, Map_Gather_UnknownSize) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& loop = build_gather(builder, SymEngine::null);

    analysis::AnalysisManager analysis_manager(builder.subject());
    auto& analysis = analysis_manager.get<analysis::ArgumentsAnalysis>();

    EXPECT_FALSE(analysis.argument_size_known(analysis_manager, loop, false));
}

TEST(ArgumentsAnalysisTest, Map_Gather_AllocationSizeFallback) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    builder.add_container("N", types::Scalar(types::PrimitiveType::Int64), true);
    auto w_size = symbolic::mul(symbolic::symbol("N"), symbolic::integer(4));
    auto& loop = build_gather(builder, w_size);

    analysis::AnalysisManager analysis_manager(builder.subject());
    auto& analysis = analysis_manager.get<analysis::ArgumentsAnalysis>();

    EXPECT_TRUE(analysis.argument_size_known(analysis_manager, loop, false));
    auto& sizes = analysis.argument_sizes(analysis_manager, loop, false);
    EXPECT_TRUE(symbolic::eq(sizes.at("W"), w_size));
    EXPECT_TRUE(symbolic::eq(sizes.at("I"), symbolic::integer(24)));
    EXPECT_TRUE(symbolic::eq(sizes.at("Y"), symbolic::integer(12)));
    auto& element_sizes = analysis.argument_element_sizes(analysis_manager, loop, false);
    EXPECT_TRUE(symbolic::eq(element_sizes.at("W"), symbolic::integer(4)));
}

namespace {

// In a single-iteration map: Y[N - 1] = W[(N - 1) * S]; Y[(N - 1) * S] = Y[0]. With @p written_stride, S is
// assigned before the map, so it is no parameter.
structured_control_flow::Map&
build_strided_tail(builder::StructuredSDFGBuilder& builder, const symbolic::Expression& size, bool written_stride) {
    types::Scalar index_type(types::PrimitiveType::Int64);
    builder.add_container("N", index_type, true);
    builder.add_container("S", index_type, true);
    builder.add_container("W", float_pointer(size), true);
    builder.add_container("Y", float_pointer(size), true);
    builder.add_container("k", index_type);

    auto& root = builder.subject().root();
    if (written_stride) {
        auto& init = builder.add_block(root);
        auto& stride = builder.add_access(init, "S");
        auto& value = builder.add_constant(init, "2", index_type);
        auto& tasklet = builder.add_tasklet(init, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(init, value, tasklet, "_in", {});
        builder.add_computational_memlet(init, tasklet, "_out", stride, {});
    }

    auto k = symbolic::symbol("k");
    auto& loop = builder.add_map(
        root,
        k,
        symbolic::Lt(k, symbolic::one()),
        symbolic::zero(),
        symbolic::add(k, symbolic::one()),
        ScheduleType_Sequential::create()
    );
    auto last = symbolic::sub(symbolic::symbol("N"), symbolic::one());
    auto strided = symbolic::mul(last, symbolic::symbol("S"));

    auto& first = builder.add_block(loop.root());
    auto& weight = builder.add_access(first, "W");
    auto& result = builder.add_access(first, "Y");
    auto& first_tasklet = builder.add_tasklet(first, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(first, weight, first_tasklet, "_in", {strided});
    builder.add_computational_memlet(first, first_tasklet, "_out", result, {last});

    auto& second = builder.add_block(loop.root());
    auto& result_in = builder.add_access(second, "Y");
    auto& result_out = builder.add_access(second, "Y");
    auto& second_tasklet = builder.add_tasklet(second, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(second, result_in, second_tasklet, "_in", {symbolic::zero()});
    builder.add_computational_memlet(second, second_tasklet, "_out", result_out, {strided});

    return loop;
}

} // namespace

// The strided accesses do not delinearize, as S is no parameter, but S holds its value throughout the map: flat tiles
// cover them, which size W and Y by the elements accessed rather than their allocation size.
TEST(ArgumentsAnalysisTest, Map_UndelinearizedAccess_FlatTileCoversStridedAccess) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto size = symbolic::mul(symbolic::integer(4), symbolic::mul(symbolic::symbol("N"), symbolic::symbol("S")));
    auto& loop = build_strided_tail(builder, size, true);

    analysis::AnalysisManager analysis_manager(builder.subject());
    auto& analysis = analysis_manager.get<analysis::ArgumentsAnalysis>();

    EXPECT_TRUE(analysis.argument_size_known(analysis_manager, loop, false));
    auto& sizes = analysis.argument_sizes(analysis_manager, loop, false);
    // N = 5, S = 7: the last element read or written is (N - 1) * S = 28.
    symbolic::ExpressionMapping values{
        {symbolic::symbol("N"), symbolic::integer(5)}, {symbolic::symbol("S"), symbolic::integer(7)}
    };
    EXPECT_TRUE(symbolic::eq(symbolic::simplify(symbolic::subs(sizes.at("W"), values)), symbolic::integer(116)));
    EXPECT_TRUE(symbolic::eq(symbolic::simplify(symbolic::subs(sizes.at("Y"), values)), symbolic::integer(116)));
}

// Read-only scalar arguments are constant outside the loops that read them too, so the strided accesses delinearize
// and the tiles cover them.
TEST(ArgumentsAnalysisTest, Map_ParameterStride_TileCoversStridedAccess) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& loop = build_strided_tail(builder, SymEngine::null, false);

    analysis::AnalysisManager analysis_manager(builder.subject());
    auto& analysis = analysis_manager.get<analysis::ArgumentsAnalysis>();

    EXPECT_TRUE(analysis.argument_size_known(analysis_manager, loop, false));
    auto& sizes = analysis.argument_sizes(analysis_manager, loop, false);
    // N = 5, S = 7: the last element read or written is (N - 1) * S = 28.
    symbolic::ExpressionMapping values{
        {symbolic::symbol("N"), symbolic::integer(5)}, {symbolic::symbol("S"), symbolic::integer(7)}
    };
    EXPECT_TRUE(symbolic::eq(symbolic::simplify(symbolic::subs(sizes.at("W"), values)), symbolic::integer(116)));
    EXPECT_TRUE(symbolic::eq(symbolic::simplify(symbolic::subs(sizes.at("Y"), values)), symbolic::integer(116)));
}

TEST(ArgumentsAnalysisTest, Map_Affine_TilePrecedesAllocationSize) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    builder.add_container("W", float_pointer(symbolic::integer(400)), true);
    builder.add_container("Y", float_pointer(SymEngine::null), true);
    builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_map(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(10)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1)),
        ScheduleType_Sequential::create()
    );
    auto& block = builder.add_block(loop.root());
    auto& access_in = builder.add_access(block, "W");
    auto& access_out = builder.add_access(block, "Y");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, access_in, tasklet, "_in", {i});
    builder.add_computational_memlet(block, tasklet, "_out", access_out, {i});

    analysis::AnalysisManager analysis_manager(builder.subject());
    auto& analysis = analysis_manager.get<analysis::ArgumentsAnalysis>();

    EXPECT_TRUE(analysis.argument_size_known(analysis_manager, loop, false));
    auto& sizes = analysis.argument_sizes(analysis_manager, loop, false);
    EXPECT_TRUE(symbolic::eq(sizes.at("W"), symbolic::integer(40)));
}

namespace {

/// A map over i in [0, N) that reads the opaque argument A[i] once through each of @p element_types (one block
/// per read, each into its own transient scalar). Returns the map.
structured_control_flow::Map&
build_map_reading_as(builder::StructuredSDFGBuilder& builder, const std::vector<types::PrimitiveType>& element_types) {
    types::Scalar index_type(types::PrimitiveType::Int32);
    builder.add_container("A", types::Pointer(), true);
    builder.add_container("i", index_type);
    builder.add_container("N", index_type, true);
    auto i = symbolic::symbol("i");
    auto& map = builder.add_map(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::symbol("N")),
        symbolic::zero(),
        symbolic::add(i, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    for (auto element_type : element_types) {
        types::Scalar element(element_type);
        auto temp = builder.find_new_name("t");
        builder.add_container(temp, element);
        auto& block = builder.add_block(map.root());
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder
            .add_computational_memlet(block, builder.add_access(block, "A"), tasklet, "_in", {i}, types::Pointer(element));
        builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, temp), {}, element);
    }
    return map;
}

} // namespace

TEST(ArgumentsAnalysisTest, PseudoArgSize) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& map = build_map_reading_as(builder, {types::PrimitiveType::Int32, types::PrimitiveType::Float});

    // Same-width views of A: its element size is known (formerly a null type dereference).
    analysis::AnalysisManager analysis_manager(builder.subject());
    auto& analysis = analysis_manager.get<analysis::ArgumentsAnalysis>();
    EXPECT_TRUE(analysis.inferred_types(analysis_manager, map));
    ASSERT_TRUE(analysis.argument_size_known(analysis_manager, map, false));
    auto& element_sizes = analysis.argument_element_sizes(analysis_manager, map, false);
    EXPECT_TRUE(symbolic::eq(element_sizes.at("A"), symbolic::integer(4)));
    auto& sizes = analysis.argument_sizes(analysis_manager, map, false);
    EXPECT_TRUE(symbolic::eq(sizes.at("A"), symbolic::mul(symbolic::symbol("N"), symbolic::integer(4))));
}

TEST(ArgumentsAnalysisTest, HeterogeneousArgSizeUnknown) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& map = build_map_reading_as(builder, {types::PrimitiveType::Float, types::PrimitiveType::Double});

    // Floats and doubles through A: no element size, reported instead of crashing.
    analysis::AnalysisManager analysis_manager(builder.subject());
    auto& analysis = analysis_manager.get<analysis::ArgumentsAnalysis>();
    EXPECT_FALSE(analysis.inferred_types(analysis_manager, map));
    EXPECT_FALSE(analysis.argument_size_known(analysis_manager, map, false));
}
