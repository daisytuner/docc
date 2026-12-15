#include "sdfg/codegen/instrumentation/arg_capture_plan.h"
#include "sdfg/codegen/code_generators/c_code_generator.h"

#include <gtest/gtest.h>

#include <vector>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/types/type.h"

using namespace sdfg;

TEST(ArgCapturePlanTest, CreateCapturePlan_Arguments_Scalar) {
    builder::StructuredSDFGBuilder builder("sdfg_a", FunctionType_CPU);

    types::Scalar int_type(types::PrimitiveType::Int32);
    builder.add_container("arg1", int_type, true);
    builder.add_container("arg2", int_type, true);

    auto& block = builder.add_assignments(
        builder.subject().root(),
        {{symbolic::symbol("arg1"), symbolic::zero()}, {symbolic::symbol("arg2"), symbolic::zero()}}
    );

    analysis::AnalysisManager analysis_manager(builder.subject());

    auto arg_capture_plan =
        codegen::ArgCapturePlan::create_capture_plan(builder.subject(), analysis_manager, builder.subject().root());

    EXPECT_EQ(arg_capture_plan.size(), 2);

    auto& arg1_plan = arg_capture_plan.at("arg1");
    EXPECT_TRUE(arg1_plan.capture_input);
    EXPECT_TRUE(arg1_plan.capture_output);
    EXPECT_EQ(arg1_plan.inner_type, types::PrimitiveType::Int32);

    auto& arg2_plan = arg_capture_plan.at("arg2");
    EXPECT_TRUE(arg2_plan.capture_input);
    EXPECT_TRUE(arg2_plan.capture_output);
    EXPECT_EQ(arg2_plan.inner_type, types::PrimitiveType::Int32);
}

TEST(ArgCapturePlanTest, CreateCapturePlan_Transients_Scalar) {
    builder::StructuredSDFGBuilder builder("sdfg_a", FunctionType_CPU);

    types::Scalar int_type(types::PrimitiveType::Int32);
    builder.add_container("t1", int_type);
    builder.add_container("t2", int_type);

    auto& block1 = builder.add_assignments(
        builder.subject().root(),
        {{symbolic::symbol("t1"), symbolic::zero()}, {symbolic::symbol("t2"), symbolic::zero()}}
    );
    auto& subseq = builder.add_sequence(builder.subject().root());
    auto& block2 = builder.add_assignments(
        subseq,
        {{symbolic::symbol("t1"), symbolic::add(symbolic::symbol("t1"), symbolic::one())},
         {symbolic::symbol("t2"), symbolic::add(symbolic::symbol("t2"), symbolic::one())}}
    );

    analysis::AnalysisManager analysis_manager(builder.subject());

    auto arg_capture_plan = codegen::ArgCapturePlan::create_capture_plan(builder.subject(), analysis_manager, subseq);

    EXPECT_EQ(arg_capture_plan.size(), 2);

    auto& t1_plan = arg_capture_plan.at("t1");
    EXPECT_TRUE(t1_plan.capture_input);
    EXPECT_TRUE(t1_plan.capture_output);
    EXPECT_EQ(t1_plan.inner_type, types::PrimitiveType::Int32);

    auto& t2_plan = arg_capture_plan.at("t2");
    EXPECT_TRUE(t2_plan.capture_input);
    EXPECT_TRUE(t2_plan.capture_output);
    EXPECT_EQ(t2_plan.inner_type, types::PrimitiveType::Int32);
}

namespace {

/// A map over i in [0, N) that accesses the opaque argument A[i] once through each of @p element_types (one block
/// each; the first writes A[i], the others read it). Returns the map.
structured_control_flow::Map& build_map_accessing_as(
    builder::StructuredSDFGBuilder& builder, const std::vector<types::PrimitiveType>& element_types
) {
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
        if (element_type == element_types.front()) {
            // The first view writes A[i].
            builder.add_computational_memlet(block, builder.add_access(block, temp), tasklet, "_in", {}, element);
            builder.add_computational_memlet(
                block, tasklet, "_out", builder.add_access(block, "A"), {i}, types::Pointer(element)
            );
        } else {
            builder.add_computational_memlet(
                block, builder.add_access(block, "A"), tasklet, "_in", {i}, types::Pointer(element)
            );
            builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, temp), {}, element);
        }
    }
    return map;
}

} // namespace

TEST(ArgCapturePlanTest, CapturePseudo) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& map = build_map_accessing_as(builder, {types::PrimitiveType::Int32, types::PrimitiveType::UInt32});

    // Same-width views of A: captured as the written element type.
    analysis::AnalysisManager analysis_manager(builder.subject());
    auto plan = codegen::ArgCapturePlan::create_capture_plan(builder.subject(), analysis_manager, map);
    ASSERT_TRUE(plan.contains("A"));
    EXPECT_EQ(plan.at("A").inner_type, types::PrimitiveType::Int32);
}

TEST(ArgCapturePlanTest, SkipHeterogeneous) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& map = build_map_accessing_as(builder, {types::PrimitiveType::Float, types::PrimitiveType::Double});

    analysis::AnalysisManager analysis_manager(builder.subject());
    EXPECT_TRUE(codegen::ArgCapturePlan::create_capture_plan(builder.subject(), analysis_manager, map).empty());
}

TEST(ArgCapturePlanTest, UnknownUsesHint) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    builder.add_container("A", types::Pointer(types::Scalar(types::PrimitiveType::Float)), true);
    auto& block = builder.add_block(builder.subject().root());
    auto& malloc = builder.add_library_node<stdlib::MallocNode>(block, DebugInfo(), symbolic::integer(64));
    builder.add_computational_memlet(block, malloc, "_ret", builder.add_access(block, "A"), {}, types::Pointer());

    // A is only allocated: its memory is Unknown, so the declared float pointee keeps today's capture.
    analysis::AnalysisManager analysis_manager(builder.subject());
    auto plan =
        codegen::ArgCapturePlan::create_capture_plan(builder.subject(), analysis_manager, builder.subject().root());
    ASSERT_TRUE(plan.contains("A"));
    EXPECT_EQ(plan.at("A").inner_type, types::PrimitiveType::Float);
    EXPECT_TRUE(symbolic::eq(plan.at("A").size, symbolic::integer(64)));
}
