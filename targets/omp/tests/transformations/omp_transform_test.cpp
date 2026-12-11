#include "docc/target/omp/transformations/omp_transform.h"
#include "docc/target/omp/target.h"

#include <gtest/gtest.h>

#include "sdfg/plugins/plugins.h"
#include "sdfg/transformations/replayer.h"
#include "sdfg/transformations/transformation_schema.h"

using namespace sdfg;
namespace omp = docc::target::omp;

TEST(OMPTransformTest, ReplayUsesTheRegisteredContext) {
    builder::StructuredSDFGBuilder builder("omp_replay", FunctionType_CPU);
    types::Scalar index_type(types::PrimitiveType::Int64);
    builder.add_container("i", index_type);
    auto i = symbolic::symbol("i");
    auto& map = builder.add_map(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(8)),
        symbolic::zero(),
        symbolic::add(i, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    nlohmann::json desc;
    omp::OMPTransform(map).to_json(desc);
    nlohmann::json sequence = nlohmann::json::array({desc});
    analysis::AnalysisManager analysis_manager(builder.subject());

    auto unregistered = plugins::Context::global_context();
    transformations::Replayer missing(unregistered);
    EXPECT_THROW(
        missing.replay(builder, analysis_manager, sequence, false),
        transformations::InvalidTransformationDescriptionException
    );

    auto registered = plugins::Context::global_context();
    omp::register_plugin(registered);
    EXPECT_THROW(registered.transformation_registry().add<omp::OMPTransform>("OMPTransform"), std::invalid_argument);
    transformations::Replayer replayer(registered);
    replayer.replay(builder, analysis_manager, sequence, false);
    EXPECT_EQ(map.schedule_type().value(), omp::ScheduleType_OMP::value());
}

TEST(OMPTransformTest, MapWithSequentialSchedule) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer desc(base_desc);

    types::Pointer opaque_desc;
    builder.add_container("A", opaque_desc, true);

    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("M", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);

    // Define loop
    auto bound1 = symbolic::symbol("N");
    auto indvar1 = symbolic::symbol("i");
    auto init1 = symbolic::integer(0);
    auto condition1 = symbolic::Lt(indvar1, bound1);
    auto update1 = symbolic::add(indvar1, symbolic::integer(1));

    auto& loop1 = builder.add_map(
        root, indvar1, condition1, init1, update1, structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& body1 = loop1.root();

    // Add computation
    // A[j] = A[j]
    auto& block = builder.add_block(body1);
    auto& A_in = builder.add_access(block, "A");
    auto& A_out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, A_in, tasklet, "_in", {indvar1}, desc);
    builder.add_computational_memlet(block, tasklet, "_out", A_out, {indvar1}, desc);

    // Apply
    analysis::AnalysisManager analysis_manager(builder.subject());
    omp::OMPTransform transformation(loop1);
    EXPECT_TRUE(transformation.can_be_applied(builder, analysis_manager));
    transformation.apply(builder, analysis_manager);

    EXPECT_EQ(loop1.schedule_type().value(), omp::ScheduleType_OMP::value());
}

TEST(OMPTransformTest, MapWithParallelSchedule) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer desc(base_desc);

    types::Pointer opaque_desc;
    builder.add_container("A", opaque_desc, true);

    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("M", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);

    // Define loop
    auto bound1 = symbolic::symbol("N");
    auto indvar1 = symbolic::symbol("i");
    auto init1 = symbolic::integer(0);
    auto condition1 = symbolic::Lt(indvar1, bound1);
    auto update1 = symbolic::add(indvar1, symbolic::integer(1));

    auto& loop1 = builder.add_map(root, indvar1, condition1, init1, update1, omp::ScheduleType_OMP::create());
    auto& body1 = loop1.root();

    // Add computation
    // A[j] = A[j]
    auto& block = builder.add_block(body1);
    auto& A_in = builder.add_access(block, "A");
    auto& A_out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, A_in, tasklet, "_in", {indvar1}, desc);
    builder.add_computational_memlet(block, tasklet, "_out", A_out, {indvar1}, desc);

    // Apply
    analysis::AnalysisManager analysis_manager(builder.subject());
    omp::OMPTransform transformation(loop1);
    ASSERT_FALSE(transformation.can_be_applied(builder, analysis_manager));
}


TEST(OMPTransformTest, Serialization) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer desc(base_desc);

    types::Pointer opaque_desc;
    builder.add_container("A", opaque_desc, true);

    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);

    // Define loop
    auto indvar = symbolic::symbol("i");
    auto& loop = builder.add_map(
        root,
        indvar,
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );

    size_t map_id = loop.element_id();

    omp::OMPTransform transformation(loop);

    // Test to_json
    nlohmann::json j;
    EXPECT_NO_THROW(transformation.to_json(j));

    // Verify JSON structure
    EXPECT_EQ(j["transformation_type"], "OMPTransform");
    EXPECT_TRUE(j.contains("subgraph"));
    EXPECT_EQ(j["subgraph"]["0"]["element_id"], map_id);
    EXPECT_EQ(j["subgraph"]["0"]["type"], "map");

    std::string schema_error;
    EXPECT_TRUE(transformations::validate_transformation_schema(j, schema_error)) << schema_error;
}

TEST(OMPTransformTest, Deserialization) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);

    // Define loop
    auto indvar = symbolic::symbol("i");
    auto& loop = builder.add_map(
        root,
        indvar,
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );

    size_t map_id = loop.element_id();

    // Create JSON description
    nlohmann::json j;
    j["transformation_type"] = "OMPTransform";
    j["subgraph"] = {{"0", {{"element_id", map_id}, {"type", "map"}}}};

    // Test from_json
    EXPECT_NO_THROW({
        auto deserialized = omp::OMPTransform::from_json(builder, j);
        EXPECT_EQ(deserialized.name(), "OMPTransform");
    });

    EXPECT_THROW(
        {
            nlohmann::json invalid_j = j;
            invalid_j["subgraph"]["0"]["element_id"] = 9999; // Non-existent ID
            omp::OMPTransform::from_json(builder, invalid_j);
        },
        transformations::InvalidTransformationDescriptionException
    );
}

TEST(OMPTransformTest, KeepsNestAnnotations) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& root = builder.subject().root();
    types::Scalar f32(types::PrimitiveType::Float);
    types::Pointer f32ptr(f32);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    builder.add_container("A", f32ptr, true);
    builder.add_container("i", sym_desc);
    auto i = symbolic::symbol("i");

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();
    structured_control_flow::ScheduleType_ZeroInit::set(schedule);
    structured_control_flow::ScheduleType_NoFusion::set(schedule);
    auto& map = builder.add_map(
        root, i, symbolic::Lt(i, symbolic::integer(64)), symbolic::zero(), symbolic::add(i, symbolic::one()), schedule
    );
    auto& block = builder.add_block(map.root());
    auto& zero = builder.add_constant(block, "0.0", f32);
    auto& out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, zero, tasklet, "_in", {}, f32);
    builder.add_computational_memlet(block, tasklet, "_out", out, {i}, f32ptr);

    analysis::AnalysisManager analysis_manager(builder.subject());
    omp::OMPTransform transformation(map);
    ASSERT_TRUE(transformation.can_be_applied(builder, analysis_manager));
    transformation.apply(builder, analysis_manager);

    EXPECT_EQ(map.schedule_type().value(), omp::ScheduleType_OMP::value());
    EXPECT_TRUE(structured_control_flow::ScheduleType_ZeroInit::is_set(map.schedule_type()));
    EXPECT_TRUE(structured_control_flow::ScheduleType_NoFusion::is_set(map.schedule_type()));
}
