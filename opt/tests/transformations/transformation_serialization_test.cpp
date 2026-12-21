#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <sdfg/structured_sdfg.h>
#include <sdfg/symbolic/symbolic.h>

#include <sdfg/einsum/einsum.h>
#include <sdfg/fp_math/plugin.h>
#include <sdfg/loops/plugin.h>
#include <sdfg/loops/transformations/loop_skewing.h>
#include <sdfg/loops/transformations/loop_tiling.h>
#include <sdfg/opt/plugin.h>
#include <sdfg/reordering/reordering.h>
#include <sdfg/reordering/transformations/loop_distribute.h>
#include <sdfg/reordering/transformations/loop_interchange.h>
#include <sdfg/tiles/plugin.h>
#include <sdfg/tiles/transformations/local_storage.h>
#include <sdfg/transformations/transformation_schema.h>
#include <sdfg/types/type.h>

#include <sdfg/targets/cuda/transformations/cuda_parallelize_nested_map.h>
#include <sdfg/targets/cuda/transformations/cuda_transform.h>
#include <sdfg/targets/gpu/transformations/gpu_condition_propagation.h>
#include <sdfg/targets/gpu/transformations/gpu_loop_reordering.h>

#include <sdfg/targets/gpu/transformations/gpu_mma_einsum_transform.h>
#include <sdfg/targets/gpu/gpu_mma_fragment.h>
#include <sdfg/targets/rocm/rocm_arch.h>

#ifdef DOCC_HAS_TARGET_TENSTORRENT
#include <docc/target/tenstorrent/tenstorrent_transform.h>
#endif

using namespace sdfg;

namespace {

void ValidateSerialization(const nlohmann::json& j, std::size_t expected_subgraph_size) {
    // Strict schema check shared with the runtime invariant in the Recorder/Replayer.
    std::string schema_error;
    ASSERT_TRUE(transformations::validate_transformation_schema(j, schema_error)) << schema_error;

    // Additionally pin down the expected number of serialized constructor nodes.
    ASSERT_EQ(j["subgraph"].size(), expected_subgraph_size);
}

} // namespace

TEST(TransformationSerializationTest, EmbeddedSchemaIsLoadableAndDocumentsContract) {
    // The schema document (sdfg/json/transformation.schema.json) is embedded into
    // the library and must parse as valid JSON.
    const auto& schema = transformations::transformation_schema();
    ASSERT_TRUE(schema.is_object());
    ASSERT_EQ(schema.value("title", ""), "Transformation");

    // The validator's contract must match the keys the schema declares as required.
    ASSERT_TRUE(schema.contains("required"));
    const std::vector<std::string> required = schema["required"].get<std::vector<std::string>>();
    EXPECT_NE(std::find(required.begin(), required.end(), "transformation_type"), required.end());
    EXPECT_NE(std::find(required.begin(), required.end(), "subgraph"), required.end());
    // "parameters" is optional for backward compatibility.
    EXPECT_EQ(std::find(required.begin(), required.end(), "parameters"), required.end());

    // A minimal description that satisfies the schema also passes the validator.
    nlohmann::json sample = {
        {"transformation_type", "LoopTiling"},
        {"subgraph", {{"0", {{"element_id", 0}, {"type", "for"}}}}},
        {"parameters", {{"tile_size", 4}}},
    };
    std::string error;
    EXPECT_TRUE(transformations::validate_transformation_schema(sample, error)) << error;

    // A description without "parameters" is accepted for backward compatibility.
    nlohmann::json sample_no_params = {
        {"transformation_type", "LoopDistribute"},
        {"subgraph", {{"0", {{"element_id", 0}, {"type", "for"}}}}},
    };
    EXPECT_TRUE(transformations::validate_transformation_schema(sample_no_params, error)) << error;
}

namespace {

// Build a minimal SDFG with one map nest i->j suitable for most loop-based transforms.
struct LoopFixture {
    builder::StructuredSDFGBuilder builder;
    structured_control_flow::Map* outer_map;
    structured_control_flow::Map* inner_map;
    data_flow::AccessNode* access_A;

    LoopFixture()
        : builder("serialization_test", FunctionType_CPU), outer_map(nullptr), inner_map(nullptr), access_A(nullptr) {
        auto& root = builder.subject().root();

        auto bound = symbolic::integer(16);
        auto indvar_i = symbolic::symbol("i");
        outer_map = &builder.add_map(
            root,
            indvar_i,
            symbolic::Lt(indvar_i, bound),
            symbolic::integer(0),
            symbolic::add(indvar_i, symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );

        auto& body = outer_map->root();
        auto indvar_j = symbolic::symbol("j");
        inner_map = &builder.add_map(
            body,
            indvar_j,
            symbolic::Lt(indvar_j, bound),
            symbolic::integer(0),
            symbolic::add(indvar_j, symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );

        // One container for LocalStorage
        types::Scalar base_desc(types::PrimitiveType::Float);
        types::Array arr_desc(base_desc, symbolic::integer(16));
        types::Pointer ptr_desc(arr_desc);
        builder.add_container("A", ptr_desc, true);

        // Add a block with an access node for "A" inside the inner map
        auto& inner_body = inner_map->root();
        auto& block = builder.add_block(inner_body);
        access_A = &builder.add_access(block, "A");
    }
};

TEST(TransformationSerializationTest, DomainPluginsRegisterIsolatedFactories) {
    LoopFixture f;
    auto loops_context = plugins::Context::global_context();
    auto other_context = plugins::Context::global_context();
    loops::register_loops_plugin(loops_context);

    nlohmann::json desc;
    loops::transformations::LoopTiling(*f.outer_map, 4).to_json(desc);
    EXPECT_EQ(loops_context.transformation_registry().create(f.builder, desc)->name(), "LoopTiling");
    EXPECT_THROW(
        other_context.transformation_registry().create(f.builder, desc),
        transformations::InvalidTransformationDescriptionException
    );
    reordering::register_reordering_plugin(other_context);
    EXPECT_FALSE(other_context.transformation_registry().contains("LoopTiling"));
    EXPECT_FALSE(loops_context.transformation_registry().contains("LoopInterchange"));
    reordering::transformations::LoopInterchange(*f.outer_map, *f.inner_map).to_json(desc);
    EXPECT_EQ(other_context.transformation_registry().create(f.builder, desc)->name(), "LoopInterchange");

    tiles::register_tiles_plugin(other_context);
    transformations::LocalStorage(*f.outer_map, *f.access_A).to_json(desc);
    EXPECT_EQ(other_context.transformation_registry().create(f.builder, desc)->name(), "LocalStorage");
    einsum::register_einsum_plugin(other_context);
    fp_math::register_fp_math_plugin(other_context);
    EXPECT_TRUE(other_context.transformation_registry().contains("EinsumLift"));
    EXPECT_TRUE(other_context.transformation_registry().contains("FuseFMA"));
}

TEST(TransformationSerializationTest, OptEntryPointPreservesFactories) {
    LoopFixture f;
    auto context = plugins::Context::global_context();
    register_opt_plugins(context);

    nlohmann::json desc;
    loops::transformations::LoopTiling(*f.outer_map, 4).to_json(desc);
    std::string error;
    EXPECT_TRUE(
        transformations::verify_transformation_round_trip(context.transformation_registry(), f.builder, desc, error)
    ) << error;
    EXPECT_THROW(register_opt_plugins(context), std::invalid_argument);
    EXPECT_FALSE(context.transformation_registry().contains("OMPTransform"));
    EXPECT_THROW(
        context.transformation_registry().create(f.builder, {{"transformation_type", "Unknown"}}),
        transformations::InvalidTransformationDescriptionException
    );
    EXPECT_THROW(
        context.transformation_registry().create(f.builder, nlohmann::json::object()),
        transformations::InvalidTransformationDescriptionException
    );
}

TEST(TransformationSerializationTest, CoreLoopTransformationsShape) {
    LoopFixture f;

    // LoopTiling
    loops::transformations::LoopTiling tiling(*f.outer_map, 4);
    nlohmann::json j;
    tiling.to_json(j);
    ValidateSerialization(j, 1);

    auto tiling2 = loops::transformations::LoopTiling::from_json(f.builder, j);
    ASSERT_EQ(tiling2.name(), tiling.name());

    // LoopDistribute
    reordering::transformations::LoopDistribute distribute(*f.outer_map);
    nlohmann::json jd;
    distribute.to_json(jd);
    ValidateSerialization(jd, 1);
    auto distribute2 = reordering::transformations::LoopDistribute::from_json(f.builder, jd);
    ASSERT_EQ(distribute2.name(), distribute.name());

    // LoopInterchange
    reordering::transformations::LoopInterchange interchange(*f.outer_map, *f.inner_map);
    nlohmann::json ji;
    interchange.to_json(ji);
    ValidateSerialization(ji, 2);
    auto interchange2 = reordering::transformations::LoopInterchange::from_json(f.builder, ji);
    ASSERT_EQ(interchange2.name(), interchange.name());

    // LocalStorage
    transformations::LocalStorage ils(*f.outer_map, *f.access_A);
    nlohmann::json jils;
    ils.to_json(jils);
    ValidateSerialization(jils, 2);
    auto ils2 = transformations::LocalStorage::from_json(f.builder, jils);
    ASSERT_EQ(ils2.name(), ils.name());

    // LoopSkewing
    loops::transformations::LoopSkewing skew(*f.outer_map, *f.inner_map, 1);
    nlohmann::json js;
    skew.to_json(js);
    ValidateSerialization(js, 2);
    auto skew2 = loops::transformations::LoopSkewing::from_json(f.builder, js);
    ASSERT_EQ(skew2.name(), skew.name());
}

TEST(TransformationSerializationTest, OffloadingAndGPUTransformationsShape) {
    LoopFixture f;

    // CUDATransform
    cuda::CUDATransform cuda_t(*f.outer_map, 32);
    nlohmann::json jc;
    cuda_t.to_json(jc);
    ValidateSerialization(jc, 1);
    auto cuda_t2 = cuda::CUDATransform::from_json(f.builder, jc);
    ASSERT_EQ(cuda_t2.name(), cuda_t.name());

    // CUDAParallelizeNestedMap
    transformations::CUDAParallelizeNestedMap nested(*f.inner_map, 32);
    nlohmann::json jn;
    nested.to_json(jn);
    ValidateSerialization(jn, 1);
    auto nested2 = transformations::CUDAParallelizeNestedMap::from_json(f.builder, jn);
    ASSERT_EQ(nested2.name(), nested.name());

    // GPULoopReordering
    transformations::GPULoopReordering reordering(*f.outer_map);
    nlohmann::json jr;
    reordering.to_json(jr);
    ValidateSerialization(jr, 1);
    auto reordering2 = transformations::GPULoopReordering::from_json(f.builder, jr);
    ASSERT_EQ(reordering2.name(), reordering.name());

    // GPUConditionPropagation
    transformations::GPUConditionPropagation cond_prop(*f.outer_map);
    nlohmann::json jcp;
    cond_prop.to_json(jcp);
    ValidateSerialization(jcp, 1);
    auto cond_prop2 = transformations::GPUConditionPropagation::from_json(f.builder, jcp);
    ASSERT_EQ(cond_prop2.name(), cond_prop.name());

    // GPUConditionPropagationScope
    transformations::GPUConditionPropagationScope cond_prop_scope(*f.outer_map);
    nlohmann::json jcps;
    cond_prop_scope.to_json(jcps);
    ValidateSerialization(jcps, 1);
    auto cond_prop_scope2 = transformations::GPUConditionPropagationScope::from_json(f.builder, jcps);
    ASSERT_EQ(cond_prop_scope2.name(), cond_prop_scope.name());
}

TEST(TransformationSerializationTest, OtherScheduleTransformationsShape) {
    LoopFixture f;

#ifdef DOCC_HAS_TARGET_TENSTORRENT
    // TenstorrentTransform
    sdfg::analysis::AnalysisManager analysis_manager(f.builder.subject());
    tenstorrent::TenstorrentTransform tt_t(f.builder, analysis_manager, *f.outer_map);
    nlohmann::json jtt;
    tt_t.to_json(jtt);
    ValidateSerialization(jtt, 1);
    auto tt_t2 = tenstorrent::TenstorrentTransform::from_json(f.builder, analysis_manager, jtt);
    ASSERT_EQ(tt_t2.name(), tt_t.name());
#endif
}

TEST(TransformationSerializationTest, GpuMmaEinsumTransformRoundTripsAllProperties) {
    LoopFixture f;

    gpu::MmaBlockSize block_size{16, 16, 16};
    gpu::BlockCounts wave_tile{2, 1};
    gpu::GpuMmaEinsumTransform mma(*f.outer_map, &gpu::rocm::ROCM_ARCH_GFX1201, &block_size, &wave_tile);

    nlohmann::json j;
    mma.to_json(j);
    ValidateSerialization(j, 1);

    // Every hint must be captured in the serialized form.
    EXPECT_EQ(j["transformation_type"], "GpuMmaEinsumTransform");
    EXPECT_EQ(j["parameters"]["arch"], gpu::rocm::ROCM_ARCH_GFX1201.unique_id());
    EXPECT_EQ(j["parameters"]["block_size"]["m"], block_size.m);
    EXPECT_EQ(j["parameters"]["block_size"]["n"], block_size.n);
    EXPECT_EQ(j["parameters"]["block_size"]["k"], block_size.k);
    EXPECT_EQ(j["parameters"]["wave_tile"]["blocks_m"], wave_tile.blocks_m);
    EXPECT_EQ(j["parameters"]["wave_tile"]["blocks_n"], wave_tile.blocks_n);

    // Re-serializing the deserialized transform must reproduce byte-identical JSON, proving the
    // round trip preserves the arch, block size, wave tiling and the anchored loop.
    auto mma2 = gpu::GpuMmaEinsumTransform::from_json(f.builder, j);
    ASSERT_EQ(mma2.name(), mma.name());

    nlohmann::json j2;
    mma2.to_json(j2);
    EXPECT_EQ(j, j2);
}

} // namespace
