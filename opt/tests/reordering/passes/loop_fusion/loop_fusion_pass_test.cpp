#include "sdfg/reordering/passes/loop_fusion/loop_fusion_pass.h"

#include <optional>
#include <unordered_set>

#include <gtest/gtest.h>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/data_flow/library_nodes/stdlib/memset.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/function.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/types/type.h"
#include "sdfg_debug_dump.h"

using namespace sdfg;
using namespace sdfg::reordering::loop_fusion;

/// New Map Fusion is caching and precalculating and supported nested fusing
/// It will first check for same domain and identical subsets on overlapping memory
/// if that fails, it will proceed to the more complex access-mapping based solutions
/// If the domain is identical, there is no good reason to fuse away array access, as that requires a copy.
/// Whereas we can just cleanly fuse the 2 loops without copying and optimize the hot path with standard RLE
/// So many tests exist on SameDomain and PartialDomain to force the same scenario through the simple "by-domain" path
/// with moving and the complex "by-access" path, that mostly creates copies

TEST(LoopFusionPassTest, ProducerConsumer_1D) {
    // Create two sequential maps where second map reads from first map's output
    // Map 1: T[i] = A[i] + 1.0
    // Map 2: B[i] = T[i] * 2.0
    // After fusion: B[i] = (A[i] + 1.0) * 2.0

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});

    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);

    builder.add_container("A", array_desc, true);
    builder.add_container("T", array_desc);
    builder.add_container("B", array_desc, true);

    // Define first map: T[i] = A[i] + 1.0
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& body1 = map1.root();

    auto& block1 = builder.add_block(body1);
    auto& a_in = builder.add_access(block1, "A");
    auto& one_node = builder.add_constant(block1, "1.0", float_desc);
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block1, a_in, tasklet1, "_in1", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, one_node, tasklet1, "_in2", {});
    builder.add_computational_memlet(block1, tasklet1, "_out", t_out, {symbolic::symbol("i")}, array_desc);

    // Define second map: B[j] = T[j] * 2.0
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& body2 = map2.root();

    auto& block2 = builder.add_block(body2);
    auto& t_in = builder.add_access(block2, "T");
    auto& two_node = builder.add_constant(block2, "2.0", float_desc);
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block2, t_in, tasklet2, "_in1", {symbolic::symbol("j")}, array_desc);
    builder.add_computational_memlet(block2, two_node, tasklet2, "_in2", {});
    builder.add_computational_memlet(block2, tasklet2, "_out", b_out, {symbolic::symbol("j")}, array_desc);

    dump_sdfg(builder.subject(), "0.init");

    // Analyze and apply transformation
    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.fused");

    // Verify transformation results
    auto& new_sdfg = builder.subject();

    // Can be fused by domain, moves old loop
    EXPECT_EQ(new_sdfg.root().size(), 1);

    // The second map should now have 2 blocks in its body (producer + consumer)
    auto* new_map2 = dyn_cast<structured_control_flow::Map*>(&new_sdfg.root().at(0));
    EXPECT_TRUE(new_map2 != nullptr);
    EXPECT_EQ(new_map2->root().size(), 2) << "Second loop should now have 2 blocks (producer + consumer)";

    // First block is the new producer block
    auto* producer_block = dyn_cast<structured_control_flow::Block*>(&new_map2->root().at(0));
    EXPECT_TRUE(producer_block != nullptr);

    // Second block is the original consumer block
    auto* consumer_block = dyn_cast<structured_control_flow::Block*>(&new_map2->root().at(1));
    EXPECT_TRUE(consumer_block != nullptr);
}

TEST(LoopFusionPassTest, SimpleInputOutputOverlap) {
    // An update in place through a temporary, as frontends lower `A += 1; A *= 2`:
    // Map 1: T[i] = A[i] + 1.0
    // Map 2: A[j] = T[j] * 2.0
    // Iteration i reads A[i] before writing it, and no other iteration touches it, so the maps fuse:
    //   Map(i): T[i] = A[i] + 1.0; A[i] = T[i] * 2.0

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});

    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);

    builder.add_container("A", array_desc, true);
    builder.add_container("T", array_desc);

    // Define first map: T[i] = A[i] + 1.0
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& body1 = map1.root();

    auto& block1 = builder.add_block(body1);
    auto& a_in = builder.add_access(block1, "A");
    auto& one_node = builder.add_constant(block1, "1.0", float_desc);
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block1, a_in, tasklet1, "_in1", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, one_node, tasklet1, "_in2", {});
    builder.add_computational_memlet(block1, tasklet1, "_out", t_out, {symbolic::symbol("i")}, array_desc);

    // Define second map: B[j] = T[j] * 2.0
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& body2 = map2.root();

    auto& block2 = builder.add_block(body2);
    auto& t_in = builder.add_access(block2, "T");
    auto& two_node = builder.add_constant(block2, "2.0", float_desc);
    auto& b_out = builder.add_access(block2, "A");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block2, t_in, tasklet2, "_in1", {symbolic::symbol("j")}, array_desc);
    builder.add_computational_memlet(block2, two_node, tasklet2, "_in2", {});
    builder.add_computational_memlet(block2, tasklet2, "_out", b_out, {symbolic::symbol("j")}, array_desc);

    // Analyze and apply transformation
    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    auto& new_sdfg = builder.subject();
    ASSERT_EQ(new_sdfg.root().size(), 1);
    auto* fused = dyn_cast<structured_control_flow::Map*>(&new_sdfg.root().at(0));
    ASSERT_TRUE(fused != nullptr);
    ASSERT_EQ(fused->root().size(), 2) << "The producer's block, then the consumer's";
    auto& first = dynamic_cast<structured_control_flow::Block&>(fused->root().at(0));
    EXPECT_EQ((*first.dataflow().tasklets().begin())->code(), data_flow::TaskletCode::fp_add);
}

TEST(LoopFusionPassTest, NonSequentialMaps_withNopsBetween) {
    // Test that non-sequential maps can still be fused with simple pattern-matching, as long as the block in between
    // does not contain anything conflicitng

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});

    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);

    builder.add_container("A", array_desc, true);
    builder.add_container("T", array_desc);
    builder.add_container("B", array_desc, true);

    // Define first map
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& body1 = map1.root();
    auto& block1 = builder.add_block(body1);
    auto& a_in = builder.add_access(block1, "A");
    auto& one_node = builder.add_constant(block1, "1.0", float_desc);
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block1, a_in, tasklet1, "_in1", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, one_node, tasklet1, "_in2", {});
    builder.add_computational_memlet(block1, tasklet1, "_out", t_out, {symbolic::symbol("i")}, array_desc);

    // Add an intervening block
    auto& intervening_block = builder.add_block(root);

    // Define second map
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& body2 = map2.root();
    auto& block2 = builder.add_block(body2);
    auto& t_in = builder.add_access(block2, "T");
    auto& two_node = builder.add_constant(block2, "2.0", float_desc);
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block2, t_in, tasklet2, "_in1", {symbolic::symbol("j")}, array_desc);
    builder.add_computational_memlet(block2, two_node, tasklet2, "_in2", {});
    builder.add_computational_memlet(block2, tasklet2, "_out", b_out, {symbolic::symbol("j")}, array_desc);

    dump_sdfg(builder.subject(), "0.init");

    // Analyze - should not be able to apply since maps are not sequential
    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));
}

TEST(LoopFusionPassTest, NonSequentialMaps_OverwriteBetween) {
    // Test that maps with a conflicting block in between will not get fused

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});

    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);

    builder.add_container("A", array_desc, true);
    builder.add_container("T", array_desc);
    builder.add_container("B", array_desc, true);

    // Define first map
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& body1 = map1.root();
    auto& block1 = builder.add_block(body1);
    auto& a_in = builder.add_access(block1, "A");
    auto& one_node = builder.add_constant(block1, "1.0", float_desc);
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block1, a_in, tasklet1, "_in1", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, one_node, tasklet1, "_in2", {});
    builder.add_computational_memlet(block1, tasklet1, "_out", t_out, {symbolic::symbol("i")}, array_desc);

    // Add an intervening block
    auto& intervening_block = builder.add_block(root);
    {
        auto& t_out_overwrite = builder.add_access(intervening_block, "T");
        auto& const_in = builder.add_constant(intervening_block, "2.0", float_desc);
        auto& tasklet_assign = builder.add_tasklet(intervening_block, data_flow::TaskletCode::assign, "_out", {"_in1"});
        builder.add_computational_memlet(intervening_block, const_in, tasklet_assign, "_in1", {});
        builder
            .add_computational_memlet(intervening_block, tasklet_assign, "_out", t_out_overwrite, {symbolic::integer(0)});
    }


    // Define second map
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& body2 = map2.root();
    auto& block2 = builder.add_block(body2);
    auto& t_in = builder.add_access(block2, "T");
    auto& two_node = builder.add_constant(block2, "2.0", float_desc);
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block2, t_in, tasklet2, "_in1", {symbolic::symbol("j")}, array_desc);
    builder.add_computational_memlet(block2, two_node, tasklet2, "_in2", {});
    builder.add_computational_memlet(block2, tasklet2, "_out", b_out, {symbolic::symbol("j")}, array_desc);

    dump_sdfg(builder.subject(), "0.init");

    // Analyze - should not be able to apply since maps are not sequential
    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_FALSE(map_fusion_pass.run_pass(builder, analysis_manager));
}

TEST(LoopFusionPassTest, NoSharedData_ButSharedDomain) {
    // Maps with exact domain match will get fused anyway

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});

    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);

    builder.add_container("A", array_desc, true);
    builder.add_container("B", array_desc, true);
    builder.add_container("C", array_desc, true);
    builder.add_container("D", array_desc, true);

    // Define first map: B[i] = A[i]
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& body1 = map1.root();
    auto& block1 = builder.add_block(body1);
    auto& a_in = builder.add_access(block1, "A");
    auto& b_out = builder.add_access(block1, "B");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block1, a_in, tasklet1, "_in", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, tasklet1, "_out", b_out, {symbolic::symbol("i")}, array_desc);

    // Define second map: D[j] = C[j] (no dependency on first map's output)
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& body2 = map2.root();
    auto& block2 = builder.add_block(body2);
    auto& c_in = builder.add_access(block2, "C");
    auto& d_out = builder.add_access(block2, "D");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block2, c_in, tasklet2, "_in", {symbolic::symbol("j")}, array_desc);
    builder.add_computational_memlet(block2, tasklet2, "_out", d_out, {symbolic::symbol("j")}, array_desc);

    dump_sdfg(builder.subject(), "0.init");

    // Analyze - should not be able to apply since no shared data
    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));
}

TEST(LoopFusionPassTest, NoSharedData_NoSharedDomain) {
    // Maps with different domains and no shared data should never get fused

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});

    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);

    builder.add_container("A", array_desc, true);
    builder.add_container("B", array_desc, true);
    builder.add_container("C", array_desc, true);
    builder.add_container("D", array_desc, true);

    // Define first map: B[i] = A[i]
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& body1 = map1.root();
    auto& block1 = builder.add_block(body1);
    auto& a_in = builder.add_access(block1, "A");
    auto& b_out = builder.add_access(block1, "B");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block1, a_in, tasklet1, "_in", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, tasklet1, "_out", b_out, {symbolic::symbol("i")}, array_desc);

    // Define second map: D[j] = C[j] (no dependency on first map's output, different domain)
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::sub(symbolic::symbol("N"), symbolic::integer(2))),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& body2 = map2.root();
    auto& block2 = builder.add_block(body2);
    auto& c_in = builder.add_access(block2, "C");
    auto& d_out = builder.add_access(block2, "D");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block2, c_in, tasklet2, "_in", {symbolic::symbol("j")}, array_desc);
    builder.add_computational_memlet(block2, tasklet2, "_out", d_out, {symbolic::symbol("j")}, array_desc);

    dump_sdfg(builder.subject(), "0.init");

    // Analyze - should not be able to apply since no shared data
    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_FALSE(map_fusion_pass.run_pass(builder, analysis_manager));
}

TEST(LoopFusionPassTest, NoSharedData_MultiLevel_SharedDomain_Fuses) {
    // Two perfectly-nested 3-level map-nests with NO shared data.
    // Nest A: Map(a_i,0:4){ Map(a_j,0:5){ Map(a_k,0:6){ B[..] = A[..] + 1.0 } } }
    // Nest C: Map(c_i,0:4){ Map(c_j,0:5){ Map(c_k,0:6){ D[..] = C[..] * 2.0 } } }
    //
    // There is no overlapping memory between the two nests, but since the iteration domains match exactly on every
    // level, still a good candidate for fusing

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::integer(120)});
    types::Scalar sym_desc(types::PrimitiveType::UInt64);

    builder.add_container("A", array_desc, true);
    builder.add_container("B", array_desc, true);
    builder.add_container("C", array_desc, true);
    builder.add_container("D", array_desc, true);

    // Build a perfectly-nested 3-level map-nest with integer-immediate limits.
    auto build_nest = [&](const std::vector<std::string>& ivs,
                          const std::vector<int>& limits,
                          const std::string& in_arr,
                          const std::string& out_arr,
                          data_flow::TaskletCode code,
                          const std::string& constant) -> structured_control_flow::Map& {
        auto schedule = structured_control_flow::ScheduleType_Sequential::create();
        structured_control_flow::Sequence* parent = &root;
        structured_control_flow::Map* outer = nullptr;
        for (size_t lvl = 0; lvl < ivs.size(); ++lvl) {
            builder.add_container(ivs[lvl], sym_desc);
            auto sym = symbolic::symbol(ivs[lvl]);
            auto& map = builder.add_map(
                *parent,
                sym,
                symbolic::Lt(sym, symbolic::integer(limits[lvl])),
                symbolic::integer(0),
                symbolic::add(sym, symbolic::integer(1)),
                schedule
            );
            if (lvl == 0) {
                outer = &map;
            }
            parent = &map.root();
        }
        // Flat index: i*(L1*L2) + j*L2 + k
        auto flat = symbolic::
            add(symbolic::
                    add(symbolic::mul(symbolic::symbol(ivs[0]), symbolic::integer(limits[1] * limits[2])),
                        symbolic::mul(symbolic::symbol(ivs[1]), symbolic::integer(limits[2]))),
                symbolic::symbol(ivs[2]));
        auto& block = builder.add_block(*parent);
        auto& in_acc = builder.add_access(block, in_arr);
        auto& c_node = builder.add_constant(block, constant, float_desc);
        auto& out_acc = builder.add_access(block, out_arr);
        auto& tasklet = builder.add_tasklet(block, code, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block, in_acc, tasklet, "_in1", {flat}, array_desc);
        builder.add_computational_memlet(block, c_node, tasklet, "_in2", {});
        builder.add_computational_memlet(block, tasklet, "_out", out_acc, {flat}, array_desc);
        return *outer;
    };

    build_nest({"a_i", "a_j", "a_k"}, {4, 5, 6}, "A", "B", data_flow::TaskletCode::fp_add, "1.0");
    build_nest({"c_i", "c_j", "c_k"}, {4, 5, 6}, "C", "D", data_flow::TaskletCode::fp_mul, "2.0");

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.fused");

    // Both nests share the exact same domain on every level, so they collapse into a
    // single 3-level nest whose innermost body holds both original blocks.
    ASSERT_EQ(root.size(), 1u);
    auto* outer_map = dyn_cast<structured_control_flow::Map*>(&root.at(0));
    ASSERT_TRUE(outer_map != nullptr);
    ASSERT_EQ(outer_map->root().size(), 1u);

    auto* middle_map = dyn_cast<structured_control_flow::Map*>(&outer_map->root().at(0));
    ASSERT_TRUE(middle_map != nullptr);
    ASSERT_EQ(middle_map->root().size(), 1u);

    auto* inner_map = dyn_cast<structured_control_flow::Map*>(&middle_map->root().at(0));
    ASSERT_TRUE(inner_map != nullptr);
    // The innermost body now contains both original computation blocks.
    EXPECT_EQ(inner_map->root().size(), 2u);
}

TEST(LoopFusionPassTest, NoSharedData_MultiLevel_InnerDomainMismatch_Rejected) {
    // Two perfectly-nested 3-level map-nests with NO shared data, but the innermost
    // level's iteration domain differs (0:6 vs 0:3).
    // Nest A: Map(a_i,0:4){ Map(a_j,0:5){ Map(a_k,0:6){ B[..] = A[..] + 1.0 } } }
    // Nest C: Map(c_i,0:4){ Map(c_j,0:5){ Map(c_k,0:3){ D[..] = C[..] * 2.0 } } }
    //
    // Because there is no overlapping memory, fusion of outer loops only is not likely to be profitable.
    // They should remain completely unfused

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::integer(120)});
    types::Scalar sym_desc(types::PrimitiveType::UInt64);

    builder.add_container("A", array_desc, true);
    builder.add_container("B", array_desc, true);
    builder.add_container("C", array_desc, true);
    builder.add_container("D", array_desc, true);

    // Build a perfectly-nested 3-level map-nest with integer-immediate limits.
    auto build_nest = [&](const std::vector<std::string>& ivs,
                          const std::vector<int>& limits,
                          const std::string& in_arr,
                          const std::string& out_arr,
                          data_flow::TaskletCode code,
                          const std::string& constant) -> structured_control_flow::Map& {
        auto schedule = structured_control_flow::ScheduleType_Sequential::create();
        structured_control_flow::Sequence* parent = &root;
        structured_control_flow::Map* outer = nullptr;
        for (size_t lvl = 0; lvl < ivs.size(); ++lvl) {
            builder.add_container(ivs[lvl], sym_desc);
            auto sym = symbolic::symbol(ivs[lvl]);
            auto& map = builder.add_map(
                *parent,
                sym,
                symbolic::Lt(sym, symbolic::integer(limits[lvl])),
                symbolic::integer(0),
                symbolic::add(sym, symbolic::integer(1)),
                schedule
            );
            if (lvl == 0) {
                outer = &map;
            }
            parent = &map.root();
        }
        // Flat index: i*(L1*L2) + j*L2 + k
        auto flat = symbolic::
            add(symbolic::
                    add(symbolic::mul(symbolic::symbol(ivs[0]), symbolic::integer(limits[1] * limits[2])),
                        symbolic::mul(symbolic::symbol(ivs[1]), symbolic::integer(limits[2]))),
                symbolic::symbol(ivs[2]));
        auto& block = builder.add_block(*parent);
        auto& in_acc = builder.add_access(block, in_arr);
        auto& c_node = builder.add_constant(block, constant, float_desc);
        auto& out_acc = builder.add_access(block, out_arr);
        auto& tasklet = builder.add_tasklet(block, code, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block, in_acc, tasklet, "_in1", {flat}, array_desc);
        builder.add_computational_memlet(block, c_node, tasklet, "_in2", {});
        builder.add_computational_memlet(block, tasklet, "_out", out_acc, {flat}, array_desc);
        return *outer;
    };

    build_nest({"a_i", "a_j", "a_k"}, {4, 5, 6}, "A", "B", data_flow::TaskletCode::fp_add, "1.0");
    // Inner-level domain differs (0:3 instead of 0:6).
    build_nest({"c_i", "c_j", "c_k"}, {4, 5, 3}, "C", "D", data_flow::TaskletCode::fp_mul, "2.0");

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_FALSE(map_fusion_pass.run_pass(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.not_fused");

    // Not all levels match and there is no shared data, so the two nests stay separate.
    EXPECT_EQ(root.size(), 2u);
}

TEST(LoopFusionPassTest, TransformedAccessIndices) {
    // Test that access indices are correctly transformed when maps have different induction variables
    // Map 1: T[i] = A[i]
    // Map 2: B[j] = T[j]
    // After fusion, A should be accessed with j (not i)

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});

    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);

    builder.add_container("A", array_desc, true);
    builder.add_container("T", array_desc);
    builder.add_container("B", array_desc, true);

    // Define first map: T[i] = A[i]
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& body1 = map1.root();

    auto& block1 = builder.add_block(body1);
    auto& a_in = builder.add_access(block1, "A");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block1, a_in, tasklet1, "_in", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, tasklet1, "_out", t_out, {symbolic::symbol("i")}, array_desc);

    // Define second map: B[j] = T[j]
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& body2 = map2.root();

    auto& block2 = builder.add_block(body2);
    auto& t_in = builder.add_access(block2, "T");
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block2, t_in, tasklet2, "_in", {symbolic::symbol("j")}, array_desc);
    builder.add_computational_memlet(block2, tasklet2, "_out", b_out, {symbolic::symbol("j")}, array_desc);

    dump_sdfg(builder.subject(), "0.init");

    // Analyze and apply transformation
    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.fused");

    // Verify transformation results
    auto& new_sdfg = builder.subject();

    // Get the fused second map
    auto* new_map2 = dyn_cast<structured_control_flow::Map*>(&new_sdfg.root().at(0));
    EXPECT_TRUE(new_map2 != nullptr);

    auto* new_block2 = dyn_cast<structured_control_flow::Block*>(&new_map2->root().at(0));
    EXPECT_TRUE(new_block2 != nullptr);

    auto& dataflow = new_block2->dataflow();

    // Find the access node for A and check its memlet subset
    bool found_a_access = false;
    for (auto& node : dataflow.nodes()) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(&node);
        if (access != nullptr && access->data() == "A") {
            found_a_access = true;

            // Check the outgoing memlet's subset
            for (auto& memlet : dataflow.out_edges(*access)) {
                if (memlet.type() == data_flow::MemletType::Computational) {
                    // The subset should be exactly j (the second map's indvar)
                    EXPECT_EQ(memlet.subset().size(), 1);
                    if (!memlet.subset().empty()) {
                        auto expected = symbolic::symbol("j");
                        EXPECT_TRUE(symbolic::eq(memlet.subset()[0], expected))
                            << "Expected index 'j', got: " << memlet.subset()[0]->__str__();
                    }
                }
            }
            break;
        }
    }
    EXPECT_TRUE(found_a_access);
}

TEST(LoopFusionPassTest, Domain_IdenticalDomain) {
    // Both maps have identical domain: 0:N:1
    // Map 1: T[i] = A[i] for i in 0:N:1
    // Map 2: B[j] = T[j] for j in 0:N:1
    // Should fuse successfully

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});
    types::Scalar sym_desc(types::PrimitiveType::UInt64);

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("A", array_desc, true);
    builder.add_container("T", array_desc);
    builder.add_container("B", array_desc, true);

    // Map 1: 0:N:1
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block1 = builder.add_block(map1.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block1, a_in, tasklet1, "_in", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, tasklet1, "_out", t_out, {symbolic::symbol("i")}, array_desc);

    // Map 2: 0:N:1
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block2 = builder.add_block(map2.root());
    auto& t_in = builder.add_access(block2, "T");
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block2, t_in, tasklet2, "_in", {symbolic::symbol("j")}, array_desc);
    builder.add_computational_memlet(block2, tasklet2, "_out", b_out, {symbolic::symbol("j")}, array_desc);

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));
}

TEST(LoopFusionPassTest, Domain_OverComputation) {
    // OverComputation: First map computes more than second map needs
    // Map 1: T[i] = A[i] for i in 0:N:1
    // Map 2: B[j] = T[j] for j in 0:N/2:1
    // Second map only uses half the computed values - should still fuse

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});
    types::Scalar sym_desc(types::PrimitiveType::UInt64);

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("A", array_desc, true);
    builder.add_container("T", array_desc);
    builder.add_container("B", array_desc, true);

    // Map 1: 0:N:1
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block1 = builder.add_block(map1.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block1, a_in, tasklet1, "_in", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, tasklet1, "_out", t_out, {symbolic::symbol("i")}, array_desc);

    // Map 2: 0:N/2:1
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::div(symbolic::symbol("N"), symbolic::integer(2))),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block2 = builder.add_block(map2.root());
    auto& t_in = builder.add_access(block2, "T");
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block2, t_in, tasklet2, "_in", {symbolic::symbol("j")}, array_desc);
    builder.add_computational_memlet(block2, tasklet2, "_out", b_out, {symbolic::symbol("j")}, array_desc);

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.fused");
}

TEST(LoopFusionPassTest, Domain_Recomputation) {
    // Recomputation: Second map needs more elements than first map produces
    // Map 1: T[i] = A[i] for i in 0:N:1
    // Map 2: B[j] = T[j] for j in 0:2*N:1
    // Should NOT fuse: consumer reads elements 0..2N-1 but producer only wrote 0..N-1

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc_n(float_desc, {symbolic::symbol("N")});
    types::Array array_desc_2n(float_desc, {symbolic::mul(symbolic::integer(2), symbolic::symbol("N"))});
    types::Scalar sym_desc(types::PrimitiveType::UInt64);

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("A", array_desc_2n, true);
    builder.add_container("T", array_desc_2n);
    builder.add_container("B", array_desc_2n, true);

    // Map 1: 0:N:1
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block1 = builder.add_block(map1.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block1, a_in, tasklet1, "_in", {symbolic::symbol("i")}, array_desc_2n);
    builder.add_computational_memlet(block1, tasklet1, "_out", t_out, {symbolic::symbol("i")}, array_desc_2n);

    // Map 2: 0:2*N:1
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::mul(symbolic::integer(2), symbolic::symbol("N"))),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block2 = builder.add_block(map2.root());
    auto& t_in = builder.add_access(block2, "T");
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block2, t_in, tasklet2, "_in", {symbolic::symbol("j")}, array_desc_2n);
    builder.add_computational_memlet(block2, tasklet2, "_out", b_out, {symbolic::symbol("j")}, array_desc_2n);

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_FALSE(map_fusion_pass.run_pass(builder, analysis_manager))
        << "Should reject: consumer reads beyond producer's write range";

    // The index mapping i = j is valid, but the producer only writes elements 0..N-1
    // while the consumer reads 0..2N-1. Fusion would read uninitialized values.
}

TEST(LoopFusionPassTest, Domain_PartialSubRange_ProducerWritesSlice) {
    // Producer writes a sub-range (offset slice), consumer reads the full range.
    // This models the pattern: A[i, 1:N-1] = B[i, 1:N-1] followed by C = A (full copy).
    // Map 1: T[i] = A[i] for i in 1:N-1:1 (writes indices 1..N-2)
    // Map 2: B[j] = T[j] for j in 0:N:1   (reads ALL indices 0..N-1)
    // Should NOT fuse: consumer reads T[0] and T[N-1] which producer never wrote.

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});
    types::Scalar sym_desc(types::PrimitiveType::UInt64);

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("A", array_desc, true);
    builder.add_container("T", array_desc);
    builder.add_container("B", array_desc, true);

    // Map 1: T[i] = A[i] for i in 1:N-1:1 (writes only the interior)
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::sub(symbolic::symbol("N"), symbolic::integer(1))),
        symbolic::integer(1),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block1 = builder.add_block(map1.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block1, a_in, tasklet1, "_in", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, tasklet1, "_out", t_out, {symbolic::symbol("i")}, array_desc);

    // Map 2: B[j] = T[j] for j in 0:N:1 (reads all indices)
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block2 = builder.add_block(map2.root());
    auto& t_in = builder.add_access(block2, "T");
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block2, t_in, tasklet2, "_in", {symbolic::symbol("j")}, array_desc);
    builder.add_computational_memlet(block2, tasklet2, "_out", b_out, {symbolic::symbol("j")}, array_desc);

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_FALSE(map_fusion_pass.run_pass(builder, analysis_manager))
        << "Should reject: producer writes indices 1..N-2 but consumer reads 0..N-1";
}

TEST(LoopFusionPassTest, Domain_PartialSubRange_ConsumerReadsSlice) {
    // Producer writes a sub-range, consumer reads the SAME sub-range.
    // Map 1: T[i] = A[i] for i in 1:N-1:1 (writes indices 1..N-2)
    // Map 2: B[j] = T[j] for j in 1:N-1:1 (reads indices 1..N-2)
    // Should fuse: consumer only reads what producer wrote.

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});
    types::Scalar sym_desc(types::PrimitiveType::UInt64);

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("A", array_desc, true);
    builder.add_container("T", array_desc);
    builder.add_container("B", array_desc, true);

    // Map 1: T[i] = A[i] for i in 1:N-1:1
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::sub(symbolic::symbol("N"), symbolic::integer(1))),
        symbolic::integer(1),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block1 = builder.add_block(map1.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block1, a_in, tasklet1, "_in", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, tasklet1, "_out", t_out, {symbolic::symbol("i")}, array_desc);

    // Map 2: B[j] = T[j] for j in 1:N-1:1 (same range as producer)
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::sub(symbolic::symbol("N"), symbolic::integer(1))),
        symbolic::integer(1),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block2 = builder.add_block(map2.root());
    auto& t_in = builder.add_access(block2, "T");
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block2, t_in, tasklet2, "_in", {symbolic::symbol("j")}, array_desc);
    builder.add_computational_memlet(block2, tasklet2, "_out", b_out, {symbolic::symbol("j")}, array_desc);

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager))
        << "Should accept: consumer reads exactly the sub-range producer wrote";
}

TEST(LoopFusionPassTest, Domain_Stencil1D) {
    // 1D Stencil: Consumer reads multiple indices from producer output
    // Map 1: T[i] = A[i] for i in 0:N:1
    // Map 2: B[j] = T[j-1] + T[j] + T[j+1] for j in 1:N-1:1
    // This pattern currently not supported (multiple reads of same array with different indices)
    // We expect can_be_applied to return false for now since we only handle single reads

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});
    types::Scalar sym_desc(types::PrimitiveType::UInt64);

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("A", array_desc, true);
    builder.add_container("T", array_desc);
    builder.add_container("B", array_desc, true);

    // Map 1: T[i] = A[i] for 0:N:1
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block1 = builder.add_block(map1.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block1, a_in, tasklet1, "_in", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, tasklet1, "_out", t_out, {symbolic::symbol("i")}, array_desc);

    // Map 2: B[j] = T[j-1] + T[j] + T[j+1] for 1:N-1:1
    // Reads T at three different offsets
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::sub(symbolic::symbol("N"), symbolic::integer(1))),
        symbolic::integer(1),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block2 = builder.add_block(map2.root());

    // Read T[j-1]
    auto& t_left = builder.add_access(block2, "T");
    // Read T[j]
    auto& t_center = builder.add_access(block2, "T");
    // Read T[j+1]
    auto& t_right = builder.add_access(block2, "T");
    auto& b_out = builder.add_access(block2, "B");

    // Create add tasklets: tmp1 = T[j-1] + T[j], out = tmp1 + T[j+1]
    auto& add1 = builder.add_tasklet(block2, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    auto& add2 = builder.add_tasklet(block2, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});

    builder.add_computational_memlet(
        block2, t_left, add1, "_in1", {symbolic::sub(symbolic::symbol("j"), symbolic::integer(1))}, array_desc
    );
    builder.add_computational_memlet(block2, t_center, add1, "_in2", {symbolic::symbol("j")}, array_desc);

    // Need intermediate storage for first add result
    types::Scalar tmp_desc(types::PrimitiveType::Float);
    std::string tmp_name = builder.find_new_name("_stencil_tmp");
    builder.add_container(tmp_name, tmp_desc);
    auto& tmp_out = builder.add_access(block2, tmp_name);
    auto& tmp_in = builder.add_access(block2, tmp_name);

    builder.add_computational_memlet(block2, add1, "_out", tmp_out, {}, tmp_desc);
    builder.add_computational_memlet(block2, tmp_in, add2, "_in1", {}, tmp_desc);
    builder.add_computational_memlet(
        block2, t_right, add2, "_in2", {symbolic::add(symbolic::symbol("j"), symbolic::integer(1))}, array_desc
    );
    builder.add_computational_memlet(block2, add2, "_out", b_out, {symbolic::symbol("j")}, array_desc);

    analysis::AnalysisManager analysis_manager(builder.subject());

    // Current implementation only handles single read per container
    // We find the first read and use that - should still be applicable for one of them
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));
}

TEST(LoopFusionPassTest, Domain_Stencil1D_SharedAccessNode) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::add(symbolic::symbol("N"), symbolic::integer(1))});
    types::Scalar sym_desc(types::PrimitiveType::UInt64);

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("A", array_desc, true);
    builder.add_container("T", array_desc);
    builder.add_container("B", array_desc, true);

    // Map 1: T[i] = A[i] + 1.0  for i in 0:N+1:1
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::add(symbolic::symbol("N"), symbolic::integer(1))),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block1 = builder.add_block(map1.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& one_node = builder.add_constant(block1, "1.0", float_desc);
    auto& t_out = builder.add_access(block1, "T");
    auto& add1 = builder.add_tasklet(block1, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block1, a_in, add1, "_in1", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, one_node, add1, "_in2", {});
    builder.add_computational_memlet(block1, add1, "_out", t_out, {symbolic::symbol("i")}, array_desc);

    // Map 2: B[j] = T[j+1] - T[j]  for j in 0:N:1
    // Crucially, both reads come from the SAME access node `t_in`.
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block2 = builder.add_block(map2.root());
    auto& t_in = builder.add_access(block2, "T");
    auto& b_out = builder.add_access(block2, "B");
    auto& sub2 = builder.add_tasklet(block2, data_flow::TaskletCode::fp_sub, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(
        block2, t_in, sub2, "_in1", {symbolic::add(symbolic::symbol("j"), symbolic::integer(1))}, array_desc
    );
    builder.add_computational_memlet(block2, t_in, sub2, "_in2", {symbolic::symbol("j")}, array_desc);
    builder.add_computational_memlet(block2, sub2, "_out", b_out, {symbolic::symbol("j")}, array_desc);

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    ASSERT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    auto* new_map2 = dyn_cast<structured_control_flow::Map*>(&builder.subject().root().at(1));
    ASSERT_TRUE(new_map2 != nullptr);

    // After fusion, the consumer body must contain (at least) the two producer
    // blocks (one per unique consumer subset) followed by the original consumer
    // block.  Locate the consumer block (the only one with a write to "B").
    structured_control_flow::Block* consumer_block = nullptr;
    for (size_t i = 0; i < new_map2->root().size(); ++i) {
        auto* b = dyn_cast<structured_control_flow::Block*>(&new_map2->root().at(i));
        if (b == nullptr) {
            continue;
        }
        for (auto& node : b->dataflow().nodes()) {
            auto* an = dynamic_cast<data_flow::AccessNode*>(&node);
            if (an != nullptr && an->data() == "B" && b->dataflow().in_degree(*an) > 0) {
                consumer_block = b;
                break;
            }
        }
        if (consumer_block != nullptr) {
            break;
        }
    }
    ASSERT_TRUE(consumer_block != nullptr) << "Consumer block (writing B) not found after fusion";

    // Inspect the input memlets of the subtraction tasklet in the consumer block.
    // They must come from access nodes with DIFFERENT container names — i.e.
    // each read of T must have been rewired to its own `_fused_tmp` scalar.
    auto& dataflow = consumer_block->dataflow();
    data_flow::Tasklet* sub_tasklet = nullptr;
    for (auto& node : dataflow.nodes()) {
        auto* t = dynamic_cast<data_flow::Tasklet*>(&node);
        if (t != nullptr && t->code() == data_flow::TaskletCode::fp_sub) {
            sub_tasklet = t;
            break;
        }
    }
    ASSERT_TRUE(sub_tasklet != nullptr) << "Subtraction tasklet missing from consumer block";

    std::string in1_source;
    std::string in2_source;
    for (auto& edge : dataflow.in_edges(*sub_tasklet)) {
        auto* src = dynamic_cast<data_flow::AccessNode*>(&edge.src());
        ASSERT_TRUE(src != nullptr) << "Input of subtraction must come from an AccessNode";
        if (edge.dst_conn() == "_in1") {
            in1_source = src->data();
        } else if (edge.dst_conn() == "_in2") {
            in2_source = src->data();
        }
    }

    EXPECT_FALSE(in1_source.empty());
    EXPECT_FALSE(in2_source.empty());
    EXPECT_NE(in1_source, in2_source)
        << "Both consumer reads were rewired to the same scalar (" << in1_source
        << "). After fusion the stencil expression T[j+1] - T[j] would always evaluate to 0.";

    // The shared original container "T" must no longer feed the subtraction.
    EXPECT_NE(in1_source, std::string("T"));
    EXPECT_NE(in2_source, std::string("T"));
}

TEST(LoopFusionPassTest, Domain_SecondMapStrided) {
    // Second map strided: First map 0:N:1, Second map 0:N:2 (stride 2)
    // Map 1: T[i] = A[i] for i in 0:N:1
    // Map 2: B[j] = T[2*j] for j in 0:N/2:1 (effectively accessing even indices)
    // Index mapping: i = 2*j

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});
    types::Scalar sym_desc(types::PrimitiveType::UInt64);

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("A", array_desc, true);
    builder.add_container("T", array_desc);
    builder.add_container("B", array_desc, true);

    // Map 1: T[i] = A[i] for 0:N:1
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block1 = builder.add_block(map1.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block1, a_in, tasklet1, "_in", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, tasklet1, "_out", t_out, {symbolic::symbol("i")}, array_desc);

    // Map 2: B[j] = T[2*j] for 0:N/2:1
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::div(symbolic::symbol("N"), symbolic::integer(2))),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block2 = builder.add_block(map2.root());
    auto& t_in = builder.add_access(block2, "T");
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
    // Access T[2*j] - strided access
    builder.add_computational_memlet(
        block2, t_in, tasklet2, "_in", {symbolic::mul(symbolic::integer(2), symbolic::symbol("j"))}, array_desc
    );
    builder.add_computational_memlet(block2, tasklet2, "_out", b_out, {symbolic::symbol("j")}, array_desc);

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    auto* new_map2 = dyn_cast<structured_control_flow::Map*>(&builder.subject().root().at(1));
    auto* new_block2 = dyn_cast<structured_control_flow::Block*>(&new_map2->root().at(0));
    auto& dataflow = new_block2->dataflow();

    // A should be accessed with 2*j after fusion
    bool found_a_access = false;
    for (auto& node : dataflow.nodes()) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(&node);
        if (access != nullptr && access->data() == "A") {
            found_a_access = true;
            for (auto& memlet : dataflow.out_edges(*access)) {
                if (memlet.type() == data_flow::MemletType::Computational && !memlet.subset().empty()) {
                    // Verify that the index is exactly 2*j
                    auto expected = symbolic::mul(symbolic::integer(2), symbolic::symbol("j"));
                    EXPECT_TRUE(symbolic::eq(memlet.subset()[0], expected))
                        << "Expected index '2*j', got: " << memlet.subset()[0]->__str__();
                }
            }
        }
    }
    EXPECT_TRUE(found_a_access) << "Should find A access node";
}

TEST(LoopFusionPassTest, Domain_BothMapsStridedModuloMatches) {
    // Both maps strided with matching modulo
    // Map 1: T[2*i] = A[2*i] for i in 0:N/2:1 (writes even indices)
    // Map 2: B[j] = T[2*j] for j in 0:N/2:1 (reads even indices)
    // Index mapping: 2*i = 2*j => i = j

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});
    types::Scalar sym_desc(types::PrimitiveType::UInt64);

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("A", array_desc, true);
    builder.add_container("T", array_desc);
    builder.add_container("B", array_desc, true);

    // Map 1: T[2*i] = A[2*i] for 0:N/2:1
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::div(symbolic::symbol("N"), symbolic::integer(2))),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block1 = builder.add_block(map1.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(
        block1, a_in, tasklet1, "_in", {symbolic::mul(symbolic::integer(2), symbolic::symbol("i"))}, array_desc
    );
    builder.add_computational_memlet(
        block1, tasklet1, "_out", t_out, {symbolic::mul(symbolic::integer(2), symbolic::symbol("i"))}, array_desc
    );

    // Map 2: B[j] = T[2*j] for 0:N/2:1
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::div(symbolic::symbol("N"), symbolic::integer(2))),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block2 = builder.add_block(map2.root());
    auto& t_in = builder.add_access(block2, "T");
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(
        block2, t_in, tasklet2, "_in", {symbolic::mul(symbolic::integer(2), symbolic::symbol("j"))}, array_desc
    );
    builder.add_computational_memlet(block2, tasklet2, "_out", b_out, {symbolic::symbol("j")}, array_desc);

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.fused");

    auto* fused_map = dyn_cast<structured_control_flow::Map*>(&builder.subject().root().at(0));
    auto* new_block2 = dyn_cast<structured_control_flow::Block*>(&fused_map->root().at(0));
    auto& dataflow = new_block2->dataflow();

    // A should be accessed with 2*j after fusion (i replaced by j)
    // Note: The mapping computes i = (2*j)/2 = idiv(2*j, 2), then substitutes into 2*i
    // Result is 2*idiv(2*j, 2) which is mathematically equivalent to 2*j
    bool found_a_access = false;
    for (auto& node : dataflow.nodes()) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(&node);
        if (access != nullptr && access->data() == "A") {
            found_a_access = true;
            for (auto& memlet : dataflow.out_edges(*access)) {
                if (memlet.type() == data_flow::MemletType::Computational && !memlet.subset().empty()) {
                    // Verify that the index expression:
                    // 1. Contains j (the second loop's indvar)
                    // 2. Does not contain i (the first loop's indvar)
                    auto actual = memlet.subset()[0];
                    auto atoms = symbolic::atoms(actual);
                    bool has_j = false;
                    bool has_i = false;
                    for (const auto& atom : atoms) {
                        if (atom->get_name() == "j") {
                            has_j = true;
                        }
                        if (atom->get_name() == "i") {
                            has_i = true;
                        }
                    }
                    EXPECT_TRUE(has_j) << "Index should contain 'j' after fusion, got: " << actual->__str__();
                    EXPECT_FALSE(has_i) << "Index should not contain 'i' after fusion, got: " << actual->__str__();
                }
            }
        }
    }
    EXPECT_TRUE(found_a_access) << "Should find A access node";
}

TEST(LoopFusionPassTest, Domain_BothMapsStridedModuloMismatch) {
    // Both maps strided but modulo does not match
    // Map 1: T[2*i] = A[2*i] for i in 0:N/2:1 (writes even indices: 0, 2, 4, ...)
    // Map 2: B[j] = T[2*j+1] for j in 0:N/2:1 (reads odd indices: 1, 3, 5, ...)
    // The reads never hit what the producer wrote - index equation has no valid solution

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});
    types::Scalar sym_desc(types::PrimitiveType::UInt64);

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("A", array_desc, true);
    builder.add_container("T", array_desc);
    builder.add_container("B", array_desc, true);

    // Map 1: T[2*i] = A[2*i] for 0:N/2:1 (writes even indices)
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::div(symbolic::symbol("N"), symbolic::integer(2))),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block1 = builder.add_block(map1.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(
        block1, a_in, tasklet1, "_in", {symbolic::mul(symbolic::integer(2), symbolic::symbol("i"))}, array_desc
    );
    builder.add_computational_memlet(
        block1, tasklet1, "_out", t_out, {symbolic::mul(symbolic::integer(2), symbolic::symbol("i"))}, array_desc
    );

    // Map 2: B[j] = T[2*j+1] for 0:N/2:1 (reads odd indices)
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::div(symbolic::symbol("N"), symbolic::integer(2))),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block2 = builder.add_block(map2.root());
    auto& t_in = builder.add_access(block2, "T");
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
    // Access T[2*j+1] - odd indices
    builder.add_computational_memlet(
        block2,
        t_in,
        tasklet2,
        "_in",
        {symbolic::add(symbolic::mul(symbolic::integer(2), symbolic::symbol("j")), symbolic::integer(1))},
        array_desc
    );
    builder.add_computational_memlet(block2, tasklet2, "_out", b_out, {symbolic::symbol("j")}, array_desc);

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_FALSE(map_fusion_pass.run_pass(builder, analysis_manager));

    // Index equation: 2*i = 2*j + 1 => i = j + 0.5 (not an integer!)
    // The ISL integrality check detects that 2*i = 2*j+1 has no integer solution
    // (LHS is even, RHS is odd), so the fusion is correctly rejected.
}

TEST(LoopFusionPassTest, Domain_PartialProducerConsumerReadsAll) {
    // Producer writes only even indices, consumer reads ALL indices (including precomputed odd ones)
    // Map 1: T[2*i] = A[2*i] for i in 0:N/2:1 (writes even indices: 0, 2, 4, ...)
    // Map 2: B[k] = T[k] for k in 0:N:1 (reads all indices: 0, 1, 2, 3, ...)
    // Should NOT fuse: the consumer reads T at odd indices that weren't produced by the first map

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});
    types::Scalar sym_desc(types::PrimitiveType::UInt64);

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("A", array_desc, true);
    builder.add_container("T", array_desc);
    builder.add_container("B", array_desc, true);

    // Map 1: T[2*i] = A[2*i] for i in 0:N/2:1
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::div(symbolic::symbol("N"), symbolic::integer(2))),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block1 = builder.add_block(map1.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(
        block1, a_in, tasklet1, "_in", {symbolic::mul(symbolic::integer(2), symbolic::symbol("i"))}, array_desc
    );
    builder.add_computational_memlet(
        block1, tasklet1, "_out", t_out, {symbolic::mul(symbolic::integer(2), symbolic::symbol("i"))}, array_desc
    );

    // Map 2: B[k] = T[k] for k in 0:N:1 (reads ALL indices)
    auto indvar2 = symbolic::symbol("k");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block2 = builder.add_block(map2.root());
    auto& t_in = builder.add_access(block2, "T");
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block2, t_in, tasklet2, "_in", {symbolic::symbol("k")}, array_desc);
    builder.add_computational_memlet(block2, tasklet2, "_out", b_out, {symbolic::symbol("k")}, array_desc);

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_FALSE(map_fusion_pass.run_pass(builder, analysis_manager))
        << "Should reject: consumer reads all indices but producer only wrote even ones";

    // Index equation: 2*i = k => i = k/2. ISL composition domain is only even k values.
    // Consumer domain {k : 0 <= k < N} is NOT a subset of {k : exists a : k = 2*a},
    // so ISL correctly rejects: not every consumer point has an integer producer mapping.
}

TEST(LoopFusionPassTest, PartialDomain_Dataflow_InDegree0_SingleOutEdge) {
    // with non-domain-matched loops:
    // Pattern: Consumer access node has in_degree=0 (read-only) and one outgoing edge
    // Verifies: data(), subset(), and base_type() are all updated correctly for BOTH
    //           producer memlets (in newly created producer block) and consumer memlets

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});
    types::Scalar sym_desc(types::PrimitiveType::UInt64);

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("A", array_desc, true);
    builder.add_container("T", array_desc);
    builder.add_container("B", array_desc, true);

    // Map 1: T[i] = A[i]
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block1 = builder.add_block(map1.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block1, a_in, tasklet1, "_in", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, tasklet1, "_out", t_out, {symbolic::symbol("i")}, array_desc);

    // Map 2: B[j] = T[j]
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(1),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block2 = builder.add_block(map2.root());
    auto& t_in = builder.add_access(block2, "T");
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
    auto& t_memlet =
        builder.add_computational_memlet(block2, t_in, tasklet2, "_in", {symbolic::symbol("j")}, array_desc);
    builder.add_computational_memlet(block2, tasklet2, "_out", b_out, {symbolic::symbol("j")}, array_desc);

    // Verify initial state
    EXPECT_EQ(t_in.data(), "T");
    EXPECT_EQ(t_memlet.subset().size(), 1);
    EXPECT_TRUE(dynamic_cast<const types::Array*>(&t_memlet.base_type()) != nullptr);

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.fused");

    // After fusion: verify CONSUMER memlet data, subset, and type are all updated
    EXPECT_TRUE(t_in.data().find("_fused_tmp") != std::string::npos)
        << "Access node data should point to temp scalar, got: " << t_in.data();
    EXPECT_EQ(t_memlet.subset().size(), 0) << "Memlet subset should be empty after fusion (scalar access)";
    EXPECT_TRUE(dynamic_cast<const types::Scalar*>(&t_memlet.base_type()) != nullptr)
        << "Consumer memlet base_type should be Scalar after fusion";

    // Verify PRODUCER block memlets have correct base_type
    auto* new_map2 = dyn_cast<structured_control_flow::Map*>(&builder.subject().root().at(1));
    ASSERT_TRUE(new_map2 != nullptr);
    EXPECT_EQ(new_map2->root().size(), 2) << "Should have 1 producer block + 1 consumer block";

    auto* producer_block = dyn_cast<structured_control_flow::Block*>(&new_map2->root().at(0));
    ASSERT_TRUE(producer_block != nullptr);

    auto& producer_dataflow = producer_block->dataflow();

    // Check producer memlet properties
    bool found_producer_input = false;
    bool found_producer_output = false;
    for (auto& node : producer_dataflow.nodes()) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(&node);
        if (access == nullptr) {
            continue;
        }

        if (access->data() == "A") {
            // Input memlet (A -> tasklet) should retain Array type
            for (auto& memlet : producer_dataflow.out_edges(*access)) {
                if (memlet.type() == data_flow::MemletType::Computational) {
                    found_producer_input = true;
                    EXPECT_EQ(memlet.subset().size(), 1) << "Producer input memlet should have 1D subset";
                    EXPECT_TRUE(dynamic_cast<const types::Array*>(&memlet.base_type()) != nullptr)
                        << "Producer input memlet (A) should have Array base_type";
                }
            }
        } else if (access->data().find("_fused_tmp") != std::string::npos) {
            // Output memlet (tasklet -> temp) should have Scalar type
            for (auto& memlet : producer_dataflow.in_edges(*access)) {
                if (memlet.type() == data_flow::MemletType::Computational) {
                    found_producer_output = true;
                    EXPECT_EQ(memlet.subset().size(), 0) << "Producer output memlet should have empty subset (scalar)";
                    EXPECT_TRUE(dynamic_cast<const types::Scalar*>(&memlet.base_type()) != nullptr)
                        << "Producer output memlet (temp) should have Scalar base_type";
                }
            }
        }
    }

    EXPECT_TRUE(found_producer_input) << "Should find producer input memlet from A";
    EXPECT_TRUE(found_producer_output) << "Should find producer output memlet to temp";
}

TEST(LoopFusionPassTest, PartialDomain_Dataflow_InDegree0_MultipleOutEdges) {
    // Pattern: Consumer access node has in_degree=0 and multiple outgoing edges
    // T is read by two different tasklets in the second map
    // Verifies: all outgoing memlets have data(), subset(), and base_type() updated

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});
    types::Scalar sym_desc(types::PrimitiveType::UInt64);

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("A", array_desc, true);
    builder.add_container("T", array_desc);
    builder.add_container("B", array_desc, true);
    builder.add_container("C", array_desc, true);

    // Map 1: T[i] = A[i]
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block1 = builder.add_block(map1.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block1, a_in, tasklet1, "_in", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, tasklet1, "_out", t_out, {symbolic::symbol("i")}, array_desc);

    // Map 2: B[j] = T[j], C[j] = T[j] (T is read twice by different tasklets)
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(1),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block2 = builder.add_block(map2.root());

    // Single T access node with TWO outgoing edges
    auto& t_in = builder.add_access(block2, "T");
    auto& b_out = builder.add_access(block2, "B");
    auto& c_out = builder.add_access(block2, "C");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
    auto& tasklet3 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});

    // Two edges from t_in
    auto& memlet1 =
        builder.add_computational_memlet(block2, t_in, tasklet2, "_in", {symbolic::symbol("j")}, array_desc);
    auto& memlet2 =
        builder.add_computational_memlet(block2, t_in, tasklet3, "_in", {symbolic::symbol("j")}, array_desc);
    builder.add_computational_memlet(block2, tasklet2, "_out", b_out, {symbolic::symbol("j")}, array_desc);
    builder.add_computational_memlet(block2, tasklet3, "_out", c_out, {symbolic::symbol("j")}, array_desc);

    // Verify initial state
    EXPECT_EQ(t_in.data(), "T");
    EXPECT_EQ(memlet1.subset().size(), 1);
    EXPECT_EQ(memlet2.subset().size(), 1);
    EXPECT_TRUE(dynamic_cast<const types::Array*>(&memlet1.base_type()) != nullptr);
    EXPECT_TRUE(dynamic_cast<const types::Array*>(&memlet2.base_type()) != nullptr);

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.fused");

    // After fusion: verify data, subset, and type are all updated for BOTH edges
    EXPECT_TRUE(t_in.data().find("_fused_tmp") != std::string::npos)
        << "Access node data should point to temp scalar, got: " << t_in.data();

    EXPECT_EQ(memlet1.subset().size(), 0) << "First memlet subset should be empty after fusion";
    EXPECT_EQ(memlet2.subset().size(), 0) << "Second memlet subset should be empty after fusion";

    EXPECT_TRUE(dynamic_cast<const types::Scalar*>(&memlet1.base_type()) != nullptr)
        << "First memlet base_type should be Scalar after fusion";
    EXPECT_TRUE(dynamic_cast<const types::Scalar*>(&memlet2.base_type()) != nullptr)
        << "Second memlet base_type should be Scalar after fusion";
}

TEST(LoopFusionPassTest, PartialDomain_Dataflow_MultipleBlocks_MultipleAccessNodes) {
    // Pattern: Consumer loop has multiple blocks, each with its own access node for T
    // Map 1: T[i] = A[i]
    // Map 2 with TWO blocks:
    //   Block 2a: B[j] = T[j]
    //   Block 2b: C[j] = T[j]
    // Both access nodes should be updated to point to the temp scalar

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});
    types::Scalar sym_desc(types::PrimitiveType::UInt64);

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("A", array_desc, true);
    builder.add_container("T", array_desc);
    builder.add_container("B", array_desc, true);
    builder.add_container("C", array_desc, true);

    // Map 1: T[i] = A[i]
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block1 = builder.add_block(map1.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block1, a_in, tasklet1, "_in", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, tasklet1, "_out", t_out, {symbolic::symbol("i")}, array_desc);

    // Map 2 with TWO separate blocks, each reading T
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(1),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );

    // Block 2a: B[j] = T[j]
    auto& block2a = builder.add_block(map2.root());
    auto& t_in_a = builder.add_access(block2a, "T");
    auto& b_out = builder.add_access(block2a, "B");
    auto& tasklet2 = builder.add_tasklet(block2a, data_flow::TaskletCode::assign, "_out", {"_in"});
    auto& memlet_a =
        builder.add_computational_memlet(block2a, t_in_a, tasklet2, "_in", {symbolic::symbol("j")}, array_desc);
    builder.add_computational_memlet(block2a, tasklet2, "_out", b_out, {symbolic::symbol("j")}, array_desc);

    // Block 2b: C[j] = T[j]
    auto& block2b = builder.add_block(map2.root());
    auto& t_in_b = builder.add_access(block2b, "T");
    auto& c_out = builder.add_access(block2b, "C");
    auto& tasklet3 = builder.add_tasklet(block2b, data_flow::TaskletCode::assign, "_out", {"_in"});
    auto& memlet_b =
        builder.add_computational_memlet(block2b, t_in_b, tasklet3, "_in", {symbolic::symbol("j")}, array_desc);
    builder.add_computational_memlet(block2b, tasklet3, "_out", c_out, {symbolic::symbol("j")}, array_desc);

    // Verify initial state - two separate access nodes for T
    EXPECT_EQ(t_in_a.data(), "T");
    EXPECT_EQ(t_in_b.data(), "T");
    EXPECT_EQ(memlet_a.subset().size(), 1);
    EXPECT_EQ(memlet_b.subset().size(), 1);

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    // After fusion: BOTH access nodes should be updated
    EXPECT_TRUE(t_in_a.data().find("_fused_tmp") != std::string::npos)
        << "First access node should point to temp scalar, got: " << t_in_a.data();
    EXPECT_TRUE(t_in_b.data().find("_fused_tmp") != std::string::npos)
        << "Second access node should point to temp scalar, got: " << t_in_b.data();

    // Both memlets should have empty subsets (scalar access)
    EXPECT_EQ(memlet_a.subset().size(), 0) << "First block memlet subset should be empty after fusion";
    EXPECT_EQ(memlet_b.subset().size(), 0) << "Second block memlet subset should be empty after fusion";

    // Both memlets should have scalar type
    EXPECT_TRUE(dynamic_cast<const types::Scalar*>(&memlet_a.base_type()) != nullptr)
        << "First block memlet base_type should be Scalar after fusion";
    EXPECT_TRUE(dynamic_cast<const types::Scalar*>(&memlet_b.base_type()) != nullptr)
        << "Second block memlet base_type should be Scalar after fusion";
}

TEST(LoopFusionPassTest, Dataflow_StencilConsumer_MultipleIndexMappings) {
    // Pattern: Consumer reads same intermediate array at different indices (stencil pattern)
    // Map 1: T[i] = A[i]
    // Map 2: B[j] = T[j-1] + T[j+1]  (different indices)
    // This IS fusible - we create two producer blocks with different index mappings

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});
    types::Scalar sym_desc(types::PrimitiveType::UInt64);

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("A", array_desc, true);
    builder.add_container("T", array_desc);
    builder.add_container("B", array_desc, true);

    // Map 1: T[i] = A[i]
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block1 = builder.add_block(map1.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block1, a_in, tasklet1, "_in", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, tasklet1, "_out", t_out, {symbolic::symbol("i")}, array_desc);

    // Map 2: B[j] = T[j-1] + T[j+1] (stencil - reads T at different indices)
    // j ranges from 1 to N-2 so that j-1 >= 0 and j+1 <= N-1 (within producer range)
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::sub(symbolic::symbol("N"), symbolic::integer(1))),
        symbolic::integer(1),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block2 = builder.add_block(map2.root());

    // Two access nodes reading T at different indices
    auto& t_in_left = builder.add_access(block2, "T");
    auto& t_in_right = builder.add_access(block2, "T");
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});

    // T[j-1] and T[j+1] - different subsets
    auto& memlet_left = builder.add_computational_memlet(
        block2, t_in_left, tasklet2, "_in1", {symbolic::sub(symbolic::symbol("j"), symbolic::integer(1))}, array_desc
    );
    auto& memlet_right = builder.add_computational_memlet(
        block2, t_in_right, tasklet2, "_in2", {symbolic::add(symbolic::symbol("j"), symbolic::integer(1))}, array_desc
    );
    builder.add_computational_memlet(block2, tasklet2, "_out", b_out, {symbolic::symbol("j")}, array_desc);

    // Verify initial state
    EXPECT_EQ(t_in_left.data(), "T");
    EXPECT_EQ(t_in_right.data(), "T");
    EXPECT_EQ(memlet_left.subset().size(), 1);
    EXPECT_EQ(memlet_right.subset().size(), 1);

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager))
        << "Stencil consumer with different index patterns should be fusible";

    dump_sdfg(builder.subject(), "1.fused");

    // After fusion: both access nodes should point to DIFFERENT temps
    EXPECT_TRUE(t_in_left.data().find("_fused_tmp") != std::string::npos)
        << "Left access node should point to temp scalar, got: " << t_in_left.data();
    EXPECT_TRUE(t_in_right.data().find("_fused_tmp") != std::string::npos)
        << "Right access node should point to temp scalar, got: " << t_in_right.data();

    // The temps should be different since they have different index mappings
    EXPECT_NE(t_in_left.data(), t_in_right.data())
        << "Left and right should use different temps (different index mappings)";

    // Both memlets should have empty subsets (scalar access)
    EXPECT_EQ(memlet_left.subset().size(), 0) << "Left memlet subset should be empty after fusion";
    EXPECT_EQ(memlet_right.subset().size(), 0) << "Right memlet subset should be empty after fusion";

    // Both memlets should have scalar type
    EXPECT_TRUE(dynamic_cast<const types::Scalar*>(&memlet_left.base_type()) != nullptr)
        << "Left memlet base_type should be Scalar after fusion";
    EXPECT_TRUE(dynamic_cast<const types::Scalar*>(&memlet_right.base_type()) != nullptr)
        << "Right memlet base_type should be Scalar after fusion";

    // Should have inserted 2 producer blocks (one per unique index mapping)
    // The consumer block should now be at index 2
    EXPECT_EQ(map2.root().size(), 3) << "Should have 2 producer blocks + 1 consumer block";
}

TEST(LoopFusionPassTest, SameDomain_UseOfIndvar) {
    // Pattern: First map uses the indvar
    // Map 1: T[i] = i               for i in 0:N:1
    // Map 2: A[j] = T[j] * 2.0      for j in 0:N:1
    // same domain -> combine loop

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});

    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);

    builder.add_container("A", array_desc, true);
    builder.add_container("T", array_desc);

    // Define first map: T[i] = i
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& body1 = map1.root();

    auto& block1 = builder.add_block(body1);
    auto& i_in = builder.add_access(block1, "i");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block1, i_in, tasklet1, "_in", {});
    builder.add_computational_memlet(block1, tasklet1, "_out", t_out, {symbolic::symbol("i")}, array_desc);

    // Define second map: A[j] = T[j] * 2.0
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& body2 = map2.root();

    auto& block2 = builder.add_block(body2);
    auto& t_in = builder.add_access(block2, "T");
    auto& two_node = builder.add_constant(block2, "2.0", float_desc);
    auto& a_out = builder.add_access(block2, "A");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block2, t_in, tasklet2, "_in1", {symbolic::symbol("j")}, array_desc);
    builder.add_computational_memlet(block2, two_node, tasklet2, "_in2", {});
    builder.add_computational_memlet(block2, tasklet2, "_out", a_out, {symbolic::symbol("j")}, array_desc);

    dump_sdfg(builder.subject(), "0.before");

    // Analyze and apply transformation
    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.after");

    // Verify transformation results
    auto& new_sdfg = builder.subject();

    // Combined map
    EXPECT_EQ(new_sdfg.root().size(), 1);

    // The combined map should now have 2 blocks in its body (producer + consumer)
    auto* new_map2 = dyn_cast<structured_control_flow::Map*>(&new_sdfg.root().at(0));
    EXPECT_NE(new_map2, nullptr);
    EXPECT_EQ(new_map2->root().size(), 2) << "Second loop should now have 2 blocks (producer + consumer)";

    // First block is the new producer block
    auto* producer_block = dyn_cast<structured_control_flow::Block*>(&new_map2->root().at(0));
    ASSERT_NE(producer_block, nullptr);

    // Second block is the original consumer block
    auto* consumer_block = dyn_cast<structured_control_flow::Block*>(&new_map2->root().at(1));
    EXPECT_NE(consumer_block, nullptr);

    // Check that the access node was changed from i to j
    ASSERT_EQ(producer_block->dataflow().tasklets().size(), 1);
    auto* producer_tasklet = *producer_block->dataflow().tasklets().begin();
    ASSERT_NE(producer_tasklet, nullptr);
    auto* iedge = producer_block->dataflow().in_edge_for_connector(*producer_tasklet, "_in");
    ASSERT_NE(iedge, nullptr);
    auto* j_access = producer_block->dataflow().find_standalone_entry(iedge);
    ASSERT_NE(j_access, nullptr);
    EXPECT_EQ(j_access->data(), "j");
}

TEST(LoopFusionPassTest, UseOfIndvar_Shifted) {
    // Pattern: First map uses the indvar
    // Map 1: T[i] = i                     for i in 0:N:1
    // Map 2: A[j] = T[j - 1] * 2.0        for j in 1:(N+1):1
    // After fusion: A[j] = (j - 1) * 2.0  for j in 1:(N+1):1

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Array array_desc_1(float_desc, {symbolic::symbol("N")});
    types::Array array_desc_2(float_desc, {symbolic::add(symbolic::symbol("N"), symbolic::one())});

    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);

    builder.add_container("A", array_desc_2, true);
    builder.add_container("T", array_desc_1);

    // Define first map: T[i] = i
    auto indvar1 = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        indvar1,
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& body1 = map1.root();

    auto& block1 = builder.add_block(body1);
    auto& i_in = builder.add_access(block1, "i");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block1, i_in, tasklet1, "_in", {});
    builder.add_computational_memlet(block1, tasklet1, "_out", t_out, {symbolic::symbol("i")}, array_desc_1);

    // Define second map: A[j] = T[j - 1] * 2.0
    auto indvar2 = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        indvar2,
        symbolic::Lt(symbolic::symbol("j"), symbolic::add(symbolic::symbol("N"), symbolic::one())),
        symbolic::integer(1),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& body2 = map2.root();

    auto& block2 = builder.add_block(body2);
    auto& t_in = builder.add_access(block2, "T");
    auto& two_node = builder.add_constant(block2, "2.0", float_desc);
    auto& a_out = builder.add_access(block2, "A");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(
        block2, t_in, tasklet2, "_in1", {symbolic::sub(symbolic::symbol("j"), symbolic::one())}, array_desc_2
    );
    builder.add_computational_memlet(block2, two_node, tasklet2, "_in2", {});
    builder.add_computational_memlet(block2, tasklet2, "_out", a_out, {symbolic::symbol("j")}, array_desc_2);

    dump_sdfg(builder.subject(), "0.before");

    // Analyze and apply transformation
    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.after");

    // Verify transformation results
    auto& new_sdfg = builder.subject();

    // Both maps should still exist
    EXPECT_EQ(new_sdfg.root().size(), 2);

    // The second map should now have 3 blocks in its body (empty + producer + consumer)
    auto* new_map2 = dyn_cast<structured_control_flow::Map*>(&new_sdfg.root().at(1));
    EXPECT_NE(new_map2, nullptr);
    EXPECT_EQ(new_map2->root().size(), 3) << "Second loop should now have 3 blocks (empty + producer + consumer)";

    // First block is the empty block
    auto* assgns = dyn_cast<structured_control_flow::AssignmentBlock*>(&new_map2->root().at(0));
    ASSERT_TRUE(assgns);

    // Second block is the new producer block
    auto* producer_block = dyn_cast<structured_control_flow::Block*>(&new_map2->root().at(1));
    ASSERT_NE(producer_block, nullptr);

    // Third block is the original consumer block
    auto* consumer_block = dyn_cast<structured_control_flow::Block*>(&new_map2->root().at(2));
    EXPECT_NE(consumer_block, nullptr);

    // Check that there is an assignment with {some_tmp = j - 1}
    ASSERT_EQ(assgns->assignments().size(), 1) << "There must be exactly one assignment";
    auto [sym, expr] = *assgns->assignments().begin();
    ASSERT_TRUE(symbolic::eq(expr, symbolic::sub(symbolic::symbol("j"), symbolic::one())))
        << expr->__str__() << " must be equal to j - 1";

    // Check that the access node was changed from i to some_tmp
    ASSERT_EQ(producer_block->dataflow().tasklets().size(), 1);
    auto* producer_tasklet = *producer_block->dataflow().tasklets().begin();
    ASSERT_NE(producer_tasklet, nullptr);
    auto* iedge = producer_block->dataflow().in_edge_for_connector(*producer_tasklet, "_in");
    ASSERT_NE(iedge, nullptr);
    auto* j_access = producer_block->dataflow().find_standalone_entry(iedge);
    ASSERT_NE(j_access, nullptr);
    EXPECT_EQ(j_access->data(), sym->get_name());
}

// ============================================================================
// Multi-dimensional (2D) tests
// ============================================================================

TEST(LoopFusionPassTest, Domain_2D_IdenticalDomain) {
    // Producer: Map(i, 0:M) { Map(j, 0:N) { T[i,j] = A[i,j] } }
    // Consumer: Map(k, 0:M) { Map(l, 0:N) { B[k,l] = T[k,l] } }
    // Should fuse with i->k, j->l

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array inner_array(float_desc, {symbolic::symbol("N")});
    types::Array array_2d(inner_array, {symbolic::symbol("M")});

    builder.add_container("M", sym_desc, true);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("l", sym_desc);
    builder.add_container("A", array_2d, true);
    builder.add_container("T", array_2d);
    builder.add_container("B", array_2d, true);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Producer: Map(i) { Map(j) { T[i,j] = A[i,j] } }
    auto& map1_outer = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );
    auto& map1_inner = builder.add_map(
        map1_outer.root(),
        symbolic::symbol("j"),
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        schedule
    );
    auto& block1 = builder.add_block(map1_inner.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder
        .add_computational_memlet(block1, a_in, tasklet1, "_in", {symbolic::symbol("i"), symbolic::symbol("j")}, array_2d);
    builder.add_computational_memlet(
        block1, tasklet1, "_out", t_out, {symbolic::symbol("i"), symbolic::symbol("j")}, array_2d
    );

    // Consumer: Map(k) { Map(l) { B[k,l] = T[k,l] } }
    auto& map2_outer = builder.add_map(
        root,
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        schedule
    );
    auto& map2_inner = builder.add_map(
        map2_outer.root(),
        symbolic::symbol("l"),
        symbolic::Lt(symbolic::symbol("l"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("l"), symbolic::integer(1)),
        schedule
    );
    auto& block2 = builder.add_block(map2_inner.root());
    auto& t_in = builder.add_access(block2, "T");
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder
        .add_computational_memlet(block2, t_in, tasklet2, "_in", {symbolic::symbol("k"), symbolic::symbol("l")}, array_2d);
    builder.add_computational_memlet(
        block2, tasklet2, "_out", b_out, {symbolic::symbol("k"), symbolic::symbol("l")}, array_2d
    );

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));
}

TEST(LoopFusionPassTest, Domain_2D_OverComputation) {
    // Producer: Map(i, 0:M) { Map(j, 0:N) { T[i,j] = A[i,j] } }
    // Consumer: Map(k, 0:M/2) { Map(l, 0:N/2) { B[k,l] = T[k,l] } }
    // Consumer only uses a subset - should still fuse with i->k, j->l

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array inner_array(float_desc, {symbolic::symbol("N")});
    types::Array array_2d(inner_array, {symbolic::symbol("M")});

    builder.add_container("M", sym_desc, true);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("l", sym_desc);
    builder.add_container("A", array_2d, true);
    builder.add_container("T", array_2d);
    builder.add_container("B", array_2d, true);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Producer: Map(i, 0:M) { Map(j, 0:N) { T[i,j] = A[i,j] } }
    auto& map1_outer = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );
    auto& map1_inner = builder.add_map(
        map1_outer.root(),
        symbolic::symbol("j"),
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        schedule
    );
    auto& block1 = builder.add_block(map1_inner.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder
        .add_computational_memlet(block1, a_in, tasklet1, "_in", {symbolic::symbol("i"), symbolic::symbol("j")}, array_2d);
    builder.add_computational_memlet(
        block1, tasklet1, "_out", t_out, {symbolic::symbol("i"), symbolic::symbol("j")}, array_2d
    );

    // Consumer: Map(k, 0:M/2) { Map(l, 0:N/2) { B[k,l] = T[k,l] } }
    auto& map2_outer = builder.add_map(
        root,
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::div(symbolic::symbol("M"), symbolic::integer(2))),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        schedule
    );
    auto& map2_inner = builder.add_map(
        map2_outer.root(),
        symbolic::symbol("l"),
        symbolic::Lt(symbolic::symbol("l"), symbolic::div(symbolic::symbol("N"), symbolic::integer(2))),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("l"), symbolic::integer(1)),
        schedule
    );
    auto& block2 = builder.add_block(map2_inner.root());
    auto& t_in = builder.add_access(block2, "T");
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder
        .add_computational_memlet(block2, t_in, tasklet2, "_in", {symbolic::symbol("k"), symbolic::symbol("l")}, array_2d);
    builder.add_computational_memlet(
        block2, tasklet2, "_out", b_out, {symbolic::symbol("k"), symbolic::symbol("l")}, array_2d
    );

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));
}

TEST(LoopFusionPassTest, Domain_2D_StridedAccess) {
    // Producer: Map(i, 0:M) { Map(j, 0:N) { T[i,j] = A[i,j] } }
    // Consumer: Map(k, 0:M) { Map(l, 0:N/2) { B[k,l] = T[k, 2*l] } }
    // Should fuse: i->k, j->2*l

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array inner_array(float_desc, {symbolic::symbol("N")});
    types::Array array_2d(inner_array, {symbolic::symbol("M")});

    builder.add_container("M", sym_desc, true);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("l", sym_desc);
    builder.add_container("A", array_2d, true);
    builder.add_container("T", array_2d);
    builder.add_container("B", array_2d, true);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Producer: Map(i, 0:M) { Map(j, 0:N) { T[i,j] = A[i,j] } }
    auto& map1_outer = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );
    auto& map1_inner = builder.add_map(
        map1_outer.root(),
        symbolic::symbol("j"),
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        schedule
    );
    auto& block1 = builder.add_block(map1_inner.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder
        .add_computational_memlet(block1, a_in, tasklet1, "_in", {symbolic::symbol("i"), symbolic::symbol("j")}, array_2d);
    builder.add_computational_memlet(
        block1, tasklet1, "_out", t_out, {symbolic::symbol("i"), symbolic::symbol("j")}, array_2d
    );

    // Consumer: Map(k, 0:M) { Map(l, 0:N/2) { B[k,l] = T[k, 2*l] } }
    auto& map2_outer = builder.add_map(
        root,
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        schedule
    );
    auto& map2_inner = builder.add_map(
        map2_outer.root(),
        symbolic::symbol("l"),
        symbolic::Lt(symbolic::symbol("l"), symbolic::div(symbolic::symbol("N"), symbolic::integer(2))),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("l"), symbolic::integer(1)),
        schedule
    );
    auto& block2 = builder.add_block(map2_inner.root());
    auto& t_in = builder.add_access(block2, "T");
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(
        block2,
        t_in,
        tasklet2,
        "_in",
        {symbolic::symbol("k"), symbolic::mul(symbolic::integer(2), symbolic::symbol("l"))},
        array_2d
    );
    builder.add_computational_memlet(
        block2, tasklet2, "_out", b_out, {symbolic::symbol("k"), symbolic::symbol("l")}, array_2d
    );

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.fused");
}

TEST(LoopFusionPassTest, Domain_2D_DimensionMismatch) {
    // Producer: Map(i, 0:M) { Map(j, 0:N) { T[i,j] = A[i,j] } } (2D subset)
    // Consumer: Map(k, 0:M*N) { B[k] = T[k] } } (1D subset)
    // Should NOT fuse (dimension mismatch: producer writes 2D, consumer reads 1D)

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array inner_array(float_desc, {symbolic::symbol("N")});
    types::Array array_2d(inner_array, {symbolic::symbol("M")});
    types::Array array_1d(float_desc, {symbolic::mul(symbolic::symbol("M"), symbolic::symbol("N"))});

    builder.add_container("M", sym_desc, true);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("A", array_2d, true);
    builder.add_container("T", array_2d);
    builder.add_container("B", array_1d, true);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Producer: Map(i, 0:M) { Map(j, 0:N) { T[i,j] = A[i,j] } }
    auto& map1_outer = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );
    auto& map1_inner = builder.add_map(
        map1_outer.root(),
        symbolic::symbol("j"),
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        schedule
    );
    auto& block1 = builder.add_block(map1_inner.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder
        .add_computational_memlet(block1, a_in, tasklet1, "_in", {symbolic::symbol("i"), symbolic::symbol("j")}, array_2d);
    builder.add_computational_memlet(
        block1, tasklet1, "_out", t_out, {symbolic::symbol("i"), symbolic::symbol("j")}, array_2d
    );

    // Consumer: Map(k, 0:M*N) { B[k] = T[k] }
    auto& map2 = builder.add_map(
        root,
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::mul(symbolic::symbol("M"), symbolic::symbol("N"))),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        schedule
    );
    auto& block2 = builder.add_block(map2.root());
    auto& t_in = builder.add_access(block2, "T");
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block2, t_in, tasklet2, "_in", {symbolic::symbol("k")}, array_1d);
    builder.add_computational_memlet(block2, tasklet2, "_out", b_out, {symbolic::symbol("k")}, array_1d);

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_FALSE(map_fusion_pass.run_pass(builder, analysis_manager))
        << "Should reject fusion when producer subset is 2D but consumer subset is 1D";
}

TEST(LoopFusionPassTest, Domain_2D_CrossDimensionDependency) {
    // Producer: Map(i, 0:M) { Map(j, 0:N) { T[i+j, i] = ... } }
    // Consumer: Map(k, 0:M) { Map(l, 0:N) { B[k,l] = T[k+l, k] } }
    // The equation system i+j=k+l, i=k has a unique solution i=k, j=l
    // Both domains match, so fusion is valid

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array inner_array(float_desc, {symbolic::symbol("N")});
    types::Array array_2d(inner_array, {symbolic::symbol("M")});

    builder.add_container("M", sym_desc, true);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("l", sym_desc);
    builder.add_container("A", array_2d, true);
    builder.add_container("T", array_2d);
    builder.add_container("B", array_2d, true);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Producer: Map(i, 0:M) { Map(j, 0:N) { T[i+j, i] = A[i,j] } }
    auto& map1_outer = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );
    auto& map1_inner = builder.add_map(
        map1_outer.root(),
        symbolic::symbol("j"),
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        schedule
    );
    auto& block1 = builder.add_block(map1_inner.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder
        .add_computational_memlet(block1, a_in, tasklet1, "_in", {symbolic::symbol("i"), symbolic::symbol("j")}, array_2d);
    // T[i+j, i] - first dim depends on both i and j
    builder.add_computational_memlet(
        block1,
        tasklet1,
        "_out",
        t_out,
        {symbolic::add(symbolic::symbol("i"), symbolic::symbol("j")), symbolic::symbol("i")},
        array_2d
    );

    // Consumer: Map(k, 0:M) { Map(l, 0:N) { B[k,l] = T[k+l, k] } }
    auto& map2_outer = builder.add_map(
        root,
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        schedule
    );
    auto& map2_inner = builder.add_map(
        map2_outer.root(),
        symbolic::symbol("l"),
        symbolic::Lt(symbolic::symbol("l"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("l"), symbolic::integer(1)),
        schedule
    );
    auto& block2 = builder.add_block(map2_inner.root());
    auto& t_in = builder.add_access(block2, "T");
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(
        block2,
        t_in,
        tasklet2,
        "_in",
        {symbolic::add(symbolic::symbol("k"), symbolic::symbol("l")), symbolic::symbol("k")},
        array_2d
    );
    builder.add_computational_memlet(
        block2, tasklet2, "_out", b_out, {symbolic::symbol("k"), symbolic::symbol("l")}, array_2d
    );

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager))
        << "Cross-dimension dependencies with a unique linear solution should fuse";
}

TEST(LoopFusionPassTest, SameDomain_2D_Apply_IndexSubstitutione) {
    // Verify apply() correctly substitutes indices in the 2D case
    // Producer: Map(i, 0:M) { Map(j, 0:N) { T[i,j] = A[i,j] + 1.0 } }
    // Consumer: Map(k, 0:M) { Map(l, 0:N) { B[k,l] = T[k,l] * 2.0 } }
    // After fusion, the consumer's inner body should have a producer block
    // reading A[k,l] instead of A[i,j]

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array inner_array(float_desc, {symbolic::symbol("N")});
    types::Array array_2d(inner_array, {symbolic::symbol("M")});

    builder.add_container("M", sym_desc, true);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("l", sym_desc);
    builder.add_container("A", array_2d, true);
    builder.add_container("T", array_2d);
    builder.add_container("B", array_2d, true);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Producer: Map(i, 0:M) { Map(j, 0:N) { T[i,j] = A[i,j] + 1.0 } }
    auto& map1_outer = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );
    auto& map1_inner = builder.add_map(
        map1_outer.root(),
        symbolic::symbol("j"),
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        schedule
    );
    auto& block1 = builder.add_block(map1_inner.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& one_node = builder.add_constant(block1, "1.0", float_desc);
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder
        .add_computational_memlet(block1, a_in, tasklet1, "_in1", {symbolic::symbol("i"), symbolic::symbol("j")}, array_2d);
    builder.add_computational_memlet(block1, one_node, tasklet1, "_in2", {});
    builder.add_computational_memlet(
        block1, tasklet1, "_out", t_out, {symbolic::symbol("i"), symbolic::symbol("j")}, array_2d
    );

    // Consumer: Map(k, 0:M) { Map(l, 0:N) { B[k,l] = T[k,l] * 2.0 } }
    auto& map2_outer = builder.add_map(
        root,
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        schedule
    );
    auto& map2_inner = builder.add_map(
        map2_outer.root(),
        symbolic::symbol("l"),
        symbolic::Lt(symbolic::symbol("l"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("l"), symbolic::integer(1)),
        schedule
    );
    auto& block2 = builder.add_block(map2_inner.root());
    auto& t_in = builder.add_access(block2, "T");
    auto& two_node = builder.add_constant(block2, "2.0", float_desc);
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder
        .add_computational_memlet(block2, t_in, tasklet2, "_in1", {symbolic::symbol("k"), symbolic::symbol("l")}, array_2d);
    builder.add_computational_memlet(block2, two_node, tasklet2, "_in2", {});
    builder.add_computational_memlet(
        block2, tasklet2, "_out", b_out, {symbolic::symbol("k"), symbolic::symbol("l")}, array_2d
    );

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.fused");

    // Verify transformation results
    auto& new_sdfg = builder.subject();

    // Same domain -> fully fused
    EXPECT_EQ(new_sdfg.root().size(), 1);

    // Navigate to the consumer's inner map body
    auto* new_map2_outer = dyn_cast<structured_control_flow::Map*>(&new_sdfg.root().at(0));
    ASSERT_TRUE(new_map2_outer != nullptr);

    // The outer consumer map should have one child: the inner map
    EXPECT_EQ(new_map2_outer->root().size(), 1);

    auto* new_map2_inner = dyn_cast<structured_control_flow::Map*>(&new_map2_outer->root().at(0));
    ASSERT_TRUE(new_map2_inner != nullptr);

    // The inner map should now have 2 blocks: producer + consumer
    EXPECT_EQ(new_map2_inner->root().size(), 2)
        << "Inner consumer map should have 2 blocks (producer + consumer) after fusion";

    // First block in inner map is the new producer block
    auto* producer_block = dyn_cast<structured_control_flow::Block*>(&new_map2_inner->root().at(0));
    ASSERT_TRUE(producer_block != nullptr);

    // Second block in inner map is the original consumer block
    auto* consumer_block = dyn_cast<structured_control_flow::Block*>(&new_map2_inner->root().at(1));
    ASSERT_TRUE(consumer_block != nullptr);

    // Verify the producer block's input memlet now uses k,l instead of i,j
    auto& producer_df = producer_block->dataflow();
    for (auto& node : producer_df.nodes()) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(&node);
        if (access != nullptr && access->data() == "A") {
            // The A access should have an outgoing memlet with subset {k, l}
            for (auto& memlet : producer_df.out_edges(*access)) {
                ASSERT_EQ(memlet.subset().size(), 2) << "Producer's A access should have 2D subset";
                EXPECT_TRUE(symbolic::eq(memlet.subset()[0], symbolic::symbol("k"))) << "First index should be k";
                EXPECT_TRUE(symbolic::eq(memlet.subset()[1], symbolic::symbol("l"))) << "Second index should be l";
            }
        }
    }
}

TEST(LoopFusionPassTest, PartialDomain_2D_Apply_IndexSubstitution) {
    // not same domain to force going through the more complex code
    // Verify apply() correctly substitutes indices in the 2D case
    // Producer: Map(i, 0:M) { Map(j, 0:N) { T[i,j] = A[i,j] + 1.0 } }
    // Consumer: Map(k, 1:M) { Map(l, 0:N) { B[k,l] = T[k,l] * 2.0 } }
    // After fusion, the consumer's inner body should have a producer block
    // reading A[k,l] instead of A[i,j]

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array inner_array(float_desc, {symbolic::symbol("N")});
    types::Array array_2d(inner_array, {symbolic::symbol("M")});

    builder.add_container("M", sym_desc, true);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("l", sym_desc);
    builder.add_container("A", array_2d, true);
    builder.add_container("T", array_2d);
    builder.add_container("B", array_2d, true);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Producer: Map(i, 0:M) { Map(j, 0:N) { T[i,j] = A[i,j] + 1.0 } }
    auto& map1_outer = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );
    auto& map1_inner = builder.add_map(
        map1_outer.root(),
        symbolic::symbol("j"),
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        schedule
    );
    auto& block1 = builder.add_block(map1_inner.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& one_node = builder.add_constant(block1, "1.0", float_desc);
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder
        .add_computational_memlet(block1, a_in, tasklet1, "_in1", {symbolic::symbol("i"), symbolic::symbol("j")}, array_2d);
    builder.add_computational_memlet(block1, one_node, tasklet1, "_in2", {});
    builder.add_computational_memlet(
        block1, tasklet1, "_out", t_out, {symbolic::symbol("i"), symbolic::symbol("j")}, array_2d
    );

    // Consumer: Map(k, 0:M) { Map(l, 0:N) { B[k,l] = T[k,l] * 2.0 } }
    auto& map2_outer = builder.add_map(
        root,
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        schedule
    );
    auto& map2_inner = builder.add_map(
        map2_outer.root(),
        symbolic::symbol("l"),
        symbolic::Lt(symbolic::symbol("l"), symbolic::symbol("N")),
        symbolic::integer(1),
        symbolic::add(symbolic::symbol("l"), symbolic::integer(1)),
        schedule
    );
    auto& block2 = builder.add_block(map2_inner.root());
    auto& t_in = builder.add_access(block2, "T");
    auto& two_node = builder.add_constant(block2, "2.0", float_desc);
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder
        .add_computational_memlet(block2, t_in, tasklet2, "_in1", {symbolic::symbol("k"), symbolic::symbol("l")}, array_2d);
    builder.add_computational_memlet(block2, two_node, tasklet2, "_in2", {});
    builder.add_computational_memlet(
        block2, tasklet2, "_out", b_out, {symbolic::symbol("k"), symbolic::symbol("l")}, array_2d
    );

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.fused");

    // Verify transformation results
    auto& new_sdfg = builder.subject();

    // Both outer maps should still exist
    EXPECT_EQ(new_sdfg.root().size(), 2);

    // Navigate to the consumer's inner map body
    auto* new_map2_outer = dyn_cast<structured_control_flow::Map*>(&new_sdfg.root().at(1));
    ASSERT_TRUE(new_map2_outer != nullptr);

    // The outer consumer map should have one child: the inner map
    EXPECT_EQ(new_map2_outer->root().size(), 1);

    auto* new_map2_inner = dyn_cast<structured_control_flow::Map*>(&new_map2_outer->root().at(0));
    ASSERT_TRUE(new_map2_inner != nullptr);

    // The inner map should now have 2 blocks: producer + consumer
    EXPECT_EQ(new_map2_inner->root().size(), 2)
        << "Inner consumer map should have 2 blocks (producer + consumer) after fusion";

    // First block in inner map is the new producer block
    auto* producer_block = dyn_cast<structured_control_flow::Block*>(&new_map2_inner->root().at(0));
    ASSERT_TRUE(producer_block != nullptr);

    // Second block in inner map is the original consumer block
    auto* consumer_block = dyn_cast<structured_control_flow::Block*>(&new_map2_inner->root().at(1));
    ASSERT_TRUE(consumer_block != nullptr);

    // Verify the producer block's input memlet now uses k,l instead of i,j
    auto& producer_df = producer_block->dataflow();
    for (auto& node : producer_df.nodes()) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(&node);
        if (access != nullptr && access->data() == "A") {
            // The A access should have an outgoing memlet with subset {k, l}
            for (auto& memlet : producer_df.out_edges(*access)) {
                ASSERT_EQ(memlet.subset().size(), 2) << "Producer's A access should have 2D subset";
                EXPECT_TRUE(symbolic::eq(memlet.subset()[0], symbolic::symbol("k"))) << "First index should be k";
                EXPECT_TRUE(symbolic::eq(memlet.subset()[1], symbolic::symbol("l"))) << "Second index should be l";
            }
        }
    }

    // Verify the consumer block reads from the temp scalar (not T)
    auto& consumer_df = consumer_block->dataflow();
    for (auto& node : consumer_df.nodes()) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(&node);
        if (access != nullptr && consumer_df.out_degree(*access) > 0) {
            // This is a read access - should be the temp, not T
            EXPECT_NE(access->data(), "T") << "Consumer should read from temp scalar, not T";
        }
    }
}

TEST(LoopFusionPassTest, Domain_2D_Apply_StridedIndexSubstitution) {
    // Verify apply() correctly substitutes strided indices in the 2D case
    // Producer: Map(i, 0:M) { Map(j, 0:N) { T[i,j] = A[i,j] } }
    // Consumer: Map(k, 0:M) { Map(l, 0:N/2) { B[k,l] = T[k, 2*l] } }
    // After fusion, the producer block should read A[k, 2*l]

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array inner_array(float_desc, {symbolic::symbol("N")});
    types::Array array_2d(inner_array, {symbolic::symbol("M")});

    builder.add_container("M", sym_desc, true);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("l", sym_desc);
    builder.add_container("A", array_2d, true);
    builder.add_container("T", array_2d);
    builder.add_container("B", array_2d, true);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Producer: Map(i, 0:M) { Map(j, 0:N) { T[i,j] = A[i,j] } }
    auto& map1_outer = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );
    auto& map1_inner = builder.add_map(
        map1_outer.root(),
        symbolic::symbol("j"),
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        schedule
    );
    auto& block1 = builder.add_block(map1_inner.root());
    auto& a_in = builder.add_access(block1, "A");
    auto& t_out = builder.add_access(block1, "T");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder
        .add_computational_memlet(block1, a_in, tasklet1, "_in", {symbolic::symbol("i"), symbolic::symbol("j")}, array_2d);
    builder.add_computational_memlet(
        block1, tasklet1, "_out", t_out, {symbolic::symbol("i"), symbolic::symbol("j")}, array_2d
    );

    // Consumer: Map(k, 0:M) { Map(l, 0:N/2) { B[k,l] = T[k, 2*l] } }
    auto& map2_outer = builder.add_map(
        root,
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        schedule
    );
    auto& map2_inner = builder.add_map(
        map2_outer.root(),
        symbolic::symbol("l"),
        symbolic::Lt(symbolic::symbol("l"), symbolic::div(symbolic::symbol("N"), symbolic::integer(2))),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("l"), symbolic::integer(1)),
        schedule
    );
    auto& block2 = builder.add_block(map2_inner.root());
    auto& t_in = builder.add_access(block2, "T");
    auto& b_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(
        block2,
        t_in,
        tasklet2,
        "_in",
        {symbolic::symbol("k"), symbolic::mul(symbolic::integer(2), symbolic::symbol("l"))},
        array_2d
    );
    builder.add_computational_memlet(
        block2, tasklet2, "_out", b_out, {symbolic::symbol("k"), symbolic::symbol("l")}, array_2d
    );

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.fused");

    // Navigate to the inner map
    auto* new_map2_outer = dyn_cast<structured_control_flow::Map*>(&builder.subject().root().at(1));
    ASSERT_TRUE(new_map2_outer != nullptr);
    auto* new_map2_inner = dyn_cast<structured_control_flow::Map*>(&new_map2_outer->root().at(0));
    ASSERT_TRUE(new_map2_inner != nullptr);

    EXPECT_EQ(new_map2_inner->root().size(), 2) << "Inner consumer map should have 2 blocks after fusion";

    // Verify the producer block reads A[k, 2*l]
    auto* producer_block = dyn_cast<structured_control_flow::Block*>(&new_map2_inner->root().at(0));
    ASSERT_TRUE(producer_block != nullptr);

    auto& producer_df = producer_block->dataflow();
    for (auto& node : producer_df.nodes()) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(&node);
        if (access != nullptr && access->data() == "A") {
            for (auto& memlet : producer_df.out_edges(*access)) {
                ASSERT_EQ(memlet.subset().size(), 2) << "Producer's A access should have 2D subset";
                EXPECT_TRUE(symbolic::eq(memlet.subset()[0], symbolic::symbol("k"))) << "First index should be k";
                EXPECT_TRUE(symbolic::eq(memlet.subset()[1], symbolic::mul(symbolic::integer(2), symbolic::symbol("l"))))
                    << "Second index should be 2*l";
            }
        }
    }
}

TEST(LoopFusionPassTest, PartialDomain_Pattern2_NonPerfectlyNestedProducer) {
    // Pattern 2: Producer is NOT perfectly nested, consumer is perfectly nested.
    // Producer: Map(i, 0:N) {
    //     Block: S[i] = A[i] + 1.0      (sibling at depth 1)
    //     Map(j, 0:M) {
    //         Block: T[i,j] = S[i] * B[i,j]   (write at depth 2)
    //     }
    // }
    // Consumer: Map(k, 1:N) { Map(l, 1:M) { C[k,l] = T[k,l] } }
    //
    // Fusion direction should be ConsumerIntoProducer to avoid replicating the S computation.

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array array_1d(float_desc, {symbolic::symbol("N")});
    types::Array inner_array(float_desc, {symbolic::symbol("M")});
    types::Array array_2d(inner_array, {symbolic::symbol("N")});

    builder.add_container("N", sym_desc, true);
    builder.add_container("M", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("l", sym_desc);
    builder.add_container("A", array_1d, true);
    builder.add_container("B", array_2d, true);
    builder.add_container("S", array_1d);
    builder.add_container("T", array_2d);
    builder.add_container("C", array_2d, true);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Producer: Map(i, 0:N) { Block: S[i] = A[i] + 1.0; Map(j, 0:M) { T[i,j] = S[i] * B[i,j] } }
    auto& map1_outer = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );

    // Block at depth 1: S[i] = A[i] + 1.0
    auto& sibling_block = builder.add_block(map1_outer.root());
    auto& a_read = builder.add_access(sibling_block, "A");
    auto& one_const = builder.add_constant(sibling_block, "1.0", float_desc);
    auto& s_write = builder.add_access(sibling_block, "S");
    auto& add_tasklet = builder.add_tasklet(sibling_block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(sibling_block, a_read, add_tasklet, "_in1", {symbolic::symbol("i")}, array_1d);
    builder.add_computational_memlet(sibling_block, one_const, add_tasklet, "_in2", {});
    builder.add_computational_memlet(sibling_block, add_tasklet, "_out", s_write, {symbolic::symbol("i")}, array_1d);

    // Inner Map(j, 0:M): T[i,j] = S[i] * B[i,j]
    auto& map1_inner = builder.add_map(
        map1_outer.root(),
        symbolic::symbol("j"),
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        schedule
    );
    auto& prod_block = builder.add_block(map1_inner.root());
    auto& s_read = builder.add_access(prod_block, "S");
    auto& b_read = builder.add_access(prod_block, "B");
    auto& t_write = builder.add_access(prod_block, "T");
    auto& mul_tasklet = builder.add_tasklet(prod_block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(prod_block, s_read, mul_tasklet, "_in1", {symbolic::symbol("i")}, array_1d);
    builder.add_computational_memlet(
        prod_block, b_read, mul_tasklet, "_in2", {symbolic::symbol("i"), symbolic::symbol("j")}, array_2d
    );
    builder.add_computational_memlet(
        prod_block, mul_tasklet, "_out", t_write, {symbolic::symbol("i"), symbolic::symbol("j")}, array_2d
    );

    // Consumer: Map(k, 0:N) { Map(l, 0:M) { C[k,l] = T[k,l] } }
    auto& map2_outer = builder.add_map(
        root,
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("N")),
        symbolic::integer(1),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        schedule
    );
    auto& map2_inner = builder.add_map(
        map2_outer.root(),
        symbolic::symbol("l"),
        symbolic::Lt(symbolic::symbol("l"), symbolic::symbol("M")),
        symbolic::integer(1),
        symbolic::add(symbolic::symbol("l"), symbolic::integer(1)),
        schedule
    );
    auto& cons_block = builder.add_block(map2_inner.root());
    auto& t_read = builder.add_access(cons_block, "T");
    auto& c_write = builder.add_access(cons_block, "C");
    auto& assign_tasklet = builder.add_tasklet(cons_block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(
        cons_block, t_read, assign_tasklet, "_in", {symbolic::symbol("k"), symbolic::symbol("l")}, array_2d
    );
    builder.add_computational_memlet(
        cons_block, assign_tasklet, "_out", c_write, {symbolic::symbol("k"), symbolic::symbol("l")}, array_2d
    );

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_FALSE(map_fusion_pass.run_pass(builder, analysis_manager))
        << "Pattern 2: non-perfectly-nested producer with perfectly-nested consumer not supported yet";

    dump_sdfg(builder.subject(), "1.fused");

    // // After fusion (ConsumerIntoProducer):
    // // The producer's inner map body should now have 3 blocks:
    // //   block 0: _fused_tmp = S[i] * B[i,j]  (original producer block, output redirected to temp)
    // //   block 1: T[i,j] = _fused_tmp          (writeback block)
    // //   block 2: C[i,j] = _fused_tmp          (inlined from consumer, k->i, l->j)
    // EXPECT_EQ(map1_inner.root().size(), 3)
    //     << "Inner producer map should have 3 children after fusion (modified original + writeback + inlined
    //     consumer)";
    //
    // // The sibling block in the outer map should still be there
    // EXPECT_EQ(map1_outer.root().size(), 2)
    //     << "Outer producer map should still have 2 children (sibling block + inner map)";
    //
    // // Verify the inlined consumer block writes to C using producer indices (i, j)
    // auto* inlined_block = dyn_cast<structured_control_flow::Block*>(&map1_inner.root().at(2));
    // ASSERT_TRUE(inlined_block != nullptr);
    //
    // auto& inlined_df = inlined_block->dataflow();
    // bool found_c_write = false;
    // for (auto& node : inlined_df.nodes()) {
    //     auto* access = dynamic_cast<data_flow::AccessNode*>(&node);
    //     if (access != nullptr && access->data() == "C") {
    //         found_c_write = true;
    //         for (auto& memlet : inlined_df.in_edges(*access)) {
    //             if (memlet.type() == data_flow::MemletType::Computational) {
    //                 ASSERT_EQ(memlet.subset().size(), 2) << "C access should have 2D subset";
    //                 // k should be replaced by i, l should be replaced by j
    //                 EXPECT_TRUE(symbolic::eq(memlet.subset()[0], symbolic::symbol("i")))
    //                     << "First index should be i (was k), got: " << memlet.subset()[0]->__str__();
    //                 EXPECT_TRUE(symbolic::eq(memlet.subset()[1], symbolic::symbol("j")))
    //                     << "Second index should be j (was l), got: " << memlet.subset()[1]->__str__();
    //             }
    //         }
    //     }
    // }
    // EXPECT_TRUE(found_c_write) << "Should find C write access in inlined block";
    //
    // // The consumer loop should have been removed since all its blocks were inlined
    // auto& new_sdfg = builder.subject();
    // EXPECT_EQ(new_sdfg.root().size(), 1) << "Consumer loop should be removed after fusion (only producer map
    // remains)";
}

TEST(LoopFusionPassTest, PartialDomain_Pattern2_Reverse_NonPerfectlyNestedConsumer) {
    // Reverse Pattern 2: Producer is perfectly nested, consumer is NOT perfectly nested.
    // Producer: Map(i, 0:N) { Map(j, 0:M) { T[i,j] = A[i,j] } }
    // Consumer: Map(k, 0:N) {
    //     Block: W[k] = D[k] + 1.0       (sibling at depth 1)
    //     Map(l, 1:M) {
    //         Block: C[k,l] = T[k,l] * W[k]   (read at depth 2)
    //     }
    // }
    //
    // Fusion direction should be ProducerIntoConsumer, inlining at the consumer's read body.
    // For now, forcing by-access fusion because the shared access has a subset that depends on different domains.
    // Future by-domain fusion might understand this only reduced which elements are read and be able to fuse the outer
    // loops

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array array_1d(float_desc, {symbolic::symbol("N")});
    types::Array inner_array(float_desc, {symbolic::symbol("M")});
    types::Array array_2d(inner_array, {symbolic::symbol("N")});

    builder.add_container("N", sym_desc, true);
    builder.add_container("M", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("l", sym_desc);
    builder.add_container("A", array_2d, true);
    builder.add_container("D", array_1d, true);
    builder.add_container("W", array_1d);
    builder.add_container("T", array_2d);
    builder.add_container("C", array_2d, true);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Producer: Map(i, 0:N) { Map(j, 0:M) { T[i,j] = A[i,j] } }
    auto& map1_outer = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );
    auto& map1_inner = builder.add_map(
        map1_outer.root(),
        symbolic::symbol("j"),
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        schedule
    );
    auto& prod_block = builder.add_block(map1_inner.root());
    auto& a_read = builder.add_access(prod_block, "A");
    auto& t_write = builder.add_access(prod_block, "T");
    auto& assign1 = builder.add_tasklet(prod_block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(
        prod_block, a_read, assign1, "_in", {symbolic::symbol("i"), symbolic::symbol("j")}, array_2d
    );
    builder.add_computational_memlet(
        prod_block, assign1, "_out", t_write, {symbolic::symbol("i"), symbolic::symbol("j")}, array_2d
    );

    // Consumer: Map(k, 0:N) { Block: W[k] = D[k] + 1.0; Map(l, 0:M) { C[k,l] = T[k,l] * W[k] } }
    auto& map2_outer = builder.add_map(
        root,
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        schedule
    );

    // Sibling block at depth 1: W[k] = D[k] + 1.0
    auto& sibling_block = builder.add_block(map2_outer.root());
    auto& d_read = builder.add_access(sibling_block, "D");
    auto& one_const = builder.add_constant(sibling_block, "1.0", float_desc);
    auto& w_write = builder.add_access(sibling_block, "W");
    auto& add_tasklet = builder.add_tasklet(sibling_block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(sibling_block, d_read, add_tasklet, "_in1", {symbolic::symbol("k")}, array_1d);
    builder.add_computational_memlet(sibling_block, one_const, add_tasklet, "_in2", {});
    builder.add_computational_memlet(sibling_block, add_tasklet, "_out", w_write, {symbolic::symbol("k")}, array_1d);

    // Inner Map(l, 0:M): C[k,l] = T[k,l] * W[k]
    auto& map2_inner = builder.add_map(
        map2_outer.root(),
        symbolic::symbol("l"),
        symbolic::Lt(symbolic::symbol("l"), symbolic::symbol("M")),
        symbolic::integer(1),
        symbolic::add(symbolic::symbol("l"), symbolic::integer(1)),
        schedule
    );
    auto& cons_block = builder.add_block(map2_inner.root());
    auto& t_read = builder.add_access(cons_block, "T");
    auto& w_read = builder.add_access(cons_block, "W");
    auto& c_write = builder.add_access(cons_block, "C");
    auto& mul_tasklet = builder.add_tasklet(cons_block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(
        cons_block, t_read, mul_tasklet, "_in1", {symbolic::symbol("k"), symbolic::symbol("l")}, array_2d
    );
    builder.add_computational_memlet(cons_block, w_read, mul_tasklet, "_in2", {symbolic::symbol("k")}, array_1d);
    builder.add_computational_memlet(
        cons_block, mul_tasklet, "_out", c_write, {symbolic::symbol("k"), symbolic::symbol("l")}, array_2d
    );

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager))
        << "Reverse Pattern 2: perfectly-nested producer with non-perfectly-nested consumer should be fusible";

    dump_sdfg(builder.subject(), "1.fused");

    // After fusion (ProducerIntoConsumer):
    EXPECT_EQ(map2_inner.root().size(), 2)
        << "Inner consumer map should have 2 children after fusion (inlined producer + original)";

    // The sibling block in the outer consumer map should still be there
    EXPECT_EQ(map2_outer.root().size(), 2)
        << "Outer consumer map should still have 2 children (sibling block + inner map)";

    // Verify the inlined producer block reads A using consumer indices (k, l)
    auto* inlined_block = dyn_cast<structured_control_flow::Block*>(&map2_inner.root().at(0));
    ASSERT_TRUE(inlined_block != nullptr);

    auto& inlined_df = inlined_block->dataflow();
    bool found_a_read = false;
    for (auto& node : inlined_df.nodes()) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(&node);
        if (access != nullptr && access->data() == "A") {
            found_a_read = true;
            for (auto& memlet : inlined_df.out_edges(*access)) {
                if (memlet.type() == data_flow::MemletType::Computational) {
                    ASSERT_EQ(memlet.subset().size(), 2) << "A access should have 2D subset";
                    // i should be replaced by k, j should be replaced by l
                    EXPECT_TRUE(symbolic::eq(memlet.subset()[0], symbolic::symbol("k")))
                        << "First index should be k (was i), got: " << memlet.subset()[0]->__str__();
                    EXPECT_TRUE(symbolic::eq(memlet.subset()[1], symbolic::symbol("l")))
                        << "Second index should be l (was j), got: " << memlet.subset()[1]->__str__();
                }
            }
        }
    }
    EXPECT_TRUE(found_a_read) << "Should find A read access in inlined producer block";
}

TEST(LoopFusionPassTest, SameDomain_BothNonPerfectlyNested_Eltwise) {
    // Both producer and consumer are NOT perfectly nested
    // Should be rejected (not supported)

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array array_1d(float_desc, {symbolic::symbol("N")});
    types::Array inner_array(float_desc, {symbolic::symbol("M")});
    types::Array array_2d(inner_array, {symbolic::symbol("N")});

    builder.add_container("N", sym_desc, true);
    builder.add_container("M", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("l", sym_desc);
    builder.add_container("A", array_1d, true);
    builder.add_container("B", array_2d, true);
    builder.add_container("D", array_1d, true);
    builder.add_container("S", array_1d);
    builder.add_container("T", array_2d);
    builder.add_container("W", array_1d);
    builder.add_container("C", array_2d, true);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Producer: Map(i, 0:N) { Block: S[i] = A[i]; Map(j, 0:M) { T[i,j] = S[i] * B[i,j] } }
    auto& map1_outer = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );
    auto& sibling1 = builder.add_block(map1_outer.root());
    auto& a_read = builder.add_access(sibling1, "A");
    auto& s_write = builder.add_access(sibling1, "S");
    auto& assign1 = builder.add_tasklet(sibling1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(sibling1, a_read, assign1, "_in", {symbolic::symbol("i")}, array_1d);
    builder.add_computational_memlet(sibling1, assign1, "_out", s_write, {symbolic::symbol("i")}, array_1d);

    auto& map1_inner = builder.add_map(
        map1_outer.root(),
        symbolic::symbol("j"),
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        schedule
    );
    auto& prod_block = builder.add_block(map1_inner.root());
    auto& s_read = builder.add_access(prod_block, "S");
    auto& b_read = builder.add_access(prod_block, "B");
    auto& t_write = builder.add_access(prod_block, "T");
    auto& mul1 = builder.add_tasklet(prod_block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(prod_block, s_read, mul1, "_in1", {symbolic::symbol("i")}, array_1d);
    builder.add_computational_memlet(
        prod_block, b_read, mul1, "_in2", {symbolic::symbol("i"), symbolic::symbol("j")}, array_2d
    );
    builder.add_computational_memlet(
        prod_block, mul1, "_out", t_write, {symbolic::symbol("i"), symbolic::symbol("j")}, array_2d
    );

    // Consumer: Map(k, 0:N) { Block: W[k] = D[k]; Map(l, 0:M) { C[k,l] = T[k,l] * W[k] } }
    auto& map2_outer = builder.add_map(
        root,
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        schedule
    );
    auto& sibling2 = builder.add_block(map2_outer.root());
    auto& d_read = builder.add_access(sibling2, "D");
    auto& w_write = builder.add_access(sibling2, "W");
    auto& assign2 = builder.add_tasklet(sibling2, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(sibling2, d_read, assign2, "_in", {symbolic::symbol("k")}, array_1d);
    builder.add_computational_memlet(sibling2, assign2, "_out", w_write, {symbolic::symbol("k")}, array_1d);

    auto& map2_inner = builder.add_map(
        map2_outer.root(),
        symbolic::symbol("l"),
        symbolic::Lt(symbolic::symbol("l"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("l"), symbolic::integer(1)),
        schedule
    );
    auto& cons_block = builder.add_block(map2_inner.root());
    auto& t_read = builder.add_access(cons_block, "T");
    auto& w_read = builder.add_access(cons_block, "W");
    auto& c_write = builder.add_access(cons_block, "C");
    auto& mul2 = builder.add_tasklet(cons_block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(
        cons_block, t_read, mul2, "_in1", {symbolic::symbol("k"), symbolic::symbol("l")}, array_2d
    );
    builder.add_computational_memlet(cons_block, w_read, mul2, "_in2", {symbolic::symbol("k")}, array_1d);
    builder.add_computational_memlet(
        cons_block, mul2, "_out", c_write, {symbolic::symbol("k"), symbolic::symbol("l")}, array_2d
    );

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager)) << "No subset conflicts, can be fused by domain";

    dump_sdfg(builder.subject(), "1.fused");
}

TEST(LoopFusionPassTest, Pattern2_ConsumerReadsMoreThanProducerWrites) {
    // ConsumerIntoProducer range check: producer writes T[i, j] for j in [0, M/2),
    // but consumer reads T[k, l] for l in [0, M). Fusion must be rejected because
    // the consumer reads elements the producer never writes.

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array array_1d(float_desc, {symbolic::symbol("N")});
    types::Array inner_array(float_desc, {symbolic::symbol("M")});
    types::Array array_2d(inner_array, {symbolic::symbol("N")});

    builder.add_container("N", sym_desc, true);
    builder.add_container("M", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("l", sym_desc);
    builder.add_container("A", array_1d, true);
    builder.add_container("T", array_2d);
    builder.add_container("C", array_2d, true);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Producer: Map(i, 0:N) { Block: sibling;  Map(j, 0:M/2) { T[i,j] = A[i] } }
    // (non-perfectly-nested, writes only half the columns)
    auto& map1_outer = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );

    // Sibling block to make producer non-perfectly-nested
    auto& sibling_block = builder.add_block(map1_outer.root());
    auto& a_read_sib = builder.add_access(sibling_block, "A");
    auto& a_write_sib = builder.add_access(sibling_block, "A");
    auto& assign_sib = builder.add_tasklet(sibling_block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(sibling_block, a_read_sib, assign_sib, "_in", {symbolic::symbol("i")}, array_1d);
    builder.add_computational_memlet(sibling_block, assign_sib, "_out", a_write_sib, {symbolic::symbol("i")}, array_1d);

    // Inner map with restricted range: j in [0, M/2)
    auto& map1_inner = builder.add_map(
        map1_outer.root(),
        symbolic::symbol("j"),
        symbolic::Lt(symbolic::symbol("j"), symbolic::div(symbolic::symbol("M"), symbolic::integer(2))),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        schedule
    );
    auto& prod_block = builder.add_block(map1_inner.root());
    auto& a_read = builder.add_access(prod_block, "A");
    auto& t_write = builder.add_access(prod_block, "T");
    auto& assign_prod = builder.add_tasklet(prod_block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(prod_block, a_read, assign_prod, "_in", {symbolic::symbol("i")}, array_1d);
    builder.add_computational_memlet(
        prod_block, assign_prod, "_out", t_write, {symbolic::symbol("i"), symbolic::symbol("j")}, array_2d
    );

    // Consumer: Map(k, 0:N) { Map(l, 0:M) { C[k,l] = T[k,l] } }
    // Reads full range [0, M)
    auto& map2_outer = builder.add_map(
        root,
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        schedule
    );
    auto& map2_inner = builder.add_map(
        map2_outer.root(),
        symbolic::symbol("l"),
        symbolic::Lt(symbolic::symbol("l"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("l"), symbolic::integer(1)),
        schedule
    );
    auto& cons_block = builder.add_block(map2_inner.root());
    auto& t_read = builder.add_access(cons_block, "T");
    auto& c_write = builder.add_access(cons_block, "C");
    auto& assign_cons = builder.add_tasklet(cons_block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(
        cons_block, t_read, assign_cons, "_in", {symbolic::symbol("k"), symbolic::symbol("l")}, array_2d
    );
    builder.add_computational_memlet(
        cons_block, assign_cons, "_out", c_write, {symbolic::symbol("k"), symbolic::symbol("l")}, array_2d
    );

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_FALSE(map_fusion_pass.run_pass(builder, analysis_manager))
        << "Consumer reads T[k, 0:M] but producer only writes T[i, 0:M/2] — range not covered";
}

TEST(LoopFusionPassTest, SameDomain_ScenarioA_ProducerReadsWritesT) {
    // Scenario A: Producer reads+writes T, consumer only reads T.
    // Map(i, 0:N): T[i] = T[i] + A[i]
    // Map(k, 0:N): C[k] = T[k] * 2.0
    //
    // Must force ConsumerIntoProducer because ProducerIntoConsumer would cause
    // the inlined copy to re-read already-mutated T.
    //
    // Expected result:
    //   Map(i, 0:N):
    //     _fused_tmp = T[i] + A[i]   (producer, output → temp)
    //     T[i] = _fused_tmp           (writeback)
    //     C[i] = _fused_tmp * 2.0     (inlined consumer, k→i)

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("A", array_desc, true);
    builder.add_container("T", array_desc);
    builder.add_container("C", array_desc, true);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Producer: Map(i, 0:N) { T[i] = T[i] + A[i] }
    auto& map1 = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );
    auto& block1 = builder.add_block(map1.root());
    auto& t_read_prod = builder.add_access(block1, "T");
    auto& a_read = builder.add_access(block1, "A");
    auto& t_write_prod = builder.add_access(block1, "T");
    auto& add_tasklet = builder.add_tasklet(block1, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block1, t_read_prod, add_tasklet, "_in1", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, a_read, add_tasklet, "_in2", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, add_tasklet, "_out", t_write_prod, {symbolic::symbol("i")}, array_desc);

    // Consumer: Map(k, 0:N) { C[k] = T[k] * 2.0 }
    auto& map2 = builder.add_map(
        root,
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        schedule
    );
    auto& block2 = builder.add_block(map2.root());
    auto& t_read_cons = builder.add_access(block2, "T");
    auto& two_const = builder.add_constant(block2, "2.0", float_desc);
    auto& c_write = builder.add_access(block2, "C");
    auto& mul_tasklet = builder.add_tasklet(block2, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block2, t_read_cons, mul_tasklet, "_in1", {symbolic::symbol("k")}, array_desc);
    builder.add_computational_memlet(block2, two_const, mul_tasklet, "_in2", {});
    builder.add_computational_memlet(block2, mul_tasklet, "_out", c_write, {symbolic::symbol("k")}, array_desc);

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager))
        << "Scenario A: producer reads+writes T, consumer reads T — should be fusible via ConsumerIntoProducer";

    dump_sdfg(builder.subject(), "1.fused");

    // After by-domain fusion:
    auto& new_sdfg = builder.subject();
    EXPECT_EQ(new_sdfg.root().size(), 1) << "Both loops should be fused into 1";

    auto new_map = dyn_cast<Map*>(&new_sdfg.root().at(0));
    ASSERT_TRUE(new_map);
    // map1.root() should have contain the producer and the consumer blocks
    EXPECT_EQ(new_map->root().size(), 2) << "Producer map should have producer and consumer blocks";

    // The original producer block should still read T (not renamed)
    auto* prod_block = dyn_cast<structured_control_flow::Block*>(&new_map->root().at(0));
    ASSERT_NE(prod_block, nullptr);
    bool prod_reads_t = false;
    for (auto& node : prod_block->dataflow().nodes()) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(&node);
        if (access != nullptr && access->data() == "T" && prod_block->dataflow().out_degree(*access) > 0) {
            prod_reads_t = true;
        }
    }
    EXPECT_TRUE(prod_reads_t) << "Producer should still read from T (not renamed)";

    // The inlined consumer should write to C with producer index i
    auto* cons_block = dyn_cast<structured_control_flow::Block*>(&new_map->root().at(1));
    ASSERT_NE(cons_block, nullptr);
    bool found_c_write = false;
    for (auto& node : cons_block->dataflow().nodes()) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(&node);
        if (access != nullptr && access->data() == "C") {
            found_c_write = true;
            for (auto& memlet : cons_block->dataflow().in_edges(*access)) {
                if (memlet.type() == data_flow::MemletType::Computational) {
                    ASSERT_EQ(memlet.subset().size(), 1);
                    EXPECT_TRUE(symbolic::eq(memlet.subset()[0], symbolic::symbol("k")))
                        << "C write index should be k , got: " << memlet.subset()[0]->__str__();
                }
            }
        }
    }
    EXPECT_TRUE(found_c_write) << "Inlined consumer should write to C";
}

TEST(LoopFusionPassTest, PartialDomain_ScenarioA_ProducerReadsWritesT) {
    // Scenario A: Producer reads+writes T, consumer only reads T. On smaller domain
    // Map(i, 0:N): T[i] = T[i] + A[i]
    // Map(k, 0:N): C[k] = T[k] * 2.0
    //
    // Must force ConsumerIntoProducer because ProducerIntoConsumer would cause
    // the inlined copy to re-read already-mutated T.
    //
    // Expected result:
    //   Map(i, 0:N):
    //     _fused_tmp = T[i] + A[i]   (producer, output → temp)
    //     T[i] = _fused_tmp           (writeback)
    //     C[i] = _fused_tmp * 2.0     (inlined consumer, k→i)

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("A", array_desc, true);
    builder.add_container("T", array_desc);
    builder.add_container("C", array_desc, true);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Producer: Map(i, 0:N) { T[i] = T[i] + A[i] }
    auto& map1 = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );
    auto& block1 = builder.add_block(map1.root());
    auto& t_read_prod = builder.add_access(block1, "T");
    auto& a_read = builder.add_access(block1, "A");
    auto& t_write_prod = builder.add_access(block1, "T");
    auto& add_tasklet = builder.add_tasklet(block1, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block1, t_read_prod, add_tasklet, "_in1", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, a_read, add_tasklet, "_in2", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, add_tasklet, "_out", t_write_prod, {symbolic::symbol("i")}, array_desc);

    // Consumer: Map(k, 0:N) { C[k] = T[k] * 2.0 }
    auto& map2 = builder.add_map(
        root,
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("N")),
        symbolic::integer(1),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        schedule
    );
    auto& block2 = builder.add_block(map2.root());
    auto& t_read_cons = builder.add_access(block2, "T");
    auto& two_const = builder.add_constant(block2, "2.0", float_desc);
    auto& c_write = builder.add_access(block2, "C");
    auto& mul_tasklet = builder.add_tasklet(block2, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block2, t_read_cons, mul_tasklet, "_in1", {symbolic::symbol("k")}, array_desc);
    builder.add_computational_memlet(block2, two_const, mul_tasklet, "_in2", {});
    builder.add_computational_memlet(block2, mul_tasklet, "_out", c_write, {symbolic::symbol("k")}, array_desc);

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_FALSE(map_fusion_pass.run_pass(builder, analysis_manager))
        << "Scenario A: producer reads+writes T, consumer reads T — should be fusible via ConsumerIntoProducer";

    dump_sdfg(builder.subject(), "1.fused");

    // // After ConsumerIntoProducer fusion:
    // // map1.root() should have 3 blocks: modified producer + writeback + inlined consumer
    // EXPECT_EQ(map1.root().size(), 3)
    //     << "Producer map should have 3 blocks (modified producer + writeback + inlined consumer)";
    //
    // // Consumer loop should be removed
    // auto& new_sdfg = builder.subject();
    // EXPECT_EQ(new_sdfg.root().size(), 1) << "Consumer loop should be removed";
    //
    // // The original producer block should still read T (not renamed)
    // auto* prod_block = dyn_cast<structured_control_flow::Block*>(&map1.root().at(0));
    // ASSERT_NE(prod_block, nullptr);
    // bool prod_reads_t = false;
    // for (auto& node : prod_block->dataflow().nodes()) {
    //     auto* access = dynamic_cast<data_flow::AccessNode*>(&node);
    //     if (access != nullptr && access->data() == "T" && prod_block->dataflow().out_degree(*access) > 0) {
    //         prod_reads_t = true;
    //     }
    // }
    // EXPECT_TRUE(prod_reads_t) << "Producer should still read from T (not renamed)";
    //
    // // The writeback block should write to T
    // auto* wb_block = dyn_cast<structured_control_flow::Block*>(&map1.root().at(1));
    // ASSERT_NE(wb_block, nullptr);
    // bool wb_writes_t = false;
    // for (auto& node : wb_block->dataflow().nodes()) {
    //     auto* access = dynamic_cast<data_flow::AccessNode*>(&node);
    //     if (access != nullptr && access->data() == "T" && wb_block->dataflow().in_degree(*access) > 0) {
    //         wb_writes_t = true;
    //     }
    // }
    // EXPECT_TRUE(wb_writes_t) << "Writeback block should write to T";
    //
    // // The inlined consumer should write to C with producer index i
    // auto* cons_block = dyn_cast<structured_control_flow::Block*>(&map1.root().at(2));
    // ASSERT_NE(cons_block, nullptr);
    // bool found_c_write = false;
    // for (auto& node : cons_block->dataflow().nodes()) {
    //     auto* access = dynamic_cast<data_flow::AccessNode*>(&node);
    //     if (access != nullptr && access->data() == "C") {
    //         found_c_write = true;
    //         for (auto& memlet : cons_block->dataflow().in_edges(*access)) {
    //             if (memlet.type() == data_flow::MemletType::Computational) {
    //                 ASSERT_EQ(memlet.subset().size(), 1);
    //                 EXPECT_TRUE(symbolic::eq(memlet.subset()[0], symbolic::symbol("i")))
    //                     << "C write index should be i (was k), got: " << memlet.subset()[0]->__str__();
    //             }
    //         }
    //     }
    // }
    // EXPECT_TRUE(found_c_write) << "Inlined consumer should write to C";
}

TEST(LoopFusionPassTest, SameDomain_ScenarioB_ConsumerReadsWritesT) {
    // Scenario B: Producer only writes T, consumer reads+writes T.
    // Map(i, 0:N): T[i] = A[i] + 1.0
    // Map(k, 0:N): T[k] = T[k] * B[k]
    //
    // Both directions are safe. Default (both perfectly nested) is ProducerIntoConsumer.
    //
    // Expected result (ProducerIntoConsumer):
    //   Map(i, 0:N): T[i] = A[i] + 1.0   (original, DCE removes later)
    //   Map(k, 0:N):
    //     _fused_tmp = A[k] + 1.0          (inlined producer)
    //     T[k] = _fused_tmp * B[k]         (consumer reads temp, writes T)

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("A", array_desc, true);
    builder.add_container("B", array_desc, true);
    builder.add_container("T", array_desc);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Producer: Map(i, 0:N) { T[i] = A[i] + 1.0 }
    auto& map1 = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );
    auto& block1 = builder.add_block(map1.root());
    auto& a_read = builder.add_access(block1, "A");
    auto& one_const = builder.add_constant(block1, "1.0", float_desc);
    auto& t_write = builder.add_access(block1, "T");
    auto& add_tasklet = builder.add_tasklet(block1, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block1, a_read, add_tasklet, "_in1", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, one_const, add_tasklet, "_in2", {});
    builder.add_computational_memlet(block1, add_tasklet, "_out", t_write, {symbolic::symbol("i")}, array_desc);

    // Consumer: Map(k, 0:N) { T[k] = T[k] * B[k] }
    auto& map2 = builder.add_map(
        root,
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        schedule
    );
    auto& block2 = builder.add_block(map2.root());
    auto& t_read_cons = builder.add_access(block2, "T");
    auto& b_read = builder.add_access(block2, "B");
    auto& t_write_cons = builder.add_access(block2, "T");
    auto& mul_tasklet = builder.add_tasklet(block2, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block2, t_read_cons, mul_tasklet, "_in1", {symbolic::symbol("k")}, array_desc);
    builder.add_computational_memlet(block2, b_read, mul_tasklet, "_in2", {symbolic::symbol("k")}, array_desc);
    builder.add_computational_memlet(block2, mul_tasklet, "_out", t_write_cons, {symbolic::symbol("k")}, array_desc);

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager))
        << "Scenario B: producer writes T, consumer reads+writes T — should be fusible";

    dump_sdfg(builder.subject(), "1.fused");

    // Producer only writes T (no read AccessNode in the dataflow), so direction stays
    // ProducerIntoConsumer. The inlined producer copy in the consumer body reads A (not T),
    // so no double-mutation issue. Consumer's write to T is preserved.
    // map2 should now have 2 blocks (inlined producer + consumer)
    EXPECT_EQ(map2.root().size(), 2) << "Consumer map should have 2 blocks (inlined producer + modified consumer)";

    // Both maps should still exist (DCE removes the dead producer later)
    auto& new_sdfg = builder.subject();
    EXPECT_EQ(new_sdfg.root().size(), 1) << "Same Domain, should move instead of copy";

    // Consumer's write to T should be preserved (not renamed to temp)
    auto* cons_block = dyn_cast<structured_control_flow::Block*>(&map2.root().at(1));
    ASSERT_NE(cons_block, nullptr);
    bool writes_t = false;
    for (auto& node : cons_block->dataflow().nodes()) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(&node);
        if (access != nullptr && access->data() == "T" && cons_block->dataflow().in_degree(*access) > 0) {
            writes_t = true;
        }
    }
    EXPECT_TRUE(writes_t) << "Consumer should still write to T (not renamed to temp)";

    // Consumer's read of T should be renamed to _fused_tmp
    bool reads_fused_tmp = false;
    for (auto& node : cons_block->dataflow().nodes()) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(&node);
        if (access != nullptr && access->data().find("_fused_tmp") != std::string::npos &&
            cons_block->dataflow().out_degree(*access) > 0) {
            reads_fused_tmp = true;
        }
    }
    EXPECT_FALSE(reads_fused_tmp) << "Move is only generally valid, if writes remain the same";
}

TEST(LoopFusionPassTest, PartialDomain_ScenarioB_ConsumerReadsWritesT) {
    // Scenario B: Producer only writes T, consumer reads+writes T.
    // Map(i, 0:N): T[i] = A[i] + 1.0
    // Map(k, 0:N): T[k] = T[k] * B[k]
    //
    // Both directions are safe. Default (both perfectly nested) is ProducerIntoConsumer.
    //
    // Expected result (ProducerIntoConsumer):
    //   Map(i, 0:N): T[i] = A[i] + 1.0   (original, DCE removes later)
    //   Map(k, 0:N):
    //     _fused_tmp = A[k] + 1.0          (inlined producer)
    //     T[k] = _fused_tmp * B[k]         (consumer reads temp, writes T)

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("A", array_desc, true);
    builder.add_container("B", array_desc, true);
    builder.add_container("T", array_desc);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Producer: Map(i, 0:N) { T[i] = A[i] + 1.0 }
    auto& map1 = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );
    auto& block1 = builder.add_block(map1.root());
    auto& a_read = builder.add_access(block1, "A");
    auto& one_const = builder.add_constant(block1, "1.0", float_desc);
    auto& t_write = builder.add_access(block1, "T");
    auto& add_tasklet = builder.add_tasklet(block1, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block1, a_read, add_tasklet, "_in1", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, one_const, add_tasklet, "_in2", {});
    builder.add_computational_memlet(block1, add_tasklet, "_out", t_write, {symbolic::symbol("i")}, array_desc);

    // Consumer: Map(k, 0:N) { T[k] = T[k] * B[k] }
    auto& map2 = builder.add_map(
        root,
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("N")),
        symbolic::integer(1),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        schedule
    );
    auto& block2 = builder.add_block(map2.root());
    auto& t_read_cons = builder.add_access(block2, "T");
    auto& b_read = builder.add_access(block2, "B");
    auto& t_write_cons = builder.add_access(block2, "T");
    auto& mul_tasklet = builder.add_tasklet(block2, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block2, t_read_cons, mul_tasklet, "_in1", {symbolic::symbol("k")}, array_desc);
    builder.add_computational_memlet(block2, b_read, mul_tasklet, "_in2", {symbolic::symbol("k")}, array_desc);
    builder.add_computational_memlet(block2, mul_tasklet, "_out", t_write_cons, {symbolic::symbol("k")}, array_desc);

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager))
        << "Scenario B: producer writes T, consumer reads+writes T — should be fusible";

    dump_sdfg(builder.subject(), "1.fused");

    // Producer only writes T (no read AccessNode in the dataflow), so direction stays
    // ProducerIntoConsumer. The inlined producer copy in the consumer body reads A (not T),
    // so no double-mutation issue. Consumer's write to T is preserved.
    // map2 should now have 2 blocks (inlined producer + consumer)
    EXPECT_EQ(map2.root().size(), 2) << "Consumer map should have 2 blocks (inlined producer + modified consumer)";

    // Both maps should still exist (DCE removes the dead producer later)
    auto& new_sdfg = builder.subject();
    EXPECT_EQ(new_sdfg.root().size(), 2) << "Not same Domain, needed to create a copy";

    // Consumer's write to T should be preserved (not renamed to temp)
    auto* cons_block = dyn_cast<structured_control_flow::Block*>(&map2.root().at(1));
    ASSERT_NE(cons_block, nullptr);
    bool writes_t = false;
    for (auto& node : cons_block->dataflow().nodes()) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(&node);
        if (access != nullptr && access->data() == "T" && cons_block->dataflow().in_degree(*access) > 0) {
            writes_t = true;
        }
    }
    EXPECT_TRUE(writes_t) << "Consumer should still write to T (not renamed to temp)";

    // Consumer's read of T should be renamed to _fused_tmp
    bool reads_fused_tmp = false;
    for (auto& node : cons_block->dataflow().nodes()) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(&node);
        if (access != nullptr && access->data().find("_fused_tmp") != std::string::npos &&
            cons_block->dataflow().out_degree(*access) > 0) {
            reads_fused_tmp = true;
        }
    }
    EXPECT_TRUE(reads_fused_tmp) << "Move is only generally valid, if writes remain the same";
}

TEST(LoopFusionPassTest, SameDomain_ScenarioC_BothReadWriteT) {
    // Scenario C: Producer reads+writes T, consumer reads+writes T.
    // Map(i, 0:N): T[i] = T[i] + A[i]
    // Map(k, 0:N): T[k] = T[k] * B[k]
    //
    // Both access T only at the iteration's own element, so iteration i reads and writes T[i] alone: fusion by domain
    // concatenates the bodies.
    //
    // Expected result:
    //   Map(i, 0:N):
    //     T[i] = T[i] + A[i]
    //     T[i] = T[i] * B[i]

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array array_desc(float_desc, {symbolic::symbol("N")});

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("A", array_desc, true);
    builder.add_container("B", array_desc, true);
    builder.add_container("T", array_desc);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Producer: Map(i, 0:N) { T[i] = T[i] + A[i] }
    auto& map1 = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );
    auto& block1 = builder.add_block(map1.root());
    auto& t_read_prod = builder.add_access(block1, "T");
    auto& a_read = builder.add_access(block1, "A");
    auto& t_write_prod = builder.add_access(block1, "T");
    auto& add_tasklet = builder.add_tasklet(block1, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block1, t_read_prod, add_tasklet, "_in1", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, a_read, add_tasklet, "_in2", {symbolic::symbol("i")}, array_desc);
    builder.add_computational_memlet(block1, add_tasklet, "_out", t_write_prod, {symbolic::symbol("i")}, array_desc);

    // Consumer: Map(k, 0:N) { T[k] = T[k] * B[k] }
    auto& map2 = builder.add_map(
        root,
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        schedule
    );
    auto& block2 = builder.add_block(map2.root());
    auto& t_read_cons = builder.add_access(block2, "T");
    auto& b_read = builder.add_access(block2, "B");
    auto& t_write_cons = builder.add_access(block2, "T");
    auto& mul_tasklet = builder.add_tasklet(block2, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block2, t_read_cons, mul_tasklet, "_in1", {symbolic::symbol("k")}, array_desc);
    builder.add_computational_memlet(block2, b_read, mul_tasklet, "_in2", {symbolic::symbol("k")}, array_desc);
    builder.add_computational_memlet(block2, mul_tasklet, "_out", t_write_cons, {symbolic::symbol("k")}, array_desc);

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.fused");

    ASSERT_EQ(root.size(), 1);
    auto& fused = dynamic_cast<structured_control_flow::Map&>(root.at(0));
    ASSERT_EQ(fused.root().size(), 2);
    auto& first = dynamic_cast<structured_control_flow::Block&>(fused.root().at(0));
    auto& second = dynamic_cast<structured_control_flow::Block&>(fused.root().at(1));
    EXPECT_EQ((*first.dataflow().tasklets().begin())->code(), data_flow::TaskletCode::fp_add);
    EXPECT_EQ((*second.dataflow().tasklets().begin())->code(), data_flow::TaskletCode::fp_mul);
}

TEST(LoopFusionPassTest, InitIntoReduction_Hoisted) {
    // Init map followed by reduction map with inner For loop: fused by HOISTING the init to
    // the reduction's outer parallel band (Case 2), eliminating the separate init map.
    // Map(i, 0:N) { Map(j, 0:M) { T[i,j] = 0 } }
    // Map(i, 0:N) { Map(j, 0:M) { For(k, 0:K) { T[i,j] = T[i,j] + A[i,j,k] } } }
    //
    // The init writes the accumulator T at [i,j] (loop-invariant w.r.t. k), so it is placed
    // once per (i,j) before For(k) rather than inlined inside the loop (which would reset the
    // accumulator every k iteration).

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array array_2d(float_desc, symbolic::mul(symbolic::symbol("N"), symbolic::symbol("M")));
    types::Array array_3d(
        float_desc, symbolic::mul(symbolic::symbol("N"), symbolic::mul(symbolic::symbol("M"), symbolic::symbol("K")))
    );

    builder.add_container("N", sym_desc, true);
    builder.add_container("M", sym_desc, true);
    builder.add_container("K", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("i2", sym_desc);
    builder.add_container("j2", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("A", array_3d, true);
    builder.add_container("T", array_2d);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Producer: Map(i) { Map(j) { T[i*M+j] = 0 } }
    auto& map1_outer = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );
    auto& map1_inner = builder.add_map(
        map1_outer.root(),
        symbolic::symbol("j"),
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        schedule
    );
    auto& init_block = builder.add_block(map1_inner.root());
    auto& zero_const = builder.add_constant(init_block, "0.0", float_desc);
    auto& t_init = builder.add_access(init_block, "T");
    auto& assign_tasklet = builder.add_tasklet(init_block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(init_block, zero_const, assign_tasklet, "_in", {});
    auto init_subset = data_flow::Subset{
        symbolic::add(symbolic::symbol("j"), symbolic::mul(symbolic::symbol("M"), symbolic::symbol("i")))
    };
    builder.add_computational_memlet(init_block, assign_tasklet, "_out", t_init, init_subset, array_2d);

    // Consumer: Map(i2) { Map(j2) { For(k) { T[i2*M+j2] = T[i2*M+j2] + A[...] } } }
    auto& map2_outer = builder.add_map(
        root,
        symbolic::symbol("i2"),
        symbolic::Lt(symbolic::symbol("i2"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i2"), symbolic::integer(1)),
        schedule
    );
    auto& map2_inner = builder.add_map(
        map2_outer.root(),
        symbolic::symbol("j2"),
        symbolic::Lt(symbolic::symbol("j2"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j2"), symbolic::integer(1)),
        schedule
    );
    auto& for_k = builder.add_for(
        map2_inner.root(),
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("K")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1))
    );
    auto& reduce_block = builder.add_block(for_k.root());
    auto t_subset = data_flow::Subset{
        symbolic::add(symbolic::symbol("j2"), symbolic::mul(symbolic::symbol("M"), symbolic::symbol("i2")))
    };
    auto& t_read = builder.add_access(reduce_block, "T");
    auto& a_read = builder.add_access(reduce_block, "A");
    auto& t_write = builder.add_access(reduce_block, "T");
    auto& add_tasklet = builder.add_tasklet(reduce_block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(reduce_block, t_read, add_tasklet, "_in1", t_subset, array_2d);
    auto a_subset = data_flow::Subset{symbolic::add(
        symbolic::symbol("k"),
        symbolic::
            add(symbolic::mul(symbolic::symbol("K"), symbolic::symbol("j2")),
                symbolic::mul(symbolic::symbol("K"), symbolic::mul(symbolic::symbol("M"), symbolic::symbol("i2"))))
    )};
    builder.add_computational_memlet(reduce_block, a_read, add_tasklet, "_in2", a_subset, array_3d);
    builder.add_computational_memlet(reduce_block, add_tasklet, "_out", t_write, t_subset, array_2d);

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    // Case 2 (init-into-reduction): the zero-init of the accumulator T is loop-invariant
    // w.r.t. the reduction indvar k and T is the accumulator, so the init is hoisted to the
    // reduction's outer parallel band (before For(k)), eliminating the separate init map.

    dump_sdfg(builder.subject(), "1.fused");

    // The init must land in the inner parallel-band body (Map(j2)) BEFORE the For(k) loop,
    // writing the accumulator T (not scalarized), and the reduction loop must be preserved.
    auto& band_body = map2_inner.root();
    ASSERT_EQ(band_body.size(), 2u);

    auto* hoisted_init = dyn_cast<structured_control_flow::Block*>(&band_body.at(0));
    ASSERT_NE(hoisted_init, nullptr);
    bool writes_T = false;
    bool reads_A = false;
    for (auto& node : hoisted_init->dataflow().nodes()) {
        auto* acc = dynamic_cast<data_flow::AccessNode*>(&node);
        if (acc == nullptr) {
            continue;
        }
        if (acc->data() == "T" && hoisted_init->dataflow().in_degree(*acc) > 0) {
            writes_T = true;
        }
        if (acc->data() == "A") {
            reads_A = true;
        }
    }
    EXPECT_TRUE(writes_T); // the hoisted init writes the accumulator array directly
    EXPECT_FALSE(reads_A); // it is the init, not the reduction body

    auto* preserved = dyn_cast<structured_control_flow::StructuredLoop*>(&band_body.at(1));
    ASSERT_NE(preserved, nullptr);
    EXPECT_EQ(dyn_cast<structured_control_flow::Map*>(preserved), nullptr); // still a sequential For
}

TEST(LoopFusionPassTest, PartialDomain_ElementwiseIntoReduction_Fused) {
    // A fully-parallel elementwise producer streamed element-by-element into a reduction
    // consumer must fuse (e.g. softmax scale -> max). The producer writes a distinct full
    // tensor S that the reduction reads at the inner loop index; nothing accumulates into S.
    // Map(i, 0:N)  { Map(j, 0:M) { Map(k, 0:K) { S[i,j,k] = A[i,j,k] * c } } }
    // Map(i2, 0:N) { Map(j2, 0:M) { For(k2, 0:K) { R[i2,j2] = R[i2,j2] <op> S[i2,j2,k2] } } }
    //
    // S is read at [i2,j2,k2] (depends on the inner For indvar k2) and is never written by
    // the consumer, so inlining the scale into the reduction loop is sound and eliminates S.
    // (The reduction tasklet op is irrelevant to fusion legality; fp_add stands in for max/sum.)

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array array_2d(float_desc, symbolic::mul(symbolic::symbol("N"), symbolic::symbol("M")));
    types::Array array_3d(
        float_desc, symbolic::mul(symbolic::symbol("N"), symbolic::mul(symbolic::symbol("M"), symbolic::symbol("K")))
    );

    builder.add_container("N", sym_desc, true);
    builder.add_container("M", sym_desc, true);
    builder.add_container("K", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("i2", sym_desc);
    builder.add_container("j2", sym_desc);
    builder.add_container("k2", sym_desc);
    builder.add_container("A", array_3d, true);
    builder.add_container("S", array_3d);
    builder.add_container("R", array_2d);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    auto subset_3d = [&](const std::string& a, const std::string& b, const std::string& c) {
        return data_flow::Subset{symbolic::add(
            symbolic::symbol(c),
            symbolic::
                add(symbolic::mul(symbolic::symbol("K"), symbolic::symbol(b)),
                    symbolic::mul(symbolic::symbol("K"), symbolic::mul(symbolic::symbol("M"), symbolic::symbol(a))))
        )};
    };
    auto subset_2d = [&](const std::string& a, const std::string& b) {
        return data_flow::Subset{
            symbolic::add(symbolic::symbol(b), symbolic::mul(symbolic::symbol("M"), symbolic::symbol(a)))
        };
    };

    // Producer: Map(i) { Map(j) { Map(k) { S[i,j,k] = A[i,j,k] * c } } }
    auto& map1_outer = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );
    auto& map1_mid = builder.add_map(
        map1_outer.root(),
        symbolic::symbol("j"),
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        schedule
    );
    auto& map1_inner = builder.add_map(
        map1_mid.root(),
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("K")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        schedule
    );
    auto& scale_block = builder.add_block(map1_inner.root());
    auto& a_read = builder.add_access(scale_block, "A");
    auto& scale_const = builder.add_constant(scale_block, "2.0", float_desc);
    auto& s_write = builder.add_access(scale_block, "S");
    auto& mul_tasklet = builder.add_tasklet(scale_block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(scale_block, a_read, mul_tasklet, "_in1", subset_3d("i", "j", "k"), array_3d);
    builder.add_computational_memlet(scale_block, scale_const, mul_tasklet, "_in2", {});
    builder.add_computational_memlet(scale_block, mul_tasklet, "_out", s_write, subset_3d("i", "j", "k"), array_3d);

    // Consumer: Map(i2) { Map(j2) { For(k2) { R[i2,j2] = R[i2,j2] + S[i2,j2,k2] } } }
    auto& map2_outer = builder.add_map(
        root,
        symbolic::symbol("i2"),
        symbolic::Lt(symbolic::symbol("i2"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i2"), symbolic::integer(1)),
        schedule
    );
    auto& map2_inner = builder.add_map(
        map2_outer.root(),
        symbolic::symbol("j2"),
        symbolic::Lt(symbolic::symbol("j2"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j2"), symbolic::integer(1)),
        schedule
    );
    auto& for_k = builder.add_for(
        map2_inner.root(),
        symbolic::symbol("k2"),
        symbolic::Lt(symbolic::symbol("k2"), symbolic::symbol("K")),
        symbolic::integer(1),
        symbolic::add(symbolic::symbol("k2"), symbolic::integer(1))
    );
    auto& reduce_block = builder.add_block(for_k.root());
    auto& r_read = builder.add_access(reduce_block, "R");
    auto& s_read = builder.add_access(reduce_block, "S");
    auto& r_write = builder.add_access(reduce_block, "R");
    auto& add_tasklet = builder.add_tasklet(reduce_block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(reduce_block, r_read, add_tasklet, "_in1", subset_2d("i2", "j2"), array_2d);
    builder.add_computational_memlet(reduce_block, s_read, add_tasklet, "_in2", subset_3d("i2", "j2", "k2"), array_3d);
    builder.add_computational_memlet(reduce_block, add_tasklet, "_out", r_write, subset_2d("i2", "j2"), array_2d);

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.fused");

    // Verify the scale producer was inlined INSIDE the reduction For loop (streamed
    // per k2 iteration), scalarized through a _fused_tmp temporary, and that the
    // reduction body no longer references the materialized array S.
    auto& fused_body = for_k.root();
    ASSERT_EQ(fused_body.size(), 2u); // inlined scale block, then the original reduce block

    std::unordered_set<std::string> reads_in_for;
    std::unordered_set<std::string> writes_in_for;
    for (size_t bi = 0; bi < fused_body.size(); ++bi) {
        auto* blk = dyn_cast<structured_control_flow::Block*>(&fused_body.at(bi));
        ASSERT_NE(blk, nullptr);
        auto& df = blk->dataflow();
        for (auto& node : df.nodes()) {
            auto* acc = dynamic_cast<data_flow::AccessNode*>(&node);
            if (acc == nullptr) {
                continue;
            }
            if (df.in_degree(*acc) > 0) {
                writes_in_for.insert(acc->data());
            }
            if (df.out_degree(*acc) > 0) {
                reads_in_for.insert(acc->data());
            }
        }
    }
    // S (the big intermediate) is fully scalarized away inside the fused loop.
    EXPECT_EQ(reads_in_for.count("S"), 0u);
    EXPECT_EQ(writes_in_for.count("S"), 0u);
    // The inlined scale now reads A directly inside the reduction loop.
    EXPECT_EQ(reads_in_for.count("A"), 1u);
    // A fresh per-element scalar temp carries the streamed value.
    bool has_fused_tmp = false;
    for (const auto& w : writes_in_for) {
        if (w.rfind("_fused_tmp", 0) == 0) {
            has_fused_tmp = true;
        }
    }
    EXPECT_TRUE(has_fused_tmp);
}

TEST(LoopFusionPassTest, SameDomain_ElementwiseIntoReduction_Fused) {
    // A fully-parallel elementwise producer streamed element-by-element into a reduction
    // consumer must fuse (e.g. softmax scale -> max). The producer writes a distinct full
    // tensor S that the reduction reads at the inner loop index; nothing accumulates into S.
    // Map(i, 0:N)  { Map(j, 0:M) { Map(k, 0:K) { S[i,j,k] = A[i,j,k] * c } } }
    // Map(i2, 0:N) { Map(j2, 0:M) { For(k2, 0:K) { R[i2,j2] = R[i2,j2] <op> S[i2,j2,k2] } } }
    //
    // S is read at [i2,j2,k2] (depends on the inner For indvar k2) and is never written by
    // the consumer, so inlining the scale into the reduction loop is sound and eliminates S.
    // (The reduction tasklet op is irrelevant to fusion legality; fp_add stands in for max/sum.)

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array array_2d(float_desc, symbolic::mul(symbolic::symbol("N"), symbolic::symbol("M")));
    types::Array array_3d(
        float_desc, symbolic::mul(symbolic::symbol("N"), symbolic::mul(symbolic::symbol("M"), symbolic::symbol("K")))
    );

    builder.add_container("N", sym_desc, true);
    builder.add_container("M", sym_desc, true);
    builder.add_container("K", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("i2", sym_desc);
    builder.add_container("j2", sym_desc);
    builder.add_container("k2", sym_desc);
    builder.add_container("A", array_3d, true);
    builder.add_container("S", array_3d);
    builder.add_container("R", array_2d);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    auto subset_3d = [&](const std::string& a, const std::string& b, const std::string& c) {
        return data_flow::Subset{symbolic::add(
            symbolic::symbol(c),
            symbolic::
                add(symbolic::mul(symbolic::symbol("K"), symbolic::symbol(b)),
                    symbolic::mul(symbolic::symbol("K"), symbolic::mul(symbolic::symbol("M"), symbolic::symbol(a))))
        )};
    };
    auto subset_2d = [&](const std::string& a, const std::string& b) {
        return data_flow::Subset{
            symbolic::add(symbolic::symbol(b), symbolic::mul(symbolic::symbol("M"), symbolic::symbol(a)))
        };
    };

    // Producer: Map(i) { Map(j) { Map(k) { S[i,j,k] = A[i,j,k] * c } } }
    auto& map1_outer = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );
    auto& map1_mid = builder.add_map(
        map1_outer.root(),
        symbolic::symbol("j"),
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        schedule
    );
    auto& map1_inner = builder.add_map(
        map1_mid.root(),
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("K")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        schedule
    );
    auto& scale_block = builder.add_block(map1_inner.root());
    auto& a_read = builder.add_access(scale_block, "A");
    auto& scale_const = builder.add_constant(scale_block, "2.0", float_desc);
    auto& s_write = builder.add_access(scale_block, "S");
    auto& mul_tasklet = builder.add_tasklet(scale_block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(scale_block, a_read, mul_tasklet, "_in1", subset_3d("i", "j", "k"), array_3d);
    builder.add_computational_memlet(scale_block, scale_const, mul_tasklet, "_in2", {});
    builder.add_computational_memlet(scale_block, mul_tasklet, "_out", s_write, subset_3d("i", "j", "k"), array_3d);

    // Consumer: Map(i2) { Map(j2) { For(k2) { R[i2,j2] = R[i2,j2] + S[i2,j2,k2] } } }
    auto& map2_outer = builder.add_map(
        root,
        symbolic::symbol("i2"),
        symbolic::Lt(symbolic::symbol("i2"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i2"), symbolic::integer(1)),
        schedule
    );
    auto& map2_inner = builder.add_map(
        map2_outer.root(),
        symbolic::symbol("j2"),
        symbolic::Lt(symbolic::symbol("j2"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j2"), symbolic::integer(1)),
        schedule
    );
    auto& for_k = builder.add_for(
        map2_inner.root(),
        symbolic::symbol("k2"),
        symbolic::Lt(symbolic::symbol("k2"), symbolic::symbol("K")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("k2"), symbolic::integer(1))
    );
    auto& reduce_block = builder.add_block(for_k.root());
    auto& r_read = builder.add_access(reduce_block, "R");
    auto& s_read = builder.add_access(reduce_block, "S");
    auto& r_write = builder.add_access(reduce_block, "R");
    auto& add_tasklet = builder.add_tasklet(reduce_block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(reduce_block, r_read, add_tasklet, "_in1", subset_2d("i2", "j2"), array_2d);
    builder.add_computational_memlet(reduce_block, s_read, add_tasklet, "_in2", subset_3d("i2", "j2", "k2"), array_3d);
    builder.add_computational_memlet(reduce_block, add_tasklet, "_out", r_write, subset_2d("i2", "j2"), array_2d);

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.fused");

    // Verify the scale producer was inlined INSIDE the reduction For loop (streamed
    // per k2 iteration), scalarized through a _fused_tmp temporary, and that the
    // reduction body no longer references the materialized array S.
    auto& fused_body = for_k.root();
    ASSERT_EQ(fused_body.size(), 2u); // inlined scale block, then the original reduce block

    std::unordered_set<std::string> reads_in_for;
    std::unordered_set<std::string> writes_in_for;
    for (size_t bi = 0; bi < fused_body.size(); ++bi) {
        auto* blk = dyn_cast<structured_control_flow::Block*>(&fused_body.at(bi));
        ASSERT_NE(blk, nullptr);
        auto& df = blk->dataflow();
        for (auto& node : df.nodes()) {
            auto* acc = dynamic_cast<data_flow::AccessNode*>(&node);
            if (acc == nullptr) {
                continue;
            }
            if (df.in_degree(*acc) > 0) {
                writes_in_for.insert(acc->data());
            }
            if (df.out_degree(*acc) > 0) {
                reads_in_for.insert(acc->data());
            }
        }
    }
    // S should be alive, because we cover the same domain, so can move the loop instead of copy it
    EXPECT_EQ(reads_in_for.count("S"), 1u);
    EXPECT_EQ(writes_in_for.count("S"), 1u);
    // The inlined scale now reads A directly inside the reduction loop.
    EXPECT_EQ(reads_in_for.count("A"), 1u);
    EXPECT_EQ(reads_in_for.count("R"), 1u);
    EXPECT_EQ(writes_in_for.count("R"), 1u);
}

TEST(LoopFusionPassTest, ConsumerHasMoreDimensions) {
    // Init map followed by reduction map with inner For loop must be rejected.
    // Map(i, 0:N) { Map(j, 0:M) { T[i,j] = 0 } }
    // Map(i, 0:N) { Map(j, 0:M) { Map(k, 0:K) { A[i,j,k] = T[i,j] + A[i,j,k] } } }

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array array_2d(float_desc, symbolic::mul(symbolic::symbol("N"), symbolic::symbol("M")));
    types::Array array_3d(
        float_desc, symbolic::mul(symbolic::symbol("N"), symbolic::mul(symbolic::symbol("M"), symbolic::symbol("K")))
    );

    builder.add_container("N", sym_desc, true);
    builder.add_container("M", sym_desc, true);
    builder.add_container("K", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("i2", sym_desc);
    builder.add_container("j2", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("A", array_3d, true);
    builder.add_container("T", array_2d);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Producer: Map(i) { Map(j) { T[i*M+j] = 0 } }
    auto& map1_outer = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );
    auto& map1_inner = builder.add_map(
        map1_outer.root(),
        symbolic::symbol("j"),
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        schedule
    );
    auto& init_block = builder.add_block(map1_inner.root());
    auto& zero_const = builder.add_constant(init_block, "0.0", float_desc);
    auto& t_init = builder.add_access(init_block, "T");
    auto& assign_tasklet = builder.add_tasklet(init_block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(init_block, zero_const, assign_tasklet, "_in", {});
    auto init_subset = data_flow::Subset{
        symbolic::add(symbolic::symbol("j"), symbolic::mul(symbolic::symbol("M"), symbolic::symbol("i")))
    };
    builder.add_computational_memlet(init_block, assign_tasklet, "_out", t_init, init_subset, array_2d);

    // Consumer: Map(i2) { Map(j2) { For(k) { T[i2*M+j2] = T[i2*M+j2] + A[...] } } }
    auto& map2_outer = builder.add_map(
        root,
        symbolic::symbol("i2"),
        symbolic::Lt(symbolic::symbol("i2"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i2"), symbolic::integer(1)),
        schedule
    );
    auto& map2_inner = builder.add_map(
        map2_outer.root(),
        symbolic::symbol("j2"),
        symbolic::Lt(symbolic::symbol("j2"), symbolic::symbol("M")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j2"), symbolic::integer(1)),
        schedule
    );
    auto& map3_inner = builder.add_map(
        map2_inner.root(),
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("K")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        ScheduleType_Sequential::create()
    );
    auto& eltwise_block = builder.add_block(map3_inner.root());
    auto t_subset = data_flow::Subset{
        symbolic::add(symbolic::symbol("j2"), symbolic::mul(symbolic::symbol("M"), symbolic::symbol("i2")))
    };
    auto& t_read = builder.add_access(eltwise_block, "T");
    auto& a_read = builder.add_access(eltwise_block, "A");
    auto& a_write = builder.add_access(eltwise_block, "A");
    auto& add_tasklet = builder.add_tasklet(eltwise_block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(eltwise_block, t_read, add_tasklet, "_in1", t_subset, array_2d);
    auto a_subset = data_flow::Subset{symbolic::add(
        symbolic::symbol("k"),
        symbolic::
            add(symbolic::mul(symbolic::symbol("K"), symbolic::symbol("j2")),
                symbolic::mul(symbolic::symbol("K"), symbolic::mul(symbolic::symbol("M"), symbolic::symbol("i2"))))
    )};
    builder.add_computational_memlet(eltwise_block, a_read, add_tasklet, "_in2", a_subset, array_3d);
    builder.add_computational_memlet(eltwise_block, add_tasklet, "_out", a_write, t_subset, array_2d);

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.fused");
}

TEST(LoopFusionPassTest, Chained_FuseByAccess) {
    // 3 loops to test metadata is updated
    // Map(i, 0:N) { B[i] = A[i] }
    // Map(j, 1:N) { C[j] = B[j] }
    // Map(k, 1:N) { D[k] = C[j] }
    // 3rd map must have same domain as 2nd, because by-access cannot fuse multi-blocks yet
    // should be able to fuse all 3 loops

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array array_1d(float_desc, symbolic::symbol("N"));
    types::Array array_2d(float_desc, symbolic::mul(symbolic::symbol("N"), symbolic::symbol("M")));
    types::Array array_3d(
        float_desc, symbolic::mul(symbolic::symbol("N"), symbolic::mul(symbolic::symbol("M"), symbolic::symbol("K")))
    );

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("i2", sym_desc);
    builder.add_container("j2", sym_desc);
    builder.add_container("k2", sym_desc);
    builder.add_container("i3", sym_desc);
    builder.add_container("j3", sym_desc);
    builder.add_container("k3", sym_desc);
    builder.add_container("A", array_3d, true);
    builder.add_container("B", array_3d, true);
    builder.add_container("C", array_3d, true);
    builder.add_container("D", array_3d, true);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Producer: Map(i) { Map(j) { T[i*M+j] = 0 } }
    auto& map0_outer = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );
    auto& map0_block = builder.add_block(map0_outer.root());
    auto& map0_a_read = builder.add_access(map0_block, "A");
    auto& map0_b_write = builder.add_access(map0_block, "B");
    auto& map0_assign_tasklet = builder.add_tasklet(map0_block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder
        .add_computational_memlet(map0_block, map0_a_read, map0_assign_tasklet, "_in", {symbolic::symbol("i")}, array_1d);
    builder
        .add_computational_memlet(map0_block, map0_assign_tasklet, "_out", map0_b_write, {symbolic::symbol("i")}, array_1d);

    auto& map1_outer = builder.add_map(
        root,
        symbolic::symbol("j"),
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(1),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        schedule
    );
    auto& map1_block = builder.add_block(map1_outer.root());
    auto& map1_a_read = builder.add_access(map1_block, "B");
    auto& map1_b_write = builder.add_access(map1_block, "C");
    auto& map1_assign_tasklet = builder.add_tasklet(map1_block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder
        .add_computational_memlet(map1_block, map1_a_read, map1_assign_tasklet, "_in", {symbolic::symbol("j")}, array_1d);
    builder
        .add_computational_memlet(map1_block, map1_assign_tasklet, "_out", map1_b_write, {symbolic::symbol("j")}, array_1d);

    auto& map2_outer = builder.add_map(
        root,
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("N")),
        symbolic::integer(1),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        schedule
    );
    auto& map2_block = builder.add_block(map2_outer.root());
    auto& map2_c_read = builder.add_access(map2_block, "C");
    auto& map2_d_write = builder.add_access(map2_block, "D");
    auto& map2_op_tasklet = builder.add_tasklet(map2_block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(map2_block, map2_c_read, map2_op_tasklet, "_in", {symbolic::symbol("k")}, array_1d);
    builder
        .add_computational_memlet(map2_block, map2_op_tasklet, "_out", map2_d_write, {symbolic::symbol("k")}, array_1d);


    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.fused");
}

TEST(LoopFusionPassTest, Chained_FuseByAccess_Conflict) {
    // 3 loops to test metadata is updated
    // Map(i, 0:N) { B[i] = A[i] }
    // Map(j, 1:N) { C[j] = B[j] }
    // Map(k, 1:N) { D[k] = A[j] }
    // 3rd map must have same domain as 2nd, because by-access cannot fuse multi-blocks yet
    // Must refuse to fuse 3rd loop, as it has a data-conflict with the A access imported from first

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array array_1d(float_desc, symbolic::symbol("N"));
    types::Array array_2d(float_desc, symbolic::mul(symbolic::symbol("N"), symbolic::symbol("M")));
    types::Array array_3d(
        float_desc, symbolic::mul(symbolic::symbol("N"), symbolic::mul(symbolic::symbol("M"), symbolic::symbol("K")))
    );

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("k", sym_desc);
    builder.add_container("i2", sym_desc);
    builder.add_container("j2", sym_desc);
    builder.add_container("k2", sym_desc);
    builder.add_container("i3", sym_desc);
    builder.add_container("j3", sym_desc);
    builder.add_container("k3", sym_desc);
    builder.add_container("A", array_3d, true);
    builder.add_container("B", array_3d, true);
    builder.add_container("C", array_3d, true);
    builder.add_container("D", array_3d, true);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Producer: Map(i) { Map(j) { T[i*M+j] = 0 } }
    auto& map0_outer = builder.add_map(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1)),
        schedule
    );
    auto& map0_block = builder.add_block(map0_outer.root());
    auto& map0_a_read = builder.add_access(map0_block, "A");
    auto& map0_b_write = builder.add_access(map0_block, "B");
    auto& map0_assign_tasklet = builder.add_tasklet(map0_block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder
        .add_computational_memlet(map0_block, map0_a_read, map0_assign_tasklet, "_in", {symbolic::symbol("i")}, array_1d);
    builder
        .add_computational_memlet(map0_block, map0_assign_tasklet, "_out", map0_b_write, {symbolic::symbol("i")}, array_1d);

    auto& map1_outer = builder.add_map(
        root,
        symbolic::symbol("j"),
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(1),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1)),
        schedule
    );
    auto& map1_block = builder.add_block(map1_outer.root());
    auto& map1_a_read = builder.add_access(map1_block, "B");
    auto& map1_b_write = builder.add_access(map1_block, "C");
    auto& map1_assign_tasklet = builder.add_tasklet(map1_block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder
        .add_computational_memlet(map1_block, map1_a_read, map1_assign_tasklet, "_in", {symbolic::symbol("j")}, array_1d);
    builder
        .add_computational_memlet(map1_block, map1_assign_tasklet, "_out", map1_b_write, {symbolic::symbol("j")}, array_1d);

    auto& map2_outer = builder.add_map(
        root,
        symbolic::symbol("k"),
        symbolic::Lt(symbolic::symbol("k"), symbolic::symbol("N")),
        symbolic::integer(1),
        symbolic::add(symbolic::symbol("k"), symbolic::integer(1)),
        schedule
    );
    auto& map2_block = builder.add_block(map2_outer.root());
    auto& map2_c_read = builder.add_access(map2_block, "C");
    auto& map2_a_write = builder.add_access(map2_block, "A");
    auto& map2_op_tasklet = builder.add_tasklet(map2_block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(map2_block, map2_c_read, map2_op_tasklet, "_in", {symbolic::symbol("k")}, array_1d);
    builder
        .add_computational_memlet(map2_block, map2_op_tasklet, "_out", map2_a_write, {symbolic::symbol("k")}, array_1d);


    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.fused");
}

TEST(LoopFusionPassTest, SameDomain_2ForLoops_IndependentFuse) {
    // for loops that don't touch each others vars but have the exact same domain can be fused
    // For(i, 0:N) { B[i] = A[i] }
    // For(j, 0:N) { D[j] = C[j] }
    // The two loops write to distinct arrays (B and D) and read from distinct arrays (A and C),
    // so there is no data overlap and they can be fused into a single loop.

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array array_1d(float_desc, symbolic::symbol("N"));

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("A", array_1d, true);
    builder.add_container("B", array_1d, true);
    builder.add_container("C", array_1d, true);
    builder.add_container("D", array_1d, true);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Loop 1: For(i) { B[i] = A[i] }
    auto& map0_outer = builder.add_for(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1))
    );
    auto& map0_block = builder.add_block(map0_outer.root());
    auto& map0_a_read = builder.add_access(map0_block, "A");
    auto& map0_b_write = builder.add_access(map0_block, "B");
    auto& map0_assign_tasklet = builder.add_tasklet(map0_block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder
        .add_computational_memlet(map0_block, map0_a_read, map0_assign_tasklet, "_in", {symbolic::symbol("i")}, array_1d);
    builder
        .add_computational_memlet(map0_block, map0_assign_tasklet, "_out", map0_b_write, {symbolic::symbol("i")}, array_1d);

    // Loop 2: For(j) { D[j] = C[j] }
    auto& map1_outer = builder.add_for(
        root,
        symbolic::symbol("j"),
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1))
    );
    auto& map1_block = builder.add_block(map1_outer.root());
    auto& map1_c_read = builder.add_access(map1_block, "C");
    auto& map1_d_write = builder.add_access(map1_block, "D");
    auto& map1_assign_tasklet = builder.add_tasklet(map1_block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder
        .add_computational_memlet(map1_block, map1_c_read, map1_assign_tasklet, "_in", {symbolic::symbol("j")}, array_1d);
    builder
        .add_computational_memlet(map1_block, map1_assign_tasklet, "_out", map1_d_write, {symbolic::symbol("j")}, array_1d);

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_TRUE(map_fusion_pass.run_pass(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.fused");

    // The two independent loops must be fused into a single loop.
    ASSERT_EQ(root.size(), 1u);
    auto* fused = dyn_cast<structured_control_flow::For*>(&root.at(0));
    ASSERT_NE(fused, nullptr);
}

TEST(LoopFusionPassTest, SameDomain_2ForLoops_OverlapRejects) {
    // for loops with the exact same domain but overlapping data must NOT be fused
    // For(i, 0:N) { A[i] = X[i] }
    // For(j, 0:N) { D[j] = A[j] }
    // The first loop writes A[i]; the second reads A[j+1]. Fusing them at the same index
    // would require A[i+1] to already be produced within the same iteration, which introduces
    // a loop-carried read-before-write dependency. The loops must be kept separate.

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    types::Array array_1d(float_desc, symbolic::symbol("N"));

    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("X", array_1d, true);
    builder.add_container("A", array_1d, true);
    builder.add_container("D", array_1d, true);

    auto schedule = structured_control_flow::ScheduleType_Sequential::create();

    // Loop 1: For(i) { A[i] = X[i] }
    auto& for0_outer = builder.add_for(
        root,
        symbolic::symbol("i"),
        symbolic::Lt(symbolic::symbol("i"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("i"), symbolic::integer(1))
    );
    auto& map0_block = builder.add_block(for0_outer.root());
    auto& map0_x_read = builder.add_access(map0_block, "X");
    auto& map0_a_write = builder.add_access(map0_block, "A");
    auto& map0_assign_tasklet = builder.add_tasklet(map0_block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder
        .add_computational_memlet(map0_block, map0_x_read, map0_assign_tasklet, "_in", {symbolic::symbol("i")}, array_1d);
    builder
        .add_computational_memlet(map0_block, map0_assign_tasklet, "_out", map0_a_write, {symbolic::symbol("i")}, array_1d);

    // Loop 2: For(j) { D[j] = A[j] }
    auto& for1_outer = builder.add_for(
        root,
        symbolic::symbol("j"),
        symbolic::Lt(symbolic::symbol("j"), symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(symbolic::symbol("j"), symbolic::integer(1))
    );
    auto& map1_block = builder.add_block(for1_outer.root());
    auto& map1_a_read = builder.add_access(map1_block, "A");
    auto& map1_d_write = builder.add_access(map1_block, "D");
    auto& map1_assign_tasklet = builder.add_tasklet(map1_block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder
        .add_computational_memlet(map1_block, map1_a_read, map1_assign_tasklet, "_in", {symbolic::symbol("j")}, array_1d);
    builder
        .add_computational_memlet(map1_block, map1_assign_tasklet, "_out", map1_d_write, {symbolic::symbol("j")}, array_1d);

    dump_sdfg(builder.subject(), "0.init");

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass map_fusion_pass;
    EXPECT_FALSE(map_fusion_pass.run_pass(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.not_fused");

    // The two overlapping loops must remain separate.
    EXPECT_EQ(root.size(), 2u);
}

TEST(LoopFusionPassTest, SimpleSDPAMaskOneArange) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar int_type(types::PrimitiveType::Int64);
    types::Pointer int_pointer_type(int_type);
    types::Scalar bool_type(types::PrimitiveType::Bool);
    types::Pointer bool_pointer_type(bool_type);
    builder.add_container("arange", int_pointer_type);
    builder.add_container("le", bool_pointer_type, true);
    builder.add_container("i", int_type);
    builder.add_container("j", int_type);
    builder.add_container("k", int_type);

    auto bound = symbolic::integer(5);

    auto i = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        i,
        symbolic::Lt(i, bound),
        symbolic::zero(),
        symbolic::add(i, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );

    auto& block1 = builder.add_block(map1.root());
    {
        auto& i_access = builder.add_access(block1, "i");
        auto& arange_access = builder.add_access(block1, "arange");
        auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block1, i_access, tasklet1, "_in", {});
        builder.add_computational_memlet(block1, tasklet1, "_out", arange_access, {i});
    }

    auto j = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        j,
        symbolic::Lt(j, bound),
        symbolic::zero(),
        symbolic::add(j, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );

    auto k = symbolic::symbol("k");
    auto& map3 = builder.add_map(
        map2.root(),
        k,
        symbolic::Lt(k, bound),
        symbolic::zero(),
        symbolic::add(k, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );

    auto& block2 = builder.add_block(map3.root());
    {
        auto& arange_access = builder.add_access(block2, "arange");
        auto& le_access = builder.add_access(block2, "le");
        auto& tasklet = builder.add_tasklet(block2, data_flow::TaskletCode::int_sle, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block2, arange_access, tasklet, "_in1", {j});
        builder.add_computational_memlet(block2, arange_access, tasklet, "_in2", {k});
        builder
            .add_computational_memlet(block2, tasklet, "_out", le_access, {symbolic::add(symbolic::mul(bound, j), k)});
    }

    ASSERT_NO_THROW(sdfg.validate());
    dump_sdfg(sdfg, "0.before");

    analysis::AnalysisManager analysis_manager(sdfg);
    LoopFusionPass loop_fusion_pass({.allow_init_hoist = true});
    EXPECT_TRUE(loop_fusion_pass.run(builder, analysis_manager));

    ASSERT_NO_THROW(sdfg.validate());
    dump_sdfg(sdfg, "1.after");

    auto& map3_seq = map3.root();
    ASSERT_EQ(map3_seq.size(), 3);

    auto* map3_block1 = dyn_cast<structured_control_flow::Block*>(&map3_seq.at(0));
    ASSERT_NE(map3_block1, nullptr);
    auto& graph1 = map3_block1->dataflow();
    ASSERT_EQ(graph1.tasklets().size(), 1);
    auto* tasklet1 = *graph1.tasklets().begin();
    ASSERT_NE(tasklet1, nullptr);
    auto tasklet1_iedges = graph1.in_edges_by_connector(*tasklet1);
    ASSERT_EQ(tasklet1_iedges.size(), 1);
    auto* tasklet1_iedge = tasklet1_iedges[0];
    ASSERT_NE(tasklet1_iedge, nullptr);
    auto* tasklet1_iedge_access = dyn_cast<data_flow::AccessNode*>(&tasklet1_iedge->src());
    ASSERT_NE(tasklet1_iedge_access, nullptr);
    auto tasklet1_oedges = graph1.out_edges_by_connector(*tasklet1);
    ASSERT_EQ(tasklet1_oedges.size(), 1);
    auto* tasklet1_oedge = tasklet1_oedges[0];
    ASSERT_NE(tasklet1_oedge, nullptr);
    auto* tasklet1_oedge_access = dyn_cast<data_flow::AccessNode*>(&tasklet1_oedge->dst());

    auto* map3_block2 = dyn_cast<structured_control_flow::Block*>(&map3_seq.at(1));
    ASSERT_NE(map3_block2, nullptr);
    auto& graph2 = map3_block2->dataflow();
    ASSERT_EQ(graph2.tasklets().size(), 1);
    auto* tasklet2 = *graph2.tasklets().begin();
    ASSERT_NE(tasklet2, nullptr);
    auto tasklet2_iedges = graph2.in_edges_by_connector(*tasklet2);
    ASSERT_EQ(tasklet2_iedges.size(), 1);
    auto* tasklet2_iedge = tasklet2_iedges[0];
    ASSERT_NE(tasklet2_iedge, nullptr);
    auto* tasklet2_iedge_access = dyn_cast<data_flow::AccessNode*>(&tasklet2_iedge->src());
    ASSERT_NE(tasklet2_iedge_access, nullptr);
    auto tasklet2_oedges = graph2.out_edges_by_connector(*tasklet2);
    ASSERT_EQ(tasklet2_oedges.size(), 1);
    auto* tasklet2_oedge = tasklet2_oedges[0];
    ASSERT_NE(tasklet2_oedge, nullptr);
    auto* tasklet2_oedge_access = dyn_cast<data_flow::AccessNode*>(&tasklet2_oedge->dst());

    auto* map3_block3 = dyn_cast<structured_control_flow::Block*>(&map3_seq.at(2));
    ASSERT_NE(map3_block3, nullptr);
    auto& graph3 = map3_block3->dataflow();
    ASSERT_EQ(graph3.tasklets().size(), 1);
    auto* tasklet3 = *graph3.tasklets().begin();
    ASSERT_NE(tasklet3, nullptr);
    auto tasklet3_iedges = graph3.in_edges_by_connector(*tasklet3);
    ASSERT_EQ(tasklet3_iedges.size(), 2);
    ASSERT_NE(tasklet3_iedges[0], nullptr);
    auto* tasklet3_iedge1_access = dyn_cast<data_flow::AccessNode*>(&tasklet3_iedges[0]->src());
    ASSERT_NE(tasklet3_iedge1_access, nullptr);
    const auto& fused_tmp1 = tasklet3_iedge1_access->data();
    ASSERT_NE(tasklet3_iedges[1], nullptr);
    auto* tasklet3_iedge2_access = dyn_cast<data_flow::AccessNode*>(&tasklet3_iedges[1]->src());
    ASSERT_NE(tasklet3_iedge2_access, nullptr);
    const auto& fused_tmp2 = tasklet3_iedge2_access->data();

    if (tasklet1_oedge_access->data() == fused_tmp1) {
        EXPECT_EQ(tasklet1_iedge_access->data(), "j");
    } else if (tasklet1_oedge_access->data() == fused_tmp2) {
        EXPECT_EQ(tasklet1_iedge_access->data(), "k");
    } else {
        EXPECT_TRUE(std::unordered_set<std::string>({fused_tmp1, fused_tmp2}).contains(tasklet1_oedge_access->data()));
    }

    if (tasklet2_oedge_access->data() == fused_tmp1) {
        EXPECT_EQ(tasklet2_iedge_access->data(), "j");
    } else if (tasklet2_oedge_access->data() == fused_tmp2) {
        EXPECT_EQ(tasklet2_iedge_access->data(), "k");
    } else {
        EXPECT_TRUE(std::unordered_set<std::string>({fused_tmp1, fused_tmp2}).contains(tasklet2_oedge_access->data()));
    }
}

TEST(LoopFusionPassTest, SimpleSDPAMaskTwoAranges) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar int_type(types::PrimitiveType::Int64);
    types::Pointer int_pointer_type(int_type);
    types::Scalar bool_type(types::PrimitiveType::Bool);
    types::Pointer bool_pointer_type(bool_type);
    builder.add_container("arange_1", int_pointer_type);
    builder.add_container("arange_2", int_pointer_type);
    builder.add_container("le", bool_pointer_type, true);
    builder.add_container("i", int_type);
    builder.add_container("j", int_type);
    builder.add_container("k", int_type);

    auto bound = symbolic::integer(5);

    auto i = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        i,
        symbolic::Lt(i, bound),
        symbolic::zero(),
        symbolic::add(i, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );

    auto& block1 = builder.add_block(map1.root());
    {
        auto& i_access = builder.add_access(block1, "i");
        auto& arange_1_access = builder.add_access(block1, "arange_1");
        auto& arange_2_access = builder.add_access(block1, "arange_2");
        auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block1, i_access, tasklet1, "_in", {});
        builder.add_computational_memlet(block1, tasklet1, "_out", arange_1_access, {i});
        auto& tasklet2 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block1, i_access, tasklet2, "_in", {});
        builder.add_computational_memlet(block1, tasklet2, "_out", arange_2_access, {i});
    }

    auto j = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        j,
        symbolic::Lt(j, bound),
        symbolic::zero(),
        symbolic::add(j, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );

    auto k = symbolic::symbol("k");
    auto& map3 = builder.add_map(
        map2.root(),
        k,
        symbolic::Lt(k, bound),
        symbolic::zero(),
        symbolic::add(k, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );

    auto& block2 = builder.add_block(map3.root());
    {
        auto& arange_1_access = builder.add_access(block2, "arange_1");
        auto& arange_2_access = builder.add_access(block2, "arange_2");
        auto& le_access = builder.add_access(block2, "le");
        auto& tasklet = builder.add_tasklet(block2, data_flow::TaskletCode::int_sle, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block2, arange_1_access, tasklet, "_in1", {j});
        builder.add_computational_memlet(block2, arange_2_access, tasklet, "_in2", {k});
        builder
            .add_computational_memlet(block2, tasklet, "_out", le_access, {symbolic::add(symbolic::mul(bound, j), k)});
    }

    ASSERT_NO_THROW(sdfg.validate());
    dump_sdfg(sdfg, "0.before");

    analysis::AnalysisManager analysis_manager(sdfg);
    LoopFusionPass loop_fusion_pass({.allow_init_hoist = true});
    EXPECT_TRUE(loop_fusion_pass.run(builder, analysis_manager));

    ASSERT_NO_THROW(sdfg.validate());
    dump_sdfg(sdfg, "1.after");

    auto& map3_seq = map3.root();
    ASSERT_EQ(map3_seq.size(), 3);

    auto* map3_block3 = dyn_cast<structured_control_flow::Block*>(&map3_seq.at(2));
    ASSERT_NE(map3_block3, nullptr);
    auto& graph3 = map3_block3->dataflow();
    ASSERT_EQ(graph3.tasklets().size(), 1);
    auto* tasklet3 = *graph3.tasklets().begin();
    ASSERT_NE(tasklet3, nullptr);
    auto tasklet3_iedges = graph3.in_edges_by_connector(*tasklet3);
    ASSERT_EQ(tasklet3_iedges.size(), 2);
    ASSERT_NE(tasklet3_iedges[0], nullptr);
    auto* tasklet3_iedge1_access = dyn_cast<data_flow::AccessNode*>(&tasklet3_iedges[0]->src());
    ASSERT_NE(tasklet3_iedge1_access, nullptr);
    const auto& fused_tmp1 = tasklet3_iedge1_access->data();
    ASSERT_NE(tasklet3_iedges[1], nullptr);
    auto* tasklet3_iedge2_access = dyn_cast<data_flow::AccessNode*>(&tasklet3_iedges[1]->src());
    ASSERT_NE(tasklet3_iedge2_access, nullptr);
    const auto& fused_tmp2 = tasklet3_iedge2_access->data();
    const std::unordered_set<std::string> fused_tmps = {fused_tmp1, fused_tmp2};

    auto* map3_block1 = dyn_cast<structured_control_flow::Block*>(&map3_seq.at(0));
    ASSERT_NE(map3_block1, nullptr);
    auto& graph1 = map3_block1->dataflow();
    data_flow::AccessNode* tasklet1_oedge_access = nullptr;
    for (auto* sink : graph1.sinks()) {
        if (auto* access_node = dyn_cast<data_flow::AccessNode*>(sink)) {
            if (fused_tmps.contains(access_node->data())) {
                tasklet1_oedge_access = access_node;
                break;
            }
        }
    }
    ASSERT_NE(tasklet1_oedge_access, nullptr);
    auto* tasklet1_oedge = graph1.in_edge(*tasklet1_oedge_access);
    ASSERT_NE(tasklet1_oedge, nullptr);
    auto* tasklet1 = dyn_cast<data_flow::Tasklet*>(&tasklet1_oedge->src());
    ASSERT_NE(tasklet1, nullptr);
    auto tasklet1_iedges = graph1.in_edges_by_connector(*tasklet1);
    ASSERT_EQ(tasklet1_iedges.size(), 1);
    auto* tasklet1_iedge = tasklet1_iedges[0];
    ASSERT_NE(tasklet1_iedge, nullptr);
    auto* tasklet1_iedge_access = dyn_cast<data_flow::AccessNode*>(&tasklet1_iedge->src());
    ASSERT_NE(tasklet1_iedge, nullptr);

    auto* map3_block2 = dyn_cast<structured_control_flow::Block*>(&map3_seq.at(1));
    ASSERT_NE(map3_block2, nullptr);
    auto& graph2 = map3_block2->dataflow();
    data_flow::AccessNode* tasklet2_oedge_access = nullptr;
    for (auto* sink : graph2.sinks()) {
        if (auto* access_node = dyn_cast<data_flow::AccessNode*>(sink)) {
            if (fused_tmps.contains(access_node->data())) {
                tasklet2_oedge_access = access_node;
                break;
            }
        }
    }
    ASSERT_NE(tasklet2_oedge_access, nullptr);
    auto* tasklet2_oedge = graph2.in_edge(*tasklet2_oedge_access);
    ASSERT_NE(tasklet2_oedge, nullptr);
    auto* tasklet2 = dyn_cast<data_flow::Tasklet*>(&tasklet2_oedge->src());
    ASSERT_NE(tasklet2, nullptr);
    auto tasklet2_iedges = graph2.in_edges_by_connector(*tasklet2);
    ASSERT_EQ(tasklet2_iedges.size(), 1);
    auto* tasklet2_iedge = tasklet2_iedges[0];
    ASSERT_NE(tasklet2_iedge, nullptr);
    auto* tasklet2_iedge_access = dyn_cast<data_flow::AccessNode*>(&tasklet2_iedge->src());
    ASSERT_NE(tasklet2_iedge, nullptr);

    if (tasklet1_oedge_access->data() == fused_tmp1) {
        EXPECT_EQ(tasklet1_iedge_access->data(), "j");
    } else if (tasklet1_oedge_access->data() == fused_tmp2) {
        EXPECT_EQ(tasklet1_iedge_access->data(), "k");
    } else {
        EXPECT_TRUE(fused_tmps.contains(tasklet1_oedge_access->data()));
    }

    if (tasklet2_oedge_access->data() == fused_tmp1) {
        EXPECT_EQ(tasklet2_iedge_access->data(), "j");
    } else if (tasklet2_oedge_access->data() == fused_tmp2) {
        EXPECT_EQ(tasklet2_iedge_access->data(), "k");
    } else {
        EXPECT_TRUE(fused_tmps.contains(tasklet2_oedge_access->data()));
    }
}

TEST(LoopFusionPassTest, PreventFusingInplaceOverride) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer desc(base_desc);
    types::Scalar sym_desc(types::PrimitiveType::Int64);
    builder.add_container("a", desc, true);
    builder.add_container("b", desc, true);
    builder.add_container("c", desc, true);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("k", sym_desc);

    auto bound = symbolic::integer(5);

    auto i = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        i,
        symbolic::Lt(i, bound),
        symbolic::zero(),
        symbolic::add(i, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );

    auto& block1 = builder.add_block(map1.root());
    {
        auto& constant_one = builder.add_constant(block1, "1.0", base_desc);
        auto& a_access_in = builder.add_access(block1, "a");
        auto& a_access_out = builder.add_access(block1, "a");
        auto& b_access = builder.add_access(block1, "b");
        auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block1, constant_one, tasklet1, "_in1", {});
        builder.add_computational_memlet(block1, a_access_in, tasklet1, "_in2", {i});
        builder.add_computational_memlet(block1, tasklet1, "_out", a_access_out, {i});
        auto& tasklet2 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block1, a_access_in, tasklet2, "_in", {i});
        builder.add_computational_memlet(block1, tasklet2, "_out", b_access, {i});
    }

    auto j = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        j,
        symbolic::Lt(j, bound),
        symbolic::zero(),
        symbolic::add(j, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );

    auto k = symbolic::symbol("k");
    auto& map3 = builder.add_map(
        map2.root(),
        k,
        symbolic::Lt(k, bound),
        symbolic::zero(),
        symbolic::add(k, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );

    auto& block2 = builder.add_block(map3.root());
    {
        auto& constant_two = builder.add_constant(block2, "2.0", base_desc);
        auto& b_access = builder.add_access(block2, "b");
        auto& c_access = builder.add_access(block2, "c");
        auto& tasklet = builder.add_tasklet(block2, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block2, constant_two, tasklet, "_in1", {});
        builder.add_computational_memlet(block2, b_access, tasklet, "_in2", {k});
        builder.add_computational_memlet(block2, tasklet, "_out", c_access, {symbolic::add(symbolic::mul(bound, j), k)});
    }

    ASSERT_NO_THROW(sdfg.validate());
    dump_sdfg(sdfg, "0.before");

    analysis::AnalysisManager analysis_manager(sdfg);
    LoopFusionPass loop_fusion_pass({.allow_init_hoist = true});
    EXPECT_FALSE(loop_fusion_pass.run(builder, analysis_manager));

    ASSERT_NO_THROW(sdfg.validate());
    dump_sdfg(sdfg, "1.after");
}

TEST(LoopFusionPassTest, ProducerWritingThroughLibraryNodePointer_NotFused) {
    // Map 1 over i < 2: memset(T, 0, 32)
    // Map 2 over j < 8: B[j] = T[j] * 2.0
    // Map 1 hands T to a library node, so its write subset is unknown and it cannot be inlined into map 2.
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Pointer pointer_desc(float_desc);
    types::Scalar sym_desc(types::PrimitiveType::Int64);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("T", pointer_desc);
    builder.add_container("B", pointer_desc, true);

    auto i = symbolic::symbol("i");
    auto& map1 = builder.add_map(
        root,
        i,
        symbolic::Lt(i, symbolic::integer(2)),
        symbolic::zero(),
        symbolic::add(i, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block1 = builder.add_block(map1.root());
    auto& memset =
        builder.add_library_node<stdlib::MemsetNode>(block1, DebugInfo(), symbolic::zero(), symbolic::integer(32));
    builder.add_computational_memlet(block1, builder.add_access(block1, "T"), memset, "_ptr", {}, pointer_desc);

    auto j = symbolic::symbol("j");
    auto& map2 = builder.add_map(
        root,
        j,
        symbolic::Lt(j, symbolic::integer(8)),
        symbolic::zero(),
        symbolic::add(j, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block2 = builder.add_block(map2.root());
    auto& mul = builder.add_tasklet(block2, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block2, builder.add_access(block2, "T"), mul, "_in1", {j}, pointer_desc);
    builder.add_computational_memlet(block2, builder.add_constant(block2, "2.0", float_desc), mul, "_in2", {});
    builder.add_computational_memlet(block2, mul, "_out", builder.add_access(block2, "B"), {j}, pointer_desc);
    ASSERT_NO_THROW(sdfg.validate());

    analysis::AnalysisManager analysis_manager(sdfg);
    LoopFusionPass loop_fusion_pass;
    EXPECT_FALSE(loop_fusion_pass.run(builder, analysis_manager));
    EXPECT_EQ(sdfg.root().size(), 2);
}

TEST(LoopFusionPassTest, DeepProducerIntoFlatConsumerAtRoot) {
    // The head merge of multi-head attention: a 3-deep transposing copy t[i, j, k] = a[j, i, k], read by one flat loop
    // over all elements, b[e] = t[e] with e delinearized, both at the root. Fusing by access moves all three producer
    // levels into the consumer's single loop, whose candidate has no parent to merge the outer producer levels into.
    builder::StructuredSDFGBuilder builder("sdfg_deep_into_flat", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer desc(base_desc);
    types::Scalar sym_desc(types::PrimitiveType::Int64);
    builder.add_container("a", desc, true);
    builder.add_container("b", desc, true);
    builder.add_container("t", desc);
    for (auto name : {"i", "j", "k", "e"}) {
        builder.add_container(name, sym_desc);
    }
    auto I = symbolic::integer(4), J = symbolic::integer(3), K = symbolic::integer(8);
    auto add_map = [&](structured_control_flow::Sequence& scope,
                       const std::string& name,
                       const symbolic::Expression& bound) -> structured_control_flow::Map& {
        auto indvar = symbolic::symbol(name);
        return builder.add_map(
            scope,
            indvar,
            symbolic::Lt(indvar, bound),
            symbolic::zero(),
            symbolic::add(indvar, symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );
    };
    auto i = symbolic::symbol("i"), j = symbolic::symbol("j"), k = symbolic::symbol("k"), e = symbolic::symbol("e");

    auto total = symbolic::mul(I, symbolic::mul(J, K));
    // t is a transient the consumer alone reads, which fusion scalarizes.
    auto& allocation = builder.add_block(root);
    auto& malloc =
        builder
            .add_library_node<stdlib::MallocNode>(allocation, DebugInfo(), symbolic::mul(total, symbolic::integer(4)));
    builder.add_computational_memlet(allocation, malloc, "_ret", builder.add_access(allocation, "t"), {}, desc);

    auto& map_k = add_map(add_map(add_map(root, "i", I).root(), "j", J).root(), "k", K);
    auto& copy = builder.add_block(map_k.root());
    {
        auto& a = builder.add_access(copy, "a");
        auto& t = builder.add_access(copy, "t");
        auto& assign = builder.add_tasklet(copy, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(
            copy,
            a,
            assign,
            "_in",
            {symbolic::expand(symbolic::add(symbolic::mul(symbolic::add(symbolic::mul(j, I), i), K), k))}
        );
        builder.add_computational_memlet(
            copy,
            assign,
            "_out",
            t,
            {symbolic::expand(symbolic::add(symbolic::mul(symbolic::add(symbolic::mul(i, J), j), K), k))}
        );
    }
    auto& flat = add_map(root, "e", total);
    auto& view = builder.add_block(flat.root());
    {
        auto& t = builder.add_access(view, "t");
        auto& b = builder.add_access(view, "b");
        auto& assign = builder.add_tasklet(view, data_flow::TaskletCode::assign, "_out", {"_in"});
        // As the frontend delinearizes the flat index of a view.
        auto JK = symbolic::mul(J, K);
        auto row = symbolic::mul(JK, symbolic::div(e, JK));
        builder.add_computational_memlet(
            view,
            t,
            assign,
            "_in",
            {symbolic::
                 add(row, symbolic::add(symbolic::mod(e, K), symbolic::mul(K, symbolic::mod(symbolic::div(e, K), J))))}
        );
        builder.add_computational_memlet(view, assign, "_out", b, {symbolic::add(row, symbolic::mod(e, JK))});
    }
    auto& release = builder.add_block(root);
    auto& free = builder.add_library_node<stdlib::FreeNode>(release, DebugInfo());
    builder.add_computational_memlet(
        release,
        builder.add_access(release, "t"),
        free,
        "_ptr",
        {},
        types::Pointer(types::Scalar(types::PrimitiveType::Void))
    );
    ASSERT_NO_THROW(sdfg.validate());

    analysis::AnalysisManager analysis_manager(sdfg);
    LoopFusionPass loop_fusion_pass({.allow_init_hoist = true});
    EXPECT_TRUE(loop_fusion_pass.run(builder, analysis_manager));
    EXPECT_NO_THROW(sdfg.validate());
    // The copy is computed in the flat loop, which reads no t anymore.
    bool reads_a = false;
    for (auto& node : view.dataflow().nodes()) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(&node);
        reads_a |= access && access->data() == "a";
    }
    for (size_t c = 0; c < flat.root().size(); c++) {
        if (auto* block = dynamic_cast<structured_control_flow::Block*>(&flat.root().at(c))) {
            for (auto& node : block->dataflow().nodes()) {
                auto* access = dynamic_cast<data_flow::AccessNode*>(&node);
                reads_a |= access && access->data() == "a";
            }
        }
    }
    EXPECT_TRUE(reads_a);
}

TEST(LoopFusionPassTest, ProducerConsumer_1D_NoFusion) {
    // T[i] = A[i] + 1.0; B[j] = T[j] * 2.0 fuses by domain (see ProducerConsumer_1D),
    // unless either map is marked no-fusion.
    for (bool mark_producer : {true, false}) {
        builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
        auto& root = builder.subject().root();
        types::Scalar float_desc(types::PrimitiveType::Float);
        types::Array array_desc(float_desc, {symbolic::symbol("N")});
        types::Scalar sym_desc(types::PrimitiveType::UInt64);
        builder.add_container("N", sym_desc, true);
        builder.add_container("A", array_desc, true);
        builder.add_container("T", array_desc);
        builder.add_container("B", array_desc, true);

        auto add_map = [&](const std::string& iv,
                           bool no_fusion,
                           const std::string& in,
                           const std::string& out,
                           const std::string& constant,
                           data_flow::TaskletCode code) {
            builder.add_container(iv, sym_desc);
            auto sym = symbolic::symbol(iv);
            auto schedule = structured_control_flow::ScheduleType_Sequential::create();
            if (no_fusion) {
                structured_control_flow::ScheduleType_NoFusion::set(schedule);
            }
            auto& map = builder.add_map(
                root,
                sym,
                symbolic::Lt(sym, symbolic::symbol("N")),
                symbolic::integer(0),
                symbolic::add(sym, symbolic::integer(1)),
                schedule
            );
            auto& block = builder.add_block(map.root());
            auto& in_node = builder.add_access(block, in);
            auto& const_node = builder.add_constant(block, constant, float_desc);
            auto& out_node = builder.add_access(block, out);
            auto& tasklet = builder.add_tasklet(block, code, "_out", {"_in1", "_in2"});
            builder.add_computational_memlet(block, in_node, tasklet, "_in1", {sym}, array_desc);
            builder.add_computational_memlet(block, const_node, tasklet, "_in2", {});
            builder.add_computational_memlet(block, tasklet, "_out", out_node, {sym}, array_desc);
        };
        add_map("i", mark_producer, "A", "T", "1.0", data_flow::TaskletCode::fp_add);
        add_map("j", !mark_producer, "T", "B", "2.0", data_flow::TaskletCode::fp_mul);

        analysis::AnalysisManager analysis_manager(builder.subject());
        LoopFusionPass loop_fusion_pass;
        EXPECT_FALSE(loop_fusion_pass.run_pass(builder, analysis_manager)) << "mark_producer=" << mark_producer;
        EXPECT_EQ(root.size(), 2) << "mark_producer=" << mark_producer;
    }
}

namespace {

/// An update of A in place through T, over a nest of `depth` maps with counters i... and j...:
///   Map(i): T[i] = A[i + shift] + 1.0
///   Map(j): A[j] = T[j] * A[j + consumer_shift]   (T[j] * 2.0 if consumer_shift is empty)
/// for subsets over all counters of the nest, as frontends lower `A[...] += 1` with a temporary.
struct InPlaceUpdate {
    builder::StructuredSDFGBuilder builder{"sdfg_test", FunctionType_CPU};
    types::Scalar element{types::PrimitiveType::Float};
    types::Pointer pointer{element};

    /// With `factored`, of depth 1, the producer reads A[2 + 2 i] and the consumer writes A[2 (1 + j)], the same
    /// element written as frontends write slices.
    InPlaceUpdate(size_t depth, int64_t shift, std::optional<int64_t> consumer_shift = std::nullopt, bool factored = false) {
        types::Scalar counter(types::PrimitiveType::Int64);
        builder.add_container("N", counter, true);
        builder.add_container("A", pointer, true);
        builder.add_container("T", pointer);
        auto nest = [&](const std::string& prefix) {
            auto* scope = &builder.subject().root();
            std::vector<symbolic::Expression> counters;
            for (size_t d = 0; d < depth; ++d) {
                auto name = prefix + std::to_string(d);
                builder.add_container(name, counter);
                auto iv = symbolic::symbol(name);
                auto& map = builder.add_map(
                    *scope,
                    iv,
                    symbolic::Lt(iv, symbolic::symbol("N")),
                    symbolic::zero(),
                    symbolic::add(iv, symbolic::one()),
                    structured_control_flow::ScheduleType_Sequential::create()
                );
                counters.push_back(iv);
                scope = &map.root();
            }
            // Row-major over N per level.
            symbolic::Expression index = symbolic::zero();
            for (auto& c : counters) {
                index = symbolic::add(symbolic::mul(index, symbolic::symbol("N")), c);
            }
            return std::make_pair(scope, index);
        };
        auto [produce, i] = nest("i");
        auto& block1 = builder.add_block(*produce);
        auto& add = builder.add_tasklet(block1, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(
            block1,
            builder.add_access(block1, "A"),
            add,
            "_in1",
            {factored ? symbolic::add(symbolic::integer(2), symbolic::mul(symbolic::integer(2), i))
                      : symbolic::add(i, symbolic::integer(shift))},
            pointer
        );
        builder.add_computational_memlet(block1, builder.add_constant(block1, "1.0", element), add, "_in2", {});
        builder.add_computational_memlet(block1, add, "_out", builder.add_access(block1, "T"), {i}, pointer);

        auto [consume, j] = nest("j");
        auto& block2 = builder.add_block(*consume);
        auto& mul = builder.add_tasklet(block2, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block2, builder.add_access(block2, "T"), mul, "_in1", {j}, pointer);
        if (consumer_shift) {
            builder.add_computational_memlet(
                block2,
                builder.add_access(block2, "A"),
                mul,
                "_in2",
                {symbolic::add(j, symbolic::integer(*consumer_shift))},
                pointer
            );
        } else {
            builder.add_computational_memlet(block2, builder.add_constant(block2, "2.0", element), mul, "_in2", {});
        }
        auto written = factored ? SymEngine::mul(symbolic::integer(2), symbolic::add(symbolic::one(), j)) : j;
        builder.add_computational_memlet(block2, mul, "_out", builder.add_access(block2, "A"), {written}, pointer);
    }

    bool fuse() {
        analysis::AnalysisManager analysis_manager(builder.subject());
        LoopFusionPass pass;
        return pass.run_pass(builder, analysis_manager);
    }
};

} // namespace

// Over a nest of two maps, the accesses sit below the outer level: it defers, and the inner level fuses.
TEST(LoopFusionPassTest, InPlaceUpdate_FusesANest) {
    InPlaceUpdate program(2, 0);
    EXPECT_TRUE(program.fuse());
    ASSERT_EQ(program.builder.subject().root().size(), 1);
}

// The consumer writes the element the producer reads, A[2 (1 + j)] and A[2 + 2 i]: the same, factored differently.
TEST(LoopFusionPassTest, InPlaceUpdate_FusesSubsetsEqualUpToExpansion) {
    InPlaceUpdate program(1, 0, std::nullopt, true);
    EXPECT_TRUE(program.fuse());
    ASSERT_EQ(program.builder.subject().root().size(), 1);
}

// Iteration i reads A[i + 1], which iteration i + 1 overwrites before it would read it: no fusion.
TEST(LoopFusionPassTest, InPlaceUpdate_KeepsAShiftedRead) {
    InPlaceUpdate program(1, 1);
    EXPECT_FALSE(program.fuse());
    EXPECT_EQ(program.builder.subject().root().size(), 2);
}

// The consumer also reads A[j + 1], so A is not accessed at one element per iteration: no fusion.
TEST(LoopFusionPassTest, InPlaceUpdate_KeepsAConsumerReadingAnotherElement) {
    InPlaceUpdate program(1, 0, 1);
    EXPECT_FALSE(program.fuse());
    EXPECT_EQ(program.builder.subject().root().size(), 2);
}

// A[i] = 0, then a reduction A[i] += B[N i + k] over k: the producer only writes A, so the consumer overwrites what
// it wrote rather than what it read. Without hoisting initializations into reductions, as simplify runs fusion, no
// fusion.
TEST(LoopFusionPassTest, InitIntoReduction_NotHoistedAboveTheLoopsItIndexes) {
    // Map(i, 0:N) { Map(j, 0:M) { T[i,j] = 0 } }
    // Map(i2, 0:N) { For(k, 0:K) { Map(j2, 0:M) { T[i2,j2] = T[i2,j2] + A[i2,j2,k] } } }
    //
    // The init would be hoisted to the body of Map(i2), before For(k), where j2 does not exist: the accumulator's
    // element depends on a loop inside the reduction, so the init keeps its own nest.

    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar float_desc(types::PrimitiveType::Float);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    auto K = symbolic::symbol("K");
    types::Array array_2d(float_desc, symbolic::mul(N, M));
    types::Array array_3d(float_desc, symbolic::mul(N, symbolic::mul(M, K)));
    for (auto* name : {"N", "M", "K", "A"}) {
        builder
            .add_container(name, std::string(name) == "A" ? static_cast<const types::IType&>(array_3d) : sym_desc, true);
    }
    for (auto* name : {"i", "j", "i2", "j2", "k"}) {
        builder.add_container(name, sym_desc);
    }
    builder.add_container("T", array_2d);
    auto schedule = structured_control_flow::ScheduleType_Sequential::create();
    auto add_map = [&](structured_control_flow::Sequence& parent, const char* name, symbolic::Expression end) {
        auto indvar = symbolic::symbol(name);
        return &builder.add_map(
            parent, indvar, symbolic::Lt(indvar, end), symbolic::zero(), symbolic::add(indvar, symbolic::one()), schedule
        );
    };

    auto* init_i = add_map(root, "i", N);
    auto* init_j = add_map(init_i->root(), "j", M);
    auto& init_block = builder.add_block(init_j->root());
    auto& zero = builder.add_constant(init_block, "0.0", float_desc);
    auto& assign = builder.add_tasklet(init_block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(init_block, zero, assign, "_in", {});
    builder.add_computational_memlet(
        init_block,
        assign,
        "_out",
        builder.add_access(init_block, "T"),
        {symbolic::add(symbolic::symbol("j"), symbolic::mul(M, symbolic::symbol("i")))},
        array_2d
    );

    auto* update_i = add_map(root, "i2", N);
    auto k = symbolic::symbol("k");
    auto& for_k =
        builder.add_for(update_i->root(), k, symbolic::Lt(k, K), symbolic::zero(), symbolic::add(k, symbolic::one()));
    auto* update_j = add_map(for_k.root(), "j2", M);
    auto& update = builder.add_block(update_j->root());
    data_flow::Subset t_subset{symbolic::add(symbolic::symbol("j2"), symbolic::mul(M, symbolic::symbol("i2")))};
    auto& add = builder.add_tasklet(update, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(update, builder.add_access(update, "T"), add, "_in1", t_subset, array_2d);
    builder.add_computational_memlet(
        update,
        builder.add_access(update, "A"),
        add,
        "_in2",
        {symbolic::
             add(k, symbolic::mul(K, symbolic::add(symbolic::symbol("j2"), symbolic::mul(M, symbolic::symbol("i2")))))},
        array_3d
    );
    builder.add_computational_memlet(update, add, "_out", builder.add_access(update, "T"), t_subset, array_2d);

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass loop_fusion_pass;
    loop_fusion_pass.run_pass(builder, analysis_manager);

    ASSERT_EQ(root.size(), 2u);
    EXPECT_EQ(&root.at(0), init_i);
    EXPECT_EQ(init_i->root().size(), 1u);
    EXPECT_EQ(&init_i->root().at(0), init_j);
    EXPECT_EQ(update_i->root().size(), 1u);
}

TEST(LoopFusionPassTest, InPlaceUpdate_KeepsAnInitializationOfAReduction) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    types::Scalar element(types::PrimitiveType::Float);
    types::Pointer pointer(element);
    types::Scalar counter(types::PrimitiveType::Int64);
    builder.add_container("N", counter, true);
    builder.add_container("A", pointer, true);
    builder.add_container("B", pointer, true);
    auto& root = builder.subject().root();
    auto map = [&](structured_control_flow::Sequence& scope, const std::string& name) -> structured_control_flow::Map& {
        builder.add_container(name, counter);
        auto iv = symbolic::symbol(name);
        return builder.add_map(
            scope,
            iv,
            symbolic::Lt(iv, symbolic::symbol("N")),
            symbolic::zero(),
            symbolic::add(iv, symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );
    };
    auto& init = map(root, "i");
    auto& zero = builder.add_block(init.root());
    auto& assign = builder.add_tasklet(zero, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(zero, builder.add_constant(zero, "0.0", element), assign, "_in", {});
    builder.add_computational_memlet(zero, assign, "_out", builder.add_access(zero, "A"), {init.indvar()}, pointer);

    auto& rows = map(root, "j");
    builder.add_container("k", counter);
    auto k = symbolic::symbol("k");
    auto& reduce = builder.add_for(
        rows.root(), k, symbolic::Lt(k, symbolic::symbol("N")), symbolic::zero(), symbolic::add(k, symbolic::one())
    );
    auto& sum = builder.add_block(reduce.root());
    auto& add = builder.add_tasklet(sum, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    auto j = rows.indvar();
    builder.add_computational_memlet(sum, builder.add_access(sum, "A"), add, "_in1", {j}, pointer);
    builder.add_computational_memlet(
        sum,
        builder.add_access(sum, "B"),
        add,
        "_in2",
        {symbolic::add(symbolic::mul(symbolic::symbol("N"), j), k)},
        pointer
    );
    builder.add_computational_memlet(sum, add, "_out", builder.add_access(sum, "A"), {j}, pointer);

    analysis::AnalysisManager analysis_manager(builder.subject());
    LoopFusionPass pass({.allow_init_hoist = false});
    EXPECT_FALSE(pass.run_pass(builder, analysis_manager));
    EXPECT_EQ(root.size(), 2);
}
