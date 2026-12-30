#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <nlohmann/json.hpp>
#include <regex>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/math/blas/gemm_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/copy_node.h>
#include <sdfg/data_flow/library_nodes/stdlib/free.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/loops/transformations/loop_tiling.h>
#include <sdfg/passes/expansion/library_node_expansion_pass.h>
#include <sdfg/passes/structured_control_flow/block_fusion.h>
#include <sdfg/passes/structured_control_flow/sequence_fusion.h>
#include <sdfg/reordering/passes/loop_fusion/loop_fusion_pass.h>
#include <sdfg/scheduling/loops/loop_scheduling_pass.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <sdfg/tiles/transformations/local_storage.h>
#include <sdfg/tiles/transformations/software_pipelining.h>
#include <sdfg/visitor/for_each.h>

#include "docc/target/axelera/scheduling/normal_form.h"
#include "testing.h"

using namespace sdfg;
using namespace docc::target::axelera::test;
namespace axelera = docc::target::axelera;

namespace {

/// The module global @p name of @p code, a Python literal JSON can read.
nlohmann::json module_global(const std::string& code, const std::string& name) {
    auto at = code.find("\n" + name + " = ");
    if (at == std::string::npos) {
        return nullptr;
    }
    auto start = at + name.size() + 4;
    return nlohmann::json::parse(code.substr(start, code.find('\n', start) - start));
}

/// Bytes the module @p code moves between the AI cores' L1 and DDR or L2, as docc counted them.
int64_t emitted_bytes(const std::string& code) {
    int64_t bytes = 0;
    for (auto name : {"_docc_dma_bytes", "_docc_l2_bytes"}) {
        auto traffic = module_global(code, name);
        if (traffic.is_null()) {
            continue;
        }
        for (auto& [kind, amount] : traffic.items()) {
            bytes += amount.get<int64_t>();
        }
    }
    return bytes;
}

/// The module for @p sdfg as docc's pipeline makes it from scheduling on, on @p cores cores, staged; the
/// SDFG scheduler and the sched-time mapping change it, e.g. realizing the plan and quantizing its matmuls.
std::string scheduled_module(StructuredSDFG& sdfg, int64_t cores) {
    {
        builder::StructuredSDFGBuilder builder(sdfg);
        Options options;
        options.set(std::string(axelera::NUM_CORES.key), cores);
        sdfg::analysis::AnalysisManager analysis_manager(sdfg, options);
        EXPECT_TRUE(pre_schedule(builder, analysis_manager));
    }
    return axscript_of(sdfg, cores);
}

} // namespace

TEST(AxeleraPlanTest, MovesWhatThePlanPredicts) {
    REQUIRE_PLANNING_SERVER();
    // c = a @ b, 256 x 768 x 768, on four cores. The scheduler plans three programs: a's quantization with the product,
    // each core taking 64 rows of a and all of b's int8 copy, contiguous, where a block of b's columns would move each
    // of its 768 rows as a DMA chunk of its own (Arch::dma_chunk_bytes); b's absmax per column over the four cores its
    // 12 PWORD columns split over; and b's quantization over its rows on all four. The module follows it, reading b
    // twice in contiguous rows rather than once in columns of a chunk per row, and moves exactly what it plans.
    auto sdfg = gemm_node(256, 768, 768);
    lower_contractions(*sdfg);
    auto code = scheduled_module(*sdfg, 4);
    auto plan = module_global(code, "_docc_plan");
    ASSERT_FALSE(plan.is_null()) << code;
    ASSERT_EQ(plan["programs"].size(), 3u) << plan.dump(1);
    EXPECT_EQ(plan["programs"][0]["bytes"], 3944448);
    EXPECT_EQ(plan["programs"][1]["bytes"], 2362368);
    EXPECT_EQ(plan["programs"][2]["bytes"], 2961408);
    EXPECT_EQ(plan["grids"]["c"], nlohmann::json::array({4, 1}));
    EXPECT_EQ(emitted_bytes(code), 9268224) << code;
    EXPECT_EQ(emitted_bytes(code), plan["bytes"].get<int64_t>()) << code;
}

TEST(AxeleraPlanTest, QuantizesRowsFromTheTileTheirAbsmaxRead) {
    REQUIRE_PLANNING_SERVER();
    // c = a @ b, 256 x 768 x 768, on two cores. a's absmax per row and its quantization are one program with the
    // product: each core reads its rows of a once.
    auto sdfg = gemm_node(256, 768, 768);
    lower_contractions(*sdfg);
    auto code = scheduled_module(*sdfg, 2);
    auto plan = module_global(code, "_docc_plan");
    ASSERT_FALSE(plan.is_null()) << code;
    ASSERT_EQ(plan["programs"].size(), 3u) << plan.dump(1);
    EXPECT_TRUE(plan["programs"][0]["outputs"].get<std::vector<std::string>>() == std::vector<std::string>{"c"});
    EXPECT_LE(emitted_bytes(code), plan["bytes"].get<int64_t>()) << code;
}

TEST(AxeleraPlanTest, PlansTheReadsOfTransposedWeights) {
    REQUIRE_PLANNING_SERVER();
    // nn.Linear: c = a @ w^T, 128 x 128 x 128 on two cores.
    auto sdfg = gemm_node(128, 128, 128, "0.0", true);
    lower_contractions(*sdfg);
    auto code = scheduled_module(*sdfg, 2);
    auto plan = module_global(code, "_docc_plan");
    ASSERT_FALSE(plan.is_null()) << code;
    EXPECT_LE(emitted_bytes(code), plan["bytes"].get<int64_t>()) << plan.dump(1) << code;
}

TEST(AxeleraPlanTest, HandsTheTransposerItsSourceInMemory) {
    REQUIRE_PLANNING_SERVER();
    // out = (a @ b)^T, as attention transposes its keys: the transposer reads the product from memory.
    builder::StructuredSDFGBuilder builder("kt", FunctionType_CPU);
    types::Scalar f32(types::PrimitiveType::Float);
    types::Pointer ptr(f32);
    for (auto name : {"a", "b", "out"}) {
        builder.add_container(name, ptr, true);
    }
    builder.add_container("p", ptr);
    auto& root = builder.subject().root();
    add_gemm(builder, builder.add_block(root), 128, 128, 128, "p", "0.0");
    auto& block = builder.add_block(root);
    math::tensor::TensorLayout
        x({sdfg::symbolic::integer(128), sdfg::symbolic::integer(128)}, {sdfg::symbolic::one(), sdfg::symbolic::integer(128)});
    math::tensor::TensorLayout y({sdfg::symbolic::integer(128), sdfg::symbolic::integer(128)});
    auto& copy = builder.add_library_node<math::tensor::TensorCopyNode>(block, DebugInfo(), x, y);
    builder.add_computational_memlet(block, builder.add_access(block, "p"), copy, "X", {}, types::Tensor(f32, x));
    builder.add_computational_memlet(block, builder.add_access(block, "out"), copy, "Y", {}, types::Tensor(f32, y));
    builder.add_return(root, "");
    auto sdfg = builder.move();
    lower_contractions(*sdfg);
    ASSERT_TRUE(map_library_nodes(*sdfg));

    auto code = scheduled_module(*sdfg, 2);
    auto plan = module_global(code, "_docc_plan");
    ASSERT_FALSE(plan.is_null()) << code;
    EXPECT_LE(emitted_bytes(code), plan["bytes"].get<int64_t>()) << plan.dump(1) << code;
}

TEST(AxeleraPlanTest, KeepsTheScalesOfRowsInTheProductsProgram) {
    REQUIRE_PLANNING_SERVER();
    // a's 256 row scales, a PWORD each as the module stores them, stay in L1: on rows of a, a's quantization and the
    // product are one program, which takes a and b's int8 copy and writes c. The plan survives JSON.
    auto sdfg = gemm_node(256, 768, 768);
    lower_contractions(*sdfg);
    auto plan = axelera::analysis::core_plan(plan_cores(axelera::metis(), *sdfg, 4));
    ASSERT_FALSE(plan.programs.empty());
    auto& product = plan.programs.front();
    EXPECT_TRUE(product.outputs.contains("c"));
    EXPECT_TRUE(product.intermediates.contains("_q_scale_a0"));
    EXPECT_TRUE(product.intermediates.contains("_q_a0"));

    auto recorded = axelera::analysis::CorePlan::from_json(plan.to_json());
    EXPECT_EQ(recorded.bytes, plan.bytes);
    ASSERT_EQ(recorded.programs.size(), plan.programs.size());
    EXPECT_EQ(recorded.programs.front().splits, product.splits);
    EXPECT_EQ(recorded.grids.at("_q_p0").row_cores, plan.grids.at("_q_p0").row_cores);
}

TEST(AxeleraPlanTest, RunsTheStepsOfEachMatrixOfABatchTogether) {
    REQUIRE_PLANNING_SERVER();
    // out[b] = a[b] - max per row of a[b] for 3 matrices of 64 x 128 on one and two cores. Each step loops over the
    // matrices; merged, one loop runs both steps for each matrix, which hand each other its row maxima in L1, as the
    // plan keeps them. On two cores each core takes half the rows of every matrix, so the cores' parts interleave.
    for (int64_t cores : {1, 2}) {
        auto sdfg = batched_subtract_row_max(3, 64, 128);
        auto code = scheduled_module(*sdfg, cores);
        auto plan = module_global(code, "_docc_plan");
        ASSERT_FALSE(plan.is_null()) << code;
        EXPECT_EQ(plan["bytes"].get<int64_t>(), 2 * 3 * 64 * 128 * 4) << plan.dump(1);
        EXPECT_EQ(plan["bytes"].get<int64_t>(), emitted_bytes(code)) << cores << " cores\n" << code;
    }
}

TEST(AxeleraPlanTest, ReplaysTheTileLoopsOfACoresProgram) {
    REQUIRE_PLANNING_SERVER();
    // c = a @ b + c, 800 x 230 x 220, on four cores. Each core's program loops over tiles of its rows: its RISC-V
    // replays the loop, whose body is emitted once and copies the tiles at offsets that advance a tile a trip. Its L1
    // buffers stay live through every trip.
    auto sdfg = gemm_node(800, 230, 220, "1.0");
    lower_contractions(*sdfg);
    auto code = scheduled_module(*sdfg, 4);
    auto begin = code.find("A.extern(\"_docc_loop_c0\", 3503034383, 0, 0, ");
    ASSERT_NE(begin, std::string::npos) << code;
    auto end = code.find("A.extern(\"_docc_loop_c0\", 3503034383, 0, 1,", begin);
    ASSERT_NE(end, std::string::npos) << code;
    auto body = code.substr(begin, end - begin);
    std::vector<std::string> copies;
    for (size_t at = 0; (at = body.find("A.extern(\"_docc_tile_copy_c0\"", at)) != std::string::npos; ++at) {
        copies.push_back(body.substr(at, body.find('\n', at) - at));
    }
    ASSERT_FALSE(copies.empty()) << body;
    // Each copy's global offset advances with loop 0's trip: (loop, scale) = (0, a tile's elements).
    std::regex advances(R"(, 0, [1-9][0-9]*, 256, 0, 256, 0\)$)");
    for (auto& copy : copies) {
        EXPECT_TRUE(std::regex_search(copy, advances)) << copy;
    }
    // The body consumes the completion tokens of the datapaths that write its buffers before the end marker.
    EXPECT_NE(body.find("_drain0, id="), std::string::npos) << body;
    auto fence = body.rfind("A.sync(buffers=[daisy_local_storage");
    ASSERT_NE(fence, std::string::npos) << body;
    auto live = body.substr(fence, body.find("])", fence) - fence) + ",";
    // The L1 buffers the core's program allocates before the loop, other than views of them and the trip count's.
    auto region = code.rfind("with A.AICore(core=0)", begin);
    std::istringstream lines(code.substr(region, begin - region));
    for (std::string line; std::getline(lines, line);) {
        auto at = line.find(" = A.alloc_buffer(");
        if (at == std::string::npos || line.find("scope=A.L1") == std::string::npos ||
            line.find("data=") != std::string::npos || line.find("_docc_count") != std::string::npos) {
            continue;
        }
        auto indent = line.find_first_not_of(' ');
        auto buffer = line.substr(indent, at - indent);
        EXPECT_NE(live.find(buffer + ","), std::string::npos) << buffer << " in " << live;
    }
}

TEST(AxeleraPlanTest, PeelsTheRaggedTileOfAReplayedLoop) {
    REQUIRE_PLANNING_SERVER();
    // c = a @ b + c, 200 x 1100 x 1200, on four cores. The product's program loops over tiles of 384 of b's 1100
    // columns: the scheduler peels the last, ragged one (332 columns), and the RISC-V replays the two whole ones.
    auto sdfg = gemm_node(200, 1100, 1200, "1.0");
    lower_contractions(*sdfg);
    auto code = scheduled_module(*sdfg, 4);
    auto copy = code.find("A.extern(\"_docc_tile_copy_c0\", _q_b0, daisy_local_storage__q_b01_c0, 1, ");
    ASSERT_NE(copy, std::string::npos) << code;
    auto line = code.substr(copy, code.find('\n', copy) - copy);
    EXPECT_NE(line.find(", 1200, 384, 1, 0, 1152, 0, 384, "), std::string::npos) << line;
    auto begin = code.rfind("A.extern(\"_docc_loop_c0\"", copy);
    ASSERT_NE(begin, std::string::npos) << code;
    auto number = code.substr(begin, code.find('\n', begin) - begin);
    EXPECT_NE(number.find(", 0, 2, 0, 1, 0, 0, "), std::string::npos) << number;
    auto marker = number.substr(0, number.find(", 0, 2, ")) + ", 1, 2, ";
    auto end = code.find(marker, copy);
    ASSERT_NE(end, std::string::npos) << code;
    auto peeled = code.substr(end, code.find("with A.AICore(", end) - end);
    EXPECT_NE(peeled.find(", 332, "), std::string::npos) << peeled;
}

TEST(AxeleraPlanTest, SpreadsResultsPerRowIntoTheRowsOfAFold) {
    REQUIRE_PLANNING_SERVER();
    // y = (A @ x) @ B, as atax: A @ x reduces each row of A into a PWORD of its own, which the fold of B's rows into
    // its columns reads as the element of each row. The RISC-V spreads them a PWORD (64 floats) apart.
    builder::StructuredSDFGBuilder builder("chain", FunctionType_CPU);
    types::Pointer f32_pointer{types::Scalar(types::PrimitiveType::Float)};
    for (auto name : {"a", "x", "b", "y"}) {
        builder.add_container(name, f32_pointer, true);
    }
    builder.add_container("t", f32_pointer);
    auto& root = builder.subject().root();
    add_gemm(builder, builder.add_block(root), 256, 1, 256, "t", "0.0", false, "1.0", "a", "x");
    add_gemm(builder, builder.add_block(root), 1, 256, 256, "y", "0.0", false, "1.0", "t", "b");
    builder.add_return(root, "");
    auto sdfg = builder.move();
    lower_contractions(*sdfg);
    auto code = scheduled_module(*sdfg, 4);
    auto spread = code.find("A.extern(\"_docc_row_spread\", ");
    ASSERT_NE(spread, std::string::npos) << code;
    auto call = code.substr(spread, code.find('\n', spread) - spread);
    EXPECT_NE(call.find(", 0, 256, 64)"), std::string::npos) << call;
}
