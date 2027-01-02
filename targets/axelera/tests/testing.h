#pragma once

#include <cmath>
#include <cstdlib>
#include <curl/curl.h>
#include <fstream>
#include <functional>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <optional>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/codegen/dispatchers/node_dispatcher_registry.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/math/blas/gemm_node.h>
#include <sdfg/data_flow/library_nodes/math/cmath/cmath_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/copy_node.h>
#include <sdfg/data_flow/library_nodes/stdlib/free.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/fp_math/passes/contraction_precision.h>
#include <sdfg/loops/passes/loop_unroll_pass.h>
#include <sdfg/loops/transformations/loop_tiling.h>
#include <sdfg/passes/expansion/library_node_expansion_pass.h>
#include <sdfg/passes/structured_control_flow/block_fusion.h>
#include <sdfg/passes/structured_control_flow/sequence_fusion.h>
#include <sdfg/plugins/plugins.h>
#include <sdfg/reordering/passes/loop_fusion/loop_fusion_pass.h>
#include <sdfg/scheduling/loops/loop_scheduling_pass.h>
#include <sdfg/serializer/json_serializer.h>
#include <sdfg/structured_control_flow/if_else.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <sdfg/tiles/plugin.h>
#include <sdfg/tiles/transformations/local_storage.h>
#include <sdfg/tiles/transformations/software_pipelining.h>
#include <sdfg/visitor/for_each.h>
#include <sstream>
#include <string>

#include <sdfg/scheduling/sdfg/remote_sdfg_scheduler.h>
#include "docc/target/axelera/analysis/core_plan.h"
#include "docc/target/axelera/analysis/mvm.h"
#include "docc/target/axelera/codegen/code_generator.h"
#include "docc/target/axelera/machine.h"
#include "docc/target/axelera/options.h"
#include "docc/target/axelera/passes/library_node_mapping.h"
#include "docc/target/axelera/plugin.h"
#include "docc/target/axelera/scheduling/loop_scheduler.h"
#include "docc/target/axelera/scheduling/sdfg_scheduler.h"
#include "docc/target/axelera/target.h"

/**
 * @file
 * Builders and pipelines the Axelera target's tests share.
 */

/// The plan of @p sdfg over the L1s of @p cores AI cores of @p target.
inline sdfg::scheduling::SDFGSchedule
plan_cores(const docc::target::axelera::Arch& target, const sdfg::StructuredSDFG& sdfg, int64_t cores) {
    return docc::target::axelera::scheduling::SDFGScheduler().plan(sdfg, target.processor(cores));
}

/// The plan of the SDFG over the cores axelera.num_cores enables, recorded in the SDFG.
inline sdfg::scheduling::SDFGSchedule
plan_program(sdfg::builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    return docc::target::axelera::scheduling::SDFGScheduler()
        .plan_into(builder, analysis_manager)
        .value_or(sdfg::scheduling::SDFGSchedule{});
}

namespace docc::target::axelera::test {

/// The planning server's address (see sdfg::scheduling::planning_rpc_context), if it answers, checked once: the tests
/// that plan skip without one (see REQUIRE_PLANNING_SERVER).
inline const std::optional<std::string>& planning_server() {
    static const std::optional<std::string> server = []() -> std::optional<std::string> {
        auto address = sdfg::scheduling::planning_rpc_context()->get_remote_address();
        auto ping = address.substr(0, address.rfind('/')) + "/ping";
        CURL* curl = curl_easy_init();
        if (!curl) {
            return std::nullopt;
        }
        curl_easy_setopt(curl, CURLOPT_URL, ping.c_str());
        curl_easy_setopt(curl, CURLOPT_NOBODY, 1L);
        curl_easy_setopt(curl, CURLOPT_TIMEOUT, 5L);
        // Any answer counts, if only one asking for the token.
        bool answers = curl_easy_perform(curl) == CURLE_OK;
        curl_easy_cleanup(curl);
        return answers ? std::optional<std::string>(address) : std::nullopt;
    }();
    return server;
}

/// Skips the test unless the planning server answers.
#define REQUIRE_PLANNING_SERVER()                                                                  \
    if (!::docc::target::axelera::test::planning_server()) {                                       \
        GTEST_SKIP() << "no planning server answers (see sdfg::scheduling::planning_rpc_context)"; \
    }

using namespace sdfg;

/// A GEMM node in @p block computing @p c = alpha * a @ b + beta * @p c for float a (m x k), b (k x n); b is stored as
/// its transpose (n x k) if @p b_transposed, as nn.Linear stores its weights.
inline data_flow::LibraryNode& add_gemm(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Block& block,
    int64_t m,
    int64_t n,
    int64_t k,
    const std::string& c,
    const std::string& beta,
    bool b_transposed = false,
    const std::string& alpha = "1.0",
    const std::string& a = "a",
    const std::string& b = "b"
) {
    types::Scalar f32(types::PrimitiveType::Float);
    types::Pointer f32_pointer(f32);
    auto& gemm = builder.add_library_node<math::blas::GEMMNode>(
        block,
        DebugInfo(),
        data_flow::ImplementationType_NONE,
        math::blas::BLAS_Precision::s,
        math::blas::BLAS_Layout::RowMajor,
        math::blas::BLAS_Transpose::No,
        b_transposed ? math::blas::BLAS_Transpose::Trans : math::blas::BLAS_Transpose::No,
        sdfg::symbolic::integer(m),
        sdfg::symbolic::integer(n),
        sdfg::symbolic::integer(k),
        sdfg::symbolic::integer(k),
        sdfg::symbolic::integer(b_transposed ? k : n),
        sdfg::symbolic::integer(n)
    );
    builder.add_computational_memlet(block, builder.add_access(block, a), gemm, "__A", {}, f32_pointer);
    builder.add_computational_memlet(block, builder.add_access(block, b), gemm, "__B", {}, f32_pointer);
    builder.add_computational_memlet(block, builder.add_access(block, c), gemm, "__C", {}, f32_pointer);
    builder.add_computational_memlet(block, builder.add_constant(block, alpha, f32), gemm, "__alpha", {}, f32);
    builder.add_computational_memlet(block, builder.add_constant(block, beta, f32), gemm, "__beta", {}, f32);
    return gemm;
}

/// Lowers the float contractions of @p sdfg as the frontends do for Axelera, with docc's contraction precision @p spec
/// (fp_math::lower_precision with the target's pre-precision mapping), leaving Int8 MatMuls at the top level, where
/// docc's simplify moves the sequences the lowering leaves.
inline void lower_contractions(StructuredSDFG& sdfg, const std::string& spec = "int8") {
    builder::StructuredSDFGBuilder builder(sdfg);
    sdfg::analysis::AnalysisManager analysis_manager(sdfg);
    docc::target::TargetOptions options{.target = "axelera", .category = "", .remote_tuning = false};
    options.contraction_precision = spec;
    fp_math::lower_precision(builder, analysis_manager, options, &axelera::target(), /*widen_floats=*/false);
    sdfg::passes::SequenceFusion().run(builder, analysis_manager);
}

/// Marks the library nodes of @p sdfg the target runs itself, as its expand-time mapping does (see
/// passes::LibraryNodeMappingPass).
inline bool map_library_nodes(StructuredSDFG& sdfg) {
    builder::StructuredSDFGBuilder builder(sdfg);
    sdfg::analysis::AnalysisManager analysis_manager(sdfg);
    return axelera::passes::LibraryNodeMappingPass().run_pass(builder, analysis_manager);
}

/// c = alpha * a @ b + beta * c as a GEMM node, as the frontends emit `@` and nn.Linear.
inline std::unique_ptr<StructuredSDFG> gemm_node(
    int64_t m,
    int64_t n,
    int64_t k,
    const std::string& beta = "0.0",
    bool b_transposed = false,
    const std::string& alpha = "1.0"
) {
    builder::StructuredSDFGBuilder builder("mm", FunctionType_CPU);
    types::Pointer f32_pointer{types::Scalar(types::PrimitiveType::Float)};
    for (auto name : {"a", "b", "c"}) {
        builder.add_container(name, f32_pointer, true);
    }
    add_gemm(builder, builder.add_block(builder.subject().root()), m, n, k, "c", beta, b_transposed, alpha);
    builder.add_return(builder.subject().root(), "");
    return builder.move();
}

/// Puts the quantization's maps and reductions on datapaths, split over @p cores.
inline void schedule_datapaths(StructuredSDFG& sdfg, int64_t cores) {
    builder::StructuredSDFGBuilder builder(sdfg);
    Options options;
    options.set(std::string(axelera::NUM_CORES.key), cores);
    sdfg::analysis::AnalysisManager analysis_manager(sdfg, options);
    axelera::scheduling::LoopScheduler scheduler({.l2_handoffs = false});
    sdfg::scheduling::loops::LoopSchedulingPass pass({&scheduler}, nullptr);
    pass.run(builder, analysis_manager);
}

inline std::string axscript_of(StructuredSDFG& sdfg, int64_t cores = 1) {
    schedule_datapaths(sdfg, cores);
    sdfg::analysis::AnalysisManager analysis_manager(sdfg);
    auto instrumentation_plan = sdfg::codegen::InstrumentationPlan::none(sdfg);
    auto arg_capture_plan = sdfg::codegen::ArgCapturePlan::none(sdfg);
    axelera::codegen::AxScriptCodeGenerator generator(sdfg, analysis_manager, *instrumentation_plan, *arg_capture_plan);
    generator.generate();
    std::ostringstream out;
    generator.emit_main_source(out, "");
    // Lets alto and the SDK interpreter check the generated modules outside the test.
    if (auto directory = std::getenv("DOCC_AXSCRIPT_DUMP")) {
        auto test = testing::UnitTest::GetInstance()->current_test_info()->name();
        std::ofstream(std::string(directory) + "/" + test + ".py") << out.str();
    }
    return out.str();
}

/// rotate_half per head: out[h][t][j] = j < 32 ? -in[t][64h + 32 + j] : in[t][64h + j - 32], two heads of 64 over
/// 128 tokens. The halves of a head are half a PWORD each.
inline std::unique_ptr<StructuredSDFG> rotate_half() {
    builder::StructuredSDFGBuilder builder("rotate_half", FunctionType_CPU);
    types::Scalar f32(types::PrimitiveType::Float);
    types::Pointer ptr(f32);
    builder.add_container("in", ptr, true);
    builder.add_container("out", ptr, true);
    auto add_map = [&](structured_control_flow::Sequence& scope, const std::string& name, int64_t extent) -> auto& {
        builder.add_container(name, types::Scalar(types::PrimitiveType::Int64));
        auto indvar = sdfg::symbolic::symbol(name);
        return builder.add_map(
            scope,
            indvar,
            sdfg::symbolic::Lt(indvar, sdfg::symbolic::integer(extent)),
            sdfg::symbolic::zero(),
            sdfg::symbolic::add(indvar, sdfg::symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );
    };
    auto& heads = add_map(builder.subject().root(), "h", 2);
    auto& tokens = add_map(heads.root(), "t", 128);
    auto& lanes = add_map(tokens.root(), "j", 64);
    auto h = heads.indvar();
    auto t = tokens.indvar();
    auto j = lanes.indvar();
    auto written =
        sdfg::symbolic::add(sdfg::symbolic::add(sdfg::symbolic::mul(sdfg::symbolic::integer(8192), h), sdfg::symbolic::mul(sdfg::symbolic::integer(64), t)), j);
    auto row = sdfg::symbolic::add(sdfg::symbolic::mul(sdfg::symbolic::integer(128), t), sdfg::symbolic::mul(sdfg::symbolic::integer(64), h));
    auto& branches = builder.add_if_else(lanes.root());
    auto& low = builder.add_case(branches, sdfg::symbolic::Lt(j, sdfg::symbolic::integer(32)));
    auto& negate = builder.add_block(low);
    auto& negation = builder.add_tasklet(negate, data_flow::TaskletCode::fp_neg, "_out", {"_in"});
    builder.add_computational_memlet(
        negate,
        builder.add_access(negate, "in"),
        negation,
        "_in",
        {sdfg::symbolic::add(row, sdfg::symbolic::add(j, sdfg::symbolic::integer(32)))},
        ptr
    );
    builder.add_computational_memlet(negate, negation, "_out", builder.add_access(negate, "out"), {written}, ptr);
    auto& high = builder.add_case(branches, sdfg::symbolic::Le(sdfg::symbolic::integer(32), j));
    auto& copy = builder.add_block(high);
    auto& assignment = builder.add_tasklet(copy, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(
        copy,
        builder.add_access(copy, "in"),
        assignment,
        "_in",
        {sdfg::symbolic::add(row, sdfg::symbolic::sub(j, sdfg::symbolic::integer(32)))},
        ptr
    );
    builder.add_computational_memlet(copy, assignment, "_out", builder.add_access(copy, "out"), {written}, ptr);
    builder.add_return(builder.subject().root(), "");
    return builder.move();
}

/// What the target runs before docc's loop scheduling: its unrolling and SDFG scheduler.
inline bool pre_schedule(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    auto& scheduling = axelera::target().scheduling;
    bool applied = sdfg::loops::LoopUnrollPass(scheduling.unroll, scheduling.max_unroll).run(builder, analysis_manager);
    return axelera::scheduling::SDFGScheduler().schedule(builder, analysis_manager) || applied;
}

/// Maps over b0 < @p extents[0], b1 < @p extents[1], ... nested in the root, as around the nests of batched operations.
/// @return the innermost body and the linear index of its iteration
inline std::pair<structured_control_flow::Sequence*, sdfg::symbolic::Expression>
batch_maps(builder::StructuredSDFGBuilder& builder, const std::vector<int64_t>& extents) {
    auto* scope = &builder.subject().root();
    sdfg::symbolic::Expression index = sdfg::symbolic::zero();
    for (size_t k = 0; k < extents.size(); ++k) {
        auto name = "b" + std::to_string(k);
        builder.add_container(name, types::Scalar(types::PrimitiveType::Int64));
        auto b = sdfg::symbolic::symbol(name);
        scope = &builder
                     .add_map(
                         *scope,
                         b,
                         sdfg::symbolic::Lt(b, sdfg::symbolic::integer(extents[k])),
                         sdfg::symbolic::zero(),
                         sdfg::symbolic::add(b, sdfg::symbolic::one()),
                         structured_control_flow::ScheduleType_Sequential::create()
                     )
                     .root();
        index = sdfg::symbolic::add(sdfg::symbolic::mul(index, sdfg::symbolic::integer(extents[k])), b);
    }
    return {scope, sdfg::symbolic::expand(index)};
}

/// out[b] = a[b] - the largest element of each row of a[b], for @p batch row-major @p rows x @p columns matrices, as
/// fusion leaves it: one map over the rows of each matrix with the reduction and the subtraction.
inline std::unique_ptr<StructuredSDFG> batched_subtract_row_max(int64_t batch, int64_t rows, int64_t columns) {
    builder::StructuredSDFGBuilder builder("bsub", FunctionType_CPU);
    types::Scalar f32(types::PrimitiveType::Float);
    types::Pointer ptr(f32);
    builder.add_container("a", ptr, true);
    builder.add_container("out", ptr, true);
    builder.add_container("acc", f32);
    auto map_over = [&](structured_control_flow::Sequence& scope,
                        const std::string& name,
                        int64_t count) -> structured_control_flow::Map& {
        builder.add_container(name, types::Scalar(types::PrimitiveType::Int64));
        auto indvar = sdfg::symbolic::symbol(name);
        return builder.add_map(
            scope,
            indvar,
            sdfg::symbolic::Lt(indvar, sdfg::symbolic::integer(count)),
            sdfg::symbolic::zero(),
            sdfg::symbolic::add(indvar, sdfg::symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );
    };
    auto& row = map_over(*batch_maps(builder, {batch}).first, "x", rows).root();
    auto& init = builder.add_block(row);
    auto& set = builder.add_tasklet(init, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(init, builder.add_constant(init, "-inf", f32), set, "_in", {}, f32);
    builder.add_computational_memlet(init, set, "_out", builder.add_access(init, "acc"), {}, f32);

    builder.add_container("y", types::Scalar(types::PrimitiveType::Int64));
    auto y = sdfg::symbolic::symbol("y");
    auto& reduce = builder.add_reduce(
        row,
        y,
        sdfg::symbolic::Lt(y, sdfg::symbolic::integer(columns)),
        sdfg::symbolic::zero(),
        sdfg::symbolic::add(y, sdfg::symbolic::one()),
        {{structured_control_flow::ReductionOperation::Max, "acc"}},
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto element = [&](const char* column) {
        return sdfg::symbolic::
            add(sdfg::symbolic::
                    add(sdfg::symbolic::mul(sdfg::symbolic::symbol("b0"), sdfg::symbolic::integer(rows * columns)),
                        sdfg::symbolic::mul(sdfg::symbolic::symbol("x"), sdfg::symbolic::integer(columns))),
                sdfg::symbolic::symbol(column));
    };
    auto& body = builder.add_block(reduce.root());
    auto& max = builder.add_library_node<
        math::cmath::CMathNode>(body, DebugInfo(), math::cmath::CMathFunction::fmax, types::PrimitiveType::Float);
    builder.add_computational_memlet(body, builder.add_access(body, "acc"), max, "_in1", {}, f32);
    builder.add_computational_memlet(body, builder.add_access(body, "a"), max, "_in2", {element("y")}, ptr);
    builder.add_computational_memlet(body, max, "_out", builder.add_access(body, "acc"), {}, f32);

    auto& block = builder.add_block(map_over(row, "j", columns).root());
    auto& subtract = builder.add_tasklet(block, data_flow::TaskletCode::fp_sub, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, builder.add_access(block, "a"), subtract, "_in1", {element("j")}, ptr);
    builder.add_computational_memlet(block, builder.add_access(block, "acc"), subtract, "_in2", {}, f32);
    builder.add_computational_memlet(block, subtract, "_out", builder.add_access(block, "out"), {element("j")}, ptr);
    builder.add_return(builder.subject().root(), "");
    return builder.move();
}

} // namespace docc::target::axelera::test
