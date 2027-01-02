#include "docc/target/axelera/transformations/axelera_transform.h"

#include <gtest/gtest.h>

#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/transformations/recorder.h>
#include <sdfg/types/pointer.h>
#include <sdfg/types/scalar.h>

#include "docc/target/axelera/analysis/stencils.h"
#include "docc/target/axelera/legality/stencil.h"
#include "docc/target/axelera/plugin.h"
#include "docc/target/axelera/scheduling/loop_scheduler.h"

using namespace sdfg;
using docc::target::axelera::Level;
using docc::target::axelera::ScheduleType_Axelera;
using docc::target::axelera::transformations::AxeleraTransform;

namespace {

/// out[stride * i] = a[i] + b[i] for i < n.
structured_control_flow::Map& vector_add(builder::StructuredSDFGBuilder& builder, int64_t n, int64_t stride = 1) {
    types::Scalar f32(types::PrimitiveType::Float);
    types::Pointer ptr(f32);
    for (auto name : {"a", "b", "out"}) {
        builder.add_container(name, ptr, true);
    }
    builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
    auto i = sdfg::symbolic::symbol("i");
    auto& map = builder.add_map(
        builder.subject().root(),
        i,
        sdfg::symbolic::Lt(i, sdfg::symbolic::integer(n)),
        sdfg::symbolic::zero(),
        sdfg::symbolic::add(i, sdfg::symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block = builder.add_block(map.root());
    auto& add = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, builder.add_access(block, "a"), add, "_in1", {i}, ptr);
    builder.add_computational_memlet(block, builder.add_access(block, "b"), add, "_in2", {i}, ptr);
    builder.add_computational_memlet(
        block, add, "_out", builder.add_access(block, "out"), {sdfg::symbolic::mul(sdfg::symbolic::integer(stride), i)}, ptr
    );
    return map;
}


/// out[64 i + j] = in[128 i + j] + in[128 i + j + 1] + in[128 (i + 1) + j] for i, j < 64: a neighborhood whose shifted
/// reads are not aligned to PWORDs.
structured_control_flow::Map& three_point(builder::StructuredSDFGBuilder& builder) {
    types::Scalar f32(types::PrimitiveType::Float);
    types::Pointer ptr(f32);
    builder.add_container("in", ptr, true);
    builder.add_container("out", ptr, true);
    for (auto name : {"i", "j"}) {
        builder.add_container(name, types::Scalar(types::PrimitiveType::Int64));
    }
    auto loop = [&](structured_control_flow::Sequence& parent, const char* name) -> structured_control_flow::Map& {
        auto v = sdfg::symbolic::symbol(name);
        return builder.add_map(
            parent,
            v,
            sdfg::symbolic::Lt(v, sdfg::symbolic::integer(64)),
            sdfg::symbolic::zero(),
            sdfg::symbolic::add(v, sdfg::symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );
    };
    auto& rows = loop(builder.subject().root(), "i");
    auto& columns = loop(rows.root(), "j");
    auto i = sdfg::symbolic::symbol("i");
    auto j = sdfg::symbolic::symbol("j");
    auto at = [&](int64_t row, int64_t column) {
        return sdfg::symbolic::
            add(sdfg::symbolic::mul(sdfg::symbolic::integer(128), sdfg::symbolic::add(i, sdfg::symbolic::integer(row))),
                sdfg::symbolic::add(j, sdfg::symbolic::integer(column)));
    };
    auto& block = builder.add_block(columns.root());
    auto& first = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, builder.add_access(block, "in"), first, "_in1", {at(0, 0)}, ptr);
    builder.add_computational_memlet(block, builder.add_access(block, "in"), first, "_in2", {at(0, 1)}, ptr);
    builder.add_container("t", f32);
    auto& t = builder.add_access(block, "t");
    builder.add_computational_memlet(block, first, "_out", t, {}, f32);
    auto& second = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, t, second, "_in1", {}, f32);
    builder.add_computational_memlet(block, builder.add_access(block, "in"), second, "_in2", {at(1, 0)}, ptr);
    builder.add_computational_memlet(
        block,
        second,
        "_out",
        builder.add_access(block, "out"),
        {sdfg::symbolic::add(sdfg::symbolic::mul(sdfg::symbolic::integer(64), i), j)},
        ptr
    );
    return rows;
}

} // namespace

TEST(AxeleraTransformTest, SplitsTheLanesOverCoresIntoStreamsOfPwords) {
    builder::StructuredSDFGBuilder builder("vector_add", FunctionType_CPU);
    // 128 PWORDs per core, the least a core takes by default.
    auto& map = vector_add(builder, 2 * 128 * 64);
    analysis::AnalysisManager analysis_manager(builder.subject());

    nlohmann::json j;
    AxeleraTransform(map, 2).to_json(j);
    auto transform = AxeleraTransform::from_json(builder, j);
    EXPECT_EQ(transform.name(), "AxeleraTransform");
    ASSERT_TRUE(transform.can_be_applied(builder, analysis_manager));
    transform.apply(builder, analysis_manager);

    // A loop over the two cores' chunks, each streamed PWORD by PWORD.
    auto& root = builder.subject().root();
    ASSERT_EQ(root.size(), 1u);
    auto* cores = dynamic_cast<structured_control_flow::Map*>(&root.at(0));
    ASSERT_NE(cores, nullptr);
    EXPECT_TRUE(ScheduleType_Axelera::is(cores->schedule_type(), Level::Core));
    EXPECT_EQ(ScheduleType_Axelera::num_cores(cores->schedule_type()), 2);
    auto* stream = dynamic_cast<structured_control_flow::Map*>(&cores->root().at(0));
    ASSERT_NE(stream, nullptr);
    EXPECT_TRUE(ScheduleType_Axelera::is(stream->schedule_type(), Level::Stream));
    auto* lanes = dynamic_cast<structured_control_flow::Map*>(&stream->root().at(0));
    ASSERT_NE(lanes, nullptr);
    EXPECT_TRUE(ScheduleType_Axelera::is(lanes->schedule_type(), Level::Lane));
}

TEST(AxeleraTransformTest, RejectsLanesThatAreNotConsecutiveElements) {
    builder::StructuredSDFGBuilder builder("strided_add", FunctionType_CPU);
    auto& map = vector_add(builder, 256, 2);
    analysis::AnalysisManager analysis_manager(builder.subject());
    EXPECT_FALSE(AxeleraTransform(map, 1).can_be_applied(builder, analysis_manager));
}

TEST(AxeleraTransformTest, TheLoopSchedulerRecordsIt) {
    builder::StructuredSDFGBuilder builder("vector_add", FunctionType_CPU);
    auto& map = vector_add(builder, 256);
    analysis::AnalysisManager analysis_manager(builder.subject());
    docc::target::axelera::scheduling::LoopScheduler scheduler;
    transformations::Recorder recorder;
    scheduler.set_recorder(&recorder);
    ASSERT_TRUE(scheduler.can_apply_schedule(builder, analysis_manager, map, false));
    scheduler.apply_schedule(builder, analysis_manager, map, false);

    auto history = recorder.get_history();
    ASSERT_EQ(history.size(), 1);
    EXPECT_EQ(history[0]["transformation_type"], "AxeleraTransform");
    EXPECT_EQ(history[0]["parameters"]["cores"], 1);
}

TEST(AxeleraTransformTest, RunsANeighborhoodOnlyInAProgramThatStagesItsArrays) {
    // The halo schedule runs on the arrays a program stages in L1 (see SDFGScheduler::realize), not on its own.
    builder::StructuredSDFGBuilder builder("three_point", FunctionType_CPU);
    auto& map = three_point(builder);
    analysis::AnalysisManager analysis_manager(builder.subject());
    EXPECT_EQ(docc::target::axelera::legality::stencil_obstacle(builder.subject(), analysis_manager, map), "");
    AxeleraTransform transform(map, 4);
    ASSERT_TRUE(transform.can_be_applied(builder, analysis_manager));
    try {
        transform.apply(builder, analysis_manager);
        FAIL() << "a stencil outside a program ran";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("outside a program that stages its arrays"), std::string::npos)
            << error.what();
    }
}

TEST(AxeleraTransformTest, AnAlignedRowIsNoNeighborhood) {
    builder::StructuredSDFGBuilder builder("vector_add", FunctionType_CPU);
    auto& map = vector_add(builder, 256);
    analysis::AnalysisManager analysis_manager(builder.subject());
    EXPECT_NE(docc::target::axelera::legality::stencil_obstacle(builder.subject(), analysis_manager, map), "");
}
