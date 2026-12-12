#include "sdfg/code_motion/transformations/hoist_allocation.h"

#include <gtest/gtest.h>

#include "compile_and_load.h"
#include "sdfg/analysis/analysis.h"
#include "sdfg/code_motion/passes/loop_invariant_code_motion.h"
#include "sdfg/code_motion/plugin.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/passes/opt_pipeline.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/types/pointer.h"

using namespace sdfg;
using code_motion::transformations::HoistAllocation;

namespace {

struct Program {
    builder::StructuredSDFGBuilder builder{"hoist_allocation", FunctionType_CPU};
    types::Scalar element{types::PrimitiveType::Float};
    types::Pointer pointer{element};
    types::Scalar index{types::PrimitiveType::Int64};
    structured_control_flow::StructuredLoop* loop;
    structured_control_flow::Block* allocation;
    structured_control_flow::Block* release;

    Program(
        symbolic::Expression end = symbolic::integer(4),
        symbolic::Expression size = symbolic::integer(4),
        bool map = false
    ) {
        builder.add_container("i", index);
        builder.add_container("n", index, true);
        builder.add_container("tmp", pointer);
        builder.add_container("alias", pointer);
        builder.add_container("out", pointer, true);
        builder.add_container("input", pointer, true);
        auto i = symbolic::symbol("i");
        auto& root = builder.subject().root();
        if (map) {
            loop = &builder.add_map(
                root,
                i,
                symbolic::Lt(i, end),
                symbolic::zero(),
                symbolic::add(i, symbolic::one()),
                structured_control_flow::ScheduleType_Sequential::create()
            );
        } else {
            loop = &builder.add_for(root, i, symbolic::Lt(i, end), symbolic::zero(), symbolic::add(i, symbolic::one()));
        }
        auto& body = loop->root();
        allocation = &builder.add_block(body);
        auto& malloc = builder.add_library_node<stdlib::MallocNode>(*allocation, DebugInfo(), size);
        builder
            .add_computational_memlet(*allocation, malloc, "_ret", builder.add_access(*allocation, "tmp"), {}, pointer);

        auto& write = builder.add_block(body);
        auto& fill = builder.add_tasklet(write, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(write, builder.add_access(write, "input"), fill, "_in", {i}, pointer);
        builder
            .add_computational_memlet(write, fill, "_out", builder.add_access(write, "tmp"), {symbolic::zero()}, pointer);
        auto& read = builder.add_block(body);
        auto& copy = builder.add_tasklet(read, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder
            .add_computational_memlet(read, builder.add_access(read, "tmp"), copy, "_in", {symbolic::zero()}, pointer);
        builder.add_computational_memlet(read, copy, "_out", builder.add_access(read, "out"), {i}, pointer);

        release = &builder.add_block(body);
        auto& free = builder.add_library_node<stdlib::FreeNode>(*release, DebugInfo());
        builder.add_computational_memlet(*release, builder.add_access(*release, "tmp"), free, "_ptr", {}, pointer);
    }

    bool applies() {
        analysis::AnalysisManager analyses(builder.subject());
        return HoistAllocation(static_cast<structured_control_flow::For&>(*loop), *allocation, *release)
            .can_be_applied(builder, analyses);
    }

    bool run() {
        analysis::AnalysisManager analyses(builder.subject());
        code_motion::LoopInvariantCodeMotion pass;
        return pass.run(builder, analyses);
    }
};

} // namespace

TEST(HoistAllocationTest, LicmReusesBufferAcrossIterations) {
    Program p;
    analysis::AnalysisManager analyses(p.builder.subject());
    auto pipeline = passes::code_motion();
    ASSERT_TRUE(pipeline.run(p.builder, analyses));
    auto& root = p.builder.subject().root();
    ASSERT_EQ(root.size(), 3u);
    EXPECT_EQ(&root.at(0), p.allocation);
    EXPECT_EQ(&root.at(1), p.loop);
    EXPECT_EQ(&root.at(2), p.release);
    EXPECT_FALSE(p.run());
}

TEST(HoistAllocationTest, ReusedBufferProducesTheSameResults) {
    Program before;
    auto original = reinterpret_cast<void (*)(int64_t, float*, float*)>(test::compile_and_load(before.builder));
    Program after;
    ASSERT_TRUE(after.run());
    auto optimized = reinterpret_cast<void (*)(int64_t, float*, float*)>(test::compile_and_load(after.builder));
    float input[] = {2.0f, -3.0f, 4.5f, 9.0f};
    float expected[4] = {}, actual[4] = {};
    original(4, expected, input);
    optimized(4, actual, input);
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(expected[i], input[i]);
        EXPECT_FLOAT_EQ(actual[i], expected[i]);
    }
}

TEST(HoistAllocationTest, HoistsAcrossNestedSequentialLoops) {
    Program p;
    auto& root = p.builder.subject().root();
    p.builder.add_container("j", p.index);
    auto j = symbolic::symbol("j");
    auto& outer = p.builder.add_for_before(
        root, *p.loop, j, symbolic::Lt(j, symbolic::integer(3)), symbolic::zero(), symbolic::add(j, symbolic::one())
    );
    p.builder.move_child(root, root.index(*p.loop), outer.root(), 0);
    ASSERT_TRUE(p.run());
    ASSERT_EQ(root.size(), 3u);
    EXPECT_EQ(&root.at(0), p.allocation);
    EXPECT_EQ(&root.at(1), &outer);
    EXPECT_EQ(&root.at(2), p.release);
}

TEST(HoistAllocationTest, KeepsPossiblyEmptyLoopsAndMaps) {
    Program empty(symbolic::symbol("n"));
    EXPECT_FALSE(empty.applies());
    Program map(symbolic::integer(4), symbolic::integer(4), true);
    EXPECT_FALSE(map.run());
}

TEST(HoistAllocationTest, RequiresInvariantAllocationSize) {
    Program counter(symbolic::integer(4), symbolic::symbol("i"));
    EXPECT_FALSE(counter.applies());
    Program changed(symbolic::integer(4), symbolic::symbol("n"));
    changed.builder.add_assignments(changed.loop->root(), {{symbolic::symbol("n"), symbolic::integer(2)}});
    EXPECT_FALSE(changed.applies());
    Program invariant(symbolic::integer(4), symbolic::symbol("n"));
    EXPECT_TRUE(invariant.applies());

    Program alias(symbolic::integer(4), symbolic::symbol("n"));
    types::Pointer index_pointer(alias.index);
    alias.builder.add_container("size_view", index_pointer);
    auto& reference = alias.builder.add_block_before(alias.builder.subject().root(), *alias.loop);
    alias.builder.add_reference_memlet(
        reference,
        alias.builder.add_access(reference, "n"),
        alias.builder.add_access(reference, "size_view"),
        {},
        alias.index
    );
    auto& write = alias.builder.add_block_before(alias.loop->root(), *alias.allocation);
    auto& assign = alias.builder.add_tasklet(write, data_flow::TaskletCode::assign, "_out", {"_in"});
    alias.builder.add_computational_memlet(
        write, alias.builder.add_constant(write, "8", alias.index), assign, "_in", {}, alias.index
    );
    alias.builder.add_computational_memlet(
        write, assign, "_out", alias.builder.add_access(write, "size_view"), {symbolic::zero()}, index_pointer
    );
    EXPECT_FALSE(alias.applies());
}

TEST(HoistAllocationTest, KeepsEscapingPointersAndEarlyExits) {
    Program escape;
    auto& body = escape.loop->root();
    auto& block = escape.builder.add_block_before(body, *escape.release);
    escape.builder.add_reference_memlet(
        block,
        escape.builder.add_access(block, "tmp"),
        escape.builder.add_access(block, "alias"),
        {symbolic::zero()},
        escape.pointer
    );
    EXPECT_FALSE(escape.applies());

    Program early;
    auto& branch = early.builder.add_if_else(early.loop->root());
    auto& taken = early.builder.add_case(branch, symbolic::Eq(symbolic::symbol("i"), symbolic::one()));
    early.builder.add_break(taken);
    EXPECT_FALSE(early.applies());

    Program continued;
    continued.builder.add_continue(continued.loop->root());
    EXPECT_FALSE(continued.applies());

    Program returned;
    returned.builder.add_return(returned.loop->root(), "");
    EXPECT_FALSE(returned.applies());
}

TEST(HoistAllocationTest, KeepsUsesOutsideTheLifetime) {
    Program p;
    auto& body = p.loop->root();
    auto& block = p.builder.add_block_before(body, *p.allocation);
    auto& copy = p.builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    p.builder
        .add_computational_memlet(block, p.builder.add_access(block, "tmp"), copy, "_in", {symbolic::zero()}, p.pointer);
    p.builder
        .add_computational_memlet(block, copy, "_out", p.builder.add_access(block, "out"), {symbolic::zero()}, p.pointer);
    EXPECT_FALSE(p.applies());

    Program after;
    after.builder
        .add_assignments(after.builder.subject().root(), {{symbolic::symbol("alias"), symbolic::symbol("tmp")}});
    EXPECT_FALSE(after.applies());
}

TEST(HoistAllocationTest, SerializationRoundTrip) {
    Program p;
    nlohmann::json j;
    HoistAllocation(static_cast<structured_control_flow::For&>(*p.loop), *p.allocation, *p.release).to_json(j);
    nlohmann::json again;
    auto context = plugins::Context::global_context();
    code_motion::register_code_motion_plugin(context);
    context.transformation_registry().create(p.builder, j)->to_json(again);
    EXPECT_EQ(j, again);
}
