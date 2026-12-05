#include "sdfg/passes/loop_allocation_hoisting_pass.h"

#include <gtest/gtest.h>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/for.h"
#include "sdfg/symbolic/symbolic.h"

using namespace sdfg;

namespace {

/// A loop whose body allocates `tmp` of @p size bytes, writes it, copies it to `out[i]` and frees it.
struct Program {
    builder::StructuredSDFGBuilder builder{"sdfg_loop_allocation", FunctionType_CPU};
    structured_control_flow::For* loop = nullptr;

    explicit Program(const symbolic::Expression& size) {
        auto& sdfg = builder.subject();
        types::Scalar element(types::PrimitiveType::Float);
        types::Pointer pointer(element);
        builder.add_container("out", pointer, true);
        builder.add_container("tmp", pointer);
        builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
        auto i = symbolic::symbol("i");
        loop = &builder.add_for(
            sdfg.root(), i, symbolic::Lt(i, symbolic::integer(4)), symbolic::zero(), symbolic::add(i, symbolic::one())
        );
        auto& body = loop->root();

        auto& allocation = builder.add_block(body);
        auto& malloc = builder.add_library_node<stdlib::MallocNode>(allocation, DebugInfo(), size);
        builder.add_computational_memlet(
            allocation, malloc, "_ret", builder.add_access(allocation, "tmp"), {}, sdfg.type("tmp")
        );

        auto& write = builder.add_block(body);
        auto& zero = builder.add_constant(write, "0.0", element);
        auto& fill = builder.add_tasklet(write, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(write, zero, fill, "_in", {});
        builder.add_computational_memlet(write, fill, "_out", builder.add_access(write, "tmp"), {symbolic::zero()});

        auto& read = builder.add_block(body);
        auto& copy = builder.add_tasklet(read, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(read, builder.add_access(read, "tmp"), copy, "_in", {symbolic::zero()});
        builder.add_computational_memlet(read, copy, "_out", builder.add_access(read, "out"), {i});

        auto& release = builder.add_block(body);
        auto& free = builder.add_library_node<stdlib::FreeNode>(release, DebugInfo());
        builder
            .add_computational_memlet(release, builder.add_access(release, "tmp"), free, "_ptr", {}, sdfg.type("tmp"));
    }

    bool run() {
        analysis::AnalysisManager analysis_manager(builder.subject());
        passes::LoopAllocationHoistingPass pass;
        return pass.run(builder, analysis_manager);
    }
};

} // namespace

TEST(LoopAllocationHoistingPassTest, AllocatesAConstantBufferOnceAroundTheLoop) {
    Program program(symbolic::integer(4));
    EXPECT_TRUE(program.run());

    auto& root = program.builder.subject().root();
    ASSERT_EQ(root.size(), 3u);
    EXPECT_EQ(&root.at(1), program.loop);
    auto& before = dynamic_cast<structured_control_flow::Block&>(root.at(0));
    auto& after = dynamic_cast<structured_control_flow::Block&>(root.at(2));
    EXPECT_NE(dynamic_cast<stdlib::MallocNode*>(*before.dataflow().library_nodes().begin()), nullptr);
    EXPECT_NE(dynamic_cast<stdlib::FreeNode*>(*after.dataflow().library_nodes().begin()), nullptr);
    EXPECT_EQ(program.loop->root().size(), 2u);
}

TEST(LoopAllocationHoistingPassTest, KeepsAnAllocationWhoseSizeDependsOnTheCounter) {
    Program program(symbolic::mul(symbolic::symbol("i"), symbolic::integer(4)));
    EXPECT_FALSE(program.run());
    EXPECT_EQ(program.builder.subject().root().size(), 1u);
    EXPECT_EQ(program.loop->root().size(), 4u);
}

TEST(LoopAllocationHoistingPassTest, AllocatesABufferOnceAroundNestedLoops) {
    Program program(symbolic::integer(4));
    auto& builder = program.builder;
    auto& root = builder.subject().root();
    builder.add_container("j", types::Scalar(types::PrimitiveType::Int64));
    auto j = symbolic::symbol("j");
    auto& outer = builder.add_for_before(
        root,
        *program.loop,
        j,
        symbolic::Lt(j, symbolic::integer(3)),
        symbolic::zero(),
        symbolic::add(j, symbolic::one())
    );
    builder.move_child(root, root.index(*program.loop), outer.root(), 0);

    EXPECT_TRUE(program.run());
    ASSERT_EQ(root.size(), 3u);
    EXPECT_EQ(&root.at(1), &outer);
    EXPECT_EQ(outer.root().size(), 1u);
    EXPECT_EQ(program.loop->root().size(), 2u);
}
