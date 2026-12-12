#include <gtest/gtest.h>

#include "sdfg/code_motion/passes/common_branch_code_motion.h"
#include "sdfg/code_motion/passes/loop_invariant_code_motion.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/data_flow/library_nodes/stdlib/memset.h"
#include "sdfg/structured_control_flow/for.h"
#include "sdfg/structured_control_flow/if_else.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"

using namespace sdfg;

namespace {

struct LoopProgram {
    builder::StructuredSDFGBuilder builder{"motion", FunctionType_CPU};
    types::Scalar element{types::PrimitiveType::Double};
    types::Scalar index{types::PrimitiveType::Int64};
    types::Pointer pointer{element};
    structured_control_flow::StructuredLoop* loop;

    explicit LoopProgram(symbolic::Expression end = symbolic::integer(8), bool alias = false, bool map = false) {
        builder.add_container("i", index);
        builder.add_container("N", index, true);
        builder.add_container("w", element);
        builder.add_container("A", pointer, true);
        builder.add_container("B", pointer, true);
        builder.add_container("V", pointer);
        auto& root = builder.subject().root();
        if (alias) {
            auto& block = builder.add_block(root);
            auto& source = builder.add_access(block, "A");
            auto& view = builder.add_access(block, "V");
            builder.add_reference_memlet(block, source, view, {symbolic::zero()}, pointer);
        }
        auto i = symbolic::symbol("i");
        auto condition = symbolic::Lt(i, end);
        auto update = symbolic::add(i, symbolic::one());
        if (map) {
            loop = &builder.add_map(
                root, i, condition, symbolic::zero(), update, structured_control_flow::ScheduleType_Sequential::create()
            );
        } else {
            loop = &builder.add_for(root, i, condition, symbolic::zero(), update);
        }
    }

    structured_control_flow::Block&
    assign(const std::string& source, data_flow::Subset from, const std::string& target, data_flow::Subset to) {
        auto& block = builder.add_block(loop->root());
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        const types::IType& source_type = from.empty() ? static_cast<const types::IType&>(element) : pointer;
        const types::IType& target_type = to.empty() ? static_cast<const types::IType&>(element) : pointer;
        builder.add_computational_memlet(block, builder.add_access(block, source), tasklet, "_in", from, source_type);
        builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, target), to, target_type);
        return block;
    }
};

struct BranchProgram {
    builder::StructuredSDFGBuilder builder{"branch", FunctionType_CPU};
    types::Scalar scalar{types::PrimitiveType::Int64};
    types::Pointer pointer{scalar};
    structured_control_flow::IfElse& branch;
    structured_control_flow::Sequence& yes;
    structured_control_flow::Sequence& no;

    BranchProgram()
        : branch(builder.add_if_else(builder.subject().root())),
          yes(builder.add_case(branch, symbolic::Gt(symbolic::symbol("x"), symbolic::zero()))),
          no(builder.add_case(branch, symbolic::Le(symbolic::symbol("x"), symbolic::zero()))) {
        builder.add_container("x", scalar, true);
        builder.add_container("y", scalar);
        builder.add_container("z", scalar);
        builder.add_container("A", pointer, true);
    }

    structured_control_flow::AssignmentBlock&
    assign(structured_control_flow::Sequence& body, const std::string& name, int value) {
        return builder.add_assignments(body, {{symbolic::symbol(name), symbolic::integer(value)}});
    }

    bool run() {
        analysis::AnalysisManager analysis_manager(builder.subject());
        code_motion::CommonBranchCodeMotion pass;
        return pass.run(builder, analysis_manager);
    }
};

} // namespace

TEST(LoopInvariantCodeMotionTest, FindsInvariantAwayFromBoundary) {
    LoopProgram p;
    auto i = symbolic::symbol("i");
    p.assign("A", {i}, "B", {i});
    auto& invariant = p.assign("A", {symbolic::zero()}, "w", {});
    p.assign("w", {}, "B", {i});
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    code_motion::LoopInvariantCodeMotion pass;
    ASSERT_TRUE(pass.run(p.builder, analysis_manager));
    ASSERT_EQ(p.builder.subject().root().size(), 2);
    EXPECT_EQ(&p.builder.subject().root().at(0), &invariant);
    EXPECT_FALSE(pass.run(p.builder, analysis_manager));
}

TEST(LoopInvariantCodeMotionTest, LeavesPossiblyEmptyLoopAlone) {
    LoopProgram p(symbolic::symbol("N"));
    p.assign("A", {symbolic::zero()}, "w", {});
    p.assign("w", {}, "B", {symbolic::symbol("i")});
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    code_motion::LoopInvariantCodeMotion pass;
    EXPECT_FALSE(pass.run(p.builder, analysis_manager));
}

TEST(LoopInvariantCodeMotionTest, HoistsFromMap) {
    LoopProgram p(symbolic::integer(8), false, true);
    auto& invariant = p.assign("A", {symbolic::zero()}, "w", {});
    p.assign("w", {}, "B", {symbolic::symbol("i")});
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    code_motion::LoopInvariantCodeMotion pass;
    ASSERT_TRUE(pass.run(p.builder, analysis_manager));
    EXPECT_EQ(&p.builder.subject().root().at(0), &invariant);
}

TEST(LoopInvariantCodeMotionTest, HoistsInvariantAssignments) {
    LoopProgram p;
    p.builder.add_container("s", p.index);
    auto& invariant = p.builder.add_assignments(
        p.loop->root(), {{symbolic::symbol("s"), symbolic::add(symbolic::symbol("N"), symbolic::one())}}
    );
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    code_motion::LoopInvariantCodeMotion pass;
    ASSERT_TRUE(pass.run(p.builder, analysis_manager));
    EXPECT_EQ(&p.builder.subject().root().at(0), &invariant);
}

TEST(LoopInvariantCodeMotionTest, KeepsWritesToTheLoopBound) {
    builder::StructuredSDFGBuilder builder("bound", FunctionType_CPU);
    types::Scalar index(types::PrimitiveType::Int64);
    builder.add_container("i", index);
    builder.add_container("N", index, true);
    auto i = symbolic::symbol("i");
    auto n = symbolic::symbol("N");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::add(n, symbolic::integer(8))),
        n,
        symbolic::add(i, symbolic::one())
    );
    ASSERT_TRUE(symbolic::eq(loop.num_iterations(), symbolic::integer(8)));
    builder.add_assignments(loop.root(), {{n, symbolic::integer(1)}});
    analysis::AnalysisManager analysis_manager(builder.subject());
    code_motion::LoopInvariantCodeMotion pass;
    EXPECT_FALSE(pass.run(builder, analysis_manager));
}

TEST(LoopInvariantCodeMotionTest, LeavesLocallyAliasedAccessesAlone) {
    LoopProgram p(symbolic::integer(8), true);
    p.assign("A", {symbolic::zero()}, "w", {});
    p.assign("B", {symbolic::symbol("i")}, "V", {symbolic::symbol("i")});
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    code_motion::LoopInvariantCodeMotion pass;
    EXPECT_FALSE(pass.run(p.builder, analysis_manager));
}

TEST(LoopInvariantCodeMotionTest, DoesNotCollapseAllocations) {
    LoopProgram p;
    auto& block = p.builder.add_block(p.loop->root());
    auto& allocation = p.builder.add_library_node<stdlib::MallocNode>(block, DebugInfo(), symbolic::integer(64));
    p.builder.add_computational_memlet(block, allocation, "_ret", p.builder.add_access(block, "V"), {}, p.pointer);
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    code_motion::LoopInvariantCodeMotion pass;
    EXPECT_FALSE(pass.run(p.builder, analysis_manager));
}

TEST(CommonBranchCodeMotionTest, FactorsCommonPrefixAndSuffix) {
    BranchProgram p;
    auto& prefix = p.assign(p.yes, "y", 1);
    p.assign(p.no, "y", 1);
    p.assign(p.yes, "z", 2);
    p.assign(p.no, "z", 3);
    auto& suffix = p.assign(p.yes, "y", 4);
    p.assign(p.no, "y", 4);
    ASSERT_TRUE(p.run());
    auto& root = p.builder.subject().root();
    ASSERT_EQ(root.size(), 3);
    EXPECT_EQ(&root.at(0), &prefix);
    EXPECT_EQ(&root.at(2), &suffix);
    EXPECT_EQ(p.yes.size(), 1);
    EXPECT_EQ(p.no.size(), 1);
    EXPECT_FALSE(p.run());
}

TEST(CommonBranchCodeMotionTest, DoesNotMoveWriteBeforeCondition) {
    BranchProgram p;
    p.assign(p.yes, "x", 1);
    p.assign(p.no, "x", 1);
    p.assign(p.yes, "z", 2);
    p.assign(p.no, "z", 3);
    EXPECT_FALSE(p.run());
}

TEST(CommonBranchCodeMotionTest, DoesNotMoveAliasedWriteBeforeCondition) {
    BranchProgram p;
    p.builder.add_container("view", p.pointer);
    auto& reference = p.builder.add_block_before(p.builder.subject().root(), p.branch);
    p.builder.add_reference_memlet(
        reference, p.builder.add_access(reference, "x"), p.builder.add_access(reference, "view"), {}, p.scalar
    );
    auto write = [&](structured_control_flow::Sequence& body) {
        auto& block = p.builder.add_block(body);
        auto& tasklet = p.builder.add_tasklet(block, data_flow::assign, "_out", {"_in"});
        p.builder
            .add_computational_memlet(block, p.builder.add_constant(block, "1", p.scalar), tasklet, "_in", {}, p.scalar);
        p.builder.add_computational_memlet(
            block, tasklet, "_out", p.builder.add_access(block, "view"), {symbolic::zero()}, p.pointer
        );
    };
    write(p.yes);
    write(p.no);
    p.assign(p.yes, "z", 2);
    p.assign(p.no, "z", 3);
    EXPECT_FALSE(p.run());
}

TEST(CommonBranchCodeMotionTest, DoesNotFactorIncompleteBranches) {
    BranchProgram p;
    p.assign(p.yes, "y", 1);
    auto& other = p.builder.add_if_else(p.yes);
    auto& body = p.builder.add_case(other, symbolic::Gt(symbolic::symbol("x"), symbolic::integer(10)));
    p.assign(body, "z", 2);
    p.assign(p.no, "y", 2);
    EXPECT_FALSE(p.run());
}

TEST(CommonBranchCodeMotionTest, FactorsIdenticalMemsetButNotDifferentValues) {
    BranchProgram p;
    auto [first, node] =
        stdlib::add_memset_block(p.builder, p.yes, "A", symbolic::zero(), symbolic::integer(8), p.pointer);
    stdlib::add_memset_block(p.builder, p.no, "A", symbolic::zero(), symbolic::integer(8), p.pointer);
    ASSERT_TRUE(p.run());
    EXPECT_EQ(&p.builder.subject().root().at(0), &first);

    BranchProgram different;
    stdlib::add_memset_block(
        different.builder, different.yes, "A", symbolic::zero(), symbolic::integer(8), different.pointer
    );
    stdlib::add_memset_block(
        different.builder, different.no, "A", symbolic::one(), symbolic::integer(8), different.pointer
    );
    EXPECT_FALSE(different.run());
}

TEST(CommonBranchCodeMotionTest, FactorsIdenticalViewsButNotDifferentOffsets) {
    BranchProgram p;
    p.builder.add_container("view", p.pointer);
    auto add_view = [](BranchProgram& program, structured_control_flow::Sequence& body, int offset) -> auto& {
        auto& block = program.builder.add_block(body);
        auto& source = program.builder.add_access(block, "A");
        auto& target = program.builder.add_access(block, "view");
        program.builder.add_reference_memlet(block, source, target, {symbolic::integer(offset)}, program.pointer);
        return block;
    };
    auto& first = add_view(p, p.yes, 1);
    add_view(p, p.no, 1);
    ASSERT_TRUE(p.run());
    EXPECT_EQ(&p.builder.subject().root().at(0), &first);

    BranchProgram different;
    different.builder.add_container("view", different.pointer);
    add_view(different, different.yes, 0);
    add_view(different, different.no, 1);
    EXPECT_FALSE(different.run());
}

TEST(CommonBranchCodeMotionTest, FactorsIdenticalTasklets) {
    BranchProgram p;
    auto add_copy = [&](structured_control_flow::Sequence& body) -> auto& {
        auto& block = p.builder.add_block(body);
        auto& tasklet = p.builder.add_tasklet(block, data_flow::assign, "_out", {"_in"});
        p.builder.add_computational_memlet(block, p.builder.add_access(block, "x"), tasklet, "_in", {}, p.scalar);
        p.builder.add_computational_memlet(block, tasklet, "_out", p.builder.add_access(block, "y"), {}, p.scalar);
        return block;
    };
    auto& first = add_copy(p.yes);
    add_copy(p.no);
    ASSERT_TRUE(p.run());
    EXPECT_EQ(&p.builder.subject().root().at(0), &first);
}
