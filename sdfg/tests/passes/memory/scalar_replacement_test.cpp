#include "sdfg/passes/memory/scalar_replacement.h"

#include <gtest/gtest.h>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/math/cmath/cmath_node.h"
#include "sdfg/data_flow/library_nodes/stdlib/stdlib.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"

using namespace sdfg;

namespace {

const types::Scalar FLOAT(types::PrimitiveType::Float);
const types::Pointer POINTER(FLOAT);

/// Builds `t = malloc; t[0] = x[0]; y[0] = t[0]; free(t)` step by step, so that each test varies one step. All
/// memlets on t are typed float pointers, whatever @p t_declaration is.
struct Program {
    builder::StructuredSDFGBuilder builder{"sdfg", FunctionType_CPU};

    explicit Program(const types::IType& t_declaration = POINTER) {
        builder.add_container("x", POINTER, true);
        builder.add_container("y", POINTER, true);
        builder.add_container("t", t_declaration);
    }

    StructuredSDFG& sdfg() {
        return builder.subject();
    }

    structured_control_flow::Sequence& root() {
        return sdfg().root();
    }

    template<typename Allocation, typename... Args>
    void allocate(structured_control_flow::Sequence& scope, Args... args) {
        auto& block = builder.add_block(scope);
        auto& node = builder.add_library_node<Allocation>(block, DebugInfo(), args...);
        builder.add_computational_memlet(block, node, "_ret", builder.add_access(block, "t"), {}, POINTER);
    }

    void allocate(structured_control_flow::Sequence& scope) {
        allocate<stdlib::MallocNode>(scope, symbolic::integer(4));
    }

    void free(structured_control_flow::Sequence& scope) {
        auto& block = builder.add_block(scope);
        auto& node = builder.add_library_node<stdlib::FreeNode>(block, DebugInfo());
        builder.add_computational_memlet(block, builder.add_access(block, "t"), node, "_ptr", {}, POINTER);
    }

    /// to[at] = from[at].
    void copy(
        structured_control_flow::Sequence& scope, const std::string& from, const std::string& to, symbolic::Expression at
    ) {
        auto& block = builder.add_block(scope);
        auto& assign = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        auto index = data_flow::Subset{at};
        builder.add_computational_memlet(block, builder.add_access(block, from), assign, "_in", index, POINTER);
        builder.add_computational_memlet(block, assign, "_out", builder.add_access(block, to), index, POINTER);
    }

    void copy(structured_control_flow::Sequence& scope, const std::string& from, const std::string& to, int64_t at = 0) {
        copy(scope, from, to, symbolic::integer(at));
    }

    /// A map over i in [0, extent).
    structured_control_flow::Map& map(int64_t extent) {
        builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
        auto i = symbolic::symbol("i");
        return builder.add_map(
            root(),
            i,
            symbolic::Lt(i, symbolic::integer(extent)),
            symbolic::zero(),
            symbolic::add(i, symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );
    }

    /// The program the tests vary: t holds x[0] on its way to y[0].
    void base() {
        allocate(root());
        copy(root(), "x", "t");
        copy(root(), "t", "y");
        free(root());
    }

    bool run() {
        analysis::AnalysisManager analysis_manager(sdfg());
        return passes::ScalarReplacement().run(builder, analysis_manager);
    }

    /// Whether t is a float that no memlet indexes, and no library node allocates or frees it.
    bool replaced() {
        if (*builder.declared_type("t") != FLOAT) {
            return false;
        }
        bool clean = true;
        std::function<void(structured_control_flow::ControlFlowNode&)> check =
            [&](structured_control_flow::ControlFlowNode& node) {
                if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
                    for (size_t i = 0; i < sequence->size(); ++i) {
                        check(sequence->at(i));
                    }
                } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
                    check(loop->root());
                } else if (auto* block = dynamic_cast<structured_control_flow::Block*>(&node)) {
                    for (auto& memlet : block->dataflow().edges()) {
                        for (auto* end : {&memlet.src(), &memlet.dst()}) {
                            auto* access = dynamic_cast<data_flow::AccessNode*>(end);
                            if (access && access->data() == "t") {
                                clean &= memlet.subset().empty() && memlet.base_type() == FLOAT &&
                                         !dynamic_cast<stdlib::MallocNode*>(&memlet.src()) &&
                                         !dynamic_cast<stdlib::AllocaNode*>(&memlet.src()) &&
                                         !dynamic_cast<stdlib::FreeNode*>(&memlet.dst());
                            }
                        }
                    }
                }
            };
        check(root());
        return clean;
    }
};

} // namespace

// t = malloc; t[0] = x[0]; y[0] = t[0]; free(t) -> t = x[0]; y[0] = t, without the allocation's and free's blocks.
TEST(ScalarReplacementTest, ReplacesAPointerAccessedAtElementZero) {
    Program program;
    program.base();

    EXPECT_TRUE(program.run());
    EXPECT_TRUE(program.replaced());
    EXPECT_EQ(program.root().size(), 2);
}

// t declared as an opaque pointer: its element comes from its float accesses.
TEST(ScalarReplacementTest, ReplacesAnOpaquePointer) {
    Program program{types::Pointer()};
    program.base();

    EXPECT_TRUE(program.run());
    EXPECT_TRUE(program.replaced());
}

// t written as a float and read as an int32 of the same width: a float scalar would convert the value instead.
TEST(ScalarReplacementTest, KeepsAPointerReadAsAnotherElementOfTheSameWidth) {
    Program program{types::Pointer()};
    const types::Pointer int_pointer{types::Scalar(types::PrimitiveType::Int32)};
    program.builder.add_container("z", int_pointer, true);
    program.allocate(program.root());
    program.copy(program.root(), "x", "t");
    auto& block = program.builder.add_block(program.root());
    auto& assign = program.builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    program.builder.add_computational_memlet(
        block, program.builder.add_access(block, "t"), assign, "_in", {symbolic::zero()}, int_pointer
    );
    program.builder.add_computational_memlet(
        block, assign, "_out", program.builder.add_access(block, "z"), {symbolic::zero()}, int_pointer
    );
    program.free(program.root());

    EXPECT_FALSE(program.run());
    EXPECT_EQ(*program.builder.declared_type("t"), types::Pointer());
}

// Its memory from the stack instead.
TEST(ScalarReplacementTest, ReplacesAnAlloca) {
    Program program;
    program.allocate<stdlib::AllocaNode>(program.root(), symbolic::integer(4));
    program.copy(program.root(), "x", "t");
    program.copy(program.root(), "t", "y");

    EXPECT_TRUE(program.run());
    EXPECT_TRUE(program.replaced());
}

// A library node reading t[0] takes its value, not the pointer: y[0] = sqrt(t[0]).
TEST(ScalarReplacementTest, ReplacesAnElementALibraryNodeReads) {
    Program program;
    program.allocate(program.root());
    program.copy(program.root(), "x", "t");
    auto& block = program.builder.add_block(program.root());
    auto& sqrt = program.builder.add_library_node<
        math::cmath::CMathNode>(block, DebugInfo(), math::cmath::CMathFunction::sqrt, types::PrimitiveType::Float);
    program.builder
        .add_computational_memlet(block, program.builder.add_access(block, "t"), sqrt, "_in1", {symbolic::zero()}, POINTER);
    program.builder
        .add_computational_memlet(block, sqrt, "_out", program.builder.add_access(block, "y"), {symbolic::zero()}, POINTER);
    program.free(program.root());

    EXPECT_TRUE(program.run());
    EXPECT_TRUE(program.replaced());
}

// Allocated and freed in every iteration of a loop: t = x[0] there.
TEST(ScalarReplacementTest, ReplacesAnAllocationInALoop) {
    Program program;
    program.builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
    auto i = symbolic::symbol("i");
    auto& loop = program.builder.add_for(
        program.root(), i, symbolic::Lt(i, symbolic::integer(4)), symbolic::zero(), symbolic::add(i, symbolic::one())
    );
    program.allocate(loop.root());
    program.copy(loop.root(), "x", "t");
    program.copy(loop.root(), "t", "y");
    program.free(loop.root());

    EXPECT_TRUE(program.run());
    EXPECT_TRUE(program.replaced());
    EXPECT_EQ(loop.root().size(), 2);
}

// t[i] in a map of one iteration, as a reduction's result with its kept dimension: i is 0.
TEST(ScalarReplacementTest, ReplacesAnElementTheLoopsAroundItIndexAtZero) {
    Program program;
    program.allocate(program.root());
    auto& rows = program.map(1);
    program.copy(rows.root(), "x", "t", rows.indvar());
    program.copy(rows.root(), "t", "y", rows.indvar());
    program.free(program.root());

    EXPECT_TRUE(program.run());
    EXPECT_TRUE(program.replaced());
}

// With two iterations, i is 1 in the second.
TEST(ScalarReplacementTest, KeepsAnElementTheLoopsAroundItIndexElsewhere) {
    Program program;
    program.allocate(program.root());
    auto& rows = program.map(2);
    program.copy(rows.root(), "x", "t", rows.indvar());
    program.copy(rows.root(), "t", "y", rows.indvar());
    program.free(program.root());

    EXPECT_FALSE(program.run());
    EXPECT_EQ(*program.builder.declared_type("t"), POINTER);
}

// Element 1 is no scalar's.
TEST(ScalarReplacementTest, KeepsAPointerAccessedAtAnotherElement) {
    Program program;
    program.base();
    program.copy(program.root(), "x", "t", 1);

    EXPECT_FALSE(program.run());
    EXPECT_EQ(*program.builder.declared_type("t"), POINTER);
}

// calloc's memory starts zeroed, a scalar's does not.
TEST(ScalarReplacementTest, KeepsACalloc) {
    Program program;
    program.allocate<stdlib::CallocNode>(program.root(), symbolic::one(), symbolic::integer(4));
    program.copy(program.root(), "t", "y");
    program.free(program.root());

    EXPECT_FALSE(program.run());
    EXPECT_EQ(*program.builder.declared_type("t"), POINTER);
}

// memset takes the pointer itself.
TEST(ScalarReplacementTest, KeepsAPointerALibraryNodeTakes) {
    Program program;
    program.base();
    auto& block = program.builder.add_block(program.root());
    auto& memset =
        program.builder.add_library_node<stdlib::MemsetNode>(block, DebugInfo(), symbolic::zero(), symbolic::integer(4));
    program.builder.add_computational_memlet(block, program.builder.add_access(block, "t"), memset, "_ptr", {}, POINTER);

    EXPECT_FALSE(program.run());
    EXPECT_EQ(*program.builder.declared_type("t"), POINTER);
}

// u = &t[0] reaches t's memory under another name.
TEST(ScalarReplacementTest, KeepsAPointerThatEscapes) {
    Program program;
    program.base();
    program.builder.add_container("u", POINTER);
    auto& block = program.builder.add_block(program.root());
    program.builder.add_reference_memlet(
        block,
        program.builder.add_access(block, "t"),
        program.builder.add_access(block, "u"),
        {symbolic::zero()},
        POINTER
    );

    EXPECT_FALSE(program.run());
    EXPECT_EQ(*program.builder.declared_type("t"), POINTER);
}

// t = x makes t another name for the argument's memory.
TEST(ScalarReplacementTest, KeepsAPointerAssignedOtherwise) {
    Program program;
    program.base();
    auto& block = program.builder.add_block(program.root());
    program.builder.add_reference_memlet(
        block,
        program.builder.add_access(block, "x"),
        program.builder.add_access(block, "t"),
        {symbolic::zero()},
        POINTER
    );

    EXPECT_FALSE(program.run());
    EXPECT_EQ(*program.builder.declared_type("t"), POINTER);
}

// The caller's memory.
TEST(ScalarReplacementTest, KeepsArguments) {
    Program program;
    program.copy(program.root(), "x", "y");

    EXPECT_FALSE(program.run());
    EXPECT_EQ(*program.builder.declared_type("y"), POINTER);
}
