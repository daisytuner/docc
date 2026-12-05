#include "sdfg/code_motion/transformations/hoist_allocation.h"

#include <gtest/gtest.h>

#include <functional>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/symbolic/symbolic.h"

using namespace sdfg;
using code_motion::transformations::HoistAllocation;

namespace {

/// A loop over i < n whose body allocates `tmp` of a given size, writes it, copies it to `out[i]` and frees it; @p
/// before adds children before the allocation, @p between after the write.
struct Program {
    using Hook = std::function<void(Program&, structured_control_flow::Sequence&)>;

    builder::StructuredSDFGBuilder builder{"sdfg_hoist_allocation", FunctionType_CPU};
    structured_control_flow::For* loop = nullptr;
    structured_control_flow::Block* allocation = nullptr;
    structured_control_flow::Block* release = nullptr;
    types::Scalar element{types::PrimitiveType::Float};

    Program(const symbolic::Expression& size, const Hook& before = {}, const Hook& between = {}) {
        auto& sdfg = builder.subject();
        types::Pointer pointer(element);
        types::Scalar index(types::PrimitiveType::Int64);
        builder.add_container("out", pointer, true);
        builder.add_container("n", index, true);
        builder.add_container("m", index);
        builder.add_container("tmp", pointer);
        builder.add_container("alias", pointer);
        builder.add_container("i", index);
        auto i = symbolic::symbol("i");
        loop = &builder.add_for(
            sdfg.root(), i, symbolic::Lt(i, symbolic::symbol("n")), symbolic::zero(), symbolic::add(i, symbolic::one())
        );
        auto& body = loop->root();
        if (before) {
            before(*this, body);
        }

        allocation = &builder.add_block(body);
        auto& malloc = builder.add_library_node<stdlib::MallocNode>(*allocation, DebugInfo(), size);
        builder.add_computational_memlet(
            *allocation, malloc, "_ret", builder.add_access(*allocation, "tmp"), {}, sdfg.type("tmp")
        );

        auto& write = builder.add_block(body);
        auto& zero = builder.add_constant(write, "0.0", element);
        auto& fill = builder.add_tasklet(write, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(write, zero, fill, "_in", {});
        builder.add_computational_memlet(write, fill, "_out", builder.add_access(write, "tmp"), {symbolic::zero()});
        if (between) {
            between(*this, body);
        }

        auto& read = builder.add_block(body);
        copy(read, "tmp", "out", i);

        release = &builder.add_block(body);
        auto& free = builder.add_library_node<stdlib::FreeNode>(*release, DebugInfo());
        builder
            .add_computational_memlet(*release, builder.add_access(*release, "tmp"), free, "_ptr", {}, sdfg.type("tmp"));
    }

    /// dst[at] = src[0] in @p block.
    void copy(
        structured_control_flow::Block& block, const std::string& src, const std::string& dst, symbolic::Expression at
    ) {
        auto& assign = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, builder.add_access(block, src), assign, "_in", {symbolic::zero()});
        builder.add_computational_memlet(block, assign, "_out", builder.add_access(block, dst), {at});
    }

    bool applies() {
        analysis::AnalysisManager analysis_manager(builder.subject());
        return HoistAllocation(*loop, *allocation, *release).can_be_applied(builder, analysis_manager);
    }

    void apply() {
        analysis::AnalysisManager analysis_manager(builder.subject());
        HoistAllocation hoist(*loop, *allocation, *release);
        ASSERT_TRUE(hoist.can_be_applied(builder, analysis_manager));
        hoist.apply(builder, analysis_manager);
    }
};

} // namespace

TEST(HoistAllocationTest, AllocatesAConstantBufferOnceAroundTheLoop) {
    Program p(symbolic::integer(4));
    p.apply();
    auto& root = p.builder.subject().root();
    ASSERT_EQ(root.size(), 3u);
    EXPECT_EQ(&root.at(0), p.allocation);
    EXPECT_EQ(&root.at(1), p.loop);
    EXPECT_EQ(&root.at(2), p.release);
    EXPECT_EQ(p.loop->root().size(), 2u);
}

TEST(HoistAllocationTest, AllocatesABufferOfALoopInvariantSize) {
    Program p(symbolic::mul(symbolic::symbol("n"), symbolic::integer(4)));
    EXPECT_TRUE(p.applies());
}

TEST(HoistAllocationTest, KeepsABufferWhoseSizeDependsOnTheCounter) {
    Program p(symbolic::mul(symbolic::symbol("i"), symbolic::integer(4)));
    EXPECT_FALSE(p.applies());
}

TEST(HoistAllocationTest, KeepsABufferWhoseSizeTheLoopChanges) {
    Program p(symbolic::mul(symbolic::symbol("m"), symbolic::integer(4)), [](Program& p, auto& body) {
        p.builder.add_assignments(body, {{symbolic::symbol("m"), symbolic::symbol("i")}});
    });
    EXPECT_FALSE(p.applies());
}

TEST(HoistAllocationTest, KeepsABufferUsedBeforeItsAllocation) {
    Program p(symbolic::integer(4), [](Program& p, auto& body) {
        p.copy(p.builder.add_block(body), "tmp", "out", symbolic::zero());
    });
    EXPECT_FALSE(p.applies());
}

TEST(HoistAllocationTest, KeepsABufferWhosePointerEscapes) {
    Program p(symbolic::integer(4), {}, [](Program& p, auto& body) {
        auto& block = p.builder.add_block(body);
        p.builder.add_reference_memlet(
            block,
            p.builder.add_access(block, "tmp"),
            p.builder.add_access(block, "alias"),
            {symbolic::zero()},
            types::Pointer(p.element)
        );
    });
    EXPECT_FALSE(p.applies());
}

TEST(HoistAllocationTest, HoistsDespiteBreakAndContinue) {
    Program p(symbolic::integer(4), {}, [](Program& p, auto& body) {
        auto& branches = p.builder.add_if_else(body);
        auto i = symbolic::symbol("i");
        p.builder.add_break(p.builder.add_case(branches, symbolic::Eq(i, symbolic::integer(2))));
        p.builder.add_continue(p.builder.add_case(branches, symbolic::Eq(i, symbolic::integer(1))));
    });
    EXPECT_TRUE(p.applies());
}

TEST(HoistAllocationTest, SerializationRoundTrip) {
    Program p(symbolic::integer(4));
    nlohmann::json j;
    HoistAllocation(*p.loop, *p.allocation, *p.release).to_json(j);
    EXPECT_EQ(j["transformation_type"], "HoistAllocation");
    nlohmann::json again;
    HoistAllocation::from_json(p.builder, j).to_json(again);
    EXPECT_EQ(j, again);
}
