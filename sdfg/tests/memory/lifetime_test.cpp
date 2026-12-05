#include "sdfg/memory/lifetime.h"

#include <gtest/gtest.h>

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"

using namespace sdfg;

namespace {

const types::Scalar FLOAT(types::PrimitiveType::Float);
const types::Pointer POINTER(FLOAT);

struct Program {
    builder::StructuredSDFGBuilder builder{"sdfg_lifetime", FunctionType_CPU};

    Program() {
        builder.add_container("a", POINTER);
        builder.add_container("b", POINTER);
        builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
    }

    /// Allocates @p name in @p parent; the access node it writes.
    const data_flow::AccessNode& allocate(structured_control_flow::Sequence& parent, const std::string& name) {
        auto& block = builder.add_block(parent);
        auto& malloc = builder.add_library_node<stdlib::MallocNode>(block, DebugInfo(), symbolic::integer(16));
        auto& access = builder.add_access(block, name);
        builder.add_computational_memlet(block, malloc, "_ret", access, {}, POINTER);
        return access;
    }

    /// Frees @p name in @p parent; the access node it reads.
    const data_flow::AccessNode& free(structured_control_flow::Sequence& parent, const std::string& name) {
        auto& block = builder.add_block(parent);
        auto& free = builder.add_library_node<stdlib::FreeNode>(block, DebugInfo());
        auto& access = builder.add_access(block, name);
        builder.add_computational_memlet(block, access, free, "_ptr", {}, POINTER);
        return access;
    }

    /// Writes `name[0] = 0` in @p parent.
    void write(structured_control_flow::Sequence& parent, const std::string& name) {
        auto& block = builder.add_block(parent);
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, builder.add_constant(block, "0.0", FLOAT), tasklet, "_in", {});
        builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, name), {symbolic::zero()});
    }

    memory::Lifetime
    lifetime(analysis::Users& users, const data_flow::AccessNode& allocation, const data_flow::AccessNode& release) {
        auto result = memory::lifetime(users, allocation, release);
        EXPECT_TRUE(result.has_value());
        return *result;
    }

    structured_control_flow::Sequence& root() {
        return builder.subject().root();
    }
};

/// The allocation's and release's access nodes of the only malloc and free in @p graph.
const data_flow::AccessNode* only(const data_flow::DataFlowGraph& graph, bool allocation) {
    for (auto* node : graph.library_nodes()) {
        auto* found = allocation ? memory::allocated(graph, *node) : memory::released(graph, *node);
        if (found) {
            return found;
        }
    }
    return nullptr;
}

} // namespace

TEST(LifetimeTest, RecognizesHostAllocationsAndReleases) {
    Program p;
    auto& allocation = p.allocate(p.root(), "a");
    auto& release = p.free(p.root(), "a");
    EXPECT_EQ(only(allocation.get_parent(), true), &allocation);
    EXPECT_EQ(only(allocation.get_parent(), false), nullptr);
    EXPECT_EQ(only(release.get_parent(), false), &release);
    EXPECT_EQ(only(release.get_parent(), true), nullptr);
}

TEST(LifetimeTest, OrdersLifetimesOneAfterAnother) {
    Program p;
    auto& a_allocation = p.allocate(p.root(), "a");
    p.write(p.root(), "a");
    auto& a_release = p.free(p.root(), "a");
    auto& b_allocation = p.allocate(p.root(), "b");
    auto& b_release = p.free(p.root(), "b");

    analysis::AnalysisManager analysis_manager(p.builder.subject());
    auto& users = analysis_manager.get<analysis::Users>();
    auto a = p.lifetime(users, a_allocation, a_release);
    auto b = p.lifetime(users, b_allocation, b_release);
    EXPECT_TRUE(memory::before(a, b, users));
    EXPECT_FALSE(memory::before(b, a, users));
    EXPECT_FALSE(memory::interferes(a, b, users));
    for (auto* use : users.uses("a")) {
        if (use != a.allocation && use != a.release) {
            EXPECT_TRUE(memory::spans(a, *use, users));
        }
    }
}

TEST(LifetimeTest, OverlappingLifetimesInterfere) {
    Program p;
    auto& a_allocation = p.allocate(p.root(), "a");
    auto& b_allocation = p.allocate(p.root(), "b");
    auto& a_release = p.free(p.root(), "a");
    auto& b_release = p.free(p.root(), "b");

    analysis::AnalysisManager analysis_manager(p.builder.subject());
    auto& users = analysis_manager.get<analysis::Users>();
    EXPECT_TRUE(
        memory::interferes(p.lifetime(users, a_allocation, a_release), p.lifetime(users, b_allocation, b_release), users)
    );
}

TEST(LifetimeTest, ConfinedDespiteBreak) {
    Program p;
    auto i = symbolic::symbol("i");
    auto& loop = p.builder.add_for(
        p.root(), i, symbolic::Lt(i, symbolic::integer(4)), symbolic::zero(), symbolic::add(i, symbolic::one())
    );
    auto& allocation = p.allocate(loop.root(), "a");
    auto& branches = p.builder.add_if_else(loop.root());
    p.builder.add_break(p.builder.add_case(branches, symbolic::Eq(i, symbolic::integer(2))));
    p.write(loop.root(), "a");
    auto& release = p.free(loop.root(), "a");

    analysis::AnalysisManager analysis_manager(p.builder.subject());
    auto& users = analysis_manager.get<analysis::Users>();
    EXPECT_TRUE(memory::confined(p.lifetime(users, allocation, release), users, loop.root()));
}

TEST(LifetimeTest, UsesBeforeTheAllocationOrAfterTheReleaseAreNotConfined) {
    for (bool after : {false, true}) {
        Program p;
        if (!after) {
            p.write(p.root(), "a");
        }
        auto& allocation = p.allocate(p.root(), "a");
        auto& release = p.free(p.root(), "a");
        if (after) {
            p.write(p.root(), "a");
        }
        analysis::AnalysisManager analysis_manager(p.builder.subject());
        auto& users = analysis_manager.get<analysis::Users>();
        EXPECT_FALSE(memory::confined(p.lifetime(users, allocation, release), users, p.root())) << after;
    }
}
