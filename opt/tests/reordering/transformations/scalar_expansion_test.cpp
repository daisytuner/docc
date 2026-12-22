#include "sdfg/reordering/transformations/scalar_expansion.h"

#include <gtest/gtest.h>

#include <set>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/types/array.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"

using namespace sdfg;

namespace {

// for i < 8: for j < 16: { t = a[i][j] * 2 } { out[i][j] = t + 1 }, T a 8x16 transient.
struct Expansion {
    builder::StructuredSDFGBuilder builder{"expansion", FunctionType_CPU};
    types::Scalar element{types::PrimitiveType::Float};
    types::Array row{element, symbolic::integer(16)};
    types::Pointer pointer{row};
    structured_control_flow::Map* outer = nullptr;
    structured_control_flow::Map* inner = nullptr;
    structured_control_flow::Block* reads = nullptr;
    symbolic::Symbol i = symbolic::symbol("i");
    symbolic::Symbol j = symbolic::symbol("j");

    Expansion() {
        builder.add_container("a", pointer, true);
        builder.add_container("out", pointer, true);
        builder.add_container("T", types::Array(row, symbolic::integer(8)));
        builder.add_container("t", element);
        builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
        builder.add_container("j", types::Scalar(types::PrimitiveType::Int64));
        outer = &map(builder.subject().root(), i, 8);
        inner = &map(outer->root(), j, 16);
        auto& writes = builder.add_block(inner->root());
        auto& mul = builder.add_tasklet(writes, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(writes, builder.add_access(writes, "a"), mul, "_in1", {i, j}, pointer);
        builder.add_computational_memlet(writes, builder.add_constant(writes, "2.0", element), mul, "_in2", {}, element);
        builder.add_computational_memlet(writes, mul, "_out", builder.add_access(writes, "t"), {}, element);
        reads = &builder.add_block(inner->root());
        auto& add = builder.add_tasklet(*reads, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(*reads, builder.add_access(*reads, "t"), add, "_in1", {}, element);
        builder.add_computational_memlet(*reads, builder.add_constant(*reads, "1.0", element), add, "_in2", {}, element);
        builder.add_computational_memlet(*reads, add, "_out", builder.add_access(*reads, "out"), {i, j}, pointer);
    }

    structured_control_flow::Map& map(structured_control_flow::Sequence& parent, symbolic::Symbol counter, int count) {
        return builder.add_map(
            parent,
            counter,
            symbolic::Lt(counter, symbolic::integer(count)),
            symbolic::zero(),
            symbolic::add(counter, symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );
    }

    std::multiset<std::string> containers() {
        std::multiset<std::string> names;
        for (size_t c = 0; c < inner->root().size(); ++c) {
            auto& block = dynamic_cast<structured_control_flow::Block&>(inner->root().at(c));
            for (auto* access : block.dataflow().data_nodes()) {
                if (dynamic_cast<data_flow::ConstantNode*>(access)) {
                    continue;
                }
                names.insert(access->data());
            }
        }
        return names;
    }

    bool expands(const data_flow::Subset& index) {
        analysis::AnalysisManager analysis_manager(builder.subject());
        reordering::transformations::ScalarExpansion transformation(*outer, "t", "T", index);
        if (!transformation.can_be_applied(builder, analysis_manager)) {
            return false;
        }
        transformation.apply(builder, analysis_manager);
        return true;
    }
};

} // namespace

TEST(ScalarExpansionTest, GivesEachIterationAnElement) {
    Expansion expansion;
    ASSERT_TRUE(expansion.expands({expansion.i, expansion.j}));
    EXPECT_EQ(expansion.containers(), (std::multiset<std::string>{"a", "T", "T", "out"}));
    for (auto& memlet : expansion.reads->dataflow().edges()) {
        if (auto* access = dynamic_cast<const data_flow::AccessNode*>(&memlet.src()); access && access->data() == "T") {
            EXPECT_EQ(memlet.subset().size(), 2);
        }
    }
}

TEST(ScalarExpansionTest, DropsStoresOfTheScalarToItsElement) {
    Expansion expansion;
    auto& block = *expansion.reads;
    auto& assign = expansion.builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    expansion.builder
        .add_computational_memlet(block, expansion.builder.add_access(block, "t"), assign, "_in", {}, expansion.element);
    expansion.builder.add_computational_memlet(
        block, assign, "_out", expansion.builder.add_access(block, "T"), {expansion.i, expansion.j}, expansion.row
    );
    // Flattened into a different shape than the store.
    ASSERT_TRUE(expansion.expands({expansion.i, expansion.j}));
    EXPECT_EQ(expansion.containers(), (std::multiset<std::string>{"a", "T", "T", "out"}));
}

TEST(ScalarExpansionTest, RejectsIndicesIterationsShare) {
    Expansion expansion;
    EXPECT_FALSE(expansion.expands({expansion.i, symbolic::zero()}));
    EXPECT_FALSE(expansion.expands({symbolic::zero(), symbolic::add(expansion.i, expansion.j)}));
}

TEST(ScalarExpansionTest, RejectsScalarsReadBeforeTheyAreWritten) {
    Expansion expansion;
    // A block before the write reads t from the previous iteration.
    auto& first = expansion.builder.add_block_before(expansion.inner->root(), expansion.inner->root().at(0));
    auto& assign = expansion.builder.add_tasklet(first, data_flow::TaskletCode::assign, "_out", {"_in"});
    expansion.builder
        .add_computational_memlet(first, expansion.builder.add_access(first, "t"), assign, "_in", {}, expansion.element);
    expansion.builder.add_computational_memlet(
        first,
        assign,
        "_out",
        expansion.builder.add_access(first, "out"),
        {expansion.i, symbolic::zero()},
        expansion.pointer
    );
    EXPECT_FALSE(expansion.expands({expansion.i, expansion.j}));
}

TEST(ScalarExpansionTest, RejectsScalarsReadInTheWritingBlockBeforeTheWrite) {
    Expansion expansion;
    auto& first = dynamic_cast<structured_control_flow::Block&>(expansion.inner->root().at(0));
    auto& assign = expansion.builder.add_tasklet(first, data_flow::TaskletCode::assign, "_out", {"_in"});
    expansion.builder
        .add_computational_memlet(first, expansion.builder.add_access(first, "t"), assign, "_in", {}, expansion.element);
    expansion.builder.add_computational_memlet(
        first,
        assign,
        "_out",
        expansion.builder.add_access(first, "out"),
        {expansion.i, symbolic::zero()},
        expansion.pointer
    );
    EXPECT_FALSE(expansion.expands({expansion.i, expansion.j}));
}

TEST(ScalarExpansionTest, AcceptsScalarsLaterBlocksWriteBeforeReading) {
    Expansion expansion;
    auto& after = expansion.builder.add_block(expansion.builder.subject().root());
    auto& load = expansion.builder.add_tasklet(after, data_flow::TaskletCode::assign, "_out", {"_in"});
    expansion.builder.add_computational_memlet(
        after,
        expansion.builder.add_access(after, "a"),
        load,
        "_in",
        {symbolic::zero(), symbolic::zero()},
        expansion.pointer
    );
    auto& t = expansion.builder.add_access(after, "t");
    expansion.builder.add_computational_memlet(after, load, "_out", t, {}, expansion.element);
    auto& store = expansion.builder.add_tasklet(after, data_flow::TaskletCode::assign, "_out", {"_in"});
    expansion.builder.add_computational_memlet(after, t, store, "_in", {}, expansion.element);
    expansion.builder.add_computational_memlet(
        after,
        store,
        "_out",
        expansion.builder.add_access(after, "out"),
        {symbolic::zero(), symbolic::zero()},
        expansion.pointer
    );
    EXPECT_TRUE(expansion.expands({expansion.i, expansion.j}));
}

TEST(ScalarExpansionTest, RejectsCountersOfLoopsNotAroundEveryAccess) {
    // t is written before the j loop, which reads it: T[i][j] has no j there.
    Expansion expansion;
    auto& before = expansion.builder.add_block_before(expansion.outer->root(), *expansion.inner);
    auto& load = expansion.builder.add_tasklet(before, data_flow::TaskletCode::assign, "_out", {"_in"});
    expansion.builder.add_computational_memlet(
        before, expansion.builder.add_access(before, "a"), load, "_in", {expansion.i, symbolic::zero()}, expansion.pointer
    );
    expansion.builder
        .add_computational_memlet(before, load, "_out", expansion.builder.add_access(before, "t"), {}, expansion.element);
    expansion.builder.remove_child(expansion.inner->root(), 0);
    EXPECT_FALSE(expansion.expands({expansion.i, expansion.j}));
}

TEST(ScalarExpansionTest, RejectsIndicesUsingScalarsTheLoopWrites) {
    Expansion expansion;
    expansion.builder.add_container("k", types::Scalar(types::PrimitiveType::Int64));
    auto k = symbolic::symbol("k");
    expansion.builder.add_assignments(expansion.inner->root(), {{k, symbolic::sub(symbolic::zero(), expansion.j)}});
    EXPECT_FALSE(expansion.expands({expansion.i, symbolic::add(expansion.j, k)}));
}

TEST(ScalarExpansionTest, RejectsScalarsUsedAfterTheLoop) {
    Expansion expansion;
    auto& after = expansion.builder.add_block(expansion.builder.subject().root());
    auto& assign = expansion.builder.add_tasklet(after, data_flow::TaskletCode::assign, "_out", {"_in"});
    expansion.builder
        .add_computational_memlet(after, expansion.builder.add_access(after, "t"), assign, "_in", {}, expansion.element);
    expansion.builder.add_computational_memlet(
        after,
        assign,
        "_out",
        expansion.builder.add_access(after, "out"),
        {symbolic::zero(), symbolic::zero()},
        expansion.pointer
    );
    EXPECT_FALSE(expansion.expands({expansion.i, expansion.j}));
}
