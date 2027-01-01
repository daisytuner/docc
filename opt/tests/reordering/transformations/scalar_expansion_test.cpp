#include "sdfg/reordering/transformations/scalar_expansion.h"

#include <gtest/gtest.h>

#include <optional>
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

// for i < 8: for j < 16: { t = a[i][j] * 2 } { out[i][j] = t + 1 }
struct Expansion {
    builder::StructuredSDFGBuilder builder{"expansion", FunctionType_CPU};
    types::Scalar element{types::PrimitiveType::Float};
    types::Array row{element, symbolic::integer(16)};
    types::Pointer pointer{row};
    structured_control_flow::Map* outer = nullptr;
    structured_control_flow::Map* inner = nullptr;
    structured_control_flow::Block* reads = nullptr;
    data_flow::AccessNode* written = nullptr;
    symbolic::Symbol i = symbolic::symbol("i");
    symbolic::Symbol j = symbolic::symbol("j");

    Expansion() {
        builder.add_container("a", pointer, true);
        builder.add_container("out", pointer, true);
        builder.add_container("t", element);
        builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
        builder.add_container("j", types::Scalar(types::PrimitiveType::Int64));
        outer = &map(builder.subject().root(), i, 8);
        inner = &map(outer->root(), j, 16);
        auto& writes = builder.add_block(inner->root());
        auto& mul = builder.add_tasklet(writes, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(writes, builder.add_access(writes, "a"), mul, "_in1", {i, j}, pointer);
        builder.add_computational_memlet(writes, builder.add_constant(writes, "2.0", element), mul, "_in2", {}, element);
        written = &builder.add_access(writes, "t");
        builder.add_computational_memlet(writes, mul, "_out", *written, {}, element);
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

    /// `block: t -> assign -> out[at]`
    void store(structured_control_flow::Block& block, const data_flow::Subset& at) {
        auto& assign = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, builder.add_access(block, "t"), assign, "_in", {}, element);
        builder.add_computational_memlet(block, assign, "_out", builder.add_access(block, "out"), at, pointer);
    }

    std::multiset<std::string> containers() {
        std::multiset<std::string> names;
        for (size_t c = 0; c < inner->root().size(); ++c) {
            auto& block = dynamic_cast<structured_control_flow::Block&>(inner->root().at(c));
            for (auto* access : block.dataflow().data_nodes()) {
                if (!dynamic_cast<data_flow::ConstantNode*>(access)) {
                    names.insert(access->data());
                }
            }
        }
        return names;
    }

    std::optional<std::string> expand(structured_control_flow::StructuredLoop& loop) {
        analysis::AnalysisManager analysis_manager(builder.subject());
        reordering::transformations::ScalarExpansion transformation(loop, *written);
        if (!transformation.can_be_applied(builder, analysis_manager)) {
            return std::nullopt;
        }
        transformation.apply(builder, analysis_manager);
        return transformation.expanded_container();
    }
};

} // namespace

TEST(ScalarExpansionTest, GivesEachIterationOfTheNestAnElement) {
    Expansion expansion;
    auto expanded = expansion.expand(*expansion.outer);
    ASSERT_TRUE(expanded.has_value());
    EXPECT_EQ(expansion.containers(), (std::multiset<std::string>{"a", *expanded, *expanded, "out"}));
    auto& sdfg = expansion.builder.subject();
    EXPECT_TRUE(sdfg.is_transient(*expanded));
    auto& type = dynamic_cast<const types::Array&>(sdfg.type(*expanded));
    EXPECT_TRUE(symbolic::eq(type.num_elements(), symbolic::integer(8)));
    auto& inner_type = dynamic_cast<const types::Array&>(type.element_type());
    EXPECT_TRUE(symbolic::eq(inner_type.num_elements(), symbolic::integer(16)));
    for (auto& memlet : expansion.reads->dataflow().edges()) {
        if (auto* access = dynamic_cast<const data_flow::AccessNode*>(&memlet.src());
            access && access->data() == *expanded) {
            ASSERT_EQ(memlet.subset().size(), 2);
            EXPECT_TRUE(symbolic::eq(memlet.subset()[0], expansion.i));
            EXPECT_TRUE(symbolic::eq(memlet.subset()[1], expansion.j));
        }
    }
}

TEST(ScalarExpansionTest, ExpandsOnlyTheLoopsAroundEveryAccess) {
    // t is written before the j loop, which reads it: one element per i.
    Expansion expansion;
    auto& builder = expansion.builder;
    auto& before = builder.add_block_before(expansion.outer->root(), *expansion.inner);
    auto& load = builder.add_tasklet(before, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(
        before, builder.add_access(before, "a"), load, "_in", {expansion.i, symbolic::zero()}, expansion.pointer
    );
    expansion.written = &builder.add_access(before, "t");
    builder.add_computational_memlet(before, load, "_out", *expansion.written, {}, expansion.element);
    builder.remove_child(expansion.inner->root(), 0);

    auto expanded = expansion.expand(*expansion.outer);
    ASSERT_TRUE(expanded.has_value());
    auto& type = dynamic_cast<const types::Array&>(builder.subject().type(*expanded));
    EXPECT_TRUE(symbolic::eq(type.num_elements(), symbolic::integer(8)));
    EXPECT_NE(dynamic_cast<const types::Scalar*>(&type.element_type()), nullptr);
}

TEST(ScalarExpansionTest, RejectsScalarsAnIterationReadsBeforeWritingThem) {
    // A block before the write reads t from the previous iteration.
    Expansion expansion;
    auto& first = expansion.builder.add_block_before(expansion.inner->root(), expansion.inner->root().at(0));
    expansion.store(first, {expansion.i, symbolic::zero()});
    EXPECT_FALSE(expansion.expand(*expansion.outer));
    EXPECT_FALSE(expansion.expand(*expansion.inner));
}

TEST(ScalarExpansionTest, RejectsRecurrences) {
    // { t = t * a[i][j] } { out[i][j] = t + 1 }: t carries its value from one iteration into the next.
    Expansion expansion;
    auto& builder = expansion.builder;
    auto& block = dynamic_cast<structured_control_flow::Block&>(expansion.inner->root().at(0));
    auto& mul = **block.dataflow().tasklets().begin();
    for (auto& memlet : block.dataflow().in_edges(mul)) {
        if (memlet.dst_conn() == "_in2") {
            auto& constant = memlet.src();
            builder.remove_memlet(block, memlet);
            builder.remove_node(block, constant);
            break;
        }
    }
    builder.add_computational_memlet(block, builder.add_access(block, "t"), mul, "_in2", {}, expansion.element);
    EXPECT_FALSE(expansion.expand(*expansion.outer));
    EXPECT_FALSE(expansion.expand(*expansion.inner));
}

TEST(ScalarExpansionTest, AcceptsScalarsWrittenAfterTheLoopBeforeBeingRead) {
    // ... { t = a[0][0] } { out[0][0] = t }
    Expansion expansion;
    auto& builder = expansion.builder;
    auto& write = builder.add_block(builder.subject().root());
    auto& load = builder.add_tasklet(write, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(
        write, builder.add_access(write, "a"), load, "_in", {symbolic::zero(), symbolic::zero()}, expansion.pointer
    );
    auto& t = builder.add_access(write, "t");
    builder.add_computational_memlet(write, load, "_out", t, {}, expansion.element);
    expansion.store(builder.add_block(builder.subject().root()), {symbolic::zero(), symbolic::zero()});
    EXPECT_TRUE(expansion.expand(*expansion.outer));
    // Outside the loop, t stays a scalar.
    EXPECT_EQ(t.data(), "t");
}

TEST(ScalarExpansionTest, RejectsScalarsReadAfterTheLoop) {
    Expansion expansion;
    auto& after = expansion.builder.add_block(expansion.builder.subject().root());
    expansion.store(after, {symbolic::zero(), symbolic::zero()});
    EXPECT_FALSE(expansion.expand(*expansion.outer));
}

TEST(ScalarExpansionTest, RejectsScalarsUsedAsSymbols) {
    // { n = 0 } { out[i][n] = t }: n is an index, which an element cannot be.
    Expansion expansion;
    auto& builder = expansion.builder;
    types::Scalar index_type(types::PrimitiveType::Int64);
    builder.add_container("n", index_type);
    auto& define = builder.add_block(expansion.inner->root());
    auto& zero = builder.add_tasklet(define, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(define, builder.add_constant(define, "0", index_type), zero, "_in", {}, index_type);
    auto& n = builder.add_access(define, "n");
    builder.add_computational_memlet(define, zero, "_out", n, {}, index_type);
    auto& block = builder.add_block(expansion.inner->root());
    expansion.store(block, {expansion.i, symbolic::symbol("n")});

    analysis::AnalysisManager analysis_manager(builder.subject());
    reordering::transformations::ScalarExpansion transformation(*expansion.outer, n);
    EXPECT_FALSE(transformation.can_be_applied(builder, analysis_manager));
    EXPECT_TRUE(expansion.expand(*expansion.outer));
}

TEST(ScalarExpansionTest, ReplaysOnAnIsomorphicGraph) {
    Expansion original;
    nlohmann::json description;
    reordering::transformations::ScalarExpansion(*original.outer, *original.written).to_json(description);

    Expansion copy;
    auto replayed = reordering::transformations::ScalarExpansion::from_json(copy.builder, description);
    analysis::AnalysisManager analysis_manager(copy.builder.subject());
    ASSERT_TRUE(replayed.can_be_applied(copy.builder, analysis_manager));
    replayed.apply(copy.builder, analysis_manager);
    auto& expanded = replayed.expanded_container();
    EXPECT_EQ(copy.containers(), (std::multiset<std::string>{"a", expanded, expanded, "out"}));
}
