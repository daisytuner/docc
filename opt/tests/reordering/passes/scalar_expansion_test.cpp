#include "sdfg/reordering/passes/scalar_expansion.h"

#include <gtest/gtest.h>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/reordering/transformations/loop_distribute.h"
#include "sdfg/reordering/transformations/scalar_expansion.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/reduce.h"
#include "sdfg/types/array.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"

using namespace sdfg;

namespace {

struct Body {
    builder::StructuredSDFGBuilder builder{"expansion", FunctionType_CPU};
    types::Scalar element{types::PrimitiveType::Float};
    types::Pointer pointer{types::Array(element, symbolic::integer(16))};
    symbolic::Symbol i = symbolic::symbol("i");
    symbolic::Symbol k = symbolic::symbol("k");

    Body() {
        builder.add_container("a", pointer, true);
        builder.add_container("out", pointer, true);
        builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
        builder.add_container("k", types::Scalar(types::PrimitiveType::Int64));
    }

    /// `{ to[at] = from }` appended to @p parent, a constant zero without @p from.
    void assign(
        structured_control_flow::Sequence& parent,
        const std::string& from,
        const std::string& to,
        const data_flow::Subset& at = {}
    ) {
        auto& block = builder.add_block(parent);
        auto& copy = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        auto& source = from.empty() ? builder.add_constant(block, "0.0", element) : builder.add_access(block, from);
        builder.add_computational_memlet(block, source, copy, "_in", {}, element);
        auto& type = at.empty() ? static_cast<const types::IType&>(element) : pointer;
        builder.add_computational_memlet(block, copy, "_out", builder.add_access(block, to), at, type);
    }

    /// `{ to = from + a[i][k] }` appended to @p parent.
    void accumulate(structured_control_flow::Sequence& parent, const std::string& from, const std::string& to) {
        auto& block = builder.add_block(parent);
        auto& add = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block, builder.add_access(block, from), add, "_in1", {}, element);
        builder.add_computational_memlet(block, builder.add_access(block, "a"), add, "_in2", {i, k}, pointer);
        builder.add_computational_memlet(block, add, "_out", builder.add_access(block, to), {}, element);
    }

    structured_control_flow::Reduce& reduce(structured_control_flow::Sequence& parent, const std::string& accumulator) {
        auto& reduce = builder.add_reduce(
            parent,
            k,
            symbolic::Lt(k, symbolic::integer(16)),
            symbolic::zero(),
            symbolic::add(k, symbolic::one()),
            {{structured_control_flow::ReductionOperation::Add, accumulator}},
            structured_control_flow::ScheduleType_Sequential::create()
        );
        accumulate(reduce.root(), accumulator, accumulator);
        return reduce;
    }

    structured_control_flow::Map& map() {
        return builder.add_map(
            builder.subject().root(),
            i,
            symbolic::Lt(i, symbolic::integer(8)),
            symbolic::zero(),
            symbolic::add(i, symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );
    }
};

} // namespace

TEST(ScalarExpansionPassTest, ExpandsTheAccumulatorAReductionHandsOnSoThatTheMapDistributes) {
    // map i < 8: { acc = 0 } reduce k < 16: { acc = acc + a[i][k] } { out[i][0] = acc }
    Body body;
    auto& builder = body.builder;
    builder.add_container("acc", body.element);
    auto& map = body.map();
    body.assign(map.root(), "", "acc");
    auto& reduce = body.reduce(map.root(), "acc");
    body.assign(map.root(), "acc", "out", {body.i, symbolic::zero()});

    analysis::AnalysisManager analysis_manager(builder.subject());
    reordering::transformations::LoopDistribute before(map, reduce);
    EXPECT_FALSE(before.can_be_applied(builder, analysis_manager));

    auto expansions = reordering::ScalarExpansionPass::expand(builder, analysis_manager, map);
    ASSERT_TRUE(expansions.has_value());
    ASSERT_EQ(expansions->size(), 1);
    auto& [scalar, array] = expansions->front();
    EXPECT_EQ(scalar, "acc");
    // The reduction accumulates into the element, which lives on the stack.
    ASSERT_EQ(reduce.reductions().size(), 1);
    EXPECT_EQ(reduce.reductions().front().container, array);
    EXPECT_TRUE(builder.subject().is_transient(array));
    EXPECT_NE(dynamic_cast<const types::Array*>(&builder.subject().type(array)), nullptr);

    analysis_manager.invalidate_all();
    reordering::transformations::LoopDistribute after(map, reduce);
    EXPECT_TRUE(after.can_be_applied(builder, analysis_manager));
}

TEST(ScalarExpansionPassTest, KeepsTheScalarsOneOfThePiecesHandsItselfScalars) {
    // map i < 8: { acc = 0 } reduce k < 16: { acc = acc + a[i][k] } { v = acc } { out[i][0] = v }, distributed into
    // the children before the reduction, it, and those after it: only acc crosses pieces; v stays within the last.
    Body body;
    auto& builder = body.builder;
    builder.add_container("acc", body.element);
    builder.add_container("v", body.element);
    auto& map = body.map();
    body.assign(map.root(), "", "acc");
    body.reduce(map.root(), "acc");
    body.assign(map.root(), "acc", "v");
    body.assign(map.root(), "v", "out", {body.i, symbolic::zero()});

    analysis::AnalysisManager analysis_manager(builder.subject());
    auto expansions = reordering::ScalarExpansionPass::expand(builder, analysis_manager, map, {1, 2});
    ASSERT_TRUE(expansions.has_value());
    ASSERT_EQ(expansions->size(), 1);
    EXPECT_EQ(expansions->front().first, "acc");
    EXPECT_NE(dynamic_cast<const types::Scalar*>(&builder.subject().type("v")), nullptr);
}

TEST(ScalarExpansionPassTest, ExpandsNothingIfARecurrenceCrossesThePieces) {
    // s = 0; for i < 8: { h = s } { s = h + a[i][k] } { out[i][0] = s }: h, checked first, could be expanded, but s
    // carries its value into the next iteration, so the loop cannot be distributed and neither is.
    Body body;
    auto& builder = body.builder;
    builder.add_container("s", body.element);
    builder.add_container("h", body.element);
    body.assign(builder.subject().root(), "", "s");
    auto& loop = builder.add_for(
        builder.subject().root(),
        body.i,
        symbolic::Lt(body.i, symbolic::integer(8)),
        symbolic::zero(),
        symbolic::add(body.i, symbolic::one())
    );
    body.assign(loop.root(), "s", "h");
    body.accumulate(loop.root(), "h", "s");
    body.assign(loop.root(), "s", "out", {body.i, symbolic::zero()});

    analysis::AnalysisManager analysis_manager(builder.subject());
    auto& h = **static_cast<structured_control_flow::Block&>(loop.root().at(0)).dataflow().sinks().begin();
    reordering::transformations::ScalarExpansion alone(loop, static_cast<data_flow::AccessNode&>(h));
    ASSERT_TRUE(alone.can_be_applied(builder, analysis_manager));
    auto containers = builder.subject().containers().size();
    EXPECT_FALSE(reordering::ScalarExpansionPass::expand(builder, analysis_manager, loop).has_value());
    EXPECT_EQ(builder.subject().containers().size(), containers);
    for (size_t c = 0; c < loop.root().size(); ++c) {
        for (auto* access : static_cast<structured_control_flow::Block&>(loop.root().at(c)).dataflow().data_nodes()) {
            EXPECT_TRUE(builder.subject().type(access->data()).type_id() != types::TypeID::Array);
        }
    }
}
