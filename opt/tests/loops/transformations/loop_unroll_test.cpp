#include "sdfg/loops/transformations/loop_unroll.h"

#include <gtest/gtest.h>

#include <set>

#include "sdfg/analysis/analysis.h"
#include "sdfg/analysis/users.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/loops/passes/loop_unroll_pass.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/for.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/visitor/for_each.h"

using namespace sdfg;

namespace {

struct Program {
    builder::StructuredSDFGBuilder builder{"sdfg", FunctionType_CPU};
    types::Scalar index{types::PrimitiveType::Int64};
    types::Scalar value{types::PrimitiveType::Double};

    Program() {
        builder.add_container("i", index);
        builder.add_container("a", types::Pointer(value), true);
        builder.add_container("b", types::Pointer(value), true);
    }

    structured_control_flow::For&
    add_loop(structured_control_flow::Sequence& parent, const std::string& counter, int64_t end) {
        auto i = symbolic::symbol(counter);
        return builder.add_for(
            parent, i, symbolic::Lt(i, symbolic::integer(end)), symbolic::zero(), symbolic::add(i, symbolic::one())
        );
    }

    // dst[index] = src[index] with src or dst empty for a scalar container
    void copy(
        structured_control_flow::Sequence& parent,
        const std::string& src,
        data_flow::Subset src_index,
        const std::string& dst,
        data_flow::Subset dst_index
    ) {
        auto& block = builder.add_block(parent);
        auto& in = builder.add_access(block, src);
        auto& out = builder.add_access(block, dst);
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, in, tasklet, "_in", src_index);
        builder.add_computational_memlet(block, tasklet, "_out", out, dst_index);
    }

    // The containers the blocks in copy k of the unrolled loop write.
    std::set<std::string> written(structured_control_flow::Sequence& copy) {
        std::set<std::string> names;
        visitor::for_each_block(copy, [&](structured_control_flow::Block& block) {
            for (auto* sink : block.dataflow().sinks()) {
                if (auto* access = dynamic_cast<data_flow::AccessNode*>(sink)) {
                    names.insert(access->data());
                }
            }
        });
        return names;
    }
};

} // namespace

TEST(LoopUnrollTest, SubstitutesTheCounterInEveryCopy) {
    Program p;
    auto& root = p.builder.subject().root();
    auto& loop = p.add_loop(root, "i", 3);
    p.copy(loop.root(), "i", {}, "a", {symbolic::symbol("i")});

    analysis::AnalysisManager am(p.builder.subject());
    loops::transformations::LoopUnroll unroll(loop);
    ASSERT_TRUE(unroll.can_be_applied(p.builder, am));
    unroll.apply(p.builder, am);

    ASSERT_EQ(root.size(), 3);
    ASSERT_EQ(unroll.copies().size(), 3);
    for (size_t k = 0; k < 3; ++k) {
        auto& block = dynamic_cast<structured_control_flow::Block&>(unroll.copies()[k]->at(0));
        for (auto& edge : block.dataflow().edges()) {
            if (auto* constant = dynamic_cast<const data_flow::ConstantNode*>(&edge.src())) {
                EXPECT_EQ(constant->data(), std::to_string(k));
            } else {
                EXPECT_TRUE(symbolic::eq(edge.subset().at(0), symbolic::integer(k)));
            }
        }
    }
    EXPECT_TRUE(am.get<analysis::Users>().uses("i").empty());
}

TEST(LoopUnrollTest, PrivatizesValuesEachIterationDefines) {
    Program p;
    p.builder.add_container("t", p.value);
    auto& root = p.builder.subject().root();
    auto& loop = p.add_loop(root, "i", 3);
    auto i = symbolic::symbol("i");
    p.copy(loop.root(), "a", {i}, "t", {});
    p.copy(loop.root(), "t", {}, "b", {i});

    analysis::AnalysisManager am(p.builder.subject());
    loops::transformations::LoopUnroll unroll(loop);
    ASSERT_TRUE(unroll.can_be_applied(p.builder, am));
    unroll.apply(p.builder, am);

    std::set<std::string> temporaries;
    for (auto* copy : unroll.copies()) {
        auto names = p.written(*copy);
        names.erase("b");
        ASSERT_EQ(names.size(), 1);
        temporaries.insert(*names.begin());
    }
    EXPECT_EQ(temporaries.size(), 3);
}

TEST(LoopUnrollTest, KeepsValuesCarriedAcrossIterationsShared) {
    Program p;
    p.builder.add_container("s", p.value);
    auto& root = p.builder.subject().root();
    p.copy(root, "a", {symbolic::zero()}, "s", {});
    auto& loop = p.add_loop(root, "i", 3);
    p.copy(loop.root(), "s", {}, "b", {symbolic::symbol("i")});
    p.copy(loop.root(), "a", {symbolic::symbol("i")}, "s", {});

    analysis::AnalysisManager am(p.builder.subject());
    loops::transformations::LoopUnroll unroll(loop);
    ASSERT_TRUE(unroll.can_be_applied(p.builder, am));
    unroll.apply(p.builder, am);

    for (auto* copy : unroll.copies()) {
        EXPECT_TRUE(p.written(*copy).contains("s"));
    }
}

TEST(LoopUnrollTest, GivesNestedLoopsFreshCounters) {
    Program p;
    p.builder.add_container("j", p.index);
    auto& root = p.builder.subject().root();
    auto& outer = p.add_loop(root, "i", 2);
    auto& inner = p.add_loop(outer.root(), "j", 4);
    p.copy(inner.root(), "a", {symbolic::symbol("j")}, "b", {symbolic::symbol("j")});

    analysis::AnalysisManager am(p.builder.subject());
    loops::transformations::LoopUnroll unroll(outer);
    ASSERT_TRUE(unroll.can_be_applied(p.builder, am));
    unroll.apply(p.builder, am);

    auto& first = dynamic_cast<structured_control_flow::For&>(unroll.copies()[0]->at(0));
    auto& second = dynamic_cast<structured_control_flow::For&>(unroll.copies()[1]->at(0));
    EXPECT_EQ(first.indvar()->get_name(), "j");
    EXPECT_NE(second.indvar()->get_name(), "j");
}

TEST(LoopUnrollTest, AssignsTheFinalCounterValueIfUsedAfterwards) {
    Program p;
    auto& root = p.builder.subject().root();
    auto& loop = p.add_loop(root, "i", 3);
    p.copy(loop.root(), "a", {symbolic::symbol("i")}, "b", {symbolic::symbol("i")});
    p.copy(root, "a", {symbolic::symbol("i")}, "b", {symbolic::zero()});

    analysis::AnalysisManager am(p.builder.subject());
    loops::transformations::LoopUnroll unroll(loop);
    ASSERT_TRUE(unroll.can_be_applied(p.builder, am));
    unroll.apply(p.builder, am);

    ASSERT_EQ(root.size(), 5);
    auto& assignment = dynamic_cast<structured_control_flow::AssignmentBlock&>(root.at(3));
    ASSERT_EQ(assignment.assignments().size(), 1);
    EXPECT_TRUE(symbolic::eq(assignment.assignments().at(symbolic::symbol("i")), symbolic::integer(3)));
}

TEST(LoopUnrollTest, RejectsSymbolicTripCounts) {
    Program p;
    p.builder.add_container("N", p.index, true);
    auto& root = p.builder.subject().root();
    auto i = symbolic::symbol("i");
    auto& symbolic_loop =
        p.builder
            .add_for(root, i, symbolic::Lt(i, symbolic::symbol("N")), symbolic::zero(), symbolic::add(i, symbolic::one()));
    p.copy(symbolic_loop.root(), "a", {i}, "b", {i});

    analysis::AnalysisManager am(p.builder.subject());
    EXPECT_FALSE(loops::transformations::LoopUnroll(symbolic_loop).can_be_applied(p.builder, am));
}

TEST(LoopUnrollPassTest, UnrollsOnlyLoopsWithinTheLimit) {
    Program p;
    p.builder.add_container("j", p.index);
    auto& root = p.builder.subject().root();
    auto& small = p.add_loop(root, "i", 2);
    p.copy(small.root(), "a", {symbolic::symbol("i")}, "b", {symbolic::symbol("i")});
    auto& large = p.add_loop(root, "j", 16);
    p.copy(large.root(), "a", {symbolic::symbol("j")}, "b", {symbolic::symbol("j")});

    analysis::AnalysisManager am(p.builder.subject());
    loops::LoopUnrollPass pass(8);
    EXPECT_TRUE(pass.run(p.builder, am));

    ASSERT_EQ(root.size(), 3);
    EXPECT_NE(dynamic_cast<structured_control_flow::For*>(&root.at(2)), nullptr);
}

TEST(LoopUnrollPassTest, PropagatesTheCountersAsConstants) {
    Program p;
    p.builder.add_container("v", p.value);
    auto& root = p.builder.subject().root();
    auto& loop = p.add_loop(root, "i", 2);
    p.copy(loop.root(), "i", {}, "v", {});
    p.copy(loop.root(), "v", {}, "b", {symbolic::symbol("i")});

    analysis::AnalysisManager am(p.builder.subject());
    EXPECT_TRUE(loops::LoopUnrollPass(8).run(p.builder, am));

    EXPECT_TRUE(am.get<analysis::Users>().reads("v").empty());
}
