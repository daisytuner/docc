#include "sdfg/code_motion/transformations/block_split.h"

#include <gtest/gtest.h>

#include <set>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/stdlib/memset.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"

using namespace sdfg;

namespace {

// t = a[0] * b[0]; out[0] = t + c[0]; t_out[0] = t.
struct Split {
    builder::StructuredSDFGBuilder builder{"split", FunctionType_CPU};
    types::Scalar element{types::PrimitiveType::Float};
    types::Pointer pointer{element};
    structured_control_flow::Block* block = nullptr;
    data_flow::AccessNode* t = nullptr;
    data_flow::AccessNode* out = nullptr;

    Split() {
        for (auto* name : {"a", "b", "c", "out", "t_out"}) {
            builder.add_container(name, pointer, true);
        }
        builder.add_container("t", element);
        auto zero = symbolic::zero();
        block = &builder.add_block(builder.subject().root());
        auto& mul = builder.add_tasklet(*block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(*block, builder.add_access(*block, "a"), mul, "_in1", {zero}, pointer);
        builder.add_computational_memlet(*block, builder.add_access(*block, "b"), mul, "_in2", {zero}, pointer);
        t = &builder.add_access(*block, "t");
        builder.add_computational_memlet(*block, mul, "_out", *t, {}, element);
        auto& add = builder.add_tasklet(*block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(*block, *t, add, "_in1", {}, element);
        builder.add_computational_memlet(*block, builder.add_access(*block, "c"), add, "_in2", {zero}, pointer);
        out = &builder.add_access(*block, "out");
        builder.add_computational_memlet(*block, add, "_out", *out, {zero}, pointer);
        auto& assign = builder.add_tasklet(*block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(*block, *t, assign, "_in", {}, element);
        builder.add_computational_memlet(*block, assign, "_out", builder.add_access(*block, "t_out"), {zero}, pointer);
    }

    static std::multiset<std::string> containers(structured_control_flow::Block& of) {
        std::multiset<std::string> names;
        for (auto* access : of.dataflow().data_nodes()) {
            names.insert(access->data());
        }
        return names;
    }
};

} // namespace

TEST(BlockSplitTest, ComputesAScalarFirst) {
    Split split;
    analysis::AnalysisManager analysis_manager(split.builder.subject());
    code_motion::transformations::BlockSplit transformation(*split.block, *split.t);
    ASSERT_TRUE(transformation.can_be_applied(split.builder, analysis_manager));
    transformation.apply(split.builder, analysis_manager);

    auto& root = split.builder.subject().root();
    ASSERT_EQ(root.size(), 2);
    EXPECT_EQ(&root.at(0), transformation.first());
    EXPECT_EQ(Split::containers(*transformation.first()), (std::multiset<std::string>{"a", "b", "t"}));
    // The rest reads t where the first block left it.
    EXPECT_EQ(Split::containers(*split.block), (std::multiset<std::string>{"c", "out", "t", "t_out"}));
    EXPECT_EQ(split.block->dataflow().in_degree(*split.t), 0);
}

TEST(BlockSplitTest, ComputesAStoreFirstFromACopyOfItsScalars) {
    Split split;
    analysis::AnalysisManager analysis_manager(split.builder.subject());
    code_motion::transformations::BlockSplit transformation(*split.block, *split.out);
    ASSERT_TRUE(transformation.can_be_applied(split.builder, analysis_manager));
    transformation.apply(split.builder, analysis_manager);

    EXPECT_EQ(Split::containers(*transformation.first()), (std::multiset<std::string>{"a", "b", "c", "out", "t_split0"}));
    // The rest still computes t, for t_out, and no longer out.
    EXPECT_EQ(Split::containers(*split.block), (std::multiset<std::string>{"a", "b", "t", "t_out"}));
}

TEST(BlockSplitTest, RejectsScalarsALaterBlockReadsAsTheBlockLeavesThem) {
    Split split;
    auto& later = split.builder.add_block(split.builder.subject().root());
    auto& assign = split.builder.add_tasklet(later, data_flow::TaskletCode::assign, "_out", {"_in"});
    split.builder
        .add_computational_memlet(later, split.builder.add_access(later, "t"), assign, "_in", {}, split.element);
    split.builder.add_computational_memlet(
        later, assign, "_out", split.builder.add_access(later, "c"), {symbolic::one()}, split.pointer
    );

    analysis::AnalysisManager analysis_manager(split.builder.subject());
    code_motion::transformations::BlockSplit transformation(*split.block, *split.out);
    EXPECT_FALSE(transformation.can_be_applied(split.builder, analysis_manager));
}

TEST(BlockSplitTest, KeepsLibraryNodesItDoesNotSplit) {
    Split split;
    auto& memset =
        split.builder
            .add_library_node<stdlib::MemsetNode>(*split.block, DebugInfo(), symbolic::zero(), symbolic::integer(4));
    split.builder.add_computational_memlet(
        *split.block, split.builder.add_access(*split.block, "c"), memset, "_ptr", {}, split.pointer
    );

    analysis::AnalysisManager analysis_manager(split.builder.subject());
    code_motion::transformations::BlockSplit transformation(*split.block, *split.t);
    ASSERT_TRUE(transformation.can_be_applied(split.builder, analysis_manager));
    transformation.apply(split.builder, analysis_manager);

    EXPECT_EQ(split.block->dataflow().library_nodes().size(), 1);
}

TEST(BlockSplitTest, RejectsTargetsTheBlockAlsoReadsTheOldValueOf) {
    // t_out[0] = out[0]; t = a[0] * b[0]; out[0] = t + c[0]: splitting out first would copy the new out[0].
    Split split;
    auto& assign = split.builder.add_tasklet(*split.block, data_flow::TaskletCode::assign, "_out", {"_in"});
    split.builder.add_computational_memlet(
        *split.block, split.builder.add_access(*split.block, "out"), assign, "_in", {symbolic::zero()}, split.pointer
    );
    split.builder.add_computational_memlet(
        *split.block, assign, "_out", split.builder.add_access(*split.block, "t_out"), {symbolic::one()}, split.pointer
    );

    analysis::AnalysisManager analysis_manager(split.builder.subject());
    code_motion::transformations::BlockSplit transformation(*split.block, *split.out);
    EXPECT_FALSE(transformation.can_be_applied(split.builder, analysis_manager));
}
