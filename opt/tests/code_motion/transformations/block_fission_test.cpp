#include "sdfg/code_motion/transformations/block_fission.h"

#include <gtest/gtest.h>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"

using namespace sdfg;
using code_motion::transformations::BlockFission;

namespace {

types::Pointer pointer() {
    return types::Pointer(types::Scalar(types::PrimitiveType::Double));
}

void containers(builder::StructuredSDFGBuilder& builder) {
    types::Scalar index(types::PrimitiveType::Int64);
    builder.add_container("i", index, true);
    builder.add_container("s", index);
    for (auto name : {"A", "B", "C", "D"}) {
        builder.add_container(name, pointer(), true);
    }
}

/// dst[index] = src[index] in @p block.
void copy(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Block& block,
    const std::string& src,
    const std::string& dst,
    const symbolic::Expression& index
) {
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, builder.add_access(block, src), tasklet, "_in", {index}, pointer());
    builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, dst), {index}, pointer());
}

/// The containers the access nodes of @p block name.
std::set<std::string> data(structured_control_flow::Block& block) {
    std::set<std::string> names;
    for (auto& node : block.dataflow().nodes()) {
        if (auto* access = dynamic_cast<data_flow::AccessNode*>(&node)) {
            names.insert(access->data());
        }
    }
    return names;
}

} // namespace

TEST(BlockFissionTest, IndependentStatementsGetBlocksOfTheirOwn) {
    // B[i] = A[i]; D[i] = 0; C[i] = 0, one constant feeding both: the stores of 0 copy it.
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    containers(builder);
    auto& root = builder.subject().root();
    auto i = symbolic::symbol("i");
    auto& block = builder.add_block(root);
    copy(builder, block, "A", "B", i);
    auto& zero = builder.add_constant(block, "0.0", types::Scalar(types::PrimitiveType::Double));
    for (auto name : {"D", "C"}) {
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, zero, tasklet, "_in", {}, types::Scalar(types::PrimitiveType::Double));
        builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, name), {i}, pointer());
    }
    analysis::AnalysisManager analysis_manager(builder.subject());
    BlockFission fission(block);
    ASSERT_TRUE(fission.can_be_applied(builder, analysis_manager));
    fission.apply(builder, analysis_manager);
    ASSERT_EQ(root.size(), 3);
    ASSERT_EQ(fission.parts().size(), 3);
    EXPECT_EQ(fission.parts().back(), &block);
    std::set<std::set<std::string>> parts;
    for (size_t k = 0; k < root.size(); ++k) {
        auto& part = static_cast<structured_control_flow::Block&>(root.at(k));
        EXPECT_EQ(&part, fission.parts()[k]);
        EXPECT_EQ(part.dataflow().nodes().size(), 3);
        parts.insert(data(part));
    }
    std::set<std::set<std::string>> expected{{"A", "B"}, {"0.0", "C"}, {"0.0", "D"}};
    EXPECT_EQ(parts, expected);
}

TEST(BlockFissionTest, ComponentsSharingAWrittenContainerStay) {
    // B[i] = A[i]; C[i] = B[i + 1]: unordered in the block, ordered once split.
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    containers(builder);
    auto i = symbolic::symbol("i");
    auto& block = builder.add_block(builder.subject().root());
    copy(builder, block, "A", "B", i);
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(
        block, builder.add_access(block, "B"), tasklet, "_in", {symbolic::add(i, symbolic::one())}, pointer()
    );
    builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, "C"), {i}, pointer());
    analysis::AnalysisManager analysis_manager(builder.subject());
    EXPECT_FALSE(BlockFission(block).can_be_applied(builder, analysis_manager));
}

TEST(BlockFissionTest, ComponentAddressingByAnotherOnesScalarStays) {
    // s = i; C[s] = D[s]: the second uses the scalar the first writes as a symbol.
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    containers(builder);
    auto& block = builder.add_block(builder.subject().root());
    types::Scalar index(types::PrimitiveType::Int64);
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, builder.add_access(block, "i"), tasklet, "_in", {}, index);
    builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, "s"), {}, index);
    copy(builder, block, "D", "C", symbolic::symbol("s"));
    analysis::AnalysisManager analysis_manager(builder.subject());
    EXPECT_FALSE(BlockFission(block).can_be_applied(builder, analysis_manager));
}

TEST(BlockFissionTest, OneComponentStays) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    containers(builder);
    auto& block = builder.add_block(builder.subject().root());
    copy(builder, block, "A", "B", symbolic::symbol("i"));
    analysis::AnalysisManager analysis_manager(builder.subject());
    EXPECT_FALSE(BlockFission(block).can_be_applied(builder, analysis_manager));
}
