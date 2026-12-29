#include <gtest/gtest.h>

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/invoke_node.h"
#include "sdfg/data_flow/library_nodes/metadata_node.h"
#include "sdfg/data_flow/library_nodes/stdlib/memmove.h"
#include "sdfg/data_flow/pointer_metadata.h"
#include "sdfg/symbolic/symbolic.h"

using namespace sdfg;

namespace {

symbolic::Expression convex_size(const data_flow::MemoryAccessPatternType& pattern) {
    auto* convex = dynamic_cast<const data_flow::ConvexAccessPattern*>(pattern.get());
    return convex ? convex->size() : SymEngine::null;
}

// Opaque nodes must be described as the worst case: any read, any write, the pointer may be kept.
void expect_opaque(const data_flow::PointerAccessType& meta) {
    ASSERT_NE(meta, nullptr);
    EXPECT_TRUE(meta->may_contain_reads());
    EXPECT_TRUE(meta->may_contain_writes());
    EXPECT_FALSE(meta->no_capture());
    EXPECT_FALSE(meta->invalidated_after());
    EXPECT_EQ(meta->access_read_pattern(), nullptr);
    EXPECT_EQ(meta->access_write_pattern(), nullptr);
}

} // namespace

TEST(MemmoveNodeTest, PointerAccessTypeCoversCountBytes) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& block = builder.add_block(builder.subject().root());
    auto count = symbolic::symbol("n");
    auto& node = builder.add_library_node<stdlib::MemmoveNode>(block, DebugInfo(), count);

    auto dst = node.pointer_access_type(0);
    ASSERT_NE(dst, nullptr);
    EXPECT_TRUE(dst->may_contain_writes());
    EXPECT_FALSE(dst->may_contain_reads());
    EXPECT_TRUE(dst->no_capture());
    EXPECT_TRUE(symbolic::eq(convex_size(dst->access_write_pattern()), count));

    auto src = node.pointer_access_type(1);
    ASSERT_NE(src, nullptr);
    EXPECT_TRUE(src->may_contain_reads());
    EXPECT_FALSE(src->may_contain_writes());
    EXPECT_TRUE(src->no_capture());
    EXPECT_TRUE(symbolic::eq(convex_size(src->access_read_pattern()), count));
    EXPECT_TRUE(src->access_read_pattern()->every_element_accessed());

    EXPECT_EQ(node.pointer_access_type(2), nullptr);
}

TEST(InvokeNodeTest, PointerAccessTypeIsConservative) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& block = builder.add_block(builder.subject().root());
    auto& node = builder.add_library_node<data_flow::InvokeNode>(
        block, DebugInfo(), "f", std::vector<std::string>{"_ret"}, std::vector<std::string>{"_a", "_b"}
    );

    expect_opaque(node.pointer_access_type(0));
    expect_opaque(node.pointer_access_type(1));
    EXPECT_EQ(node.pointer_access_type(2), nullptr);
    EXPECT_EQ(node.pointer_access_type(-1), nullptr);
}

TEST(MetadataNodeTest, PointerAccessTypeIsConservative) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& block = builder.add_block(builder.subject().root());
    auto& node = builder.add_library_node<data_flow::MetadataNode>(
        block,
        DebugInfo(),
        std::vector<std::string>{},
        std::vector<std::string>{"_a"},
        std::unordered_map<std::string, std::string>{}
    );

    expect_opaque(node.pointer_access_type(0));
    EXPECT_EQ(node.pointer_access_type(1), nullptr);
}
