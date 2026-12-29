#include <gtest/gtest.h>

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/stdlib/memmove.h"
#include "sdfg/data_flow/pointer_metadata.h"
#include "sdfg/symbolic/symbolic.h"

using namespace sdfg;

namespace {

symbolic::Expression convex_size(const data_flow::MemoryAccessPatternType& pattern) {
    auto* convex = dynamic_cast<const data_flow::ConvexAccessPattern*>(pattern.get());
    return convex ? convex->size() : SymEngine::null;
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
