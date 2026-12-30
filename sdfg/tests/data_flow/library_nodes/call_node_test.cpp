#include "sdfg/data_flow/library_nodes/call_node.h"

#include <gtest/gtest.h>

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/pointer_metadata.h"
#include "sdfg/symbolic/symbolic.h"

using namespace sdfg;

TEST(CallNodeTest, PointerAccessTypeIsPerInput) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& block = builder.add_block(builder.subject().root());

    std::vector<data_flow::PointerAccessType> metas;
    metas.push_back(data_flow::PointerAccessMeta::create_full_write_only(symbolic::integer(8), true));
    metas.push_back(data_flow::PointerAccessMeta::create_read_only(symbolic::integer(4), true));
    metas.push_back(nullptr);
    auto& node = builder.add_library_node<data_flow::CallNode>(
        block,
        DebugInfo(),
        "f",
        std::vector<std::string>{},
        std::vector<std::string>{"_out", "_in", "_unknown", "_extra"},
        std::move(metas)
    );

    // Each input reports its own metadata, not the one of the first input.
    auto out = node.pointer_access_type(0);
    ASSERT_NE(out, nullptr);
    EXPECT_TRUE(out->may_contain_writes());
    EXPECT_FALSE(out->may_contain_reads());

    auto in = node.pointer_access_type(1);
    ASSERT_NE(in, nullptr);
    EXPECT_TRUE(in->may_contain_reads());
    EXPECT_FALSE(in->may_contain_writes());
    auto* in_pattern = dynamic_cast<const data_flow::ConvexAccessPattern*>(in->access_read_pattern().get());
    ASSERT_NE(in_pattern, nullptr);
    EXPECT_TRUE(symbolic::eq(in_pattern->size(), symbolic::integer(4)));

    // A missing entry and inputs without an entry are unknown.
    EXPECT_EQ(node.pointer_access_type(2), nullptr);
    EXPECT_EQ(node.pointer_access_type(3), nullptr);
    EXPECT_EQ(node.pointer_access_type(-1), nullptr);
}
