#include <gtest/gtest.h>

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h"
#include "sdfg/data_flow/pointer_metadata.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/targets/gpu/gpu_mma_fragment.h"
#include "sdfg/targets/gpu/gpu_mma_fragment_load_node.h"
#include "sdfg/targets/gpu/gpu_mma_fragment_store_node.h"

using namespace sdfg;

TEST(GpuMmaPointerAccessTest, StoreWithUnspecifiedLayoutHasUnknownExtent) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& block = builder.add_block(builder.subject().root());
    gpu::GpuMmaFromMemoryLayout layout{
        .offset = symbolic::zero(), .ldstride = symbolic::integer(16), .layout = gpu::MMA_LAYOUT_UNSPECIFIED
    };
    auto& node = builder.add_library_node<gpu::GpuMmaFragmentStoreNode>(
        block,
        DebugInfo(),
        gpu::MmaBlockSize(16, 16, 16),
        gpu::MmaFragmentType::C,
        layout,
        types::PrimitiveType::Float,
        data_flow::ImplementationType_NONE
    );

    auto meta = node.pointer_access_type(gpu::GpuMmaFragmentStoreNode::PTR_INPUT_IDX);
    ASSERT_NE(meta, nullptr);
    EXPECT_TRUE(meta->may_contain_writes());
    EXPECT_FALSE(meta->may_contain_reads());
    // Without a layout the written elements are unknown; there must be no pattern with a placeholder size.
    EXPECT_EQ(meta->access_write_pattern(), nullptr);
}

TEST(GpuMmaPointerAccessTest, LoadAndStoreReportTheirTileLayout) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& block = builder.add_block(builder.subject().root());
    auto offset = symbolic::symbol("g");
    gpu::GpuMmaFromMemoryLayout layout{
        .offset = offset, .ldstride = symbolic::integer(1024), .layout = gpu::MMA_LAYOUT_ROW_MAJOR
    };
    gpu::MmaBlockSize block_size(16, 16, 16);
    auto& load = builder.add_library_node<gpu::GpuMmaFragmentLoadNode>(
        block,
        DebugInfo(),
        block_size,
        gpu::MmaFragmentType::A,
        layout,
        types::PrimitiveType::Half,
        data_flow::ImplementationType_NONE
    );
    auto& store = builder.add_library_node<gpu::GpuMmaFragmentStoreNode>(
        block,
        DebugInfo(),
        block_size,
        gpu::MmaFragmentType::C,
        layout,
        types::PrimitiveType::Float,
        data_flow::ImplementationType_NONE
    );

    math::tensor::TensorLayout
        expected({symbolic::integer(16), symbolic::integer(16)}, {symbolic::integer(1024), symbolic::one()}, offset);

    auto read = load.pointer_access_type(gpu::GpuMmaFragmentLoadNode::PTR_INPUT_IDX);
    ASSERT_NE(read, nullptr);
    auto read_pattern = read->access_read_pattern();
    ASSERT_NE(read_pattern, nullptr);
    ASSERT_NE(read_pattern->layout(), nullptr);
    EXPECT_EQ(*read_pattern->layout(), expected);

    auto write = store.pointer_access_type(gpu::GpuMmaFragmentStoreNode::PTR_INPUT_IDX);
    ASSERT_NE(write, nullptr);
    auto write_pattern = write->access_write_pattern();
    ASSERT_NE(write_pattern, nullptr);
    ASSERT_NE(write_pattern->layout(), nullptr);
    EXPECT_EQ(*write_pattern->layout(), expected);
}
