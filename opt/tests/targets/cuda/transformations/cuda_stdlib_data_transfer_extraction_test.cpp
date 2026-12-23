#include <gtest/gtest.h>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/stdlib/memset.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/targets/cuda/cuda.h"
#include "sdfg/targets/cuda/cuda_data_offloading_node.h"
#include "sdfg/targets/cuda/transformations/cuda_stdlib_data_transfer_extraction.h"

using namespace sdfg;

TEST(CUDAStdlibDataTransferExtractionTest, MemsetCanBeApplied) {
    builder::StructuredSDFGBuilder builder("sdfg_memset", FunctionType_CPU);
    auto& sdfg = builder.subject();

    auto num = symbolic::integer(1024);
    auto value = symbolic::zero();

    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer ptr_type(desc);

    builder.add_container("buf", ptr_type);

    auto [block, memset_node] = stdlib::add_memset_block(builder, sdfg.root(), "buf", value, num, ptr_type);
    memset_node.set_implementation_type(cuda::ImplementationType_CUDAWithTransfers);

    analysis::AnalysisManager analysis_manager(sdfg);

    cuda::CUDAStdlibDataTransferExtraction expansion(memset_node);
    EXPECT_TRUE(expansion.can_be_applied(builder, analysis_manager));
}

TEST(CUDAStdlibDataTransferExtractionTest, MemsetApply) {
    builder::StructuredSDFGBuilder builder("sdfg_memset", FunctionType_CPU);
    auto& sdfg = builder.subject();

    auto num = symbolic::integer(1024);
    auto value = symbolic::zero();

    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer ptr_type(desc);

    builder.add_container("buf", ptr_type);

    auto [block, memset_node] = stdlib::add_memset_block(builder, sdfg.root(), "buf", value, num, ptr_type);
    auto* buf_node = *block.dataflow().data_nodes().begin();
    memset_node.set_implementation_type(cuda::ImplementationType_CUDAWithTransfers);

    analysis::AnalysisManager analysis_manager(sdfg);

    cuda::CUDAStdlibDataTransferExtraction expansion(memset_node);
    ASSERT_TRUE(expansion.can_be_applied(builder, analysis_manager));
    expansion.apply(builder, analysis_manager);

    // After apply: implementation type should be WithoutTransfers
    EXPECT_EQ(memset_node.implementation_type().value(), cuda::ImplementationType_CUDAWithoutTransfers.value());

    // The root sequence should now have 3 blocks:
    // alloc_device, memset_block, copy_from_device_and_dealloc
    EXPECT_EQ(sdfg.root().size(), 3);

    // The output access node should now reference a device container
    EXPECT_NE(buf_node->data().find(cuda::CUDA_DEVICE_PREFIX), std::string::npos);
}

TEST(CUDAStdlibDataTransferExtractionTest, MemsetOfOpaqueBufferTransfersTheMemletType) {
    // `buf` is declared `void*` and memset through a `float*` memlet: the transfers take the memlet type.
    builder::StructuredSDFGBuilder builder("sdfg_memset_opaque", FunctionType_CPU);
    auto& sdfg = builder.subject();

    types::Pointer ptr_type{types::Scalar(types::PrimitiveType::Float)};
    builder.add_container("buf", types::Pointer(), true);

    auto [block, memset_node] =
        stdlib::add_memset_block(builder, sdfg.root(), "buf", symbolic::zero(), symbolic::integer(1024), ptr_type);
    memset_node.set_implementation_type(cuda::ImplementationType_CUDAWithTransfers);

    analysis::AnalysisManager analysis_manager(sdfg);
    cuda::CUDAStdlibDataTransferExtraction expansion(memset_node);
    ASSERT_TRUE(expansion.can_be_applied(builder, analysis_manager));
    expansion.apply(builder, analysis_manager);

    size_t transfer_memlets = 0;
    for (size_t index = 0; index < sdfg.root().size(); ++index) {
        auto& transfer_block = static_cast<structured_control_flow::Block&>(sdfg.root().at(index));
        for (auto& memlet : transfer_block.dataflow().edges()) {
            if (dynamic_cast<const cuda::CUDADataOffloadingNode*>(&memlet.src()) == nullptr &&
                dynamic_cast<const cuda::CUDADataOffloadingNode*>(&memlet.dst()) == nullptr) {
                continue;
            }
            ++transfer_memlets;
            EXPECT_EQ(memlet.base_type(), ptr_type);
        }
    }
    EXPECT_EQ(transfer_memlets, 3u);
}

TEST(CUDAStdlibDataTransferExtractionTest, MemsetWrongImplType) {
    builder::StructuredSDFGBuilder builder("sdfg_memset", FunctionType_CPU);
    auto& sdfg = builder.subject();

    auto num = symbolic::integer(1024);
    auto value = symbolic::zero();

    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer ptr_type(desc);

    builder.add_container("buf", ptr_type);

    auto [block, memset_node] = stdlib::add_memset_block(builder, sdfg.root(), "buf", value, num, ptr_type);
    // Use WithoutTransfers — expansion should not apply
    memset_node.set_implementation_type(cuda::ImplementationType_CUDAWithoutTransfers);

    analysis::AnalysisManager analysis_manager(sdfg);

    cuda::CUDAStdlibDataTransferExtraction expansion(memset_node);
    EXPECT_FALSE(expansion.can_be_applied(builder, analysis_manager));
}

TEST(CUDAStdlibDataTransferExtractionTest, MemsetNoneImplType) {
    builder::StructuredSDFGBuilder builder("sdfg_memset", FunctionType_CPU);
    auto& sdfg = builder.subject();

    auto num = symbolic::integer(1024);
    auto value = symbolic::zero();

    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer ptr_type(desc);

    builder.add_container("buf", ptr_type);

    auto [block, memset_node] = stdlib::add_memset_block(builder, sdfg.root(), "buf", value, num, ptr_type);
    // Default ImplementationType_NONE — expansion should not apply

    analysis::AnalysisManager analysis_manager(sdfg);

    cuda::CUDAStdlibDataTransferExtraction expansion(memset_node);
    EXPECT_FALSE(expansion.can_be_applied(builder, analysis_manager));
}

TEST(CUDAStdlibDataTransferExtractionTest, MemsetSerialization) {
    builder::StructuredSDFGBuilder builder("sdfg_memset", FunctionType_CPU);
    auto& sdfg = builder.subject();

    auto num = symbolic::integer(1024);
    auto value = symbolic::zero();

    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer ptr_type(desc);

    builder.add_container("buf", ptr_type);

    auto [block, memset_node] = stdlib::add_memset_block(builder, sdfg.root(), "buf", value, num, ptr_type);

    memset_node.set_implementation_type(cuda::ImplementationType_CUDAWithTransfers);

    cuda::CUDAStdlibDataTransferExtraction expansion(memset_node);

    nlohmann::json j;
    expansion.to_json(j);

    EXPECT_EQ(j["transformation_type"], "CUDAStdlibDataTransferExtraction");
    EXPECT_TRUE(j.contains("subgraph"));
    EXPECT_EQ(j["subgraph"]["0"]["element_id"], memset_node.element_id());
}
