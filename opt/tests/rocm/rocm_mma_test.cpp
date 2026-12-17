#include "sdfg/targets/gpu/gpu_mma_expander.h"

#include <functional>
#include <gtest/gtest.h>
#include <memory>
#include <sdfg/serializer/json_serializer.h>
#include <set>
#include <strstream>

#include "sdfg/analysis/analysis.h"
#include "sdfg/analysis/loop_analysis.h"
#include "sdfg/codegen/code_generators/cpp_code_generator.h"
#include "sdfg/codegen/language_extensions/c_language_extension.h"
#include "sdfg/codegen/utils.h"
#include "sdfg/data_flow/library_nodes/barrier_local_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h"
#include "sdfg/loops/transformations/loop_tiling.h"
#include "sdfg/passes/expansion/library_node_expansion_pass.h"
#include "sdfg/structured_control_flow/for.h"
#include "sdfg/structured_control_flow/if_else.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/structured_control_flow/reduce.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/targets/gpu/gpu_mma_fill_node.h"
#include "sdfg/targets/gpu/gpu_mma_fragment.h"
#include "sdfg/targets/gpu/gpu_mma_fragment_eltwise_add_node.h"
#include "sdfg/targets/gpu/gpu_mma_fragment_load_node.h"
#include "sdfg/targets/gpu/gpu_mma_fragment_store_node.h"
#include "sdfg/targets/gpu/gpu_mma_interleave.h"
#include "sdfg/targets/gpu/gpu_mma_matmul_node.h"
#include "sdfg/targets/gpu/gpu_offload_schedule_type.h"
#include "sdfg/targets/gpu/gpu_tile_arrival_node.h"
#include "sdfg/targets/gpu/gpu_types.h"
#include "sdfg/targets/rocm/rocm.h"
#include "sdfg/targets/rocm/rocm_arch.h"
#include "sdfg/targets/rocm/rocm_mma_bare_dispatcher.h"
#include "sdfg/tiles/library_nodes/pipeline_node.h"
#include "sdfg/tiles/library_nodes/tile_copy_node.h"
#include "sdfg/tiles/transformations/local_storage.h"
#include "sdfg/tiles/transformations/software_pipelining.h"
#include "sdfg/tiles/transformations/tile_vectorizer.h"
#include "sdfg/transformations/stream_k.h"
#include "sdfg/types/array.h"
#include "sdfg/types/tensor.h"
#include "sdfg/visitor/for_each.h"
#include "sdfg_debug_dump.h"

namespace test::utils {

struct TestCodeSnippet {
    std::string name;
    bool as_file;
    std::string extension;
    std::string content;
};

struct TestCodegenOut {
    std::string main_function;
    std::unordered_map<std::string, TestCodeSnippet> snippets;

    TestCodegenOut(
        const std::string& main_function, const std::unordered_map<std::string, sdfg::codegen::CodeSnippet>& snippets
    )
        : main_function(main_function) {
        for (const auto& [name, snippet] : snippets) {
            this->snippets[name] = TestCodeSnippet{
                .name = name,
                .as_file = snippet.is_as_file(),
                .extension = snippet.extension(),
                .content = snippet.stream().str()
            };
        }
    }
};

TestCodegenOut test_codegen(sdfg::StructuredSDFG& sdfg, const std::string& group = "code", bool dump = true) {
    sdfg::analysis::AnalysisManager ana(sdfg);
    auto instr_plan = sdfg::codegen::InstrumentationPlan::none(sdfg);
    auto cap_plan = sdfg::codegen::ArgCapturePlan::none(sdfg);
    auto snippetFactory = std::make_shared<sdfg::codegen::CodeSnippetFactory>();
    sdfg::codegen::CPPCodeGenerator codegen(sdfg, ana, *instr_plan, *cap_plan, snippetFactory);
    codegen.generate();
    std::stringstream ss;
    codegen.append_function_source(ss);

    if (dump) {
        if (auto dir = get_test_output_dir()) {
            auto out_dir = dir.value() / group;
            std::filesystem::create_directories(out_dir);
            auto main_file = out_dir / "main.cpp";
            std::ofstream ofs(main_file.c_str(), std::ofstream::out);
            ofs << ss.str();
            ofs.close();
            for (auto& [name, snippet] : codegen.library_snippets()) {
                auto snippet_file = out_dir / (name + "." + snippet.extension());
                std::ofstream ofs_snippet(snippet_file.c_str(), std::ofstream::out);
                ofs_snippet << snippet.stream().str();
                ofs_snippet.close();
            }
        }
    }

    return TestCodegenOut(ss.str(), codegen.library_snippets());
}

} // namespace test::utils

namespace sdfg::rocm {

static std::tuple<Block&, math::tensor::MatMulNode&> build_offloaded_mma_structure(
    builder::StructuredSDFGBuilder& builder,
    int M,
    int N,
    int K,
    int tile_m,
    int tile_n,
    int tile_k,
    const gpu::GpuArch& arch,
    bool b_k_major = false,
    types::PrimitiveType input_type = types::PrimitiveType::Half,
    types::PrimitiveType output_type = types::PrimitiveType::Half
) {
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar base_desc(input_type);
    types::Pointer dev_pointer_type(base_desc);
    dev_pointer_type.storage_type(types::StorageType::AMD_Generic());
    types::Scalar out_desc(output_type);
    types::Pointer out_pointer_type(out_desc);
    out_pointer_type.storage_type(types::StorageType::AMD_Generic());
    types::Scalar index_desc(types::PrimitiveType::Int32);
    index_desc.storage_type(types::StorageType::AMD_Generic());

    // Matrix pointers (device buffers) and the map induction variables.
    builder.add_container("A", dev_pointer_type, true);
    builder.add_container("B", dev_pointer_type, true);
    builder.add_container("C", out_pointer_type, true);
    builder.add_container("block_row", index_desc);
    builder.add_container("block_col", index_desc);

    auto row = symbolic::symbol("block_row");
    auto col = symbolic::symbol("block_col");

    // Outer map over the rows of C: i = 0, TILE, 2*TILE, ...
    auto& map_row = builder.add_map(
        root,
        row,
        symbolic::Lt(row, symbolic::integer(M)),
        symbolic::integer(0),
        symbolic::add(row, symbolic::integer(tile_m)),
        gpu::ScheduleType_GPU_Offload::create(
            arch,
            gpu::TargetLevel::Y_GRID,
            SymEngine::rcp_dynamic_cast<
                const SymEngine::Integer>(symbolic::ceil_div(symbolic::integer(M), symbolic::integer(tile_m)))
        )
    );

    // Inner map over the columns of C: j = 0, TILE, 2*TILE, ...
    auto& map_col = builder.add_map(
        map_row.root(),
        col,
        symbolic::Lt(col, symbolic::integer(N)),
        symbolic::integer(0),
        symbolic::add(col, symbolic::integer(tile_n)),
        gpu::ScheduleType_GPU_Offload::create(
            arch,
            gpu::TargetLevel::X_GRID,
            SymEngine::rcp_dynamic_cast<
                const SymEngine::Integer>(symbolic::ceil_div(symbolic::integer(N), symbolic::integer(tile_n)))
        )
    );

    auto& block = builder.add_block(map_col.root());

    auto& a_node = builder.add_access(block, "A");
    auto& b_node = builder.add_access(block, "B");
    auto& c_node = builder.add_access(block, "C");

    // Slice layouts for this (i, j) tile. Strides follow the row-major layout of the
    // full matrices, while the offset selects the tile inside the base pointer.
    //   A tile: [TILE, K]  starting at row i           -> offset i * K
    //   B tile: [K, TILE]  starting at column j        -> offset j
    //   C tile: [TILE, TILE] starting at (i, j)        -> offset i * N + j
    math::tensor::TensorLayout a_layout(
        {symbolic::integer(tile_m), symbolic::integer(K)},
        {symbolic::integer(K), symbolic::integer(1)},
        symbolic::mul(row, symbolic::integer(K))
    );
    // K-major B (C = A @ W^T with W[N][K] row-major): column-major [K, TILE] slice at row j of W.
    math::tensor::TensorLayout b_layout = b_k_major ? math::tensor::TensorLayout(
                                                          {symbolic::integer(K), symbolic::integer(tile_n)},
                                                          {symbolic::integer(1), symbolic::integer(K)},
                                                          symbolic::mul(col, symbolic::integer(K))
                                                      )
                                                    : math::tensor::TensorLayout(
                                                          {symbolic::integer(K), symbolic::integer(tile_n)},
                                                          {symbolic::integer(N), symbolic::integer(1)},
                                                          col
                                                      );
    math::tensor::TensorLayout c_layout(
        {symbolic::integer(tile_m), symbolic::integer(tile_n)},
        {symbolic::integer(N), symbolic::integer(1)},
        symbolic::add(symbolic::mul(row, symbolic::integer(N)), col)
    );

    types::Tensor a_tensor(base_desc, a_layout);
    types::Tensor b_tensor(base_desc, b_layout);
    types::Tensor c_tensor(out_desc, c_layout);

    auto matmul_types = input_type == output_type
                            ? math::tensor::ContractionTypes::uniform(input_type)
                            : math::tensor::ContractionTypes{input_type, types::PrimitiveType::Void, output_type};
    auto& matmul_node = static_cast<math::tensor::MatMulNode&>(builder.add_library_node<math::tensor::MatMulNode>(
        block, DebugInfo(), a_layout, b_layout, matmul_types, &c_layout
    ));

    builder.add_computational_memlet(block, a_node, matmul_node, "A", {}, a_tensor, block.debug_info());
    builder.add_computational_memlet(block, b_node, matmul_node, "B", {}, b_tensor, block.debug_info());
    builder.add_computational_memlet(block, c_node, matmul_node, "Y", {}, c_tensor, block.debug_info());

    return {block, matmul_node};
}

/// The single GpuMmaMatmulNode produced by expansion; its block size is the one actually applied.
static const gpu::GpuMmaMatmulNode* find_mma_matmul(structured_control_flow::ControlFlowNode& root) {
    const gpu::GpuMmaMatmulNode* found = nullptr;
    visitor::for_each_block(root, [&](structured_control_flow::Block& b) {
        for (auto* lib : b.dataflow().library_nodes()) {
            if (auto* mma = dynamic_cast<gpu::GpuMmaMatmulNode*>(lib)) {
                found = mma;
            }
        }
    });
    return found;
}

TEST(ROCMMMATest, 1K_1K_1K_16x16_gfx1201) {
    constexpr int M = 1024; // rows of A / C
    constexpr int N = 1024; // cols of B / C
    constexpr int K = 1024; // contraction dimension
    constexpr int TILE = 16; // MMA-friendly tile width for the outer maps

    auto& arch = gpu::rocm::ROCM_ARCH_GFX1201;

    sdfg::builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto [block, matmul_node] = build_offloaded_mma_structure(builder, M, N, K, TILE, TILE, 16, arch);

    dump_sdfg(builder.subject(), "0.init");

    EXPECT_NO_THROW(builder.subject().validate());

    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch));

    dump_sdfg(builder.subject(), "1.expanded");

    EXPECT_NO_THROW(builder.subject().validate());

    test::utils::test_codegen(builder.subject(), "result", true);
}

TEST(ROCMMMATest, 1K_1K_1K_32x32_gfx1201) {
    constexpr int M = 1024; // rows of A / C
    constexpr int N = 1024; // cols of B / C
    constexpr int K = 1024; // contraction dimension
    constexpr int TILE = 32; // MMA-friendly tile width for the outer maps

    auto& arch = gpu::rocm::ROCM_ARCH_GFX1201;

    sdfg::builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto [block, matmul_node] = build_offloaded_mma_structure(builder, M, N, K, TILE, TILE, 16, arch);

    dump_sdfg(builder.subject(), "0.init");

    EXPECT_NO_THROW(builder.subject().validate());

    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch));

    dump_sdfg(builder.subject(), "1.expanded");

    EXPECT_NO_THROW(builder.subject().validate());

    test::utils::test_codegen(builder.subject(), "result", true);
}

TEST(ROCMMMATest, 1K_1K_1K_64x64_gfx1201) {
    constexpr int M = 1024; // rows of A / C
    constexpr int N = 1024; // cols of B / C
    constexpr int K = 1024; // contraction dimension
    constexpr int TILE = 64; // MMA-friendly tile width for the outer maps

    auto& arch = gpu::rocm::ROCM_ARCH_GFX1201;

    sdfg::builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto [block, matmul_node] = build_offloaded_mma_structure(builder, M, N, K, TILE, TILE, 16, arch);

    dump_sdfg(builder.subject(), "0.init");

    EXPECT_NO_THROW(builder.subject().validate());

    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch));

    dump_sdfg(builder.subject(), "1.expanded");

    EXPECT_NO_THROW(builder.subject().validate());

    test::utils::test_codegen(builder.subject(), "result", true);
}

TEST(ROCMMMATest, 1K_1K_1K_64x64_gfx90a) {
    constexpr int M = 1024; // rows of A / C
    constexpr int N = 1024; // cols of B / C
    constexpr int K = 1024; // contraction dimension
    constexpr int TILE = 64; // MMA-friendly tile width for the outer maps

    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;

    sdfg::builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto [block, matmul_node] = build_offloaded_mma_structure(builder, M, N, K, TILE, TILE, 16, arch);

    dump_sdfg(builder.subject(), "0.init");

    EXPECT_NO_THROW(builder.subject().validate());

    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch));

    dump_sdfg(builder.subject(), "1.expanded");

    EXPECT_NO_THROW(builder.subject().validate());

    test::utils::test_codegen(builder.subject(), "result", true);
}

TEST(ROCMMMATest, 1K_1K_1K_64x64_gfx90a_with_explicit_32x32x8_blocks) {
    constexpr int M = 1024; // rows of A / C
    constexpr int N = 1024; // cols of B / C
    constexpr int K = 1024; // contraction dimension
    constexpr int TILE = 64; // MMA-friendly tile width for the outer maps

    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;

    sdfg::builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto [block, matmul_node] = build_offloaded_mma_structure(builder, M, N, K, TILE, TILE, 16, arch);

    dump_sdfg(builder.subject(), "0.init");

    EXPECT_NO_THROW(builder.subject().validate());

    auto override_block = gpu::MmaBlockSize::parse_block_size("32x32x8");
    ASSERT_EQ(override_block.m, 32);
    ASSERT_EQ(override_block.n, 32);
    ASSERT_EQ(override_block.k, 8);
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::
        expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch, &override_block));

    dump_sdfg(builder.subject(), "1.expanded");

    EXPECT_NO_THROW(builder.subject().validate());

    // The explicit 32x32x8 hint is valid on gfx90a (CDNA) and must drive the emitted MMA.
    auto* mma = find_mma_matmul(builder.subject().root());
    ASSERT_NE(mma, nullptr);
    EXPECT_EQ(mma->mma_block_size().m, 32);
    EXPECT_EQ(mma->mma_block_size().n, 32);
    EXPECT_EQ(mma->mma_block_size().k, 8);
    EXPECT_EQ(mma->implementation_type().value(), gpu::rocm::ImplementationType_ROCM_MMA_BARE.value());
    ASSERT_TRUE(builder.subject().exists("mma_a0"));
    auto regs_storage = builder.subject().storage_type("mma_a0");
    EXPECT_EQ(regs_storage.value(), gpu::rocm::RocmMmaSupport::MMA_REGS_STORAGE_TYPE);

    test::utils::test_codegen(builder.subject(), "result", true);
}

TEST(ROCMMMATest, DefaultBlockSizeIs16x16x16_gfx90a) {
    constexpr int M = 1024; // rows of A / C
    constexpr int N = 1024; // cols of B / C
    constexpr int K = 1024; // contraction dimension
    constexpr int TILE = 64; // MMA-friendly tile width for the outer maps

    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;

    sdfg::builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto [block, matmul_node] = build_offloaded_mma_structure(builder, M, N, K, TILE, TILE, 16, arch);

    EXPECT_NO_THROW(builder.subject().validate());

    // No block-size hint: expansion must fall back to the 16x16x16 default.
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch));

    EXPECT_NO_THROW(builder.subject().validate());

    auto* mma = find_mma_matmul(builder.subject().root());
    ASSERT_NE(mma, nullptr);
    EXPECT_EQ(mma->mma_block_size().m, 16);
    EXPECT_EQ(mma->mma_block_size().n, 16);
    EXPECT_EQ(mma->mma_block_size().k, 16);
}

TEST(ROCMMMATest, ExplicitBlockSizeIgnoredOnRdna_gfx1201) {
    constexpr int M = 1024; // rows of A / C
    constexpr int N = 1024; // cols of B / C
    constexpr int K = 1024; // contraction dimension
    constexpr int TILE = 64; // MMA-friendly tile width for the outer maps

    auto& arch = gpu::rocm::ROCM_ARCH_GFX1201;

    sdfg::builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto [block, matmul_node] = build_offloaded_mma_structure(builder, M, N, K, TILE, TILE, 16, arch);

    EXPECT_NO_THROW(builder.subject().validate());

    // 32x32x8 is CDNA-only; on gfx1201 (RDNA) the hint is invalid and must be ignored,
    // leaving the 16x16x16 default in place.
    auto override_block = gpu::MmaBlockSize::parse_block_size("32x32x8");
    ASSERT_EQ(override_block.m, 32);
    ASSERT_EQ(override_block.n, 32);
    ASSERT_EQ(override_block.k, 8);
    analysis::AnalysisManager analysis_manager(builder.subject());
    auto result = passes::expansion::
        expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch, &override_block));

    EXPECT_NO_THROW(builder.subject().validate());

    EXPECT_FALSE(result.expanded);
}


TEST(ROCMMMATest, ExpansionEmitsWaveMap_gfx90a) {
    constexpr int TILE = 32; // 2x2 waves of 16x16 MMA blocks

    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;

    sdfg::builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto [block, matmul_node] = build_offloaded_mma_structure(builder, 1024, 1024, 1024, TILE, TILE, 16, arch);
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch));
    EXPECT_NO_THROW(builder.subject().validate());

    analysis::AnalysisManager am(builder.subject());
    structured_control_flow::StructuredLoop* x_block = nullptr;
    structured_control_flow::StructuredLoop* y_block = nullptr;
    for (auto* loop : am.get<analysis::LoopAnalysis>().loops()) {
        auto* sl = dynamic_cast<structured_control_flow::StructuredLoop*>(loop);
        if (!sl || sl->schedule_type().category() != structured_control_flow::ScheduleTypeCategory::Offloader) {
            continue;
        }
        auto level = gpu::ScheduleType_GPU_Offload::target_level(sl->schedule_type());
        if (level == gpu::TargetLevel::X_BLOCK) {
            x_block = sl;
        } else if (level == gpu::TargetLevel::Y_BLOCK) {
            y_block = sl;
        }
    }
    ASSERT_NE(x_block, nullptr);
    ASSERT_NE(y_block, nullptr);
    EXPECT_EQ(x_block->indvar()->get_name().rfind("wave_row", 0), 0u);
    EXPECT_EQ(gpu::ScheduleType_GPU_Offload::parallel_size(x_block->schedule_type())->as_int(), 2);
    EXPECT_EQ(gpu::ScheduleType_GPU_Offload::lanes(x_block->schedule_type())->as_int(), 64);
    EXPECT_EQ(gpu::ScheduleType_GPU_Offload::parallel_size(y_block->schedule_type())->as_int(), 2);

    // One unit-stride K-block loop (1024/16 blocks) directly holding loads and MMA; no helper loop.
    std::vector<structured_control_flow::StructuredLoop*> sequential;
    for (auto* loop : am.get<analysis::LoopAnalysis>().loops()) {
        auto* sl = dynamic_cast<structured_control_flow::StructuredLoop*>(loop);
        if (sl && sl->schedule_type().category() != structured_control_flow::ScheduleTypeCategory::Offloader) {
            sequential.push_back(sl);
        }
    }
    ASSERT_EQ(sequential.size(), 1u);
    EXPECT_TRUE(symbolic::eq(sequential.front()->stride(), symbolic::one()));
    EXPECT_TRUE(symbolic::eq(sequential.front()->num_iterations(), symbolic::integer(64)));

    // Fragment addresses use the wave index directly: no thread-index division.
    size_t loads = 0;
    visitor::for_each_block(builder.subject().root(), [&](structured_control_flow::Block& b) {
        for (auto* lib : b.dataflow().library_nodes()) {
            if (auto* load = dynamic_cast<gpu::GpuMmaFragmentLoadNode*>(lib)) {
                ++loads;
                auto s = load->toStr();
                EXPECT_EQ(s.find("idiv"), std::string::npos) << s;
                if (load->fragment_type() == gpu::MmaFragmentType::A) {
                    EXPECT_NE(s.find(x_block->indvar()->get_name()), std::string::npos) << s;
                }
            }
        }
    });
    EXPECT_EQ(loads, 2u); // A, B: a MatMul overwrites C

    auto out = test::utils::test_codegen(builder.subject(), "wave_map", true);
    EXPECT_NE(out.main_function.find("dim3((int)(128), (int)(2), (int)(1))"), std::string::npos) << out.main_function;

    // fp16 inputs accumulate in fp32 (native MFMA accumulator); C/D fragments stay fp16, C zero-filled for the
    // converting add since a MatMul overwrites its output.
    std::string kernels;
    for (auto& [name, snippet] : out.snippets) {
        kernels += snippet.content;
    }
    // The static 128x2 block bounds the kernel, so the compiler may use the full register file.
    EXPECT_NE(kernels.find("__global__ void __launch_bounds__(256) kernel_"), std::string::npos) << kernels;
    EXPECT_NE(kernels.find("rocwmma::accumulator, 16, 16, 16, rocwmma::float32_t> mma_acc"), std::string::npos)
        << kernels;
    EXPECT_NE(kernels.find("rocwmma::accumulator, 16, 16, 16, rocwmma::float16_t> mma_c"), std::string::npos)
        << kernels;
}

namespace {

structured_control_flow::StructuredLoop* find_loop(analysis::AnalysisManager& am, const std::string& indvar) {
    for (auto* loop : am.get<analysis::LoopAnalysis>().loops()) {
        auto* sl = dynamic_cast<structured_control_flow::StructuredLoop*>(loop);
        if (sl && sl->indvar()->get_name() == indvar) {
            return sl;
        }
    }
    return nullptr;
}

/// Strip-mine the MMA K-block loop `tile_k0` into K-panels of @p blocks MMA blocks:
/// `tile_k0_tile0` walks the panels, `tile_k0` (inner) the blocks of one panel.
void strip_mine_k(builder::StructuredSDFGBuilder& builder, size_t blocks) {
    analysis::AnalysisManager am(builder.subject());
    auto* k = find_loop(am, "tile_k0");
    ASSERT_NE(k, nullptr);
    loops::transformations::LoopTiling tiling(*k, blocks, /*simplify_bounds=*/true);
    ASSERT_TRUE(tiling.can_be_applied(builder, am));
    tiling.apply(builder, am);
}

const data_flow::AccessNode* find_access(structured_control_flow::StructuredLoop& loop, const std::string& container) {
    const data_flow::AccessNode* found = nullptr;
    visitor::for_each_block(loop.root(), [&](structured_control_flow::Block& b) {
        for (auto* a : b.dataflow().data_nodes()) {
            if (a->data() == container) {
                found = a;
            }
        }
    });
    return found;
}

const tiles::TileCopyNode* find_copy_from(structured_control_flow::ControlFlowNode& root, const std::string& src) {
    const tiles::TileCopyNode* found = nullptr;
    visitor::for_each_block(root, [&](structured_control_flow::Block& b) {
        for (auto* lib : b.dataflow().library_nodes()) {
            auto* copy = dynamic_cast<tiles::TileCopyNode*>(lib);
            if (!copy) {
                continue;
            }
            for (auto& e : b.dataflow().in_edges(*copy)) {
                auto* a = dynamic_cast<const data_flow::AccessNode*>(&e.src());
                if (e.dst_conn() == "_src" && a && a->data() == src) {
                    found = copy;
                }
            }
        }
    });
    return found;
}

void localize(builder::StructuredSDFGBuilder& builder, const std::string& loop_indvar, bool transpose_b = false) {
    for (const std::string container : {"A", "B"}) {
        analysis::AnalysisManager am(builder.subject());
        auto* loop = find_loop(am, loop_indvar);
        ASSERT_NE(loop, nullptr);
        auto* access = find_access(*loop, container);
        ASSERT_NE(access, nullptr) << container;
        transformations::LocalStorage ls(*loop, *access, false, false, transpose_b && container == "B");
        ASSERT_TRUE(ls.can_be_applied(builder, am)) << container;
        ls.apply(builder, am);
    }
}

/// The fragment load reading the local buffer staged from @p container.
const gpu::GpuMmaFragmentLoadNode*
find_local_load(structured_control_flow::ControlFlowNode& root, const std::string& container) {
    const gpu::GpuMmaFragmentLoadNode* found = nullptr;
    const std::string prefix = "__daisy_local_storage_" + container;
    visitor::for_each_block(root, [&](structured_control_flow::Block& b) {
        for (auto* lib : b.dataflow().library_nodes()) {
            auto* load = dynamic_cast<gpu::GpuMmaFragmentLoadNode*>(lib);
            if (!load) {
                continue;
            }
            for (auto& e : b.dataflow().in_edges(*load)) {
                auto* a = dynamic_cast<const data_flow::AccessNode*>(&e.src());
                if (e.dst_conn() == "ptr" && a && a->data().rfind(prefix, 0) == 0) {
                    found = load;
                }
            }
        }
    });
    return found;
}

std::vector<structured_control_flow::Reduce*> sequential_reduces(builder::StructuredSDFGBuilder& builder) {
    analysis::AnalysisManager am(builder.subject());
    std::vector<structured_control_flow::Reduce*> found;
    for (auto* loop : am.get<analysis::LoopAnalysis>().loops()) {
        auto* reduce = dynamic_cast<structured_control_flow::Reduce*>(loop);
        if (reduce && reduce->schedule_type().category() != structured_control_flow::ScheduleTypeCategory::Offloader) {
            found.push_back(reduce);
        }
    }
    return found;
}

std::set<std::string> reduction_containers(const structured_control_flow::Reduce& reduce) {
    std::set<std::string> containers;
    for (const auto& info : reduce.reductions()) {
        EXPECT_EQ(info.operation, structured_control_flow::ReductionOperation::Add);
        containers.insert(info.container);
    }
    return containers;
}

std::set<std::string> mma_accumulators(structured_control_flow::ControlFlowNode& root) {
    std::set<std::string> containers;
    visitor::for_each_block(root, [&](structured_control_flow::Block& b) {
        for (auto* lib : b.dataflow().library_nodes()) {
            if (!dynamic_cast<gpu::GpuMmaMatmulNode*>(lib)) {
                continue;
            }
            for (auto& e : b.dataflow().in_edges(*lib)) {
                auto* a = dynamic_cast<const data_flow::AccessNode*>(&e.src());
                if (a && e.dst_conn() == lib->input(math::tensor::MatMulNode::Y_INPUT_IDX)) {
                    containers.insert(a->data());
                }
            }
        }
    });
    return containers;
}

void expand_with_wave_tile(builder::StructuredSDFGBuilder& builder, int tile, gpu::BlockCounts wave_tile) {
    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;
    auto [block, matmul_node] = build_offloaded_mma_structure(builder, 1024, 1024, 1024, tile, tile, 16, arch);
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::expand_single_node(
        builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch, nullptr, &wave_tile)
    );
}

} // namespace

/// Base: with one accumulator fragment per wave, the K sweep is a sequential Reduce{Add} over exactly it.
TEST(ROCMMMATest, KSweepReduceBase_SingleFragment_gfx90a) {
    builder::StructuredSDFGBuilder builder("ksweep", FunctionType_CPU);
    expand_with_wave_tile(builder, 32, {1, 1});
    EXPECT_NO_THROW(builder.subject().validate());

    auto reduces = sequential_reduces(builder);
    ASSERT_EQ(reduces.size(), 1u);
    auto containers = reduction_containers(*reduces.front());
    EXPECT_EQ(containers.size(), 1u);
    EXPECT_EQ(containers, mma_accumulators(reduces.front()->root()));
}

/// Step: every additional fragment of a wave tile adds exactly its accumulator to the same Reduce.
TEST(ROCMMMATest, KSweepReduceStep_WaveTileFragments_gfx90a) {
    for (auto wave_tile : {gpu::BlockCounts{1, 2}, gpu::BlockCounts{2, 1}, gpu::BlockCounts{2, 2}}) {
        builder::StructuredSDFGBuilder builder("ksweep", FunctionType_CPU);
        expand_with_wave_tile(builder, 64, wave_tile);
        EXPECT_NO_THROW(builder.subject().validate());

        auto reduces = sequential_reduces(builder);
        ASSERT_EQ(reduces.size(), 1u);
        auto containers = reduction_containers(*reduces.front());
        EXPECT_EQ(containers.size(), static_cast<size_t>(wave_tile.total_blocks()));
        EXPECT_EQ(containers, mma_accumulators(reduces.front()->root()));
    }
}

/// Preservation: strip-mining the K sweep into panels keeps both loops reductions over the same accumulators.
TEST(ROCMMMATest, KSweepReducePreservedByPanelTiling_gfx90a) {
    builder::StructuredSDFGBuilder builder("ksweep", FunctionType_CPU);
    expand_with_wave_tile(builder, 64, {2, 2});
    auto before = reduction_containers(*sequential_reduces(builder).front());

    strip_mine_k(builder, 4);
    EXPECT_NO_THROW(builder.subject().validate());

    auto reduces = sequential_reduces(builder);
    ASSERT_EQ(reduces.size(), 2u);
    for (auto* reduce : reduces) {
        EXPECT_EQ(reduction_containers(*reduce), before);
    }
}

TEST(ROCMMMATest, FragmentLayoutFromTensorLayoutKeepsMajorness) {
    auto s16 = symbolic::integer(16);
    math::tensor::TensorLayout row({s16, s16}, {symbolic::integer(40), symbolic::one()}, symbolic::symbol("o"));
    auto r = gpu::GpuMmaFromMemoryLayout::from_tensor_layout(row);
    ASSERT_TRUE(r.has_value());
    EXPECT_EQ(r->layout, gpu::MMA_LAYOUT_ROW_MAJOR);
    EXPECT_TRUE(symbolic::eq(r->ldstride, symbolic::integer(40)));
    EXPECT_TRUE(symbolic::eq(r->offset, symbolic::symbol("o")));

    math::tensor::TensorLayout col({s16, s16}, {symbolic::one(), symbolic::integer(24)}, symbolic::zero());
    auto c = gpu::GpuMmaFromMemoryLayout::from_tensor_layout(col);
    ASSERT_TRUE(c.has_value());
    EXPECT_EQ(c->layout, gpu::MMA_LAYOUT_COL_MAJOR);
    EXPECT_TRUE(symbolic::eq(c->ldstride, symbolic::integer(24)));

    // Round trip through the fragment's own tensor layout.
    auto back = c->to_tensor_layout(gpu::MmaBlockSize(16, 16, 16), gpu::MmaFragmentType::B);
    ASSERT_TRUE(back.has_value());
    EXPECT_EQ(back->is_2d_col_or_row_major(), math::tensor::TensorLayout::LAYOUT_COL_MAJOR);
}

TEST(ROCMMMATest, FragmentLoadRelocalizesToBufferView) {
    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;
    auto* mma = arch.mma_support();
    gpu::GpuMmaTiling tiling{
        .mma_block_size = gpu::MmaBlockSize(16, 16, 16),
        .threads_per_mma_wavefront = 32,
        .wave_tiling = {.blocks_m = 1, .blocks_n = 1},
        .macro_tiling = {.blocks_m = 1, .blocks_n = 1},
        .acc_type = types::PrimitiveType::Half,
    };

    ASSERT_TRUE(mma->is_valid_block_size(tiling.mma_block_size, types::PrimitiveType::Half, tiling.acc_type));

    builder::StructuredSDFGBuilder builder("reloc", FunctionType_CPU);
    auto& block = builder.add_block(builder.subject().root());
    gpu::GpuMmaFromMemoryLayout global{
        .offset = symbolic::symbol("g"), .ldstride = symbolic::integer(1024), .layout = gpu::MMA_LAYOUT_ROW_MAJOR
    };

    auto& load = static_cast<gpu::GpuMmaFragmentLoadNode&>(builder.add_library_node<gpu::GpuMmaFragmentLoadNode>(
        block,
        DebugInfo(),
        tiling.mma_block_size,
        gpu::MmaFragmentType::A,
        global,
        types::PrimitiveType::Half,
        mma->get_mma_impl_type(tiling)
    ));
    auto s16 = symbolic::integer(16);
    auto view_offset =
        symbolic::add(symbolic::mul(symbolic::integer(1024), symbolic::symbol("w")), symbolic::symbol("kk"));

    // A 16x16 sub-window of a [16][64] slot: ld = 64, offset = slot + window origin.
    math::tensor::TensorLayout view({s16, s16}, {symbolic::integer(64), symbolic::one()}, view_offset);
    ASSERT_TRUE(load.can_relocalize_operand(gpu::GpuMmaFragmentLoadNode::PTR_INPUT_IDX, view));
    ASSERT_TRUE(load.relocalize_operand(gpu::GpuMmaFragmentLoadNode::PTR_INPUT_IDX, view));
    EXPECT_TRUE(symbolic::eq(load.layout().offset, view_offset));
    EXPECT_TRUE(symbolic::eq(load.layout().ldstride, symbolic::integer(64)));
    EXPECT_EQ(load.layout().layout, gpu::MMA_LAYOUT_ROW_MAJOR);

    // A view of a different shape than the fragment is rejected.
    math::tensor::TensorLayout
        wide({s16, symbolic::integer(64)}, {symbolic::integer(64), symbolic::one()}, symbolic::zero());
    EXPECT_FALSE(load.can_relocalize_operand(gpu::GpuMmaFragmentLoadNode::PTR_INPUT_IDX, wide));
}

// Per-wave slots fold into one block tile, staged by the whole block (all lanes of all waves).
TEST(ROCMMMATest, LocalStorageOnWaveMapSharesCopyAcrossLanes_gfx90a) {
    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;
    sdfg::builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto [block, matmul_node] = build_offloaded_mma_structure(builder, 1024, 1024, 1024, 32, 32, 16, arch);
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch));

    strip_mine_k(builder, 2);
    localize(builder, "tile_k0");
    EXPECT_NO_THROW(builder.subject().validate());

    // Both operands: whole-block copy (2x2 waves x 64 lanes), no per-wave slot in the target.
    for (const char* operand : {"A", "B"}) {
        auto* copy = find_copy_from(builder.subject().root(), operand);
        ASSERT_NE(copy, nullptr) << operand;
        EXPECT_TRUE(copy->coop_axes().empty()) << operand;
        EXPECT_EQ(copy->coop_lanes(), 1u) << operand;
        EXPECT_TRUE(symbolic::eq(copy->coop_threads(), symbolic::integer(256))) << copy->coop_threads()->__str__();
        EXPECT_EQ(copy->plan().dst.offset()->__str__().find("wave_"), std::string::npos) << operand;
    }

    // One block tile of 32 padded rows per operand. A fragments read 8 B k-runs per lane, so
    // 4 halves spread a phase's rows over all banks; B fragments read k strided, where 4 or 8
    // halves are equally conflict-free and 8 keeps rows 16-byte aligned.
    for (const auto& name : builder.subject().containers()) {
        if (name.rfind("__daisy_local_storage_", 0) == 0) {
            auto& type = static_cast<const types::Array&>(builder.subject().value_type(name));
            EXPECT_TRUE(symbolic::eq(type.num_elements(), symbolic::integer(32))) << name;
            auto* row = dynamic_cast<const types::Array*>(&type.element_type());
            ASSERT_NE(row, nullptr) << name;
            const int64_t padded = name.rfind("__daisy_local_storage_A", 0) == 0 ? 36 : 40;
            EXPECT_TRUE(symbolic::eq(row->num_elements(), symbolic::integer(padded))) << name;
        }
    }

    auto out = test::utils::test_codegen(builder.subject(), "wave_map_ls", true);
    std::string kernels;
    for (auto& [name, snippet] : out.snippets) {
        kernels += snippet.content;
    }
    // Re-staged every panel: a leading barrier fences the previous panel's reads.
    auto panel = kernels.find("for(tile_k0_tile0");
    ASSERT_NE(panel, std::string::npos) << kernels;
    auto copy = kernels.find("__tc_tid", panel);
    auto barrier = kernels.find("__syncthreads", panel);
    ASSERT_NE(copy, std::string::npos) << kernels;
    EXPECT_LT(barrier, copy) << kernels;
}

// Steps 4+5: K strip-mined into 32-wide panels (2 MMA blocks); each fragment reads its
// wave's 16x16 window of the padded block-tile buffers.
TEST(ROCMMMATest, LocalStorageFragmentsReadOwnSlotWindow_gfx90a) {
    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;
    sdfg::builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto [block, matmul_node] = build_offloaded_mma_structure(builder, 1024, 1024, 1024, 32, 32, 16, arch);
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch));
    strip_mine_k(builder, 2);
    localize(builder, "tile_k0");
    EXPECT_NO_THROW(builder.subject().validate());

    analysis::AnalysisManager am(builder.subject());
    auto wave_row = find_loop(am, "wave_row0")->indvar();
    auto wave_col = find_loop(am, "wave_col0")->indvar();
    // Element column of the fragment within the panel: 16 * (block - panel start).
    auto k_in_panel = symbolic::
        mul(symbolic::integer(16),
            symbolic::sub(find_loop(am, "tile_k0")->indvar(), find_loop(am, "tile_k0_tile0")->indvar()));

    // A tile [32 m][32+4], B tile [32 k][32+8].
    auto* a = find_local_load(builder.subject().root(), "A");
    ASSERT_NE(a, nullptr);
    EXPECT_TRUE(
        symbolic::
            eq(a->layout().offset,
               symbolic::expand(symbolic::add(symbolic::mul(symbolic::integer(576), wave_row), k_in_panel)))
    ) << a->layout().offset->__str__();
    EXPECT_TRUE(symbolic::eq(a->layout().ldstride, symbolic::integer(36)));

    auto* b = find_local_load(builder.subject().root(), "B");
    ASSERT_NE(b, nullptr);
    EXPECT_TRUE(
        symbolic::
            eq(b->layout().offset,
               symbolic::expand(
                   symbolic::
                       add(symbolic::mul(symbolic::integer(16), wave_col),
                           symbolic::mul(symbolic::integer(40), k_in_panel))
               ))
    ) << b->layout().offset->__str__();
    EXPECT_TRUE(symbolic::eq(b->layout().ldstride, symbolic::integer(40)));
}

// Staging around the whole K-block loop: the block tile holds the full K panel.
TEST(ROCMMMATest, LocalStorageFragmentsReadSubWindow_gfx90a) {
    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;
    sdfg::builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto [block, matmul_node] = build_offloaded_mma_structure(builder, 1024, 1024, 64, 32, 32, 16, arch);
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch));
    localize(builder, "tile_k0");
    EXPECT_NO_THROW(builder.subject().validate());

    analysis::AnalysisManager am(builder.subject());
    auto wave_row = find_loop(am, "wave_row0")->indvar();
    auto wave_col = find_loop(am, "wave_col0")->indvar();
    auto tile_k = find_loop(am, "tile_k0")->indvar();

    // A tile = [32][64+4]; the fragment window starts at row 16*wave_row, column 16*tile_k.
    auto* a = find_local_load(builder.subject().root(), "A");
    ASSERT_NE(a, nullptr);
    EXPECT_TRUE(
        symbolic::eq(
            a->layout().offset,
            symbolic::add(symbolic::mul(symbolic::integer(1088), wave_row), symbolic::mul(symbolic::integer(16), tile_k))
        )
    ) << a->layout().offset->__str__();
    EXPECT_TRUE(symbolic::eq(a->layout().ldstride, symbolic::integer(68)));

    // B tile = [64][32+8]; the fragment window starts at row 16*tile_k, column 16*wave_col.
    auto* b = find_local_load(builder.subject().root(), "B");
    ASSERT_NE(b, nullptr);
    EXPECT_TRUE(
        symbolic::eq(
            b->layout().offset,
            symbolic::add(symbolic::mul(symbolic::integer(16), wave_col), symbolic::mul(symbolic::integer(640), tile_k))
        )
    ) << b->layout().offset->__str__();
    EXPECT_TRUE(symbolic::eq(b->layout().ldstride, symbolic::integer(40)));
}

// Double-buffered panels: fragments select the stage by an offset bias (not a memlet
// subscript), and per-thread-slot copies stay synchronous (no CDNA global_load_lds).
TEST(ROCMMMATest, SoftwarePipeliningBiasesFragmentStage_gfx90a) {
    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;
    sdfg::builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto [block, matmul_node] = build_offloaded_mma_structure(builder, 1024, 1024, 1024, 32, 32, 16, arch);
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch));
    strip_mine_k(builder, 2);
    localize(builder, "tile_k0");

    auto offset_before = find_local_load(builder.subject().root(), "A")->layout().offset;
    symbolic::Expression a_stage_stride = symbolic::one();
    for (const auto& name : builder.subject().containers()) {
        if (name.rfind("__daisy_local_storage_A", 0) == 0) {
            const types::IType* t = &builder.subject().value_type(name);
            while (auto* arr = dynamic_cast<const types::Array*>(t)) {
                a_stage_stride = symbolic::mul(a_stage_stride, arr->num_elements());
                t = &arr->element_type();
            }
        }
    }

    {
        analysis::AnalysisManager am(builder.subject());
        transformations::SoftwarePipelining sp(*find_loop(am, "tile_k0_tile0"), 2);
        ASSERT_TRUE(sp.can_be_applied(builder, am));
        sp.apply(builder, am);
    }
    EXPECT_NO_THROW(builder.subject().validate());

    analysis::AnalysisManager am(builder.subject());
    auto panel = find_loop(am, "tile_k0_tile0");
    auto stage = symbolic::mod(symbolic::div(panel->indvar(), symbolic::integer(2)), symbolic::integer(2));
    auto* a = find_local_load(panel->root(), "A");
    ASSERT_NE(a, nullptr);
    EXPECT_TRUE(
        symbolic::
            eq(symbolic::expand(symbolic::sub(a->layout().offset, offset_before)),
               symbolic::expand(symbolic::mul(stage, a_stage_stride)))
    ) << a->layout().offset->__str__();

    auto out = test::utils::test_codegen(builder.subject(), "pipelined", true);
    std::string kernels;
    for (auto& [name, snippet] : out.snippets) {
        kernels += snippet.content;
    }
    EXPECT_EQ(kernels.find("global_load_lds"), std::string::npos) << kernels;
    EXPECT_NE(kernels.find("load_matrix_sync(mma_a0, (reinterpret_cast"), std::string::npos) << kernels;
}

// A/B fragments declared with the memory layout must use the layout-less overload (the runtime-layout one
// round-trips through a temporary); accumulators have no layout and must keep it.
TEST(ROCMMMATest, FragmentLoadOverload_gfx90a) {
    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;
    sdfg::builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto [block, matmul_node] = build_offloaded_mma_structure(builder, 1024, 1024, 1024, 32, 32, 16, arch);
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch));

    auto out = test::utils::test_codegen(builder.subject(), "overload", true);
    std::string kernels;
    for (auto& [name, snippet] : out.snippets) {
        kernels += snippet.content;
    }
    auto load_line = [&](const std::string& frag) {
        auto pos = kernels.find("load_matrix_sync(" + frag + ",");
        EXPECT_NE(pos, std::string::npos) << frag << "\n" << kernels;
        return pos == std::string::npos ? std::string() : kernels.substr(pos, kernels.find('\n', pos) - pos);
    };
    EXPECT_EQ(load_line("mma_a0").find("rocwmma::mem_"), std::string::npos) << kernels;
    EXPECT_EQ(load_line("mma_b0").find("rocwmma::mem_"), std::string::npos) << kernels;
    // A MatMul overwrites C: it never loads it, and stores the accumulator with its memory layout.
    EXPECT_EQ(kernels.find("load_matrix_sync(mma_c0"), std::string::npos) << kernels;
    auto store = kernels.find("store_matrix_sync(");
    ASSERT_NE(store, std::string::npos) << kernels;
    EXPECT_NE(kernels.substr(store, kernels.find('\n', store) - store).find("rocwmma::mem_row_major"), std::string::npos)
        << kernels;
}

// K-major B: the transposed block tile [32 n][32+4 k] is read column-major by the fragments,
// and TileVectorizer stages it with the 4x4 coalesced block copy.
TEST(ROCMMMATest, LocalStorageTransposedBStagesKMajor_gfx90a) {
    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;
    sdfg::builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto [block, matmul_node] = build_offloaded_mma_structure(builder, 1024, 1024, 1024, 32, 32, 16, arch);
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch));
    strip_mine_k(builder, 2);
    localize(builder, "tile_k0", /*transpose_b=*/true);
    EXPECT_NO_THROW(builder.subject().validate());

    for (const auto& name : builder.subject().containers()) {
        if (name.rfind("__daisy_local_storage_B", 0) == 0) {
            auto& type = static_cast<const types::Array&>(builder.subject().value_type(name));
            EXPECT_TRUE(symbolic::eq(type.num_elements(), symbolic::integer(32))) << name;
            auto& row = static_cast<const types::Array&>(type.element_type());
            EXPECT_TRUE(symbolic::eq(row.num_elements(), symbolic::integer(36))) << name;
        }
    }

    analysis::AnalysisManager am(builder.subject());
    auto wave_col = find_loop(am, "wave_col0")->indvar();
    auto k_in_panel = symbolic::
        mul(symbolic::integer(16),
            symbolic::sub(find_loop(am, "tile_k0")->indvar(), find_loop(am, "tile_k0_tile0")->indvar()));
    auto* b = find_local_load(builder.subject().root(), "B");
    ASSERT_NE(b, nullptr);
    EXPECT_EQ(b->layout().layout, gpu::MMA_LAYOUT_COL_MAJOR);
    EXPECT_TRUE(symbolic::eq(b->layout().ldstride, symbolic::integer(36)));
    EXPECT_TRUE(
        symbolic::
            eq(b->layout().offset,
               symbolic::expand(symbolic::add(symbolic::mul(symbolic::integer(576), wave_col), k_in_panel)))
    ) << b->layout().offset->__str__();

    {
        transformations::TileVectorizer tv(*find_loop(am, "tile_k0_tile0"));
        ASSERT_TRUE(tv.can_be_applied(builder, am));
        tv.apply(builder, am);
    }
    auto* copy_b = find_copy_from(builder.subject().root(), "B");
    ASSERT_NE(copy_b, nullptr);
    EXPECT_EQ(copy_b->atom(), tiles::CopyAtom::CoalesceSync);
    EXPECT_EQ(copy_b->bytes(), 8u);
    auto* copy_a = find_copy_from(builder.subject().root(), "A");
    ASSERT_NE(copy_a, nullptr);
    EXPECT_EQ(copy_a->atom(), tiles::CopyAtom::VectorSync);

    auto out = test::utils::test_codegen(builder.subject(), "kmajor_b", true);
    std::string kernels;
    for (auto& [name, snippet] : out.snippets) {
        kernels += snippet.content;
    }
    EXPECT_NE(kernels.find("make_uint2"), std::string::npos) << kernels;
    EXPECT_NE(kernels.find("rocwmma::mem_col_major"), std::string::npos) << kernels;
}

// Register-staged pipelining: panel 0 staged in a prologue; in the loop the next panel is
// loaded into per-thread registers before the compute and stored after a barrier.
TEST(ROCMMMATest, SoftwarePipeliningRegisterStaged_gfx90a) {
    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;
    sdfg::builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto [block, matmul_node] = build_offloaded_mma_structure(builder, 1024, 1024, 1024, 32, 32, 16, arch);
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch));
    strip_mine_k(builder, 4);
    localize(builder, "tile_k0", /*transpose_b=*/true);
    {
        analysis::AnalysisManager am(builder.subject());
        transformations::SoftwarePipelining sp(*find_loop(am, "tile_k0_tile0"), 2, false, /*register_staged=*/true);
        ASSERT_TRUE(sp.can_be_applied(builder, am));
        sp.apply(builder, am);
    }
    EXPECT_NO_THROW(builder.subject().validate());

    size_t stages = 0;
    for (const auto& name : builder.subject().containers()) {
        if (name.rfind("__daisy_stage_", 0) == 0) {
            ++stages;
            auto& type = static_cast<const types::Array&>(builder.subject().value_type(name));
            EXPECT_EQ(type.element_type().primitive_type(), types::PrimitiveType::UInt32) << name;
        }
        if (name.rfind("__daisy_local_storage_", 0) == 0) {
            // Still one shared buffer per operand: no stage axis.
            auto& type = static_cast<const types::Array&>(builder.subject().value_type(name));
            EXPECT_TRUE(symbolic::eq(type.num_elements(), symbolic::integer(32))) << name;
        }
    }
    EXPECT_EQ(stages, 2u);

    // Loop body: [load; compute; barrier; store; barrier], branch-free, no full copies inside.
    analysis::AnalysisManager am(builder.subject());
    auto* panel = find_loop(am, "tile_k0_tile0");
    size_t loads = 0, stores = 0, full = 0;
    visitor::for_each_block(panel->root(), [&](structured_control_flow::Block& b) {
        for (auto* lib : b.dataflow().library_nodes()) {
            if (auto* tc = dynamic_cast<tiles::TileCopyNode*>(lib)) {
                loads += tc->phase() == tiles::CopyPhase::LoadRegs;
                stores += tc->phase() == tiles::CopyPhase::StoreRegs;
                full += tc->phase() == tiles::CopyPhase::Full;
            }
        }
    });
    EXPECT_EQ(loads, 2u);
    EXPECT_EQ(stores, 2u);
    EXPECT_EQ(full, 0u);
    {
        // The phases survive a JSON round trip (the gym replays SDFGs through JSON).
        serializer::JSONSerializer ser;
        auto j = ser.serialize(builder.subject());
        auto copy = ser.deserialize(j);
        size_t staged = 0;
        visitor::for_each_block(copy->root(), [&](structured_control_flow::Block& b) {
            for (auto* lib : b.dataflow().library_nodes()) {
                if (auto* tc = dynamic_cast<tiles::TileCopyNode*>(lib)) {
                    staged += tc->phase() != tiles::CopyPhase::Full;
                }
            }
        });
        EXPECT_EQ(staged, 4u);
    }
    auto* body = &panel->root();
    while (body->size() == 1 && dynamic_cast<structured_control_flow::Sequence*>(&body->at(0))) {
        body = static_cast<structured_control_flow::Sequence*>(&body->at(0));
    }
    ASSERT_EQ(body->size(), 7u);
    for (size_t i = 0; i < body->size(); ++i) {
        EXPECT_EQ(dynamic_cast<structured_control_flow::IfElse*>(&body->at(i)), nullptr) << i;
    }
    EXPECT_NE(dynamic_cast<structured_control_flow::StructuredLoop*>(&body->at(2)), nullptr);
    EXPECT_TRUE(symbolic::eq(panel->num_iterations(), symbolic::integer(15)));

    // The last panel is peeled after the loop: compute only, no staging copies.
    auto& panel_parent = static_cast<structured_control_flow::Sequence&>(*panel->get_parent());
    auto& epilogue = panel_parent.at(panel_parent.index(*panel) + 1);
    size_t epilogue_copies = 0;
    visitor::for_each_block(epilogue, [&](structured_control_flow::Block& b) {
        for (auto* lib : b.dataflow().library_nodes()) {
            epilogue_copies += dynamic_cast<tiles::TileCopyNode*>(lib) != nullptr;
        }
    });
    EXPECT_EQ(epilogue_copies, 0u);

    {
        // Vectorize from the wave map so the prologue copies outside the panel loop widen too.
        transformations::TileVectorizer tv(*find_loop(am, "wave_col0"));
        ASSERT_TRUE(tv.can_be_applied(builder, am));
        tv.apply(builder, am);
    }
    visitor::for_each_block(builder.subject().root(), [&](structured_control_flow::Block& b) {
        for (auto* lib : b.dataflow().library_nodes()) {
            if (auto* tc = dynamic_cast<tiles::TileCopyNode*>(lib)) {
                EXPECT_NE(tc->atom(), tiles::CopyAtom::ScalarSync) << tc->toStr();
            }
        }
    });

    auto out = test::utils::test_codegen(builder.subject(), "reg_staged", true);
    std::string kernels;
    for (auto& [name, snippet] : out.snippets) {
        kernels += snippet.content;
    }
    EXPECT_NE(kernels.find("__daisy_stage_"), std::string::npos) << kernels;
    EXPECT_NE(kernels.find("#pragma unroll"), std::string::npos) << kernels;
    EXPECT_NE(kernels.find("__builtin_amdgcn_sched_barrier(0);"), std::string::npos) << kernels;
    // A's padded rows (68 halves) are 8- but not 16-byte aligned: 16-byte global loads,
    // stored to LDS in 8-byte pieces.
    EXPECT_NE(kernels.find("const uint4 __tc_v"), std::string::npos) << kernels;
    EXPECT_NE(kernels.find("reinterpret_cast<int2*>"), std::string::npos) << kernels;
    EXPECT_EQ(kernels.find("*reinterpret_cast<uint4*>"), std::string::npos) << kernels;
}

namespace {

struct RegisterStagedPeel {
    symbolic::Expression steady_trip;
    size_t loop_guards = 0, loop_loads = 0, loop_stores = 0, epilogue_copies = 0, epilogue_k_loops = 0;
    symbolic::Expression epilogue_k_init;
};

size_t count_guards(structured_control_flow::ControlFlowNode& node) {
    size_t n = dynamic_cast<structured_control_flow::IfElse*>(&node) != nullptr;
    if (auto* ie = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
        for (size_t i = 0; i < ie->size(); i++) {
            n += count_guards(ie->at(i).first);
        }
    } else if (auto* seq = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t i = 0; i < seq->size(); i++) {
            n += count_guards(seq->at(i));
        }
    } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
        n += count_guards(loop->root());
    }
    return n;
}

// Register-staged pipelining of a 64x64xK MMA nest with K = 32 * panels (two 16-deep MMA blocks per panel).
void pipeline_register_staged(int panels, RegisterStagedPeel& out) {
    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;
    sdfg::builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto [block, matmul_node] = build_offloaded_mma_structure(builder, 64, 64, 32 * panels, 32, 32, 16, arch);
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch));
    strip_mine_k(builder, 2);
    localize(builder, "tile_k0", /*transpose_b=*/true);
    {
        analysis::AnalysisManager am(builder.subject());
        transformations::SoftwarePipelining sp(*find_loop(am, "tile_k0_tile0"), 2, false, /*register_staged=*/true);
        ASSERT_TRUE(sp.can_be_applied(builder, am));
        sp.apply(builder, am);
    }
    EXPECT_NO_THROW(builder.subject().validate());

    analysis::AnalysisManager am(builder.subject());
    auto* panel = find_loop(am, "tile_k0_tile0");
    ASSERT_NE(panel, nullptr);
    out.steady_trip = panel->num_iterations();
    out.loop_guards = count_guards(panel->root());
    visitor::for_each_block(panel->root(), [&](structured_control_flow::Block& b) {
        for (auto* lib : b.dataflow().library_nodes()) {
            if (auto* tc = dynamic_cast<tiles::TileCopyNode*>(lib)) {
                out.loop_loads += tc->phase() == tiles::CopyPhase::LoadRegs;
                out.loop_stores += tc->phase() == tiles::CopyPhase::StoreRegs;
            }
        }
    });
    auto& parent = static_cast<structured_control_flow::Sequence&>(*panel->get_parent());
    ASSERT_LT(parent.index(*panel) + 1, parent.size());
    auto& epilogue = parent.at(parent.index(*panel) + 1);
    visitor::for_each_block(epilogue, [&](structured_control_flow::Block& b) {
        for (auto* lib : b.dataflow().library_nodes()) {
            out.epilogue_copies += dynamic_cast<tiles::TileCopyNode*>(lib) != nullptr;
        }
    });
    std::function<void(structured_control_flow::ControlFlowNode&)> find_k =
        [&](structured_control_flow::ControlFlowNode& n) {
            if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&n)) {
                ++out.epilogue_k_loops;
                out.epilogue_k_init = loop->init();
            } else if (auto* seq = dynamic_cast<structured_control_flow::Sequence*>(&n)) {
                for (size_t i = 0; i < seq->size(); i++) {
                    find_k(seq->at(i));
                }
            }
        };
    find_k(epilogue);
}

} // namespace

/// Base: with two panels the register-staged loop runs one branch-free iteration that loads and stores the second
/// panel, and the second panel is computed once more after the loop with no staging copies.
TEST(ROCMMMATest, RegisterStagedPeelBaseTwoPanels_gfx90a) {
    RegisterStagedPeel peel;
    pipeline_register_staged(2, peel);
    EXPECT_TRUE(symbolic::eq(peel.steady_trip, symbolic::integer(1))) << peel.steady_trip->__str__();
    EXPECT_EQ(peel.loop_guards, 0u);
    EXPECT_EQ(peel.loop_loads, 2u);
    EXPECT_EQ(peel.loop_stores, 2u);
    EXPECT_EQ(peel.epilogue_copies, 0u);
    EXPECT_EQ(peel.epilogue_k_loops, 1u);
    ASSERT_FALSE(peel.epilogue_k_init.is_null());
    EXPECT_TRUE(symbolic::eq(peel.epilogue_k_init, symbolic::integer(2))) << peel.epilogue_k_init->__str__();
}

/// Step: one more panel adds one steady-state iteration and moves the peeled computation to the new last panel.
TEST(ROCMMMATest, RegisterStagedPeelStepAddsOneIteration_gfx90a) {
    for (int panels = 2; panels <= 4; ++panels) {
        RegisterStagedPeel peel;
        pipeline_register_staged(panels, peel);
        EXPECT_TRUE(symbolic::eq(peel.steady_trip, symbolic::integer(panels - 1))) << panels;
        EXPECT_EQ(peel.loop_guards, 0u) << panels;
        EXPECT_EQ(peel.loop_loads, 2u) << panels;
        EXPECT_EQ(peel.loop_stores, 2u) << panels;
        EXPECT_EQ(peel.epilogue_copies, 0u) << panels;
        EXPECT_EQ(peel.epilogue_k_loops, 1u) << panels;
        ASSERT_FALSE(peel.epilogue_k_init.is_null());
        EXPECT_TRUE(symbolic::eq(peel.epilogue_k_init, symbolic::integer(2 * (panels - 1))))
            << panels << ": " << peel.epilogue_k_init->__str__();
    }
}

namespace {

std::string copy_container(const tiles::TileCopyNode& tc, const std::string& conn) {
    for (auto& m : tc.get_parent().in_edges(tc)) {
        if (m.dst_conn() == conn) {
            return static_cast<const data_flow::AccessNode&>(m.src()).data();
        }
    }
    return "";
}

struct StepCopies {
    size_t loads = 0, stores = 0, k_loops = 0, barriers = 0;
    std::set<std::string> load_regs, store_regs;
    std::vector<symbolic::Expression> store_offsets;
};

StepCopies step_copies(structured_control_flow::ControlFlowNode& step) {
    StepCopies c;
    visitor::for_each_block(step, [&](structured_control_flow::Block& b) {
        for (auto* lib : b.dataflow().library_nodes()) {
            c.barriers += dynamic_cast<data_flow::BarrierLocalNode*>(lib) != nullptr;
            auto* tc = dynamic_cast<tiles::TileCopyNode*>(lib);
            if (tc != nullptr && tc->phase() == tiles::CopyPhase::LoadRegs) {
                ++c.loads;
                c.load_regs.insert(copy_container(*tc, "_dst"));
            } else if (tc != nullptr && tc->phase() == tiles::CopyPhase::StoreRegs) {
                ++c.stores;
                c.store_regs.insert(copy_container(*tc, "_src"));
                c.store_offsets.push_back(tc->plan().dst.offset());
            }
        }
    });
    std::function<void(structured_control_flow::ControlFlowNode&)> find_k =
        [&](structured_control_flow::ControlFlowNode& n) {
            if (dynamic_cast<structured_control_flow::StructuredLoop*>(&n) != nullptr) {
                ++c.k_loops;
            } else if (auto* seq = dynamic_cast<structured_control_flow::Sequence*>(&n)) {
                for (size_t i = 0; i < seq->size(); i++) {
                    find_k(seq->at(i));
                }
            }
        };
    find_k(step);
    return c;
}

struct DoubleBuffered {
    std::unique_ptr<builder::StructuredSDFGBuilder> builder;
    structured_control_flow::StructuredLoop* panel = nullptr;
    structured_control_flow::Sequence* prologue = nullptr;
    structured_control_flow::Sequence* epilogue = nullptr;
};

// Double-buffered register-staged pipelining of a 64x64xK MMA nest with K = 32 * panels.
DoubleBuffered pipeline_double_buffered(int panels) {
    DoubleBuffered d;
    d.builder = std::make_unique<builder::StructuredSDFGBuilder>("double_buffered", FunctionType_CPU);
    auto& builder = *d.builder;
    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;
    auto [block, matmul_node] = build_offloaded_mma_structure(builder, 64, 64, 32 * panels, 32, 32, 16, arch);
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch));
    strip_mine_k(builder, 2);
    localize(builder, "tile_k0", /*transpose_b=*/true);
    {
        analysis::AnalysisManager am(builder.subject());
        transformations::SoftwarePipelining
            sp(*find_loop(am, "tile_k0_tile0"), 2, false, true, /*double_buffered=*/true);
        EXPECT_TRUE(sp.can_be_applied(builder, am));
        sp.apply(builder, am);
    }
    EXPECT_NO_THROW(builder.subject().validate());
    analysis::AnalysisManager am(builder.subject());
    d.panel = find_loop(am, "tile_k0_tile0");
    auto& parent = static_cast<structured_control_flow::Sequence&>(*d.panel->get_parent());
    d.prologue = dynamic_cast<structured_control_flow::Sequence*>(&parent.at(parent.index(*d.panel) - 1));
    d.epilogue = dynamic_cast<structured_control_flow::Sequence*>(&parent.at(parent.index(*d.panel) + 1));
    return d;
}

} // namespace

/// Base: with four panels the prologue fills buffer 0 with panel 0 and registers with panel 1; one branch-free
/// steady iteration runs two panel steps whose register sets hand over (step 0 loads what step 1 stores and vice
/// versa) and whose stores fill different buffers; the last two panels are peeled, only the first of them storing.
TEST(ROCMMMATest, DoubleBufferedBaseFourPanels_gfx90a) {
    auto d = pipeline_double_buffered(4);
    ASSERT_NE(d.panel, nullptr);
    ASSERT_NE(d.prologue, nullptr);
    ASSERT_NE(d.epilogue, nullptr);
    EXPECT_TRUE(symbolic::eq(d.panel->num_iterations(), symbolic::integer(1))) << d.panel->num_iterations()->__str__();
    EXPECT_EQ(count_guards(d.panel->root()), 0u);

    for (auto& name : d.builder->subject().containers()) {
        if (name.find("__daisy_local_storage") == 0) {
            auto* arr = dynamic_cast<const types::Array*>(&d.builder->subject().value_type(name));
            ASSERT_NE(arr, nullptr) << name;
            EXPECT_TRUE(symbolic::eq(arr->num_elements(), symbolic::integer(2))) << name;
        }
    }

    auto prologue = step_copies(*d.prologue);
    EXPECT_EQ(prologue.loads, 2u);
    EXPECT_EQ(prologue.barriers, 1u);

    structured_control_flow::Sequence* body_ptr = &d.panel->root();
    while (body_ptr->size() == 1 && dynamic_cast<structured_control_flow::Sequence*>(&body_ptr->at(0)) != nullptr) {
        body_ptr = static_cast<structured_control_flow::Sequence*>(&body_ptr->at(0));
    }
    auto& body = *body_ptr;
    ASSERT_EQ(body.size(), 2u);
    auto s0 = step_copies(body.at(0));
    auto s1 = step_copies(body.at(1));
    for (auto* s : {&s0, &s1}) {
        EXPECT_EQ(s->loads, 2u);
        EXPECT_EQ(s->stores, 2u);
        EXPECT_EQ(s->k_loops, 1u);
        EXPECT_EQ(s->barriers, 1u);
    }
    EXPECT_EQ(s0.load_regs, s1.store_regs);
    EXPECT_EQ(s1.load_regs, s0.store_regs);
    EXPECT_EQ(prologue.load_regs, s0.store_regs);
    ASSERT_EQ(s0.store_offsets.size(), s1.store_offsets.size());
    for (size_t i = 0; i < s0.store_offsets.size(); ++i) {
        EXPECT_FALSE(symbolic::eq(s0.store_offsets[i], s1.store_offsets[i])) << s0.store_offsets[i]->__str__();
    }

    ASSERT_EQ(d.epilogue->size(), 2u);
    auto t0 = step_copies(d.epilogue->at(0));
    auto t1 = step_copies(d.epilogue->at(1));
    EXPECT_EQ(t0.loads, 0u);
    EXPECT_EQ(t0.stores, 2u);
    EXPECT_EQ(t0.store_regs, s0.store_regs);
    EXPECT_EQ(t1.loads + t1.stores, 0u);
    EXPECT_EQ(t0.k_loops + t1.k_loops, 2u);
    EXPECT_EQ(count_guards(*d.epilogue), 0u);
}

/// Step: one more panel either adds a third peeled panel (odd count: it loads and stores like a steady step) or
/// turns the previous third peeled panel into a second steady step (even count: one more steady iteration).
TEST(ROCMMMATest, DoubleBufferedStepAddsOnePanel_gfx90a) {
    for (int panels = 4; panels <= 7; ++panels) {
        auto d = pipeline_double_buffered(panels);
        ASSERT_NE(d.panel, nullptr) << panels;
        ASSERT_NE(d.epilogue, nullptr) << panels;
        const int tail = 2 + panels % 2;
        EXPECT_TRUE(symbolic::eq(d.panel->num_iterations(), symbolic::integer((panels - tail) / 2))) << panels;
        EXPECT_EQ(count_guards(d.panel->root()), 0u) << panels;
        ASSERT_EQ(d.epilogue->size(), static_cast<size_t>(tail)) << panels;
        auto all = step_copies(*d.epilogue);
        EXPECT_EQ(all.k_loops, static_cast<size_t>(tail)) << panels;
        EXPECT_EQ(all.loads, static_cast<size_t>(2 * (panels % 2))) << panels;
        EXPECT_EQ(all.stores, static_cast<size_t>(2 + 2 * (panels % 2))) << panels;
        EXPECT_EQ(all.barriers, static_cast<size_t>(tail)) << panels;
    }
}

/// Double buffering needs a register-staged pipeline over at least four panels.
TEST(ROCMMMATest, DoubleBufferedRejectsShortOrUnstagedPanels_gfx90a) {
    for (auto [panels, register_staged] : {std::pair{3, true}, std::pair{4, false}}) {
        auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;
        sdfg::builder::StructuredSDFGBuilder builder("double_buffered_reject", FunctionType_CPU);
        auto [block, matmul_node] = build_offloaded_mma_structure(builder, 64, 64, 32 * panels, 32, 32, 16, arch);
        analysis::AnalysisManager analysis_manager(builder.subject());
        passes::expansion::expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch));
        strip_mine_k(builder, 2);
        localize(builder, "tile_k0", /*transpose_b=*/true);
        analysis::AnalysisManager am(builder.subject());
        transformations::SoftwarePipelining sp(*find_loop(am, "tile_k0_tile0"), 2, false, register_staged, true);
        EXPECT_FALSE(sp.can_be_applied(builder, am)) << panels;
    }
}

/// The mode round-trips through JSON.
TEST(ROCMMMATest, DoubleBufferedJsonRoundTrip_gfx90a) {
    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;
    sdfg::builder::StructuredSDFGBuilder builder("double_buffered_json", FunctionType_CPU);
    auto [block, matmul_node] = build_offloaded_mma_structure(builder, 64, 64, 128, 32, 32, 16, arch);
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch));
    analysis::AnalysisManager am(builder.subject());
    transformations::SoftwarePipelining sp(*find_loop(am, "tile_k0"), 2, false, true, true);
    nlohmann::json j;
    sp.to_json(j);
    EXPECT_TRUE(j["parameters"]["double_buffered"].get<bool>());
    nlohmann::json again;
    transformations::SoftwarePipelining::from_json(builder, j).to_json(again);
    EXPECT_EQ(j, again);
}

namespace {

struct InterleaveCase {
    std::unique_ptr<builder::StructuredSDFGBuilder> builder;
    structured_control_flow::StructuredLoop* panel = nullptr;
    size_t loads_per_thread = 0;
};

// 64x64 MMA tile with a (wm x wn) wave tile, K panels of @p blocks MMA blocks, register-staged and vectorized: the
// steady-state panel loop GpuMmaInterleave targets (four panels). @p pipeline = false stops before SoftwarePipelining;
// @p double_buffered pipelines with two buffers (two panel steps per iteration, loads_per_thread counts one step).
InterleaveCase
build_interleave_case(int blocks, gpu::BlockCounts wave_tile, bool pipeline = true, bool double_buffered = false) {
    InterleaveCase c;
    c.builder = std::make_unique<builder::StructuredSDFGBuilder>("interleave", FunctionType_CPU);
    auto& builder = *c.builder;
    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;
    auto [block, matmul_node] = build_offloaded_mma_structure(builder, 1024, 1024, 64 * blocks, 64, 64, 16, arch);
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::expand_single_node(
        builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch, nullptr, &wave_tile)
    );
    strip_mine_k(builder, blocks);
    localize(builder, "tile_k0");
    if (pipeline) {
        analysis::AnalysisManager am(builder.subject());
        transformations::SoftwarePipelining sp(*find_loop(am, "tile_k0_tile0"), 2, false, true, double_buffered);
        EXPECT_TRUE(sp.can_be_applied(builder, am));
        sp.apply(builder, am);
    }
    {
        analysis::AnalysisManager am(builder.subject());
        transformations::TileVectorizer tv(*find_loop(am, "wave_col0"));
        if (tv.can_be_applied(builder, am)) {
            tv.apply(builder, am);
        }
    }
    analysis::AnalysisManager am(builder.subject());
    c.panel = find_loop(am, "tile_k0_tile0");
    for (size_t i = 0; c.panel != nullptr && i < c.panel->root().size(); ++i) {
        visitor::for_each_block(c.panel->root().at(i), [&](structured_control_flow::Block& b) {
            for (auto* lib : b.dataflow().library_nodes()) {
                auto* tc = dynamic_cast<tiles::TileCopyNode*>(lib);
                if (tc == nullptr || tc->phase() != tiles::CopyPhase::LoadRegs) {
                    continue;
                }
                const auto total =
                    SymEngine::rcp_static_cast<const SymEngine::Integer>(tc->plan().src.total_elements())->as_int();
                const auto threads = SymEngine::rcp_static_cast<const SymEngine::Integer>(tc->coop_threads())->as_int();
                const long factor = tc->atom() == tiles::CopyAtom::VectorSync ? tc->bytes() / 2 : 1;
                c.loads_per_thread += (total + threads * factor - 1) / (threads * factor);
            }
        });
    }
    if (double_buffered) {
        c.loads_per_thread /= 2;
    }
    return c;
}

struct RecipeCounts {
    size_t mfma = 0, global = 0, lds_read_groups = 0, lds_reads = 0, lds_writes = 0;
    std::vector<size_t> mfma_before_global, mfma_before_write;
};

RecipeCounts count_recipe(const std::vector<tiles::ScheduleGroup>& groups) {
    RecipeCounts r;
    for (const auto& g : groups) {
        switch (g.cls) {
            case tiles::InstructionClass::Mfma:
                r.mfma += g.count;
                break;
            case tiles::InstructionClass::GlobalRead:
                for (size_t i = 0; i < g.count; ++i) {
                    r.mfma_before_global.push_back(r.mfma);
                }
                r.global += g.count;
                break;
            case tiles::InstructionClass::LdsRead:
                ++r.lds_read_groups;
                r.lds_reads = g.count;
                break;
            case tiles::InstructionClass::LdsWrite:
                for (size_t i = 0; i < g.count; ++i) {
                    r.mfma_before_write.push_back(r.mfma);
                }
                r.lds_writes += g.count;
                break;
        }
    }
    return r;
}

} // namespace

/// Base: with the smallest panel (two k-steps) the recipe reads each k-step's fragments once, issues one MFMA group
/// per MMA and places every prefetch load of the panel after an MFMA.
TEST(ROCMMMATest, InterleaveRecipeBaseTwoSteps_gfx90a) {
    auto c = build_interleave_case(2, {2, 2});
    ASSERT_NE(c.panel, nullptr);
    ASSERT_GT(c.loads_per_thread, 0u);
    gpu::GpuMmaInterleave xform(*c.panel);
    auto recipe = xform.recipe(*c.builder);
    ASSERT_TRUE(recipe.has_value());
    auto r = count_recipe(*recipe);
    EXPECT_EQ(r.mfma, 8u);
    EXPECT_EQ(r.lds_read_groups, 2u);
    EXPECT_EQ(r.global, c.loads_per_thread);
    EXPECT_EQ(recipe->front().cls, tiles::InstructionClass::LdsRead);
    for (size_t m : r.mfma_before_global) {
        EXPECT_GE(m, 1u);
    }
}

/// Step: every further k-step adds exactly its MMAs and one fragment-read group; all prefetch loads stay placed,
/// each after an MFMA and `spacing` MFMAs apart (the spacing shrinking only when the loads would not fit).
TEST(ROCMMMATest, InterleaveRecipeStepAddsOneKStep_gfx90a) {
    for (int steps : {2, 4, 8}) {
        auto c = build_interleave_case(steps, {2, 2});
        ASSERT_NE(c.panel, nullptr) << steps;
        for (size_t spacing : {1u, 3u}) {
            gpu::GpuMmaInterleave xform(*c.panel, spacing);
            auto recipe = xform.recipe(*c.builder);
            ASSERT_TRUE(recipe.has_value()) << steps;
            auto r = count_recipe(*recipe);
            EXPECT_EQ(r.mfma, 4u * steps) << steps;
            EXPECT_EQ(r.lds_read_groups, static_cast<size_t>(steps)) << steps;
            EXPECT_EQ(r.global, c.loads_per_thread) << steps;
            const size_t effective = std::max<size_t>(1, std::min<size_t>(spacing, r.mfma / r.global));
            for (size_t i = 0; i < r.mfma_before_global.size(); ++i) {
                EXPECT_EQ(r.mfma_before_global[i], 1 + i * effective) << steps << " " << spacing << " " << i;
            }
        }
    }
}

/// The derived fragment reads per k-step are the bytes each lane reads from LDS per k-step over 16: a wave with
/// (wm x wn) fp16 16x16 fragments reads 8 (wm + wn) bytes per lane.
TEST(ROCMMMATest, InterleaveRecipeDerivesLdsReadsFromFragments_gfx90a) {
    for (auto wave_tile : {gpu::BlockCounts{1, 1}, gpu::BlockCounts{2, 1}, gpu::BlockCounts{2, 2}}) {
        auto c = build_interleave_case(2, wave_tile);
        ASSERT_NE(c.panel, nullptr);
        auto recipe = gpu::GpuMmaInterleave(*c.panel).recipe(*c.builder);
        ASSERT_TRUE(recipe.has_value());
        const size_t bytes = 8 * (wave_tile.blocks_m + wave_tile.blocks_n);
        EXPECT_EQ(count_recipe(*recipe).lds_reads, (bytes + 15) / 16)
            << wave_tile.blocks_m << "x" << wave_tile.blocks_n;
        auto fixed = gpu::GpuMmaInterleave(*c.panel, 3, 1, 5).recipe(*c.builder);
        ASSERT_TRUE(fixed.has_value());
        EXPECT_EQ(count_recipe(*fixed).lds_reads, 5u);
    }
}

/// apply() places one schedule right after the k-step loop, marks the prefetch loads scheduled (dropping their fence)
/// and the kernel carries the recipe as sched_group_barriers; node, flag and transformation survive JSON.
TEST(ROCMMMATest, InterleaveApplyEmitsScheduleInsteadOfFence_gfx90a) {
    auto c = build_interleave_case(2, {2, 2});
    ASSERT_NE(c.panel, nullptr);
    auto& builder = *c.builder;
    gpu::GpuMmaInterleave xform(*c.panel);
    auto recipe = xform.recipe(builder);
    ASSERT_TRUE(recipe.has_value());
    {
        nlohmann::json j;
        xform.to_json(j);
        EXPECT_EQ(j["transformation_type"], "GpuMmaInterleave");
        auto restored = gpu::GpuMmaInterleave::from_json(builder, j);
        EXPECT_EQ(restored.recipe(builder), recipe);
    }
    analysis::AnalysisManager am(builder.subject());
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    xform.apply(builder, am);
    EXPECT_NO_THROW(builder.subject().validate());
    EXPECT_FALSE(gpu::GpuMmaInterleave(*c.panel).can_be_applied(builder, am));

    auto& body = c.panel->root();
    size_t schedules = 0, scheduled_loads = 0;
    for (size_t i = 0; i < body.size(); ++i) {
        auto* b = dynamic_cast<structured_control_flow::Block*>(&body.at(i));
        if (b == nullptr) {
            continue;
        }
        for (auto* lib : b->dataflow().library_nodes()) {
            if (auto* sched = dynamic_cast<tiles::PipelineScheduleNode*>(lib)) {
                ++schedules;
                EXPECT_EQ(sched->groups(), *recipe);
                ASSERT_GT(i, 0u);
                EXPECT_NE(dynamic_cast<structured_control_flow::StructuredLoop*>(&body.at(i - 1)), nullptr);
            }
            if (auto* tc = dynamic_cast<tiles::TileCopyNode*>(lib); tc && tc->phase() == tiles::CopyPhase::LoadRegs) {
                EXPECT_TRUE(tc->scheduled());
                ++scheduled_loads;
            }
        }
    }
    EXPECT_EQ(schedules, 1u);
    EXPECT_GT(scheduled_loads, 0u);

    {
        serializer::JSONSerializer ser;
        auto j = ser.serialize(builder.subject());
        auto copy = ser.deserialize(j);
        size_t restored_schedules = 0, restored_scheduled = 0;
        visitor::for_each_block(copy->root(), [&](structured_control_flow::Block& b) {
            for (auto* lib : b.dataflow().library_nodes()) {
                if (auto* sched = dynamic_cast<tiles::PipelineScheduleNode*>(lib)) {
                    ++restored_schedules;
                    EXPECT_EQ(sched->groups(), *recipe);
                }
                if (auto* tc = dynamic_cast<tiles::TileCopyNode*>(lib)) {
                    restored_scheduled += tc->scheduled();
                }
            }
        });
        EXPECT_EQ(restored_schedules, 1u);
        EXPECT_EQ(restored_scheduled, scheduled_loads);
    }

    auto out = test::utils::test_codegen(builder.subject(), "interleave", true);
    std::string kernels;
    for (auto& [name, snippet] : out.snippets) {
        kernels += snippet.content;
    }
    EXPECT_EQ(kernels.find("__builtin_amdgcn_sched_barrier(0);"), std::string::npos) << kernels;
    size_t emitted = 0;
    for (size_t pos = kernels.find("__builtin_amdgcn_sched_group_barrier("); pos != std::string::npos;
         pos = kernels.find("__builtin_amdgcn_sched_group_barrier(", pos + 1)) {
        ++emitted;
    }
    EXPECT_EQ(emitted, recipe->size()) << kernels;
    EXPECT_NE(kernels.find("__builtin_amdgcn_sched_group_barrier(0x8, 1, 0);"), std::string::npos) << kernels;
    EXPECT_NE(kernels.find("__builtin_amdgcn_sched_group_barrier(0x20, 1, 0);"), std::string::npos) << kernels;
}

/// Without register-staged prefetch loads (no SoftwarePipelining) there is nothing to interleave.
TEST(ROCMMMATest, InterleaveRejectsUnpipelinedPanel_gfx90a) {
    auto c = build_interleave_case(2, {2, 2}, /*pipeline=*/false);
    ASSERT_NE(c.panel, nullptr);
    analysis::AnalysisManager am(c.builder->subject());
    gpu::GpuMmaInterleave xform(*c.panel);
    EXPECT_FALSE(xform.recipe(*c.builder).has_value());
    EXPECT_FALSE(xform.can_be_applied(*c.builder, am));
}

/// Base (double-buffered): both panel steps of the iteration share one recipe: the single-buffered placement of
/// MFMAs, fragment reads and prefetch loads, plus the next panel's LDS writes, each after an MFMA of a k-step >=
/// lds_write_start (1); apply() puts one schedule right before each step's barrier, after its stores.
TEST(ROCMMMATest, InterleaveDoubleBufferedBaseTwoSteps_gfx90a) {
    auto single = build_interleave_case(2, {2, 2});
    ASSERT_NE(single.panel, nullptr);
    auto single_recipe = gpu::GpuMmaInterleave(*single.panel).recipe(*single.builder);
    ASSERT_TRUE(single_recipe.has_value());
    EXPECT_EQ(count_recipe(*single_recipe).lds_writes, 0u);

    auto c = build_interleave_case(2, {2, 2}, true, /*double_buffered=*/true);
    ASSERT_NE(c.panel, nullptr);
    auto& builder = *c.builder;
    gpu::GpuMmaInterleave xform(*c.panel);
    auto recipe = xform.recipe(builder);
    ASSERT_TRUE(recipe.has_value());
    auto r = count_recipe(*recipe);
    EXPECT_EQ(r.mfma, 8u);
    EXPECT_EQ(r.lds_read_groups, 2u);
    EXPECT_EQ(r.global, c.loads_per_thread);
    EXPECT_GE(r.lds_writes, 2u);
    for (size_t m : r.mfma_before_write) {
        EXPECT_GE(m, 5u);
    }

    analysis::AnalysisManager am(builder.subject());
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    xform.apply(builder, am);
    EXPECT_NO_THROW(builder.subject().validate());
    structured_control_flow::Sequence* body = &c.panel->root();
    while (body->size() == 1 && dynamic_cast<structured_control_flow::Sequence*>(&body->at(0)) != nullptr) {
        body = static_cast<structured_control_flow::Sequence*>(&body->at(0));
    }
    ASSERT_EQ(body->size(), 2u);
    for (size_t s = 0; s < 2; ++s) {
        auto& step = static_cast<structured_control_flow::Sequence&>(body->at(s));
        size_t schedules = 0, at = 0;
        for (size_t i = 0; i < step.size(); ++i) {
            auto* b = dynamic_cast<structured_control_flow::Block*>(&step.at(i));
            for (auto* lib :
                 b == nullptr ? std::unordered_set<data_flow::LibraryNode*>{} : b->dataflow().library_nodes()) {
                if (dynamic_cast<tiles::PipelineScheduleNode*>(lib) != nullptr) {
                    ++schedules;
                    at = i;
                }
                if (auto* tc = dynamic_cast<tiles::TileCopyNode*>(lib);
                    tc && tc->phase() == tiles::CopyPhase::LoadRegs) {
                    EXPECT_TRUE(tc->scheduled());
                }
            }
        }
        EXPECT_EQ(schedules, 1u) << s;
        ASSERT_EQ(at + 2, step.size()) << s;
        auto* barrier = dynamic_cast<structured_control_flow::Block*>(&step.at(at + 1));
        ASSERT_NE(barrier, nullptr);
        EXPECT_EQ(barrier->dataflow().library_nodes().size(), 1u);
        EXPECT_NE(dynamic_cast<data_flow::BarrierLocalNode*>(*barrier->dataflow().library_nodes().begin()), nullptr);
        auto* store = dynamic_cast<structured_control_flow::Block*>(&step.at(at - 1));
        ASSERT_NE(store, nullptr);
        auto* tc = dynamic_cast<tiles::TileCopyNode*>(*store->dataflow().library_nodes().begin());
        ASSERT_NE(tc, nullptr);
        EXPECT_EQ(tc->phase(), tiles::CopyPhase::StoreRegs);
    }

    auto out = test::utils::test_codegen(builder.subject(), "interleave_double", true);
    std::string kernels;
    for (auto& [name, snippet] : out.snippets) {
        kernels += snippet.content;
    }
    size_t writes = 0;
    for (size_t pos = kernels.find("sched_group_barrier(0x200"); pos != std::string::npos;
         pos = kernels.find("sched_group_barrier(0x200", pos + 1)) {
        ++writes;
    }
    size_t write_groups = 0;
    for (const auto& g : *recipe) {
        write_groups += g.cls == tiles::InstructionClass::LdsWrite;
    }
    EXPECT_EQ(writes, 2 * write_groups) << kernels;
}

/// Step: raising lds_write_start by one k-step moves every LDS write behind that k-step's MFMAs without changing
/// their count; from the last k-step on, all writes trail the MFMAs.
TEST(ROCMMMATest, InterleaveDoubleBufferedStepDefersWrites_gfx90a) {
    auto c = build_interleave_case(2, {2, 2}, true, /*double_buffered=*/true);
    ASSERT_NE(c.panel, nullptr);
    auto base = gpu::GpuMmaInterleave(*c.panel, 3, 1, 0, 0).recipe(*c.builder);
    ASSERT_TRUE(base.has_value());
    const size_t writes = count_recipe(*base).lds_writes;
    ASSERT_GT(writes, 0u);
    for (size_t start = 0; start <= 3; ++start) {
        auto recipe = gpu::GpuMmaInterleave(*c.panel, 3, 1, 0, start).recipe(*c.builder);
        ASSERT_TRUE(recipe.has_value()) << start;
        auto r = count_recipe(*recipe);
        EXPECT_EQ(r.lds_writes, writes) << start;
        EXPECT_EQ(r.mfma, 8u) << start;
        for (size_t m : r.mfma_before_write) {
            EXPECT_GE(m, std::min<size_t>(8, std::max<size_t>(1, 4 * start))) << start;
            if (start >= 2) {
                EXPECT_EQ(m, 8u) << start;
            }
        }
    }
}

// Raw 32x32x8 MFMA atom: only CDNA offers it; fragments are register vectors and every operand
// read from LDS (A row-major, K-major B) is one 8-byte access per lane.
TEST(ROCMMMATest, RawMfma32x32x8_gfx90a) {
    auto block_hint = gpu::MmaBlockSize::parse_block_size("32x32x8");
    EXPECT_EQ(block_hint.m, 32);
    EXPECT_EQ(block_hint.n, 32);
    EXPECT_EQ(block_hint.k, 8);
    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;

    sdfg::builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto [block, matmul_node] = build_offloaded_mma_structure(builder, 1024, 1024, 1024, 64, 64, 16, arch);
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::
        expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch, &block_hint));
    EXPECT_NO_THROW(builder.subject().validate());

    size_t fragments = 0;
    for (const auto& name : builder.subject().containers()) {
        if (name.rfind("mma_", 0) == 0) {
            ++fragments;
            EXPECT_EQ(builder.subject().storage_type(name).value(), gpu::rocm::RocmMmaSupport::MMA_REGS_STORAGE_TYPE)
                << name;
        }
    }
    EXPECT_GT(fragments, 0u);

    strip_mine_k(builder, 8);
    localize(builder, "tile_k0", /*transpose_b=*/true);
    EXPECT_NO_THROW(builder.subject().validate());
    // 8 B lane reads over 16-lane phases: 64 + 4 halves per row spread a phase over all banks.
    for (const auto& name : builder.subject().containers()) {
        if (name.rfind("__daisy_local_storage_", 0) == 0) {
            auto& type = static_cast<const types::Array&>(builder.subject().value_type(name));
            auto& row = static_cast<const types::Array&>(type.element_type());
            EXPECT_TRUE(symbolic::eq(row.num_elements(), symbolic::integer(68))) << name;
        }
    }
    auto* b = find_local_load(builder.subject().root(), "B");
    ASSERT_NE(b, nullptr);
    EXPECT_EQ(b->layout().layout, gpu::MMA_LAYOUT_COL_MAJOR);
    EXPECT_EQ(b->implementation_type(), gpu::rocm::ImplementationType_ROCM_MMA_BARE);

    auto out = test::utils::test_codegen(builder.subject(), "mfma32", true);
    std::string kernels;
    for (auto& [name, snippet] : out.snippets) {
        kernels += snippet.content;
    }
    EXPECT_EQ(kernels.find("rocwmma::"), std::string::npos) << kernels;
    EXPECT_NE(kernels.find("__builtin_amdgcn_mfma_f32_32x32x8f16"), std::string::npos) << kernels;
    EXPECT_NE(kernels.find("_Float16 __attribute__((ext_vector_type(4))) mma_a0"), std::string::npos) << kernels;
    EXPECT_NE(kernels.find("float __attribute__((ext_vector_type(16))) mma_acc0"), std::string::npos) << kernels;
    // A and B fragment reads from LDS: one vector access each.
    size_t vector_reads = 0;
    for (auto pos = kernels.find("__typeof__(mma_"); pos != std::string::npos;
         pos = kernels.find("__typeof__(mma_", pos + 1)) {
        ++vector_reads;
    }
    EXPECT_GE(vector_reads, 2u) << kernels;
}

TEST(ROCMMMATest, RawMfma32x32x8_128x96Tile_LaunchBounds) {
    auto block_hint = gpu::MmaBlockSize::parse_block_size("32x32x8");
    EXPECT_EQ(block_hint.m, 32);
    EXPECT_EQ(block_hint.n, 32);
    EXPECT_EQ(block_hint.k, 8);
    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;
    auto tiling = arch.mma_support()->get_mma_tiling(
        {symbolic::integer(128), symbolic::integer(96), symbolic::integer(1024)},
        types::PrimitiveType::Half,
        types::PrimitiveType::Float,
        &block_hint,
        nullptr
    );
    ASSERT_TRUE(tiling.has_value());
    EXPECT_EQ(tiling->macro_tiling.blocks_m, 4);
    EXPECT_EQ(tiling->macro_tiling.blocks_n, 3);

    sdfg::builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto [block, matmul_node] = build_offloaded_mma_structure(builder, 1024, 1152, 1024, 128, 96, 16, arch);
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::
        expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch, &block_hint));
    EXPECT_NO_THROW(builder.subject().validate());

    auto out = test::utils::test_codegen(builder.subject(), "mfma32_128x96", true);
    std::string kernels;
    for (auto& [name, snippet] : out.snippets) {
        kernels += snippet.content;
    }
    // 4 x 3 waves of 64 lanes.
    EXPECT_NE(kernels.find("__global__ void __launch_bounds__(768) kernel_"), std::string::npos) << kernels;
}

// K-major B (C = A @ W^T): the B tile is [k][n] with global strides [1, K]. The copy must sweep the
// unit-stride k fastest across lanes and widen like A; sweeping n fastest reads 2 KB apart per lane.
TEST(ROCMMMATest, LocalStorageKMajorBCopyIsCoalesced_gfx90a) {
    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;
    sdfg::builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto [block, matmul_node] =
        build_offloaded_mma_structure(builder, 1024, 1024, 1024, 32, 32, 16, arch, /*b_k_major=*/true);
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch));
    strip_mine_k(builder, 4);
    localize(builder, "tile_k0");
    EXPECT_NO_THROW(builder.subject().validate());

    auto* b = find_local_load(builder.subject().root(), "B");
    ASSERT_NE(b, nullptr);
    EXPECT_EQ(b->layout().layout, gpu::MMA_LAYOUT_COL_MAJOR);

    {
        analysis::AnalysisManager am(builder.subject());
        transformations::TileVectorizer tv(*find_loop(am, "tile_k0_tile0"));
        ASSERT_TRUE(tv.can_be_applied(builder, am));
        tv.apply(builder, am);
    }
    auto* copy_a = find_copy_from(builder.subject().root(), "A");
    ASSERT_NE(copy_a, nullptr);
    EXPECT_EQ(copy_a->atom(), tiles::CopyAtom::VectorSync) << copy_a->toStr();
    EXPECT_EQ(copy_a->bytes(), 16u) << copy_a->toStr();

    auto* copy_b = find_copy_from(builder.subject().root(), "B");
    ASSERT_NE(copy_b, nullptr);
    // emit_cooperative_copy_loop delinearizes the lane index row-major: the last dim is lane-fastest.
    EXPECT_TRUE(symbolic::eq(copy_b->plan().src.strides().back(), symbolic::one())) << copy_b->toStr();
    EXPECT_EQ(copy_b->atom(), tiles::CopyAtom::VectorSync) << copy_b->toStr();
    EXPECT_EQ(copy_b->bytes(), 16u) << copy_b->toStr();

    auto out = test::utils::test_codegen(builder.subject(), "kmajor_b_global", true);
    std::string kernels;
    for (auto& [name, snippet] : out.snippets) {
        kernels += snippet.content;
    }
    EXPECT_EQ(
        kernels.find("(B))[1024*block_col + 16*tile_k0_tile0 + ((__tc_c) / (32)) + 1024*((__tc_c) % (32))]"),
        std::string::npos
    ) << kernels;
}

// fp32 K-major staging of a row-major B: 4x4 blocks load as coalesced 16-byte rows, regrouped in registers.
TEST(ROCMMMATest, LocalStorageCoalescedBStagesKMajorFp32_gfx90a) {
    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;
    sdfg::builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto [block, matmul_node] = build_offloaded_mma_structure(
        builder,
        1024,
        1024,
        1024,
        32,
        32,
        16,
        arch,
        /*b_k_major=*/false,
        types::PrimitiveType::Float,
        types::PrimitiveType::Float
    );
    analysis::AnalysisManager analysis_manager(builder.subject());
    ASSERT_TRUE(
        passes::expansion::expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch))
            .expanded
    );
    strip_mine_k(builder, 2);
    localize(builder, "tile_k0", /*transpose_b=*/true);
    EXPECT_NO_THROW(builder.subject().validate());

    {
        analysis::AnalysisManager am(builder.subject());
        transformations::TileVectorizer tv(*find_loop(am, "tile_k0_tile0"));
        ASSERT_TRUE(tv.can_be_applied(builder, am));
        tv.apply(builder, am);
    }
    auto* copy_b = find_copy_from(builder.subject().root(), "B");
    ASSERT_NE(copy_b, nullptr);
    EXPECT_EQ(copy_b->atom(), tiles::CopyAtom::CoalesceSync) << copy_b->toStr();
    EXPECT_EQ(copy_b->bytes(), 16u) << copy_b->toStr();

    auto out = test::utils::test_codegen(builder.subject(), "kmajor_b_fp32", true);
    std::string kernels;
    for (auto& [name, snippet] : out.snippets) {
        kernels += snippet.content;
    }
    EXPECT_NE(kernels.find("const uint4 __tc_v = *reinterpret_cast<const uint4*>"), std::string::npos) << kernels;
    EXPECT_NE(kernels.find("*reinterpret_cast<uint4*>"), std::string::npos) << kernels;
    EXPECT_NE(kernels.find("make_uint4(__tc_x[0][0], __tc_x[1][0], __tc_x[2][0], __tc_x[3][0])"), std::string::npos)
        << kernels;
}

// Register-staged pipelining of the fp32 coalesced block copy: each lane holds 16 words per 4x4 block.
TEST(ROCMMMATest, SoftwarePipeliningRegisterStagedCoalesceFp32_gfx90a) {
    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;
    sdfg::builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto [block, matmul_node] = build_offloaded_mma_structure(
        builder,
        1024,
        1024,
        1024,
        32,
        32,
        16,
        arch,
        /*b_k_major=*/false,
        types::PrimitiveType::Float,
        types::PrimitiveType::Float
    );
    analysis::AnalysisManager analysis_manager(builder.subject());
    ASSERT_TRUE(
        passes::expansion::expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch))
            .expanded
    );
    strip_mine_k(builder, 2);
    localize(builder, "tile_k0", /*transpose_b=*/true);
    {
        analysis::AnalysisManager am(builder.subject());
        transformations::SoftwarePipelining sp(*find_loop(am, "tile_k0_tile0"), 2, false, /*register_staged=*/true);
        ASSERT_TRUE(sp.can_be_applied(builder, am));
        sp.apply(builder, am);
    }
    {
        analysis::AnalysisManager am(builder.subject());
        transformations::TileVectorizer tv(*find_loop(am, "wave_col0"));
        ASSERT_TRUE(tv.can_be_applied(builder, am));
        tv.apply(builder, am);
    }
    size_t coalesced = 0;
    visitor::for_each_block(builder.subject().root(), [&](structured_control_flow::Block& b) {
        for (auto* lib : b.dataflow().library_nodes()) {
            if (auto* tc = dynamic_cast<tiles::TileCopyNode*>(lib)) {
                EXPECT_NE(tc->atom(), tiles::CopyAtom::ScalarSync) << tc->toStr();
                coalesced += tc->atom() == tiles::CopyAtom::CoalesceSync;
            }
        }
    });
    EXPECT_GT(coalesced, 0u);

    auto out = test::utils::test_codegen(builder.subject(), "reg_staged_fp32_coalesce", true);
    std::string kernels;
    for (auto& [name, snippet] : out.snippets) {
        kernels += snippet.content;
    }
    EXPECT_NE(kernels.find("[16 * __tc_i + 15]"), std::string::npos) << kernels;
    EXPECT_NE(kernels.find("make_uint4("), std::string::npos) << kernels;
}

namespace {

constexpr int kSkM = 16, kSkN = 128, kSkK = 256, kSkTileM = 16, kSkTileN = 32, kSkPanelBlocks = 4;
constexpr int64_t kSkTiles = (kSkM / kSkTileM) * (kSkN / kSkTileN);
constexpr int64_t kSkPanels = kSkK / 16 / kSkPanelBlocks;

/// Expanded and K-panel tiled MMA nest over a (M/tile_m) x (N/tile_n) grid band anchored at `block_row`.
void build_streamk_nest(builder::StructuredSDFGBuilder& builder) {
    auto& arch = gpu::rocm::ROCM_ARCH_GFX90A;
    auto [block, matmul_node] = build_offloaded_mma_structure(
        builder,
        kSkM,
        kSkN,
        kSkK,
        kSkTileM,
        kSkTileN,
        16,
        arch,
        true,
        types::PrimitiveType::BFloat,
        types::PrimitiveType::BFloat
    );
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::expansion::expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch));
    strip_mine_k(builder, kSkPanelBlocks);
}

bool streamk_applies(builder::StructuredSDFGBuilder& builder, size_t num_blocks) {
    analysis::AnalysisManager am(builder.subject());
    transformations::StreamK xform(*find_loop(am, "block_row"), num_blocks);
    return xform.can_be_applied(builder, am);
}

void apply_streamk(builder::StructuredSDFGBuilder& builder, size_t num_blocks) {
    analysis::AnalysisManager am(builder.subject());
    transformations::StreamK xform(*find_loop(am, "block_row"), num_blocks);
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    xform.apply(builder, am);
    EXPECT_NO_THROW(builder.subject().validate());
}

template<typename T>
std::vector<T*> library_nodes_of(structured_control_flow::ControlFlowNode& root) {
    std::vector<T*> found;
    visitor::for_each_block(root, [&](structured_control_flow::Block& b) {
        for (auto* lib : b.dataflow().library_nodes()) {
            if (auto* node = dynamic_cast<T*>(lib)) {
                found.push_back(node);
            }
        }
    });
    return found;
}

std::vector<structured_control_flow::Map*> grid_maps(analysis::AnalysisManager& am) {
    std::vector<structured_control_flow::Map*> grids;
    for (auto* loop : am.get<analysis::LoopAnalysis>().loops()) {
        auto* map = dynamic_cast<structured_control_flow::Map*>(loop);
        if (map && map->schedule_type().category() == structured_control_flow::ScheduleTypeCategory::Offloader) {
            auto level = gpu::ScheduleType_GPU_Offload::target_level(map->schedule_type());
            if (level == gpu::TargetLevel::X_GRID || level == gpu::TargetLevel::Y_GRID ||
                level == gpu::TargetLevel::Z_GRID) {
                grids.push_back(map);
            }
        }
    }
    return grids;
}

/// The sequence holding the K-panel reduction, i.e. the body of the innermost wave map.
structured_control_flow::Sequence& wave_body(analysis::AnalysisManager& am) {
    auto* panel = find_loop(am, "tile_k0_tile0");
    return static_cast<structured_control_flow::Sequence&>(*panel->get_parent());
}

size_t count_blocks_after(structured_control_flow::Sequence& seq, structured_control_flow::ControlFlowNode& node) {
    return seq.size() - seq.index(node) - 1;
}

int64_t as_int(const symbolic::Expression& e) {
    return SymEngine::rcp_static_cast<const SymEngine::Integer>(e)->as_int();
}

} // namespace

/// Legality: on MMA fragment accumulators StreamK applies exactly to the aligned decompositions
/// num_blocks = tiles * S with S dividing the panel count.
TEST(ROCMMMATest, StreamKFragmentLegalityIsAlignedSplit_gfx90a) {
    for (size_t num_blocks = 1; num_blocks <= static_cast<size_t>(kSkTiles * kSkPanels) + 1; ++num_blocks) {
        builder::StructuredSDFGBuilder builder("streamk_mma", FunctionType_CPU);
        build_streamk_nest(builder);
        bool aligned = num_blocks % kSkTiles == 0 && kSkPanels % (num_blocks / kSkTiles) == 0;
        EXPECT_EQ(streamk_applies(builder, num_blocks), aligned) << num_blocks;
    }
}

/// Base (S = 1): one block per tile is a pure persistent remap; the band collapses to one X_GRID map of
/// `tiles` blocks, every K-panel range and the epilogue stay unchanged, and no merge is emitted.
TEST(ROCMMMATest, StreamKFragmentBaseOneSplitIsRemap_gfx90a) {
    builder::StructuredSDFGBuilder builder("streamk_mma", FunctionType_CPU);
    build_streamk_nest(builder);
    size_t epilogue_before;
    {
        analysis::AnalysisManager am(builder.subject());
        epilogue_before = count_blocks_after(wave_body(am), *find_loop(am, "tile_k0_tile0"));
    }

    apply_streamk(builder, kSkTiles);

    analysis::AnalysisManager am(builder.subject());
    auto grids = grid_maps(am);
    ASSERT_EQ(grids.size(), 1u);
    EXPECT_EQ(gpu::ScheduleType_GPU_Offload::target_level(grids[0]->schedule_type()), gpu::TargetLevel::X_GRID);
    EXPECT_EQ(gpu::ScheduleType_GPU_Offload::parallel_size(grids[0]->schedule_type())->as_int(), kSkTiles);
    EXPECT_EQ(as_int(find_loop(am, "tile_k0_tile0")->num_iterations()), kSkPanels);
    EXPECT_EQ(count_blocks_after(wave_body(am), *find_loop(am, "tile_k0_tile0")), epilogue_before);
    EXPECT_TRUE(library_nodes_of<gpu::GpuTileArrivalNode>(builder.subject().root()).empty());
    for (auto* old : {"block_row", "block_col"}) {
        EXPECT_FALSE(builder.subject().exists(old) && find_loop(am, old) != nullptr) << old;
    }
}

/// Step (S > 1): splitting every tile S ways shrinks each block's K-panel range to the constant P / S panels
/// starting at its split, and adds exactly one workspace store per fragment, one arrival expecting S blocks at
/// the tile's counter, and one election whose winner zeroes, sums the S peer slots and runs the unchanged
/// epilogue, which is moved rather than copied.
TEST(ROCMMMATest, StreamKFragmentStepSplitsMergeOnce_gfx90a) {
    for (int64_t splits : {2, 4}) {
        builder::StructuredSDFGBuilder builder("streamk_mma", FunctionType_CPU);
        build_streamk_nest(builder);
        size_t epilogue_before, fragments, stores_before;
        {
            analysis::AnalysisManager am(builder.subject());
            epilogue_before = count_blocks_after(wave_body(am), *find_loop(am, "tile_k0_tile0"));
            auto* panel = dynamic_cast<structured_control_flow::Reduce*>(find_loop(am, "tile_k0_tile0"));
            ASSERT_NE(panel, nullptr);
            fragments = panel->reductions().size();
            stores_before = library_nodes_of<gpu::GpuMmaFragmentStoreNode>(builder.subject().root()).size();
        }

        apply_streamk(builder, kSkTiles * splits);

        analysis::AnalysisManager am(builder.subject());
        auto grids = grid_maps(am);
        ASSERT_EQ(grids.size(), 1u);
        EXPECT_EQ(gpu::ScheduleType_GPU_Offload::parallel_size(grids[0]->schedule_type())->as_int(), kSkTiles * splits);
        auto bid = grids[0]->indvar();

        auto* panel = find_loop(am, "tile_k0_tile0");
        const int64_t per_block = kSkPanels / splits;
        EXPECT_EQ(as_int(panel->num_iterations()), per_block);
        EXPECT_TRUE(
            symbolic::eq(
                symbolic::expand(panel->init()),
                symbolic::expand(
                    symbolic::
                        mul(symbolic::mul(symbolic::mod(bid, symbolic::integer(splits)), symbolic::integer(per_block)),
                            panel->stride())
                )
            )
        ) << panel->init()->__str__();

        auto& body = wave_body(am);
        ASSERT_EQ(count_blocks_after(body, *panel), 3u);
        auto& store_block = dynamic_cast<structured_control_flow::Block&>(body.at(body.index(*panel) + 1));
        auto& arrival_block = dynamic_cast<structured_control_flow::Block&>(body.at(body.index(*panel) + 2));
        auto& election = dynamic_cast<structured_control_flow::IfElse&>(body.at(body.index(*panel) + 3));

        auto partial_stores = library_nodes_of<gpu::GpuMmaFragmentStoreNode>(store_block);
        EXPECT_EQ(partial_stores.size(), fragments);
        for (auto* store : partial_stores) {
            EXPECT_TRUE(store->coherent());
        }
        auto arrivals = library_nodes_of<gpu::GpuTileArrivalNode>(builder.subject().root());
        ASSERT_EQ(arrivals.size(), 1u);
        EXPECT_EQ(arrivals[0]->synchronization_strategy(), gpu::SynchronizationStrategy::CoherentStores);
        EXPECT_EQ(&arrivals[0]->get_parent(), &arrival_block.dataflow());
        EXPECT_TRUE(symbolic::eq(arrivals[0]->expected(), symbolic::integer(splits)));
        EXPECT_TRUE(symbolic::eq(arrivals[0]->index(), symbolic::div(bid, symbolic::integer(splits))));

        ASSERT_EQ(election.size(), 1u);
        auto& winner = election.at(0).first;
        ASSERT_EQ(winner.size(), 2u + epilogue_before);
        EXPECT_EQ(library_nodes_of<gpu::GpuMmaFillNode>(winner.at(0)).size(), fragments);
        auto& peers = dynamic_cast<structured_control_flow::For&>(winner.at(1));
        EXPECT_EQ(as_int(peers.num_iterations()), splits);
        auto partial_loads = library_nodes_of<gpu::GpuMmaFragmentLoadNode>(peers.root());
        EXPECT_EQ(partial_loads.size(), fragments);
        for (auto* load : partial_loads) {
            EXPECT_TRUE(load->coherent());
        }
        EXPECT_EQ(library_nodes_of<gpu::GpuMmaFragmentEltwiseAddNode>(peers.root()).size(), fragments);
        EXPECT_EQ(
            library_nodes_of<gpu::GpuMmaFragmentStoreNode>(builder.subject().root()).size(), stores_before + fragments
        );
    }
}

/// Preservation: the split nest is still staged and pipelined like the unsplit one (constant panel trip) and
/// generates a kernel launched on tiles * S blocks with a static workspace and one tile-arrival atomic. The partials
/// go through device-coherent stores/loads and the arrival avoids full device fences.
TEST(ROCMMMATest, StreamKFragmentSplitPreservesStagingAndPipelining_gfx90a) {
    constexpr int64_t splits = 2;
    builder::StructuredSDFGBuilder builder("streamk_mma", FunctionType_CPU);
    build_streamk_nest(builder);
    apply_streamk(builder, kSkTiles * splits);

    localize(builder, "tile_k0");
    {
        analysis::AnalysisManager am(builder.subject());
        transformations::SoftwarePipelining sp(*find_loop(am, "tile_k0_tile0"), 2, false, true);
        ASSERT_TRUE(sp.can_be_applied(builder, am));
        sp.apply(builder, am);
    }
    EXPECT_NO_THROW(builder.subject().validate());

    auto out = test::utils::test_codegen(builder.subject(), "streamk_mma", true);
    std::string kernels;
    for (auto& [name, snippet] : out.snippets) {
        kernels += snippet.content;
    }
    EXPECT_NE(
        out.main_function.find("dim3((int)(" + std::to_string(kSkTiles * splits) + "), (int)(1), (int)(1))"),
        std::string::npos
    ) << out.main_function;
    EXPECT_NE(kernels.find("static __device__ float __streamk_workspace"), std::string::npos) << kernels;
    EXPECT_NE(kernels.find("static __device__ int __streamk_arrivals"), std::string::npos) << kernels;
    size_t atomics = 0;
    for (size_t pos = kernels.find("atomicAdd("); pos != std::string::npos; pos = kernels.find("atomicAdd(", pos + 1)) {
        ++atomics;
    }
    EXPECT_EQ(atomics, 1u) << kernels;
    EXPECT_NE(kernels.find("__hip_atomic_store((reinterpret_cast<float *>(__streamk_workspace"), std::string::npos)
        << kernels;
    EXPECT_NE(kernels.find("= __hip_atomic_load((reinterpret_cast<float *>(__streamk_workspace"), std::string::npos)
        << kernels;
    EXPECT_EQ(kernels.find("store_matrix_sync(__streamk_workspace"), std::string::npos) << kernels;
    EXPECT_NE(kernels.find("#if defined(__GFX9__)\n"), std::string::npos) << kernels;
}

} // namespace sdfg::rocm

namespace sdfg::rocm {

namespace {

std::string int8_kernels(const gpu::rocm::RocmArch& arch, const std::string& group) {
    sdfg::builder::StructuredSDFGBuilder builder("test_sdfg_int8", FunctionType_CPU);
    auto [block, matmul_node] = build_offloaded_mma_structure(
        builder,
        1024,
        1024,
        1024,
        32,
        32,
        16,
        arch,
        /*b_k_major=*/false,
        types::PrimitiveType::Int8,
        types::PrimitiveType::Int32
    );
    EXPECT_NO_THROW(builder.subject().validate());
    analysis::AnalysisManager analysis_manager(builder.subject());
    auto outcome =
        passes::expansion::expand_single_node(builder, analysis_manager, block, matmul_node, gpu::GpuMmaExpander(&arch));
    EXPECT_TRUE(outcome.expanded);
    EXPECT_NO_THROW(builder.subject().validate());

    std::string kernels;
    for (auto& [name, snippet] : test::utils::test_codegen(builder.subject(), group, true).snippets) {
        kernels += snippet.content;
    }
    return kernels;
}

} // namespace

TEST(ROCMMMATest, Int8_FullRateBlocks_gfx942) {
    // CDNA3's native Int8 MFMA is 16x16x32; rocWMMA would pad 16x16x16 to it at half the rate.
    auto kernels = int8_kernels(gpu::rocm::ROCM_ARCH_GFX942, "int8_gfx942");
    EXPECT_NE(kernels.find("rocwmma::matrix_a, 16, 16, 32, int8_t"), std::string::npos) << kernels;
    EXPECT_NE(kernels.find("rocwmma::matrix_b, 16, 16, 32, int8_t"), std::string::npos) << kernels;
    EXPECT_NE(kernels.find("rocwmma::accumulator, 16, 16, 32, int32_t> mma_acc"), std::string::npos) << kernels;
    EXPECT_NE(kernels.find("rocwmma::mma_sync("), std::string::npos) << kernels;
    // The Int32 accumulator is the output: C is neither loaded nor added, since a MatMul overwrites it.
    EXPECT_EQ(kernels.find("mma_c"), std::string::npos) << kernels;
}

TEST(ROCMMMATest, Int8_NativeBlocks_gfx90a) {
    auto kernels = int8_kernels(gpu::rocm::ROCM_ARCH_GFX90A, "int8_gfx90a");
    EXPECT_NE(kernels.find("rocwmma::matrix_a, 16, 16, 16, int8_t"), std::string::npos) << kernels;
    EXPECT_NE(kernels.find("rocwmma::accumulator, 16, 16, 16, int32_t> mma_acc"), std::string::npos) << kernels;
}

TEST(ROCMMMATest, Int8_Support) {
    auto* mma = gpu::rocm::ROCM_ARCH_GFX942.mma_support();
    ASSERT_NE(mma, nullptr);
    EXPECT_TRUE(mma->supported_types(types::PrimitiveType::Int8, types::PrimitiveType::Int32));
    // An Int8 output would wrap the Int32 sums.
    EXPECT_FALSE(mma->supported_types(types::PrimitiveType::Int8, types::PrimitiveType::Int8));
    EXPECT_EQ(
        mma->get_accumulator_type(types::PrimitiveType::Int8, types::PrimitiveType::Int32, types::PrimitiveType::Void),
        types::PrimitiveType::Int32
    );
    EXPECT_TRUE(mma->is_valid_block_size({16, 16, 32}, types::PrimitiveType::Int8, types::PrimitiveType::Int32));
    EXPECT_TRUE(mma->is_valid_block_size({16, 16, 16}, types::PrimitiveType::Int8, types::PrimitiveType::Int32));
    EXPECT_FALSE(mma->is_valid_block_size({32, 32, 8}, types::PrimitiveType::Int8, types::PrimitiveType::Int32));
    EXPECT_FALSE(
        gpu::rocm::ROCM_ARCH_GFX90A.mma_support()
            ->is_valid_block_size({16, 16, 32}, types::PrimitiveType::Int8, types::PrimitiveType::Int32)
    );

    // K = 48 only divides by 16: the half-rate block still applies.
    auto tiling = mma->get_mma_tiling(
        {symbolic::integer(64), symbolic::integer(64), symbolic::integer(48)},
        types::PrimitiveType::Int8,
        types::PrimitiveType::Int32,
        nullptr,
        nullptr
    );
    ASSERT_TRUE(tiling.has_value());
    EXPECT_EQ(tiling->mma_block_size.k, 16);
}

} // namespace sdfg::rocm

namespace sdfg {

TEST(ROCMMMATest, ClippedFragmentLayoutReportsClippedShape) {
    auto s16 = symbolic::integer(16);
    auto rows = symbolic::sub(symbolic::integer(1000), symbolic::symbol("i0"));
    gpu::GpuMmaFromMemoryLayout layout{
        .offset = symbolic::zero(),
        .ldstride = symbolic::integer(1000),
        .layout = gpu::MMA_LAYOUT_ROW_MAJOR,
        .rows = rows,
    };
    ASSERT_TRUE(layout.clipped());
    auto t = layout.to_tensor_layout(gpu::MmaBlockSize(16, 16, 16), gpu::MmaFragmentType::A);
    ASSERT_TRUE(t.has_value());
    EXPECT_TRUE(symbolic::eq(t->shape()[0], symbolic::min(s16, rows)));
    EXPECT_TRUE(symbolic::eq(t->shape()[1], s16));
    // Both the block shape (a padded local buffer) and the clipped shape relocalize.
    EXPECT_TRUE(layout.matches_access_shape({s16, s16}, gpu::MmaBlockSize(16, 16, 16), gpu::MmaFragmentType::A));
    EXPECT_TRUE(layout.matches_access_shape(t->shape(), gpu::MmaBlockSize(16, 16, 16), gpu::MmaFragmentType::A));

    nlohmann::json j;
    gpu::serialize_mma_from_memory_layout(j, layout);
    auto back = gpu::deserialize_mma_from_memory_layout(j);
    ASSERT_FALSE(back.rows.is_null());
    EXPECT_TRUE(symbolic::eq(back.rows, rows));
    EXPECT_TRUE(back.cols.is_null());
}

TEST(ROCMMMATest, RaggedTilingCoversPaddedExtents) {
    auto* mma = gpu::rocm::ROCM_ARCH_GFX90A.mma_support();
    gpu::MmaBlockSize b16(16, 16, 16);
    auto exact16 = mma->get_mma_tiling(
        {symbolic::integer(64), symbolic::integer(64), symbolic::integer(1000)},
        types::PrimitiveType::Half,
        types::PrimitiveType::Float,
        &b16,
        nullptr
    );
    EXPECT_FALSE(exact16.has_value());
    auto ragged = mma->get_ragged_mma_tiling(
        {symbolic::integer(64), symbolic::integer(64), symbolic::integer(1000)},
        types::PrimitiveType::Half,
        types::PrimitiveType::Half,
        types::PrimitiveType::Float,
        &b16,
        nullptr
    );
    ASSERT_TRUE(ragged.has_value());
    EXPECT_EQ(ragged->macro_tiling.blocks_m, 4);
    EXPECT_EQ(ragged->macro_tiling.blocks_n, 4);
}

} // namespace sdfg
