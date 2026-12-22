// Code generation checks for CUDA graph capture (DoccOptions.cuda_async_alloc / "cuda_async_alloc" metadata).
// The end-to-end capture/replay test lives in pytorch/tests/pipelines/test_qwen_graph_capture.py and needs a GPU;
// these tests verify the same requirements on the generated code without one.

#include <gtest/gtest.h>

#include <string>
#include <unordered_set>
#include <vector>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/codegen/code_snippet_factory.h"
#include "sdfg/codegen/language_extensions/c_language_extension.h"
#include "sdfg/codegen/utils.h"
#include "sdfg/data_flow/library_nodes/math/blas/gemm_node.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/targets/cuda/cuda.h"
#include "sdfg/targets/cuda/cuda_data_offloading_node.h"
#include "sdfg/targets/cuda/cuda_offload_dispatcher_strategy.h"
#include "sdfg/targets/cuda/plugin.h"
#include "sdfg/targets/offloading/data_offloading_node.h"

namespace sdfg::cuda {
namespace {

bool contains(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

size_t count(const std::string& haystack, const std::string& needle) {
    size_t n = 0;
    for (size_t pos = haystack.find(needle); pos != std::string::npos; pos = haystack.find(needle, pos + 1)) {
        ++n;
    }
    return n;
}

bool has_global(const codegen::CodeSnippetFactory& factory, const std::string& needle) {
    for (const auto& snippet : factory.globals_snippets()) {
        if (contains(snippet, needle)) {
            return true;
        }
    }
    return false;
}

bool has_stream_setter(const codegen::CodeSnippetFactory& factory) {
    return has_global(factory, "static cudaStream_t __daisy_stream") &&
           has_global(factory, "extern \"C\" __attribute__((weak)) void __daisy_set_stream(void* __s)");
}

// Calls that allocate, free or copy outside the capturing stream, or that synchronize; any of these
// invalidates a CUDA stream capture.
void expect_capturable(const std::string& code) {
    for (const char* call :
         {"cudaMalloc(",
          "cudaFree(",
          "cudaMemcpy(",
          "cudaMemset(",
          "cudaDeviceSynchronize(",
          "cublasCreate(&handle)",
          "cublasDestroy("}) {
        EXPECT_FALSE(contains(code, call)) << "capture-unsafe call '" << call << "' in:\n" << code;
    }
}

struct Generated {
    std::string code;
    codegen::CodeSnippetFactory factory;
};

void dispatch_offload(
    Generated& out, offloading::DataTransferDirection direction, offloading::BufferLifecycle lifecycle, bool async
) {
    builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    builder.subject().add_metadata("cuda_async_alloc", async ? "1" : "0");

    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer pointer_type(base_desc);
    builder.add_container("A_host", pointer_type);
    builder.add_container("A_device", pointer_type);
    builder.add_container("N", types::Scalar(types::PrimitiveType::Int32));

    const bool is_free = lifecycle == offloading::BufferLifecycle::FREE;
    auto [block, node] = offloading::add_offloading_block<CUDADataOffloadingNode>(
        builder,
        builder.subject().root(),
        lifecycle == offloading::BufferLifecycle::ALLOC ? "A_device" : "A_host",
        "A_device",
        direction,
        lifecycle,
        pointer_type,
        DebugInfo(),
        is_free ? SymEngine::null : symbolic::symbol("N"),
        symbolic::integer(0)
    );

    codegen::CLanguageExtension language_extension(builder.subject());
    analysis::AnalysisManager analysis_manager(builder.subject());
    codegen::PrettyPrinter stream;
    codegen::PrettyPrinter globals;
    CUDADataOffloadingNodeDispatcher
        dispatcher(language_extension, builder.subject(), analysis_manager, block.dataflow(), node);
    dispatcher.dispatch(stream, globals, out.factory);
    out.code = stream.str();
}

void dispatch_gemm(Generated& out, const data_flow::ImplementationType& impl, bool async) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);
    auto& sdfg = builder.subject();
    sdfg.add_metadata("cuda_async_alloc", async ? "1" : "0");

    const int m = 16, n = 256, k = 64;
    types::Scalar desc(types::PrimitiveType::Float);
    types::Array a_type(desc, symbolic::integer(m * k));
    types::Array b_type(desc, symbolic::integer(k * n));
    types::Array c_type(desc, symbolic::integer(m * n));
    builder.add_container("A", a_type);
    builder.add_container("B", b_type);
    builder.add_container("C", c_type);

    auto& block = builder.add_block(sdfg.root());
    auto& a_node = builder.add_access(block, "A");
    auto& b_node = builder.add_access(block, "B");
    auto& c_node = builder.add_access(block, "C");
    auto& gemm_node = static_cast<math::blas::GEMMNode&>(builder.add_library_node<math::blas::GEMMNode>(
        block,
        DebugInfo(),
        impl,
        math::blas::BLAS_Precision::s,
        math::blas::BLAS_Layout::RowMajor,
        math::blas::BLAS_Transpose::No,
        math::blas::BLAS_Transpose::Trans,
        symbolic::integer(m),
        symbolic::integer(n),
        symbolic::integer(k),
        symbolic::integer(k),
        symbolic::integer(k),
        symbolic::integer(n)
    ));
    auto& alpha_node = builder.add_constant(block, "1.0", desc);
    auto& beta_node = builder.add_constant(block, "0.0", desc);
    builder.add_computational_memlet(block, a_node, gemm_node, "__A", {symbolic::integer(0)}, a_type);
    builder.add_computational_memlet(block, b_node, gemm_node, "__B", {symbolic::integer(0)}, b_type);
    builder.add_computational_memlet(block, c_node, gemm_node, "__C", {symbolic::integer(0)}, c_type);
    builder.add_computational_memlet(block, alpha_node, gemm_node, "__alpha", {}, desc);
    builder.add_computational_memlet(block, beta_node, gemm_node, "__beta", {}, desc);

    codegen::LibraryNodeDispatcherRegistry local_registry;
    plugins::Context ctx{
        serializer::LibraryNodeSerializerRegistry::instance(),
        codegen::NodeDispatcherRegistry::instance(),
        codegen::MapDispatcherRegistry::instance(),
        codegen::ReduceDispatcherRegistry::instance(),
        local_registry,
        tiles::TileTargetRegistry::instance()
    };
    register_cuda_plugin(ctx);
    auto dispatcher_fn =
        local_registry.get_library_node_dispatcher(math::blas::LibraryNodeType_GEMM.value() + "::" + impl.value());
    ASSERT_NE(dispatcher_fn, nullptr);

    codegen::CLanguageExtension language_extension(sdfg);
    analysis::AnalysisManager analysis_manager(sdfg);
    auto dispatcher = dispatcher_fn(language_extension, sdfg, analysis_manager, block.dataflow(), gemm_node);
    codegen::PrettyPrinter stream;
    codegen::PrettyPrinter globals;
    ASSERT_NO_THROW(dispatcher->dispatch(stream, globals, out.factory));
    out.code = stream.str();
}

std::string joined(const std::unordered_set<std::string>& snippets) {
    std::string result;
    for (const auto& snippet : snippets) {
        result += snippet;
    }
    return result;
}

} // namespace

TEST(CUDAGraphCaptureTest, AllocUsesPersistentStreamOrderedScratch) {
    Generated gen;
    dispatch_offload(gen, offloading::DataTransferDirection::NONE, offloading::BufferLifecycle::ALLOC, true);

    expect_capturable(gen.code);
    // Allocated once (outside capture, during warm-up) and reused, so replays never allocate.
    EXPECT_TRUE(contains(gen.code, "static void *__daisy_scratch_")) << gen.code;
    EXPECT_TRUE(contains(gen.code, "static int64_t __daisy_scratch_")) << gen.code;
    EXPECT_TRUE(contains(gen.code, "cudaMallocAsync(&__daisy_scratch_")) << gen.code;
    EXPECT_TRUE(contains(gen.code, ", N, __daisy_stream);")) << gen.code;
    EXPECT_TRUE(contains(gen.code, "A_device = _dev;")) << gen.code;
    EXPECT_TRUE(has_stream_setter(gen.factory));
}

TEST(CUDAGraphCaptureTest, TransfersAreStreamOrdered) {
    Generated h2d;
    dispatch_offload(h2d, offloading::DataTransferDirection::H2D, offloading::BufferLifecycle::NO_CHANGE, true);
    expect_capturable(h2d.code);
    EXPECT_TRUE(contains(h2d.code, "err = cudaMemcpyAsync(A_device, A_host, N, cudaMemcpyHostToDevice, __daisy_stream);"))
        << h2d.code;
    EXPECT_TRUE(has_stream_setter(h2d.factory));

    Generated d2h;
    dispatch_offload(d2h, offloading::DataTransferDirection::D2H, offloading::BufferLifecycle::NO_CHANGE, true);
    expect_capturable(d2h.code);
    EXPECT_TRUE(contains(d2h.code, "err = cudaMemcpyAsync(A_host, A_device, N, cudaMemcpyDeviceToHost, __daisy_stream);"))
        << d2h.code;
}

TEST(CUDAGraphCaptureTest, FreeIsElided) {
    Generated gen;
    dispatch_offload(gen, offloading::DataTransferDirection::NONE, offloading::BufferLifecycle::FREE, true);

    expect_capturable(gen.code);
    EXPECT_FALSE(contains(gen.code, "cudaFreeAsync(")) << gen.code;
    EXPECT_TRUE(contains(gen.code, "// No free in graph capture mode")) << gen.code;
}

TEST(CUDAGraphCaptureTest, DisabledKeepsSynchronousOffloading) {
    Generated alloc;
    dispatch_offload(alloc, offloading::DataTransferDirection::NONE, offloading::BufferLifecycle::ALLOC, false);
    EXPECT_TRUE(contains(alloc.code, "err = cudaMalloc(&_dev, N);")) << alloc.code;
    EXPECT_FALSE(contains(alloc.code, "__daisy_scratch_")) << alloc.code;

    Generated h2d;
    dispatch_offload(h2d, offloading::DataTransferDirection::H2D, offloading::BufferLifecycle::NO_CHANGE, false);
    EXPECT_TRUE(contains(h2d.code, "err = cudaMemcpy(A_device, A_host, N, cudaMemcpyHostToDevice);")) << h2d.code;

    Generated free_gen;
    dispatch_offload(free_gen, offloading::DataTransferDirection::NONE, offloading::BufferLifecycle::FREE, false);
    EXPECT_TRUE(contains(free_gen.code, "err = cudaFree(A_device);")) << free_gen.code;
}

TEST(CUDAGraphCaptureTest, CublasHandleIsCachedAndBoundToStream) {
    Generated gen;
    dispatch_gemm(gen, ImplementationType_CUDAWithoutTransfers, true);

    const std::string setup = joined(gen.factory.setup_snippets());
    const std::string teardown = joined(gen.factory.teardown_snippets());

    expect_capturable(gen.code);
    expect_capturable(setup);
    EXPECT_TRUE(contains(gen.code, "cublasSgemm(handle,")) << gen.code;
    // Created once into a persistent handle, then bound to the caller's stream on every call.
    EXPECT_TRUE(contains(setup, "if (__daisy_cublas_handle == nullptr) {")) << setup;
    EXPECT_TRUE(contains(setup, "cublasCreate(&__daisy_cublas_handle)")) << setup;
    EXPECT_TRUE(contains(setup, "handle = __daisy_cublas_handle;")) << setup;
    EXPECT_TRUE(contains(setup, "cublasSetStream(handle, __daisy_stream)")) << setup;
    EXPECT_FALSE(contains(teardown, "cublasDestroy")) << teardown;
    EXPECT_TRUE(has_global(gen.factory, "static cublasHandle_t __daisy_cublas_handle = nullptr;"));
    EXPECT_TRUE(has_stream_setter(gen.factory));
}

TEST(CUDAGraphCaptureTest, CublasWithTransfersIsStreamOrdered) {
    Generated gen;
    dispatch_gemm(gen, ImplementationType_CUDAWithTransfers, true);

    expect_capturable(gen.code);
    expect_capturable(joined(gen.factory.setup_snippets()));
    EXPECT_EQ(count(gen.code, "cudaMallocAsync("), 3u) << gen.code;
    EXPECT_EQ(count(gen.code, "cudaMemcpyAsync("), 4u) << gen.code;
    EXPECT_EQ(count(gen.code, "cudaFreeAsync("), 3u) << gen.code;
    EXPECT_EQ(count(gen.code, ", __daisy_stream);"), 10u) << gen.code;
    EXPECT_TRUE(has_stream_setter(gen.factory));
}

TEST(CUDAGraphCaptureTest, CublasDisabledKeepsPerCallHandle) {
    Generated gen;
    dispatch_gemm(gen, ImplementationType_CUDAWithoutTransfers, false);

    const std::string setup = joined(gen.factory.setup_snippets());
    EXPECT_TRUE(contains(setup, "cublasCreate(&handle)")) << setup;
    EXPECT_FALSE(contains(setup, "cublasSetStream")) << setup;
    EXPECT_TRUE(contains(joined(gen.factory.teardown_snippets()), "cublasDestroy(handle)"));
}

TEST(CUDAGraphCaptureTest, OffloadKernelLaunchesOnDaisyStream) {
    builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    codegen::CLanguageExtension language_extension(builder.subject());
    CUDAOffloadDispatcherStrategy strategy;

    codegen::PrettyPrinter stream;
    symbolic::Expression gx = symbolic::integer(16), gy = symbolic::one(), gz = symbolic::one();
    symbolic::Expression bx = symbolic::integer(128), by = symbolic::one(), bz = symbolic::one();
    std::vector<std::string> args = {"a", "b"};
    strategy.dispatch_kernel_call(stream, "kernel_0", language_extension, gx, gy, gz, bx, by, bz, args);

    const std::string code = stream.str();
    expect_capturable(code);
    EXPECT_TRUE(contains(
        code,
        "kernel_0<<<dim3((int)(16), (int)(1), (int)(1)), dim3((int)(128), (int)(1), (int)(1)), 0, "
        "__daisy_stream>>>(a, b);"
    )) << code;

    codegen::CodeSnippetFactory factory;
    strategy.emit_target_global_includes(factory);
    EXPECT_TRUE(has_stream_setter(factory));
}

} // namespace sdfg::cuda
