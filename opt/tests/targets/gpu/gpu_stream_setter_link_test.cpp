// Every GPU-offloaded SDFG emits the __daisy_stream global and its __daisy_set_stream setter. The C/LLVM path links
// the objects of several SDFGs into one binary (e.g. polybench.c and symm.c in rtl_test.py), so the setter must not be
// a strong definition. These tests link two SDFGs' globals against stub CUDA/HIP headers, so no GPU or SDK is needed.

#include <dlfcn.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include "sdfg/codegen/code_snippet_factory.h"
#include "sdfg/targets/cuda/cuda_offload_dispatcher_strategy.h"
#include "sdfg/targets/gpu/gpu_offload_base_dispatcher.h"
#include "sdfg/targets/rocm/rocm_offload_dispatcher_strategy.h"

namespace sdfg::gpu {
namespace {

void write_file(const std::filesystem::path& path, const std::string& content) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream(path) << content;
}

void write_stub_headers(const std::filesystem::path& include) {
    write_file(include / "cuda_runtime.h", "#pragma once\ntypedef struct CUstream_st* cudaStream_t;\n");
    write_file(include / "cuda_fp16.h", "#pragma once\n");
    write_file(include / "cuda_bf16.h", "#pragma once\n");
    write_file(include / "hip" / "hip_runtime.h", "#pragma once\ntypedef struct ihipStream_t* hipStream_t;\n");
    write_file(include / "hip" / "hip_bfloat16.h", "#pragma once\n");
}

// Writes the globals one SDFG emits through @p strategy, plus a function that uses its __daisy_stream.
void write_sdfg_source(GPUOffloadDispatcherStrategy& strategy, const std::filesystem::path& path, int id) {
    codegen::CodeSnippetFactory factory;
    strategy.emit_target_global_includes(factory);
    std::ofstream out(path);
    for (const auto& snippet : factory.globals_snippets()) {
        out << snippet << std::endl;
    }
    out << "extern \"C\" void* sdfg_" << id << "_stream() { return (void*)__daisy_stream; }" << std::endl;
}

// Links two SDFG sources into one shared library and checks that the Python runtime can still find the setter.
void expect_two_sdfgs_link(GPUOffloadDispatcherStrategy& strategy, const std::string& name) {
    auto folder = std::filesystem::temp_directory_path() /
                  ("docc_stream_setter_" + name + "_" + std::to_string(::getpid()));
    std::filesystem::remove_all(folder);
    write_stub_headers(folder / "include");
    write_sdfg_source(strategy, folder / "sdfg_0.cpp", 0);
    write_sdfg_source(strategy, folder / "sdfg_1.cpp", 1);

    auto library = folder / "libsdfgs.so";
    std::string command = std::string(DOCC_TEST_CXX_COMPILER) + " -std=c++17 -shared -fPIC -I" +
                          (folder / "include").string() + " " + (folder / "sdfg_0.cpp").string() + " " +
                          (folder / "sdfg_1.cpp").string() + " -o " + library.string() + " 2>&1";
    ASSERT_EQ(std::system(command.c_str()), 0) << "linking two " << name << " SDFGs failed: " << command;

    void* handle = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
    ASSERT_NE(handle, nullptr) << dlerror();
    EXPECT_NE(dlsym(handle, "__daisy_set_stream"), nullptr);
    dlclose(handle);
    std::filesystem::remove_all(folder);
}

TEST(GPUStreamSetterLinkTest, TwoCudaSdfgsLinkIntoOneBinary) {
    sdfg::cuda::CUDAOffloadDispatcherStrategy strategy;
    expect_two_sdfgs_link(strategy, "cuda");
}

TEST(GPUStreamSetterLinkTest, TwoRocmSdfgsLinkIntoOneBinary) {
    sdfg::rocm::ROCMOffloadDispatcherStrategy strategy;
    expect_two_sdfgs_link(strategy, "rocm");
}

} // namespace
} // namespace sdfg::gpu
