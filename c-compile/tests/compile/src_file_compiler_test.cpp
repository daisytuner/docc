#include <gtest/gtest.h>

#include "docc/compile/src_file_compiler.h"
#include "docc/compile/src_file_compiler_builder.h"

namespace docc::compile {
namespace {

TEST(SrcFileCompiler, ExposesResolvedCommandFragments) {
    SrcFileCompilerBuilder builder;
    builder.set_compiler("clang++")
        .set_output_dir("/tmp")
        .set_src_extension("cpp")
        .add_common_option("-O3")
        .add_compile_option("-Wall")
        .add_library_path("/runtime/lib", true)
        .add_link_option("-lruntime");

    SrcFileCompilerBuilder device;
    device.inherit(builder, true).add_compile_option("-x hip");
    builder.redirect_snippet("rocm.cpp", std::move(device));

    auto compiler = builder.build();
    EXPECT_EQ(compiler->compile_command_prefix(), "clang++ -O3 -Wall ");
    EXPECT_EQ(compiler->compile_command_prefix("rocm.cpp"), "clang++ -O3 -Wall -x hip ");
    EXPECT_EQ(compiler->link_command_suffix(), "-L \"/runtime/lib\" -Wl,-rpath,\"/runtime/lib\" -lruntime ");
}

} // namespace
} // namespace docc::compile
