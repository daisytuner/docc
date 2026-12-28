#include "docc/compile/codegen_build_pool.h"

#include <gtest/gtest.h>

#include <atomic>
#include <stdexcept>

using namespace docc::compile;

namespace {

NoopCompiler noop_compiler;

class FakeCompileState : public CompileState {
    bool throw_in_codegen_;
    bool throw_in_compile_;
    int codegen_order_;
    int compile_min_order_;
    std::atomic_int& compiled_;

public:
    FakeCompileState(
        std::atomic_int& compiled,
        bool throw_in_codegen = false,
        bool throw_in_compile = false,
        int codegen_order = 0,
        int compile_min_order = 0
    )
        : throw_in_codegen_(throw_in_codegen), throw_in_compile_(throw_in_compile), codegen_order_(codegen_order),
          compile_min_order_(compile_min_order), compiled_(compiled) {
    }

    bool codegen() override {
        if (throw_in_codegen_) {
            throw std::runtime_error("codegen failed");
        }
        return true;
    }

    bool has_compile_action() override {
        return true;
    }

    bool compile() override {
        if (throw_in_compile_) {
            throw std::runtime_error("Compilation failed");
        }
        ++compiled_;
        return true;
    }

    int codegen_order() const override {
        return codegen_order_;
    }
    int compile_min_order() const override {
        return compile_min_order_;
    }
    CodegenCompiler& creator() const override {
        return noop_compiler;
    }
};

void expect_rethrown(CodegenBuildPool& pool, const std::string& message) {
    try {
        pool.await_compiles_finished();
        FAIL() << "expected the worker's exception to be rethrown";
    } catch (const std::runtime_error& e) {
        EXPECT_EQ(e.what(), message);
    }
}

} // namespace

TEST(CodegenBuildPoolTest, Parallel_Success) {
    std::atomic_int compiled = 0;
    CodegenBuildPool pool(4);
    for (int i = 0; i < 8; ++i) {
        pool.add_compile_state(std::make_unique<FakeCompileState>(compiled));
    }
    pool.await_compiles_finished();
    EXPECT_EQ(compiled, 8);
}

// A worker thread whose compile throws used to call std::terminate, aborting the process
TEST(CodegenBuildPoolTest, Parallel_CompileError_Rethrown) {
    std::atomic_int compiled = 0;
    CodegenBuildPool pool(4);
    pool.add_compile_state(std::make_unique<FakeCompileState>(compiled));
    pool.add_compile_state(std::make_unique<FakeCompileState>(compiled, false, true));
    pool.add_compile_state(std::make_unique<FakeCompileState>(compiled));

    expect_rethrown(pool, "Compilation failed");
    EXPECT_EQ(compiled, 2);
}

TEST(CodegenBuildPoolTest, Parallel_CodegenError_Rethrown) {
    std::atomic_int compiled = 0;
    CodegenBuildPool pool(4);
    pool.add_compile_state(std::make_unique<FakeCompileState>(compiled, true, false, 0, 0));
    // Gated on the failing codegen (order 0); must still run instead of waiting forever
    pool.add_compile_state(std::make_unique<FakeCompileState>(compiled, false, false, 1, 1));

    expect_rethrown(pool, "codegen failed");
    EXPECT_EQ(compiled, 1);
}

TEST(CodegenBuildPoolTest, Parallel_ErrorIsCleared) {
    std::atomic_int compiled = 0;
    CodegenBuildPool pool(2);
    pool.add_compile_state(std::make_unique<FakeCompileState>(compiled, false, true));
    expect_rethrown(pool, "Compilation failed");

    pool.add_compile_state(std::make_unique<FakeCompileState>(compiled));
    EXPECT_NO_THROW(pool.await_compiles_finished());
    EXPECT_EQ(compiled, 1);
}

TEST(CodegenBuildPoolTest, Serial_CompileError_Propagates) {
    std::atomic_int compiled = 0;
    CodegenBuildPool pool(1);
    auto state = std::make_unique<FakeCompileState>(compiled, false, true);
    EXPECT_THROW(pool.add_compile_state(std::move(state)), std::runtime_error);
}
