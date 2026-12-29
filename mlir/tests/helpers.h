#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <llvm/ExecutionEngine/Orc/Core.h>
#include <llvm/ExecutionEngine/Orc/Mangling.h>
#include <llvm/Support/Error.h>

#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/Bufferization/Pipelines/Passes.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/ExecutionEngine/CRunnerUtils.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/InitAllDialects.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Target/LLVMIR/Dialect/All.h"

#include "docc/mlir/mlir_program.h"
#include "sdfg/plugins/plugins.h"
#include "sdfg/plugins/targets.h"

/* Buffer */

template<typename Base>
struct Buffer {
    std::shared_ptr<Base> data;
};

template<typename Base>
struct ScalarBuffer : Buffer<Base> {
    static ScalarBuffer<Base> empty() {
        ScalarBuffer<Base> buffer;
        buffer.data = std::make_shared<Base>();
        return buffer;
    }

    static ScalarBuffer<Base> value(Base val) {
        ScalarBuffer<Base> buffer;
        buffer.data = std::make_shared<Base>(val);
        return buffer;
    }
};

typedef ScalarBuffer<bool> ScalarI1;
typedef ScalarBuffer<int8_t> ScalarSI8;
typedef ScalarBuffer<int16_t> ScalarSI16;
typedef ScalarBuffer<int32_t> ScalarSI32;
typedef ScalarBuffer<int64_t> ScalarSI64;
typedef ScalarBuffer<__int128> ScalarSI128;
typedef ScalarBuffer<uint8_t> ScalarUI8;
typedef ScalarBuffer<uint16_t> ScalarUI16;
typedef ScalarBuffer<uint32_t> ScalarUI32;
typedef ScalarBuffer<uint64_t> ScalarUI64;
typedef ScalarBuffer<unsigned __int128> ScalarUI128;
typedef ScalarBuffer<_Float16> ScalarF16;
typedef ScalarBuffer<__bf16> ScalarBF16;
typedef ScalarBuffer<float> ScalarF32;
typedef ScalarBuffer<double> ScalarF64;
#if defined(__linux__) && defined(__x86_64__)
typedef ScalarBuffer<__float128> ScalarF128;
#endif

template<typename Base>
struct TensorBuffer : Buffer<Base[]> {
    std::vector<size_t> dims;

    static size_t num_elements(const std::vector<size_t>& dims) {
        size_t n = 1;
        for (size_t dim : dims) {
            n *= dim;
        }
        return n;
    }

    size_t num_elements() {
        return num_elements(this->dims);
    }

    static TensorBuffer<Base> empty(const std::vector<size_t>& dims) {
        size_t n = num_elements(dims);
        TensorBuffer<Base> buffer;
        buffer.data = std::make_shared<Base[]>(n);
        buffer.dims = dims;
        return buffer;
    }

    static TensorBuffer<Base> values(const std::vector<size_t>& dims, const std::vector<Base>& vals) {
        size_t n = num_elements(dims);
        assert(vals.size() == n);
        auto data = std::make_shared<Base[]>(n);
        Base* raw_data = data.get();
        for (size_t i = 0; i < n; i++) {
            raw_data[i] = vals[i];
        }
        TensorBuffer<Base> buffer;
        buffer.data = data;
        buffer.dims = dims;
        return buffer;
    }

    static TensorBuffer<Base> zeros(const std::vector<size_t>& dims) {
        size_t n = num_elements(dims);
        auto data = std::make_shared<Base[]>(n);
        Base* raw_data = data.get();
        for (size_t i = 0; i < n; i++) {
            raw_data[i] = 0;
        }
        TensorBuffer<Base> buffer;
        buffer.data = data;
        buffer.dims = dims;
        return buffer;
    }

    static TensorBuffer<Base> ones(const std::vector<size_t>& dims) {
        size_t n = num_elements(dims);
        auto data = std::make_shared<Base[]>(n);
        Base* raw_data = data.get();
        for (size_t i = 0; i < n; i++) {
            raw_data[i] = 1;
        }
        TensorBuffer<Base> buffer;
        buffer.data = data;
        buffer.dims = dims;
        return buffer;
    }

    static TensorBuffer<Base> rand(const std::vector<size_t>& dims, Base low = 0, Base high = 1) {
        std::mt19937 rng(std::random_device{}());
        std::uniform_real_distribution<Base> dist(low, high);

        size_t n = num_elements(dims);
        auto data = std::make_shared<Base[]>(n);
        Base* raw_data = data.get();
        for (size_t i = 0; i < n; i++) {
            raw_data[i] = dist(rng);
        }
        TensorBuffer<Base> buffer;
        buffer.data = data;
        buffer.dims = dims;
        return buffer;
    }

    static TensorBuffer<Base> randint(const std::vector<size_t>& dims, Base low, Base high) {
        std::mt19937 rng(std::random_device{}());
        std::uniform_int_distribution<Base> dist(low, high);

        size_t n = num_elements(dims);
        auto data = std::make_shared<Base[]>(n);
        Base* raw_data = data.get();
        for (size_t i = 0; i < n; i++) {
            raw_data[i] = dist(rng);
        }
        TensorBuffer<Base> buffer;
        buffer.data = data;
        buffer.dims = dims;
        return buffer;
    }

    static TensorBuffer<Base> randn(const std::vector<size_t>& dims) {
        std::mt19937 rng(std::random_device{}());
        std::normal_distribution<Base> dist(0.0, 1.0);

        size_t n = num_elements(dims);
        auto data = std::make_shared<Base[]>(n);
        Base* raw_data = data.get();
        for (size_t i = 0; i < n; i++) {
            raw_data[i] = dist(rng);
        }
        TensorBuffer<Base> buffer;
        buffer.data = data;
        buffer.dims = dims;
        return buffer;
    }
};

typedef TensorBuffer<bool> TensorI1;
typedef TensorBuffer<int8_t> TensorSI8;
typedef TensorBuffer<int16_t> TensorSI16;
typedef TensorBuffer<int32_t> TensorSI32;
typedef TensorBuffer<int64_t> TensorSI64;
typedef TensorBuffer<__int128> TensorSI128;
typedef TensorBuffer<uint8_t> TensorUI8;
typedef TensorBuffer<uint16_t> TensorUI16;
typedef TensorBuffer<uint32_t> TensorUI32;
typedef TensorBuffer<uint64_t> TensorUI64;
typedef TensorBuffer<unsigned __int128> TensorUI128;
typedef TensorBuffer<_Float16> TensorF16;
typedef TensorBuffer<__bf16> TensorBF16;
typedef TensorBuffer<float> TensorF32;
typedef TensorBuffer<double> TensorF64;
#if defined(__linux__) && defined(__x86_64__)
typedef TensorBuffer<__float128> TensorF128;
#endif

/* MLIR execution */

template<typename T>
void append_packed_arg(std::vector<void*>& packed_args, T& arg) {
    packed_args.push_back(static_cast<void*>(&arg));
}

template<typename T>
void append_output_args(std::vector<void*>& packed_args, T* arg) {
    packed_args.push_back(static_cast<void*>(arg));
}

template<typename T1, typename T2>
void append_output_args(std::vector<void*>& packed_args, const std::pair<T1, T2>& args) {
    append_output_args(packed_args, args.first);
    append_output_args(packed_args, args.second);
}

template<typename... Args>
void append_output_args(std::vector<void*>& packed_args, const std::tuple<Args...>& args) {
    std::apply(
        [&packed_args](const auto&... values) {
            (append_output_args(packed_args, values), ...);
        },
        args
    );
}

template<typename... Args>
void compute_ref_impl(const std::string& mlir_str, const std::string& func_name, void* out_buffer, Args... args) {
    mlir::DialectRegistry registry;
    mlir::registerAllDialects(registry);
    mlir::registerConvertFuncToLLVMInterface(registry);
    mlir::registerAllToLLVMIRTranslations(registry);
    mlir::MLIRContext context(registry);

    auto module = mlir::parseSourceString<mlir::ModuleOp>(mlir_str, &context);
    ASSERT_FALSE(!module) << "Failed to parse MLIR";

    mlir::PassManager pass_manager(&context);
    mlir::bufferization::OneShotBufferizePassOptions bufferize_options;
    bufferize_options.bufferizeFunctionBoundaries = true;
    bufferize_options.functionBoundaryTypeConversion = mlir::bufferization::LayoutMapOption::IdentityLayoutMap;
    bufferize_options.bufferAlignment = 0;
    pass_manager.addPass(mlir::bufferization::createOneShotBufferizePass(bufferize_options));
    mlir::bufferization::buildBufferDeallocationPipeline(pass_manager, {});
    pass_manager.addPass(mlir::createConvertBufferizationToMemRefPass());
    pass_manager.addPass(mlir::createConvertLinalgToLoopsPass());
    pass_manager.addPass(mlir::createLowerAffinePass());
    pass_manager.addPass(mlir::createSCFToControlFlowPass());
    pass_manager.addPass(mlir::createConvertMathToLLVMPass());
    pass_manager.addPass(mlir::createArithToLLVMConversionPass());
    pass_manager.addPass(mlir::memref::createExpandStridedMetadataPass());
    mlir::FinalizeMemRefToLLVMConversionPassOptions memref_options;
    memref_options.useAlignedAlloc = true;
    pass_manager.addPass(mlir::createFinalizeMemRefToLLVMConversionPass(memref_options));
    mlir::ConvertFuncToLLVMPassOptions func_options;
    func_options.useBarePtrCallConv = true;
    pass_manager.addPass(mlir::createConvertFuncToLLVMPass(func_options));
    pass_manager.addPass(mlir::createConvertControlFlowToLLVMPass());
    pass_manager.addPass(mlir::createReconcileUnrealizedCastsPass());
    ASSERT_TRUE(mlir::succeeded(pass_manager.run(*module))) << "Failed to lower MLIR to the LLVM dialect";

    auto engine = mlir::ExecutionEngine::create(*module);
    ASSERT_TRUE(static_cast<bool>(engine))
        << "Failed to create the LLVM execution engine: " << llvm::toString(engine.takeError());

    // Non-contiguous memref.copy ops are lowered to a call into the MLIR C runner utils.
    (*engine)->registerSymbols([](llvm::orc::MangleAndInterner interner) {
        llvm::orc::SymbolMap symbols;
        symbols[interner("memrefCopy")] = {
            llvm::orc::ExecutorAddr::fromPtr(&memrefCopy), llvm::JITSymbolFlags::Exported
        };
        return symbols;
    });

    std::vector<void*> packed_args;
    (append_packed_arg(packed_args, args), ...);
    packed_args.push_back(out_buffer);
    if (auto error = (*engine)->invokePacked(func_name, packed_args)) {
        FAIL() << "Failed to invoke lowered function: " << llvm::toString(std::move(error));
    }
}

template<typename... Args>
bool aliases_any_arg(const void* ptr, const Args&... args) {
    bool aliases = false;
    (
        [&] {
            if constexpr (std::is_pointer_v<Args>) {
                aliases |= static_cast<const void*>(args) == ptr;
            }
        }(),
        ...
    );
    return aliases;
}

// Frees buffers returned by the lowered function, skipping null pointers, duplicates and input arguments.
template<typename... Args>
void free_ref_results(std::vector<void*> results, const Args&... args) {
    std::sort(results.begin(), results.end());
    results.erase(std::unique(results.begin(), results.end()), results.end());
    for (void* result : results) {
        if (result != nullptr && !aliases_any_arg(result, args...)) {
            free(result);
        }
    }
}

template<typename Return, typename... Args>
void compute_ref(const std::string& mlir_str, const std::string& func_name, Return* out_buffer, Args... args) {
    compute_ref_impl(mlir_str, func_name, static_cast<void*>(out_buffer), args...);
}

template<typename Base, typename... Args>
void compute_ref(const std::string& mlir_str, const std::string& func_name, ScalarBuffer<Base>& out_buffer, Args... args) {
    compute_ref_impl(mlir_str, func_name, static_cast<void*>(out_buffer.data.get()), args...);
}

template<typename Base, typename... Args>
void compute_ref(const std::string& mlir_str, const std::string& func_name, TensorBuffer<Base>& out_buffer, Args... args) {
    Base* result = nullptr;
    compute_ref_impl(mlir_str, func_name, static_cast<void*>(&result), args...);
    ASSERT_NE(result, nullptr) << "Lowered function returned a null pointer";
    std::copy(result, result + out_buffer.num_elements(), out_buffer.data.get());
    free_ref_results({result}, args...);
}

template<typename Base>
struct buffer_value;

template<typename Base>
struct buffer_value<ScalarBuffer<Base>> {
    using type = Base;
};

template<typename Base>
struct buffer_value<TensorBuffer<Base>> {
    using type = Base*;
};

template<typename Buffer>
using buffer_value_t = typename buffer_value<Buffer>::type;

template<typename Base>
void store_ref_result(ScalarBuffer<Base>& out_buffer, Base value, std::vector<void*>&) {
    *out_buffer.data = value;
}

template<typename Base>
void store_ref_result(TensorBuffer<Base>& out_buffer, Base* value, std::vector<void*>& to_free) {
    to_free.push_back(static_cast<void*>(value));
    ASSERT_NE(value, nullptr) << "Lowered function returned a null pointer";
    std::copy(value, value + out_buffer.num_elements(), out_buffer.data.get());
}

template<typename T1, typename T2, typename... Args>
void compute_ref(
    const std::string& mlir_str,
    const std::string& func_name,
    std::pair<ScalarBuffer<T1>, ScalarBuffer<T2>>& out_buffer,
    Args... args
) {
    std::pair<T1, T2> result{};
    compute_ref_impl(mlir_str, func_name, static_cast<void*>(&result), args...);
    *out_buffer.first.data = result.first;
    *out_buffer.second.data = result.second;
}

template<typename... Buffers, typename... Args>
void compute_ref(
    const std::string& mlir_str, const std::string& func_name, std::tuple<Buffers...>& out_buffer, Args... args
) {
    std::tuple<buffer_value_t<Buffers>...> result{};
    compute_ref_impl(mlir_str, func_name, static_cast<void*>(&result), args...);
    std::vector<void*> to_free;
    std::apply(
        [&out_buffer, &to_free](auto&... result_values) {
            std::apply(
                [&to_free, &result_values...](auto&... output_buffers) {
                    (store_ref_result(output_buffers, result_values, to_free), ...);
                },
                out_buffer
            );
        },
        result
    );
    free_ref_results(std::move(to_free), args...);
}

/* SDFG execution */

inline docc::target::TargetOptions resolve_target_options() {
    return {
        .target = "none",
        .category = "",
        .remote_tuning = false,
        .fuse_fma = std::nullopt,
        .reciprocal_math = std::nullopt
    };
}

template<typename Base, typename... Args>
void compute_res(const std::string& mlir_str, const std::string& func_name, ScalarBuffer<Base>& out_buffer, Args... args) {
    auto ctx = sdfg::plugins::Context::global_context();
    docc::mlir::MLIRProgram mlir_program(ctx, mlir_str);
    mlir_program.call<
        Base*,
        Args...>("__docc_" + func_name, resolve_target_options(), out_buffer.data.get(), std::forward<Args>(args)...);
}

template<typename Base, typename... Args>
void compute_res(const std::string& mlir_str, const std::string& func_name, TensorBuffer<Base>& out_buffer, Args... args) {
    auto ctx = sdfg::plugins::Context::global_context();
    docc::mlir::MLIRProgram mlir_program(ctx, mlir_str);
    mlir_program.call<
        Base*,
        Args...>("__docc_" + func_name, resolve_target_options(), out_buffer.data.get(), std::forward<Args>(args)...);
}

template<typename T1, typename T2, typename... Args>
void compute_res(
    const std::string& mlir_str,
    const std::string& func_name,
    std::pair<ScalarBuffer<T1>, ScalarBuffer<T2>>& out_buffer,
    Args... args
) {
    auto ctx = sdfg::plugins::Context::global_context();
    docc::mlir::MLIRProgram mlir_program(ctx, mlir_str);
    mlir_program.call<std::pair<T1*, T2*>, Args...>(
        "__docc_" + func_name,
        resolve_target_options(),
        {out_buffer.first.data.get(), out_buffer.second.data.get()},
        std::forward<Args>(args)...
    );
}

template<typename... Buffers, typename... Args>
void compute_res(
    const std::string& mlir_str, const std::string& func_name, std::tuple<Buffers...>& out_buffer, Args... args
) {
    using Result = std::tuple<buffer_value_t<Buffers>...>;
    Result result{};
    auto ctx = sdfg::plugins::Context::global_context();
    docc::mlir::MLIRProgram mlir_program(ctx, mlir_str);
    mlir_program
        .call<Result*, Args...>("__docc_" + func_name, resolve_target_options(), &result, std::forward<Args>(args)...);
    std::apply(
        [&out_buffer](auto&... result_values) {
            std::apply(
                [&result_values...](auto&... output_buffers) {
                    ((*(output_buffers.data) = result_values), ...);
                },
                out_buffer
            );
        },
        result
    );
}

/* Comparison functionality */

template<typename Base>
bool equal_shapes(TensorBuffer<Base> res, TensorBuffer<Base> ref) {
    size_t n = res.dims.size();
    if (n != ref.dims.size()) {
        return false;
    }
    for (size_t i = 0; i < n; i++) {
        if (res.dims[i] != ref.dims[i]) {
            return false;
        }
    }
    return true;
}

template<typename Base>
void compare(ScalarBuffer<Base> res, ScalarBuffer<Base> ref, double rtol, double atol);

template<typename Base>
void compare(TensorBuffer<Base> res, TensorBuffer<Base> ref, double rtol, double atol);

#define X(type)                                                                                     \
    template<>                                                                                      \
    inline void compare(ScalarBuffer<type> res, ScalarBuffer<type> ref, double rtol, double atol) { \
        EXPECT_EQ(*res.data, *ref.data);                                                            \
    }                                                                                               \
    template<>                                                                                      \
    inline void compare(TensorBuffer<type> res, TensorBuffer<type> ref, double rtol, double atol) { \
        ASSERT_TRUE(equal_shapes(res, ref));                                                        \
        size_t n = res.num_elements();                                                              \
        type* res_raw = reinterpret_cast<type*>(res.data.get());                                    \
        type* ref_raw = reinterpret_cast<type*>(ref.data.get());                                    \
        for (size_t i = 0, errors = 0; i < n; i++) {                                                \
            EXPECT_EQ(res_raw[i], ref_raw[i]);                                                      \
            if (res_raw[i] != ref_raw[i]) {                                                         \
                errors++;                                                                           \
            }                                                                                       \
            if (errors >= 10) {                                                                     \
                FAIL() << "Too many errors";                                                        \
            }                                                                                       \
        }                                                                                           \
    }
X(bool)
X(int8_t)
X(int16_t)
X(int32_t)
X(int64_t)
X(__int128)
X(uint8_t)
X(uint16_t)
X(uint32_t)
X(uint64_t)
X(unsigned __int128)
#undef X

#define X(type, cast_method)                                                                                           \
    template<>                                                                                                         \
    inline void compare(ScalarBuffer<type> res, ScalarBuffer<type> ref, double rtol, double atol) {                    \
        EXPECT_LE(std::abs(cast_method(*res.data - *ref.data)), atol + rtol * std::abs(cast_method(*ref.data)))        \
            << "Expected " << cast_method(*ref.data) << ", but got " << cast_method(*res.data);                        \
    }                                                                                                                  \
    template<>                                                                                                         \
    inline void compare(TensorBuffer<type> res, TensorBuffer<type> ref, double rtol, double atol) {                    \
        ASSERT_TRUE(equal_shapes(res, ref));                                                                           \
        size_t n = res.num_elements();                                                                                 \
        type* res_raw = reinterpret_cast<type*>(res.data.get());                                                       \
        type* ref_raw = reinterpret_cast<type*>(ref.data.get());                                                       \
        for (size_t i = 0, errors = 0; i < n; i++) {                                                                   \
            EXPECT_LE(std::abs(cast_method(res_raw[i] - ref_raw[i])), atol + rtol * std::abs(cast_method(ref_raw[i]))) \
                << "(" << i << ") Expected " << cast_method(ref_raw[i]) << ", but got " << cast_method(res_raw[i]);    \
            if (std::abs(cast_method(res_raw[i] - ref_raw[i])) > atol + rtol * std::abs(cast_method(ref_raw[i]))) {    \
                errors++;                                                                                              \
            }                                                                                                          \
            if (errors >= 10) {                                                                                        \
                FAIL() << "Too many errors";                                                                           \
            }                                                                                                          \
        }                                                                                                              \
    }
X(_Float16, static_cast<float>)
X(__bf16, static_cast<float>)
X(float, )
X(double, )
#if defined(__linux__) && defined(__x86_64__)
X(__float128, static_cast<double>)
#endif
#undef X

template<typename T1, typename T2>
void compare(std::pair<T1, T2> res, std::pair<T1, T2> ref, double rtol, double atol) {
    compare(res.first, ref.first, rtol, atol);
    compare(res.second, ref.second, rtol, atol);
}

template<typename... Ts, size_t... Is>
void compare_tuple_elements(
    const std::tuple<Ts...>& res, const std::tuple<Ts...>& ref, double rtol, double atol, std::index_sequence<Is...>
) {
    (compare(std::get<Is>(res), std::get<Is>(ref), rtol, atol), ...);
}

template<typename... Ts>
void compare(std::tuple<Ts...> res, std::tuple<Ts...> ref, double rtol, double atol) {
    compare_tuple_elements(res, ref, rtol, atol, std::index_sequence_for<Ts...>{});
}


/* Check functionality */

struct CheckOptions {
    double rtol = 1e-4;
    double atol = 1e-5;
    std::string target = "none";
    std::string category = "server";
    bool remote_tuning = false;
};

template<typename Base>
Base get_in_buffer(const ScalarBuffer<Base>& buf) {
    return *buf.data;
}

template<typename Base>
Base* get_in_buffer(const TensorBuffer<Base>& buf) {
    return buf.data.get();
}

template<typename Return, typename... Args>
void check(
    const std::string& mlir_str,
    const std::string& func_name,
    CheckOptions check_options,
    std::function<Return()> out_buffer_factory,
    Args... args
) {
    Return ref = out_buffer_factory();
    compute_ref(mlir_str, func_name, ref, get_in_buffer(args)...);

    Return res = out_buffer_factory();
    compute_res(mlir_str, func_name, res, get_in_buffer(args)...);

    compare(res, ref, check_options.rtol, check_options.atol);
}

template<typename Return, typename... Args>
void check_static(
    const std::string& mlir_str,
    const std::string& func_name,
    CheckOptions check_options,
    Return ref,
    std::function<Return()> out_buffer_factory,
    Args... args
) {
    Return res = out_buffer_factory();
    compute_res(mlir_str, func_name, res, get_in_buffer(args)...);

    compare(res, ref, check_options.rtol, check_options.atol);
}
