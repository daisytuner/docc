#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include "sdfg/structured_sdfg.h"

namespace docc {
namespace mlir {

class ExecutionEngine {
private:
    std::filesystem::path lib_path_;
    const sdfg::StructuredSDFG& sdfg_;

    void* library_;

    void* get_library_symbol(const std::string& symbol_name);

    template<typename T>
    using ensure_pointer_t = std::conditional_t<std::is_pointer_v<T>, T, T*>;

    template<typename Tuple, std::size_t... Indices, typename... Args>
    void call_tuple(const std::string& func_name, Tuple out_buffer, std::index_sequence<Indices...>, Args... args) {
        void* symbol = get_library_symbol(func_name);
        auto func = reinterpret_cast<
            void (*)(Args..., ensure_pointer_t<std::tuple_element_t<Indices, std::remove_pointer_t<Tuple>>>...)>(symbol);
        func(std::forward<Args>(args)..., &std::get<Indices>(*out_buffer)...);
    }

public:
    ExecutionEngine(const std::filesystem::path& lib_path, const sdfg::StructuredSDFG& sdfg);
    ExecutionEngine(const std::string& lib_path, const sdfg::StructuredSDFG& sdfg);

    ~ExecutionEngine();

    template<typename Return, typename... Args>
    void call(const std::string& func_name, Return out_buffer, Args... args) {
        void* symbol = get_library_symbol(func_name);
        auto func = reinterpret_cast<void (*)(Args..., ensure_pointer_t<Return>)>(symbol);
        func(std::forward<Args>(args)..., out_buffer);
    }

    template<typename Return1, typename Return2, typename... Args>
    void call(const std::string& func_name, std::pair<Return1, Return2> out_buffer, Args... args) {
        void* symbol = get_library_symbol(func_name);
        auto func = reinterpret_cast<void (*)(Args..., ensure_pointer_t<Return1>, ensure_pointer_t<Return2>)>(symbol);
        func(std::forward<Args>(args)..., out_buffer.first, out_buffer.second);
    }

    template<typename... Returns, typename... Args>
    void call(const std::string& func_name, std::tuple<Returns...>* out_buffer, Args... args) {
        call_tuple(func_name, out_buffer, std::index_sequence_for<Returns...>{}, std::forward<Args>(args)...);
    }
};

} // namespace mlir
} // namespace docc
