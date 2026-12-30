#include "docc/target/tenstorrent/ttnn/dispatcher.h"

#include <stdexcept>

namespace docc::target::tenstorrent::ttnn {

using namespace sdfg;

bool is_supported_type(types::PrimitiveType type) {
    return type == types::PrimitiveType::Float || type == types::PrimitiveType::BFloat;
}

namespace {

constexpr const char* RUNTIME_MARKER = "docc_tenstorrent_ttnn_runtime";

constexpr const char* RUNTIME = R"(#include <ttnn/device.hpp>
#include <ttnn/types.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/binary/binary_composite.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/softmax/softmax.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <daisy_rtl/global_tenstorrent_init.h>

#include <cstdint>
#include <cstring>
#include <span>
#include <algorithm>
#include <optional>
#include <type_traits>
#include <vector>

namespace {
namespace __docc_tt {

// The device shared with the Metalium kernels of the process, as the TT-NN default device
::ttnn::MeshDevice* device() {
    auto* device = ::daisy::tenstorrent::daisy_get_tt_device(0);
    if (::ttnn::GetDefaultDevice() != device) {
        ::ttnn::SetDefaultDevice(device);
    }
    return device;
}

template <typename T>
constexpr ::ttnn::DataType dtype() {
    if constexpr (std::is_same_v<T, ::bfloat16>) {
        return ::ttnn::DataType::BFLOAT16;
    } else {
        return ::ttnn::DataType::FLOAT32;
    }
}

template <typename T>
tt::tt_metal::TensorSpec tiled_spec(const tt::tt_metal::Shape& shape) {
    return tt::tt_metal::TensorSpec(
        shape,
        tt::tt_metal::TensorLayout(dtype<T>(), tt::tt_metal::PageConfig(::ttnn::TILE_LAYOUT), ::ttnn::DRAM_MEMORY_CONFIG)
    );
}

template <typename T>
::ttnn::Tensor upload(const void* data, const tt::tt_metal::Shape& shape) {
    std::size_t elements = 1;
    for (auto dim : shape) {
        elements *= dim;
    }
    return ::ttnn::Tensor::from_span(std::span<const T>(static_cast<const T*>(data), elements), tiled_spec<T>(shape), device());
}

template <typename T>
void download(const ::ttnn::Tensor& tensor, void* data) {
    auto host = tensor.to_vector<T>();
    std::memcpy(data, host.data(), host.size() * sizeof(T));
}

} // namespace __docc_tt
} // namespace
)";

} // namespace

void TTNNDispatcher::require_runtime(codegen::CodegenOutput& out) {
    auto& factory = out.library_snippet_factory;
    if (factory.find(RUNTIME_MARKER) != factory.snippets().end()) {
        return;
    }
    factory.require(RUNTIME_MARKER, "", false);
    out.globals_stream << RUNTIME << std::endl;
}

std::string TTNNDispatcher::device_handle(const codegen::DispatchInput& input) const {
    return language_extension_.access_node(static_cast<const data_flow::AccessNode&>(input.edge.src()));
}

std::string TTNNDispatcher::host_type(types::PrimitiveType type) {
    switch (type) {
        case types::PrimitiveType::Float:
            return "float";
        case types::PrimitiveType::BFloat:
            return "::bfloat16";
        default:
            throw std::runtime_error(
                std::string("TT-NN tensors cannot hold ") + types::primitive_type_to_string(type) + " elements"
            );
    }
}

void TTNNDispatcher::upload(
    codegen::CodegenOutput& out,
    const std::string& name,
    const std::string& ptr,
    const sdfg::symbolic::MultiExpression& shape,
    types::PrimitiveType type
) const {
    out.stream << "auto " << name << " = __docc_tt::upload<" << host_type(type) << ">(" << ptr
               << ", tt::tt_metal::Shape{";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            out.stream << ", ";
        }
        out.stream << "static_cast<uint32_t>(" << language_extension_.expression(shape.at(i)) << ")";
    }
    out.stream << "});" << std::endl;
}

void TTNNDispatcher::download(
    codegen::CodegenOutput& out, const std::string& tensor, const std::string& ptr, types::PrimitiveType type
) const {
    out.stream << "__docc_tt::download<" << host_type(type) << ">(" << tensor << ", " << ptr << ");" << std::endl;
}

} // namespace docc::target::tenstorrent::ttnn
