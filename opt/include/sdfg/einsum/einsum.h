#pragma once

#include "sdfg/einsum/einsum_node.h"
#include "sdfg/einsum/passes/einsum_passes.h"
#include "sdfg/plugins/plugins.h"
#include "sdfg/serializer/json_serializer.h"

namespace sdfg {
namespace einsum {

inline void register_einsum_plugin(plugins::Context& context) {
    context.get_library_node_serializer_registry()
        .register_library_node_serializer(LibraryNodeType_Einsum.value(), []() {
            return std::make_unique<EinsumSerializer>();
        });
}

/// @deprecated Use the variant with explicit context.
inline void register_einsum_plugin() {
    auto context = plugins::Context::global_context();
    register_einsum_plugin(context);
}

} // namespace einsum
} // namespace sdfg
