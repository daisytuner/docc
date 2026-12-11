#pragma once

#include <sdfg/plugins/plugins.h>
#include "sdfg/fp_math/library_nodes/ozaki_matmul_node.h"
#include "sdfg/fp_math/transformations/fuse_fma.h"
#include "sdfg/fp_math/transformations/ozaki_contraction.h"
#include "sdfg/fp_math/transformations/quantize_contraction.h"
#include "sdfg/fp_math/transformations/unfuse_fma.h"
#include "sdfg/serializer/json_serializer.h"

namespace sdfg {
namespace fp_math {

inline void register_fp_math_plugin(plugins::Context& context) {
    auto& registry = context.transformation_registry();
    registry.add<FuseFMA>("FuseFMA");
    registry.add<UnfuseFMA>("UnfuseFMA");
    registry.add<QuantizeContraction>("QuantizeContraction");
    registry.add<OzakiContraction>("OzakiContraction");
    context.library_node_serializer_registry.register_library_node_serializer(LibraryNodeType_OzakiMatMul.value(), []() {
        return std::make_unique<OzakiMatMulNodeSerializer>();
    });
    context.library_node_serializer_registry.register_library_node_serializer(LibraryNodeType_OzakiSlice.value(), []() {
        return std::make_unique<OzakiSliceNodeSerializer>();
    });
}

} // namespace fp_math
} // namespace sdfg
