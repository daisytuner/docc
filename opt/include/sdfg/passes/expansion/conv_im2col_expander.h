#pragma once

#include "sdfg/data_flow/library_nodes/math/tensor/conv_node.h"
#include "sdfg/passes/expansion/lib_node_expander.h"
#include "sdfg/structured_control_flow/block.h"

namespace sdfg {
namespace math {
namespace tensor {

/**
 * @brief Expands a ConvNode on the CPU via im2col into sequential maps and a GEMM.
 */
class ConvIm2ColExpander : public passes::CodeLibNodeExpander<math::tensor::ConvNode> {
public:
    ConvIm2ColExpander() : passes::CodeLibNodeExpander<math::tensor::ConvNode>(math::tensor::LibraryNodeType_Conv) {
    }

    virtual passes::LibNodeExpander::ExpandOutcome handle_expand(
        passes::LibNodeExpander::ExpandContext& context,
        structured_control_flow::Block& block,
        math::tensor::ConvNode& node
    ) const override;

    static passes::LibNodeExpander::ExpandOutcome handle_expand_im2col(
        passes::LibNodeExpander::ExpandContext& context,
        structured_control_flow::Block& block,
        math::tensor::ConvNode& node
    );
};
} // namespace tensor
} // namespace math
} // namespace sdfg
