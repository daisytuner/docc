#include "sdfg/passes/expansion/conv_im2col_expander.h"
#include "sdfg/analysis/type_analysis.h"

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/passes/expansion/library_node_expansion_pass.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/tensor.h"

using namespace sdfg;

namespace {

/// A 2D convolution (1x1x4x4 input, 3x3 kernel, group 1) whose X, W and Y containers are opaque pointers, as
/// lifted from LLVM IR; the memlets carry the float tensor types.
math::tensor::ConvNode& add_opaque_conv(builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& block) {
    types::Scalar desc(types::PrimitiveType::Float);
    for (auto name : {"input", "weights", "output"}) {
        builder.add_container(name, types::Pointer(), true);
    }
    std::vector<symbolic::Expression> shape = {
        symbolic::integer(1), symbolic::integer(1), symbolic::integer(4), symbolic::integer(4)
    };
    auto& conv = static_cast<math::tensor::ConvNode&>(builder.add_library_node<math::tensor::ConvNode>(
        block,
        DebugInfo(),
        shape,
        std::vector<symbolic::Expression>{symbolic::integer(3), symbolic::integer(3)},
        std::vector<symbolic::Expression>{symbolic::integer(1), symbolic::integer(1)},
        std::vector<symbolic::Expression>{symbolic::zero(), symbolic::zero(), symbolic::zero(), symbolic::zero()},
        std::vector<symbolic::Expression>{symbolic::integer(1), symbolic::integer(1)},
        symbolic::one(),
        symbolic::one()
    ));
    types::Tensor input(desc, shape);
    types::Tensor
        weights(desc, {symbolic::integer(1), symbolic::integer(1), symbolic::integer(3), symbolic::integer(3)});
    types::Tensor output(desc, {symbolic::integer(1), symbolic::integer(1), symbolic::integer(2), symbolic::integer(2)});
    builder.add_computational_memlet(block, builder.add_access(block, "input"), conv, "X", {}, input);
    builder.add_computational_memlet(block, builder.add_access(block, "weights"), conv, "W", {}, weights);
    builder.add_computational_memlet(block, builder.add_access(block, "output"), conv, "Y", {}, output);
    return conv;
}

/// Expects every container whose name starts with @p prefix to be a pointer to floats; returns how many exist.
size_t expect_float_pointers(StructuredSDFG& sdfg, const std::string& prefix) {
    analysis::AnalysisManager analysis_manager(sdfg);
    auto& type_analysis = analysis_manager.get<analysis::TypeAnalysis>();
    size_t found = 0;
    for (auto& container : sdfg.containers()) {
        if (!container.starts_with(prefix)) {
            continue;
        }
        found++;
        auto* pointer = dynamic_cast<const types::Pointer*>(&type_analysis.declaration(container));
        EXPECT_TRUE(
            pointer != nullptr && pointer->has_pointee_type() &&
            pointer->pointee_type() == types::Scalar(types::PrimitiveType::Float)
        ) << container
          << ": " << type_analysis.declaration(container).print();
    }
    return found;
}

} // namespace

// The references into W and Y take the conv's element type from its memlets, not from the opaque declarations.
TEST(ConvIm2ColExpanderTest, OpaqueContainersGetTypedReferences) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& block = builder.add_block(sdfg.root());
    auto& conv = add_opaque_conv(builder, block);
    ASSERT_NO_THROW(sdfg.validate());

    math::tensor::ConvIm2ColExpander expander;
    analysis::AnalysisManager analysis_manager(builder.subject());
    ASSERT_TRUE(passes::expansion::expand_single_node(builder, analysis_manager, block, conv, expander).expanded);
    EXPECT_NO_THROW(sdfg.validate());
    EXPECT_EQ(expect_float_pointers(sdfg, "_ref_W"), 1u);
    EXPECT_EQ(expect_float_pointers(sdfg, "_ref_Y"), 1u);
}
