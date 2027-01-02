#include <gtest/gtest.h>

#include "docc/target/tenstorrent/math_node_implementation_override_pass.h"
#include "docc/target/tenstorrent/plugin.h"
#include "docc/target/tenstorrent/target.h"
#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/math/blas/gemm_node.h"
#include "sdfg/plugins/plugins.h"
#include "sdfg/plugins/targets.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"

using namespace sdfg;

namespace {

/// A row-major float GEMM of 4 x 8 by 8 x 6 with leading dim @p lda, @p beta and B transposed as @p trans_b, run on
/// the CPU.
math::blas::GEMMNode& add_gemm(
    builder::StructuredSDFGBuilder& builder,
    const symbolic::Expression& lda,
    const std::string& beta,
    math::blas::BLAS_Transpose trans_b = math::blas::BLAS_Transpose::No
) {
    types::Scalar element(types::PrimitiveType::Float);
    types::Pointer pointer(element);
    for (auto name : {"a", "b", "c"}) {
        builder.add_container(name, pointer, true);
    }
    auto& block = builder.add_block(builder.subject().root());
    auto m = symbolic::integer(4), n = symbolic::integer(6), k = symbolic::integer(8);
    auto& gemm = static_cast<math::blas::GEMMNode&>(builder.add_library_node<math::blas::GEMMNode>(
        block,
        DebugInfo(),
        math::blas::ImplementationType_BLAS,
        math::blas::BLAS_Precision::s,
        math::blas::BLAS_Layout::RowMajor,
        math::blas::BLAS_Transpose::No,
        trans_b,
        m,
        n,
        k,
        lda,
        n,
        n
    ));
    builder.add_computational_memlet(block, builder.add_access(block, "a"), gemm, "__A", {}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "b"), gemm, "__B", {}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "c"), gemm, "__C", {}, pointer);
    builder.add_computational_memlet(block, builder.add_constant(block, "1.0", element), gemm, "__alpha", {}, element);
    builder.add_computational_memlet(block, builder.add_constant(block, beta, element), gemm, "__beta", {}, element);
    return gemm;
}

/// Whether the device takes add_gemm's GEMM.
bool device_takes(const symbolic::Expression& lda, const std::string& beta) {
    builder::StructuredSDFGBuilder builder("tt_gemm", FunctionType_CPU);
    auto& gemm = add_gemm(builder, lda, beta);
    analysis::AnalysisManager analysis_manager(builder.subject());
    return tenstorrent::TTLibNodeMapper().try_map(builder, analysis_manager, gemm);
}

/// The implementations of the BLAS nodes left after the target's expand-time mapping of add_gemm's GEMM.
std::vector<std::string> after_expand_time_mapping(math::blas::BLAS_Transpose trans_b) {
    builder::StructuredSDFGBuilder builder("tt_gemm", FunctionType_CPU);
    add_gemm(builder, symbolic::integer(8), "0.0", trans_b);
    auto context = plugins::Context::global_context();
    docc::target::tenstorrent::register_plugin(context);
    docc::target::TargetOptions options{.target = "tenstorrent"};
    analysis::AnalysisManager analysis_manager(builder.subject());
    context.get_target_handler("tenstorrent")->apply_expand_time_mapping(builder, analysis_manager, options);

    std::vector<std::string> implementations;
    for (size_t i = 0; i < builder.subject().root().size(); ++i) {
        if (auto* block = dynamic_cast<structured_control_flow::Block*>(&builder.subject().root().at(i))) {
            for (auto* node : block->dataflow().library_nodes()) {
                if (!dynamic_cast<math::blas::BLASNode*>(node)) {
                    continue;
                }
                implementations.push_back(std::as_const(*node).implementation_type().value());
            }
        }
    }
    return implementations;
}

} // namespace

TEST(TTLibNodeMapperTest, MapsPackedGemmsThatOverwriteC) {
    EXPECT_TRUE(device_takes(symbolic::integer(8), "0.0"));
}

TEST(TTLibNodeMapperTest, MapsAccumulatingGemms) {
    // The kernel adds C unless beta is 0, as the GEMMs of accumulating MatMuls.
    EXPECT_TRUE(device_takes(symbolic::integer(8), "1.0"));
}

TEST(TTLibNodeMapperTest, MapsRowsOfLargerMatrices) {
    // Tilizing reads rows lda apart.
    EXPECT_TRUE(device_takes(symbolic::integer(16), "0.0"));
}

TEST(TTExpandTimeMappingTest, MapsTheGemmsTheDeviceTakes) {
    EXPECT_EQ(
        after_expand_time_mapping(math::blas::BLAS_Transpose::No),
        std::vector<std::string>{tenstorrent::ImplementationType_Tenstorrent_WithoutTransfers.value()}
    );
}

TEST(TTExpandTimeMappingTest, ExpandsTheOthersIntoLoops) {
    // The kernel reads B untransposed, and CPU BLAS cannot share a module with the device runtime.
    EXPECT_TRUE(after_expand_time_mapping(math::blas::BLAS_Transpose::Trans).empty());
}
