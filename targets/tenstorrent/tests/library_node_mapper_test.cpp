#include <gtest/gtest.h>

#include "docc/target/tenstorrent/math_node_implementation_override_pass.h"
#include "docc/target/tenstorrent/plugin.h"
#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/math/blas/gemm_node.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"

using namespace sdfg;

namespace {

/// Whether the device takes a row-major float GEMM of 4 x 8 by 8 x 6 with leading dim @p lda and @p beta.
bool device_takes(const symbolic::Expression& lda, const std::string& beta) {
    builder::StructuredSDFGBuilder builder("tt_gemm", FunctionType_CPU);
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
        math::blas::BLAS_Transpose::No,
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

    analysis::AnalysisManager analysis_manager(builder.subject());
    return tenstorrent::TTLibNodeMapper().try_map(builder, analysis_manager, gemm);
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
