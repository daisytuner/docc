#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/math/blas/gemm_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/copy_node.h>
#include <sdfg/data_flow/library_nodes/stdlib/free.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/loops/transformations/loop_tiling.h>
#include <sdfg/passes/expansion/library_node_expansion_pass.h>
#include <sdfg/passes/structured_control_flow/block_fusion.h>
#include <sdfg/passes/structured_control_flow/sequence_fusion.h>
#include <sdfg/reordering/passes/loop_fusion/loop_fusion_pass.h>
#include <sdfg/scheduling/loops/loop_scheduling_pass.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <sdfg/tiles/transformations/local_storage.h>
#include <sdfg/tiles/transformations/software_pipelining.h>
#include <sdfg/visitor/for_each.h>

#include "testing.h"

using namespace sdfg;
using namespace docc::target::axelera::test;
namespace axelera = docc::target::axelera;

namespace {

/// out = in^T for a float matrix `in` of @p rows x @p columns, as a step of its own.
std::unique_ptr<StructuredSDFG> transpose_step(int64_t rows, int64_t columns) {
    builder::StructuredSDFGBuilder builder("transpose", FunctionType_CPU);
    types::Scalar f32(types::PrimitiveType::Float);
    types::Pointer ptr(f32);
    builder.add_container("in", ptr, true);
    builder.add_container("out", ptr, true);
    auto& root = builder.subject().root();
    auto& block = builder.add_block(root);
    // The copy runs along out[c][r] = in[r][c].
    math::tensor::TensorLayout
        x({sdfg::symbolic::integer(columns), sdfg::symbolic::integer(rows)}, {sdfg::symbolic::one(), sdfg::symbolic::integer(columns)});
    math::tensor::TensorLayout y({sdfg::symbolic::integer(columns), sdfg::symbolic::integer(rows)});
    auto& copy = builder.add_library_node<math::tensor::TensorCopyNode>(block, DebugInfo(), x, y);
    builder.add_computational_memlet(block, builder.add_access(block, "in"), copy, "X", {}, types::Tensor(f32, x));
    builder.add_computational_memlet(block, builder.add_access(block, "out"), copy, "Y", {}, types::Tensor(f32, y));
    builder.add_return(root, "");
    auto sdfg = builder.move();
    map_library_nodes(*sdfg);
    return sdfg;
}

} // namespace

TEST(AxeleraTransposeTest, SplitsTransposesIntoCallsThatFitL1) {
    // 65 PWORD columns of 128 rows: a call stages at most 64 blocks of 64 x 64 floats in each of source and target.
    auto sdfg = transpose_step(128, 4160);
    auto code = axscript_of(*sdfg);
    for (auto expected : {
             "atomic.vector_transpose(in[A.Ramp(0, 1, 128), A.Ramp(0, 1, 32)], dim0=0, dim1=1, "
             "output=out[A.Ramp(0, 1, 2048), A.Ramp(0, 1, 2)])\n",
             "atomic.vector_transpose(in[A.Ramp(0, 1, 128), A.Ramp(64, 1, 1)], dim0=0, dim1=1, "
             "output=out[A.Ramp(4096, 1, 64), A.Ramp(0, 1, 2)])\n",
         }) {
        EXPECT_NE(code.find(expected), std::string::npos) << expected << code;
    }
}
