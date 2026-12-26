#include "test_context.h"

#include <cstdlib>
#include <gtest/gtest.h>
#include <memory>

#include "sdfg/analysis/loop_analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/parallelization/parallelization.h"
#include "sdfg/passes/pipeline.h"
#include "sdfg/passes/rpc/daisytuner_rpc_context.h"
#include "sdfg/passes/rpc/rpc_scheduling_pass.h"
#include "sdfg/reordering/reordering.h"
#include "sdfg/scheduling/sdfg/a_priori_loop_nest_normalization.h"
#include "sdfg/structured_sdfg.h"

#include "fixtures/polybench.h"

using namespace sdfg;

// Runs the RPC scheduling pass on a polybench SDFG after normalizing loops
// (data parallelism + loop normalization), matching the real compiler pipeline.
// RpcOptimizationPass sends the whole SDFG to the transfer server in one request,
// exercising the multi-nest handling path.
static bool run_rpc_scheduling(std::unique_ptr<StructuredSDFG> init_sdfg) {
    // Neighbor-distance tolerance for these tests; an explicitly set env var takes precedence.
    setenv("DOCC_RPC_DISTANCE_THRESHOLD", "0.6", /*overwrite=*/0);

    builder::StructuredSDFGBuilder builder(init_sdfg);
    analysis::AnalysisManager analysis_manager(builder.subject());

    passes::Pipeline data_parallelism = parallelization::data_parallelism();
    data_parallelism.run(builder, analysis_manager);

    scheduling::sdfg::APrioriLoopNestNormalization sdfg_scheduler;
    sdfg_scheduler.schedule(builder, analysis_manager);

    analysis_manager.invalidate_all();

    auto rpc_context = passes::rpc::DaisytunerRpcContext::from_docc_config();
    passes::scheduler::RpcOptimizationPass
        rpc_optimization_pass(test_context(), rpc_context, docc::target::TargetOptions{"sequential", "server", false});
    return rpc_optimization_pass.run(builder, analysis_manager);
}

// Tests with multiple loop nests where the scheduler must descend (CHILDREN)
// into children because the outermost loop can't be directly transformed.

TEST(PolybenchRPCSchedulerTest, Correlation) {
    EXPECT_NO_THROW(run_rpc_scheduling(correlation()));
}

TEST(PolybenchRPCSchedulerTest, Covariance) {
    EXPECT_TRUE(run_rpc_scheduling(covariance()));
}

TEST(PolybenchRPCSchedulerTest, Gemm) {
    EXPECT_TRUE(run_rpc_scheduling(gemm()));
}

TEST(PolybenchRPCSchedulerTest, Gemver) {
    EXPECT_TRUE(run_rpc_scheduling(gemver()));
}

TEST(PolybenchRPCSchedulerTest, Gesummv) {
    EXPECT_TRUE(run_rpc_scheduling(gesummv()));
}


TEST(PolybenchRPCSchedulerTest, Syr2k) {
    EXPECT_TRUE(run_rpc_scheduling(syr2k()));
}

TEST(PolybenchRPCSchedulerTest, Syrk) {
    EXPECT_TRUE(run_rpc_scheduling(syrk()));
}

TEST(PolybenchRPCSchedulerTest, Atax) {
    EXPECT_TRUE(run_rpc_scheduling(atax()));
}

TEST(PolybenchRPCSchedulerTest, Bicg) {
    EXPECT_TRUE(run_rpc_scheduling(bicg()));
}

TEST(PolybenchRPCSchedulerTest, Mvt) {
    EXPECT_NO_THROW(run_rpc_scheduling(mvt()));
}

TEST(PolybenchRPCSchedulerTest, Cholesky) {
    EXPECT_TRUE(run_rpc_scheduling(cholesky()));
}

TEST(PolybenchRPCSchedulerTest, Trmm) {
    EXPECT_TRUE(run_rpc_scheduling(trmm()));
}

TEST(PolybenchRPCSchedulerTest, Doitgen) {
    EXPECT_NO_THROW(run_rpc_scheduling(doitgen()));
}

TEST(PolybenchRPCSchedulerTest, Jacobi2d) {
    EXPECT_NO_THROW(run_rpc_scheduling(jacobi_2d()));
}

TEST(PolybenchRPCSchedulerTest, Fdtd2d) {
    EXPECT_NO_THROW(run_rpc_scheduling(fdtd_2d()));
}
