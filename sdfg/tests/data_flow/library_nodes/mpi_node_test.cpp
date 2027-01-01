#include "sdfg/data_flow/library_nodes/mpi_node.h"

#include <gtest/gtest.h>

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/passes/dataflow/dead_data_elimination.h"
#include "sdfg/passes/structured_control_flow/block_fusion.h"
#include "sdfg/types/function.h"
#include "sdfg/types/pointer.h"
#include "sdfg/visitor/for_each.h"

using namespace sdfg;

namespace {

class MPINodeTest : public testing::Test {
protected:
    builder::StructuredSDFGBuilder builder{"caller", FunctionType_CPU};
    types::Scalar integer{types::PrimitiveType::Int32};

    void SetUp() override {
        types::Function barrier(integer);
        barrier.add_param(integer);
        builder.add_external("MPI_Barrier", barrier, LinkageType_External);
        builder.add_container("comm", integer, true, false);
        builder.add_container("rc", integer);
    }

    void add_barrier(structured_control_flow::Sequence& sequence) {
        auto& block = builder.add_block(sequence);
        auto& comm = builder.add_access(block, "comm");
        auto& rc = builder.add_access(block, "rc");
        auto& node = builder.add_library_node<data_flow::MPINode>(
            block, {}, "MPI_Barrier", std::vector<std::string>{"result"}, std::vector<std::string>{"communicator"}
        );
        builder.add_computational_memlet(block, comm, node, "communicator", {}, integer);
        builder.add_computational_memlet(block, node, "result", rc, {}, integer);
    }
};

TEST_F(MPINodeTest, RoundTripPreservesCallAndEffects) {
    add_barrier(builder.subject().root());
    auto copy = builder.subject().clone();
    copy->validate();
    ASSERT_TRUE(data_flow::contains_blocking_mpi(*copy));
    size_t count = 0;
    visitor::for_each_block(copy->root(), [&](structured_control_flow::Block& block) {
        for (auto* node : block.dataflow().library_nodes()) {
            auto* mpi = dynamic_cast<data_flow::MPINode*>(node);
            ASSERT_NE(mpi, nullptr);
            EXPECT_TRUE(mpi->side_effect());
            EXPECT_EQ(mpi->callee_name(), "MPI_Barrier");
            EXPECT_EQ(mpi->inputs(), std::vector<std::string>{"communicator"});
            EXPECT_EQ(mpi->outputs(), std::vector<std::string>{"result"});
            ++count;
        }
    });
    EXPECT_EQ(count, 1u);
}

TEST(MPIBarrierDetectionTest, PointerCalleeNeedsNoExternalDeclaration) {
    builder::StructuredSDFGBuilder builder("caller", FunctionType_CPU);
    types::Scalar integer(types::PrimitiveType::Int32);
    builder.add_container("MPI_Barrier", types::Pointer(), true, false);
    builder.add_container("comm", integer, true, false);
    builder.add_container("rc", integer);
    auto& block = builder.add_block(builder.subject().root());
    auto& comm = builder.add_access(block, "comm");
    auto& rc = builder.add_access(block, "rc");
    auto& node = builder.add_library_node<
        data_flow::MPINode>(block, {}, "MPI_Barrier", std::vector<std::string>{"out"}, std::vector<std::string>{"in"});
    builder.add_computational_memlet(block, comm, node, "in", {}, integer);
    builder.add_computational_memlet(block, node, "out", rc, {}, integer);
    builder.subject().validate();
    ASSERT_TRUE(builder.subject().externals().empty());
    EXPECT_TRUE(data_flow::contains_blocking_mpi(builder.subject()));
    EXPECT_TRUE(data_flow::contains_blocking_mpi(*builder.subject().clone()));
}

TEST_F(MPINodeTest, UnusedDeclarationAllowsDeadDataElimination) {
    EXPECT_FALSE(data_flow::contains_blocking_mpi(builder.subject()));
    analysis::AnalysisManager analyses(builder.subject());
    passes::DeadDataElimination pass;
    EXPECT_TRUE(pass.run(builder, analyses));
    EXPECT_FALSE(builder.subject().exists("rc"));
}

TEST_F(MPINodeTest, NestedBarrierBlocksDeadDataElimination) {
    auto& loop = builder.add_while(builder.subject().root());
    add_barrier(loop.root());
    builder.add_container("unused", integer);
    ASSERT_TRUE(data_flow::contains_blocking_mpi(builder.subject()));
    analysis::AnalysisManager analyses(builder.subject());
    passes::DeadDataElimination pass;
    EXPECT_FALSE(pass.run(builder, analyses));
    EXPECT_TRUE(builder.subject().exists("unused"));
    EXPECT_TRUE(data_flow::contains_blocking_mpi(builder.subject()));
}

TEST_F(MPINodeTest, InvokeClonePreservesSingleUnwindOutput) {
    auto& block = builder.add_block(builder.subject().root());
    auto& node = builder.add_library_node<data_flow::MPIInvokeNode>(
        block, {}, "MPI_Barrier", std::vector<std::string>{"rc"}, std::vector<std::string>{"comm"}
    );
    auto copy = node.clone(123, node.vertex(), block.dataflow());
    auto* invoke = dynamic_cast<data_flow::MPIInvokeNode*>(copy.get());
    ASSERT_NE(invoke, nullptr);
    EXPECT_EQ(invoke->outputs(), (std::vector<std::string>{"rc", "_unwind"}));
    EXPECT_EQ(invoke->callee_name(), "MPI_Barrier");
    EXPECT_TRUE(invoke->side_effect());
}

TEST_F(MPINodeTest, RejectsRequestBasedOperations) {
    auto& block = builder.add_block(builder.subject().root());
    for (auto name : {"MPI_Isend", "MPI_Irecv", "MPI_Wait", "PMPI_Iallreduce"}) {
        EXPECT_THROW(data_flow::MPINode(1, {}, graph::Vertex{}, block.dataflow(), name, {}, {}), InvalidSDFGException);
    }
}

TEST_F(MPINodeTest, FusionStopsAtBarrierButRunsOnBothSides) {
    auto& root = builder.subject().root();
    auto add_compute = [&](std::string name) {
        builder.add_container(name, integer);
        auto& block = builder.add_block(root);
        auto& src = builder.add_constant(block, "1", integer);
        auto& dst = builder.add_access(block, name);
        auto& task = builder.add_tasklet(block, data_flow::TaskletCode::assign, "out", {"in"});
        builder.add_computational_memlet(block, src, task, "in", {});
        builder.add_computational_memlet(block, task, "out", dst, {});
    };
    add_compute("a");
    add_compute("b");
    add_barrier(root);
    add_compute("c");
    add_compute("d");
    analysis::AnalysisManager analyses(builder.subject());
    passes::BlockFusionPass fusion;
    EXPECT_TRUE(fusion.run(builder, analyses));
    ASSERT_EQ(root.size(), 3u);
    EXPECT_FALSE(data_flow::contains_blocking_mpi(root.at(0)));
    EXPECT_TRUE(data_flow::contains_blocking_mpi(root.at(1)));
    EXPECT_FALSE(data_flow::contains_blocking_mpi(root.at(2)));
    EXPECT_FALSE(fusion.run(builder, analyses));
}

TEST_F(MPINodeTest, BufferEffectsDoNotAssumeFullOverwrite) {
    auto& block = builder.add_block(builder.subject().root());
    auto check = [&](std::string name, int index, bool reads, bool writes) {
        SCOPED_TRACE(name + " argument " + std::to_string(index));
        data_flow::MPINode node(1, {}, graph::Vertex{}, block.dataflow(), name, {"rc"}, std::vector<std::string>(12));
        auto access = node.pointer_access_type(index);
        ASSERT_NE(access, nullptr);
        EXPECT_EQ(access->may_contain_reads(), reads);
        EXPECT_EQ(access->may_contain_writes(), writes);
        EXPECT_TRUE(access->no_capture());
        if (writes) {
            EXPECT_EQ(access->access_write_pattern(), nullptr);
        }
    };
    check("MPI_Send", 0, true, false);
    check("PMPI_Recv_c", 0, false, true);
    check("MPI_Recv", 6, false, true);
    check("MPI_Sendrecv", 0, true, false);
    check("MPI_Sendrecv", 5, false, true);
    check("MPI_Sendrecv", 11, false, true);
    check("MPI_Sendrecv_replace", 0, true, true);
    check("MPI_Bcast", 0, true, true);
    check("MPI_Allreduce", 1, true, true);
    check("MPI_Alltoallv", 4, true, true);
    check("MPI_Scatterv", 4, false, true);
}

} // namespace
