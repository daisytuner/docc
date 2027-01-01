#include "sdfg/parallelization/transformations/loop_parallelization.h"

#include <gtest/gtest.h>

#include "sdfg/builder/structured_sdfg_builder.h"

using namespace sdfg;

// for i in [1, N): A[i] = A[i - offset] + 1
static structured_control_flow::For& build_loop(builder::StructuredSDFGBuilder& builder, int64_t offset) {
    types::Scalar idx(types::PrimitiveType::Int64);
    builder.add_container("N", idx, true);
    builder.add_container("i", idx);
    types::Scalar elem(types::PrimitiveType::Double);
    types::Pointer desc(elem);
    builder.add_container("A", desc, true);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::symbol("N")),
        symbolic::one(),
        symbolic::add(i, symbolic::one())
    );
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "A");
    auto& a_out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, a_in, tasklet, "_in1", {symbolic::sub(i, symbolic::integer(offset))}, desc);
    builder.add_computational_memlet(block, builder.add_constant(block, "1.0", elem), tasklet, "_in2", {});
    builder.add_computational_memlet(block, tasklet, "_out", a_out, {i}, desc);
    return loop;
}

TEST(LoopParallelizationTest, IndependentIterations) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& loop = build_loop(builder, 0);
    analysis::AnalysisManager analysis_manager(builder.subject());

    transformations::LoopParallelization transformation(loop);
    ASSERT_TRUE(transformation.can_be_applied(builder, analysis_manager));
    transformation.apply(builder, analysis_manager);

    auto* map = dynamic_cast<structured_control_flow::Map*>(&builder.subject().root().at(0));
    ASSERT_NE(map, nullptr);
    EXPECT_EQ(transformation.map(), map);
    EXPECT_EQ(map->indvar()->get_name(), "i");
}

TEST(LoopParallelizationTest, CarriedDependence) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& loop = build_loop(builder, 1);
    analysis::AnalysisManager analysis_manager(builder.subject());

    transformations::LoopParallelization transformation(loop);
    EXPECT_FALSE(transformation.can_be_applied(builder, analysis_manager));
}

/**
 * Every iteration of i reads its element of B before updating it, which the iteration of i in the previous step of
 * t wrote: B is used only within i's body, but a private copy per iteration would lose those values.
 *
 *   for t in [0, T): for i in [0, N): A[i] = B[i]; B[i] = A[i] + 1
 */
TEST(LoopParallelizationTest, LocalReadBeforeWrittenStaysSequential) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    types::Scalar idx(types::PrimitiveType::Int64);
    builder.add_container("N", idx, true);
    builder.add_container("T", idx, true);
    builder.add_container("t", idx);
    builder.add_container("i", idx);
    types::Scalar elem(types::PrimitiveType::Double);
    types::Pointer desc(elem);
    builder.add_container("A", desc, true);
    types::Array buffer(elem, symbolic::integer(64));
    builder.add_container("B", buffer);

    auto t = symbolic::symbol("t");
    auto i = symbolic::symbol("i");
    auto& time = builder.add_for(
        builder.subject().root(),
        t,
        symbolic::Lt(t, symbolic::symbol("T")),
        symbolic::zero(),
        symbolic::add(t, symbolic::one())
    );
    auto& loop = builder.add_for(
        time.root(), i, symbolic::Lt(i, symbolic::integer(64)), symbolic::zero(), symbolic::add(i, symbolic::one())
    );
    {
        auto& block = builder.add_block(loop.root());
        auto& b_in = builder.add_access(block, "B");
        auto& a_out = builder.add_access(block, "A");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, b_in, tasklet, "_in", {i}, buffer);
        builder.add_computational_memlet(block, tasklet, "_out", a_out, {i}, desc);
    }
    {
        auto& block = builder.add_block(loop.root());
        auto& a_in = builder.add_access(block, "A");
        auto& b_out = builder.add_access(block, "B");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block, a_in, tasklet, "_in1", {i}, desc);
        builder.add_computational_memlet(block, builder.add_constant(block, "1.0", elem), tasklet, "_in2", {});
        builder.add_computational_memlet(block, tasklet, "_out", b_out, {i}, buffer);
    }
    analysis::AnalysisManager analysis_manager(builder.subject());

    transformations::LoopParallelization transformation(loop);
    EXPECT_FALSE(transformation.can_be_applied(builder, analysis_manager));
}

namespace {

/**
 * for i in [0, 64): p = &A[i]; B[i] = p[0], through the loop-local pointer p; unless @p assign_first, the read comes
 * first and takes the previous iteration's address.
 */
structured_control_flow::For& build_pointer_loop(builder::StructuredSDFGBuilder& builder, bool assign_first) {
    types::Scalar idx(types::PrimitiveType::Int64);
    builder.add_container("i", idx);
    types::Scalar elem(types::PrimitiveType::Double);
    types::Pointer desc(elem);
    builder.add_container("A", desc, true);
    builder.add_container("B", desc, true);
    builder.add_container("p", desc);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(64)),
        symbolic::zero(),
        symbolic::add(i, symbolic::one())
    );
    auto assign = [&] {
        auto& block = builder.add_block(loop.root());
        builder.add_reference_memlet(block, builder.add_access(block, "A"), builder.add_access(block, "p"), {i}, desc);
    };
    auto read = [&] {
        auto& block = builder.add_block(loop.root());
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder
            .add_computational_memlet(block, builder.add_access(block, "p"), tasklet, "_in", {symbolic::zero()}, desc);
        builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, "B"), {i}, desc);
    };
    if (assign_first) {
        assign();
        read();
    } else {
        read();
        assign();
    }
    return loop;
}

} // namespace

/// A private pointer holds only the address: what it points to stays shared, however early the reads through it.
TEST(LoopParallelizationTest, LocalPointerAssignedEveryIterationParallelizes) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& loop = build_pointer_loop(builder, true);
    analysis::AnalysisManager analysis_manager(builder.subject());

    transformations::LoopParallelization transformation(loop);
    EXPECT_TRUE(transformation.can_be_applied(builder, analysis_manager));
}

TEST(LoopParallelizationTest, LocalPointerAddressCarriedIntoIterationStaysSequential) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& loop = build_pointer_loop(builder, false);
    analysis::AnalysisManager analysis_manager(builder.subject());

    transformations::LoopParallelization transformation(loop);
    EXPECT_FALSE(transformation.can_be_applied(builder, analysis_manager));
}

/**
 * As LocalReadBeforeWrittenStaysSequential, but reading B through a pointer to its element, which reaching definitions
 * attribute to the pointer:
 *
 *   for t in [0, T): for i in [0, 64): p = &B[i]; A[i] = p[0]; B[i] = A[i] + 1
 */
TEST(LoopParallelizationTest, LocalReadThroughPointerBeforeWrittenStaysSequential) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    types::Scalar idx(types::PrimitiveType::Int64);
    builder.add_container("T", idx, true);
    builder.add_container("t", idx);
    builder.add_container("i", idx);
    types::Scalar elem(types::PrimitiveType::Double);
    types::Pointer desc(elem);
    builder.add_container("A", desc, true);
    types::Array buffer(elem, symbolic::integer(64));
    builder.add_container("B", buffer);
    builder.add_container("p", desc);

    auto t = symbolic::symbol("t");
    auto i = symbolic::symbol("i");
    auto& time = builder.add_for(
        builder.subject().root(),
        t,
        symbolic::Lt(t, symbolic::symbol("T")),
        symbolic::zero(),
        symbolic::add(t, symbolic::one())
    );
    auto& loop = builder.add_for(
        time.root(), i, symbolic::Lt(i, symbolic::integer(64)), symbolic::zero(), symbolic::add(i, symbolic::one())
    );
    {
        auto& block = builder.add_block(loop.root());
        builder.add_reference_memlet(block, builder.add_access(block, "B"), builder.add_access(block, "p"), {i}, buffer);
    }
    {
        auto& block = builder.add_block(loop.root());
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder
            .add_computational_memlet(block, builder.add_access(block, "p"), tasklet, "_in", {symbolic::zero()}, desc);
        builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, "A"), {i}, desc);
    }
    {
        auto& block = builder.add_block(loop.root());
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block, builder.add_access(block, "A"), tasklet, "_in1", {i}, desc);
        builder.add_computational_memlet(block, builder.add_constant(block, "1.0", elem), tasklet, "_in2", {});
        builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, "B"), {i}, buffer);
    }
    analysis::AnalysisManager analysis_manager(builder.subject());

    transformations::LoopParallelization transformation(loop);
    EXPECT_FALSE(transformation.can_be_applied(builder, analysis_manager));
}

TEST(LoopParallelizationTest, Serialization) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& loop = build_loop(builder, 0);

    nlohmann::json j;
    transformations::LoopParallelization(loop).to_json(j);
    EXPECT_EQ(j["transformation_type"], "LoopParallelization");

    auto deserialized = transformations::LoopParallelization::from_json(builder, j);
    analysis::AnalysisManager analysis_manager(builder.subject());
    EXPECT_TRUE(deserialized.can_be_applied(builder, analysis_manager));
}
