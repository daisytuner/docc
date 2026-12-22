#include "sdfg/reordering/transformations/map_fission.h"

#include <gtest/gtest.h>

#include <set>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/math/cmath/cmath_node.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"

using namespace sdfg;

namespace {

// for i < 64: t = a[i] * b[i]; out[i] = t + c[i], and with @p also_store: t_out[i] = t.
struct Nest {
    builder::StructuredSDFGBuilder builder{"fission", FunctionType_CPU};
    types::Scalar element{types::PrimitiveType::Float};
    types::Pointer pointer{element};
    structured_control_flow::Map* map = nullptr;
    structured_control_flow::Block* block = nullptr;
    data_flow::AccessNode* t = nullptr;

    explicit Nest(bool also_store = false) {
        for (auto* name : {"a", "b", "c", "out", "t_out", "T"}) {
            builder.add_container(name, pointer, std::string(name) != "T");
        }
        builder.add_container("t", element);
        builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
        auto i = symbolic::symbol("i");
        map = &builder.add_map(
            builder.subject().root(),
            i,
            symbolic::Lt(i, symbolic::integer(64)),
            symbolic::zero(),
            symbolic::add(i, symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        block = &builder.add_block(map->root());
        auto& mul = builder.add_tasklet(*block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(*block, builder.add_access(*block, "a"), mul, "_in1", {i}, pointer);
        builder.add_computational_memlet(*block, builder.add_access(*block, "b"), mul, "_in2", {i}, pointer);
        t = &builder.add_access(*block, "t");
        builder.add_computational_memlet(*block, mul, "_out", *t, {}, element);
        auto& add = builder.add_tasklet(*block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(*block, *t, add, "_in1", {}, element);
        builder.add_computational_memlet(*block, builder.add_access(*block, "c"), add, "_in2", {i}, pointer);
        builder.add_computational_memlet(*block, add, "_out", builder.add_access(*block, "out"), {i}, pointer);
        if (also_store) {
            auto& assign = builder.add_tasklet(*block, data_flow::TaskletCode::assign, "_out", {"_in"});
            builder.add_computational_memlet(*block, *t, assign, "_in", {}, element);
            builder.add_computational_memlet(*block, assign, "_out", builder.add_access(*block, "t_out"), {i}, pointer);
        }
    }

    std::multiset<std::string> containers(structured_control_flow::Block& of) {
        std::multiset<std::string> names;
        for (auto* access : of.dataflow().data_nodes()) {
            names.insert(access->data());
        }
        return names;
    }

    structured_control_flow::Block& block_of(structured_control_flow::Map& nest) {
        return dynamic_cast<structured_control_flow::Block&>(nest.root().at(0));
    }
};

} // namespace

TEST(MapFissionTest, ComputesTheValueFirstAndReadsItBack) {
    Nest nest;
    // A constant in the nest, as a scale: out[i] = t + c[i] stays, and a constant multiplies b[i] into the product.
    auto& dataflow = nest.block->dataflow();
    auto& mul = const_cast<data_flow::DataFlowNode&>((*dataflow.in_edges(*nest.t).begin()).src());
    auto& scale = nest.builder.add_tasklet(*nest.block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    for (auto& memlet : dataflow.in_edges(mul)) {
        if (memlet.dst_conn() == "_in2") {
            auto& b = const_cast<data_flow::DataFlowNode&>(memlet.src());
            auto subset = memlet.subset();
            nest.builder.remove_memlet(*nest.block, memlet);
            nest.builder.add_computational_memlet(
                *nest.block, static_cast<data_flow::AccessNode&>(b), scale, "_in1", subset, nest.pointer
            );
            break;
        }
    }
    nest.builder.add_computational_memlet(
        *nest.block, nest.builder.add_constant(*nest.block, "0.5", nest.element), scale, "_in2", {}, nest.element
    );
    nest.builder.add_container("s", nest.element);
    auto& s = nest.builder.add_access(*nest.block, "s");
    nest.builder.add_computational_memlet(*nest.block, scale, "_out", s, {}, nest.element);
    nest.builder
        .add_computational_memlet(*nest.block, s, static_cast<data_flow::Tasklet&>(mul), "_in2", {}, nest.element);
    analysis::AnalysisManager am(nest.builder.subject());
    reordering::transformations::MapFission fission(*nest.map, *nest.t, "T", {nest.map->indvar()});
    ASSERT_TRUE(fission.can_be_applied(nest.builder, am));
    fission.apply(nest.builder, am);

    auto& root = nest.builder.subject().root();
    ASSERT_EQ(root.size(), 2);
    ASSERT_EQ(&root.at(0), fission.first());
    EXPECT_NE(fission.first()->indvar()->get_name(), "i");
    auto first = nest.containers(nest.block_of(*fission.first()));
    EXPECT_EQ(first.count("a") + first.count("b") + first.count("T") + first.count("0.5"), 4);
    EXPECT_FALSE(first.contains("s"));
    EXPECT_EQ(nest.containers(*nest.block), (std::multiset<std::string>{"T", "c", "out"}));
}

TEST(MapFissionTest, TakesOverAStoreOfTheValue) {
    Nest nest(true);
    analysis::AnalysisManager am(nest.builder.subject());
    reordering::transformations::MapFission fission(*nest.map, *nest.t, "t_out", {nest.map->indvar()});
    ASSERT_TRUE(fission.can_be_applied(nest.builder, am));
    fission.apply(nest.builder, am);

    EXPECT_EQ(nest.containers(nest.block_of(*fission.first())), (std::multiset<std::string>{"a", "b", "t_out"}));
    EXPECT_EQ(nest.containers(*nest.block), (std::multiset<std::string>{"t_out", "c", "out"}));
}

TEST(MapFissionTest, WithoutReadingBackKeepsComputingTheValue) {
    Nest nest(true);
    analysis::AnalysisManager am(nest.builder.subject());
    reordering::transformations::MapFission fission(*nest.map, *nest.t, "t_out", {nest.map->indvar()}, false);
    ASSERT_TRUE(fission.can_be_applied(nest.builder, am));
    fission.apply(nest.builder, am);

    EXPECT_EQ(nest.containers(*nest.block), (std::multiset<std::string>{"a", "b", "t", "c", "out"}));
}

TEST(MapFissionTest, ComputesValuesOfLibraryNodesWithoutSideEffects) {
    // for i < 64: t = fma(a[i], b[i], c[i]); out[i] = t * t
    builder::StructuredSDFGBuilder builder("fission_cmath", FunctionType_CPU);
    types::Scalar element(types::PrimitiveType::Float);
    types::Pointer pointer(element);
    for (auto* name : {"a", "b", "c", "out"}) {
        builder.add_container(name, pointer, true);
    }
    builder.add_container("T", pointer);
    builder.add_container("t", element);
    builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
    auto i = symbolic::symbol("i");
    auto& map = builder.add_map(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(64)),
        symbolic::zero(),
        symbolic::add(i, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block = builder.add_block(map.root());
    auto& fma = builder.add_library_node<
        math::cmath::CMathNode>(block, DebugInfo(), math::cmath::CMathFunction::fma, types::PrimitiveType::Float);
    builder.add_computational_memlet(block, builder.add_access(block, "a"), fma, "_in1", {i}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "b"), fma, "_in2", {i}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "c"), fma, "_in3", {i}, pointer);
    auto& t = builder.add_access(block, "t");
    builder.add_computational_memlet(block, fma, "_out", t, {}, element);
    auto& square = builder.add_tasklet(block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, t, square, "_in1", {}, element);
    builder.add_computational_memlet(block, t, square, "_in2", {}, element);
    builder.add_computational_memlet(block, square, "_out", builder.add_access(block, "out"), {i}, pointer);

    analysis::AnalysisManager am(builder.subject());
    reordering::transformations::MapFission fission(map, t, "T", {i});
    ASSERT_TRUE(fission.can_be_applied(builder, am));
    fission.apply(builder, am);

    auto& first = dynamic_cast<structured_control_flow::Block&>(fission.first()->root().at(0));
    EXPECT_EQ(first.dataflow().library_nodes().size(), 1);
    EXPECT_TRUE(block.dataflow().library_nodes().empty());
}

TEST(MapFissionTest, RejectsIndicesIterationsShare) {
    Nest nest;
    analysis::AnalysisManager am(nest.builder.subject());
    reordering::transformations::MapFission fission(*nest.map, *nest.t, "T", {symbolic::zero()});
    EXPECT_FALSE(fission.can_be_applied(nest.builder, am));
}

TEST(MapFissionTest, RejectsValuesTheBlockAlsoReadsTheOldValueOf) {
    // u = t; t = a[i] * b[i]: reading back would hand u the new t.
    Nest nest;
    nest.builder.add_container("u", nest.element);
    auto& assign = nest.builder.add_tasklet(*nest.block, data_flow::TaskletCode::assign, "_out", {"_in"});
    nest.builder
        .add_computational_memlet(*nest.block, nest.builder.add_access(*nest.block, "t"), assign, "_in", {}, nest.element);
    nest.builder
        .add_computational_memlet(*nest.block, assign, "_out", nest.builder.add_access(*nest.block, "u"), {}, nest.element);
    analysis::AnalysisManager am(nest.builder.subject());
    reordering::transformations::MapFission fission(*nest.map, *nest.t, "T", {nest.map->indvar()});
    EXPECT_FALSE(fission.can_be_applied(nest.builder, am));
}

namespace {

// The cone computes the product into u: u = a[i] * b[i]; t = u. A second nest over j reads u at each c[j]: with
// @p writes_first, it computes u anew first (u = c[j]; c[j] = u * u), else it reads the u the first nest left
// (c[j] = u * u).
bool fissions_with_shared_scalar(bool writes_first) {
    Nest nest;
    nest.builder.add_container("u", nest.element);
    auto& dataflow = nest.block->dataflow();
    auto& in = *dataflow.in_edges(*nest.t).begin();
    auto& mul = static_cast<data_flow::Tasklet&>(const_cast<data_flow::DataFlowNode&>(in.src()));
    nest.builder.remove_memlet(*nest.block, in);
    auto& u = nest.builder.add_access(*nest.block, "u");
    nest.builder.add_computational_memlet(*nest.block, mul, "_out", u, {}, nest.element);
    auto& assign = nest.builder.add_tasklet(*nest.block, data_flow::TaskletCode::assign, "_out", {"_in"});
    nest.builder.add_computational_memlet(*nest.block, u, assign, "_in", {}, nest.element);
    nest.builder.add_computational_memlet(*nest.block, assign, "_out", *nest.t, {}, nest.element);

    nest.builder.add_container("j", types::Scalar(types::PrimitiveType::Int64));
    auto j = symbolic::symbol("j");
    auto& second = nest.builder.add_map(
        nest.builder.subject().root(),
        j,
        symbolic::Lt(j, symbolic::integer(64)),
        symbolic::zero(),
        symbolic::add(j, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& other = nest.builder.add_block(second.root());
    auto& own = nest.builder.add_access(other, "u");
    if (writes_first) {
        auto& load = nest.builder.add_tasklet(other, data_flow::TaskletCode::assign, "_out", {"_in"});
        nest.builder
            .add_computational_memlet(other, nest.builder.add_access(other, "c"), load, "_in", {j}, nest.pointer);
        nest.builder.add_computational_memlet(other, load, "_out", own, {}, nest.element);
    }
    auto& square = nest.builder.add_tasklet(other, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    nest.builder.add_computational_memlet(other, own, square, "_in1", {}, nest.element);
    nest.builder.add_computational_memlet(other, own, square, "_in2", {}, nest.element);
    nest.builder.add_computational_memlet(other, square, "_out", nest.builder.add_access(other, "c"), {j}, nest.pointer);

    analysis::AnalysisManager am(nest.builder.subject());
    reordering::transformations::MapFission fission(*nest.map, *nest.t, "T", {nest.map->indvar()});
    return fission.can_be_applied(nest.builder, am);
}

} // namespace

TEST(MapFissionTest, RejectsScalarsTheConeWritesForOtherBlocks) {
    EXPECT_FALSE(fissions_with_shared_scalar(false));
}

TEST(MapFissionTest, AcceptsScalarsOtherBlocksWriteBeforeReading) {
    EXPECT_TRUE(fissions_with_shared_scalar(true));
}
