#include "sdfg/fp_math/passes/fma_fusion.h"

#include <gtest/gtest.h>

#include <set>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/plugins/targets.h"
#include "sdfg/types/scalar.h"

using namespace sdfg;

// d = a * b + c * e: one of the two products is contracted, the other remains a multiplication.
TEST(FMAFusionPassTest, TwoProducts) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& sdfg = builder.subject();
    types::Scalar desc(types::PrimitiveType::Double);
    for (auto name : {"a", "b", "c", "e", "d"}) {
        builder.add_container(name, desc, true);
    }
    builder.add_container("t1", desc);
    builder.add_container("t2", desc);
    auto& block = builder.add_block(sdfg.root());

    auto product = [&](const std::string& x, const std::string& y, const std::string& t) -> data_flow::AccessNode& {
        auto& lhs = builder.add_access(block, x);
        auto& rhs = builder.add_access(block, y);
        auto& out = builder.add_access(block, t);
        auto& mul = builder.add_tasklet(block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block, lhs, mul, "_in1", {});
        builder.add_computational_memlet(block, rhs, mul, "_in2", {});
        builder.add_computational_memlet(block, mul, "_out", out, {});
        return out;
    };
    auto& t1 = product("a", "b", "t1");
    auto& t2 = product("c", "e", "t2");
    auto& d = builder.add_access(block, "d");
    auto& add = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, t1, add, "_in1", {});
    builder.add_computational_memlet(block, t2, add, "_in2", {});
    builder.add_computational_memlet(block, add, "_out", d, {});

    // A second block with an independent contraction.
    auto& block2 = builder.add_block(sdfg.root());
    builder.add_container("t3", desc);
    {
        auto& a = builder.add_access(block2, "a");
        auto& b = builder.add_access(block2, "b");
        auto& t3 = builder.add_access(block2, "t3");
        auto& c = builder.add_access(block2, "c");
        auto& e = builder.add_access(block2, "e");
        auto& mul = builder.add_tasklet(block2, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block2, a, mul, "_in1", {});
        builder.add_computational_memlet(block2, b, mul, "_in2", {});
        builder.add_computational_memlet(block2, mul, "_out", t3, {});
        auto& add2 = builder.add_tasklet(block2, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block2, c, add2, "_in1", {});
        builder.add_computational_memlet(block2, t3, add2, "_in2", {});
        builder.add_computational_memlet(block2, add2, "_out", e, {});
    }

    analysis::AnalysisManager analysis_manager(sdfg);
    fp_math::FMAFusionPass pass;
    EXPECT_TRUE(pass.run(builder, analysis_manager));
    EXPECT_NO_THROW(sdfg.validate());

    auto count = [](structured_control_flow::Block& b, data_flow::TaskletCode code) {
        size_t n = 0;
        for (auto* tasklet : b.dataflow().tasklets()) {
            n += tasklet->code() == code;
        }
        return n;
    };
    EXPECT_EQ(block.dataflow().tasklets().size(), 2);
    EXPECT_EQ(count(block, data_flow::TaskletCode::fp_fma), 1);
    EXPECT_EQ(count(block, data_flow::TaskletCode::fp_mul), 1);
    EXPECT_FALSE(sdfg.exists("t1"));
    EXPECT_TRUE(sdfg.exists("t2"));

    EXPECT_EQ(block2.dataflow().tasklets().size(), 1);
    EXPECT_EQ(count(block2, data_flow::TaskletCode::fp_fma), 1);
    EXPECT_FALSE(sdfg.exists("t3"));

    EXPECT_FALSE(pass.run(builder, analysis_manager));
}

// The multiply-add of library node expansions contracts into one fp_fma, keeping the metadata of its memlets.
TEST(FMAFusionPassTest, ExpansionMultiplyAdd) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& sdfg = builder.subject();
    types::Scalar desc(types::PrimitiveType::Float);
    for (auto name : {"a", "b", "c", "d"}) {
        builder.add_container(name, desc, true);
    }
    auto& block = builder.add_block(sdfg.root());
    auto [multiply, addition] = builder.add_multiply_add(block, types::PrimitiveType::Float, DebugInfo());
    builder.add_computational_memlet(block, builder.add_access(block, "a"), multiply, "_in1", {})
        .add_metadata("operand", "A");
    builder.add_computational_memlet(block, builder.add_access(block, "b"), multiply, "_in2", {});
    builder.add_computational_memlet(block, builder.add_access(block, "c"), addition, "_in2", {});
    builder.add_computational_memlet(block, addition, "_out", builder.add_access(block, "d"), {});

    analysis::AnalysisManager analysis_manager(sdfg);
    fp_math::FMAFusionPass pass;
    EXPECT_TRUE(pass.run(builder, analysis_manager));
    EXPECT_NO_THROW(sdfg.validate());

    auto tasklets = block.dataflow().tasklets();
    ASSERT_EQ(tasklets.size(), 1);
    auto& fma = **tasklets.begin();
    EXPECT_EQ(fma.code(), data_flow::TaskletCode::fp_fma);
    auto inputs = block.dataflow().in_edges_by_connector(fma);
    EXPECT_EQ(inputs.at(0)->metadata().at("operand"), "A");
}

TEST(FMAFusionPassTest, ResolveFuseFMA) {
    docc::target::DoccTarget target;
    target.precision.fuse_fma = false;
    docc::target::TargetOptions options;
    EXPECT_FALSE(docc::target::resolve_fuse_fma(options, &target));
    EXPECT_TRUE(docc::target::resolve_fuse_fma(options, nullptr));
    options.fuse_fma = true;
    EXPECT_TRUE(docc::target::resolve_fuse_fma(options, &target));
}

// fuse_fmas splits every fp_fma where the target forbids fusion, and fuses them again where the user allows it.
TEST(FMAFusionPassTest, FuseFMAsFollowsTheResolvedChoice) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& sdfg = builder.subject();
    types::Scalar desc(types::PrimitiveType::Double);
    for (auto name : {"a", "b", "c", "d"}) {
        builder.add_container(name, desc, true);
    }
    auto& block = builder.add_block(sdfg.root());
    auto& fma = builder.add_tasklet(block, data_flow::TaskletCode::fp_fma, "_out", {"_in1", "_in2", "_in3"});
    builder.add_computational_memlet(block, builder.add_access(block, "a"), fma, "_in1", {});
    builder.add_computational_memlet(block, builder.add_access(block, "b"), fma, "_in2", {});
    builder.add_computational_memlet(block, builder.add_access(block, "c"), fma, "_in3", {});
    builder.add_computational_memlet(block, fma, "_out", builder.add_access(block, "d"), {});

    auto codes = [&]() {
        std::multiset<data_flow::TaskletCode> result;
        for (auto* tasklet : block.dataflow().tasklets()) {
            result.insert(tasklet->code());
        }
        return result;
    };

    analysis::AnalysisManager analysis_manager(sdfg);
    docc::target::DoccTarget target;
    target.precision.fuse_fma = false;
    docc::target::TargetOptions options;
    EXPECT_TRUE(fp_math::fuse_fmas(builder, analysis_manager, options, &target));
    EXPECT_NO_THROW(sdfg.validate());
    EXPECT_EQ(codes(), (std::multiset{data_flow::TaskletCode::fp_mul, data_flow::TaskletCode::fp_add}));

    options.fuse_fma = true;
    EXPECT_TRUE(fp_math::fuse_fmas(builder, analysis_manager, options, &target));
    EXPECT_NO_THROW(sdfg.validate());
    EXPECT_EQ(codes(), (std::multiset{data_flow::TaskletCode::fp_fma}));
}
