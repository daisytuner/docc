#include "sdfg/fp_math/passes/reciprocal_math.h"

#include <gtest/gtest.h>

#include <string>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/plugins/targets.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"

using namespace sdfg;

namespace {

/// s[i] = in[i] in a map of 64 rows, then out[128 i + j] = x[128 i + j] / s[i] / 4 over its 128 lanes: the row's
/// divisor and the constant become reciprocals, the row's computed right after s[i], the constant's folded.
std::unique_ptr<StructuredSDFG> divisions() {
    builder::StructuredSDFGBuilder builder("reciprocals", FunctionType_CPU);
    types::Scalar f32(types::PrimitiveType::Float);
    types::Scalar i32(types::PrimitiveType::Int32);
    types::Pointer ptr(f32);
    for (auto name : {"in", "x", "out"}) {
        builder.add_container(name, ptr, true);
    }
    builder.add_container("s", ptr);
    builder.add_container("q", f32);
    auto& root = builder.subject().root();
    auto& allocate = builder.add_block(root);
    auto& malloc = builder.add_library_node<stdlib::MallocNode>(allocate, DebugInfo(), symbolic::integer(64 * 4));
    builder.add_computational_memlet(allocate, malloc, "_ret", builder.add_access(allocate, "s"), {}, ptr);
    auto add_map = [&](structured_control_flow::Sequence& scope, const std::string& name, int64_t extent) -> auto& {
        builder.add_container(name, types::Scalar(types::PrimitiveType::Int64));
        auto indvar = symbolic::symbol(name);
        return builder.add_map(
            scope,
            indvar,
            symbolic::Lt(indvar, symbolic::integer(extent)),
            symbolic::zero(),
            symbolic::add(indvar, symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );
    };
    auto& rows = add_map(root, "r", 64);
    auto& store = builder.add_block(rows.root());
    auto& assignment = builder.add_tasklet(store, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(store, builder.add_access(store, "in"), assignment, "_in", {rows.indvar()}, ptr);
    builder.add_computational_memlet(store, assignment, "_out", builder.add_access(store, "s"), {rows.indvar()}, ptr);
    auto& i = add_map(root, "i", 64);
    auto& j = add_map(i.root(), "j", 128);
    auto element = symbolic::add(symbolic::mul(symbolic::integer(128), i.indvar()), j.indvar());
    auto& divide = builder.add_block(j.root());
    auto& by_row = builder.add_tasklet(divide, data_flow::TaskletCode::fp_div, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(divide, builder.add_access(divide, "x"), by_row, "_in1", {element}, ptr);
    builder.add_computational_memlet(divide, builder.add_access(divide, "s"), by_row, "_in2", {i.indvar()}, ptr);
    auto& quotient = builder.add_access(divide, "q");
    builder.add_computational_memlet(divide, by_row, "_out", quotient, {}, f32);
    auto& by_four = builder.add_tasklet(divide, data_flow::TaskletCode::fp_div, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(divide, quotient, by_four, "_in1", {}, f32);
    builder.add_computational_memlet(divide, builder.add_constant(divide, "4", i32), by_four, "_in2", {}, f32);
    builder.add_computational_memlet(divide, by_four, "_out", builder.add_access(divide, "out"), {element}, ptr);
    auto& release = builder.add_block(root);
    auto& free = builder.add_library_node<stdlib::FreeNode>(release, DebugInfo());
    builder.add_computational_memlet(
        release,
        builder.add_access(release, "s"),
        free,
        "_ptr",
        {},
        types::Pointer(types::Scalar(types::PrimitiveType::Void))
    );
    return builder.move();
}

} // namespace

TEST(ReciprocalMathPassTest, DividesByReciprocalsComputedOnce) {
    auto sdfg = divisions();
    builder::StructuredSDFGBuilder normal(*sdfg);
    analysis::AnalysisManager analysis_manager(*sdfg);
    EXPECT_TRUE(fp_math::ReciprocalMathPass().run(normal, analysis_manager));
    auto& result = normal.subject();
    ASSERT_TRUE(result.exists("s_reciprocal0"));
    // The reciprocal follows s[i]'s store in the map of rows: 1 / s[r].
    auto& row_body = dynamic_cast<structured_control_flow::Map&>(result.root().at(2)).root();
    ASSERT_EQ(row_body.size(), 2);
    auto& reciprocal = dynamic_cast<structured_control_flow::Block&>(row_body.at(1));
    ASSERT_EQ(reciprocal.dataflow().tasklets().size(), 1);
    EXPECT_EQ((*reciprocal.dataflow().tasklets().begin())->code(), data_flow::TaskletCode::fp_div);
    // The lanes multiply by s_reciprocal[i] and by 0.25, as floats.
    auto& lanes =
        dynamic_cast<structured_control_flow::Map&>(dynamic_cast<structured_control_flow::Map&>(result.root().at(3))
                                                        .root()
                                                        .at(0));
    auto& body = dynamic_cast<structured_control_flow::Block&>(lanes.root().at(0));
    for (auto* tasklet : body.dataflow().tasklets()) {
        EXPECT_EQ(tasklet->code(), data_flow::TaskletCode::fp_mul);
    }
    bool reads_reciprocal = false, reads_quarter = false;
    for (auto& memlet : body.dataflow().edges()) {
        if (auto constant = dynamic_cast<const data_flow::ConstantNode*>(&memlet.src())) {
            reads_quarter = std::stod(constant->data()) == 0.25 &&
                            dynamic_cast<const types::Scalar&>(constant->type()).primitive_type() ==
                                types::PrimitiveType::Float;
        } else if (auto access = dynamic_cast<const data_flow::AccessNode*>(&memlet.src())) {
            if (access->data() == "s_reciprocal0") {
                reads_reciprocal = symbolic::eq(memlet.subset().at(0), symbolic::symbol("i"));
            }
        }
    }
    EXPECT_TRUE(reads_reciprocal);
    EXPECT_TRUE(reads_quarter);
}


TEST(ReciprocalMathPassTest, KeepsDivisionsUnlessChosen) {
    auto sdfg = divisions();
    builder::StructuredSDFGBuilder builder(*sdfg);
    analysis::AnalysisManager analysis_manager(*sdfg);
    docc::target::TargetOptions options;
    EXPECT_FALSE(fp_math::reciprocal_math(builder, analysis_manager, options, nullptr));
    EXPECT_FALSE(builder.subject().exists("s_reciprocal0"));
    options.reciprocal_math = true;
    EXPECT_TRUE(fp_math::reciprocal_math(builder, analysis_manager, options, nullptr));
    EXPECT_TRUE(builder.subject().exists("s_reciprocal0"));
}
