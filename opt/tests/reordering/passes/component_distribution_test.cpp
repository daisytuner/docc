#include "sdfg/reordering/passes/component_distribution.h"

#include <gtest/gtest.h>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"

using namespace sdfg;

namespace {

types::Pointer pointer() {
    return types::Pointer(types::Scalar(types::PrimitiveType::Double));
}

structured_control_flow::Map&
map(builder::StructuredSDFGBuilder& builder, structured_control_flow::Sequence& parent, const std::string& counter) {
    auto c = symbolic::symbol(counter);
    return builder.add_map(
        parent,
        c,
        symbolic::Lt(c, symbolic::symbol("N")),
        symbolic::zero(),
        symbolic::add(c, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
}

/// dst[index] = src[index] in @p block.
void copy(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Block& block,
    const std::string& src,
    const std::string& dst,
    const symbolic::Expression& index
) {
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, builder.add_access(block, src), tasklet, "_in", {index}, pointer());
    builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, dst), {index}, pointer());
}

} // namespace

TEST(ComponentDistributionTest, IndependentStatementsGetNestsOfTheirOwn) {
    // for i, j: { B[i*N+j] = A[i*N+j]; D[i*N+j] = C[i*N+j] } becomes one nest per statement.
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    types::Scalar index(types::PrimitiveType::Int64);
    builder.add_container("N", index, true);
    builder.add_container("i", index);
    builder.add_container("j", index);
    for (auto name : {"A", "B", "C", "D"}) {
        builder.add_container(name, pointer(), true);
    }
    auto& root = builder.subject().root();
    auto& rows = map(builder, root, "i");
    auto& columns = map(builder, rows.root(), "j");
    auto& block = builder.add_block(columns.root());
    auto element = symbolic::add(symbolic::mul(symbolic::symbol("i"), symbolic::symbol("N")), symbolic::symbol("j"));
    copy(builder, block, "A", "B", element);
    copy(builder, block, "C", "D", element);
    analysis::AnalysisManager analysis_manager(builder.subject());
    reordering::ComponentDistributionPass pass;
    EXPECT_TRUE(pass.run(builder, analysis_manager));
    ASSERT_EQ(root.size(), 2);
    for (size_t k = 0; k < root.size(); ++k) {
        auto* outer = dynamic_cast<structured_control_flow::Map*>(&root.at(k));
        ASSERT_NE(outer, nullptr);
        ASSERT_EQ(outer->root().size(), 1);
        auto* inner = dynamic_cast<structured_control_flow::Map*>(&outer->root().at(0));
        ASSERT_NE(inner, nullptr);
        ASSERT_EQ(inner->root().size(), 1);
        EXPECT_EQ(static_cast<structured_control_flow::Block&>(inner->root().at(0)).dataflow().nodes().size(), 3);
    }
}
