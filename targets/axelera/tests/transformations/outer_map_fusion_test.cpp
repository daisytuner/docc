#include "docc/target/axelera/transformations/outer_map_fusion.h"

#include <gtest/gtest.h>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/structured_control_flow/for.h"
#include "sdfg/structured_control_flow/map.h"

using namespace sdfg;
using docc::target::axelera::transformations::OuterMapFusion;

namespace {

sdfg::symbolic::Symbol add_indvar(builder::StructuredSDFGBuilder& builder, const std::string& name) {
    builder.add_container(name, types::Scalar(types::PrimitiveType::Int64));
    return sdfg::symbolic::symbol(name);
}

structured_control_flow::Map& add_map(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Sequence& scope,
    const std::string& name,
    int64_t extent
) {
    auto indvar = add_indvar(builder, name);
    return builder.add_map(
        scope,
        indvar,
        sdfg::symbolic::Lt(indvar, sdfg::symbolic::integer(extent)),
        sdfg::symbolic::zero(),
        sdfg::symbolic::add(indvar, sdfg::symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
}

structured_control_flow::For& add_for(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Sequence& scope,
    const std::string& name,
    int64_t extent
) {
    auto indvar = add_indvar(builder, name);
    return builder.add_for(
        scope,
        indvar,
        sdfg::symbolic::Lt(indvar, sdfg::symbolic::integer(extent)),
        sdfg::symbolic::zero(),
        sdfg::symbolic::add(indvar, sdfg::symbolic::one())
    );
}

/// dst[write] = src[read] in @p scope; an empty subset accesses a scalar.
void copy(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Sequence& scope,
    const std::string& src,
    data_flow::Subset read,
    const std::string& dst,
    data_flow::Subset write
) {
    types::Scalar element(types::PrimitiveType::Float);
    types::Pointer pointer(element);
    auto& block = builder.add_block(scope);
    auto& in = builder.add_access(block, src);
    auto& out = builder.add_access(block, dst);
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(
        block, in, tasklet, "_in", read, read.empty() ? static_cast<const types::IType&>(element) : pointer
    );
    builder.add_computational_memlet(
        block, tasklet, "_out", out, write, write.empty() ? static_cast<const types::IType&>(element) : pointer
    );
}

void add_arrays(builder::StructuredSDFGBuilder& builder) {
    types::Pointer pointer{types::Scalar(types::PrimitiveType::Float)};
    for (auto name : {"X", "T", "S"}) {
        builder.add_container(name, pointer, true);
    }
    builder.add_container("t", types::Scalar(types::PrimitiveType::Float));
}

/// T[4i + j] = X[4i + j] for i < 8, j < 4: one row of four per iteration.
structured_control_flow::Map& add_rows(builder::StructuredSDFGBuilder& builder) {
    auto& rows = add_map(builder, builder.subject().root(), "i", 8);
    auto& columns = add_map(builder, rows.root(), "j", 4);
    auto element = sdfg::symbolic::add(sdfg::symbolic::mul(sdfg::symbolic::integer(4), rows.indvar()), columns.indvar());
    copy(builder, columns.root(), "X", {element}, "T", {element});
    return rows;
}

/// S[r] = T[stride·r + k + offset] for r < extent, k < width.
structured_control_flow::Map&
add_sums(builder::StructuredSDFGBuilder& builder, int64_t extent, int64_t stride, int64_t width, int64_t offset) {
    auto& rows = add_map(builder, builder.subject().root(), "r", extent);
    auto& sum = add_for(builder, rows.root(), "k", width);
    auto r = rows.indvar();
    copy(
        builder,
        sum.root(),
        "T",
        {sdfg::symbolic::
             add(sdfg::symbolic::mul(sdfg::symbolic::integer(stride), r), sdfg::symbolic::add(sum.indvar(), sdfg::symbolic::integer(offset)))},
        "S",
        {r}
    );
    return rows;
}

bool applies(
    builder::StructuredSDFGBuilder& builder, structured_control_flow::Map& first, structured_control_flow::Map& second
) {
    analysis::AnalysisManager analysis_manager(builder.subject());
    OuterMapFusion fusion(first, second);
    return fusion.can_be_applied(builder, analysis_manager);
}

} // namespace

// The squares and sum of RMSNorm: each row's sum reads only the row its iteration wrote.
TEST(OuterMapFusionTest, FusesRowsIntoTheSumOfTheirRow) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    add_arrays(builder);
    auto& rows = add_rows(builder);
    auto& sums = add_sums(builder, 8, 4, 4, 0);

    analysis::AnalysisManager analysis_manager(builder.subject());
    OuterMapFusion fusion(rows, sums);
    ASSERT_TRUE(fusion.can_be_applied(builder, analysis_manager));
    fusion.apply(builder, analysis_manager);

    auto& root = builder.subject().root();
    ASSERT_EQ(root.size(), 1);
    ASSERT_EQ(&root.at(0), &rows);
    ASSERT_EQ(rows.root().size(), 2);
    EXPECT_TRUE(dynamic_cast<structured_control_flow::Map*>(&rows.root().at(0)));
    auto& sum = dynamic_cast<structured_control_flow::For&>(rows.root().at(1));
    auto& block = dynamic_cast<structured_control_flow::Block&>(sum.root().at(0));
    for (auto& memlet : block.dataflow().edges()) {
        auto expected = memlet.subset().size() == 1 && sdfg::symbolic::uses(memlet.subset()[0], "k")
                            ? sdfg::symbolic::add(sdfg::symbolic::mul(sdfg::symbolic::integer(4), rows.indvar()), sum.indvar())
                            : sdfg::symbolic::Expression(rows.indvar());
        EXPECT_TRUE(sdfg::symbolic::eq(memlet.subset()[0], expected)) << memlet.subset()[0]->__str__();
    }
}

TEST(OuterMapFusionTest, RejectsReadsOfTheNextRow) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    add_arrays(builder);
    auto& rows = add_rows(builder);
    auto& sums = add_sums(builder, 8, 4, 4, 1);
    EXPECT_FALSE(applies(builder, rows, sums));
}

// Rows of two would read half of what an iteration wrote and half of what the next writes.
TEST(OuterMapFusionTest, RejectsRowsOfAnotherWidth) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    add_arrays(builder);
    auto& rows = add_rows(builder);
    auto& sums = add_sums(builder, 8, 2, 2, 0);
    EXPECT_FALSE(applies(builder, rows, sums));
}

TEST(OuterMapFusionTest, RejectsOtherIterations) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    add_arrays(builder);
    auto& rows = add_rows(builder);
    auto& sums = add_sums(builder, 4, 4, 4, 0);
    EXPECT_FALSE(applies(builder, rows, sums));
}

// A scalar written in one map and read in the other is shared by all iterations.
TEST(OuterMapFusionTest, RejectsSharedScalars) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    add_arrays(builder);
    auto& first = add_map(builder, builder.subject().root(), "i", 8);
    copy(builder, first.root(), "X", {first.indvar()}, "t", {});
    auto& second = add_map(builder, builder.subject().root(), "r", 8);
    copy(builder, second.root(), "t", {}, "S", {second.indvar()});
    EXPECT_FALSE(applies(builder, first, second));
}

/// In a loop over c < 2, T[64c + 4i + j] = X[...] for i < 8, j < 4, and S[...] = T[64c + 4r + k + shift] for r < 8.
std::pair<structured_control_flow::Map*, structured_control_flow::Map*>
add_rows_at_an_offset(builder::StructuredSDFGBuilder& builder, int64_t shift) {
    auto& outer = add_for(builder, builder.subject().root(), "c", 2);
    auto offset = sdfg::symbolic::mul(sdfg::symbolic::integer(64), outer.indvar());
    auto& rows = add_map(builder, outer.root(), "i", 8);
    auto& columns = add_map(builder, rows.root(), "j", 4);
    auto element =
        sdfg::symbolic::add(offset, sdfg::symbolic::add(sdfg::symbolic::mul(sdfg::symbolic::integer(4), rows.indvar()), columns.indvar()));
    copy(builder, columns.root(), "X", {element}, "T", {element});
    auto& sums = add_map(builder, outer.root(), "r", 8);
    auto& sum = add_for(builder, sums.root(), "k", 4);
    auto read = sdfg::symbolic::
        add(sdfg::symbolic::add(offset, sdfg::symbolic::integer(shift)),
            sdfg::symbolic::add(sdfg::symbolic::mul(sdfg::symbolic::integer(4), sums.indvar()), sum.indvar()));
    copy(builder, sum.root(), "T", {read}, "S", {sums.indvar()});
    return {&rows, &sums};
}

// The counter of a loop around both maps offsets their rows alike.
TEST(OuterMapFusionTest, FusesRowsAtTheOffsetOfALoopAround) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    add_arrays(builder);
    auto [rows, sums] = add_rows_at_an_offset(builder, 0);
    EXPECT_TRUE(applies(builder, *rows, *sums));
}

TEST(OuterMapFusionTest, RejectsRowsAtAnotherOffset) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    add_arrays(builder);
    auto [rows, sums] = add_rows_at_an_offset(builder, 4);
    EXPECT_FALSE(applies(builder, *rows, *sums));
}

// Checking maps apart, as before moving what lies between them, needs require_consecutive off; fusing them does not.
TEST(OuterMapFusionTest, ChecksMapsApartOnlyIfAsked) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    add_arrays(builder);
    auto& rows = add_rows(builder);
    copy(builder, builder.subject().root(), "X", {sdfg::symbolic::zero()}, "t", {});
    auto& sums = add_sums(builder, 8, 4, 4, 0);
    EXPECT_FALSE(applies(builder, rows, sums));
    analysis::AnalysisManager analysis_manager(builder.subject());
    OuterMapFusion apart(rows, sums, false);
    EXPECT_TRUE(apart.can_be_applied(builder, analysis_manager));
    EXPECT_THROW(apart.apply(builder, analysis_manager), sdfg::transformations::InvalidTransformationException);
}

// Containers both maps only read need not be split by row.
TEST(OuterMapFusionTest, FusesMapsThatShareOnlyReads) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    add_arrays(builder);
    auto& first = add_map(builder, builder.subject().root(), "i", 8);
    copy(builder, first.root(), "X", {sdfg::symbolic::zero()}, "T", {first.indvar()});
    auto& second = add_map(builder, builder.subject().root(), "r", 8);
    copy(builder, second.root(), "X", {sdfg::symbolic::integer(7)}, "S", {second.indvar()});
    EXPECT_TRUE(applies(builder, first, second));
}

TEST(OuterMapFusionTest, SerializesBothMaps) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    add_arrays(builder);
    auto& rows = add_rows(builder);
    auto& sums = add_sums(builder, 8, 4, 4, 0);
    nlohmann::json j;
    OuterMapFusion(rows, sums).to_json(j);
    auto restored = OuterMapFusion::from_json(builder, j);
    EXPECT_EQ(restored.name(), "OuterMapFusion");
    analysis::AnalysisManager analysis_manager(builder.subject());
    EXPECT_TRUE(restored.can_be_applied(builder, analysis_manager));
}
