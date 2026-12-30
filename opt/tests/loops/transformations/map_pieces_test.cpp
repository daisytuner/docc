#include "sdfg/loops/transformations/map_pieces.h"

#include <gtest/gtest.h>

#include "compile_and_load.h"
#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/if_else.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"

using namespace sdfg;

namespace {

struct PieceProgram {
    builder::StructuredSDFGBuilder builder{"map_pieces_execution", FunctionType_CPU};
    structured_control_flow::Map* outer;

    PieceProgram() {
        types::Scalar index(types::PrimitiveType::Int64);
        types::Pointer pointer(index);
        builder.add_container("k", index);
        builder.add_container("i", index);
        builder.add_container("out", pointer, true);
        auto k = symbolic::symbol("k");
        auto i = symbolic::symbol("i");
        outer = &builder.add_map(
            builder.subject().root(),
            k,
            symbolic::Lt(k, symbolic::integer(6)),
            symbolic::zero(),
            symbolic::add(k, symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        auto& inner = builder.add_map(
            outer->root(),
            i,
            symbolic::Lt(i, symbolic::integer(4)),
            symbolic::max(symbolic::integer(2), symbolic::add(k, symbolic::one())),
            symbolic::add(i, symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        auto offset = symbolic::mul(k, symbolic::integer(10));
        auto& body = builder.add_block(inner.root());
        auto& one = builder.add_constant(body, "1", index);
        auto& write = builder.add_tasklet(body, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(body, one, write, "_in", {});
        builder.add_computational_memlet(
            body, write, "_out", builder.add_access(body, "out"), {symbolic::add(offset, i)}, pointer
        );
        auto& after = builder.add_block(outer->root());
        auto& copy = builder.add_tasklet(after, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(after, builder.add_access(after, "i"), copy, "_in", {});
        builder.add_computational_memlet(after, copy, "_out", builder.add_access(after, "out"), {offset}, pointer);
    }
};

} // namespace

/**
 * Tiles of 100 rows of [1, 399), each with a halo of 16 rows clipped to the rows: the first and the last tile clip,
 * the two in between do not.
 *
 *   map k = 1; k < 399; k += 100:
 *     for i = max(1, k - 16); i < 399 && i < k + 116: A[i] = 1.0
 */
TEST(MapPiecesTest, EdgeTilesOfAClippedHaloAreTheirOwnPieces) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    types::Scalar index(types::PrimitiveType::Int64);
    builder.add_container("k", index);
    builder.add_container("i", index);
    types::Scalar element(types::PrimitiveType::Float);
    builder.add_container("A", types::Pointer(), true);
    auto k = symbolic::symbol("k");
    auto i = symbolic::symbol("i");
    auto& tiles = builder.add_map(
        builder.subject().root(),
        k,
        symbolic::Lt(k, symbolic::integer(399)),
        symbolic::one(),
        symbolic::add(k, symbolic::integer(100)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& rows = builder.add_for(
        tiles.root(),
        i,
        symbolic::And(symbolic::Lt(i, symbolic::integer(399)), symbolic::Lt(i, symbolic::add(k, symbolic::integer(116)))),
        symbolic::max(symbolic::one(), symbolic::sub(k, symbolic::integer(16))),
        symbolic::add(i, symbolic::one())
    );
    auto& block = builder.add_block(rows.root());
    auto& one = builder.add_constant(block, "1.0", element);
    auto& a = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, one, tasklet, "_in", {});
    builder.add_computational_memlet(block, tasklet, "_out", a, {i}, types::Pointer(element));

    analysis::AnalysisManager analysis_manager(builder.subject());
    loops::transformations::MapPieces pieces(tiles);
    ASSERT_TRUE(pieces.can_be_applied(builder, analysis_manager));
    EXPECT_EQ(pieces.pieces(), 3);
    pieces.apply(builder, analysis_manager);

    ASSERT_EQ(tiles.root().size(), 1);
    auto* branches = dynamic_cast<structured_control_flow::IfElse*>(&tiles.root().at(0));
    ASSERT_NE(branches, nullptr);
    ASSERT_EQ(branches->size(), 3);
    // Per piece: its loop's init and bound, without min or max; the edge pieces, one tile each, at their tile.
    std::vector<std::pair<symbolic::Expression, symbolic::Expression>> expected = {
        {symbolic::one(), symbolic::integer(117)},
        {symbolic::sub(k, symbolic::integer(16)), symbolic::add(k, symbolic::integer(116))},
        {symbolic::integer(285), symbolic::integer(399)},
    };
    for (size_t p = 0; p < 3; ++p) {
        auto& body = branches->at(p).first;
        auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&body.at(0));
        ASSERT_NE(loop, nullptr);
        EXPECT_TRUE(symbolic::eq(loop->init(), expected[p].first)) << loop->init()->__str__();
        EXPECT_TRUE(symbolic::eq(loop->condition(), symbolic::Lt(loop->indvar(), expected[p].second)))
            << loop->condition()->__str__();
    }
}

TEST(MapPiecesTest, KeepsNonredundantConditionsWhenSpecializingBounds) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    types::Scalar index(types::PrimitiveType::Int64);
    builder.add_container("k", index);
    builder.add_container("i", index);
    auto k = symbolic::symbol("k");
    auto i = symbolic::symbol("i");
    auto& tiles = builder.add_map(
        builder.subject().root(),
        k,
        symbolic::Lt(k, symbolic::integer(4)),
        symbolic::zero(),
        symbolic::add(k, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto condition = symbolic::
        And(symbolic::Ge(i, symbolic::one()),
            symbolic::Lt(i, symbolic::min(symbolic::integer(4), symbolic::add(k, symbolic::integer(2)))));
    auto& loop = builder.add_for(tiles.root(), i, condition, symbolic::zero(), symbolic::add(i, symbolic::one()));
    builder.add_block(loop.root());
    analysis::AnalysisManager analysis_manager(builder.subject());
    loops::transformations::MapPieces pieces(tiles);
    ASSERT_TRUE(pieces.can_be_applied(builder, analysis_manager));
    auto ranges = pieces.ranges();
    pieces.apply(builder, analysis_manager);

    auto* branches = dynamic_cast<structured_control_flow::IfElse*>(&tiles.root().at(0));
    ASSERT_NE(branches, nullptr);
    ASSERT_EQ(branches->size(), ranges.size());
    for (size_t p = 0; p < ranges.size(); ++p) {
        auto* specialized = dynamic_cast<structured_control_flow::StructuredLoop*>(&branches->at(p).first.at(0));
        ASSERT_NE(specialized, nullptr);
        for (auto kv = ranges[p].first; kv < ranges[p].second; ++kv) {
            for (int64_t iv = 0; iv < 7; ++iv) {
                auto expected = symbolic::subs(condition, {{k, symbolic::integer(kv)}, {i, symbolic::integer(iv)}});
                auto actual = symbolic::subs(
                    specialized->condition(),
                    {{k, symbolic::integer(kv)}, {specialized->indvar(), symbolic::integer(iv)}}
                );
                EXPECT_TRUE(symbolic::eq(actual, expected)) << "k=" << kv << " i=" << iv;
            }
        }
    }
}

TEST(MapPiecesTest, KeepsLowerGuardWhenItsParameterChangesInTheLoop) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    types::Scalar index(types::PrimitiveType::Int64);
    builder.add_container("k", index);
    builder.add_container("i", index);
    builder.add_container("n", index, true);
    auto k = symbolic::symbol("k");
    auto i = symbolic::symbol("i");
    auto n = symbolic::symbol("n");
    auto& tiles = builder.add_map(
        builder.subject().root(),
        k,
        symbolic::Lt(k, symbolic::integer(4)),
        symbolic::zero(),
        symbolic::add(k, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto condition = symbolic::
        And(symbolic::Ge(i, n),
            symbolic::Lt(i, symbolic::min(symbolic::integer(10), symbolic::add(k, symbolic::integer(8)))));
    auto& inner = builder.add_for(tiles.root(), i, condition, n, symbolic::add(i, symbolic::one()));
    ASSERT_FALSE(inner.canonical_bound().is_null());
    builder.add_assignments(inner.root(), {{n, symbolic::add(n, symbolic::integer(2))}});
    analysis::AnalysisManager analysis_manager(builder.subject());
    loops::transformations::MapPieces pieces(tiles);
    ASSERT_TRUE(pieces.can_be_applied(builder, analysis_manager));
    auto ranges = pieces.ranges();
    pieces.apply(builder, analysis_manager);

    auto* branches = dynamic_cast<structured_control_flow::IfElse*>(&tiles.root().at(0));
    ASSERT_NE(branches, nullptr);
    for (size_t p = 0; p < ranges.size(); ++p) {
        auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&branches->at(p).first.at(0));
        ASSERT_NE(loop, nullptr);
        auto actual = symbolic::subs(
            loop->condition(),
            {{k, symbolic::integer(ranges[p].first)}, {loop->indvar(), symbolic::integer(2)}, {n, symbolic::integer(3)}}
        );
        EXPECT_TRUE(symbolic::is_false(actual));
    }
}

TEST(MapPiecesTest, ShiftedNestedMapRestoresItsInductionVariable) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    types::Scalar index(types::PrimitiveType::Int64);
    builder.add_container("k", index);
    builder.add_container("i", index);
    builder.add_container("seen", index, true);
    auto k = symbolic::symbol("k");
    auto i = symbolic::symbol("i");
    auto& tiles = builder.add_map(
        builder.subject().root(),
        k,
        symbolic::Lt(k, symbolic::integer(4)),
        symbolic::zero(),
        symbolic::add(k, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& inner = builder.add_map(
        tiles.root(),
        i,
        symbolic::Lt(i, symbolic::integer(9)),
        symbolic::max(symbolic::integer(2), symbolic::add(k, symbolic::one())),
        symbolic::add(i, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    builder.add_block(inner.root());
    builder.add_assignments(tiles.root(), {{symbolic::symbol("seen"), i}});
    analysis::AnalysisManager analysis_manager(builder.subject());
    loops::transformations::MapPieces pieces(tiles);
    ASSERT_TRUE(pieces.can_be_applied(builder, analysis_manager));
    pieces.apply(builder, analysis_manager);

    auto* branches = dynamic_cast<structured_control_flow::IfElse*>(&tiles.root().at(0));
    ASSERT_NE(branches, nullptr);
    for (size_t p = 0; p < branches->size(); ++p) {
        auto& body = branches->at(p).first;
        auto* shifted = dynamic_cast<structured_control_flow::Map*>(&body.at(0));
        ASSERT_NE(shifted, nullptr);
        EXPECT_TRUE(symbolic::eq(shifted->init(), symbolic::zero()));
        auto* first = dynamic_cast<structured_control_flow::AssignmentBlock*>(&shifted->root().at(0));
        auto* restore = dynamic_cast<structured_control_flow::AssignmentBlock*>(&body.at(1));
        ASSERT_NE(first, nullptr);
        ASSERT_NE(restore, nullptr);
        ASSERT_EQ(first->assignments().size(), 1);
        ASSERT_TRUE(restore->assignments().count(shifted->indvar()));
        EXPECT_TRUE(symbolic::eq(restore->assignments().at(shifted->indvar()), first->assignments().begin()->second));
    }
}

TEST(MapPiecesTest, TransformedMapsExecuteLikeOriginalIncludingEmptyInnerMaps) {
    PieceProgram original;
    auto before = reinterpret_cast<void (*)(int64_t*)>(test::compile_and_load(original.builder));
    PieceProgram transformed;
    analysis::AnalysisManager analysis_manager(transformed.builder.subject());
    loops::transformations::MapPieces pieces(*transformed.outer);
    ASSERT_TRUE(pieces.can_be_applied(transformed.builder, analysis_manager));
    pieces.apply(transformed.builder, analysis_manager);
    auto after = reinterpret_cast<void (*)(int64_t*)>(test::compile_and_load(transformed.builder));
    int64_t expected[60] = {};
    int64_t actual[60] = {};
    before(expected);
    after(actual);
    for (size_t i = 0; i < 60; ++i) {
        EXPECT_EQ(actual[i], expected[i]) << "index=" << i;
    }
    EXPECT_EQ(expected[50], 6);
}

TEST(MapPiecesTest, DoesNotShiftWhenInitializerChangesInTheBody) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    types::Scalar index(types::PrimitiveType::Int64);
    builder.add_container("k", index);
    builder.add_container("i", index);
    builder.add_container("n", index);
    auto k = symbolic::symbol("k");
    auto i = symbolic::symbol("i");
    auto n = symbolic::symbol("n");
    auto& tiles = builder.add_map(
        builder.subject().root(),
        k,
        symbolic::Lt(k, symbolic::integer(4)),
        symbolic::zero(),
        symbolic::add(k, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& inner = builder.add_map(
        tiles.root(),
        i,
        symbolic::Lt(i, symbolic::integer(20)),
        symbolic::add(n, symbolic::max(symbolic::integer(2), k)),
        symbolic::add(i, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    builder.add_assignments(inner.root(), {{n, symbolic::add(n, symbolic::one())}});
    analysis::AnalysisManager analysis_manager(builder.subject());
    loops::transformations::MapPieces pieces(tiles);
    ASSERT_TRUE(pieces.can_be_applied(builder, analysis_manager));
    pieces.apply(builder, analysis_manager);

    auto* branches = dynamic_cast<structured_control_flow::IfElse*>(&tiles.root().at(0));
    ASSERT_NE(branches, nullptr);
    for (size_t p = 0; p < branches->size(); ++p) {
        auto* map = dynamic_cast<structured_control_flow::Map*>(&branches->at(p).first.at(0));
        ASSERT_NE(map, nullptr);
        EXPECT_FALSE(symbolic::eq(map->init(), symbolic::zero()));
    }
}

TEST(MapPiecesTest, RejectsWritesToOuterCounter) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    types::Scalar index(types::PrimitiveType::Int64);
    builder.add_container("k", index);
    builder.add_container("i", index);
    auto k = symbolic::symbol("k");
    auto i = symbolic::symbol("i");
    auto& tiles = builder.add_map(
        builder.subject().root(),
        k,
        symbolic::Lt(k, symbolic::integer(4)),
        symbolic::zero(),
        symbolic::add(k, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& inner = builder.add_for(
        tiles.root(),
        i,
        symbolic::Lt(i, symbolic::integer(10)),
        symbolic::max(symbolic::one(), k),
        symbolic::add(i, symbolic::one())
    );
    builder.add_assignments(inner.root(), {{k, symbolic::add(k, symbolic::one())}});
    analysis::AnalysisManager analysis_manager(builder.subject());
    loops::transformations::MapPieces pieces(tiles);
    EXPECT_FALSE(pieces.can_be_applied(builder, analysis_manager));
}
