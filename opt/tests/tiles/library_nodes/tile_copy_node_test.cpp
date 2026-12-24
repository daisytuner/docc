#include <gtest/gtest.h>

#include <set>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/codegen/language_extensions/c_language_extension.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/passes/dataflow/dead_data_elimination.h"
#include "sdfg/serializer/json_serializer.h"
#include "sdfg/targets/cuda/codegen/cuda_language_extension.h"
#include "sdfg/targets/cuda/tiles/tile_copy_node.h"
#include "sdfg/targets/rocm/codegen/rocm_language_extension.h"
#include "sdfg/targets/rocm/tiles/tile_copy_node.h"
#include "sdfg/tiles/layout.h"
#include "sdfg/tiles/library_nodes/tile_copy_node.h"
#include "sdfg/tiles/tiled_copy.h"
#include "sdfg/tiles/transformations/tile_guard_normalization.h"
#include "sdfg/types/array.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"

using namespace sdfg;

namespace {
builder::StructuredSDFGBuilder make_builder() {
    return builder::StructuredSDFGBuilder("tile_copy_test", FunctionType_CPU);
}

inline data_flow::ImplementationType ImplementationType_DUMMY{"DUMMY"};

tiles::TiledCopy make_plan() {
    tiles::TiledCopy plan;
    // src carries a free symbol `i` in its offset (the per-copy base address).
    plan.src = tiles::Layout({symbolic::integer(4)}, {symbolic::integer(1)}, symbolic::symbol("i"));
    plan.dst = tiles::Layout({symbolic::integer(4)}, {symbolic::integer(1)}, symbolic::integer(0));
    plan.atom = tiles::CopyAtom::CpAsync;
    return plan;
}
} // namespace

TEST(TileCopyNodeTest, ConstructAndProperties) {
    auto builder = make_builder();
    auto& block = builder.add_block(builder.subject().root());
    auto& node = static_cast<tiles::TileCopyNode&>(builder.add_library_node<tiles::TileCopyNode>(
        block, DebugInfo(), ImplementationType_DUMMY, make_plan(), tiles::CopyDirection::In, 16
    ));
    EXPECT_EQ(node.code().value(), "tile_copy");
    EXPECT_EQ(node.bytes(), 16u);
    EXPECT_EQ(node.atom(), tiles::CopyAtom::CpAsync);
    EXPECT_EQ(node.direction(), tiles::CopyDirection::In);
    EXPECT_EQ(node.inputs().size(), 2u); // {_dst, _src}
    EXPECT_EQ(node.outputs().size(), 0u);
}

TEST(TileCopyNodeTest, SymbolsReportsPlanFreeSymbols) {
    auto builder = make_builder();
    auto& block = builder.add_block(builder.subject().root());
    auto& node = static_cast<tiles::TileCopyNode&>(builder.add_library_node<tiles::TileCopyNode>(
        block, DebugInfo(), ImplementationType_DUMMY, make_plan(), tiles::CopyDirection::In, 16
    ));
    auto syms = node.symbols();
    EXPECT_TRUE(syms.count(symbolic::symbol("i")) == 1);
}

TEST(TileCopyNodeTest, ReplaceRewritesPlanOffset) {
    auto builder = make_builder();
    auto& block = builder.add_block(builder.subject().root());
    auto& node = static_cast<tiles::TileCopyNode&>(builder.add_library_node<tiles::TileCopyNode>(
        block, DebugInfo(), ImplementationType_DUMMY, make_plan(), tiles::CopyDirection::In, 16
    ));
    node.replace(symbolic::symbol("i"), symbolic::symbol("j"));
    auto syms = node.symbols();
    EXPECT_TRUE(syms.count(symbolic::symbol("i")) == 0);
    EXPECT_TRUE(syms.count(symbolic::symbol("j")) == 1);
    EXPECT_TRUE(symbolic::eq(node.plan().src.offset(), symbolic::symbol("j")));
}

TEST(TileCopyNodeTest, Clone) {
    auto builder = make_builder();
    auto& block = builder.add_block(builder.subject().root());
    auto& node = static_cast<tiles::TileCopyNode&>(builder.add_library_node<tiles::TileCopyNode>(
        block, DebugInfo(), ImplementationType_DUMMY, make_plan(), tiles::CopyDirection::Out, 8
    ));
    auto cloned = node.clone(node.element_id(), node.vertex(), node.get_parent());
    auto* clone = dynamic_cast<tiles::TileCopyNode*>(cloned.get());
    ASSERT_NE(clone, nullptr);
    EXPECT_EQ(clone->bytes(), 8u);
    EXPECT_EQ(clone->direction(), tiles::CopyDirection::Out);
    EXPECT_TRUE(symbolic::eq(clone->plan().src.offset(), symbolic::symbol("i")));
}

TEST(TileCopyNodeTest, SerializeRoundTrip) {
    auto builder = make_builder();
    auto& block = builder.add_block(builder.subject().root());
    builder.add_library_node<
        tiles::TileCopyNode>(block, DebugInfo(), ImplementationType_DUMMY, make_plan(), tiles::CopyDirection::In, 16);

    serializer::JSONSerializer serializer;
    auto j = serializer.serialize(builder.subject());
    auto restored = serializer.deserialize(j);

    auto& rblock = static_cast<structured_control_flow::Block&>(restored->root().at(0));
    size_t n = 0;
    for (auto& n_ : rblock.dataflow().nodes()) {
        if (auto* c = dynamic_cast<tiles::TileCopyNode*>(&n_)) {
            n++;
            EXPECT_EQ(c->bytes(), 16u);
            EXPECT_EQ(c->atom(), tiles::CopyAtom::CpAsync);
            EXPECT_EQ(c->direction(), tiles::CopyDirection::In);
            EXPECT_TRUE(symbolic::eq(c->plan().src.offset(), symbolic::symbol("i")));
            EXPECT_EQ(c->plan().src.dims(), 1);
        }
    }
    EXPECT_EQ(n, 1u);
}

TEST(TileCopyNodeTest, ReferenceDispatcherEmitsSequentialLoop) {
    auto builder = make_builder();
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    types::Array buf_type(elem, symbolic::integer(4));
    builder.add_container("g", ptr);
    builder.add_container("buf", buf_type);

    auto& block = builder.add_block(builder.subject().root());
    auto& g = builder.add_access(block, "g");
    auto& buf = builder.add_access(block, "buf");
    // src = global geometry (offset c), dst = buffer geometry (offset c); direction In
    // wires _dst<-buf, _src<-g.
    tiles::TiledCopy plan;
    plan.src = tiles::Layout({symbolic::integer(4)}, {symbolic::integer(1)}, symbolic::integer(0));
    plan.dst = tiles::Layout({symbolic::integer(4)}, {symbolic::integer(1)}, symbolic::integer(0));
    plan.atom = tiles::CopyAtom::ScalarSync;
    auto& node = static_cast<tiles::TileCopyNode&>(builder.add_library_node<tiles::TileCopyNode>(
        block, DebugInfo(), data_flow::ImplementationType_NONE, plan, tiles::CopyDirection::In, 4
    ));
    builder.add_computational_memlet(block, buf, node, "_dst", {}, ptr);
    builder.add_computational_memlet(block, g, node, "_src", {}, ptr);

    codegen::CLanguageExtension le(builder.subject());
    sdfg::analysis::AnalysisManager analysis_manager(builder.subject());
    tiles::TileCopyNodeDispatcher dispatcher(le, builder.subject(), analysis_manager, block.dataflow(), node);
    codegen::PrettyPrinter stream, globals;
    codegen::CodeSnippetFactory snippets;
    dispatcher.dispatch(stream, globals, snippets);

    const std::string code = stream.str();
    EXPECT_NE(code.find("for (long long __tc_i0 = 0; __tc_i0 < 4; ++__tc_i0)"), std::string::npos) << code;
    EXPECT_NE(code.find("] = ((float *)"), std::string::npos) << code;
}

TEST(TileCopyNodeTest, MultiDimRowMajorAddressing) {
    // A 2x3 tile whose source has a non-dense row stride (10) distinguishes
    // row-major from colex delinearization; the buffer is dense (stride 3,1).
    auto builder = make_builder();
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("g", ptr);
    builder.add_container("buf", types::Array(elem, symbolic::integer(6)));

    auto& block = builder.add_block(builder.subject().root());
    auto& g = builder.add_access(block, "g");
    auto& buf = builder.add_access(block, "buf");
    tiles::TiledCopy plan;
    plan.src = tiles::Layout(
        {symbolic::integer(2), symbolic::integer(3)},
        {symbolic::integer(10), symbolic::integer(1)},
        symbolic::integer(0)
    );
    plan.dst = tiles::Layout(
        {symbolic::integer(2), symbolic::integer(3)}, {symbolic::integer(3), symbolic::integer(1)}, symbolic::integer(0)
    );
    plan.atom = tiles::CopyAtom::ScalarSync;
    auto& node = static_cast<tiles::TileCopyNode&>(builder.add_library_node<tiles::TileCopyNode>(
        block, DebugInfo(), data_flow::ImplementationType_NONE, plan, tiles::CopyDirection::In, 4
    ));
    builder.add_computational_memlet(block, buf, node, "_dst", {}, ptr);
    builder.add_computational_memlet(block, g, node, "_src", {}, ptr);

    codegen::CLanguageExtension le(builder.subject());
    sdfg::analysis::AnalysisManager analysis_manager(builder.subject());
    tiles::TileCopyNodeDispatcher dispatcher(le, builder.subject(), analysis_manager, block.dataflow(), node);
    codegen::PrettyPrinter stream, globals;
    codegen::CodeSnippetFactory snippets;
    dispatcher.dispatch(stream, globals, snippets);

    const std::string code = stream.str();
    // Nested per-mode loops with clean per-axis indices (no idiv/imod).
    EXPECT_NE(code.find("for (long long __tc_i0 = 0; __tc_i0 < 2; ++__tc_i0)"), std::string::npos) << code;
    EXPECT_NE(code.find("for (long long __tc_i1 = 0; __tc_i1 < 3; ++__tc_i1)"), std::string::npos) << code;
    // Row-major: the outer coord (the row of the 2x3 tile) is scaled by the src row
    // stride 10; the source address is affine in the loop indices.
    EXPECT_NE(code.find("10*"), std::string::npos) << code;
}

TEST(TileCopyNodeTest, ReferenceDispatcherEmitsBoundaryGuard) {
    auto builder = make_builder();
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("g", ptr);
    builder.add_container("buf", types::Array(elem, symbolic::integer(4)));

    auto& block = builder.add_block(builder.subject().root());
    auto& g = builder.add_access(block, "g");
    auto& buf = builder.add_access(block, "buf");
    tiles::TiledCopy plan;
    plan.src = tiles::Layout({symbolic::integer(4)}, {symbolic::integer(1)}, symbolic::integer(0));
    plan.dst = tiles::Layout({symbolic::integer(4)}, {symbolic::integer(1)}, symbolic::integer(0));
    plan.atom = tiles::CopyAtom::ScalarSync;
    // Skip elements whose tile coordinate exceeds a ragged bound (coord <= 2).
    tiles::TileGuard guard;
    guard.tile_sizes = {symbolic::integer(4)};
    guard.dims.push_back({0, symbolic::integer(0), symbolic::integer(2)});
    auto& node = static_cast<tiles::TileCopyNode&>(builder.add_library_node<tiles::TileCopyNode>(
        block, DebugInfo(), data_flow::ImplementationType_NONE, plan, tiles::CopyDirection::In, 4, guard
    ));
    builder.add_computational_memlet(block, buf, node, "_dst", {}, ptr);
    builder.add_computational_memlet(block, g, node, "_src", {}, ptr);

    codegen::CLanguageExtension le(builder.subject());
    sdfg::analysis::AnalysisManager analysis_manager(builder.subject());
    tiles::TileCopyNodeDispatcher dispatcher(le, builder.subject(), analysis_manager, block.dataflow(), node);
    codegen::PrettyPrinter stream, globals;
    codegen::CodeSnippetFactory snippets;
    dispatcher.dispatch(stream, globals, snippets);

    const std::string code = stream.str();
    EXPECT_NE(code.find("if ("), std::string::npos) << code;
    EXPECT_NE(code.find("__tc_i0 <= 2"), std::string::npos) << code;
    // A ragged copy-in zero-fills the over-approximated buffer elements.
    EXPECT_NE(code.find("else"), std::string::npos) << code;
    EXPECT_NE(code.find("(0)"), std::string::npos) << code;
}

namespace {
// A guarded 1-D float copy of a 48-tile with bound `max`, dispatched through the cooperative CUDA (or ROCm) path.
std::string dispatch_guarded_cooperative(
    tiles::CopyDirection direction, size_t bytes, tiles::CopyAtom atom, bool rocm_target = false
) {
    auto builder = make_builder();
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("g", ptr);
    builder.add_container("buf", types::Array(elem, symbolic::integer(48)));
    auto& block = builder.add_block(builder.subject().root());
    auto& g = builder.add_access(block, "g");
    auto& buf = builder.add_access(block, "buf");
    tiles::TiledCopy plan;
    plan.src = tiles::Layout({symbolic::integer(48)}, {symbolic::integer(1)}, symbolic::integer(0));
    plan.dst = tiles::Layout({symbolic::integer(48)}, {symbolic::integer(1)}, symbolic::integer(0));
    plan.atom = atom;
    tiles::TileGuard guard;
    guard.tile_sizes = {symbolic::integer(48)};
    guard.dims.push_back({0, symbolic::integer(0), symbolic::integer(39)});
    auto& node = static_cast<tiles::TileCopyNode&>(builder.add_library_node<tiles::TileCopyNode>(
        block,
        DebugInfo(),
        data_flow::ImplementationType_NONE,
        plan,
        direction,
        bytes,
        guard,
        std::vector<int>{},
        symbolic::integer(32)
    ));
    builder.add_computational_memlet(block, buf, node, "_dst", {}, ptr);
    builder.add_computational_memlet(block, g, node, "_src", {}, ptr);

    codegen::PrettyPrinter stream, globals;
    codegen::CodeSnippetFactory snippets;
    if (rocm_target) {
        rocm::ROCMLanguageExtension le(builder.subject());
        sdfg::analysis::AnalysisManager analysis_manager(builder.subject());
        rocm::tiles::TileCopyNodeDispatcher dispatcher(le, builder.subject(), analysis_manager, block.dataflow(), node);
        dispatcher.dispatch(stream, globals, snippets);
    } else {
        cuda::CUDALanguageExtension le(builder.subject());
        sdfg::analysis::AnalysisManager analysis_manager(builder.subject());
        cuda::tiles::TileCopyNodeDispatcher dispatcher(le, builder.subject(), analysis_manager, block.dataflow(), node);
        dispatcher.dispatch(stream, globals, snippets);
    }
    return stream.str();
}
} // namespace

TEST(TileCopyNodeTest, CooperativeRaggedCopyInZeroFillsBranchFree) {
    // Out-of-bounds lanes read zero without a select on the loaded value (which would force a wait right after the
    // load and serialize register-staged prefetches): CUDA uses a predicated load into a zero-initialized value,
    // ROCm a CDNA buffer load whose out-of-range offset the hardware returns as zero (predicated load otherwise).
    const std::pair<size_t, tiles::CopyAtom> cases[] = {
        {4, tiles::CopyAtom::ScalarSync},
        {16, tiles::CopyAtom::VectorSync},
    };
    for (bool rocm_target : {false, true}) {
        for (const auto& [bytes, atom] : cases) {
            const auto code = dispatch_guarded_cooperative(tiles::CopyDirection::In, bytes, atom, rocm_target);
            EXPECT_NE(code.find("const bool __tc_ok = "), std::string::npos) << code;
            EXPECT_NE(code.find("{}; if (__tc_ok) { "), std::string::npos) << code;
            EXPECT_EQ(code.find("__tc_ok ? __tc"), std::string::npos) << code;
            EXPECT_EQ(code.find("if (!__tc_ok)"), std::string::npos) << code;
            const bool buffer_load = code.find("__builtin_amdgcn_raw_buffer_load_b") != std::string::npos;
            EXPECT_EQ(buffer_load, rocm_target) << code;
            if (rocm_target) {
                EXPECT_NE(code.find("#else"), std::string::npos) << code;
                EXPECT_NE(code.find(": (int) 0x80000000"), std::string::npos) << code;
            }
        }
    }
}

TEST(TileCopyNodeTest, CooperativeRaggedCopyOutSkipsOutOfBounds) {
    const auto code = dispatch_guarded_cooperative(tiles::CopyDirection::Out, 4, tiles::CopyAtom::ScalarSync);
    EXPECT_EQ(code.find("__tc_ok"), std::string::npos) << code;
    EXPECT_NE(code.find("if ("), std::string::npos) << code;
    EXPECT_EQ(code.find("static_cast<float>(0)"), std::string::npos) << code;
}

TEST(TileCopyNodeTest, SimplifyTileBoundDropsNonBindingAndDominatedArgs) {
    auto b = symbolic::symbol("b");
    auto size = symbolic::integer(64);
    auto n1 = symbolic::integer(999);
    // max(min(999, b + 47), min(999, b + 63)) over the 64-tile at b: the b + 63 term never binds and the
    // b + 47 alternative is dominated, leaving the global bound.
    auto max = symbolic::
        max(symbolic::min(n1, symbolic::add(b, symbolic::integer(47))),
            symbolic::min(n1, symbolic::add(b, symbolic::integer(63))));
    EXPECT_TRUE(symbolic::eq(tiles::simplify_tile_bound(max, b, size), n1));

    // A bound below the tile's last coordinate is kept.
    auto tight = symbolic::min(n1, symbolic::add(b, symbolic::integer(31)));
    EXPECT_TRUE(symbolic::eq(tiles::simplify_tile_bound(tight, b, size), tight));

    // Plain bounds pass through.
    EXPECT_TRUE(symbolic::eq(tiles::simplify_tile_bound(n1, b, size), n1));
}

TEST(TileCopyNodeTest, GuardSimplifyRewritesDims) {
    auto b = symbolic::symbol("b");
    tiles::TileGuard guard;
    guard.tile_sizes = {symbolic::integer(64)};
    guard.dims.push_back({0, b, symbolic::min(symbolic::integer(999), symbolic::add(b, symbolic::integer(63)))});
    EXPECT_TRUE(guard.simplify());
    ASSERT_EQ(guard.dims.size(), 1u);
    EXPECT_TRUE(symbolic::eq(guard.dims[0].max, symbolic::integer(999)));
    EXPECT_FALSE(guard.simplify());
}

TEST(TileCopyNodeTest, GuardSurvivesReplaceAndRoundTrip) {
    auto builder = make_builder();
    auto& block = builder.add_block(builder.subject().root());
    tiles::TileGuard guard;
    guard.tile_sizes = {symbolic::integer(4)};
    guard.dims.push_back({0, symbolic::symbol("i"), symbolic::integer(7)}); // base carries `i`
    auto& node = static_cast<tiles::TileCopyNode&>(builder.add_library_node<tiles::TileCopyNode>(
        block, DebugInfo(), ImplementationType_DUMMY, make_plan(), tiles::CopyDirection::In, 16, guard
    ));
    // `i` appears in both the plan offset and the guard.
    EXPECT_TRUE(node.symbols().count(symbolic::symbol("i")) == 1);
    node.replace(symbolic::symbol("i"), symbolic::symbol("j"));
    ASSERT_EQ(node.guard().dims.size(), 1u);
    EXPECT_TRUE(symbolic::eq(node.guard().dims[0].base, symbolic::symbol("j")));
    EXPECT_TRUE(symbolic::eq(node.guard().dims[0].max, symbolic::integer(7)));

    serializer::JSONSerializer serializer;
    auto j = serializer.serialize(builder.subject());
    auto restored = serializer.deserialize(j);
    auto& rblock = static_cast<structured_control_flow::Block&>(restored->root().at(0));
    for (auto& n_ : rblock.dataflow().nodes()) {
        if (auto* c = dynamic_cast<tiles::TileCopyNode*>(&n_)) {
            ASSERT_EQ(c->guard().dims.size(), 1u);
            EXPECT_TRUE(symbolic::eq(c->guard().dims[0].base, symbolic::symbol("j")));
            EXPECT_TRUE(symbolic::eq(c->guard().dims[0].max, symbolic::integer(7)));
        }
    }
}

TEST(TileCopyNodeTest, OnlyAnUnguardedCopyWritesEveryElement) {
    auto builder = make_builder();
    auto& block = builder.add_block(builder.subject().root());
    tiles::TileGuard guard;
    guard.tile_sizes = {symbolic::integer(4)};
    guard.dims.push_back({0, symbolic::symbol("i"), symbolic::integer(7)});
    auto& unguarded = builder.add_library_node<
        tiles::TileCopyNode>(block, DebugInfo(), ImplementationType_DUMMY, make_plan(), tiles::CopyDirection::In, 16);
    auto& guarded = builder.add_library_node<tiles::TileCopyNode>(
        block, DebugInfo(), ImplementationType_DUMMY, make_plan(), tiles::CopyDirection::In, 16, guard
    );
    auto unguarded_dst = unguarded.pointer_access_type(0);
    EXPECT_TRUE(unguarded_dst->access_write_pattern()->every_element_accessed());
    auto guarded_dst = guarded.pointer_access_type(0);
    EXPECT_FALSE(guarded_dst->may_contain_reads());
    ASSERT_NE(guarded_dst->access_write_pattern(), nullptr);
    EXPECT_FALSE(guarded_dst->access_write_pattern()->every_element_accessed());
    EXPECT_NE(guarded_dst->access_write_pattern()->layout(), nullptr);
}

// A column-major [k=8][n=4] tile: k is unit-stride, so it becomes the last (lane-fastest) dim.
TEST(TileCopyNodeTest, CoalesceSweepOrderMovesUnitStrideDimLast) {
    auto s = [](int v) {
        return symbolic::integer(v);
    };
    auto b = symbolic::symbol("b");
    auto M = symbolic::symbol("M");
    tiles::TiledCopy plan;
    plan.src = tiles::Layout({s(8), s(4)}, {s(1), s(1024)}, symbolic::symbol("o"));
    plan.dst = tiles::Layout({s(8), s(4)}, {s(1), s(12)}, s(0));
    tiles::TileGuard guard;
    guard.tile_sizes = {s(8), s(4)};
    guard.dims.push_back({1, b, M});

    auto element = [&](const symbolic::MultiExpression& c) {
        return std::make_pair(plan.src.resolve_element(c, false), plan.dst.resolve_element(c, false));
    };
    auto before = element({s(5), s(3)});
    auto pred_before = guard.predicate(symbolic::MultiExpression{s(5), s(3)});

    ASSERT_TRUE(tiles::coalesce_sweep_order(plan, guard));
    EXPECT_TRUE(symbolic::eq(plan.src.strides()[0], s(1024)));
    EXPECT_TRUE(symbolic::eq(plan.src.strides()[1], s(1)));
    EXPECT_TRUE(symbolic::eq(plan.dst.strides()[0], s(12)));
    EXPECT_TRUE(symbolic::eq(plan.dst.strides()[1], s(1)));
    EXPECT_TRUE(symbolic::eq(plan.src.shape()[0], s(4)));
    EXPECT_TRUE(symbolic::eq(plan.src.shape()[1], s(8)));
    EXPECT_TRUE(symbolic::eq(plan.src.offset(), symbolic::symbol("o")));
    ASSERT_EQ(guard.dims.size(), 1u);
    EXPECT_EQ(guard.dims[0].axis, 0u);
    EXPECT_TRUE(symbolic::eq(guard.tile_sizes[0], s(4)));

    // The same element maps to the same global/buffer addresses and the same guard.
    auto after = element({s(3), s(5)});
    EXPECT_TRUE(symbolic::eq(before.first, after.first));
    EXPECT_TRUE(symbolic::eq(before.second, after.second));
    EXPECT_TRUE(symbolic::eq(pred_before, guard.predicate(symbolic::MultiExpression{s(3), s(5)})));

    // Already coalesced: a second call is a no-op.
    EXPECT_FALSE(tiles::coalesce_sweep_order(plan, guard));
}

// A ragged boundary dim discharges once assumptions bound its worst case in range.
TEST(TileCopyNodeTest, NormalizeGuardDischargesProvenFullDim) {
    auto builder = make_builder();
    auto& block = builder.add_block(builder.subject().root());
    auto b = symbolic::symbol("b");
    auto M = symbolic::symbol("M");
    tiles::TileGuard guard;
    guard.tile_sizes = {symbolic::integer(4)};
    guard.dims.push_back({0, b, M}); // b + coord <= M, worst case b + 3
    auto& node = static_cast<tiles::TileCopyNode&>(builder.add_library_node<tiles::TileCopyNode>(
        block, DebugInfo(), ImplementationType_DUMMY, make_plan(), tiles::CopyDirection::In, 16, guard
    ));
    ASSERT_FALSE(node.guard().trivial());

    // Under b <= M - 3, the worst-case element b + 3 <= M, so the dim is redundant.
    symbolic::Assumptions assums;
    symbolic::Assumption ab(SymEngine::rcp_static_cast<const SymEngine::Symbol>(b));
    ab.add_lower_bound(symbolic::integer(0));
    ab.tight_lower_bound(symbolic::integer(0));
    ab.add_upper_bound(symbolic::sub(M, symbolic::integer(3)));
    ab.tight_upper_bound(symbolic::sub(M, symbolic::integer(3)));
    assums.insert_or_assign(SymEngine::rcp_static_cast<const SymEngine::Symbol>(b), ab);
    symbolic::SymbolSet params;
    params.insert(SymEngine::rcp_static_cast<const SymEngine::Symbol>(M));

    EXPECT_TRUE(node.normalize_guard(params, assums));
    EXPECT_TRUE(node.guard().trivial());
}

// The normalization pass discharges a node's guard once the enclosing loop bound
// proves the tile in range — the shape loop peeling leaves for a full-tile body.
TEST(TileCopyNodeTest, GuardNormalizationPassDischargesUnderLoopBound) {
    builder::StructuredSDFGBuilder builder("tgn_loop", FunctionType_CPU);
    types::Scalar i64(types::PrimitiveType::Int64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("N", i64, true);
    builder.add_container("i", i64);
    builder.add_container("g", ptr, true);
    builder.add_container("buf", types::Array(elem, symbolic::integer(4)));

    auto i = symbolic::symbol("i");
    auto N = symbolic::symbol("N");
    // for (i = 0; i < N - 3; ++i): the body carries i <= N - 4.
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::sub(N, symbolic::integer(3))),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1))
    );
    auto& block = builder.add_block(loop.root());
    auto& g = builder.add_access(block, "g");
    auto& buf = builder.add_access(block, "buf");
    tiles::TiledCopy plan;
    plan.src = tiles::Layout({symbolic::integer(4)}, {symbolic::integer(1)}, i); // tile base i
    plan.dst = tiles::Layout({symbolic::integer(4)}, {symbolic::integer(1)}, symbolic::integer(0));
    tiles::TileGuard guard;
    guard.tile_sizes = {symbolic::integer(4)};
    guard.dims.push_back({0, i, symbolic::sub(N, symbolic::integer(1))}); // i + coord <= N - 1
    auto& node = static_cast<tiles::TileCopyNode&>(builder.add_library_node<tiles::TileCopyNode>(
        block, DebugInfo(), ImplementationType_DUMMY, plan, tiles::CopyDirection::In, 4, guard
    ));
    builder.add_computational_memlet(block, buf, node, "_dst", {}, ptr);
    builder.add_computational_memlet(block, g, node, "_src", {}, ptr);
    ASSERT_FALSE(node.guard().trivial());

    analysis::AnalysisManager am(builder.subject());
    tiles::TileGuardNormalization pass;
    EXPECT_TRUE(pass.run(builder, am));
    EXPECT_TRUE(node.guard().trivial());
}

TEST(TileCopyNodeTest, CudaCooperativeDispatcherEmitsThreadStridedLoop) {
    auto builder = make_builder();
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    types::Array buf_type(elem, symbolic::integer(64));
    builder.add_container("g", ptr);
    builder.add_container("buf", buf_type);

    auto& block = builder.add_block(builder.subject().root());
    auto& g = builder.add_access(block, "g");
    auto& buf = builder.add_access(block, "buf");
    tiles::TiledCopy plan;
    plan.src = tiles::Layout({symbolic::integer(64)}, {symbolic::integer(1)}, symbolic::integer(0));
    plan.dst = tiles::Layout({symbolic::integer(64)}, {symbolic::integer(1)}, symbolic::integer(0));
    plan.atom = tiles::CopyAtom::ScalarSync;
    auto& node = static_cast<tiles::TileCopyNode&>(builder.add_library_node<tiles::TileCopyNode>(
        block, DebugInfo(), data_flow::ImplementationType_NONE, plan, tiles::CopyDirection::In, 4
    ));
    builder.add_computational_memlet(block, buf, node, "_dst", {}, ptr);
    builder.add_computational_memlet(block, g, node, "_src", {}, ptr);

    cuda::CUDALanguageExtension le(builder.subject());
    sdfg::analysis::AnalysisManager analysis_manager(builder.subject());
    cuda::tiles::TileCopyNodeDispatcher dispatcher(le, builder.subject(), analysis_manager, block.dataflow(), node);
    codegen::PrettyPrinter stream, globals;
    codegen::CodeSnippetFactory snippets;
    dispatcher.dispatch(stream, globals, snippets);

    const std::string code = stream.str();
    EXPECT_NE(code.find("threadIdx.x + threadIdx.y * (blockDim.x)"), std::string::npos) << code;
    EXPECT_NE(code.find("for (int __tc_c = __tc_tid; __tc_c < 64; __tc_c += __tc_n)"), std::string::npos) << code;
    EXPECT_NE(code.find("] = (reinterpret_cast<float *>"), std::string::npos) << code;
}

// With a known cooperating thread count, the loop gets a fixed (unrollable) trip
// count over `__tc_i` instead of the runtime thread-strided form.
TEST(TileCopyNodeTest, CudaCooperativeDispatcherEmitsFixedCountLoopWhenThreadsKnown) {
    auto builder = make_builder();
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    types::Array buf_type(elem, symbolic::integer(64));
    builder.add_container("g", ptr);
    builder.add_container("buf", buf_type);

    auto& block = builder.add_block(builder.subject().root());
    auto& g = builder.add_access(block, "g");
    auto& buf = builder.add_access(block, "buf");
    tiles::TiledCopy plan;
    plan.src = tiles::Layout({symbolic::integer(64)}, {symbolic::integer(1)}, symbolic::integer(0));
    plan.dst = tiles::Layout({symbolic::integer(64)}, {symbolic::integer(1)}, symbolic::integer(0));
    plan.atom = tiles::CopyAtom::ScalarSync;
    // coop_threads = 32 (symbolic, folds) -> 64 elems / 32 threads = 2 iterations.
    auto& node = static_cast<tiles::TileCopyNode&>(builder.add_library_node<tiles::TileCopyNode>(
        block,
        DebugInfo(),
        data_flow::ImplementationType_NONE,
        plan,
        tiles::CopyDirection::In,
        4,
        tiles::TileGuard{},
        std::vector<int>{},
        symbolic::integer(32)
    ));
    builder.add_computational_memlet(block, buf, node, "_dst", {}, ptr);
    builder.add_computational_memlet(block, g, node, "_src", {}, ptr);

    cuda::CUDALanguageExtension le(builder.subject());
    sdfg::analysis::AnalysisManager analysis_manager(builder.subject());
    cuda::tiles::TileCopyNodeDispatcher dispatcher(le, builder.subject(), analysis_manager, block.dataflow(), node);
    codegen::PrettyPrinter stream, globals;
    codegen::CodeSnippetFactory snippets;
    dispatcher.dispatch(stream, globals, snippets);

    const std::string code = stream.str();
    EXPECT_NE(code.find("for (int __tc_i = 0; __tc_i < ((64) + (32) * 1 - 1) / ((32) * 1); __tc_i++)"), std::string::npos)
        << code;
    EXPECT_NE(code.find("__tc_c = 1 * (__tc_i * (32) + __tc_tid)"), std::string::npos) << code;
    // 64 elems split exactly over 32 threads: no bounds guard, so loads stay unconditional.
    EXPECT_EQ(code.find("if (__tc_c <"), std::string::npos) << code;
}

namespace {

// CUDA code of a 1-D fp32 cooperative copy of @p size elements over @p threads threads; @p bytes > 4 renders a
// VectorSync transfer of that width.
std::string cooperative_copy_code(
    const symbolic::Expression& size, long long threads, tiles::CopyDirection direction, size_t bytes = 4
) {
    auto builder = make_builder();
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    types::Array buf_type(elem, size);
    builder.add_container("g", ptr);
    builder.add_container("buf", buf_type);
    if (!SymEngine::is_a<SymEngine::Integer>(*size)) {
        builder.add_container("N", types::Scalar(types::PrimitiveType::Int64), true);
    }

    auto& block = builder.add_block(builder.subject().root());
    auto& g = builder.add_access(block, "g");
    auto& buf = builder.add_access(block, "buf");
    tiles::TiledCopy plan;
    plan.src = tiles::Layout({size}, {symbolic::integer(1)}, symbolic::integer(0));
    plan.dst = tiles::Layout({size}, {symbolic::integer(1)}, symbolic::integer(0));
    plan.atom = bytes > 4 ? tiles::CopyAtom::VectorSync : tiles::CopyAtom::ScalarSync;
    auto& node = static_cast<tiles::TileCopyNode&>(builder.add_library_node<tiles::TileCopyNode>(
        block,
        DebugInfo(),
        data_flow::ImplementationType_NONE,
        plan,
        direction,
        bytes,
        tiles::TileGuard{},
        std::vector<int>{},
        symbolic::integer(threads)
    ));
    if (direction == tiles::CopyDirection::In) {
        builder.add_computational_memlet(block, buf, node, "_dst", {}, ptr);
        builder.add_computational_memlet(block, g, node, "_src", {}, ptr);
    } else {
        builder.add_computational_memlet(block, g, node, "_dst", {}, ptr);
        builder.add_computational_memlet(block, buf, node, "_src", {}, ptr);
    }

    cuda::CUDALanguageExtension le(builder.subject());
    sdfg::analysis::AnalysisManager analysis_manager(builder.subject());
    cuda::tiles::TileCopyNodeDispatcher dispatcher(le, builder.subject(), analysis_manager, block.dataflow(), node);
    codegen::PrettyPrinter stream, globals;
    codegen::CodeSnippetFactory snippets;
    dispatcher.dispatch(stream, globals, snippets);
    return stream.str();
}

std::string clamp_of(long long last_transfer) {
    const std::string l = std::to_string(last_transfer);
    return "__tc_c = __tc_c < " + l + " ? __tc_c : " + l + ";";
}

} // namespace

// Base: an uneven copy-in (48 elements on 32 threads) clamps its surplus steps onto the last element instead of
// guarding them, so the copy is branch-free.
TEST(TileCopyNodeTest, CudaCooperativeCopyInUnevenSplitClampsBase) {
    const auto code = cooperative_copy_code(symbolic::integer(48), 32, tiles::CopyDirection::In);
    EXPECT_NE(code.find(clamp_of(47)), std::string::npos) << code;
    EXPECT_EQ(code.find("if (__tc_c <"), std::string::npos) << code;
}

// Step: growing the tile element by element, every uneven split clamps to the last transfer and every even split
// emits neither clamp nor guard; with 16-byte transfers the clamp lands on the last 4-element transfer.
TEST(TileCopyNodeTest, CudaCooperativeCopyInUnevenSplitClampsStep) {
    for (long long size = 33; size <= 96; ++size) {
        const auto code = cooperative_copy_code(symbolic::integer(size), 32, tiles::CopyDirection::In);
        EXPECT_EQ(code.find("if (__tc_c <"), std::string::npos) << size << "\n" << code;
        EXPECT_EQ(code.find(clamp_of(size - 1)) != std::string::npos, size % 32 != 0) << size << "\n" << code;
    }
    for (long long size = 132; size <= 256; size += 4) {
        const auto code = cooperative_copy_code(symbolic::integer(size), 32, tiles::CopyDirection::In, 16);
        EXPECT_EQ(code.find("if (__tc_c <"), std::string::npos) << size << "\n" << code;
        EXPECT_EQ(code.find(clamp_of(size - 4)) != std::string::npos, size % 128 != 0) << size << "\n" << code;
    }
}

// A copy-out must not write any element twice through a clamp: its uneven split keeps the bounds guard.
TEST(TileCopyNodeTest, CudaCooperativeCopyOutUnevenSplitKeepsGuard) {
    const auto code = cooperative_copy_code(symbolic::integer(48), 32, tiles::CopyDirection::Out);
    EXPECT_NE(code.find("if (__tc_c < 48)"), std::string::npos) << code;
    EXPECT_EQ(code.find("? __tc_c :"), std::string::npos) << code;
}

// Without a constant tile size the last transfer is unknown: the copy-in keeps the bounds guard.
TEST(TileCopyNodeTest, CudaCooperativeCopyInSymbolicSizeKeepsGuard) {
    const auto code = cooperative_copy_code(symbolic::symbol("N"), 32, tiles::CopyDirection::In);
    EXPECT_NE(code.find("if (__tc_c < N)"), std::string::npos) << code;
    EXPECT_EQ(code.find("? __tc_c :"), std::string::npos) << code;
}

TEST(TileCopyNodeTest, CudaVectorAtomEmitsWidenedTransfer) {
    auto builder = make_builder();
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("g", ptr);
    builder.add_container("buf", types::Array(elem, symbolic::integer(64)));

    auto& block = builder.add_block(builder.subject().root());
    auto& g = builder.add_access(block, "g");
    auto& buf = builder.add_access(block, "buf");
    tiles::TiledCopy plan;
    plan.src = tiles::Layout({symbolic::integer(64)}, {symbolic::integer(1)}, symbolic::integer(0));
    plan.dst = tiles::Layout({symbolic::integer(64)}, {symbolic::integer(1)}, symbolic::integer(0));
    plan.atom = tiles::CopyAtom::VectorSync;
    // float4: 16 bytes = 4 float elements per vector.
    auto& node = static_cast<tiles::TileCopyNode&>(builder.add_library_node<tiles::TileCopyNode>(
        block, DebugInfo(), data_flow::ImplementationType_NONE, plan, tiles::CopyDirection::In, 16
    ));
    builder.add_computational_memlet(block, buf, node, "_dst", {}, ptr);
    builder.add_computational_memlet(block, g, node, "_src", {}, ptr);

    cuda::CUDALanguageExtension le(builder.subject());
    sdfg::analysis::AnalysisManager analysis_manager(builder.subject());
    cuda::tiles::TileCopyNodeDispatcher dispatcher(le, builder.subject(), analysis_manager, block.dataflow(), node);
    codegen::PrettyPrinter stream, globals;
    codegen::CodeSnippetFactory snippets;
    dispatcher.dispatch(stream, globals, snippets);

    const std::string code = stream.str();
    EXPECT_NE(code.find("__tc_c = __tc_tid * 4"), std::string::npos) << code;
    EXPECT_NE(code.find("__tc_c += __tc_n * 4"), std::string::npos) << code;
    EXPECT_NE(code.find("reinterpret_cast<int4*>"), std::string::npos) << code;
}

namespace {
tiles::TileCopyNode& add_lane_copy(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Block& block,
    std::vector<int> coop_axes,
    size_t coop_lanes,
    symbolic::Expression coop_threads = {}
) {
    tiles::TiledCopy plan;
    plan.src = tiles::Layout({symbolic::integer(256)}, {symbolic::integer(1)}, symbolic::integer(0));
    plan.dst = tiles::Layout({symbolic::integer(256)}, {symbolic::integer(1)}, symbolic::integer(0));
    plan.atom = tiles::CopyAtom::ScalarSync;
    return static_cast<tiles::TileCopyNode&>(builder.add_library_node<tiles::TileCopyNode>(
        block,
        DebugInfo(),
        data_flow::ImplementationType_NONE,
        plan,
        tiles::CopyDirection::In,
        2,
        tiles::TileGuard{},
        std::move(coop_axes),
        coop_threads,
        coop_lanes
    ));
}
} // namespace

TEST(TileCopyNodeTest, CoopLanesDefaultOneAndRoundTrip) {
    auto builder = make_builder();
    auto& block = builder.add_block(builder.subject().root());
    auto& plain = add_lane_copy(builder, block, {1}, 1);
    EXPECT_EQ(plain.coop_lanes(), 1u);
    auto& lanes = add_lane_copy(builder, block, {1}, 64, symbolic::integer(128));
    EXPECT_EQ(lanes.coop_lanes(), 64u);

    auto cloned = lanes.clone(lanes.element_id(), lanes.vertex(), lanes.get_parent());
    EXPECT_EQ(dynamic_cast<tiles::TileCopyNode*>(cloned.get())->coop_lanes(), 64u);

    serializer::JSONSerializer serializer;
    auto j = serializer.serialize(builder.subject());
    auto restored = serializer.deserialize(j);
    auto& rblock = static_cast<structured_control_flow::Block&>(restored->root().at(0));
    std::multiset<size_t> seen;
    for (auto& n_ : rblock.dataflow().nodes()) {
        if (auto* c = dynamic_cast<tiles::TileCopyNode*>(&n_)) {
            seen.insert(c->coop_lanes());
        }
    }
    EXPECT_EQ(seen, (std::multiset<size_t>{1, 64}));
}

TEST(TileCopyNodeTest, CoopLanesRejectCooperativeX) {
    auto builder = make_builder();
    auto& block = builder.add_block(builder.subject().root());
    EXPECT_THROW(add_lane_copy(builder, block, {0, 1}, 64), InvalidSDFGException);
}

// A wave-granular slot axis on x: the lanes (threadIdx.x % 64) join the y-cooperative split.
TEST(TileCopyNodeTest, CudaCooperativeDispatcherSplitsOverLanes) {
    auto builder = make_builder();
    types::Scalar elem(types::PrimitiveType::Half);
    types::Pointer ptr(elem);
    builder.add_container("g", ptr);
    builder.add_container("buf", types::Array(elem, symbolic::integer(256)));
    auto& block = builder.add_block(builder.subject().root());
    auto& g = builder.add_access(block, "g");
    auto& buf = builder.add_access(block, "buf");
    auto& node = add_lane_copy(builder, block, {1}, 64, symbolic::integer(128));
    builder.add_computational_memlet(block, buf, node, "_dst", {}, ptr);
    builder.add_computational_memlet(block, g, node, "_src", {}, ptr);

    cuda::CUDALanguageExtension le(builder.subject());
    sdfg::analysis::AnalysisManager analysis_manager(builder.subject());
    cuda::tiles::TileCopyNodeDispatcher dispatcher(le, builder.subject(), analysis_manager, block.dataflow(), node);
    codegen::PrettyPrinter stream, globals;
    codegen::CodeSnippetFactory snippets;
    dispatcher.dispatch(stream, globals, snippets);

    const std::string code = stream.str();
    EXPECT_NE(code.find("int __tc_tid = threadIdx.x % 64 + threadIdx.y * (64);"), std::string::npos) << code;
    EXPECT_NE(code.find("__tc_i < ((256) + (128) * 1 - 1) / ((128) * 1)"), std::string::npos) << code;
}

namespace {
std::string rocm_async_copy_code(
    std::vector<int> coop_axes, size_t coop_lanes, size_t bytes, const symbolic::MultiExpression& dst_strides
) {
    auto builder = make_builder();
    types::Scalar elem(types::PrimitiveType::Half);
    types::Pointer ptr(elem);
    builder.add_container("g", ptr);
    builder.add_container("buf", types::Array(elem, symbolic::integer(512)));
    auto& block = builder.add_block(builder.subject().root());
    auto& g = builder.add_access(block, "g");
    auto& buf = builder.add_access(block, "buf");
    tiles::TiledCopy plan;
    plan.src = tiles::Layout(
        {symbolic::integer(16), symbolic::integer(16)},
        {symbolic::integer(1024), symbolic::integer(1)},
        symbolic::integer(0)
    );
    plan.dst = tiles::Layout({symbolic::integer(16), symbolic::integer(16)}, dst_strides, symbolic::integer(0));
    plan.atom = tiles::CopyAtom::CpAsync;
    auto& node = static_cast<tiles::TileCopyNode&>(builder.add_library_node<tiles::TileCopyNode>(
        block,
        DebugInfo(),
        data_flow::ImplementationType_NONE,
        plan,
        tiles::CopyDirection::In,
        bytes,
        tiles::TileGuard{},
        std::move(coop_axes),
        symbolic::Expression{},
        coop_lanes
    ));
    builder.add_computational_memlet(block, buf, node, "_dst", {}, ptr);
    builder.add_computational_memlet(block, g, node, "_src", {}, ptr);

    rocm::ROCMLanguageExtension le(builder.subject());
    sdfg::analysis::AnalysisManager analysis_manager(builder.subject());
    rocm::tiles::TileCopyNodeDispatcher dispatcher(le, builder.subject(), analysis_manager, block.dataflow(), node);
    codegen::PrettyPrinter stream, globals;
    codegen::CodeSnippetFactory snippets;
    dispatcher.dispatch(stream, globals, snippets);
    return stream.str();
}
} // namespace

// global_load_lds writes lane-contiguously from a wave-uniform base: only a dense
// whole-block copy of <= 4 bytes per lane may use it; anything else copies synchronously.
TEST(TileCopyNodeTest, RocmAsyncCopyUsesLdsDmaOnlyWhenLaneContiguous) {
    const symbolic::MultiExpression dense = {symbolic::integer(16), symbolic::one()};
    const symbolic::MultiExpression padded = {symbolic::integer(24), symbolic::one()};

    auto ok = rocm_async_copy_code({}, 1, 4, dense);
    EXPECT_NE(ok.find("__builtin_amdgcn_global_load_lds"), std::string::npos) << ok;

    for (const auto& code : {
             rocm_async_copy_code({}, 1, 16, dense), // 16 B per lane
             rocm_async_copy_code({}, 1, 4, padded), // non-dense destination rows
             rocm_async_copy_code({1}, 64, 4, dense), // per-thread-slot copy
         }) {
        EXPECT_EQ(code.find("global_load_lds"), std::string::npos) << code;
        EXPECT_NE(code.find("reinterpret_cast<unsigned*>"), std::string::npos) << code;
    }
}

TEST(TileCopyNodeTest, DeadDestinationRemovesTheCopy) {
    // B = malloc(); copy L out into B; free(B): nothing reads B, so the copy, the allocation and the free go.
    auto builder = make_builder();
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("B", ptr);
    builder.add_container("L", ptr, true);
    auto& root = builder.subject().root();

    auto& allocation = builder.add_block(root);
    auto& malloc_node = builder.add_library_node<stdlib::MallocNode>(allocation, DebugInfo(), symbolic::integer(16));
    builder.add_computational_memlet(allocation, malloc_node, "_ret", builder.add_access(allocation, "B"), {}, ptr);

    auto& copy = builder.add_block(root);
    tiles::TiledCopy plan;
    plan.src = tiles::Layout({symbolic::integer(4)}, {symbolic::integer(1)}, symbolic::integer(0));
    plan.dst = tiles::Layout({symbolic::integer(4)}, {symbolic::integer(1)}, symbolic::integer(0));
    plan.atom = tiles::CopyAtom::ScalarSync;
    auto& node = builder.add_library_node<
        tiles::TileCopyNode>(copy, DebugInfo(), ImplementationType_DUMMY, plan, tiles::CopyDirection::Out, 16);
    builder.add_computational_memlet(copy, builder.add_access(copy, "B"), node, "_dst", {}, ptr);
    builder.add_computational_memlet(copy, builder.add_access(copy, "L"), node, "_src", {}, ptr);

    auto& release = builder.add_block(root);
    auto& free_node = builder.add_library_node<stdlib::FreeNode>(release, DebugInfo());
    builder.add_computational_memlet(release, builder.add_access(release, "B"), free_node, "_ptr", {}, ptr);

    analysis::AnalysisManager analysis_manager(builder.subject());
    EXPECT_TRUE(passes::DeadDataElimination(false).run(builder, analysis_manager));
    for (auto* block : {&allocation, &copy, &release}) {
        EXPECT_TRUE(block->dataflow().library_nodes().empty());
    }
}
