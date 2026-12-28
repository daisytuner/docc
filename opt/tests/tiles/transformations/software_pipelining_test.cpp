#include "test_context.h"

#include "sdfg/tiles/transformations/software_pipelining.h"
#include "sdfg/tiles/transformations/tile_vectorizer.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <functional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/if_else.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/targets/cuda/cuda.h"
#include "sdfg/tiles/library_nodes/pipeline_node.h"
#include "sdfg/tiles/library_nodes/tile_copy_node.h"
#include "sdfg/tiles/tile_target_registry.h"
#include "sdfg/transformations/recorder.h"
#include "sdfg/transformations/replayer.h"
#include "sdfg/types/array.h"
#include "sdfg/visitor/for_each.h"

using namespace sdfg;

namespace {

constexpr long TILE = 8; // elements staged per panel (one buffer slot)

// Add a cooperative copy-in TileCopyNode block to @p parent: it stages the panel-k
// slice A[k*TILE .. k*TILE + TILE) into buf[0..TILE) (dst stride 1). @p src_stride
// > 1 makes the source non-contiguous (defeats vector widening). The buffer memlet
// is a bare pointer (empty subset); the address lives in the plan.
tiles::TileCopyNode& add_copy(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Sequence& parent,
    const std::string& src,
    const std::string& dst,
    const types::IType& ptr,
    long src_stride = 1
) {
    auto& b = builder.add_block(parent);
    auto& s = builder.add_access(b, src);
    auto& d = builder.add_access(b, dst);
    auto k = symbolic::symbol("k");
    tiles::TiledCopy plan;
    plan.src = tiles::
        Layout({symbolic::integer(TILE)}, {symbolic::integer(src_stride)}, symbolic::mul(k, symbolic::integer(TILE)));
    plan.dst = tiles::Layout({symbolic::integer(TILE)}, {symbolic::integer(1)}, symbolic::integer(0));
    plan.atom = tiles::CopyAtom::ScalarSync;
    auto& node = builder.add_library_node<
        tiles::TileCopyNode>(b, DebugInfo(), data_flow::ImplementationType_NONE, plan, tiles::CopyDirection::In, 4);
    builder.add_computational_memlet(b, d, node, "_dst", {}, ptr);
    builder.add_computational_memlet(b, s, node, "_src", {}, ptr);
    return static_cast<tiles::TileCopyNode&>(node);
}

// A scalar compute block reading buf[0] into C (the consumer the copy feeds).
void add_compute(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Sequence& parent,
    const std::string& buf,
    const types::IType& buf_type
) {
    auto& b = builder.add_block(parent);
    auto& r = builder.add_access(b, buf);
    auto& tk = builder.add_tasklet(b, data_flow::TaskletCode::assign, "_out", {"_in"});
    auto& c = builder.add_access(b, "C");
    builder.add_computational_memlet(b, r, tk, "_in", {symbolic::integer(0)}, buf_type);
    builder.add_computational_memlet(b, tk, "_out", c, {}, types::Scalar(types::PrimitiveType::Float));
}

// GPU map over i { for k in [0,K) { stage A -> buf (TileCopyNode); compute buf -> C } }.
// Returns the panel loop (the `for k`). src_stride/wrap tune the copy shape.
structured_control_flow::For& build(
    builder::StructuredSDFGBuilder& builder,
    int K,
    bool shared = true,
    long src_stride = 1,
    bool wrap = false,
    long pad = 0,
    types::PrimitiveType indvar_type = types::PrimitiveType::UInt64
) {
    auto& root = builder.subject().root();
    types::Scalar f(types::PrimitiveType::Float);
    types::Pointer aptr(f);
    types::Scalar u64(indvar_type);
    types::Array buf_type(
        shared ? types::StorageType::NV_Shared() : types::StorageType::CPU_Stack(),
        0,
        "",
        f,
        symbolic::integer(TILE + pad)
    );

    builder.add_container("A", aptr, true);
    builder.add_container("buf", buf_type);
    builder.add_container("C", f, true);
    builder.add_container("i", u64);
    builder.add_container("k", u64);

    auto cuda_sched = cuda::ScheduleType_CUDA::create();
    cuda::ScheduleType_CUDA::dimension(cuda_sched, cuda::CUDADimension::X);
    cuda::ScheduleType_CUDA::block_size(cuda_sched, symbolic::integer(32));
    auto i = symbolic::symbol("i");
    auto& gmap = builder.add_map(
        root,
        i,
        symbolic::Lt(i, symbolic::integer(64)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1)),
        cuda_sched
    );
    auto k = symbolic::symbol("k");
    auto& kloop = builder.add_for(
        gmap.root(),
        k,
        symbolic::Lt(k, symbolic::integer(K)),
        symbolic::integer(0),
        symbolic::add(k, symbolic::integer(1))
    );

    structured_control_flow::Sequence& body = wrap ? builder.add_sequence(kloop.root()) : kloop.root();
    add_copy(builder, body, "A", "buf", aptr, src_stride);
    add_compute(builder, body, "buf", buf_type);
    return static_cast<structured_control_flow::For&>(gmap.root().at(0));
}

// Two cooperative shared operands (buf, buf2), each staged by its own TileCopyNode,
// both consumed by the compute. Returns the panel loop.
structured_control_flow::For& build_two(builder::StructuredSDFGBuilder& builder, int K) {
    auto& root = builder.subject().root();
    types::Scalar f(types::PrimitiveType::Float);
    types::Pointer aptr(f);
    types::Scalar u64(types::PrimitiveType::UInt64);
    types::Array buf_type(types::StorageType::NV_Shared(), 0, "", f, symbolic::integer(TILE));

    builder.add_container("A", aptr, true);
    builder.add_container("B", aptr, true);
    builder.add_container("buf", buf_type);
    builder.add_container("buf2", buf_type);
    builder.add_container("C", f, true);
    builder.add_container("i", u64);
    builder.add_container("k", u64);

    auto cuda_sched = cuda::ScheduleType_CUDA::create();
    cuda::ScheduleType_CUDA::dimension(cuda_sched, cuda::CUDADimension::X);
    cuda::ScheduleType_CUDA::block_size(cuda_sched, symbolic::integer(32));
    auto i = symbolic::symbol("i");
    auto& gmap = builder.add_map(
        root,
        i,
        symbolic::Lt(i, symbolic::integer(64)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1)),
        cuda_sched
    );
    auto k = symbolic::symbol("k");
    auto& kloop = builder.add_for(
        gmap.root(),
        k,
        symbolic::Lt(k, symbolic::integer(K)),
        symbolic::integer(0),
        symbolic::add(k, symbolic::integer(1))
    );
    add_copy(builder, kloop.root(), "A", "buf", aptr);
    add_copy(builder, kloop.root(), "B", "buf2", aptr);
    {
        auto& b = builder.add_block(kloop.root());
        auto& r1 = builder.add_access(b, "buf");
        auto& r2 = builder.add_access(b, "buf2");
        auto& tk = builder.add_tasklet(b, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        auto& c = builder.add_access(b, "C");
        builder.add_computational_memlet(b, r1, tk, "_in1", {symbolic::integer(0)}, buf_type);
        builder.add_computational_memlet(b, r2, tk, "_in2", {symbolic::integer(0)}, buf_type);
        builder.add_computational_memlet(b, tk, "_out", c, {}, f);
    }
    return static_cast<structured_control_flow::For&>(gmap.root().at(0));
}

// Like build(), but the cooperative copy-in is nested inside a boundary-guard
// IfElse (as StreamK's ragged panel produces). Returns the panel loop.
structured_control_flow::For& build_guarded(builder::StructuredSDFGBuilder& builder, int K) {
    auto& root = builder.subject().root();
    types::Scalar f(types::PrimitiveType::Float);
    types::Pointer aptr(f);
    types::Scalar u64(types::PrimitiveType::UInt64);
    types::Array buf_type(types::StorageType::NV_Shared(), 0, "", f, symbolic::integer(TILE));

    builder.add_container("A", aptr, true);
    builder.add_container("buf", buf_type);
    builder.add_container("C", f, true);
    builder.add_container("i", u64);
    builder.add_container("k", u64);

    auto cuda_sched = cuda::ScheduleType_CUDA::create();
    cuda::ScheduleType_CUDA::dimension(cuda_sched, cuda::CUDADimension::X);
    cuda::ScheduleType_CUDA::block_size(cuda_sched, symbolic::integer(32));
    auto i = symbolic::symbol("i");
    auto& gmap = builder.add_map(
        root,
        i,
        symbolic::Lt(i, symbolic::integer(64)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1)),
        cuda_sched
    );
    auto k = symbolic::symbol("k");
    auto& kloop = builder.add_for(
        gmap.root(),
        k,
        symbolic::Lt(k, symbolic::integer(K)),
        symbolic::integer(0),
        symbolic::add(k, symbolic::integer(1))
    );

    auto& if_else = builder.add_if_else(kloop.root());
    auto& guarded = builder.add_case(if_else, symbolic::Lt(k, symbolic::integer(K)));
    add_copy(builder, guarded, "A", "buf", aptr);
    add_compute(builder, kloop.root(), "buf", buf_type);
    return static_cast<structured_control_flow::For&>(gmap.root().at(0));
}

// Count TileCopyNodes with the cp.async atom in a subtree.
size_t count_cp_async(structured_control_flow::ControlFlowNode& scope) {
    size_t n = 0;
    std::function<void(structured_control_flow::ControlFlowNode&)> scan =
        [&](structured_control_flow::ControlFlowNode& node) {
            if (auto* b = dynamic_cast<structured_control_flow::Block*>(&node)) {
                for (auto& dn : b->dataflow().nodes()) {
                    if (auto* tc = dynamic_cast<tiles::TileCopyNode*>(&dn)) {
                        if (tc->atom() == tiles::CopyAtom::CpAsync) {
                            n++;
                        }
                    }
                }
            } else if (auto* ie = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
                for (size_t i = 0; i < ie->size(); i++) {
                    scan(ie->at(i).first);
                }
            } else if (auto* seq = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
                for (size_t i = 0; i < seq->size(); i++) {
                    scan(seq->at(i));
                }
            } else if (auto* map = dynamic_cast<structured_control_flow::Map*>(&node)) {
                scan(map->root());
            } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
                scan(loop->root());
            }
        };
    scan(scope);
    return n;
}

// Count TileCopyNodes with a given transfer width in a subtree.
size_t count_bytes(structured_control_flow::ControlFlowNode& scope, size_t bytes) {
    size_t n = 0;
    std::function<void(structured_control_flow::ControlFlowNode&)> scan =
        [&](structured_control_flow::ControlFlowNode& node) {
            if (auto* b = dynamic_cast<structured_control_flow::Block*>(&node)) {
                for (auto& dn : b->dataflow().nodes()) {
                    if (auto* tc = dynamic_cast<tiles::TileCopyNode*>(&dn)) {
                        if (tc->atom() == tiles::CopyAtom::CpAsync && tc->bytes() == bytes) {
                            n++;
                        }
                    }
                }
            } else if (auto* ie = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
                for (size_t i = 0; i < ie->size(); i++) {
                    scan(ie->at(i).first);
                }
            } else if (auto* seq = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
                for (size_t i = 0; i < seq->size(); i++) {
                    scan(seq->at(i));
                }
            } else if (auto* map = dynamic_cast<structured_control_flow::Map*>(&node)) {
                scan(map->root());
            } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
                scan(loop->root());
            }
        };
    scan(scope);
    return n;
}

} // namespace

TEST(SoftwarePipeliningTest, SingleOperandStagesOnlyFirstBuffer) {
    builder::StructuredSDFGBuilder builder("sp", FunctionType_CPU);
    auto& kloop = build_two(builder, /*K=*/4);
    auto& sdfg = builder.subject();
    analysis::AnalysisManager am(sdfg);
    transformations::SoftwarePipelining sp(kloop, 2, /*single_operand=*/true);
    ASSERT_TRUE(sp.can_be_applied(builder, am));
    sp.apply(builder, am);

    // Only the first (name-ordered) buffer gains the [stages] axis; the second
    // stays single-buffered.
    auto* buf = dynamic_cast<const types::Array*>(&sdfg.value_type("buf"));
    ASSERT_NE(buf, nullptr);
    EXPECT_TRUE(symbolic::eq(buf->num_elements(), symbolic::integer(2)));
    auto* buf2 = dynamic_cast<const types::Array*>(&sdfg.value_type("buf2"));
    ASSERT_NE(buf2, nullptr);
    EXPECT_TRUE(symbolic::eq(buf2->num_elements(), symbolic::integer(TILE))); // unchanged (no stage axis)

    // Exactly one buffer is prefetched via cp.async (prologue + in-loop = 2 copies);
    // buf2 keeps its synchronous copy.
    auto& map_body = static_cast<structured_control_flow::Sequence&>(*kloop.get_parent());
    EXPECT_EQ(count_cp_async(map_body), 2u);
}

TEST(SoftwarePipeliningTest, VectorizeStridesCoopMapAndWidensCpAsync) {
    builder::StructuredSDFGBuilder builder("sp", FunctionType_CPU);
    auto& kloop = build(builder, /*K=*/4);
    auto& sdfg = builder.subject();
    analysis::AnalysisManager am(sdfg);
    transformations::SoftwarePipelining sp(kloop, 2, /*single_operand=*/false);
    ASSERT_TRUE(sp.can_be_applied(builder, am));
    sp.apply(builder, am);
    // Widening now belongs to TileVectorizer, applied over the enclosing offload map
    // (so both the prologue and in-loop cp.async are reached).
    auto* omap = dynamic_cast<structured_control_flow::StructuredLoop*>(kloop.get_parent()->get_parent());
    ASSERT_NE(omap, nullptr);
    transformations::TileVectorizer tv(*omap);
    ASSERT_TRUE(tv.can_be_applied(builder, am));
    tv.apply(builder, am);

    // The contiguous fp32 tile (TILE=8, multiple of 4) widens to a 16-byte float4.
    auto& map_body = static_cast<structured_control_flow::Sequence&>(*kloop.get_parent());
    EXPECT_EQ(count_bytes(map_body, 16), 2u);
    EXPECT_EQ(count_bytes(map_body, 4), 0u);
}

TEST(SoftwarePipeliningTest, VectorizeRejectsNonContiguousSource) {
    builder::StructuredSDFGBuilder builder("sp", FunctionType_CPU);
    auto& kloop = build(builder, /*K=*/4, /*shared=*/true, /*src_stride=*/2); // A[2c] -> not contiguous
    auto& sdfg = builder.subject();
    analysis::AnalysisManager am(sdfg);
    transformations::SoftwarePipelining sp(kloop, 2, /*single_operand=*/false);
    ASSERT_TRUE(sp.can_be_applied(builder, am));
    sp.apply(builder, am);
    auto* omap = dynamic_cast<structured_control_flow::StructuredLoop*>(kloop.get_parent()->get_parent());
    ASSERT_NE(omap, nullptr);
    transformations::TileVectorizer tv(*omap);
    ASSERT_TRUE(tv.can_be_applied(builder, am));
    tv.apply(builder, am);

    // Non-unit source stride: the cp.async must not widen, staying at 4 bytes.
    auto& map_body = static_cast<structured_control_flow::Sequence&>(*kloop.get_parent());
    EXPECT_EQ(count_bytes(map_body, 16), 0u);
    EXPECT_EQ(count_bytes(map_body, 4), 2u);
}

// CUDA cp.async moves at least 4 bytes, so a 2-byte copy is widened to a legal async width when it
// goes async, independent of a later TileVectorizer; with no legal width it stays synchronous.
TEST(SoftwarePipeliningTest, NarrowCopyGoesAsyncOnlyAtLegalWidth) {
    struct Case {
        symbolic::MultiExpression shape, src_strides, dst_strides;
        size_t bytes; // 0: stays synchronous
        int src_shift = 0;
    };
    auto s = [](int v) {
        return symbolic::integer(v);
    };
    const std::vector<Case> cases = {
        {{s(8)}, {s(1)}, {s(1)}, 16},
        // Inner extent 2 rules out 8 and 16 bytes; 4 bytes still is a legal cp.async.
        {{s(4), s(2)}, {s(2), s(1)}, {s(2), s(1)}, 4},
        // An odd source row stride misaligns every multi-element run.
        {{s(4), s(2)}, {s(3), s(1)}, {s(2), s(1)}, 0},
        // A source offset of 2 (mod 8) elements only aligns 4-byte runs, an odd one none.
        {{s(8)}, {s(1)}, {s(1)}, 4, 2},
        {{s(8)}, {s(1)}, {s(1)}, 0, 1},
    };
    for (const auto& c : cases) {
        builder::StructuredSDFGBuilder builder("sp", FunctionType_CPU);
        auto& kloop = build(builder, /*K=*/4);
        tiles::TileCopyNode* copy = nullptr;
        for (auto& dn : static_cast<structured_control_flow::Block&>(kloop.root().at(0)).dataflow().nodes()) {
            if (auto* tc = dynamic_cast<tiles::TileCopyNode*>(&dn)) {
                copy = tc;
            }
        }
        ASSERT_NE(copy, nullptr);
        auto plan = copy->plan();
        plan.src = tiles::Layout(c.shape, c.src_strides, symbolic::add(plan.src.offset(), s(c.src_shift)));
        plan.dst = tiles::Layout(c.shape, c.dst_strides, plan.dst.offset());
        copy->set_plan(plan);
        copy->set_bytes(2);

        auto& sdfg = builder.subject();
        analysis::AnalysisManager am(sdfg);
        transformations::SoftwarePipelining sp(kloop, 2, /*single_operand=*/false);
        ASSERT_TRUE(sp.can_be_applied(builder, am));
        sp.apply(builder, am);

        auto& map_body = static_cast<structured_control_flow::Sequence&>(*kloop.get_parent());
        EXPECT_EQ(count_cp_async(map_body), c.bytes == 0 ? 0u : 2u) << "bytes=" << c.bytes;
        EXPECT_EQ(count_bytes(map_body, 2), 0u) << "no 2-byte cp.async";
        if (c.bytes != 0) {
            EXPECT_EQ(count_bytes(map_body, c.bytes), 2u);
        }
        size_t waits = 0;
        std::function<void(structured_control_flow::ControlFlowNode&)> scan =
            [&](structured_control_flow::ControlFlowNode& node) {
                if (auto* b = dynamic_cast<structured_control_flow::Block*>(&node)) {
                    for (auto& dn : b->dataflow().nodes()) {
                        if (auto* w = dynamic_cast<tiles::PipelineWaitNode*>(&dn)) {
                            ++waits;
                            EXPECT_EQ(w->loads_per_group(), c.bytes == 0 ? 1u : c.bytes / 4);
                        }
                    }
                } else if (auto* ie = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
                    for (size_t i = 0; i < ie->size(); i++) {
                        scan(ie->at(i).first);
                    }
                } else if (auto* seq = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
                    for (size_t i = 0; i < seq->size(); i++) {
                        scan(seq->at(i));
                    }
                } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
                    scan(loop->root());
                }
            };
        scan(map_body);
        EXPECT_EQ(waits, 2u);
    }
}

TEST(SoftwarePipeliningTest, CanBeApplied) {
    builder::StructuredSDFGBuilder builder("sp", FunctionType_CPU);
    auto& kloop = build(builder, /*K=*/4);
    analysis::AnalysisManager am(builder.subject());
    transformations::SoftwarePipelining sp(kloop, 2);
    EXPECT_TRUE(sp.can_be_applied(builder, am));
}

// When the panel body is a single wrapper Sequence holding both the copy and the
// compute, the pipeline must peel/shift only the copy — not the compute. A
// regression clones the compute into the prologue (so it reads the just-prefetched
// panel: no overlap). Assert exactly one block writes the compute output C.
TEST(SoftwarePipeliningTest, WrapperSequenceDoesNotShiftCompute) {
    builder::StructuredSDFGBuilder builder("sp", FunctionType_CPU);
    auto& kloop = build(builder, /*K=*/4, /*shared=*/true, /*src_stride=*/1, /*wrap=*/true);
    auto& sdfg = builder.subject();
    analysis::AnalysisManager am(sdfg);
    transformations::SoftwarePipelining sp(kloop, 2, /*single_operand=*/false);
    ASSERT_TRUE(sp.can_be_applied(builder, am));
    sp.apply(builder, am);

    size_t writes_C = 0;
    std::function<void(structured_control_flow::ControlFlowNode&)> scan =
        [&](structured_control_flow::ControlFlowNode& n) {
            if (auto* b = dynamic_cast<structured_control_flow::Block*>(&n)) {
                for (auto* acc : b->dataflow().data_nodes()) {
                    if (acc->data() == "C" && b->dataflow().in_degree(*acc) > 0) {
                        writes_C++;
                    }
                }
            } else if (auto* ie = dynamic_cast<structured_control_flow::IfElse*>(&n)) {
                for (size_t i = 0; i < ie->size(); i++) {
                    scan(ie->at(i).first);
                }
            } else if (auto* seq = dynamic_cast<structured_control_flow::Sequence*>(&n)) {
                for (size_t i = 0; i < seq->size(); i++) {
                    scan(seq->at(i));
                }
            } else if (auto* map = dynamic_cast<structured_control_flow::Map*>(&n)) {
                scan(map->root());
            } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&n)) {
                scan(loop->root());
            }
        };
    auto& map_body = static_cast<structured_control_flow::Sequence&>(*kloop.get_parent());
    ASSERT_EQ(map_body.index(kloop), 1u);
    scan(map_body.at(0));
    EXPECT_EQ(writes_C, 0u) << "the compute must not be cloned into the prologue";
    scan(kloop.root());
    EXPECT_EQ(writes_C, 1u) << "the compute must stay in the loop";
}

TEST(SoftwarePipeliningTest, RejectsTooFewPanels) {
    builder::StructuredSDFGBuilder builder("sp", FunctionType_CPU);
    auto& kloop = build(builder, /*K=*/1);
    analysis::AnalysisManager am(builder.subject());
    transformations::SoftwarePipelining sp(kloop, 2);
    EXPECT_FALSE(sp.can_be_applied(builder, am));
}

TEST(SoftwarePipeliningTest, RejectsQuadWithThreePanels) {
    builder::StructuredSDFGBuilder builder("sp", FunctionType_CPU);
    auto& kloop = build(builder, /*K=*/3);
    analysis::AnalysisManager am(builder.subject());
    transformations::SoftwarePipelining quad(kloop, 4);
    EXPECT_FALSE(quad.can_be_applied(builder, am));
    transformations::SoftwarePipelining dbl(kloop, 2);
    EXPECT_TRUE(dbl.can_be_applied(builder, am));
}

TEST(SoftwarePipeliningTest, StagesFourBuffersAndWaits) {
    builder::StructuredSDFGBuilder builder("sp", FunctionType_CPU);
    auto& kloop = build(builder, /*K=*/8);
    auto& sdfg = builder.subject();
    auto& map_body = static_cast<structured_control_flow::Sequence&>(*kloop.get_parent());
    analysis::AnalysisManager am(sdfg);
    transformations::SoftwarePipelining sp(kloop, 4);
    ASSERT_TRUE(sp.can_be_applied(builder, am));
    sp.apply(builder, am);

    auto* outer = dynamic_cast<const types::Array*>(&sdfg.value_type("buf"));
    ASSERT_NE(outer, nullptr);
    EXPECT_TRUE(symbolic::eq(outer->num_elements(), symbolic::integer(4)));

    ASSERT_EQ(map_body.size(), 3u);
    auto* prologue = dynamic_cast<structured_control_flow::Sequence*>(&map_body.at(0));
    ASSERT_NE(prologue, nullptr);
    EXPECT_EQ(count_cp_async(*prologue), 3u);
    EXPECT_TRUE(symbolic::eq(kloop.num_iterations(), symbolic::integer(5)));

    size_t commits = 0;
    std::vector<size_t> keeps;
    std::function<void(structured_control_flow::ControlFlowNode&)> scan =
        [&](structured_control_flow::ControlFlowNode& n) {
            if (auto* b = dynamic_cast<structured_control_flow::Block*>(&n)) {
                for (auto& node : b->dataflow().nodes()) {
                    if (dynamic_cast<tiles::PipelineCommitNode*>(&node) != nullptr) {
                        commits++;
                    }
                    if (auto* w = dynamic_cast<tiles::PipelineWaitNode*>(&node)) {
                        keeps.push_back(w->keep_outstanding());
                    }
                }
            } else if (auto* ie = dynamic_cast<structured_control_flow::IfElse*>(&n)) {
                for (size_t i = 0; i < ie->size(); i++) {
                    scan(ie->at(i).first);
                }
            } else if (auto* seq = dynamic_cast<structured_control_flow::Sequence*>(&n)) {
                for (size_t i = 0; i < seq->size(); i++) {
                    scan(seq->at(i));
                }
            } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&n)) {
                scan(loop->root());
            }
        };
    scan(*prologue);
    EXPECT_EQ(commits, 3u);
    EXPECT_TRUE(keeps.empty());

    commits = 0;
    scan(kloop.root());
    EXPECT_EQ(count_cp_async(kloop.root()), 1u);
    EXPECT_EQ(commits, 1u);
    EXPECT_EQ(keeps, (std::vector<size_t>{3}));

    // The last stages-1 = 3 panels are peeled after the loop: each only drains (keep 0), nothing is prefetched.
    auto* epilogue = dynamic_cast<structured_control_flow::Sequence*>(&map_body.at(2));
    ASSERT_NE(epilogue, nullptr);
    EXPECT_EQ(epilogue->size(), 3u);
    commits = 0;
    keeps.clear();
    scan(*epilogue);
    EXPECT_EQ(count_cp_async(*epilogue), 0u);
    EXPECT_EQ(commits, 0u);
    EXPECT_EQ(keeps, (std::vector<size_t>{0, 0, 0}));
}

namespace {

struct PeelShape {
    long long steady_trip = -1;
    size_t loop_guards = 0, loop_prefetches = 0, epilogue_iterations = 0, epilogue_prefetches = 0;
    std::vector<size_t> epilogue_keeps;
    std::vector<symbolic::Expression> epilogue_stages;
};

size_t count_if_else(structured_control_flow::ControlFlowNode& node) {
    size_t n = dynamic_cast<structured_control_flow::IfElse*>(&node) != nullptr;
    if (auto* ie = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
        for (size_t i = 0; i < ie->size(); i++) {
            n += count_if_else(ie->at(i).first);
        }
    } else if (auto* seq = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t i = 0; i < seq->size(); i++) {
            n += count_if_else(seq->at(i));
        }
    } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
        n += count_if_else(loop->root());
    }
    return n;
}

// Pipeline `build(K)` with @p stages and describe the result: the steady-state loop and, per peeled iteration, the
// drain waits and the stage slot its compute reads.
PeelShape pipeline_and_describe(int K, size_t stages) {
    builder::StructuredSDFGBuilder builder("sp_peel", FunctionType_CPU);
    auto& kloop = build(builder, K, true, 1, false, 0, types::PrimitiveType::Int64);
    auto& map_body = static_cast<structured_control_flow::Sequence&>(*kloop.get_parent());
    analysis::AnalysisManager am(builder.subject());
    transformations::SoftwarePipelining sp(kloop, stages);
    EXPECT_TRUE(sp.can_be_applied(builder, am));
    sp.apply(builder, am);
    EXPECT_NO_THROW(builder.subject().validate());

    PeelShape shape;
    auto trip = kloop.num_iterations();
    if (SymEngine::is_a<SymEngine::Integer>(*trip)) {
        shape.steady_trip = SymEngine::rcp_static_cast<const SymEngine::Integer>(trip)->as_int();
    }
    shape.loop_guards = count_if_else(kloop.root());
    shape.loop_prefetches = count_cp_async(kloop.root());
    const size_t loop_index = map_body.index(kloop);
    if (loop_index + 1 < map_body.size()) {
        auto& epilogue = static_cast<structured_control_flow::Sequence&>(map_body.at(loop_index + 1));
        shape.epilogue_iterations = epilogue.size();
        shape.epilogue_prefetches = count_cp_async(epilogue);
        for (size_t t = 0; t < epilogue.size(); ++t) {
            visitor::for_each_block(epilogue.at(t), [&](structured_control_flow::Block& b) {
                for (auto& node : b.dataflow().nodes()) {
                    if (auto* w = dynamic_cast<tiles::PipelineWaitNode*>(&node)) {
                        shape.epilogue_keeps.push_back(w->keep_outstanding());
                    }
                }
                for (auto* acc : b.dataflow().data_nodes()) {
                    if (acc->data() != "buf") {
                        continue;
                    }
                    for (auto& m : b.dataflow().out_edges(*acc)) {
                        if (m.subset().size() == 2u) {
                            shape.epilogue_stages.push_back(m.subset().at(0));
                        }
                    }
                }
            });
        }
    }
    return shape;
}

// The stage slot `k mod stages` the compute of panel @p panel reads.
symbolic::Expression stage_of(long long panel, size_t stages) {
    auto k = symbolic::symbol("k");
    return symbolic::subs(symbolic::mod(k, symbolic::integer(static_cast<long long>(stages))), k, symbolic::integer(panel));
}

} // namespace

// Base: with the minimal trip count n = stages, the steady-state loop runs exactly one branch-free iteration that
// prefetches, and the remaining stages-1 panels are peeled, in order, as drain-only iterations reading their own slots.
TEST(SoftwarePipeliningTest, PeelBaseMinimalTripCount) {
    for (size_t stages : {2u, 4u}) {
        auto shape = pipeline_and_describe(static_cast<int>(stages), stages);
        EXPECT_EQ(shape.steady_trip, 1) << stages;
        EXPECT_EQ(shape.loop_guards, 0u) << stages;
        EXPECT_EQ(shape.loop_prefetches, 1u) << stages;
        EXPECT_EQ(shape.epilogue_iterations, stages - 1) << stages;
        EXPECT_EQ(shape.epilogue_prefetches, 0u) << stages;
        EXPECT_EQ(shape.epilogue_keeps, std::vector<size_t>(stages - 1, 0)) << stages;
        ASSERT_EQ(shape.epilogue_stages.size(), stages - 1) << stages;
        for (size_t t = 0; t < stages - 1; ++t) {
            EXPECT_TRUE(symbolic::eq(shape.epilogue_stages[t], stage_of(static_cast<long long>(1 + t), stages)))
                << stages << " " << t << ": " << shape.epilogue_stages[t]->__str__();
        }
    }
}

// Step: one more panel adds exactly one steady-state iteration; the peeled tail keeps its size and shape and moves
// to the next panels.
TEST(SoftwarePipeliningTest, PeelStepAddsOneSteadyIteration) {
    for (size_t stages : {2u, 4u}) {
        for (int K = static_cast<int>(stages); K < static_cast<int>(stages) + 3; ++K) {
            auto shape = pipeline_and_describe(K, stages);
            EXPECT_EQ(shape.steady_trip, K - static_cast<long long>(stages - 1)) << stages << " " << K;
            EXPECT_EQ(shape.loop_guards, 0u);
            EXPECT_EQ(shape.epilogue_iterations, stages - 1);
            EXPECT_EQ(shape.epilogue_prefetches, 0u);
            ASSERT_EQ(shape.epilogue_stages.size(), stages - 1);
            for (size_t t = 0; t < stages - 1; ++t) {
                const long long panel = K - static_cast<long long>(stages - 1) + static_cast<long long>(t);
                EXPECT_TRUE(symbolic::eq(shape.epilogue_stages[t], stage_of(panel, stages)))
                    << stages << " " << K << " " << t << ": " << shape.epilogue_stages[t]->__str__();
            }
        }
    }
}

// Without an exact trip count (the panel count is only bounded by a constant) the prefetch guard is kept and
// nothing is peeled.
TEST(SoftwarePipeliningTest, PeelKeepsGuardWithoutExactTripCount) {
    builder::StructuredSDFGBuilder builder("sp_peel", FunctionType_CPU);
    auto& kloop = build(builder, 4, true, 1, false, 0, types::PrimitiveType::Int64);
    builder.add_container("N", types::Scalar(types::PrimitiveType::Int64), true);
    auto k = symbolic::symbol("k");
    builder.update_loop(
        kloop,
        k,
        symbolic::And(symbolic::Lt(k, symbolic::integer(4)), symbolic::Lt(k, symbolic::symbol("N"))),
        symbolic::integer(0),
        symbolic::add(k, symbolic::integer(1))
    );
    auto& map_body = static_cast<structured_control_flow::Sequence&>(*kloop.get_parent());
    analysis::AnalysisManager am(builder.subject());
    transformations::SoftwarePipelining sp(kloop, 2);
    ASSERT_TRUE(sp.can_be_applied(builder, am));
    sp.apply(builder, am);
    EXPECT_NO_THROW(builder.subject().validate());

    EXPECT_EQ(map_body.size(), 2u);
    EXPECT_EQ(count_if_else(kloop.root()), 1u);
    EXPECT_EQ(count_cp_async(kloop.root()), 1u);
}

TEST(SoftwarePipeliningTest, ReplaysFromRecordedHistory) {
    builder::StructuredSDFGBuilder builder("sp", FunctionType_CPU);
    auto& kloop = build(builder, /*K=*/8, true, 1, false, 0, types::PrimitiveType::Int64);
    analysis::AnalysisManager am(builder.subject());
    transformations::Recorder recorder;
    recorder.apply<transformations::SoftwarePipelining>(builder, am, false, kloop, size_t{4}, false);
    auto history = recorder.get_history();
    ASSERT_EQ(history.size(), 1u);
    EXPECT_EQ(history[0]["transformation_type"], "SoftwarePipelining");
    EXPECT_EQ(history[0]["parameters"]["stages"], 4);
    EXPECT_EQ(history[0]["parameters"]["single_operand"], false);

    builder::StructuredSDFGBuilder replay_builder("sp", FunctionType_CPU);
    auto& replay_loop = build(replay_builder, /*K=*/8, true, 1, false, 0, types::PrimitiveType::Int64);
    auto& replay_body = static_cast<structured_control_flow::Sequence&>(*replay_loop.get_parent());
    analysis::AnalysisManager replay_am(replay_builder.subject());
    transformations::Replayer replayer(test_context());
    replayer.replay(replay_builder, replay_am, history, false);

    auto* staged = dynamic_cast<const types::Array*>(&replay_builder.subject().value_type("buf"));
    ASSERT_NE(staged, nullptr);
    EXPECT_TRUE(symbolic::eq(staged->num_elements(), symbolic::integer(4)));
    EXPECT_EQ(count_cp_async(replay_body), 4u);
}

TEST(SoftwarePipeliningTest, RejectsNonShared) {
    builder::StructuredSDFGBuilder builder("sp", FunctionType_CPU);
    auto& kloop = build(builder, /*K=*/4, /*shared=*/false);
    analysis::AnalysisManager am(builder.subject());
    transformations::SoftwarePipelining sp(kloop, 2);
    EXPECT_FALSE(sp.can_be_applied(builder, am));
}

// Regression: the shared-staging gate must descend into IfElse. StreamK's ragged
// panel wraps the cooperative copy-in in a boundary guard; a copy nested in a
// conditional still stages a shared tile, so the panel stays pipelineable and
// apply() prepends the [stages] axis as usual.
TEST(SoftwarePipeliningTest, GuardedCopyInStagesShared) {
    builder::StructuredSDFGBuilder builder("sp", FunctionType_CPU);
    auto& kloop = build_guarded(builder, /*K=*/4);
    auto& sdfg = builder.subject();
    analysis::AnalysisManager am(sdfg);
    transformations::SoftwarePipelining sp(kloop, 2);
    ASSERT_TRUE(sp.can_be_applied(builder, am));
    sp.apply(builder, am);

    // buf gained the leading [2] stage axis; inner is the original [TILE].
    auto* outer = dynamic_cast<const types::Array*>(&sdfg.value_type("buf"));
    ASSERT_NE(outer, nullptr);
    EXPECT_TRUE(symbolic::eq(outer->num_elements(), symbolic::integer(2)));
    EXPECT_TRUE(outer->storage_type().is_nv_shared());
}

TEST(SoftwarePipeliningTest, StagesBufferAndReindexes) {
    builder::StructuredSDFGBuilder builder("sp", FunctionType_CPU);
    auto& kloop = build(builder, /*K=*/4);
    auto& sdfg = builder.subject();
    // The panel loop's parent (the GPU map body) — becomes [prologue, loop].
    auto& map_body = static_cast<structured_control_flow::Sequence&>(*kloop.get_parent());
    analysis::AnalysisManager am(sdfg);
    transformations::SoftwarePipelining sp(kloop, 2);
    ASSERT_TRUE(sp.can_be_applied(builder, am));
    sp.apply(builder, am);

    // buf gained a leading [2] axis; inner is the original [TILE].
    auto* outer = dynamic_cast<const types::Array*>(&sdfg.value_type("buf"));
    ASSERT_NE(outer, nullptr);
    EXPECT_TRUE(symbolic::eq(outer->num_elements(), symbolic::integer(2)));
    EXPECT_TRUE(outer->storage_type().is_nv_shared());
    auto* inner = dynamic_cast<const types::Array*>(&outer->element_type());
    ASSERT_NE(inner, nullptr);
    EXPECT_TRUE(symbolic::eq(inner->num_elements(), symbolic::integer(TILE)));

    // A prologue sequence was inserted before the loop and the last panel peeled after it.
    ASSERT_EQ(map_body.size(), 3u);
    auto* prologue = dynamic_cast<structured_control_flow::Sequence*>(&map_body.at(0));
    ASSERT_NE(prologue, nullptr);

    // Prologue prefetches panel 0 via cp.async + commits it. The staged copy is a
    // TileCopyNode whose buffer memlet is a bare pointer (address in the plan).
    size_t prologue_async = count_cp_async(*prologue);
    size_t prologue_commit = 0;
    for (size_t i = 0; i < prologue->size(); i++) {
        auto* b = dynamic_cast<structured_control_flow::Block*>(&prologue->at(i));
        if (b == nullptr) {
            continue;
        }
        for (auto& node : b->dataflow().nodes()) {
            if (dynamic_cast<tiles::PipelineCommitNode*>(&node) != nullptr) {
                prologue_commit++;
            }
        }
        for (auto* acc : b->dataflow().data_nodes()) {
            if (acc->data() == "buf") {
                for (auto& m : b->dataflow().out_edges(*acc)) { // bare pointer into the node
                    EXPECT_EQ(m.subset().size(), 0u);
                }
            }
        }
    }
    EXPECT_EQ(prologue_async, 1u);
    EXPECT_EQ(prologue_commit, 1u);

    // The in-loop prefetch is unconditional (the trip count is exact) and followed by
    // commit + wait; the compute block still reads buf at the current stage mod(k,2).
    auto& loop_body = kloop.root();
    bool has_guarded_copy = false;
    size_t loop_async = count_cp_async(loop_body);
    size_t loop_commit = 0, loop_wait = 0;
    auto stage = symbolic::mod(symbolic::symbol("k"), symbolic::integer(2));
    std::function<void(structured_control_flow::ControlFlowNode&)> scan =
        [&](structured_control_flow::ControlFlowNode& n) {
            if (auto* b = dynamic_cast<structured_control_flow::Block*>(&n)) {
                for (auto& node : b->dataflow().nodes()) {
                    if (dynamic_cast<tiles::PipelineCommitNode*>(&node) != nullptr) {
                        loop_commit++;
                    }
                    if (dynamic_cast<tiles::PipelineWaitNode*>(&node) != nullptr) {
                        loop_wait++;
                    }
                }
                for (auto* acc : b->dataflow().data_nodes()) {
                    if (acc->data() != "buf") {
                        continue;
                    }
                    for (auto& m : b->dataflow().out_edges(*acc)) { // compute read of buf
                        if (m.subset().size() == 2u && !symbolic::atoms(m.subset().at(0)).empty()) {
                            EXPECT_TRUE(symbolic::eq(m.subset().at(0), stage));
                        }
                    }
                }
            } else if (auto* ie = dynamic_cast<structured_control_flow::IfElse*>(&n)) {
                for (size_t i = 0; i < ie->size(); i++) {
                    scan(ie->at(i).first);
                }
            } else if (auto* seq = dynamic_cast<structured_control_flow::Sequence*>(&n)) {
                for (size_t i = 0; i < seq->size(); i++) {
                    scan(seq->at(i));
                }
            }
        };
    for (size_t i = 0; i < loop_body.size(); i++) {
        if (dynamic_cast<structured_control_flow::IfElse*>(&loop_body.at(i)) != nullptr) {
            has_guarded_copy = true;
        }
        scan(loop_body.at(i));
    }
    EXPECT_FALSE(has_guarded_copy);
    EXPECT_EQ(loop_async, 1u);
    EXPECT_EQ(loop_commit, 1u);
    EXPECT_EQ(loop_wait, 1u);
    EXPECT_TRUE(symbolic::eq(kloop.num_iterations(), symbolic::integer(3)));

    // The peeled last panel only drains (one wait, no prefetch).
    loop_async = count_cp_async(map_body.at(2));
    loop_commit = loop_wait = 0;
    scan(map_body.at(2));
    EXPECT_EQ(loop_async, 0u);
    EXPECT_EQ(loop_commit, 0u);
    EXPECT_EQ(loop_wait, 1u);
}

// Regression: a Padded double-buffer's stage bias must use the buffer's per-stage
// element count (padding included), not the plan's logical tile size — otherwise
// stage 1 addresses the wrong offset (silent wrong results, e.g. the StreamK GEMM).
TEST(SoftwarePipeliningTest, PaddedBufferStageBiasUsesBufferStride) {
    constexpr long PAD = 5; // buffer per-stage stride = TILE + PAD > the logical tile TILE
    builder::StructuredSDFGBuilder builder("sp_pad", FunctionType_CPU);
    auto& kloop = build(builder, /*K=*/4, /*shared=*/true, /*src_stride=*/1, /*wrap=*/false, /*pad=*/PAD);
    auto& sdfg = builder.subject();
    analysis::AnalysisManager am(sdfg);
    transformations::SoftwarePipelining sp(kloop, 2);
    ASSERT_TRUE(sp.can_be_applied(builder, am));
    sp.apply(builder, am);

    // Collect every TileCopyNode's biased buffer offset.
    std::vector<symbolic::Expression> offsets;
    std::function<void(structured_control_flow::ControlFlowNode&)> collect =
        [&](structured_control_flow::ControlFlowNode& node) {
            if (auto* b = dynamic_cast<structured_control_flow::Block*>(&node)) {
                for (auto& dn : b->dataflow().nodes()) {
                    if (auto* tc = dynamic_cast<tiles::TileCopyNode*>(&dn)) {
                        offsets.push_back(tc->plan().dst.offset());
                    }
                }
            } else if (auto* ie = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
                for (size_t i = 0; i < ie->size(); i++) {
                    collect(ie->at(i).first);
                }
            } else if (auto* seq = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
                for (size_t i = 0; i < seq->size(); i++) {
                    collect(seq->at(i));
                }
            } else if (auto* map = dynamic_cast<structured_control_flow::Map*>(&node)) {
                collect(map->root());
            } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
                collect(loop->root());
            }
        };
    collect(sdfg.root());
    ASSERT_FALSE(offsets.empty());

    // Some biased buffer offset must carry the padded per-stage stride (TILE + PAD)
    // as its stage coefficient — never the logical tile size (TILE), which was the
    // pre-fix bug. (mod() stays opaque symbolically, so match the coefficient.)
    const std::string padded = std::to_string(TILE + PAD);
    const std::string logical = std::to_string(TILE);
    bool found_padded_stride = false;
    for (const auto& off : offsets) {
        const std::string s = off->__str__();
        if (s.find(padded) != std::string::npos) {
            found_padded_stride = true;
        }
        EXPECT_EQ(s.find(logical), std::string::npos)
            << "stage bias used the logical tile size (" << logical << "), not the padded stride: " << s;
    }
    EXPECT_TRUE(found_padded_stride) << "no stage offset used the padded per-stage buffer stride";
}

namespace {

const std::string PRIVATE_SCHEDULE = "SP_PRIVATE_SCRATCHPAD";
const types::StorageType PRIVATE_LOCAL("SP_PRIVATE_LOCAL");
const data_flow::ImplementationType PRIVATE_IMPL{"SP_PRIVATE"};

// A scratchpad target whose loops never cooperate on a tile: every tile is staged privately in local
// memory, which it can fill asynchronously without barriers.
class PrivateScratchpadTarget : public tiles::TileTarget {
public:
    std::optional<tiles::AxisSchedule> classify(const structured_control_flow::ScheduleType&) const override {
        return std::nullopt;
    }
    tiles::Space space(tiles::Level level) const override {
        return level == tiles::Level::Device ? tiles::Space::Global : tiles::Space::Shared;
    }
    bool supports_cooperative_staging(const structured_control_flow::ScheduleType&) const override {
        return false;
    }
    types::StorageType storage_type(tiles::Space space) const override {
        return space == tiles::Space::Register ? PRIVATE_LOCAL : types::StorageType::CPU_Heap();
    }
    unsigned lane_width() const override {
        return 1;
    }
    data_flow::ImplementationType implementation_type() const override {
        return PRIVATE_IMPL;
    }
    bool supports_async_staging(const types::StorageType& storage) const override {
        return storage == PRIVATE_LOCAL;
    }
};

// map(PRIVATE_SCHEDULE) over i { for k in [0,K) { stage A -> buf; out = buf } }, with `out` also local but written
// by the compute rather than a copy. Returns the panel loop.
structured_control_flow::For&
build_private(builder::StructuredSDFGBuilder& builder, int K, const types::StorageType& local) {
    tiles::TileTargetRegistry::instance().register_target(PRIVATE_SCHEDULE, std::make_shared<PrivateScratchpadTarget>());
    types::Scalar f(types::PrimitiveType::Float);
    types::Pointer aptr(f);
    types::Array buf_type(local, 0, "", f, symbolic::integer(TILE));
    builder.add_container("A", aptr, true);
    builder.add_container("buf", buf_type);
    builder.add_container("out", buf_type);
    builder.add_container("i", types::Scalar(types::PrimitiveType::UInt64));
    builder.add_container("k", types::Scalar(types::PrimitiveType::UInt64));

    auto i = symbolic::symbol("i");
    auto& map = builder.add_map(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(4)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1)),
        structured_control_flow::ScheduleType(PRIVATE_SCHEDULE, structured_control_flow::ScheduleTypeCategory::Offloader)
    );
    auto k = symbolic::symbol("k");
    auto& kloop = builder.add_for(
        map.root(),
        k,
        symbolic::Lt(k, symbolic::integer(K)),
        symbolic::integer(0),
        symbolic::add(k, symbolic::integer(1))
    );
    add_copy(builder, kloop.root(), "A", "buf", aptr);
    auto& b = builder.add_block(kloop.root());
    auto& tk = builder.add_tasklet(b, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(b, builder.add_access(b, "buf"), tk, "_in", {symbolic::integer(0)}, buf_type);
    builder.add_computational_memlet(b, tk, "_out", builder.add_access(b, "out"), {symbolic::integer(0)}, buf_type);
    return kloop;
}

} // namespace

// A target supporting asynchronous private staging pipelines its local copy-in buffers without
// cooperative barriers; buffers written by the compute stay single-buffered.
TEST(SoftwarePipeliningTest, PrivateScratchpadTargetStagesCopiedInBuffers) {
    builder::StructuredSDFGBuilder builder("sp_private", FunctionType_CPU);
    auto& kloop = build_private(builder, /*K=*/4, PRIVATE_LOCAL);
    auto& sdfg = builder.subject();
    analysis::AnalysisManager am(sdfg);
    transformations::SoftwarePipelining sp(kloop, 2);
    ASSERT_TRUE(sp.can_be_applied(builder, am));
    sp.apply(builder, am);

    auto* outer = dynamic_cast<const types::Array*>(&sdfg.value_type("buf"));
    ASSERT_NE(outer, nullptr);
    EXPECT_TRUE(symbolic::eq(outer->num_elements(), symbolic::integer(2)));
    EXPECT_EQ(outer->storage_type(), PRIVATE_LOCAL);
    auto* out = dynamic_cast<const types::Array*>(&sdfg.value_type("out"));
    ASSERT_NE(out, nullptr);
    EXPECT_TRUE(symbolic::eq(out->num_elements(), symbolic::integer(TILE)));

    // Prologue and in-loop prefetch both copy asynchronously; pipeline nodes carry the target's implementation.
    auto& map_body = static_cast<structured_control_flow::Sequence&>(*kloop.get_parent());
    EXPECT_EQ(count_cp_async(map_body), 2u);
    size_t pipeline_nodes = 0;
    std::function<void(structured_control_flow::ControlFlowNode&)> scan =
        [&](structured_control_flow::ControlFlowNode& n) {
            if (auto* b = dynamic_cast<structured_control_flow::Block*>(&n)) {
                for (auto& node : b->dataflow().nodes()) {
                    auto* lib = dynamic_cast<data_flow::LibraryNode*>(&node);
                    if (dynamic_cast<tiles::PipelineCommitNode*>(&node) ||
                        dynamic_cast<tiles::PipelineWaitNode*>(&node)) {
                        EXPECT_EQ(lib->implementation_type(), PRIVATE_IMPL);
                        pipeline_nodes++;
                    }
                }
            } else if (auto* ie = dynamic_cast<structured_control_flow::IfElse*>(&n)) {
                for (size_t c = 0; c < ie->size(); c++) {
                    scan(ie->at(c).first);
                }
            } else if (auto* seq = dynamic_cast<structured_control_flow::Sequence*>(&n)) {
                for (size_t c = 0; c < seq->size(); c++) {
                    scan(seq->at(c));
                }
            } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&n)) {
                scan(loop->root());
            }
        };
    scan(map_body);
    // prologue commit, in-loop commit + wait, tail drain wait
    EXPECT_EQ(pipeline_nodes, 4u);
}

TEST(SoftwarePipeliningTest, PrivateScratchpadTargetRejectsUnsupportedStorage) {
    builder::StructuredSDFGBuilder builder("sp_private_heap", FunctionType_CPU);
    auto& kloop = build_private(builder, /*K=*/4, types::StorageType::CPU_Heap());
    analysis::AnalysisManager am(builder.subject());
    transformations::SoftwarePipelining sp(kloop, 2);
    EXPECT_FALSE(sp.can_be_applied(builder, am));
}

namespace {

// GPU map over i { stage A -> buf (TileCopyNode); compute buf -> C } -- the copy-in sits directly in
// the parallel map, with no sequential loop enclosing it. Returns the map.
structured_control_flow::Map& build_copy_in_map(builder::StructuredSDFGBuilder& builder) {
    types::Scalar f(types::PrimitiveType::Float);
    types::Pointer aptr(f);
    types::Array buf_type(types::StorageType::NV_Shared(), 0, "", f, symbolic::integer(TILE));
    builder.add_container("A", aptr, true);
    builder.add_container("buf", buf_type);
    builder.add_container("C", f, true);
    builder.add_container("i", types::Scalar(types::PrimitiveType::UInt64));
    builder.add_container("k", types::Scalar(types::PrimitiveType::UInt64));

    auto cuda_sched = cuda::ScheduleType_CUDA::create();
    cuda::ScheduleType_CUDA::dimension(cuda_sched, cuda::CUDADimension::X);
    cuda::ScheduleType_CUDA::block_size(cuda_sched, symbolic::integer(32));
    auto i = symbolic::symbol("i");
    auto& gmap = builder.add_map(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(64)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1)),
        cuda_sched
    );
    add_copy(builder, gmap.root(), "A", "buf", aptr);
    add_compute(builder, gmap.root(), "buf", buf_type);
    return gmap;
}

} // namespace

// copied_in_buffers reports the async-stageable buffers that cooperative copy-ins fill.
TEST(SoftwarePipeliningTest, CopiedInBuffersReportsStagedShared) {
    builder::StructuredSDFGBuilder builder("sp", FunctionType_CPU);
    auto& kloop = build(builder, /*K=*/4);
    EXPECT_EQ(
        transformations::SoftwarePipelining::copied_in_buffers(builder.subject(), kloop.root()),
        (std::set<std::string>{"buf"})
    );
}

// A buffer the enclosing tile target cannot async-stage (plain stack storage) is not reported.
TEST(SoftwarePipeliningTest, CopiedInBuffersIgnoresNonStageableStorage) {
    builder::StructuredSDFGBuilder builder("sp", FunctionType_CPU);
    auto& kloop = build(builder, /*K=*/4, /*shared=*/false);
    EXPECT_TRUE(transformations::SoftwarePipelining::copied_in_buffers(builder.subject(), kloop.root()).empty());
}

// The scan descends into conditionals, so a copy-in guarded by a boundary IfElse is still reported.
TEST(SoftwarePipeliningTest, CopiedInBuffersDescendsIntoGuard) {
    builder::StructuredSDFGBuilder builder("sp", FunctionType_CPU);
    auto& kloop = build_guarded(builder, /*K=*/4);
    EXPECT_EQ(
        transformations::SoftwarePipelining::copied_in_buffers(builder.subject(), kloop.root()),
        (std::set<std::string>{"buf"})
    );
}

// Whether a buffer is staged follows the enclosing target's supports_async_staging, not a hard-coded
// storage kind: the private scratchpad stages its local buffer but not plain heap storage.
TEST(SoftwarePipeliningTest, CopiedInBuffersHonorsTargetAsyncStaging) {
    builder::StructuredSDFGBuilder local("sp_private", FunctionType_CPU);
    auto& local_panel = build_private(local, /*K=*/4, PRIVATE_LOCAL);
    EXPECT_EQ(
        transformations::SoftwarePipelining::copied_in_buffers(local.subject(), local_panel.root()),
        (std::set<std::string>{"buf"})
    );

    builder::StructuredSDFGBuilder heap("sp_private_heap", FunctionType_CPU);
    auto& heap_panel = build_private(heap, /*K=*/4, types::StorageType::CPU_Heap());
    EXPECT_TRUE(transformations::SoftwarePipelining::copied_in_buffers(heap.subject(), heap_panel.root()).empty());
}

// staging_panels nominates the sequential loop enclosing a staged copy-in.
TEST(SoftwarePipeliningTest, StagingPanelsReturnsSequentialPanel) {
    builder::StructuredSDFGBuilder builder("sp", FunctionType_CPU);
    auto& kloop = build(builder, /*K=*/4);
    EXPECT_EQ(
        transformations::SoftwarePipelining::staging_panels(builder.subject(), builder.subject().root()),
        (std::vector<structured_control_flow::StructuredLoop*>{&kloop})
    );
}

// A copy-in sitting directly in a parallel map has no sequential iteration order to pipeline: it is
// still a staged buffer, but it nominates no panel.
TEST(SoftwarePipeliningTest, StagingPanelsSkipsCopyDirectlyInMap) {
    builder::StructuredSDFGBuilder builder("sp", FunctionType_CPU);
    auto& gmap = build_copy_in_map(builder);
    auto& sdfg = builder.subject();
    EXPECT_EQ(transformations::SoftwarePipelining::copied_in_buffers(sdfg, gmap.root()), (std::set<std::string>{"buf"}));
    EXPECT_TRUE(transformations::SoftwarePipelining::staging_panels(sdfg, sdfg.root()).empty());
}
