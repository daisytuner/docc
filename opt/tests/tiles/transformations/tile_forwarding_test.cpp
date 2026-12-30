#include "sdfg/tiles/transformations/tile_forwarding.h"

#include <gtest/gtest.h>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/tiles/library_nodes/tile_copy_node.h"
#include "sdfg/tiles/tiled_copy.h"
#include "sdfg/types/array.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/visitor/for_each.h"

using namespace sdfg;

namespace {

types::Scalar element() {
    return types::Scalar(types::PrimitiveType::Float);
}
types::Pointer pointer() {
    return types::Pointer(element());
}
types::Array buffer() {
    return types::Array(element(), symbolic::integer(4));
}

struct Program {
    builder::StructuredSDFGBuilder builder{"sdfg", FunctionType_CPU};

    Program() {
        for (auto name : {"A", "B", "C", "D"}) {
            builder.add_container(name, pointer(), true);
        }
        for (auto name : {"L1", "L2"}) {
            builder.add_container(name, buffer());
        }
    }

    /// Copies the 4 elements of @p global from @p offset into or out of @p local.
    structured_control_flow::Block& copy(
        const std::string& global,
        int64_t offset,
        const std::string& local,
        tiles::CopyDirection direction,
        structured_control_flow::Sequence* parent = nullptr
    ) {
        auto& block = builder.add_block(parent ? *parent : builder.subject().root());
        tiles::TiledCopy plan;
        plan.src = tiles::Layout({symbolic::integer(4)}, {symbolic::integer(1)}, symbolic::integer(offset));
        plan.dst = tiles::Layout({symbolic::integer(4)}, {symbolic::integer(1)}, symbolic::zero());
        plan.atom = tiles::CopyAtom::ScalarSync;
        auto& node = builder.add_library_node<
            tiles::TileCopyNode>(block, DebugInfo(), data_flow::ImplementationType{"DUMMY"}, plan, direction, 16u);
        bool in = direction == tiles::CopyDirection::In;
        builder
            .add_computational_memlet(block, builder.add_access(block, in ? local : global), node, "_dst", {}, pointer());
        builder
            .add_computational_memlet(block, builder.add_access(block, in ? global : local), node, "_src", {}, pointer());
        return block;
    }

    /// dst[write] = src[read], with the subsets typed after the containers.
    structured_control_flow::Block& assign(
        const std::string& src,
        const symbolic::Expression& read,
        const std::string& dst,
        const symbolic::Expression& write,
        structured_control_flow::Sequence* parent = nullptr
    ) {
        auto& block = builder.add_block(parent ? *parent : builder.subject().root());
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        auto type = [&](const std::string& name) {
            return builder.declared_type(name);
        };
        builder.add_computational_memlet(block, builder.add_access(block, src), tasklet, "_in", {read}, *type(src));
        builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, dst), {write}, *type(dst));
        return block;
    }

    /// A loop of 4 iterations at the end of the root; its body.
    structured_control_flow::Sequence& loop() {
        auto i = symbolic::symbol("i");
        if (!builder.subject().exists("i")) {
            builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
        }
        return builder
            .add_for(
                builder.subject().root(),
                i,
                symbolic::Lt(i, symbolic::integer(4)),
                symbolic::zero(),
                symbolic::add(i, symbolic::one())
            )
            .root();
    }
};

auto at(int64_t index) {
    return symbolic::integer(index);
}

} // namespace

TEST(TileForwardingTest, CopyInTakesTheTileAnEarlierCopyInLeft) {
    // L1 = A[4:8]; C[0] = L1[0]; L2 = A[4:8]; D[0] = L2[1]
    Program p;
    auto& earlier = p.copy("A", 4, "L1", tiles::CopyDirection::In);
    p.assign("L1", at(0), "C", at(0));
    auto& later = p.copy("A", 4, "L2", tiles::CopyDirection::In);
    p.assign("L2", at(1), "D", at(0));
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    transformations::TileForwarding forwarding(earlier, later);
    ASSERT_TRUE(forwarding.can_be_applied(p.builder, analysis_manager));
    forwarding.apply(p.builder, analysis_manager);
    auto& root = p.builder.subject().root();
    ASSERT_EQ(root.size(), 3u);
    EXPECT_FALSE(p.builder.subject().exists("L2"));
    auto& use = static_cast<structured_control_flow::Block&>(root.at(2));
    bool reads_l1 = false;
    for (auto* node : use.dataflow().data_nodes()) {
        reads_l1 |= node->data() == "L1";
    }
    EXPECT_TRUE(reads_l1);
}

TEST(TileForwardingTest, CopyInTakesTheTileAnEarlierCopyOutLeft) {
    // L1[0] = C[0]; B[4:8] = L1; L2 = B[4:8]; D[0] = L2[0]
    Program p;
    p.assign("C", at(0), "L1", at(0));
    auto& earlier = p.copy("B", 4, "L1", tiles::CopyDirection::Out);
    auto& later = p.copy("B", 4, "L2", tiles::CopyDirection::In);
    p.assign("L2", at(0), "D", at(0));
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    EXPECT_TRUE(transformations::TileForwarding(earlier, later).can_be_applied(p.builder, analysis_manager));
}

TEST(TileForwardingTest, WriteOfTheTileBetweenKeepsTheCopy) {
    // L1 = A[4:8]; A[5] = C[0]; L2 = A[4:8]: the tile changed.
    Program p;
    auto& earlier = p.copy("A", 4, "L1", tiles::CopyDirection::In);
    p.assign("C", at(0), "A", at(5));
    auto& later = p.copy("A", 4, "L2", tiles::CopyDirection::In);
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    EXPECT_FALSE(transformations::TileForwarding(earlier, later).can_be_applied(p.builder, analysis_manager));
}

TEST(TileForwardingTest, WriteOutsideTheTileBetweenKeepsTheForwarding) {
    // L1 = A[4:8]; A[0] = C[0]; L2 = A[4:8]: the tile did not change.
    Program p;
    auto& earlier = p.copy("A", 4, "L1", tiles::CopyDirection::In);
    p.assign("C", at(0), "A", at(0));
    auto& later = p.copy("A", 4, "L2", tiles::CopyDirection::In);
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    EXPECT_TRUE(transformations::TileForwarding(earlier, later).can_be_applied(p.builder, analysis_manager));
}

TEST(TileForwardingTest, WriteOfTheEarlierBufferBetweenKeepsTheCopy) {
    // L1 = A[4:8]; L1[0] = C[0]; L2 = A[4:8]: the buffer no longer holds the tile.
    Program p;
    auto& earlier = p.copy("A", 4, "L1", tiles::CopyDirection::In);
    p.assign("C", at(0), "L1", at(0));
    auto& later = p.copy("A", 4, "L2", tiles::CopyDirection::In);
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    EXPECT_FALSE(transformations::TileForwarding(earlier, later).can_be_applied(p.builder, analysis_manager));
}

TEST(TileForwardingTest, OtherRegionKeepsTheCopy) {
    Program p;
    auto& earlier = p.copy("A", 4, "L1", tiles::CopyDirection::In);
    auto& later = p.copy("A", 8, "L2", tiles::CopyDirection::In);
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    EXPECT_FALSE(transformations::TileForwarding(earlier, later).can_be_applied(p.builder, analysis_manager));
}

TEST(TileForwardingTest, LaterBufferWrittenAfterKeepsTheCopy) {
    // L1 = A[4:8]; L2 = A[4:8]; L2[0] = C[0]; D[0] = L1[0]: renamed, the write would change what L1 holds.
    Program p;
    auto& earlier = p.copy("A", 4, "L1", tiles::CopyDirection::In);
    auto& later = p.copy("A", 4, "L2", tiles::CopyDirection::In);
    p.assign("C", at(0), "L2", at(0));
    p.assign("L1", at(0), "D", at(0));
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    EXPECT_FALSE(transformations::TileForwarding(earlier, later).can_be_applied(p.builder, analysis_manager));
}

TEST(TileForwardingTest, LaterBufferWrittenAfterTakesTheEarlierOneNoLongerUsed) {
    // L1[0] = C[0]; B[4:8] = L1; L2 = B[4:8]; L2[1] = C[0]; D[0] = L2[1]: L1 is not used again, so L2 may be L1.
    Program p;
    p.assign("C", at(0), "L1", at(0));
    auto& earlier = p.copy("B", 4, "L1", tiles::CopyDirection::Out);
    auto& later = p.copy("B", 4, "L2", tiles::CopyDirection::In);
    p.assign("C", at(0), "L2", at(1));
    p.assign("L2", at(1), "D", at(0));
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    transformations::TileForwarding forwarding(earlier, later);
    ASSERT_TRUE(forwarding.can_be_applied(p.builder, analysis_manager));
    forwarding.apply(p.builder, analysis_manager);
    EXPECT_FALSE(p.builder.subject().exists("L2"));
}

TEST(TileForwardingTest, LaterBufferWrittenKeepsTheCopyTheNextIterationReadsTheEarlierOne) {
    // for i: { D[0] = L1[1]; B[4:8] = L1; L2 = B[4:8]; L2[1] = C[0] }: renamed, the next iteration would read C[0].
    Program p;
    auto& body = p.loop();
    p.assign("L1", at(1), "D", at(0), &body);
    auto& earlier = p.copy("B", 4, "L1", tiles::CopyDirection::Out, &body);
    auto& later = p.copy("B", 4, "L2", tiles::CopyDirection::In, &body);
    p.assign("C", at(0), "L2", at(1), &body);
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    EXPECT_FALSE(transformations::TileForwarding(earlier, later).can_be_applied(p.builder, analysis_manager));
}

TEST(TileForwardingTest, LaterBufferWrittenKeepsTheCopyTheEarlierOneIsReadAfterTheLoop) {
    // for i: { B[4:8] = L1; L2 = B[4:8]; L2[1] = C[0] }; D[0] = L1[1]
    Program p;
    auto& body = p.loop();
    auto& earlier = p.copy("B", 4, "L1", tiles::CopyDirection::Out, &body);
    auto& later = p.copy("B", 4, "L2", tiles::CopyDirection::In, &body);
    p.assign("C", at(0), "L2", at(1), &body);
    p.assign("L1", at(1), "D", at(0));
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    EXPECT_FALSE(transformations::TileForwarding(earlier, later).can_be_applied(p.builder, analysis_manager));
}

TEST(TileForwardingTest, LaterBufferWrittenTakesTheEarlierOneEachIterationCopiesAnew) {
    // for i: { L1 = A[4:8]; D[0] = L1[0]; L2 = A[4:8]; L2[1] = C[0]; D[1] = L2[1] }: each iteration overwrites L1.
    Program p;
    auto& body = p.loop();
    auto& earlier = p.copy("A", 4, "L1", tiles::CopyDirection::In, &body);
    p.assign("L1", at(0), "D", at(0), &body);
    auto& later = p.copy("A", 4, "L2", tiles::CopyDirection::In, &body);
    p.assign("C", at(0), "L2", at(1), &body);
    p.assign("L2", at(1), "D", at(1), &body);
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    EXPECT_TRUE(transformations::TileForwarding(earlier, later).can_be_applied(p.builder, analysis_manager));
}

TEST(TileForwardingTest, SerializationRoundTrip) {
    Program p;
    auto& earlier = p.copy("A", 4, "L1", tiles::CopyDirection::In);
    auto& later = p.copy("A", 4, "L2", tiles::CopyDirection::In);
    nlohmann::json j;
    transformations::TileForwarding(earlier, later).to_json(j);
    EXPECT_EQ(j["transformation_type"], "TileForwarding");
    nlohmann::json again;
    transformations::TileForwarding::from_json(p.builder, j).to_json(again);
    EXPECT_EQ(j, again);
}

TEST(TileForwardingTest, MixedWidthWriteOfTheTileBetweenKeepsTheCopy) {
    // L1 = A[4:8]; ((uint8_t*)A)[20] = 0; L2 = A[4:8]: byte 20 lies in float A[5], so the tile changed.
    Program p;
    auto& earlier = p.copy("A", 4, "L1", tiles::CopyDirection::In);
    types::Scalar byte(types::PrimitiveType::UInt8);
    auto& block = p.builder.add_block(p.builder.subject().root());
    auto& tasklet = p.builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    p.builder.add_computational_memlet(block, p.builder.add_constant(block, "0", byte), tasklet, "_in", {}, byte);
    p.builder.add_computational_memlet(
        block, tasklet, "_out", p.builder.add_access(block, "A"), {at(20)}, types::Pointer(byte)
    );
    auto& later = p.copy("A", 4, "L2", tiles::CopyDirection::In);
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    EXPECT_FALSE(transformations::TileForwarding(earlier, later).can_be_applied(p.builder, analysis_manager));
}

namespace {

/// A of 8 x 4 floats in memory; W a buffer of its 8 rows, P one of 2, and a loop over h < rows / 2.
struct Rows {
    builder::StructuredSDFGBuilder builder{"rows", FunctionType_CPU};
    types::Array row{element(), symbolic::integer(4)};
    symbolic::Symbol h = symbolic::symbol("h");

    Rows() {
        for (auto name : {"A", "C", "D"}) {
            builder.add_container(name, pointer(), true);
        }
        builder.add_container("W", types::Array(row, symbolic::integer(8)));
        builder.add_container("P", types::Array(row, symbolic::integer(2)));
        builder.add_container("h", types::Scalar(types::PrimitiveType::Int64));
    }

    /// Copies @p rows rows of A from row @p first into or out of @p local, in @p parent.
    structured_control_flow::Block& copy(
        structured_control_flow::Sequence& parent,
        const symbolic::Expression& first,
        int64_t rows,
        const std::string& local,
        tiles::CopyDirection direction
    ) {
        auto& block = builder.add_block(parent);
        tiles::TiledCopy plan;
        plan.src = tiles::Layout(
            {symbolic::integer(rows), symbolic::integer(4)},
            {symbolic::integer(4), symbolic::one()},
            symbolic::mul(symbolic::integer(4), first)
        );
        plan.dst = tiles::Layout(
            {symbolic::integer(rows), symbolic::integer(4)}, {symbolic::integer(4), symbolic::one()}, symbolic::zero()
        );
        auto& node = builder.add_library_node<
            tiles::TileCopyNode>(block, DebugInfo(), data_flow::ImplementationType{"DUMMY"}, plan, direction, 16u);
        bool in = direction == tiles::CopyDirection::In;
        builder
            .add_computational_memlet(block, builder.add_access(block, in ? local : "A"), node, "_dst", {}, pointer());
        builder
            .add_computational_memlet(block, builder.add_access(block, in ? "A" : local), node, "_src", {}, pointer());
        return block;
    }

    /// dst[write] = src[read], each an element of a buffer of rows or of a pointer.
    structured_control_flow::Block& assign(
        structured_control_flow::Sequence& parent,
        const std::string& src,
        data_flow::Subset read,
        const std::string& dst,
        data_flow::Subset write
    ) {
        auto& block = builder.add_block(parent);
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        auto& sdfg = builder.subject();
        builder.add_computational_memlet(block, builder.add_access(block, src), tasklet, "_in", read, sdfg.type(src));
        builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, dst), write, sdfg.type(dst));
        return block;
    }

    structured_control_flow::StructuredLoop& loop(int64_t count) {
        return builder.add_for(
            builder.subject().root(),
            h,
            symbolic::Lt(h, symbolic::integer(count)),
            symbolic::zero(),
            symbolic::add(h, symbolic::one())
        );
    }

    /// The subsets the accesses of @p container in @p scope take.
    std::vector<data_flow::Subset> subsets(structured_control_flow::ControlFlowNode& scope, const std::string& container) {
        std::vector<data_flow::Subset> found;
        visitor::for_each_block(scope, [&](structured_control_flow::Block& block) {
            for (auto& memlet : block.dataflow().edges()) {
                for (auto* end : {&memlet.src(), &memlet.dst()}) {
                    auto* access = dynamic_cast<const data_flow::AccessNode*>(end);
                    if (access && access->data() == container && !memlet.subset().empty()) {
                        found.push_back(memlet.subset());
                    }
                }
            }
        });
        return found;
    }
};

/// The local buffer the tile copy in @p node copies, empty if it holds none.
std::string staging_copy_of(structured_control_flow::ControlFlowNode& node) {
    auto* block = dynamic_cast<structured_control_flow::Block*>(&node);
    if (!block) {
        return "";
    }
    for (auto* library_node : block->dataflow().library_nodes()) {
        auto* copy = dynamic_cast<tiles::TileCopyNode*>(library_node);
        if (!copy) {
            continue;
        }
        auto connector = copy->direction() == tiles::CopyDirection::In ? "_dst" : "_src";
        for (auto& memlet : block->dataflow().in_edges(*copy)) {
            if (memlet.dst_conn() == connector) {
                return static_cast<const data_flow::AccessNode&>(memlet.src()).data();
            }
        }
    }
    return "";
}

bool same_subset(const data_flow::Subset& a, const data_flow::Subset& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t d = 0; d < a.size(); ++d) {
        if (!symbolic::eq(symbolic::expand(a[d]), symbolic::expand(b[d]))) {
            return false;
        }
    }
    return true;
}

} // namespace

TEST(SubtileForwardingTest, ScatterReadsTheRowsOfEachIterationInTheWholeTile) {
    // W = A[0:8]; for h < 4: { P = A[2h:2h+2]; C[h] = P[1][2] }
    Rows p;
    auto& root = p.builder.subject().root();
    auto& whole = p.copy(root, symbolic::zero(), 8, "W", tiles::CopyDirection::In);
    auto& loop = p.loop(4);
    auto& part = p.copy(loop.root(), symbolic::mul(symbolic::integer(2), p.h), 2, "P", tiles::CopyDirection::In);
    p.assign(loop.root(), "P", {symbolic::one(), symbolic::integer(2)}, "C", {p.h});
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    transformations::SubtileForwarding forwarding(whole, loop, part);
    ASSERT_TRUE(forwarding.can_be_applied(p.builder, analysis_manager));
    forwarding.apply(p.builder, analysis_manager);

    EXPECT_EQ(loop.root().size(), 1u);
    EXPECT_FALSE(p.builder.subject().exists("P"));
    auto reads = p.subsets(loop, "W");
    ASSERT_EQ(reads.size(), 1u);
    EXPECT_TRUE(same_subset(
        reads[0], {symbolic::add(symbolic::mul(symbolic::integer(2), p.h), symbolic::one()), symbolic::integer(2)}
    ));
}

TEST(SubtileForwardingTest, ScatterKeepsTheCopyIfTheTileChangesBetween) {
    // W = A[0:8]; A[5] = D[0]; for h < 4: P = A[2h:2h+2]
    Rows p;
    auto& root = p.builder.subject().root();
    auto& whole = p.copy(root, symbolic::zero(), 8, "W", tiles::CopyDirection::In);
    p.assign(root, "D", {symbolic::zero()}, "A", {symbolic::integer(5)});
    auto& loop = p.loop(4);
    auto& part = p.copy(loop.root(), symbolic::mul(symbolic::integer(2), p.h), 2, "P", tiles::CopyDirection::In);
    p.assign(loop.root(), "P", {symbolic::zero(), symbolic::zero()}, "C", {p.h});
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    EXPECT_FALSE(transformations::SubtileForwarding(whole, loop, part).can_be_applied(p.builder, analysis_manager));
}

TEST(SubtileForwardingTest, ScatterKeepsTheCopyOfRowsBeyondTheWholeTile) {
    // W = A[0:8]; for h < 5: P = A[2h:2h+2], the last iteration's rows beyond W's
    Rows p;
    auto& root = p.builder.subject().root();
    auto& whole = p.copy(root, symbolic::zero(), 8, "W", tiles::CopyDirection::In);
    auto& loop = p.loop(5);
    auto& part = p.copy(loop.root(), symbolic::mul(symbolic::integer(2), p.h), 2, "P", tiles::CopyDirection::In);
    p.assign(loop.root(), "P", {symbolic::zero(), symbolic::zero()}, "C", {p.h});
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    EXPECT_FALSE(transformations::SubtileForwarding(whole, loop, part).can_be_applied(p.builder, analysis_manager));
}

TEST(SubtileForwardingTest, GatherComputesTheRowsOfEachIterationInTheWholeTile) {
    // for h < 4: { P[0][0] = C[h]; A[2h:2h+2] = P }; W = A[0:8]; D[0] = W[3][1]
    Rows p;
    auto& root = p.builder.subject().root();
    auto& loop = p.loop(4);
    p.assign(loop.root(), "C", {p.h}, "P", {symbolic::zero(), symbolic::zero()});
    auto& part = p.copy(loop.root(), symbolic::mul(symbolic::integer(2), p.h), 2, "P", tiles::CopyDirection::Out);
    auto& whole = p.copy(root, symbolic::zero(), 8, "W", tiles::CopyDirection::In);
    p.assign(root, "W", {symbolic::integer(3), symbolic::one()}, "D", {symbolic::zero()});
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    transformations::SubtileForwarding forwarding(whole, loop, part);
    ASSERT_TRUE(forwarding.can_be_applied(p.builder, analysis_manager));
    forwarding.apply(p.builder, analysis_manager);

    EXPECT_EQ(root.size(), 2u);
    EXPECT_FALSE(p.builder.subject().exists("P"));
    auto writes = p.subsets(loop, "W");
    ASSERT_EQ(writes.size(), 1u);
    EXPECT_TRUE(same_subset(writes[0], {symbolic::mul(symbolic::integer(2), p.h), symbolic::zero()}));
    // The copy out of each iteration's rows stays, from the whole buffer.
    auto copy = staging_copy_of(loop.root().at(1));
    EXPECT_EQ(copy, "W");
}

TEST(SubtileForwardingTest, GatherKeepsTheCopyIfTheIterationsMissRows) {
    // for h < 3: A[2h:2h+2] = P; W = A[0:8]: rows 6 and 7 come from memory
    Rows p;
    auto& root = p.builder.subject().root();
    auto& loop = p.loop(3);
    p.assign(loop.root(), "C", {p.h}, "P", {symbolic::zero(), symbolic::zero()});
    auto& part = p.copy(loop.root(), symbolic::mul(symbolic::integer(2), p.h), 2, "P", tiles::CopyDirection::Out);
    auto& whole = p.copy(root, symbolic::zero(), 8, "W", tiles::CopyDirection::In);
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    EXPECT_FALSE(transformations::SubtileForwarding(whole, loop, part).can_be_applied(p.builder, analysis_manager));
}

TEST(SubtileForwardingTest, GatherKeepsTheCopyIfTheLoopWritesTheTileElsewhere) {
    // for h < 4: { P[0][0] = C[h]; A[2h:2h+2] = P; A[0] = D[0] }; W = A[0:8]: W would miss D[0].
    Rows p;
    auto& root = p.builder.subject().root();
    auto& loop = p.loop(4);
    p.assign(loop.root(), "C", {p.h}, "P", {symbolic::zero(), symbolic::zero()});
    auto& part = p.copy(loop.root(), symbolic::mul(symbolic::integer(2), p.h), 2, "P", tiles::CopyDirection::Out);
    p.assign(loop.root(), "D", {symbolic::zero()}, "A", {symbolic::zero()});
    auto& whole = p.copy(root, symbolic::zero(), 8, "W", tiles::CopyDirection::In);
    p.assign(root, "W", {symbolic::zero(), symbolic::zero()}, "D", {symbolic::one()});
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    EXPECT_FALSE(transformations::SubtileForwarding(whole, loop, part).can_be_applied(p.builder, analysis_manager));
}

TEST(SubtileForwardingTest, ScatterKeepsTheCopyOfRowsIterationsShareAndChange) {
    // W = A[0:8]; for h < 4: { P = A[0:2]; C[h] = P[0][0]; P[0][0] = D[0] }: each iteration reads A[0] anew.
    Rows p;
    auto& root = p.builder.subject().root();
    auto& whole = p.copy(root, symbolic::zero(), 8, "W", tiles::CopyDirection::In);
    auto& loop = p.loop(4);
    auto& part = p.copy(loop.root(), symbolic::zero(), 2, "P", tiles::CopyDirection::In);
    p.assign(loop.root(), "P", {symbolic::zero(), symbolic::zero()}, "C", {p.h});
    p.assign(loop.root(), "D", {symbolic::zero()}, "P", {symbolic::zero(), symbolic::zero()});
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    EXPECT_FALSE(transformations::SubtileForwarding(whole, loop, part).can_be_applied(p.builder, analysis_manager));
}

TEST(SubtileForwardingTest, ScatterKeepsTheCopyIfTheLoopReadsThePreviousRows) {
    // W = A[0:8]; for h < 4: { C[h] = P[0][0]; P = A[2h:2h+2] }: C takes the previous iteration's rows.
    Rows p;
    auto& root = p.builder.subject().root();
    auto& whole = p.copy(root, symbolic::zero(), 8, "W", tiles::CopyDirection::In);
    auto& loop = p.loop(4);
    p.assign(loop.root(), "P", {symbolic::zero(), symbolic::zero()}, "C", {p.h});
    auto& part = p.copy(loop.root(), symbolic::mul(symbolic::integer(2), p.h), 2, "P", tiles::CopyDirection::In);
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    EXPECT_FALSE(transformations::SubtileForwarding(whole, loop, part).can_be_applied(p.builder, analysis_manager));
}

TEST(SubtileForwardingTest, SerializationRoundTrip) {
    Rows p;
    auto& root = p.builder.subject().root();
    auto& whole = p.copy(root, symbolic::zero(), 8, "W", tiles::CopyDirection::In);
    auto& loop = p.loop(4);
    auto& part = p.copy(loop.root(), symbolic::mul(symbolic::integer(2), p.h), 2, "P", tiles::CopyDirection::In);
    nlohmann::json j;
    transformations::SubtileForwarding(whole, loop, part).to_json(j);
    EXPECT_EQ(j["transformation_type"], "SubtileForwarding");
    nlohmann::json again;
    transformations::SubtileForwarding::from_json(p.builder, j).to_json(again);
    EXPECT_EQ(j, again);
}
