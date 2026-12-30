#include "sdfg/memory/liveness.h"

#include <gtest/gtest.h>

#include <tuple>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/array.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"

using namespace sdfg;

namespace {

const types::Scalar FLOAT(types::PrimitiveType::Float);
const types::Pointer POINTER(FLOAT);
const types::Array TILE(FLOAT, symbolic::integer(4));

struct Program {
    builder::StructuredSDFGBuilder builder{"sdfg_liveness", FunctionType_CPU};

    Program() {
        builder.add_container("A", POINTER, true);
        builder.add_container("B", POINTER, true);
        builder.add_container("T", TILE);
        builder.add_container("s", FLOAT);
        builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
    }

    structured_control_flow::Sequence& root() {
        return builder.subject().root();
    }

    const types::IType& type(const std::string& name) {
        if (name == "T") {
            return TILE;
        }
        return name == "s" ? static_cast<const types::IType&>(FLOAT) : POINTER;
    }

    data_flow::Subset at(const std::string& name, int64_t index) {
        return name == "s" ? data_flow::Subset{} : data_flow::Subset{symbolic::integer(index)};
    }

    /// dst[write] = src[read] in @p parent.
    structured_control_flow::Block& assign(
        structured_control_flow::Sequence& parent,
        const std::string& src,
        int64_t read,
        const std::string& dst,
        int64_t write
    ) {
        auto& block = builder.add_block(parent);
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder
            .add_computational_memlet(block, builder.add_access(block, src), tasklet, "_in", at(src, read), type(src));
        builder
            .add_computational_memlet(block, tasklet, "_out", builder.add_access(block, dst), at(dst, write), type(dst));
        return block;
    }

    /// T = A @ B over 2 x 2 matrices in @p parent: a write of every element of T.
    structured_control_flow::Block& matmul(structured_control_flow::Sequence& parent) {
        auto& block = builder.add_block(parent);
        symbolic::MultiExpression shape{symbolic::integer(2), symbolic::integer(2)};
        auto& node = builder.add_library_node<math::tensor::MatMulNode>(
            block, DebugInfo(), math::tensor::TensorLayout(shape), math::tensor::TensorLayout(shape)
        );
        builder.add_computational_memlet(block, builder.add_access(block, "A"), node, "A", {}, POINTER);
        builder.add_computational_memlet(block, builder.add_access(block, "B"), node, "B", {}, POINTER);
        builder.add_computational_memlet(block, builder.add_access(block, "T"), node, "Y", {}, POINTER);
        return block;
    }
};

} // namespace

TEST(LivenessTest, ContainerIsLiveUntilItsLastRead) {
    // T[0] = A[0]; B[0] = T[0]
    Program p;
    auto& write = p.assign(p.root(), "A", 0, "T", 0);
    auto& read = p.assign(p.root(), "T", 0, "B", 0);
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    auto& liveness = analysis_manager.get<memory::Liveness>();
    EXPECT_TRUE(liveness.live_after(write, "T"));
    EXPECT_FALSE(liveness.live_after(read, "T"));
    // Writing one element leaves the others to be read.
    EXPECT_TRUE(liveness.live_before(write, "T"));
}

TEST(LivenessTest, WholeWriteKills) {
    // B[0] = T[0]; T = A @ B; B[1] = T[1]
    Program p;
    auto& read = p.assign(p.root(), "T", 0, "B", 0);
    auto& whole = p.matmul(p.root());
    p.assign(p.root(), "T", 1, "B", 1);
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    auto& liveness = analysis_manager.get<memory::Liveness>();
    EXPECT_FALSE(liveness.live_after(read, "T"));
    EXPECT_FALSE(liveness.live_before(whole, "T"));
    EXPECT_TRUE(liveness.live_after(whole, "T"));
}

TEST(LivenessTest, ScalarWriteKills) {
    // B[0] = s; s = A[0]; B[1] = s
    Program p;
    auto& read = p.assign(p.root(), "s", 0, "B", 0);
    auto& write = p.assign(p.root(), "A", 0, "s", 0);
    p.assign(p.root(), "s", 0, "B", 1);
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    auto& liveness = analysis_manager.get<memory::Liveness>();
    EXPECT_FALSE(liveness.live_after(read, "s"));
    EXPECT_TRUE(liveness.live_after(write, "s"));
}

TEST(LivenessTest, LoopCarriesALaterIterationsRead) {
    // for i: { B[0] = T[0]; T[0] = A[0] }: the next iteration reads what this one wrote.
    Program p;
    auto i = symbolic::symbol("i");
    auto& loop = p.builder.add_for(
        p.root(), i, symbolic::Lt(i, symbolic::integer(4)), symbolic::zero(), symbolic::add(i, symbolic::one())
    );
    p.assign(loop.root(), "T", 0, "B", 0);
    auto& write = p.assign(loop.root(), "A", 0, "T", 0);
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    auto& liveness = analysis_manager.get<memory::Liveness>();
    EXPECT_TRUE(liveness.live_after(write, "T"));
    EXPECT_FALSE(liveness.live_after(loop, "T"));
}

TEST(LivenessTest, MapWritingEveryElementKills) {
    // for i: { map j < n: T[j] = A[j] (+ T[j]); B[0] = T[0] }: a map writing all 4 elements of T without reading it
    // leaves nothing of the previous iteration's T to read; one writing 3 or adding to T does not.
    for (auto [extent, accumulates, kills] : {std::tuple{4, false, true}, {3, false, false}, {4, true, false}}) {
        Program p;
        p.builder.add_container("j", types::Scalar(types::PrimitiveType::Int64));
        auto i = symbolic::symbol("i");
        auto j = symbolic::symbol("j");
        auto& loop = p.builder.add_for(
            p.root(), i, symbolic::Lt(i, symbolic::integer(4)), symbolic::zero(), symbolic::add(i, symbolic::one())
        );
        auto& map = p.builder.add_map(
            loop.root(),
            j,
            symbolic::Lt(j, symbolic::integer(extent)),
            symbolic::zero(),
            symbolic::add(j, symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        auto& block = p.builder.add_block(map.root());
        auto& tasklet = p.builder.add_tasklet(
            block,
            accumulates ? data_flow::TaskletCode::fp_add : data_flow::TaskletCode::assign,
            "_out",
            accumulates ? std::vector<std::string>{"_in1", "_in2"} : std::vector<std::string>{"_in"}
        );
        p.builder.add_computational_memlet(
            block, p.builder.add_access(block, "A"), tasklet, accumulates ? "_in1" : "_in", {j}, POINTER
        );
        if (accumulates) {
            p.builder.add_computational_memlet(block, p.builder.add_access(block, "T"), tasklet, "_in2", {j}, TILE);
        }
        p.builder.add_computational_memlet(block, tasklet, "_out", p.builder.add_access(block, "T"), {j}, TILE);
        auto& read = p.assign(loop.root(), "T", 0, "B", 0);
        analysis::AnalysisManager analysis_manager(p.builder.subject());
        auto& liveness = analysis_manager.get<memory::Liveness>();
        EXPECT_EQ(liveness.live_before(map, "T"), !kills) << extent << " " << accumulates;
        EXPECT_EQ(liveness.live_after(read, "T"), !kills) << extent << " " << accumulates;
    }
}

TEST(LivenessTest, ArgumentsAreLiveAtTheExit) {
    // B[0] = A[0]
    Program p;
    auto& write = p.assign(p.root(), "A", 0, "B", 0);
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    auto& liveness = analysis_manager.get<memory::Liveness>();
    EXPECT_TRUE(liveness.live_after(write, "B"));
    EXPECT_FALSE(liveness.live_after(write, "T"));
}

TEST(LivenessTest, WhileExitConditionAndCarriedValuesAreLive) {
    // while (true) { if (i >= 4) break; B[0] = T[0]; T[0] = A[0]; i = ... }: the exit test reads i on entry, and the
    // next iteration reads what this one wrote to T.
    Program p;
    auto i = symbolic::symbol("i");
    auto& loop = p.builder.add_while(p.root());
    auto& exit = p.builder.add_if_else(loop.root());
    auto& leave = p.builder.add_case(exit, symbolic::Ge(i, symbolic::integer(4)));
    p.builder.add_break(leave);
    p.assign(loop.root(), "T", 0, "B", 0);
    auto& write = p.assign(loop.root(), "A", 0, "T", 0);
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    auto& liveness = analysis_manager.get<memory::Liveness>();
    EXPECT_TRUE(liveness.live_before(loop, "i"));
    EXPECT_TRUE(liveness.live_after(write, "i"));
    EXPECT_TRUE(liveness.live_after(write, "T"));
    EXPECT_FALSE(liveness.live_after(loop, "T"));
}

TEST(LivenessTest, ContinueSkipsToTheNextIteration) {
    // while (true) { if (i >= 4) break; if (i < 2) continue; B[0] = T[0]; T[0] = A[0] }
    Program p;
    auto i = symbolic::symbol("i");
    auto& loop = p.builder.add_while(p.root());
    auto& exit = p.builder.add_if_else(loop.root());
    p.builder.add_break(p.builder.add_case(exit, symbolic::Ge(i, symbolic::integer(4))));
    auto& skip = p.builder.add_if_else(loop.root());
    auto& skipped = p.builder.add_case(skip, symbolic::Lt(i, symbolic::integer(2)));
    auto& next = p.builder.add_continue(skipped);
    p.assign(loop.root(), "T", 0, "B", 0);
    p.assign(loop.root(), "A", 0, "T", 0);
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    auto& liveness = analysis_manager.get<memory::Liveness>();
    // A continue leads back to the exit test and to the read of T in a later iteration.
    EXPECT_TRUE(liveness.live_after(next, "i"));
    EXPECT_TRUE(liveness.live_after(next, "T"));
}
