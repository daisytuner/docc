#include "sdfg/passes/offloading/device_resident_arg_promotion_pass.h"

#include <gtest/gtest.h>

#include <string>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/targets/cuda/cuda_data_offloading_node.h"
#include "sdfg/targets/offloading/data_offloading_node.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"

using namespace sdfg;
using offloading::BufferLifecycle;
using offloading::DataTransferDirection;

namespace {

const types::Scalar FLOAT(types::PrimitiveType::Float);
const types::Pointer POINTER(FLOAT);

/// Pointer arguments staged through device buffers, as offloading leaves them: each buffer is allocated with a copy
/// in, used by kernels, copied out and freed.
struct Program {
    builder::StructuredSDFGBuilder builder{"sdfg_residency", FunctionType_CPU};

    structured_control_flow::Sequence& root() {
        return builder.subject().root();
    }

    void offload(
        const std::string& host, const std::string& dev, DataTransferDirection direction, BufferLifecycle lifecycle
    ) {
        offloading::add_offloading_block<cuda::CUDADataOffloadingNode>(
            builder,
            root(),
            host,
            dev,
            direction,
            lifecycle,
            POINTER,
            DebugInfo(),
            symbolic::integer(64),
            symbolic::integer(0)
        );
    }

    /// dev = copy of host.
    void copy_in(const std::string& host, const std::string& dev) {
        offload(host, dev, DataTransferDirection::H2D, BufferLifecycle::ALLOC);
    }

    /// host = copy of dev.
    void copy_out(const std::string& host, const std::string& dev) {
        offload(host, dev, DataTransferDirection::D2H, BufferLifecycle::NO_CHANGE);
    }

    void release(const std::string& dev) {
        offload(dev, dev, DataTransferDirection::NONE, BufferLifecycle::FREE);
    }

    /// A kernel: to[0] = from[0].
    void kernel(const std::string& from, const std::string& to) {
        auto& block = builder.add_block(root());
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, builder.add_access(block, from), tasklet, "_in", {symbolic::zero()});
        builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, to), {symbolic::zero()});
    }

    bool promote() {
        analysis::AnalysisManager analysis_manager(builder.subject());
        passes::DeviceResidentArgPromotionPass pass(false);
        return pass.run(builder, analysis_manager);
    }

    /// Whether @p dev aliases a resident argument: a reference memlet assigns it.
    bool aliased(const std::string& dev) {
        bool found = false;
        for (size_t i = 0; i < root().size(); ++i) {
            if (auto* block = dynamic_cast<structured_control_flow::Block*>(&root().at(i))) {
                for (auto& memlet : block->dataflow().edges()) {
                    auto* dst = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
                    found = found || (memlet.type() == data_flow::Reference && dst && dst->data() == dev);
                }
            }
        }
        return found;
    }
};

} // namespace

TEST(DeviceResidentArgPromotionPassTest, AliasesABufferCopiedInAndOut) {
    Program p;
    p.builder.add_container("A", POINTER, true);
    p.builder.add_container("d", POINTER);
    p.copy_in("A", "d");
    p.kernel("d", "d");
    p.copy_out("A", "d");
    p.release("d");

    EXPECT_TRUE(p.promote());
    EXPECT_TRUE(p.aliased("d"));
}

TEST(DeviceResidentArgPromotionPassTest, AliasOfAnOpaqueArgumentTakesTheTransferElement) {
    // A and d are declared `void*` but transfer floats: the alias `d = &A[0]` is typed `float*`.
    Program p;
    p.builder.add_container("A", types::Pointer(), true);
    p.builder.add_container("d", types::Pointer());
    p.copy_in("A", "d");
    auto& block = p.builder.add_block(p.root());
    auto& tasklet = p.builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    p.builder
        .add_computational_memlet(block, p.builder.add_access(block, "d"), tasklet, "_in", {symbolic::zero()}, POINTER);
    p.builder
        .add_computational_memlet(block, tasklet, "_out", p.builder.add_access(block, "d"), {symbolic::zero()}, POINTER);
    p.copy_out("A", "d");
    p.release("d");

    ASSERT_TRUE(p.promote());
    size_t aliases = 0;
    for (size_t i = 0; i < p.root().size(); ++i) {
        auto* transfer_block = dynamic_cast<structured_control_flow::Block*>(&p.root().at(i));
        for (auto& memlet : transfer_block->dataflow().edges()) {
            if (memlet.type() == data_flow::Reference) {
                ++aliases;
                EXPECT_EQ(memlet.base_type(), POINTER);
            }
        }
    }
    EXPECT_EQ(aliases, 1);
}

TEST(DeviceResidentArgPromotionPassTest, KeepsAScratchCopyWrittenWithoutWriteBack) {
    // d is A's copy, overwritten as scratch: the caller's A must stay as it was.
    Program p;
    p.builder.add_container("A", POINTER, true);
    p.builder.add_container("B", POINTER, true);
    p.builder.add_container("d", POINTER);
    p.builder.add_container("e", POINTER);
    p.copy_in("A", "d");
    p.copy_in("B", "e");
    p.kernel("e", "d");
    p.kernel("d", "e");
    p.copy_out("B", "e");
    p.release("d");
    p.release("e");

    EXPECT_TRUE(p.promote());
    EXPECT_FALSE(p.aliased("d"));
    EXPECT_TRUE(p.aliased("e"));
}

TEST(DeviceResidentArgPromotionPassTest, KeepsABufferWrittenAfterItsWriteBack) {
    // The write after the copy out never reaches A.
    Program p;
    p.builder.add_container("A", POINTER, true);
    p.builder.add_container("d", POINTER);
    p.copy_in("A", "d");
    p.kernel("d", "d");
    p.copy_out("A", "d");
    p.kernel("d", "d");
    p.release("d");

    EXPECT_TRUE(p.promote());
    EXPECT_FALSE(p.aliased("d"));
}

TEST(DeviceResidentArgPromotionPassTest, KeepsTwoLiveCopiesOfOneArgumentOneWritten) {
    // e must read A as it was while d, also A's copy, is written.
    Program p;
    p.builder.add_container("A", POINTER, true);
    p.builder.add_container("B", POINTER, true);
    p.builder.add_container("d", POINTER);
    p.builder.add_container("e", POINTER);
    p.builder.add_container("f", POINTER);
    p.copy_in("A", "d");
    p.copy_in("A", "e");
    p.copy_in("B", "f");
    p.kernel("f", "d");
    p.kernel("e", "f");
    p.copy_out("A", "d");
    p.copy_out("B", "f");
    p.release("d");
    p.release("e");
    p.release("f");

    EXPECT_TRUE(p.promote());
    EXPECT_FALSE(p.aliased("d") && p.aliased("e"));
}

TEST(DeviceResidentArgPromotionPassTest, AliasesTwoLiveReadOnlyCopiesOfOneArgument) {
    Program p;
    p.builder.add_container("A", POINTER, true);
    p.builder.add_container("B", POINTER, true);
    p.builder.add_container("d", POINTER);
    p.builder.add_container("e", POINTER);
    p.builder.add_container("f", POINTER);
    p.copy_in("A", "d");
    p.copy_in("A", "e");
    p.copy_in("B", "f");
    p.kernel("d", "f");
    p.kernel("e", "f");
    p.copy_out("B", "f");
    p.release("d");
    p.release("e");
    p.release("f");

    EXPECT_TRUE(p.promote());
    EXPECT_TRUE(p.aliased("d"));
    EXPECT_TRUE(p.aliased("e"));
}
