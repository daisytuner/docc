#include "sdfg/memory/accesses.h"

#include <gtest/gtest.h>

#include <stdexcept>

#include "sdfg/analysis/assumptions_analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"

using namespace sdfg;

namespace {

/// A block writing `A[0] = 0`.
struct Program {
    builder::StructuredSDFGBuilder builder{"sdfg_accesses", FunctionType_CPU};
    structured_control_flow::Block* block = nullptr;
    data_flow::Memlet* write = nullptr;

    Program() {
        types::Scalar element(types::PrimitiveType::Float);
        builder.add_container("A", types::Pointer(element), true);
        block = &builder.add_block(builder.subject().root());
        auto& tasklet = builder.add_tasklet(*block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(*block, builder.add_constant(*block, "0.0", element), tasklet, "_in", {});
        write =
            &builder
                 .add_computational_memlet(*block, tasklet, "_out", builder.add_access(*block, "A"), {symbolic::zero()});
    }
};

/// The first index of the only box of @p container in @p accesses.
symbolic::Expression first_index(const memory::Accesses& accesses, const std::string& container) {
    auto& boxes = accesses.at(container).boxes;
    EXPECT_TRUE(boxes.has_value());
    EXPECT_EQ(boxes->size(), 1u);
    return boxes->at(0).lower.back();
}

} // namespace

namespace {

/// A block writing `((as*)p)[index] = 0` at the end of @p parent.
structured_control_flow::Block& write_as(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Sequence& parent,
    types::PrimitiveType as,
    const symbolic::Expression& index
) {
    types::Scalar element(as);
    auto& block = builder.add_block(parent);
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, builder.add_constant(block, "0", element), tasklet, "_in", {}, element);
    builder.add_computational_memlet(
        block, tasklet, "_out", builder.add_access(block, "p"), {index}, types::Pointer(element)
    );
    return block;
}

/// A block reading `x = ((as*)p)[index]` at the end of @p parent.
structured_control_flow::Block& read_as(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Sequence& parent,
    types::PrimitiveType as,
    const symbolic::Expression& index
) {
    types::Scalar element(as);
    auto& block = builder.add_block(parent);
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder
        .add_computational_memlet(block, builder.add_access(block, "p"), tasklet, "_in", {index}, types::Pointer(element));
    builder.add_computational_memlet(block, tasklet, "_out", builder.add_access(block, "x"), {}, element);
    return block;
}

} // namespace

TEST(AccessAnalysisTest, MixedWidthAccessesMayConflict) {
    // ((int32_t*)p)[1] = 0 writes bytes 4-7; x = ((uint8_t*)p)[4] reads byte 4.
    builder::StructuredSDFGBuilder builder("sdfg_mixed_width", FunctionType_CPU);
    builder.add_container("p", types::Pointer(), true);
    builder.add_container("x", types::Scalar(types::PrimitiveType::UInt8));
    auto& root = builder.subject().root();
    auto& write = write_as(builder, root, types::PrimitiveType::Int32, symbolic::integer(1));
    auto& read = read_as(builder, root, types::PrimitiveType::UInt8, symbolic::integer(4));

    analysis::AnalysisManager analysis_manager(builder.subject());
    auto& scope = analysis_manager.get<analysis::AssumptionsAnalysis>().get(root, true);
    EXPECT_TRUE(memory::may_conflict(analysis_manager, write, read, scope));
}

TEST(AccessAnalysisTest, MixedWidthLoopsEachOfOneWidthMayConflict) {
    // for i < 8: ((int32_t*)p)[i] = 0 (bytes 0-31); for j < 8: x = ((uint8_t*)p)[8 + j] (bytes 8-15).
    builder::StructuredSDFGBuilder builder("sdfg_mixed_width_loops", FunctionType_CPU);
    builder.add_container("p", types::Pointer(), true);
    builder.add_container("x", types::Scalar(types::PrimitiveType::UInt8));
    types::Scalar index(types::PrimitiveType::Int64);
    builder.add_container("i", index);
    builder.add_container("j", index);
    auto& root = builder.subject().root();
    auto loop = [&](const std::string& name) -> structured_control_flow::For& {
        auto counter = symbolic::symbol(name);
        return builder.add_for(
            root,
            counter,
            symbolic::Lt(counter, symbolic::integer(8)),
            symbolic::zero(),
            symbolic::add(counter, symbolic::one())
        );
    };
    auto& writes = loop("i");
    write_as(builder, writes.root(), types::PrimitiveType::Int32, symbolic::symbol("i"));
    auto& reads = loop("j");
    read_as(builder, reads.root(), types::PrimitiveType::UInt8, symbolic::add(symbolic::integer(8), symbolic::symbol("j")));

    analysis::AnalysisManager analysis_manager(builder.subject());
    auto& scope = analysis_manager.get<analysis::AssumptionsAnalysis>().get(root, true);
    EXPECT_TRUE(memory::may_conflict(analysis_manager, writes, reads, scope));
}

TEST(AccessAnalysisTest, InvalidationComputesTheAccessesAgain) {
    Program p;
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    auto& accesses = analysis_manager.get<memory::AccessAnalysis>();
    EXPECT_TRUE(accesses.accesses(*p.block).at("A").writes);
    EXPECT_TRUE(symbolic::eq(first_index(accesses.accesses(*p.block), "A"), symbolic::zero()));

    p.write->set_subset({symbolic::one()});
    analysis_manager.invalidate_all(*p.block);
    auto& fresh = analysis_manager.get<memory::AccessAnalysis>();
    EXPECT_TRUE(symbolic::eq(first_index(fresh.accesses(*p.block), "A"), symbolic::one()));
}

TEST(AccessAnalysisTest, ChangeWithoutInvalidationIsStale) {
#ifdef NDEBUG
    GTEST_SKIP() << "Only debug builds check cached accesses";
#endif
    Program p;
    analysis::AnalysisManager analysis_manager(p.builder.subject());
    auto& accesses = analysis_manager.get<memory::AccessAnalysis>();
    accesses.accesses(*p.block);

    p.write->set_subset({symbolic::one()});
    // The layouts below are invalidated, the cached accesses are not.
    analysis_manager.invalidate<memory::LayoutAnalysis>();
    EXPECT_THROW(accesses.accesses(*p.block), std::logic_error);
}
