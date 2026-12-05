#include "sdfg/memory/accesses.h"

#include <gtest/gtest.h>

#include <stdexcept>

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
