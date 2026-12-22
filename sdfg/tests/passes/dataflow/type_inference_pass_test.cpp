#include "sdfg/passes/dataflow/type_inference.h"

#include <gtest/gtest.h>

#include "helpers/type_fixtures.h"

using namespace sdfg;

namespace {

types::Scalar scalar(types::PrimitiveType type) {
    return types::Scalar(type);
}

/// `Pointer(pointee)`, also for a pointer pointee (which the single-argument constructor would copy instead).
types::Pointer pointer_to(const types::IType& pointee) {
    return types::Pointer(pointee);
}

/// Runs the pass on @p t's SDFG and checks that it stays valid.
bool infer(test::TypeSdfg& t) {
    analysis::AnalysisManager analysis_manager(t.sdfg());
    passes::TypeInferencePass pass;
    bool applied = pass.run(t.builder(), analysis_manager);
    EXPECT_NO_THROW(t.sdfg().validate());
    return applied;
}

} // namespace

TEST(TypeInferencePassTest, RefinesOpaqueMemlet) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    auto f = scalar(types::PrimitiveType::Float);
    auto& load = t.load_ptr("q", "p", pointer_to(types::Pointer()));
    t.read("q", {symbolic::zero()}, pointer_to(f));

    // q = *p is read as floats, so the pointers in p's memory point to floats.
    EXPECT_TRUE(infer(t));
    EXPECT_EQ(load.base_type(), pointer_to(pointer_to(f)));
    EXPECT_EQ(t.sdfg().kind("p"), types::TypeID::Pointer);
}

TEST(TypeInferencePassTest, NestedTwoLevels) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    t.ptr("r");
    auto f = scalar(types::PrimitiveType::Float);
    auto& outer = t.load_ptr("q", "p", pointer_to(types::Pointer()));
    auto& inner = t.load_ptr("r", "q", pointer_to(types::Pointer()));
    t.read("r", {symbolic::zero()}, pointer_to(f));

    EXPECT_TRUE(infer(t));
    EXPECT_EQ(outer.base_type(), pointer_to(pointer_to(pointer_to(f))));
    EXPECT_EQ(inner.base_type(), pointer_to(pointer_to(f)));
}

TEST(TypeInferencePassTest, RefinesComputationalPointerValues) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    auto f = scalar(types::PrimitiveType::Float);
    t.load_ptr("q", "p", pointer_to(types::Pointer()));
    t.read("q", {symbolic::zero()}, pointer_to(f));
    auto& value = t.read("p", {symbolic::one()}, pointer_to(types::Pointer()));

    // A tasklet reading one of p's pointers sees it pointing to floats too; the pointer itself stays a pointer.
    EXPECT_TRUE(infer(t));
    EXPECT_EQ(value.base_type(), pointer_to(pointer_to(f)));
}

TEST(TypeInferencePassTest, LeavesHeterogeneous) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    auto& load = t.load_ptr("q", "p", pointer_to(types::Pointer()));
    t.read("q", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Float)));
    t.read("q", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Int64)));

    EXPECT_FALSE(infer(t));
    EXPECT_EQ(load.base_type(), pointer_to(types::Pointer()));
}

TEST(TypeInferencePassTest, LeavesUnknown) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    auto& load = t.load_ptr("q", "p", pointer_to(types::Pointer()));

    EXPECT_FALSE(infer(t));
    EXPECT_EQ(load.base_type(), pointer_to(types::Pointer()));
}

TEST(TypeInferencePassTest, PseudoUsesCanonical) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    auto i32 = scalar(types::PrimitiveType::Int32);
    auto u32 = scalar(types::PrimitiveType::UInt32);
    auto& load = t.load_ptr("q", "p", pointer_to(types::Pointer()));
    auto& read = t.read("q", {symbolic::zero()}, pointer_to(i32));
    t.write("q", {symbolic::zero()}, pointer_to(u32));

    // The written element is canonical; the accesses keep their own views.
    EXPECT_TRUE(infer(t));
    EXPECT_EQ(load.base_type(), pointer_to(pointer_to(u32)));
    EXPECT_EQ(read.base_type(), pointer_to(i32));
}

TEST(TypeInferencePassTest, RecursiveDataStaysOpaque) {
    test::TypeSdfg t;
    t.ptr("p", true);
    auto& load = t.load_ptr("p", "p", pointer_to(types::Pointer()));

    // p = *p walks a linked list: the pointers in p's memory point back into it.
    EXPECT_FALSE(infer(t));
    EXPECT_EQ(load.base_type(), pointer_to(types::Pointer()));
}

TEST(TypeInferencePassTest, Idempotent) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    t.ptr("r");
    t.load_ptr("q", "p", pointer_to(types::Pointer()));
    t.load_ptr("r", "q", pointer_to(types::Pointer()));
    t.read("r", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Float)));

    EXPECT_TRUE(infer(t));
    EXPECT_FALSE(infer(t));
}
