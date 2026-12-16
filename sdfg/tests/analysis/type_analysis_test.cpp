#include "sdfg/analysis/type_analysis.h"

#include <gtest/gtest.h>

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/types/type.h"

#include "sdfg/data_flow/library_nodes/math/blas/gemm_node.h"
#include "sdfg/exceptions.h"
#include "sdfg/types/array.h"
#include "sdfg/types/structure.h"
#include "sdfg/types/tensor.h"

#include "helpers/type_fixtures.h"

using namespace sdfg;

TEST(TypeAnalysisTest, ScalarType) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);

    types::Scalar scalar_type(types::PrimitiveType::Int32);
    builder.add_container("i", scalar_type);

    auto& sdfg = builder.subject();

    analysis::AnalysisManager manager(sdfg);
    auto& type_analysis = manager.get<analysis::TypeAnalysis>();

    EXPECT_TRUE(type_analysis.get_outer_type("i") != nullptr);
    EXPECT_TRUE(*type_analysis.get_outer_type("i") == types::Scalar(types::PrimitiveType::Int32));
}

TEST(TypeAnalysisTest, TypedPointerType) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);

    types::Scalar scalar_type(types::PrimitiveType::Int32);
    types::Pointer ptr(scalar_type);

    builder.add_container("i", ptr);

    auto& sdfg = builder.subject();

    analysis::AnalysisManager manager(sdfg);
    auto& type_analysis = manager.get<analysis::TypeAnalysis>();

    EXPECT_TRUE(type_analysis.get_outer_type("i") != nullptr);
    EXPECT_TRUE(*type_analysis.get_outer_type("i") == ptr);
}

TEST(TypeAnalysisTest, ArrayType) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);

    types::Array arr(types::Scalar(types::PrimitiveType::Int32), symbolic::integer(10));

    builder.add_container("i", arr);

    auto& sdfg = builder.subject();

    analysis::AnalysisManager manager(sdfg);
    auto& type_analysis = manager.get<analysis::TypeAnalysis>();

    EXPECT_TRUE(type_analysis.get_outer_type("i") != nullptr);
    EXPECT_TRUE(*type_analysis.get_outer_type("i") == arr);
}

TEST(TypeAnalysisTest, StructureType) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);

    types::Structure struct_type("MyStruct");

    builder.add_container("my_struct", struct_type);

    auto& sdfg = builder.subject();
}

TEST(TypeAnalysisTest, OpaquePointerTypeRead) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);

    types::Pointer ptr;
    types::Scalar base_desc(types::PrimitiveType::Int32);
    types::Pointer array1dType(base_desc);
    types::Pointer array2dType(static_cast<const types::IType&>(array1dType));

    builder.add_container("i", ptr);
    builder.add_container("N", ptr);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    auto& block = builder.add_block(root);
    auto& access_node = builder.add_access(block, "i");
    auto& access_node2 = builder.add_access(block, "N");

    auto& memlet = builder.add_dereference_memlet(block, access_node, access_node2, true, array2dType);

    analysis::AnalysisManager manager(sdfg);
    auto& type_analysis = manager.get<analysis::TypeAnalysis>();

    EXPECT_TRUE(type_analysis.get_outer_type("i") != nullptr);
    EXPECT_TRUE(*type_analysis.get_outer_type("i") == array2dType);

    EXPECT_TRUE(type_analysis.get_outer_type("N") != nullptr);
    EXPECT_TRUE(*type_analysis.get_outer_type("N") == array1dType);
}

TEST(TypeAnalysisTest, OpaquePointerTypeWrite) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);

    types::Pointer ptr;
    types::Scalar base_desc(types::PrimitiveType::Int32);
    types::Pointer array1dType(base_desc);
    types::IType& wrapper = array1dType;
    types::Pointer array2dType(wrapper);

    builder.add_container("i", ptr);
    builder.add_container("N", ptr);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    auto& block = builder.add_block(root);
    auto& access_node = builder.add_access(block, "i");
    auto& access_node2 = builder.add_access(block, "N");

    auto& memlet = builder.add_dereference_memlet(block, access_node2, access_node, false, array2dType);

    analysis::AnalysisManager manager(sdfg);
    auto& type_analysis = manager.get<analysis::TypeAnalysis>();

    EXPECT_TRUE(type_analysis.get_outer_type("i") != nullptr);
    EXPECT_TRUE(*type_analysis.get_outer_type("i") == array2dType);

    EXPECT_TRUE(type_analysis.get_outer_type("N") != nullptr);
    EXPECT_TRUE(*type_analysis.get_outer_type("N") == array1dType);
}

TEST(TypeAnalysisTest, OpaquePointerTypeView) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);

    types::Pointer ptr;
    types::Scalar base_desc(types::PrimitiveType::Int32);
    types::Pointer array1dType(base_desc);
    types::IType& wrapper = array1dType;
    types::Pointer array2dType(wrapper);

    builder.add_container("i", ptr);
    builder.add_container("N", ptr);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    auto& block = builder.add_block(root);
    auto& access_node = builder.add_access(block, "i");
    auto& access_node2 = builder.add_access(block, "N");

    auto& memlet = builder.add_reference_memlet(block, access_node, access_node2, {symbolic::one()}, array2dType);

    analysis::AnalysisManager manager(sdfg);
    auto& type_analysis = manager.get<analysis::TypeAnalysis>();

    EXPECT_TRUE(type_analysis.get_outer_type("i") != nullptr);
    EXPECT_TRUE(*type_analysis.get_outer_type("i") == array2dType);

    EXPECT_TRUE(type_analysis.get_outer_type("N") != nullptr);
    EXPECT_TRUE(*type_analysis.get_outer_type("N") == array2dType);
}

TEST(TypeAnalysisTest, TaskletReadWrite) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);

    types::Pointer ptr;
    types::Scalar base_desc(types::PrimitiveType::Int32);
    types::Pointer array1dType(base_desc);
    types::IType& wrapper = array1dType;

    builder.add_container("i", ptr);
    builder.add_container("N", base_desc);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    auto& block = builder.add_block(root);
    auto& access_node = builder.add_access(block, "i");
    auto& access_node2 = builder.add_access(block, "N");

    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});

    auto& read_memlet =
        builder.add_computational_memlet(block, access_node, tasklet, "_in", {symbolic::zero()}, array1dType);
    auto& write_memlet = builder.add_computational_memlet(block, tasklet, "_out", access_node2, {}, base_desc);

    analysis::AnalysisManager manager(sdfg);
    auto& type_analysis = manager.get<analysis::TypeAnalysis>();

    EXPECT_TRUE(type_analysis.get_outer_type("i") != nullptr);
    EXPECT_TRUE(*type_analysis.get_outer_type("i") == array1dType);

    EXPECT_TRUE(type_analysis.get_outer_type("N") != nullptr);
    EXPECT_TRUE(*type_analysis.get_outer_type("N") == base_desc);
}

TEST(TypeAnalysisTest, Dereference_Chain) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);

    types::Pointer ptr;
    types::Scalar base_desc(types::PrimitiveType::Int32);
    types::Pointer array1dType(base_desc);
    types::Pointer array2dType(static_cast<const types::IType&>(array1dType));

    builder.add_container("A", ptr);
    builder.add_container("B", ptr);
    builder.add_container("C", ptr);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    auto& block = builder.add_block(root);
    auto& access_node = builder.add_access(block, "A");
    auto& access_node2 = builder.add_access(block, "B");

    auto& memlet = builder.add_dereference_memlet(block, access_node, access_node2, true, array2dType);

    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"0.0"});

    auto& memlet3 =
        builder.add_computational_memlet(block, tasklet, "_out", access_node2, {symbolic::zero()}, array1dType);

    auto& access_node4 = builder.add_access(block, "C");

    auto& memlet4 = builder.add_dereference_memlet(block, access_node2, access_node4, false, array2dType);

    analysis::AnalysisManager manager(sdfg);
    auto& type_analysis = manager.get<analysis::TypeAnalysis>();

    EXPECT_TRUE(type_analysis.get_outer_type("A") != nullptr);
    EXPECT_TRUE(*type_analysis.get_outer_type("A") == array2dType);

    EXPECT_TRUE(type_analysis.get_outer_type("B") != nullptr);
    EXPECT_TRUE(*type_analysis.get_outer_type("B") == array1dType);

    EXPECT_TRUE(type_analysis.get_outer_type("C") != nullptr);
    EXPECT_TRUE(*type_analysis.get_outer_type("C") == array2dType);
}

TEST(TypeAnalysisTest, MultipleTypesWrite) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);

    types::Pointer ptr;
    types::Scalar base_desc(types::PrimitiveType::Int32);
    types::Pointer array1dType(base_desc);

    types::Scalar base_desc2(types::PrimitiveType::Float);
    types::Pointer array1dType2(base_desc2);
    types::IType& wrapper = array1dType2;

    builder.add_container("i", ptr);
    builder.add_container("N", base_desc);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    auto& block = builder.add_block(root);
    auto& access_node = builder.add_access(block, "i");
    auto& access_node2 = builder.add_access(block, "N");

    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});

    auto& read_memlet =
        builder.add_computational_memlet(block, access_node, tasklet, "_in", {symbolic::zero()}, array1dType);
    auto& write_memlet = builder.add_computational_memlet(block, tasklet, "_out", access_node2, {}, base_desc);

    auto& block2 = builder.add_block(root);
    auto& access_node3 = builder.add_access(block2, "i");
    auto& access_node4 = builder.add_access(block2, "N");

    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});

    auto& read_memlet2 =
        builder.add_computational_memlet(block2, access_node3, tasklet2, "_in", {symbolic::zero()}, array1dType2);
    auto& write_memlet2 = builder.add_computational_memlet(block2, tasklet2, "_out", access_node4, {}, base_desc2);

    analysis::AnalysisManager manager(sdfg);
    auto& type_analysis = manager.get<analysis::TypeAnalysis>();

    EXPECT_TRUE(type_analysis.get_outer_type("i") == nullptr);

    EXPECT_TRUE(type_analysis.get_outer_type("N") != nullptr);
    EXPECT_TRUE(*type_analysis.get_outer_type("N") == base_desc);
}

TEST(TypeAnalysisTest, MultipleTypesRead) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);

    types::Pointer ptr;
    types::Scalar base_desc(types::PrimitiveType::Int32);
    types::Pointer array1dType(base_desc);

    types::Scalar base_desc2(types::PrimitiveType::Float);
    types::Pointer array1dType2(base_desc2);
    types::IType& wrapper = array1dType2;

    builder.add_container("i", ptr);
    builder.add_container("N", base_desc);
    builder.add_container("N2", base_desc2);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    auto& block = builder.add_block(root);
    auto& access_node2 = builder.add_access(block, "i");
    auto& access_node = builder.add_access(block, "N");

    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});

    auto& read_memlet = builder.add_computational_memlet(block, access_node, tasklet, "_in", {}, base_desc);
    auto& write_memlet =
        builder.add_computational_memlet(block, tasklet, "_out", access_node2, {symbolic::zero()}, array1dType);

    auto& block2 = builder.add_block(root);
    auto& access_node4 = builder.add_access(block2, "i");
    auto& access_node3 = builder.add_access(block2, "N2");

    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});

    auto& read_memlet2 = builder.add_computational_memlet(block2, access_node3, tasklet2, "_in", {}, base_desc2);
    auto& write_memlet2 =
        builder.add_computational_memlet(block2, tasklet2, "_out", access_node4, {symbolic::zero()}, array1dType2);

    analysis::AnalysisManager manager(sdfg);
    auto& type_analysis = manager.get<analysis::TypeAnalysis>();

    EXPECT_TRUE(type_analysis.get_outer_type("i") == nullptr);

    EXPECT_TRUE(type_analysis.get_outer_type("N") != nullptr);
    EXPECT_TRUE(*type_analysis.get_outer_type("N") == base_desc);
}

namespace {

using analysis::TypeClass;

types::Scalar scalar(types::PrimitiveType type) {
    return types::Scalar(type);
}

types::Pointer pointer_to(const types::IType& pointee) {
    return types::Pointer(pointee);
}

/// The TypeAnalysis of @p t's SDFG, computed by @p manager.
const analysis::TypeAnalysis& analyze(test::TypeSdfg& t, std::unique_ptr<analysis::AnalysisManager>& manager) {
    manager = std::make_unique<analysis::AnalysisManager>(t.sdfg());
    return manager->get<analysis::TypeAnalysis>();
}

} // namespace

TEST(TypeAnalysisClassTest, UnknownNoEvidence) {
    test::TypeSdfg t;
    t.ptr("p", true);

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::Unknown, nullptr, std::nullopt);
}

TEST(TypeAnalysisClassTest, UnknownOnlyAddress) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    t.gep("q", "p", {symbolic::integer(4)}, pointer_to(scalar(types::PrimitiveType::Int8)));

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::Unknown, nullptr, std::nullopt);
}

TEST(TypeAnalysisClassTest, HomogeneousRead) {
    test::TypeSdfg t;
    t.ptr("p", true);
    auto f = scalar(types::PrimitiveType::Float);
    t.read("p", {symbolic::zero()}, pointer_to(f));

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::Homogeneous, &f, 32);
}

TEST(TypeAnalysisClassTest, HomogeneousReadWrite) {
    test::TypeSdfg t;
    t.ptr("p", true);
    auto f = scalar(types::PrimitiveType::Float);
    t.read("p", {symbolic::zero()}, pointer_to(f));
    t.write("p", {symbolic::one()}, pointer_to(f));

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::Homogeneous, &f, 32);
}

TEST(TypeAnalysisClassTest, PseudoSignedness) {
    test::TypeSdfg t;
    t.ptr("p", true);
    auto i32 = scalar(types::PrimitiveType::Int32);
    t.write("p", {symbolic::zero()}, pointer_to(i32));
    t.read("p", {symbolic::one()}, pointer_to(scalar(types::PrimitiveType::UInt32)));

    // Same width, different signedness: one element type, the written one.
    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::PseudoHeterogeneous, &i32, 32);
}

TEST(TypeAnalysisClassTest, PseudoIntFloat) {
    test::TypeSdfg t;
    t.ptr("p", true);
    auto i32 = scalar(types::PrimitiveType::Int32);
    t.read("p", {symbolic::zero()}, pointer_to(i32));
    t.read("p", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Float)));

    // No writes and a tie: the leaf accessed first.
    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::PseudoHeterogeneous, &i32, 32);
}

TEST(TypeAnalysisClassTest, HeterogeneousWidth) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.read("p", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Float)));
    t.read("p", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Double)));

    // The common granularity of 32 and 64 bits.
    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::Heterogeneous, nullptr, 32);
}

TEST(TypeAnalysisClassTest, HeterogeneousStructMix) {
    test::TypeSdfg t;
    t.builder().add_structure("S", false).add_member(scalar(types::PrimitiveType::Int64));
    t.ptr("p", true);
    t.read("p", {symbolic::zero()}, pointer_to(types::Structure("S")));
    t.read("p", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Int64)));

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::Heterogeneous, nullptr, std::nullopt);
}

TEST(TypeAnalysisClassTest, StructHomogeneous) {
    test::TypeSdfg t;
    t.builder().add_structure("S", false).add_member(scalar(types::PrimitiveType::Int64));
    t.ptr("p", true);
    types::Structure s("S");
    t.read("p", {symbolic::zero()}, pointer_to(s));
    t.write("p", {symbolic::one()}, pointer_to(s));

    // Structures have no static size here, so no width is reported.
    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::Homogeneous, &s, std::nullopt);
}

TEST(TypeAnalysisClassTest, LayoutMismatchIsPseudo) {
    test::TypeSdfg t;
    t.ptr("p", true);
    auto f = scalar(types::PrimitiveType::Float);
    t.read("p", {symbolic::zero(), symbolic::one()}, pointer_to(types::Array(f, symbolic::integer(10))));
    t.read("p", {symbolic::zero()}, pointer_to(f));

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::PseudoHeterogeneous, &f, 32);
}

TEST(TypeAnalysisClassTest, DeclaredCastConflict) {
    test::TypeSdfg t;
    auto f = scalar(types::PrimitiveType::Float);
    t.builder().add_container("p", pointer_to(f), true);
    auto i32 = scalar(types::PrimitiveType::Int32);
    t.read("p", {symbolic::zero()}, pointer_to(i32));

    // Accesses decide; the declared float pointee is only a hint.
    std::unique_ptr<analysis::AnalysisManager> manager;
    auto& type_analysis = analyze(t, manager);
    test::expect_info(type_analysis, "p", TypeClass::Homogeneous, &i32, 32);
    ASSERT_NE(type_analysis.info("p").declared_hint, nullptr);
    EXPECT_EQ(*type_analysis.info("p").declared_hint, f);
}

TEST(TypeAnalysisClassTest, DeclaredOnlyHint) {
    test::TypeSdfg t;
    auto f = scalar(types::PrimitiveType::Float);
    t.builder().add_container("p", pointer_to(f), true);

    std::unique_ptr<analysis::AnalysisManager> manager;
    auto& type_analysis = analyze(t, manager);
    test::expect_info(type_analysis, "p", TypeClass::Unknown, nullptr, std::nullopt);
    ASSERT_NE(type_analysis.info("p").declared_hint, nullptr);
    EXPECT_EQ(*type_analysis.info("p").declared_hint, f);
}

TEST(TypeAnalysisClassTest, HintNeverClassifies) {
    test::TypeSdfg t;
    t.builder().add_container("p", pointer_to(scalar(types::PrimitiveType::Float)), true);
    auto d = scalar(types::PrimitiveType::Double);
    t.read("p", {symbolic::zero()}, pointer_to(d));

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::Homogeneous, &d, 64);
}

TEST(TypeAnalysisClassTest, ByteGepIsAddressOnly) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    auto f = scalar(types::PrimitiveType::Float);
    t.gep("q", "p", {symbolic::integer(4)}, pointer_to(scalar(types::PrimitiveType::Int8)));
    t.read("p", {symbolic::zero()}, pointer_to(f));

    // A byte offset computation does not access memory.
    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::Homogeneous, &f, 32);
}

TEST(TypeAnalysisClassTest, MemsetIsBulk) {
    test::TypeSdfg t;
    t.ptr("p", true);
    auto f = scalar(types::PrimitiveType::Float);
    t.memset("p", symbolic::integer(40));
    t.read("p", {symbolic::zero()}, pointer_to(f));

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::Bulk, nullptr, std::nullopt);
}

namespace {

using analysis::TypeClass;

types::Scalar scalar(types::PrimitiveType type) {
    return types::Scalar(type);
}

types::Pointer pointer_to(const types::IType& pointee) {
    return types::Pointer(pointee);
}

/// The TypeAnalysis of @p t's SDFG, computed by @p manager.
const analysis::TypeAnalysis& analyze(test::TypeSdfg& t, std::unique_ptr<analysis::AnalysisManager>& manager) {
    manager = std::make_unique<analysis::AnalysisManager>(t.sdfg());
    return manager->get<analysis::TypeAnalysis>();
}

} // namespace

TEST(TypeAnalysisClassTest, UnknownNoEvidence) {
    test::TypeSdfg t;
    t.ptr("p", true);

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::Unknown, nullptr, std::nullopt);
}

TEST(TypeAnalysisClassTest, UnknownOnlyAddress) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    t.gep("q", "p", {symbolic::integer(4)}, pointer_to(scalar(types::PrimitiveType::Int8)));

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::Unknown, nullptr, std::nullopt);
}

TEST(TypeAnalysisClassTest, HomogeneousRead) {
    test::TypeSdfg t;
    t.ptr("p", true);
    auto f = scalar(types::PrimitiveType::Float);
    t.read("p", {symbolic::zero()}, pointer_to(f));

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::Homogeneous, &f, 32);
}

TEST(TypeAnalysisClassTest, HomogeneousReadWrite) {
    test::TypeSdfg t;
    t.ptr("p", true);
    auto f = scalar(types::PrimitiveType::Float);
    t.read("p", {symbolic::zero()}, pointer_to(f));
    t.write("p", {symbolic::one()}, pointer_to(f));

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::Homogeneous, &f, 32);
}

TEST(TypeAnalysisClassTest, PseudoSignedness) {
    test::TypeSdfg t;
    t.ptr("p", true);
    auto i32 = scalar(types::PrimitiveType::Int32);
    t.write("p", {symbolic::zero()}, pointer_to(i32));
    t.read("p", {symbolic::one()}, pointer_to(scalar(types::PrimitiveType::UInt32)));

    // Same width, different signedness: one element type, the written one.
    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::PseudoHeterogeneous, &i32, 32);
}

TEST(TypeAnalysisClassTest, PseudoIntFloat) {
    test::TypeSdfg t;
    t.ptr("p", true);
    auto i32 = scalar(types::PrimitiveType::Int32);
    t.read("p", {symbolic::zero()}, pointer_to(i32));
    t.read("p", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Float)));

    // No writes and a tie: the leaf accessed first.
    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::PseudoHeterogeneous, &i32, 32);
}

TEST(TypeAnalysisClassTest, HeterogeneousWidth) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.read("p", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Float)));
    t.read("p", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Double)));

    // The common granularity of 32 and 64 bits.
    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::Heterogeneous, nullptr, 32);
}

TEST(TypeAnalysisClassTest, HeterogeneousStructMix) {
    test::TypeSdfg t;
    t.builder().add_structure("S", false).add_member(scalar(types::PrimitiveType::Int64));
    t.ptr("p", true);
    t.read("p", {symbolic::zero()}, pointer_to(types::Structure("S")));
    t.read("p", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Int64)));

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::Heterogeneous, nullptr, std::nullopt);
}

TEST(TypeAnalysisClassTest, StructHomogeneous) {
    test::TypeSdfg t;
    t.builder().add_structure("S", false).add_member(scalar(types::PrimitiveType::Int64));
    t.ptr("p", true);
    types::Structure s("S");
    t.read("p", {symbolic::zero()}, pointer_to(s));
    t.write("p", {symbolic::one()}, pointer_to(s));

    // Structures have no static size here, so no width is reported.
    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::Homogeneous, &s, std::nullopt);
}

TEST(TypeAnalysisClassTest, LayoutMismatchIsPseudo) {
    test::TypeSdfg t;
    t.ptr("p", true);
    auto f = scalar(types::PrimitiveType::Float);
    t.read("p", {symbolic::zero(), symbolic::one()}, pointer_to(types::Array(f, symbolic::integer(10))));
    t.read("p", {symbolic::zero()}, pointer_to(f));

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::PseudoHeterogeneous, &f, 32);
}

TEST(TypeAnalysisClassTest, DeclaredCastConflict) {
    test::TypeSdfg t;
    auto f = scalar(types::PrimitiveType::Float);
    t.builder().add_container("p", pointer_to(f), true);
    auto i32 = scalar(types::PrimitiveType::Int32);
    t.read("p", {symbolic::zero()}, pointer_to(i32));

    // Accesses decide; the declared float pointee is only a hint.
    std::unique_ptr<analysis::AnalysisManager> manager;
    auto& type_analysis = analyze(t, manager);
    test::expect_info(type_analysis, "p", TypeClass::Homogeneous, &i32, 32);
    ASSERT_NE(type_analysis.info("p").declared_hint, nullptr);
    EXPECT_EQ(*type_analysis.info("p").declared_hint, f);
}

TEST(TypeAnalysisClassTest, DeclaredOnlyHint) {
    test::TypeSdfg t;
    auto f = scalar(types::PrimitiveType::Float);
    t.builder().add_container("p", pointer_to(f), true);

    std::unique_ptr<analysis::AnalysisManager> manager;
    auto& type_analysis = analyze(t, manager);
    test::expect_info(type_analysis, "p", TypeClass::Unknown, nullptr, std::nullopt);
    ASSERT_NE(type_analysis.info("p").declared_hint, nullptr);
    EXPECT_EQ(*type_analysis.info("p").declared_hint, f);
}

TEST(TypeAnalysisClassTest, HintNeverClassifies) {
    test::TypeSdfg t;
    t.builder().add_container("p", pointer_to(scalar(types::PrimitiveType::Float)), true);
    auto d = scalar(types::PrimitiveType::Double);
    t.read("p", {symbolic::zero()}, pointer_to(d));

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::Homogeneous, &d, 64);
}

TEST(TypeAnalysisClassTest, ByteGepIsAddressOnly) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    auto f = scalar(types::PrimitiveType::Float);
    t.gep("q", "p", {symbolic::integer(4)}, pointer_to(scalar(types::PrimitiveType::Int8)));
    t.read("p", {symbolic::zero()}, pointer_to(f));

    // A byte offset computation does not access memory.
    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::Homogeneous, &f, 32);
}

TEST(TypeAnalysisClassTest, MemsetIsBulk) {
    test::TypeSdfg t;
    t.ptr("p", true);
    auto f = scalar(types::PrimitiveType::Float);
    t.memset("p", symbolic::integer(40));
    t.read("p", {symbolic::zero()}, pointer_to(f));

    std::unique_ptr<analysis::AnalysisManager> manager;
    auto& type_analysis = analyze(t, manager);
    test::expect_info(type_analysis, "p", TypeClass::Homogeneous, &f, 32);
    test::expect_outer_type(type_analysis, "p", &static_cast<const types::IType&>(pointer_to(f)));
}

TEST(TypeAnalysisClassTest, AllocThenAccess) {
    test::TypeSdfg t;
    t.ptr("p");
    auto f = scalar(types::PrimitiveType::Float);
    t.malloc("p", symbolic::integer(40));
    t.read("p", {symbolic::zero()}, pointer_to(f));
    t.free("p");

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::Homogeneous, &f, 32);
}

TEST(TypeAnalysisClassTest, BulkOnly) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.memset("p", symbolic::integer(40));

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::Unknown, nullptr, std::nullopt);
}

TEST(TypeAnalysisClassTest, LibraryNodeAccess) {
    test::TypeSdfg t;
    t.ptr("A", true);
    auto f = scalar(types::PrimitiveType::Float);
    auto& block = t.builder().add_block(t.sdfg().root());
    auto& gemm = t.builder().add_library_node<math::blas::GEMMNode>(
        block,
        DebugInfo(),
        data_flow::ImplementationType_NONE,
        math::blas::BLAS_Precision::s,
        math::blas::BLAS_Layout::RowMajor,
        math::blas::BLAS_Transpose::No,
        math::blas::BLAS_Transpose::No,
        symbolic::integer(4),
        symbolic::integer(4),
        symbolic::integer(4),
        symbolic::integer(4),
        symbolic::integer(4),
        symbolic::integer(4)
    );
    t.builder().add_computational_memlet(block, t.builder().add_access(block, "A"), gemm, "__A", {}, pointer_to(f));

    // A library node receives the pointer and reads the memory behind it.
    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "A", TypeClass::Homogeneous, &f, 32);
}

TEST(TypeAnalysisClassTest, TaskletPointerValueIsNoEvidence) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    auto& block = t.builder().add_block(t.sdfg().root());
    auto& tasklet = t.builder().add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    types::Pointer typed = pointer_to(scalar(types::PrimitiveType::Float));
    t.builder().add_computational_memlet(block, t.builder().add_access(block, "p"), tasklet, "_in", {}, typed);
    t.builder().add_computational_memlet(block, tasklet, "_out", t.builder().add_access(block, "q"), {}, typed);

    // A tasklet copying the pointer value does not access the memory it points to.
    std::unique_ptr<analysis::AnalysisManager> manager;
    auto& type_analysis = analyze(t, manager);
    test::expect_info(type_analysis, "p", TypeClass::Unknown, nullptr, std::nullopt);
    test::expect_info(type_analysis, "q", TypeClass::Unknown, nullptr, std::nullopt);
}

TEST(TypeAnalysisClassTest, DereferenceClassifiesSlot) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    auto float_pointer = pointer_to(scalar(types::PrimitiveType::Float));
    t.load_ptr("q", "p", types::Pointer(static_cast<const types::IType&>(float_pointer)));

    // p's memory holds float pointers; q receives one of them but is not accessed.
    std::unique_ptr<analysis::AnalysisManager> manager;
    auto& type_analysis = analyze(t, manager);
    test::expect_info(type_analysis, "p", TypeClass::Homogeneous, &float_pointer, 64);
    test::expect_info(type_analysis, "q", TypeClass::Unknown, nullptr, std::nullopt);
}

TEST(TypeAnalysisClassTest, TensorAccess) {
    test::TypeSdfg t;
    t.ptr("p", true);
    auto f = scalar(types::PrimitiveType::Float);
    types::Tensor tensor(f, math::tensor::TensorLayout({symbolic::integer(4), symbolic::integer(8)}));
    t.read("p", {symbolic::zero(), symbolic::one()}, tensor);

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::Homogeneous, &f, 32);
}

TEST(TypeAnalysisClassTest, ValueContainerArray) {
    test::TypeSdfg t;
    auto f = scalar(types::PrimitiveType::Float);
    t.builder().add_container("a", types::Array(f, symbolic::integer(10)));

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "a", TypeClass::Homogeneous, &f, 32);
}

TEST(TypeAnalysisClassTest, ValueContainerScalar) {
    test::TypeSdfg t;
    auto i32 = scalar(types::PrimitiveType::Int32);
    t.builder().add_container("s", i32);

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "s", TypeClass::Homogeneous, &i32, 32);
}

TEST(TypeAnalysisClassTest, PointerLikeStructureIsAPointer) {
    test::TypeSdfg t;
    types::Structure shared_ptr("std::shared_ptr<float>");
    t.builder().add_structure(shared_ptr.name(), false).add_member(types::Pointer());
    t.builder().add_container("sp", shared_ptr, true);
    auto f = scalar(types::PrimitiveType::Float);
    t.read("sp", {symbolic::zero()}, pointer_to(f));
    t.read("sp", {}, shared_ptr);

    // Used as a pointer to floats; the use of the structure as a whole tells nothing about the pointee.
    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "sp", TypeClass::Homogeneous, &f, 32);
}

TEST(TypeAnalysisCanonicalTest, DeterministicTieBreak) {
    auto i32 = scalar(types::PrimitiveType::Int32);
    auto f = scalar(types::PrimitiveType::Float);
    for (int run = 0; run < 10; ++run) {
        test::TypeSdfg int_first;
        int_first.ptr("p", true);
        int_first.read("p", {symbolic::zero()}, pointer_to(i32));
        int_first.read("p", {symbolic::zero()}, pointer_to(f));
        std::unique_ptr<analysis::AnalysisManager> manager;
        test::expect_info(analyze(int_first, manager), "p", TypeClass::PseudoHeterogeneous, &i32, 32);

        test::TypeSdfg float_first;
        float_first.ptr("p", true);
        float_first.read("p", {symbolic::zero()}, pointer_to(f));
        float_first.read("p", {symbolic::zero()}, pointer_to(i32));
        test::expect_info(analyze(float_first, manager), "p", TypeClass::PseudoHeterogeneous, &f, 32);
    }
}

TEST(TypeAnalysisCanonicalTest, WritesUniformWin) {
    test::TypeSdfg t;
    t.ptr("p", true);
    auto i32 = scalar(types::PrimitiveType::Int32);
    auto f = scalar(types::PrimitiveType::Float);
    for (int i = 0; i < 3; ++i) {
        t.read("p", {symbolic::zero()}, pointer_to(f));
    }
    t.write("p", {symbolic::zero()}, pointer_to(i32));

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::PseudoHeterogeneous, &i32, 32);
}

TEST(TypeAnalysisCanonicalTest, FrequencyWins) {
    test::TypeSdfg t;
    t.ptr("p", true);
    auto f = scalar(types::PrimitiveType::Float);
    t.read("p", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Int32)));
    for (int i = 0; i < 3; ++i) {
        t.read("p", {symbolic::zero()}, pointer_to(f));
    }

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "p", TypeClass::PseudoHeterogeneous, &f, 32);
}

TEST(TypeAnalysisApiTest, ElementTypeNullUnlessResolved) {
    test::TypeSdfg t;
    t.ptr("unknown", true);
    t.ptr("heterogeneous", true);
    t.ptr("pseudo", true);
    auto i32 = scalar(types::PrimitiveType::Int32);
    t.read("heterogeneous", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Float)));
    t.read("heterogeneous", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Double)));
    t.write("pseudo", {symbolic::zero()}, pointer_to(i32));
    t.read("pseudo", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Float)));

    std::unique_ptr<analysis::AnalysisManager> manager;
    auto& type_analysis = analyze(t, manager);
    EXPECT_EQ(type_analysis.element_type("unknown"), nullptr);
    EXPECT_EQ(type_analysis.element_type("heterogeneous"), nullptr);
    ASSERT_NE(type_analysis.element_type("pseudo"), nullptr);
    EXPECT_EQ(*type_analysis.element_type("pseudo"), i32);
}

TEST(TypeAnalysisApiTest, ElementSize) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("heterogeneous", true);
    t.read("p", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Float)));
    t.read("heterogeneous", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Float)));
    t.read("heterogeneous", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Double)));

    std::unique_ptr<analysis::AnalysisManager> manager;
    auto& type_analysis = analyze(t, manager);
    EXPECT_TRUE(symbolic::eq(type_analysis.element_size("p"), symbolic::integer(4)));
    EXPECT_TRUE(type_analysis.element_size("heterogeneous").is_null());
}

TEST(TypeAnalysisApiTest, Invalidation) {
    test::TypeSdfg t;
    t.ptr("p", true);
    auto f = scalar(types::PrimitiveType::Float);
    t.read("p", {symbolic::zero()}, pointer_to(f));
    analysis::AnalysisManager manager(t.sdfg());
    test::expect_info(manager.get<analysis::TypeAnalysis>(), "p", TypeClass::Homogeneous, &f, 32);

    t.read("p", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Int32)));
    manager.invalidate_all();
    test::expect_info(manager.get<analysis::TypeAnalysis>(), "p", TypeClass::PseudoHeterogeneous, &f, 32);
}

TEST(TypeAnalysisApiTest, UnknownContainerThrows) {
    test::TypeSdfg t;
    std::unique_ptr<analysis::AnalysisManager> manager;
    EXPECT_THROW(analyze(t, manager).info("missing"), InvalidSDFGException);
}

namespace {

types::Pointer pointer_to_pointer(const types::IType& pointee) {
    return types::Pointer(static_cast<const types::IType&>(types::Pointer(pointee)));
}

types::Pointer pointer_to_opaque() {
    types::Pointer opaque;
    return types::Pointer(static_cast<const types::IType&>(opaque));
}

} // namespace

TEST(TypeAnalysisPropagationTest, OpaqueAliasPropagation) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    auto f = scalar(types::PrimitiveType::Float);
    t.alias("q", "p");
    t.read("q", {symbolic::zero()}, pointer_to(f));

    // The copy's void** view is no evidence; p and q point to the same floats.
    std::unique_ptr<analysis::AnalysisManager> manager;
    auto& type_analysis = analyze(t, manager);
    test::expect_info(type_analysis, "p", TypeClass::Homogeneous, &f, 32);
    test::expect_info(type_analysis, "q", TypeClass::Homogeneous, &f, 32);
}

TEST(TypeAnalysisPropagationTest, AliasBothDirections) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    auto f = scalar(types::PrimitiveType::Float);
    t.alias("q", "p");
    t.read("p", {symbolic::zero()}, pointer_to(f));

    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "q", TypeClass::Homogeneous, &f, 32);
}

TEST(TypeAnalysisPropagationTest, AliasChain) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    t.ptr("r");
    auto f = scalar(types::PrimitiveType::Float);
    t.alias("q", "p");
    t.alias("r", "q");
    t.read("r", {symbolic::zero()}, pointer_to(f));

    std::unique_ptr<analysis::AnalysisManager> manager;
    auto& type_analysis = analyze(t, manager);
    for (auto container : {"p", "q", "r"}) {
        test::expect_info(type_analysis, container, TypeClass::Homogeneous, &f, 32);
    }
}

TEST(TypeAnalysisPropagationTest, GepDestinationType) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    auto f = scalar(types::PrimitiveType::Float);
    types::Pointer row_pointer(types::Array(f, symbolic::integer(10)));
    t.gep("q", "p", {symbolic::zero(), symbolic::one()}, row_pointer);
    t.read("p", {symbolic::zero(), symbolic::one()}, row_pointer);
    t.read("q", {symbolic::zero()}, pointer_to(f));

    // q = &p[0][1] points into p's memory: one class, seen as rows through p and as floats through q. The GEP's
    // row type is not attributed to q (the legacy analysis did).
    std::unique_ptr<analysis::AnalysisManager> manager;
    auto& type_analysis = analyze(t, manager);
    test::expect_info(type_analysis, "q", TypeClass::PseudoHeterogeneous, &f, 32);
    test::expect_info(type_analysis, "p", TypeClass::PseudoHeterogeneous, &f, 32);
}

TEST(TypeAnalysisPropagationTest, GepIntoArrayValue) {
    test::TypeSdfg t;
    auto f = scalar(types::PrimitiveType::Float);
    types::Array array(f, symbolic::integer(10));
    t.builder().add_container("a", array);
    t.ptr("q");
    t.gep("q", "a", {symbolic::integer(2)}, array);

    // q points into a's own storage, whose declaration is evidence.
    std::unique_ptr<analysis::AnalysisManager> manager;
    test::expect_info(analyze(t, manager), "q", TypeClass::Homogeneous, &f, 32);
}

TEST(TypeAnalysisPropagationTest, AddressOfPointerVariable) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    auto f = scalar(types::PrimitiveType::Float);
    types::Pointer opaque;
    t.gep("q", "p", {}, opaque);
    t.read("p", {symbolic::zero()}, pointer_to(f));

    // q = &p: q's memory is the variable p (level 1), and p's floats are q's level 2.
    std::unique_ptr<analysis::AnalysisManager> manager;
    auto& type_analysis = analyze(t, manager);
    test::expect_info(type_analysis, "q", TypeClass::Unknown, nullptr, std::nullopt);
    auto& level2 = type_analysis.info("q", nullptr, 2);
    EXPECT_EQ(level2.cls, TypeClass::Homogeneous);
    ASSERT_NE(level2.canonical, nullptr);
    EXPECT_EQ(*level2.canonical, f);
}

TEST(TypeAnalysisPropagationTest, NestedOpacity) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    auto f = scalar(types::PrimitiveType::Float);
    t.load_ptr("q", "p", pointer_to_opaque());
    t.read("q", {symbolic::zero()}, pointer_to(f));

    // The pointers loaded from p are read as floats, so the second level of p resolves.
    std::unique_ptr<analysis::AnalysisManager> manager;
    auto& type_analysis = analyze(t, manager);
    auto& level2 = type_analysis.info("p", nullptr, 2);
    EXPECT_EQ(level2.cls, TypeClass::Homogeneous);
    ASSERT_NE(level2.canonical, nullptr);
    EXPECT_EQ(*level2.canonical, f);
    EXPECT_TRUE(type_analysis.info("p").nested_resolved);
}

TEST(TypeAnalysisPropagationTest, NestedStore) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    auto f = scalar(types::PrimitiveType::Float);
    t.store_ptr("p", "q", pointer_to_opaque());
    t.read("q", {symbolic::zero()}, pointer_to(f));

    std::unique_ptr<analysis::AnalysisManager> manager;
    auto& level2 = analyze(t, manager).info("p", nullptr, 2);
    EXPECT_EQ(level2.cls, TypeClass::Homogeneous);
    ASSERT_NE(level2.canonical, nullptr);
    EXPECT_EQ(*level2.canonical, f);
}

TEST(TypeAnalysisPropagationTest, NestedUnresolved) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    t.load_ptr("q", "p", pointer_to_opaque());

    std::unique_ptr<analysis::AnalysisManager> manager;
    auto& type_analysis = analyze(t, manager);
    EXPECT_EQ(type_analysis.info("p", nullptr, 2).cls, TypeClass::Unknown);
    EXPECT_FALSE(type_analysis.info("p").nested_resolved);
}

TEST(TypeAnalysisPropagationTest, NestedPointerSlotClass) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    t.load_ptr("q", "p", pointer_to_opaque());
    t.read("p", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Int64)));

    // A pointer slot and an integer of the same width are never merged.
    std::unique_ptr<analysis::AnalysisManager> manager;
    EXPECT_EQ(analyze(t, manager).info("p").cls, TypeClass::Heterogeneous);
}

TEST(TypeAnalysisPropagationTest, ReassignmentMerges) {
    test::TypeSdfg t;
    t.ptr("p1", true);
    t.ptr("p2", true);
    t.ptr("q");
    t.in_if(
        [&] {
            t.alias("q", "p1");
        },
        [&] {
            t.alias("q", "p2");
        }
    );
    t.read("p1", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Float)));
    t.read("p2", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Double)));

    // Flow-insensitive: q may point to either, so all three share one class.
    std::unique_ptr<analysis::AnalysisManager> manager;
    auto& type_analysis = analyze(t, manager);
    for (auto container : {"p1", "p2", "q"}) {
        test::expect_info(type_analysis, container, TypeClass::Heterogeneous, nullptr, 32);
    }
}

TEST(TypeAnalysisPropagationTest, DisjointStayDisjoint) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("r", true);
    auto f = scalar(types::PrimitiveType::Float);
    auto d = scalar(types::PrimitiveType::Double);
    t.read("p", {symbolic::zero()}, pointer_to(f));
    t.read("r", {symbolic::zero()}, pointer_to(d));

    std::unique_ptr<analysis::AnalysisManager> manager;
    auto& type_analysis = analyze(t, manager);
    test::expect_info(type_analysis, "p", TypeClass::Homogeneous, &f, 32);
    test::expect_info(type_analysis, "r", TypeClass::Homogeneous, &d, 64);
}

TEST(TypeAnalysisScopeTest, ScopedSeesOnlyInside) {
    test::TypeSdfg t;
    t.ptr("p", true);
    auto f = scalar(types::PrimitiveType::Float);
    auto& loop_a = t.in_loop([&] {
        t.read("p", {symbolic::zero()}, pointer_to(f));
    });
    t.in_loop([&] {
        t.read("p", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Int32)));
    });

    std::unique_ptr<analysis::AnalysisManager> manager;
    auto& type_analysis = analyze(t, manager);
    EXPECT_EQ(type_analysis.info("p").cls, TypeClass::PseudoHeterogeneous);
    EXPECT_EQ(type_analysis.info("p", &loop_a).cls, TypeClass::Homogeneous);
    ASSERT_NE(type_analysis.info("p", &loop_a).canonical, nullptr);
    EXPECT_EQ(*type_analysis.info("p", &loop_a).canonical, f);
}

TEST(TypeAnalysisScopeTest, ScopedUsesGlobalAliases) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    auto f = scalar(types::PrimitiveType::Float);
    t.alias("q", "p");
    auto& loop = t.in_loop([&] {
        t.read("q", {symbolic::zero()}, pointer_to(f));
    });

    std::unique_ptr<analysis::AnalysisManager> manager;
    auto& info = analyze(t, manager).info("p", &loop);
    EXPECT_EQ(info.cls, TypeClass::Homogeneous);
    ASSERT_NE(info.canonical, nullptr);
    EXPECT_EQ(*info.canonical, f);
}

TEST(TypeAnalysisScopeTest, ScopedNoEvidence) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.read("p", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Float)));
    auto& loop = t.in_loop([] {
    });

    // No fallback to the evidence outside the scope.
    std::unique_ptr<analysis::AnalysisManager> manager;
    EXPECT_EQ(analyze(t, manager).info("p", &loop).cls, TypeClass::Unknown);
}

TEST(TypeAnalysisScopeTest, ScopeCacheInvalidation) {
    test::TypeSdfg t;
    t.ptr("p", true);
    auto f = scalar(types::PrimitiveType::Float);
    auto& loop = t.in_loop([&] {
        t.read("p", {symbolic::zero()}, pointer_to(f));
    });
    analysis::AnalysisManager manager(t.sdfg());
    EXPECT_EQ(manager.get<analysis::TypeAnalysis>().info("p", &loop).cls, TypeClass::Homogeneous);

    t.inside(loop.root(), [&] {
        t.read("p", {symbolic::zero()}, pointer_to(scalar(types::PrimitiveType::Double)));
    });
    manager.invalidate_all();
    EXPECT_EQ(manager.get<analysis::TypeAnalysis>().info("p", &loop).cls, TypeClass::Heterogeneous);
}
