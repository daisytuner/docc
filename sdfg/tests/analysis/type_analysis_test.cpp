#include "sdfg/analysis/type_analysis.h"

#include <gtest/gtest.h>

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/types/type.h"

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

// Regression contract for the memlet-sourced type analysis. DISABLED_ tests state the intended results, which the
// current analysis does not produce yet; they are enabled while the analysis is reworked.

TEST(TypeAnalysisTest, DISABLED_GepDestinationType) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    types::Scalar f(types::PrimitiveType::Float);
    types::Pointer row_pointer(types::Array(f, symbolic::integer(10)));
    t.gep("q", "p", {symbolic::zero(), symbolic::one()}, row_pointer);

    analysis::AnalysisManager manager(t.sdfg());
    auto& type_analysis = manager.get<analysis::TypeAnalysis>();

    // q = &p[0][1] addresses a float, not a row.
    types::Pointer float_pointer(f);
    test::expect_outer_type(type_analysis, "q", &float_pointer);
}

TEST(TypeAnalysisTest, DISABLED_OpaqueAliasPropagation) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    types::Scalar f(types::PrimitiveType::Float);
    types::Pointer float_pointer(f);
    t.alias("q", "p");
    t.read("q", {symbolic::zero()}, float_pointer);

    analysis::AnalysisManager manager(t.sdfg());
    auto& type_analysis = manager.get<analysis::TypeAnalysis>();

    // The copy's void** view is no evidence; p and q point to the same floats.
    test::expect_outer_type(type_analysis, "p", &float_pointer);
    test::expect_outer_type(type_analysis, "q", &float_pointer);
}

TEST(TypeAnalysisTest, DISABLED_NestedOpacity) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    types::Pointer opaque;
    types::Pointer pointer_to_opaque(static_cast<const types::IType&>(opaque));
    types::Scalar f(types::PrimitiveType::Float);
    types::Pointer float_pointer(f);
    t.load_ptr("q", "p", pointer_to_opaque);
    t.read("q", {symbolic::zero()}, float_pointer);

    analysis::AnalysisManager manager(t.sdfg());
    auto& type_analysis = manager.get<analysis::TypeAnalysis>();

    // The pointers loaded from p are read as floats, so the second level of p resolves.
    types::Pointer pointer_to_float_pointer(static_cast<const types::IType&>(float_pointer));
    test::expect_outer_type(type_analysis, "p", &pointer_to_float_pointer);
}

TEST(TypeAnalysisTest, DISABLED_DeclaredCastConflict) {
    test::TypeSdfg t;
    types::Scalar f(types::PrimitiveType::Float);
    t.builder().add_container("p", types::Pointer(f), true);
    types::Pointer int_pointer{types::Scalar(types::PrimitiveType::Int32)};
    t.read("p", {symbolic::zero()}, int_pointer);

    analysis::AnalysisManager manager(t.sdfg());
    auto& type_analysis = manager.get<analysis::TypeAnalysis>();

    // Accesses decide; the declared float pointee is only a hint.
    test::expect_outer_type(type_analysis, "p", &int_pointer);
}

TEST(TypeAnalysisTest, DISABLED_SignednessIsPseudo) {
    test::TypeSdfg t;
    t.ptr("p", true);
    types::Pointer int_pointer{types::Scalar(types::PrimitiveType::Int32)};
    types::Pointer uint_pointer{types::Scalar(types::PrimitiveType::UInt32)};
    t.write("p", {symbolic::zero()}, int_pointer);
    t.read("p", {symbolic::one()}, uint_pointer);

    analysis::AnalysisManager manager(t.sdfg());
    auto& type_analysis = manager.get<analysis::TypeAnalysis>();

    // Same width, different signedness: still one element type, the written one.
    test::expect_outer_type(type_analysis, "p", &int_pointer);
}

TEST(TypeAnalysisTest, DISABLED_ByteGepIsAddressOnly) {
    test::TypeSdfg t;
    t.ptr("p", true);
    t.ptr("q");
    types::Pointer byte_pointer{types::Scalar(types::PrimitiveType::Int8)};
    types::Pointer float_pointer{types::Scalar(types::PrimitiveType::Float)};
    t.gep("q", "p", {symbolic::integer(4)}, byte_pointer);
    t.read("p", {symbolic::zero()}, float_pointer);

    analysis::AnalysisManager manager(t.sdfg());
    auto& type_analysis = manager.get<analysis::TypeAnalysis>();

    // A byte offset computation does not access memory.
    test::expect_outer_type(type_analysis, "p", &float_pointer);
}

TEST(TypeAnalysisTest, MemsetIsBulk) {
    test::TypeSdfg t;
    t.ptr("p", true);
    types::Pointer float_pointer{types::Scalar(types::PrimitiveType::Float)};
    t.memset("p", symbolic::integer(40));
    t.read("p", {symbolic::zero()}, float_pointer);

    analysis::AnalysisManager manager(t.sdfg());
    auto& type_analysis = manager.get<analysis::TypeAnalysis>();

    test::expect_outer_type(type_analysis, "p", &float_pointer);
}
