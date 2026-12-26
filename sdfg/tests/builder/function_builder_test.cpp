#include <gtest/gtest.h>

#include "sdfg/builder/sdfg_builder.h"

using namespace sdfg;

TEST(FunctionBuilderTest, Empty) {
    builder::SDFGBuilder builder("sdfg_1", FunctionType_CPU);

    auto sdfg = builder.move();

    EXPECT_EQ(sdfg->name(), "sdfg_1");
    EXPECT_EQ(sdfg->containers().size(), 0);
}

TEST(FunctionBuilderTest, AddTransient) {
    builder::SDFGBuilder builder("sdfg_1", FunctionType_CPU);

    auto& container = builder.add_container("i", types::Scalar(types::PrimitiveType::UInt64));

    auto sdfg = builder.move();

    EXPECT_EQ(sdfg->containers().size(), 1);
    EXPECT_EQ(sdfg->exists("i"), true);
    EXPECT_EQ(sdfg->value_type("i"), types::Scalar(types::PrimitiveType::UInt64));
    EXPECT_FALSE(sdfg->is_argument("i"));
    EXPECT_FALSE(sdfg->is_external("i"));
    EXPECT_TRUE(sdfg->is_transient("i"));
}

TEST(FunctionBuilderTest, SymbolTypeAssumptions) {
    builder::SDFGBuilder builder("type_assumptions", FunctionType_CPU);
    builder.add_container("boolean", types::Scalar(types::PrimitiveType::Bool));
    builder.add_container("signed_small", types::Scalar(types::PrimitiveType::Int8));
    builder.add_container("signed_16", types::Scalar(types::PrimitiveType::Int16));
    builder.add_container("signed_32", types::Scalar(types::PrimitiveType::Int32));
    builder.add_container("signed_64", types::Scalar(types::PrimitiveType::Int64));
    builder.add_container("unsigned_8", types::Scalar(types::PrimitiveType::UInt8));
    builder.add_container("unsigned_small", types::Scalar(types::PrimitiveType::UInt16));
    builder.add_container("unsigned_32", types::Scalar(types::PrimitiveType::UInt32));
    builder.add_container("unsigned_64", types::Scalar(types::PrimitiveType::UInt64));
    builder.add_container("signed_wide", types::Scalar(types::PrimitiveType::Int128));
    builder.add_container("unsigned_wide", types::Scalar(types::PrimitiveType::UInt128));
    builder.add_container("pointer", types::Pointer());

    auto sdfg = builder.move();
    const auto& assumptions = sdfg->assumptions();
    auto check = [&](const char* name, const symbolic::Expression& lower, const symbolic::Expression& upper) {
        const auto& a = assumptions.at(symbolic::symbol(name));
        ASSERT_EQ(a.lower_bounds().size(), 1);
        ASSERT_EQ(a.upper_bounds().size(), 1);
        EXPECT_TRUE(symbolic::eq(*a.lower_bounds().begin(), lower));
        EXPECT_TRUE(symbolic::eq(*a.upper_bounds().begin(), upper));
    };
    check("boolean", symbolic::zero(), symbolic::one());
    check("signed_small", symbolic::integer(-128), symbolic::integer(127));
    check("signed_16", symbolic::integer(INT16_MIN), symbolic::integer(INT16_MAX));
    check("signed_32", symbolic::integer(INT32_MIN), symbolic::integer(INT32_MAX));
    check("signed_64", symbolic::integer(INT64_MIN), symbolic::integer(INT64_MAX));
    check("unsigned_8", symbolic::zero(), symbolic::integer(UINT8_MAX));
    check("unsigned_small", symbolic::zero(), symbolic::integer(65535));
    check("unsigned_32", symbolic::zero(), symbolic::integer(UINT32_MAX));
    check("unsigned_64", symbolic::zero(), SymEngine::Inf);
    check("signed_wide", SymEngine::NegInf, SymEngine::Inf);
    check("unsigned_wide", symbolic::zero(), SymEngine::Inf);
    check("pointer", symbolic::zero(), SymEngine::Inf);
}

TEST(FunctionBuilderTest, NVPTXSymbolAssumptions) {
    builder::SDFGBuilder builder("gpu_assumptions", FunctionType_NV_GLOBAL);
    auto sdfg = builder.move();
    ASSERT_EQ(sdfg->assumptions().size(), 12);
    for (const auto& [symbol, assumption] : sdfg->assumptions()) {
        ASSERT_EQ(assumption.lower_bounds().size(), 1);
        ASSERT_EQ(assumption.upper_bounds().size(), 1);
        EXPECT_TRUE(symbolic::eq(*assumption.lower_bounds().begin(), symbolic::zero()));
        EXPECT_TRUE(symbolic::eq(*assumption.upper_bounds().begin(), symbolic::integer(UINT32_MAX)));
    }
}

TEST(FunctionBuilderTest, AddArgument) {
    builder::SDFGBuilder builder("sdfg_1", FunctionType_CPU);

    auto& container = builder.add_container("i", types::Scalar(types::PrimitiveType::UInt64), true);

    auto sdfg = builder.move();

    EXPECT_EQ(sdfg->containers().size(), 1);
    EXPECT_EQ(sdfg->exists("i"), true);
    EXPECT_EQ(sdfg->value_type("i"), types::Scalar(types::PrimitiveType::UInt64));
    EXPECT_TRUE(sdfg->is_argument("i"));
    EXPECT_FALSE(sdfg->is_external("i"));
    EXPECT_FALSE(sdfg->is_transient("i"));
}

TEST(FunctionBuilderTest, AddExternal) {
    builder::SDFGBuilder builder("sdfg_1", FunctionType_CPU);

    auto& container = builder.add_container("i", types::Scalar(types::PrimitiveType::UInt64), false, true);

    auto sdfg = builder.move();

    EXPECT_EQ(sdfg->containers().size(), 1);
    EXPECT_EQ(sdfg->exists("i"), true);
    EXPECT_EQ(sdfg->value_type("i"), types::Scalar(types::PrimitiveType::UInt64));
    EXPECT_FALSE(sdfg->is_argument("i"));
    EXPECT_TRUE(sdfg->is_external("i"));
    EXPECT_FALSE(sdfg->is_transient("i"));
}

TEST(FunctionBuilderTest, AddExternal_LinkageType_External) {
    builder::SDFGBuilder builder("sdfg_1", FunctionType_CPU);

    auto& container = builder.add_external("i", types::Scalar(types::PrimitiveType::UInt64), LinkageType_External);

    auto sdfg = builder.move();

    EXPECT_EQ(sdfg->containers().size(), 1);
    EXPECT_EQ(sdfg->exists("i"), true);
    EXPECT_EQ(sdfg->value_type("i"), types::Scalar(types::PrimitiveType::UInt64));
    EXPECT_FALSE(sdfg->is_argument("i"));
    EXPECT_TRUE(sdfg->is_external("i"));
    EXPECT_FALSE(sdfg->is_transient("i"));
    EXPECT_EQ(sdfg->linkage_type("i"), LinkageType_External);
}

TEST(FunctionBuilderTest, AddExternal_LinkageType_Internal) {
    builder::SDFGBuilder builder("sdfg_1", FunctionType_CPU);

    auto& container = builder.add_external("i", types::Scalar(types::PrimitiveType::UInt64), LinkageType_Internal);

    auto sdfg = builder.move();

    EXPECT_EQ(sdfg->containers().size(), 1);
    EXPECT_EQ(sdfg->exists("i"), true);
    EXPECT_EQ(sdfg->value_type("i"), types::Scalar(types::PrimitiveType::UInt64));
    EXPECT_FALSE(sdfg->is_argument("i"));
    EXPECT_TRUE(sdfg->is_external("i"));
    EXPECT_FALSE(sdfg->is_transient("i"));
    EXPECT_EQ(sdfg->linkage_type("i"), LinkageType_Internal);
}

TEST(FunctionBuilderTest, DeclarationAccessors) {
    builder::SDFGBuilder builder("sdfg_1", FunctionType_CPU);
    types::Scalar index(types::PrimitiveType::UInt64);
    types::Scalar element(types::PrimitiveType::Float);
    builder.add_container("i", index);
    builder.add_container("p", types::Pointer(types::StorageType::NV_Generic(), 0, "", element), true);
    builder.add_container("q", types::Pointer(), true);
    builder.add_container("a", types::Array(element, symbolic::integer(4)));

    auto sdfg = builder.move();

    EXPECT_EQ(sdfg->kind("i"), types::TypeID::Scalar);
    EXPECT_EQ(sdfg->kind("p"), types::TypeID::Pointer);
    EXPECT_EQ(sdfg->kind("a"), types::TypeID::Array);
    EXPECT_EQ(sdfg->storage_type("p"), types::StorageType::NV_Generic());

    EXPECT_EQ(sdfg->scalar_type("i"), index);
    EXPECT_THROW(sdfg->scalar_type("a"), InvalidSDFGException);
    EXPECT_THROW(sdfg->scalar_type("p"), InvalidSDFGException);

    EXPECT_EQ(sdfg->value_type("a"), types::Array(element, symbolic::integer(4)));
    EXPECT_THROW(sdfg->value_type("p"), InvalidSDFGException);
    EXPECT_THROW(sdfg->kind("missing"), InvalidSDFGException);
}

TEST(FunctionBuilderTest, ExternalObjectType) {
    builder::SDFGBuilder builder("sdfg_1", FunctionType_CPU);
    types::Scalar element(types::PrimitiveType::Double);
    types::Function signature(element);
    builder.add_external("g", types::Pointer(element), LinkageType_External);
    builder.add_external("f", signature, LinkageType_External);
    builder.add_container("p", types::Pointer(element), true);

    auto sdfg = builder.move();

    EXPECT_EQ(sdfg->external_object_type("g"), element);
    EXPECT_EQ(sdfg->external_object_type("f"), signature);
    EXPECT_THROW(sdfg->external_object_type("p"), InvalidSDFGException);
}

TEST(FunctionBuilderTest, CopyContainer) {
    builder::SDFGBuilder source("source", FunctionType_CPU);
    types::Pointer pointer(types::StorageType::NV_Generic(), 16, "", types::Scalar(types::PrimitiveType::Float));
    source.add_container("p", pointer, true);
    source.add_external("g", pointer, LinkageType_Internal);

    builder::SDFGBuilder builder("sdfg_1", FunctionType_CPU);
    builder.copy_container(source.subject(), "p", ContainerRole::Argument);
    builder.copy_container(source.subject(), "p", ContainerRole::Transient, "p_copy");
    builder.copy_container(source.subject(), "g", ContainerRole::External);
    builder.copy_container(source.subject(), "p", ContainerRole::External, "p_external");

    EXPECT_EQ(*builder.declared_type("p"), pointer);
    EXPECT_EQ(*builder.declared_type("p_copy"), pointer);
    EXPECT_EQ(builder.declared_type("p_copy")->alignment(), 16);
    auto sdfg = builder.move();

    EXPECT_TRUE(sdfg->is_argument("p"));
    EXPECT_EQ(sdfg->storage_type("p_copy"), types::StorageType::NV_Generic());
    EXPECT_TRUE(sdfg->is_transient("p_copy"));
    EXPECT_EQ(sdfg->linkage_type("g"), LinkageType_Internal);
    EXPECT_EQ(sdfg->linkage_type("p_external"), LinkageType_External);
}

TEST(FunctionBuilderTest, ChangeStorageType) {
    builder::SDFGBuilder builder("sdfg_1", FunctionType_CPU);
    types::Scalar element(types::PrimitiveType::Float);
    builder.add_container("p", types::Pointer(types::StorageType::CPU_Heap(), 16, "", element), true);
    builder.change_storage_type("p", types::StorageType::NV_Generic());
    EXPECT_THROW(builder.change_storage_type("missing", types::StorageType::NV_Generic()), InvalidSDFGException);

    EXPECT_EQ(builder.declared_type("p")->alignment(), 16);
    EXPECT_EQ(*builder.declared_type("p"), types::Pointer(element));
    auto sdfg = builder.move();

    EXPECT_EQ(sdfg->storage_type("p"), types::StorageType::NV_Generic());
}

TEST(FunctionBuilderTest, RemoveTransient) {
    builder::SDFGBuilder builder("sdfg_1", FunctionType_CPU);

    auto& container = builder.add_container("i", types::Scalar(types::PrimitiveType::UInt64));

    builder.remove_container("i");

    auto sdfg = builder.move();

    EXPECT_EQ(sdfg->containers().size(), 0);
    EXPECT_EQ(sdfg->exists("i"), false);
}

TEST(FunctionBuilderTest, RemoveArgument) {
    builder::SDFGBuilder builder("sdfg_1", FunctionType_CPU);

    auto& container = builder.add_container("i", types::Scalar(types::PrimitiveType::UInt64), true);

    EXPECT_THROW(builder.remove_container("i"), sdfg::InvalidSDFGException);
}

TEST(FunctionBuilderTest, RemoveExternal) {
    builder::SDFGBuilder builder("sdfg_1", FunctionType_CPU);

    auto& container = builder.add_container("i", types::Scalar(types::PrimitiveType::UInt64), false, true);

    EXPECT_THROW(builder.remove_container("i"), sdfg::InvalidSDFGException);
}

TEST(FunctionBuilderTest, AddStructure) {
    builder::SDFGBuilder builder("sdfg_1", FunctionType_CPU);

    auto& structure = builder.add_structure("struct_1", false);

    auto sdfg = builder.move();

    EXPECT_EQ(sdfg->structures().size(), 1);
    EXPECT_EQ(sdfg->structure("struct_1").name(), "struct_1");
}

TEST(FunctionBuilderTest, FindNewName) {
    builder::SDFGBuilder builder("sdfg_1", FunctionType_CPU);

    auto& container = builder.add_container("i", types::Scalar(types::PrimitiveType::UInt64));

    auto new_name = builder.find_new_name("i");

    EXPECT_EQ(new_name, "i0");
}

TEST(FunctionBuilderTest, Assumptions) {
    builder::SDFGBuilder builder("sdfg_1", FunctionType_CPU);

    auto& container = builder.add_container("i", types::Scalar(types::PrimitiveType::UInt8));
    auto sdfg = builder.move();

    auto symbol = symbolic::symbol("i");
    EXPECT_EQ(sdfg->has_assumption(symbol), true);

    auto assumption = sdfg->assumption(symbol);
    EXPECT_EQ(assumption.symbol()->get_name(), symbol->get_name());
}

TEST(FunctionBuilderTest, DeclarationsAreStoredWithoutPointee) {
    // Pointees, also of pointers in arrays, are stored as hints: the declaration itself is opaque.
    builder::SDFGBuilder builder("sdfg_1", FunctionType_CPU);
    types::Scalar element(types::PrimitiveType::Float);
    types::Pointer pointer(element);
    types::Array pointers(pointer, symbolic::integer(4));
    builder.add_container("p", pointer);
    builder.add_container("a", pointers);

    EXPECT_EQ(*builder.declared_type("p"), pointer);
    EXPECT_EQ(*builder.declared_type("a"), pointers);
    auto sdfg = builder.move();

    EXPECT_EQ(sdfg->kind("p"), types::TypeID::Pointer);
    EXPECT_EQ(sdfg->value_type("a"), types::Array(types::Pointer(), symbolic::integer(4)));
}

TEST(FunctionBuilderTest, ChangeTypeAndRenameKeepTheHintInStep) {
    builder::SDFGBuilder builder("sdfg_1", FunctionType_CPU);
    types::Pointer floats{types::Scalar(types::PrimitiveType::Float)};
    types::Pointer doubles{types::Scalar(types::PrimitiveType::Double)};
    builder.add_container("p", floats);

    builder.change_type("p", doubles);
    EXPECT_EQ(*builder.declared_type("p"), doubles);
    builder.rename_container("p", "q");
    EXPECT_EQ(*builder.declared_type("q"), doubles);
    builder.change_type("q", types::Pointer());
    EXPECT_EQ(*builder.declared_type("q"), types::Pointer());
}
