#include <gtest/gtest.h>

#include "sdfg/builder/structured_sdfg_builder.h"
using namespace sdfg;

TEST(StructuredSDFGTest, Clone) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);

    types::Scalar desc(types::PrimitiveType::UInt64);
    builder.add_container("N", desc, true);
    builder.add_container("M", desc, false, true);
    builder.add_container("i", desc);

    builder.add_structure("struct_1", false);
    types::Structure desc_struct("struct_1");
    builder.add_container("S", desc_struct);

    auto& root = builder.subject().root();
    auto& block = builder.add_assignments(root, {{symbolic::symbol("N"), SymEngine::integer(10)}});

    auto sdfg = builder.move();

    auto cloned_sdfg = sdfg->clone();
    EXPECT_EQ(cloned_sdfg->name(), "sdfg_1");
    EXPECT_EQ(cloned_sdfg->containers().size(), 4);
    EXPECT_EQ(cloned_sdfg->arguments().size(), 1);
    EXPECT_EQ(cloned_sdfg->externals().size(), 1);
    EXPECT_EQ(cloned_sdfg->structures().size(), 1);

    auto& cloned_root = cloned_sdfg->root();
    EXPECT_EQ(cloned_root.size(), 1);

    auto& cloned_block = cloned_root.at(0);
    auto* assignment_block = dynamic_cast<const structured_control_flow::AssignmentBlock*>(&cloned_block);
    EXPECT_TRUE(assignment_block);
    EXPECT_EQ(assignment_block->assignments().size(), 1);
    EXPECT_TRUE(symbolic::eq(assignment_block->assignments().at(symbolic::symbol("N")), symbolic::integer(10)));
}

TEST(StructuredSDFGTest, Metadata) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);

    auto sdfg = builder.move();
    sdfg->add_metadata("key", "value");

    EXPECT_EQ(sdfg->metadata("key"), "value");

    sdfg->remove_metadata("key");
    EXPECT_THROW(sdfg->metadata("key"), std::out_of_range);
}

namespace {

/// A StructuredSDFG whose declarations are set directly, bypassing the builder's pointee stripping.
class RawDeclarationSDFG : public StructuredSDFG {
public:
    RawDeclarationSDFG() : StructuredSDFG("sdfg_1", FunctionType_CPU) {
    }

    void declare(const std::string& name, const types::IType& type) {
        this->containers_[name] = type.clone();
    }
};

} // namespace

TEST(StructuredSDFGTest, V4_TypedPointerDeclarationRejected) {
    types::Scalar f(types::PrimitiveType::Float);
    types::Pointer typed(f);

    RawDeclarationSDFG pointer;
    pointer.declare("p", typed);
    EXPECT_THROW(pointer.validate(), InvalidSDFGException);

    RawDeclarationSDFG array;
    array.declare("a", types::Array(typed, symbolic::integer(4)));
    EXPECT_THROW(array.validate(), InvalidSDFGException);

    RawDeclarationSDFG opaque;
    opaque.declare("p", types::Pointer());
    opaque.declare("a", types::Array(types::Pointer(), symbolic::integer(4)));
    EXPECT_NO_THROW(opaque.validate());
}

TEST(StructuredSDFGTest, V4_BuilderDeclarationsValidate) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);
    types::Scalar f(types::PrimitiveType::Float);
    types::Pointer typed(f);
    builder.add_container("p", typed, true);
    builder.add_container("a", types::Array(typed, symbolic::integer(4)));
    builder.add_container("g", typed, false, true);
    // Function signatures keep their typed pointers (ABI).
    types::Function signature(typed);
    signature.add_param(typed);
    builder.add_container("callee", signature, false, true);

    EXPECT_NO_THROW(builder.subject().validate());
}
