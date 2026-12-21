#include "sdfg/types/utils.h"

#include <gtest/gtest.h>

#include "sdfg/builder/sdfg_builder.h"
#include "sdfg/types/array.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/types/structure.h"
#include "sdfg/types/tensor.h"
#include "sdfg/types/type.h"

using namespace sdfg;

TEST(TypeInferenceTest, Identity) {
    builder::SDFGBuilder builder("test", FunctionType_CPU);
    auto& function = builder.subject();

    data_flow::Subset subset = {};

    types::Scalar scalar_type(types::PrimitiveType::Int32);
    auto inferred1 = types::infer_type(function, scalar_type, subset);
    EXPECT_EQ(*inferred1, scalar_type);

    types::Array array_type(scalar_type, symbolic::integer(10));
    auto inferred2 = types::infer_type(function, array_type, subset);
    EXPECT_EQ(*inferred2, array_type);

    types::Pointer pointer_type(scalar_type);
    auto inferred3 = types::infer_type(function, pointer_type, subset);
    EXPECT_EQ(*inferred3, pointer_type);

    types::Structure structure_type("test");
    auto inferred4 = types::infer_type(function, structure_type, subset);
    EXPECT_EQ(*inferred4, structure_type);
}

TEST(TypeInferenceTest, Scalar) {
    builder::SDFGBuilder builder("test", FunctionType_CPU);
    auto& function = builder.subject();

    types::Scalar scalar_type(types::PrimitiveType::Int32);
    data_flow::Subset subset = {};
    auto inferred = types::infer_type(function, scalar_type, subset);
    EXPECT_EQ(*inferred, scalar_type);
}

TEST(TypeInferenceTest, ElementType) {
    builder::SDFGBuilder builder("test", FunctionType_CPU);
    auto& function = builder.subject();

    types::Scalar scalar_type(types::PrimitiveType::Int32);
    types::Array array_type(scalar_type, symbolic::integer(10));

    data_flow::Subset subset = {symbolic::integer(0)};
    auto inferred = types::infer_type(function, array_type, subset);
    EXPECT_EQ(*inferred, scalar_type);
}

TEST(TypeInferenceTest, PointeeType) {
    builder::SDFGBuilder builder("test", FunctionType_CPU);
    auto& function = builder.subject();

    types::Scalar scalar_type(types::PrimitiveType::Int32);
    types::Pointer pointer_type(scalar_type);

    data_flow::Subset subset = {symbolic::integer(0)};
    auto inferred = types::infer_type(function, pointer_type, subset);
    EXPECT_EQ(*inferred, scalar_type);
}

TEST(TypeInferenceTest, StructureMember) {
    builder::SDFGBuilder builder("test", FunctionType_CPU);

    auto& sd = builder.add_structure("test", false);

    types::Scalar scalar_type1(types::PrimitiveType::Int32);
    sd.add_member(scalar_type1);

    types::Scalar scalar_type2(types::PrimitiveType::Float);
    sd.add_member(scalar_type2);

    auto& function = builder.subject();

    types::Structure structure_type("test");
    data_flow::Subset subset = {symbolic::integer(1)};
    auto inferred = types::infer_type(function, structure_type, subset);
    EXPECT_EQ(*inferred, scalar_type2);
}

TEST(TypeInferenceTest, Tensor) {
    builder::SDFGBuilder builder("test", FunctionType_CPU);
    auto& function = builder.subject();

    types::Scalar scalar_type(types::PrimitiveType::Int32);
    symbolic::MultiExpression shape = {symbolic::integer(10)};
    types::Tensor tensor_1d(scalar_type, shape);

    symbolic::MultiExpression shape_2d = {symbolic::integer(10), symbolic::integer(20)};
    types::Tensor tensor_2d(scalar_type, shape_2d);

    data_flow::Subset subset = {symbolic::integer(0)};
    auto inferred = types::infer_type(function, tensor_1d, subset);
    EXPECT_EQ(*inferred, scalar_type);

    auto inferred2 = types::infer_type(function, tensor_2d, subset);
    EXPECT_TRUE(inferred2->type_id() == types::TypeID::Tensor);

    auto& inferred_tensor = static_cast<types::Tensor&>(*inferred2);
    EXPECT_EQ(inferred_tensor.element_type(), scalar_type);
    EXPECT_EQ(inferred_tensor.shape().size(), 1);
    EXPECT_TRUE(symbolic::eq(inferred_tensor.shape().at(0), symbolic::integer(20)));
    EXPECT_EQ(inferred_tensor.strides().size(), 1);
    EXPECT_TRUE(symbolic::eq(inferred_tensor.strides().at(0), symbolic::integer(1)));
}

TEST(PeelToNextElement, Scalar) {
    types::Scalar scalar_type(types::PrimitiveType::Int32);
    auto* peeled = types::peel_to_next_element(scalar_type);
    EXPECT_EQ(peeled, &scalar_type);
}

TEST(PeelToNextElement, Array) {
    types::Scalar scalar_type(types::PrimitiveType::Int32);
    types::Array array_type(scalar_type, symbolic::integer(10));
    auto* peeled = types::peel_to_next_element(array_type);
    EXPECT_EQ(*peeled, scalar_type);
}

TEST(PeelToNextElement, Pointer) {
    types::Scalar scalar_type(types::PrimitiveType::Int32);
    types::Pointer pointer_type(scalar_type);
    auto* peeled = types::peel_to_next_element(pointer_type);
    EXPECT_EQ(*peeled, scalar_type);
}

TEST(PeelToNextElement, Tensor) {
    types::Scalar scalar_type(types::PrimitiveType::Int32);
    symbolic::MultiExpression shape = {symbolic::integer(10)};
    types::Tensor tensor_type(scalar_type, shape);
    auto* peeled = types::peel_to_next_element(tensor_type);
    EXPECT_EQ(*peeled, scalar_type);
}

TEST(PeelToNextElement, NestedArray) {
    types::Scalar scalar_type(types::PrimitiveType::Int32);
    types::Array array_type1(scalar_type, symbolic::integer(10));
    types::Array array_type2(array_type1, symbolic::integer(20));
    auto* peeled = types::peel_to_next_element(array_type2);
    EXPECT_EQ(*peeled, array_type1);
}

TEST(PeelToNextElement, NestedPointer) {
    types::Scalar scalar_type(types::PrimitiveType::Int32);
    types::Pointer pointer_type1(scalar_type);
    types::Pointer pointer_type2(types::StorageType::CPU_Heap(), 8, "", pointer_type1);
    auto* peeled = types::peel_to_next_element(pointer_type2);
    EXPECT_EQ(*peeled, pointer_type1);
}

namespace {

types::Scalar scalar(types::PrimitiveType type) {
    return types::Scalar(type);
}

} // namespace

TEST(WidthCompatibleTest, SameWidthScalars) {
    using types::PrimitiveType;
    EXPECT_TRUE(types::width_compatible(scalar(PrimitiveType::Int32), scalar(PrimitiveType::UInt32)));
    EXPECT_TRUE(types::width_compatible(scalar(PrimitiveType::Int32), scalar(PrimitiveType::Float)));
    EXPECT_TRUE(types::width_compatible(scalar(PrimitiveType::Half), scalar(PrimitiveType::BFloat)));
    EXPECT_TRUE(types::width_compatible(scalar(PrimitiveType::Int64), scalar(PrimitiveType::Double)));
}

TEST(WidthCompatibleTest, DifferentWidthScalars) {
    using types::PrimitiveType;
    EXPECT_FALSE(types::width_compatible(scalar(PrimitiveType::Float), scalar(PrimitiveType::Double)));
    EXPECT_FALSE(types::width_compatible(scalar(PrimitiveType::Int8), scalar(PrimitiveType::Int32)));
    EXPECT_FALSE(types::width_compatible(scalar(PrimitiveType::Bool), scalar(PrimitiveType::Int32)));
}

TEST(WidthCompatibleTest, SymmetricAndReflexiveExceptVoid) {
    std::vector<types::PrimitiveType> primitives;
    for (int i = types::PrimitiveType::Void; i <= types::PrimitiveType::Float8E5M2; ++i) {
        primitives.push_back(static_cast<types::PrimitiveType>(i));
    }
    for (auto a : primitives) {
        EXPECT_EQ(types::width_compatible(scalar(a), scalar(a)), a != types::PrimitiveType::Void) << a;
        for (auto b : primitives) {
            EXPECT_EQ(types::width_compatible(scalar(a), scalar(b)), types::width_compatible(scalar(b), scalar(a)))
                << a << " " << b;
        }
    }
}

TEST(WidthCompatibleTest, StructuresOnlyMatchThemselves) {
    types::Structure s("S");
    EXPECT_TRUE(types::width_compatible(s, types::Structure("S")));
    EXPECT_FALSE(types::width_compatible(s, types::Structure("T")));
    EXPECT_FALSE(types::width_compatible(s, scalar(types::PrimitiveType::Int64)));
}

TEST(WidthCompatibleTest, PointerSlotsOnlyMatchPointers) {
    types::Pointer opaque;
    types::Pointer float_pointer(scalar(types::PrimitiveType::Float));
    EXPECT_TRUE(types::width_compatible(opaque, float_pointer));
    EXPECT_FALSE(types::width_compatible(opaque, scalar(types::PrimitiveType::Int64)));
}

TEST(WidthCompatibleTest, VoidMatchesNothing) {
    EXPECT_FALSE(types::width_compatible(scalar(types::PrimitiveType::Void), scalar(types::PrimitiveType::Int8)));
}

TEST(WidthCompatibleTest, ArraysCompareInnermostElements) {
    types::Array floats(scalar(types::PrimitiveType::Float), symbolic::integer(16));
    types::Array ints(scalar(types::PrimitiveType::Int32), symbolic::integer(4));
    EXPECT_TRUE(types::width_compatible(floats, ints));
    EXPECT_TRUE(types::width_compatible(floats, scalar(types::PrimitiveType::Float)));
}

TEST(SameLayoutTest, Arrays) {
    auto f = scalar(types::PrimitiveType::Float);
    types::Array four(f, symbolic::integer(4));
    EXPECT_TRUE(types::same_layout(f, f));
    EXPECT_TRUE(types::same_layout(four, types::Array(f, symbolic::integer(4))));
    EXPECT_FALSE(types::same_layout(four, types::Array(f, symbolic::integer(8))));
    EXPECT_FALSE(types::same_layout(four, f));
    EXPECT_TRUE(types::same_layout(types::Array(scalar(types::PrimitiveType::Int32), symbolic::integer(4)), four));
}

TEST(SameLayoutTest, Tensors) {
    auto f = scalar(types::PrimitiveType::Float);
    symbolic::MultiExpression shape = {symbolic::integer(4), symbolic::integer(8)};
    types::Tensor row_major(f, math::tensor::TensorLayout(shape));
    types::Tensor same(f, math::tensor::TensorLayout(shape));
    types::Tensor column_major(f, math::tensor::TensorLayout(shape, {symbolic::one(), symbolic::integer(4)}));
    EXPECT_TRUE(types::same_layout(row_major, same));
    EXPECT_FALSE(types::same_layout(row_major, column_major));
}

TEST(WithPointeeTest, RestoresTheHintOnPointers) {
    types::Scalar element(types::PrimitiveType::Float);
    types::Pointer opaque(types::StorageType::NV_Generic(), 16, "");
    auto typed = types::with_pointee(opaque, &element);
    EXPECT_EQ(*typed, types::Pointer(element));
    EXPECT_EQ(typed->storage_type(), types::StorageType::NV_Generic());
    EXPECT_EQ(typed->alignment(), 16);
    EXPECT_EQ(*types::with_pointee(opaque, nullptr), opaque);
    EXPECT_EQ(*types::with_pointee(element, &element), element);
}
