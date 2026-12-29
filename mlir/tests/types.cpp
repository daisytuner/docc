#include <gtest/gtest.h>

#include "helpers.h"

#define float_types_test(mlir_type, buffer_type, input)                                                     \
    TEST(TypesTest, ElementwiseAdd_##mlir_type) {                                                           \
        check<buffer_type, buffer_type, buffer_type>(                                                       \
            "#map = affine_map<(d0, d1) -> (d0, d1)>\n"                                                     \
            "module {\n"                                                                                    \
            "  func.func @GraphModule(%arg0: tensor<2x4x" #mlir_type ">, %arg1: tensor<2x4x" #mlir_type     \
            ">) -> tensor<2x4x" #mlir_type                                                                  \
            "> {\n"                                                                                         \
            "    %0 = tensor.empty() : tensor<2x4x" #mlir_type                                              \
            ">\n"                                                                                           \
            "    %1 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = [\"parallel\", " \
            "\"parallel\"]} ins(%arg0, %arg1 : tensor<2x4x" #mlir_type ">, tensor<2x4x" #mlir_type          \
            ">) outs(%0 : tensor<2x4x" #mlir_type                                                           \
            ">) {\n"                                                                                        \
            "    ^bb0(%in: " #mlir_type ", %in_0: " #mlir_type ", %out: " #mlir_type                        \
            "):\n"                                                                                          \
            "      %2 = arith.addf %in, %in_0 : " #mlir_type                                                \
            "\n"                                                                                            \
            "      linalg.yield %2 : " #mlir_type                                                           \
            "\n"                                                                                            \
            "    } -> tensor<2x4x" #mlir_type                                                               \
            ">\n"                                                                                           \
            "    return %1 : tensor<2x4x" #mlir_type                                                        \
            ">\n"                                                                                           \
            "  }\n"                                                                                         \
            "}\n",                                                                                          \
            "GraphModule",                                                                                  \
            {},                                                                                             \
            []() -> buffer_type {                                                                           \
                return buffer_type::empty({2, 4});                                                          \
            },                                                                                              \
            buffer_type::input,                                                                             \
            buffer_type::input                                                                              \
        );                                                                                                  \
    }

float_types_test(f32, TensorF32, randn({2, 4}));
float_types_test(f64, TensorF64, randn({2, 4}));
float_types_test(
    f16,
    TensorF16,
    values(
        {2, 4},
        {-1.7568359375, 1.6904296875, 0.1312255859, -0.1055297852, 0.6259765625, 0.0028705597, 0.1248779297, 1.4267578125}
    )
);
float_types_test(
    bf16,
    TensorBF16,
    values(
        {2, 4},
        {-0.5585937500, 0.2128906250, 0.8242187500, -0.1162109375, 1.7812500000, 0.2138671875, 0.5273437500, 1.0937500000}
    )
);

#define int_types_test(mlir_type, base_mlir_type, buffer_type, low, high)                                   \
    TEST(TypesTest, ElementwiseAdd_##mlir_type) {                                                           \
        check<buffer_type, buffer_type, buffer_type>(                                                       \
            "#map = affine_map<(d0, d1) -> (d0, d1)>\n"                                                     \
            "module {\n"                                                                                    \
            "  func.func @GraphModule(%arg0: tensor<2x4x" #mlir_type ">, %arg1: tensor<2x4x" #mlir_type     \
            ">) -> tensor<2x4x" #mlir_type                                                                  \
            "> {\n"                                                                                         \
            "    %0 = tensor.empty() : tensor<2x4x" #mlir_type                                              \
            ">\n"                                                                                           \
            "    %1 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = [\"parallel\", " \
            "\"parallel\"]} ins(%arg0, %arg1 : tensor<2x4x" #mlir_type ">, tensor<2x4x" #mlir_type          \
            ">) outs(%0 : tensor<2x4x" #mlir_type                                                           \
            ">) {\n"                                                                                        \
            "    ^bb0(%in: " #mlir_type ", %in_0: " #mlir_type ", %out: " #mlir_type                        \
            "):\n"                                                                                          \
            "      %2 = builtin.unrealized_conversion_cast %in : " #mlir_type " to " #base_mlir_type        \
            "\n"                                                                                            \
            "      %3 = builtin.unrealized_conversion_cast %in_0 : " #mlir_type " to " #base_mlir_type      \
            "\n"                                                                                            \
            "      %4 = arith.addi %2, %3 : " #base_mlir_type                                               \
            "\n"                                                                                            \
            "      %5 = builtin.unrealized_conversion_cast %4 : " #base_mlir_type " to " #mlir_type         \
            "\n"                                                                                            \
            "      linalg.yield %5 : " #mlir_type                                                           \
            "\n"                                                                                            \
            "    } -> tensor<2x4x" #mlir_type                                                               \
            ">\n"                                                                                           \
            "    return %1 : tensor<2x4x" #mlir_type                                                        \
            ">\n"                                                                                           \
            "  }\n"                                                                                         \
            "}\n",                                                                                          \
            "GraphModule",                                                                                  \
            {},                                                                                             \
            []() -> buffer_type {                                                                           \
                return buffer_type::empty({2, 4});                                                          \
            },                                                                                              \
            buffer_type::randint({2, 4}, low, high),                                                        \
            buffer_type::randint({2, 4}, low, high)                                                         \
        );                                                                                                  \
    }

int_types_test(ui8, i8, TensorUI8, 0, 100);
int_types_test(si8, i8, TensorSI8, -100, 100);
int_types_test(ui16, i16, TensorUI16, 0, 100);
int_types_test(si16, i16, TensorSI16, -100, 100);
int_types_test(ui32, i32, TensorUI32, 0, 100);
int_types_test(si32, i32, TensorSI32, -100, 100);
int_types_test(ui64, i64, TensorUI64, 0, 100);
int_types_test(si64, i64, TensorSI64, -100, 100);

TEST(TypesTest, ElementwiseAdd_i1) {
    check<TensorI1, TensorI1, TensorI1>(
        R"(
#map = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @GraphModule(%arg0: tensor<2x4xi1>, %arg1: tensor<2x4xi1>) -> tensor<2x4xi1> {
    %0 = tensor.empty() : tensor<2x4xi1>
    %1 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%arg0, %arg1 : tensor<2x4xi1>, tensor<2x4xi1>) outs(%0 : tensor<2x4xi1>) {
    ^bb0(%in: i1, %in_0: i1, %out: i1):
      %2 = arith.andi %in, %in_0 : i1
      linalg.yield %2 : i1
    } -> tensor<2x4xi1>
    return %1 : tensor<2x4xi1>
  }
}
)",
        "GraphModule",
        {},
        []() -> TensorI1 {
            return TensorI1::empty({2, 4});
        },
        TensorI1::values({2, 4}, {true, false, true, true, true, false, false, false}),
        TensorI1::values({2, 4}, {false, true, false, true, true, true, false, false})
    );
}
