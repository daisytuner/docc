#include "helpers.h"

#include <string>

#include <gtest/gtest.h>

TEST(BasicsTest, Return) {
    check<ScalarF32, ScalarF32>(
        R"(
module {
  func.func @test_return(%arg0: f32) -> f32 {
    return %arg0 : f32
  }
}
)",
        "test_return",
        {},
        []() -> ScalarF32 {
            return ScalarF32::empty();
        },
        ScalarF32::value(1.5f)
    );
}

TEST(BasicsTest, ConstantReturn) {
    check<ScalarF32>(
        R"(
module {
  func.func @test_constant_return() -> f32 {
    %cst = arith.constant 1.500000e+00 : f32
    return %cst : f32
  }
}
)",
        "test_constant_return",
        {},
        []() -> ScalarF32 {
            return ScalarF32::empty();
        }
    );
}

TEST(BasicsTest, TensorReturn) {
    check_static<TensorF32, TensorF32>(
        R"(
#map = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @test_tensor_return(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %0 = tensor.empty() : tensor<2x3xf32>
    %1 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%arg0 : tensor<2x3xf32>) outs(%0 : tensor<2x3xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<2x3xf32>
    return %1 : tensor<2x3xf32>
  }
}
)",
        "test_tensor_return",
        {},
        TensorF32::values({2, 3}, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f}),
        []() -> TensorF32 {
            return TensorF32::empty({2, 3});
        },
        TensorF32::values({2, 3}, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f})
    );
}

TEST(BasicsTest, MultipleReturn) {
    check<std::pair<ScalarF32, ScalarSI32>, ScalarF32, ScalarSI32>(
        R"(
module {
  func.func @test_multiple_return(%arg0: f32, %arg1: i32) -> (f32, i32) {
    return %arg0, %arg1 : f32, i32
  }
}
)",
        "test_multiple_return",
        {},
        []() -> std::pair<ScalarF32, ScalarSI32> {
            return std::pair<ScalarF32, ScalarSI32>({ScalarF32::empty(), ScalarSI32::empty()});
        },
        ScalarF32::value(1.5f),
        ScalarSI32::value(42)
    );
}

TEST(BasicsTest, TrippleReturn) {
    check<std::tuple<ScalarF32, ScalarSI32, ScalarF32>, ScalarF32, ScalarSI32>(
        R"(
module {
  func.func @test_multiple_return(%arg0: f32, %arg1: i32) -> (f32, i32, f32) {
    return %arg0, %arg1, %arg0 : f32, i32, f32
  }
}
)",
        "test_multiple_return",
        {},
        []() -> std::tuple<ScalarF32, ScalarSI32, ScalarF32> {
            return std::tuple<
                ScalarF32,
                ScalarSI32,
                ScalarF32>({ScalarF32::empty(), ScalarSI32::empty(), ScalarF32::empty()});
        },
        ScalarF32::value(1.5f),
        ScalarSI32::value(42)
    );
}
