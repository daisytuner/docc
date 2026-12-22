#include <cmath>

#include <gtest/gtest.h>

#include "helpers.h"

TEST(LinearTest, SingleNoBiasConst) {
    check<TensorF32, TensorF32>(
        R"(
module {
  func.func @SingleNoBiasNet(%arg0: tensor<8x10xf32>) -> tensor<8x5xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant dense_resource<torch_tensor_5_10_torch.float32> : tensor<5x10xf32>
    %0 = tensor.empty() : tensor<10x5xf32>
    %transposed = linalg.transpose ins(%cst_0 : tensor<5x10xf32>) outs(%0 : tensor<10x5xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<8x5xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<8x5xf32>) -> tensor<8x5xf32>
    %3 = linalg.matmul ins(%arg0, %transposed : tensor<8x10xf32>, tensor<10x5xf32>) outs(%2 : tensor<8x5xf32>) -> tensor<8x5xf32>
    return %3 : tensor<8x5xf32>
  }
}

{-#
  dialect_resources: {
    builtin: {
      torch_tensor_5_10_torch.float32: "0x040000007516453E25BD143DB009E5BB2A7796BECA5B0E3E803B2C3E3FAA8E3EFA9D8E3EA2CE903E0177D5BBE86CB5BD6AC18E3CFBF6DF3D6375663EDC73953EA57012BEA1A555BE8227273E91C700BEF65C5E3EF1DD4CBD005383BE7FA9C7BD944B853EF9B598BCDDC8973EDAAE893E3F568DBD55EBC13B974517BE5553A2BD7DC0103E4EFC003ED7A5643E195D8C3DFB56443C1B859F3EDEE6463EDDD4503E673F243E333EE83DC71DF0BD8F152A3E8509DA3DED08D0BDF1F5C7BD7205A6BD7992783D1DD5773ED66C52BE"
    }
  }
#-}
)",
        "SingleNoBiasNet",
        {.rtol = 1e-5},
        []() -> TensorF32 {
            return TensorF32::empty({8, 5});
        },
        TensorF32::randn({8, 10})
    );
}

TEST(LinearTest, SingleNoBias) {
    const float k_sqrt = sqrtf(1.0f / 10.0f);
    check<TensorF32, TensorF32, TensorF32>(
        R"(
module {
  func.func @GraphModule(%arg0: tensor<5x10xf32>, %arg1: tensor<8x10xf32>) -> tensor<8x5xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<10x5xf32>
    %transposed = linalg.transpose ins(%arg0 : tensor<5x10xf32>) outs(%0 : tensor<10x5xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<8x5xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<8x5xf32>) -> tensor<8x5xf32>
    %3 = linalg.matmul ins(%arg1, %transposed : tensor<8x10xf32>, tensor<10x5xf32>) outs(%2 : tensor<8x5xf32>) -> tensor<8x5xf32>
    return %3 : tensor<8x5xf32>
  }
}
)",
        "GraphModule",
        {.rtol = 1e-5},
        []() -> TensorF32 {
            return TensorF32::empty({8, 5});
        },
        TensorF32::rand({5, 10}, -k_sqrt, k_sqrt),
        TensorF32::randn({8, 10})
    );
}

TEST(LinearTest, SingleBiasConst) {
    check<TensorF32, TensorF32>(
        R"(
#map = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1) -> (d1)>
module {
  func.func @SingleBiasNet(%arg0: tensor<8x10xf32>) -> tensor<8x5xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant dense_resource<torch_tensor_5_10_torch.float32> : tensor<5x10xf32>
    %cst_1 = arith.constant dense_resource<torch_tensor_5_torch.float32> : tensor<5xf32>
    %0 = tensor.empty() : tensor<10x5xf32>
    %transposed = linalg.transpose ins(%cst_0 : tensor<5x10xf32>) outs(%0 : tensor<10x5xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<8x5xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<8x5xf32>) -> tensor<8x5xf32>
    %3 = linalg.matmul ins(%arg0, %transposed : tensor<8x10xf32>, tensor<10x5xf32>) outs(%2 : tensor<8x5xf32>) -> tensor<8x5xf32>
    %4 = linalg.generic {indexing_maps = [#map, #map1, #map], iterator_types = ["parallel", "parallel"]} ins(%3, %cst_1 : tensor<8x5xf32>, tensor<5xf32>) outs(%1 : tensor<8x5xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %5 = arith.addf %in, %in_2 : f32
      linalg.yield %5 : f32
    } -> tensor<8x5xf32>
    return %4 : tensor<8x5xf32>
  }
}

{-#
  dialect_resources: {
    builtin: {
      torch_tensor_5_10_torch.float32: "0x040000007516453E25BD143DB009E5BB2A7796BECA5B0E3E803B2C3E3FAA8E3EFA9D8E3EA2CE903E0177D5BBE86CB5BD6AC18E3CFBF6DF3D6375663EDC73953EA57012BEA1A555BE8227273E91C700BEF65C5E3EF1DD4CBD005383BE7FA9C7BD944B853EF9B598BCDDC8973EDAAE893E3F568DBD55EBC13B974517BE5553A2BD7DC0103E4EFC003ED7A5643E195D8C3DFB56443C1B859F3EDEE6463EDDD4503E673F243E333EE83DC71DF0BD8F152A3E8509DA3DED08D0BDF1F5C7BD7205A6BD7992783D1DD5773ED66C52BE",
      torch_tensor_5_torch.float32: "0x0400000051DAABBC3D1FC0BD03EC543E46A1833EB2F082BC"
    }
  }
#-}
)",
        "SingleBiasNet",
        {.rtol = 1e-5},
        []() -> TensorF32 {
            return TensorF32::empty({8, 5});
        },
        TensorF32::randn({8, 10})
    );
}

TEST(LinearTest, SingleBias) {
    const float k_sqrt = sqrtf(1.0f / 10.0f);
    check<TensorF32, TensorF32, TensorF32, TensorF32>(
        R"(
#map = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1) -> (d1)>
module {
  func.func @GraphModule(%arg0: tensor<5x10xf32>, %arg1: tensor<5xf32>, %arg2: tensor<8x10xf32>) -> tensor<8x5xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<10x5xf32>
    %transposed = linalg.transpose ins(%arg0 : tensor<5x10xf32>) outs(%0 : tensor<10x5xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<8x5xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<8x5xf32>) -> tensor<8x5xf32>
    %3 = linalg.matmul ins(%arg2, %transposed : tensor<8x10xf32>, tensor<10x5xf32>) outs(%2 : tensor<8x5xf32>) -> tensor<8x5xf32>
    %4 = linalg.generic {indexing_maps = [#map, #map1, #map], iterator_types = ["parallel", "parallel"]} ins(%3, %arg1 : tensor<8x5xf32>, tensor<5xf32>) outs(%1 : tensor<8x5xf32>) {
    ^bb0(%in: f32, %in_0: f32, %out: f32):
      %5 = arith.addf %in, %in_0 : f32
      linalg.yield %5 : f32
    } -> tensor<8x5xf32>
    return %4 : tensor<8x5xf32>
  }
}
)",
        "GraphModule",
        {.rtol = 1e-5},
        []() -> TensorF32 {
            return TensorF32::empty({8, 5});
        },
        TensorF32::rand({5, 10}, -k_sqrt, k_sqrt),
        TensorF32::rand({5}, -k_sqrt, k_sqrt),
        TensorF32::randn({8, 10})
    );
}

TEST(LinearTest, ChainedNoBiasConst) {
    check<TensorF32, TensorF32>(
        R"(
module {
  func.func @ChainedNoBiasNet(%arg0: tensor<8x10xf32>) -> tensor<8x3xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant dense_resource<torch_tensor_3_16_torch.float32> : tensor<3x16xf32>
    %cst_1 = arith.constant dense_resource<torch_tensor_16_10_torch.float32> : tensor<16x10xf32>
    %0 = tensor.empty() : tensor<10x16xf32>
    %transposed = linalg.transpose ins(%cst_1 : tensor<16x10xf32>) outs(%0 : tensor<10x16xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<8x16xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<8x16xf32>) -> tensor<8x16xf32>
    %3 = linalg.matmul ins(%arg0, %transposed : tensor<8x10xf32>, tensor<10x16xf32>) outs(%2 : tensor<8x16xf32>) -> tensor<8x16xf32>
    %4 = tensor.empty() : tensor<16x3xf32>
    %transposed_2 = linalg.transpose ins(%cst_0 : tensor<3x16xf32>) outs(%4 : tensor<16x3xf32>) permutation = [1, 0] 
    %5 = tensor.empty() : tensor<8x3xf32>
    %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<8x3xf32>) -> tensor<8x3xf32>
    %7 = linalg.matmul ins(%3, %transposed_2 : tensor<8x16xf32>, tensor<16x3xf32>) outs(%6 : tensor<8x3xf32>) -> tensor<8x3xf32>
    return %7 : tensor<8x3xf32>
  }
}

{-#
  dialect_resources: {
    builtin: {
      torch_tensor_3_16_torch.float32: "0x04000000148B68BED07E9C3D506E7CBD6043133E340884BDE43C253E8CA602BEC01D543D982E42BEB0E40BBD18EA323E2EB64DBEE81AB63D000E84BC5416213E045AAC3D48F713BEB0B9AC3C58DE213DF01E94BC981D503E409B1E3C82D535BE3C99393E1C3563BE54E4753ED8F9233D80B1BC3BE8B70CBDEE7B5BBE4CF012BED8F44A3D00E863BED00B4A3D5E3A343E00C0ADB87C75993DF0226E3EFA872BBE845B93BD2455673E68EE743D30C6303D5AA340BE165E353E389CAFBDB24F56BE302D283D",
      torch_tensor_16_10_torch.float32: "0x040000007516453E25BD143DB009E5BB2A7796BECA5B0E3E803B2C3E3FAA8E3EFA9D8E3EA2CE903E0177D5BBE86CB5BD6AC18E3CFBF6DF3D6375663EDC73953EA57012BEA1A555BE8227273E91C700BEF65C5E3EF1DD4CBD005383BE7FA9C7BD944B853EF9B598BCDDC8973EDAAE893E3F568DBD55EBC13B974517BE5553A2BD7DC0103E4EFC003ED7A5643E195D8C3DFB56443C1B859F3EDEE6463EDDD4503E673F243E333EE83DC71DF0BD8F152A3E8509DA3DED08D0BDF1F5C7BD7205A6BD7992783D1DD5773ED66C52BE51DAABBC3D1FC0BD03EC543E46A1833EB2F082BCD2ED7CBE752B643E15E7713E440FDCBC0CB8E8BD597DEFBDE3CF883CA59BB83DF43A793EFA53213B5FD908BD7CED1D3DB7B205BD8EA3123D96E78FBBCEA68D3EF83ED8BDCC63FC3D97D19C3DEFE8923EC293903E1681C5BDFF5D71BE622AB93C0A9CA13E3AC648BE3FF9663E58CB9F3E4F1821BE1016183E7585B6BDF9D9EA3DAB5C5D3E727F91BE27DA893EF08F7C3E8904D63DCC4CC0BDE6216A3E66D5553E9FF603BEB714833EAD04533E3BB4F5BAF3237B3C8BC1973EB8EB733DDAEC963EC5FD1DBD83DB313EE3302C3B3AB1733EF91948BE7D77DD3DA49A303E74C6943ED71696BE2A75CE3D21D50C3B7CBC1EBE3FD99EBE5900063D92479BBD4F9B90BE436788BE1117813A1550EE3C371B893E9B6D773E1D3F5F3E8B47883E28DD5FBE0B09E3BD084448BE4D835CBEF9D930BE2946543CEA27433E0B3955BEAE1E74BE74A7113E0AD023BEBA3A95BDAB70FA3D54C40FBE2E56A2BD8DDAFE3DB17CFEBD773C95BD2B3F313D52FD4DBE04E15EBE464B9BBEF15743BC9946563EF894743EC52620BC71695B3E678FB03D1870E3BD7FB984BE44325C3E3000093C4CAD1BBEABF8653E"
    }
  }
#-}
)",
        "ChainedNoBiasNet",
        {.rtol = 1e-5},
        []() -> TensorF32 {
            return TensorF32::empty({8, 3});
        },
        TensorF32::randn({8, 10})
    );
}

TEST(LinearTest, ChainedNoBias) {
    const float k_sqrt_1 = sqrtf(1.0f / 10.0f);
    const float k_sqrt_2 = sqrtf(1.0f / 16.0f);
    check<TensorF32, TensorF32, TensorF32, TensorF32>(
        R"(
module {
  func.func @GraphModule(%arg0: tensor<16x10xf32>, %arg1: tensor<8x10xf32>, %arg2: tensor<3x16xf32>) -> tensor<8x3xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<10x16xf32>
    %transposed = linalg.transpose ins(%arg0 : tensor<16x10xf32>) outs(%0 : tensor<10x16xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<8x16xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<8x16xf32>) -> tensor<8x16xf32>
    %3 = linalg.matmul ins(%arg1, %transposed : tensor<8x10xf32>, tensor<10x16xf32>) outs(%2 : tensor<8x16xf32>) -> tensor<8x16xf32>
    %4 = tensor.empty() : tensor<16x3xf32>
    %transposed_0 = linalg.transpose ins(%arg2 : tensor<3x16xf32>) outs(%4 : tensor<16x3xf32>) permutation = [1, 0] 
    %5 = tensor.empty() : tensor<8x3xf32>
    %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<8x3xf32>) -> tensor<8x3xf32>
    %7 = linalg.matmul ins(%3, %transposed_0 : tensor<8x16xf32>, tensor<16x3xf32>) outs(%6 : tensor<8x3xf32>) -> tensor<8x3xf32>
    return %7 : tensor<8x3xf32>
  }
}
)",
        "GraphModule",
        {.rtol = 1e-5},
        []() -> TensorF32 {
            return TensorF32::empty({8, 3});
        },
        TensorF32::rand({16, 10}, -k_sqrt_1, k_sqrt_1),
        TensorF32::randn({8, 10}),
        TensorF32::rand({3, 16}, -k_sqrt_2, k_sqrt_2)
    );
}

TEST(LinearTest, ChainedBiasConst) {
    check<TensorF32, TensorF32>(
        R"(
#map = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1) -> (d1)>
module {
  func.func @ChainedBiasNet(%arg0: tensor<8x10xf32>) -> tensor<8x3xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant dense_resource<torch_tensor_3_torch.float32> : tensor<3xf32>
    %cst_1 = arith.constant dense_resource<torch_tensor_3_16_torch.float32> : tensor<3x16xf32>
    %cst_2 = arith.constant dense_resource<torch_tensor_16_10_torch.float32> : tensor<16x10xf32>
    %cst_3 = arith.constant dense_resource<torch_tensor_16_torch.float32> : tensor<16xf32>
    %0 = tensor.empty() : tensor<10x16xf32>
    %transposed = linalg.transpose ins(%cst_2 : tensor<16x10xf32>) outs(%0 : tensor<10x16xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<8x16xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<8x16xf32>) -> tensor<8x16xf32>
    %3 = linalg.matmul ins(%arg0, %transposed : tensor<8x10xf32>, tensor<10x16xf32>) outs(%2 : tensor<8x16xf32>) -> tensor<8x16xf32>
    %4 = linalg.generic {indexing_maps = [#map, #map1, #map], iterator_types = ["parallel", "parallel"]} ins(%3, %cst_3 : tensor<8x16xf32>, tensor<16xf32>) outs(%1 : tensor<8x16xf32>) {
    ^bb0(%in: f32, %in_5: f32, %out: f32):
      %10 = arith.addf %in, %in_5 : f32
      linalg.yield %10 : f32
    } -> tensor<8x16xf32>
    %5 = tensor.empty() : tensor<16x3xf32>
    %transposed_4 = linalg.transpose ins(%cst_1 : tensor<3x16xf32>) outs(%5 : tensor<16x3xf32>) permutation = [1, 0] 
    %6 = tensor.empty() : tensor<8x3xf32>
    %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<8x3xf32>) -> tensor<8x3xf32>
    %8 = linalg.matmul ins(%4, %transposed_4 : tensor<8x16xf32>, tensor<16x3xf32>) outs(%7 : tensor<8x3xf32>) -> tensor<8x3xf32>
    %9 = linalg.generic {indexing_maps = [#map, #map1, #map], iterator_types = ["parallel", "parallel"]} ins(%8, %cst_0 : tensor<8x3xf32>, tensor<3xf32>) outs(%6 : tensor<8x3xf32>) {
    ^bb0(%in: f32, %in_5: f32, %out: f32):
      %10 = arith.addf %in, %in_5 : f32
      linalg.yield %10 : f32
    } -> tensor<8x3xf32>
    return %9 : tensor<8x3xf32>
  }
}

{-#
  dialect_resources: {
    builtin: {
      torch_tensor_3_torch.float32: "0x04000000F8C2FB3DAC0AF13D02463D3E",
      torch_tensor_3_16_torch.float32: "0x0400000048F713BEB0B9AC3C58DE213DF01E94BC981D503E409B1E3C82D535BE3C99393E1C3563BE54E4753ED8F9233D80B1BC3BE8B70CBDEE7B5BBE4CF012BED8F44A3D00E863BED00B4A3D5E3A343E00C0ADB87C75993DF0226E3EFA872BBE845B93BD2455673E68EE743D30C6303D5AA340BE165E353E389CAFBDB24F56BE302D283DBC8339BE782745BD80362BBBF0783B3E6261633E244473BE3832743E00A34D3C00EF55BD8439843DA458763E54095BBE901BA6BC8009E8BB00DE683A140F433E",
      torch_tensor_16_10_torch.float32: "0x040000007516453E25BD143DB009E5BB2A7796BECA5B0E3E803B2C3E3FAA8E3EFA9D8E3EA2CE903E0177D5BBE86CB5BD6AC18E3CFBF6DF3D6375663EDC73953EA57012BEA1A555BE8227273E91C700BEF65C5E3EF1DD4CBD005383BE7FA9C7BD944B853EF9B598BCDDC8973EDAAE893E3F568DBD55EBC13B974517BE5553A2BD7DC0103E4EFC003ED7A5643E195D8C3DFB56443C1B859F3EDEE6463EDDD4503E673F243E333EE83DC71DF0BD8F152A3E8509DA3DED08D0BDF1F5C7BD7205A6BD7992783D1DD5773ED66C52BE51DAABBC3D1FC0BD03EC543E46A1833EB2F082BCD2ED7CBE752B643E15E7713E440FDCBC0CB8E8BD597DEFBDE3CF883CA59BB83DF43A793EFA53213B5FD908BD7CED1D3DB7B205BD8EA3123D96E78FBBCEA68D3EF83ED8BDCC63FC3D97D19C3DEFE8923EC293903E1681C5BDFF5D71BE622AB93C0A9CA13E3AC648BE3FF9663E58CB9F3E4F1821BE1016183E7585B6BDF9D9EA3DAB5C5D3E727F91BE27DA893EF08F7C3E8904D63DCC4CC0BDE6216A3E66D5553E9FF603BEB714833EAD04533E3BB4F5BAF3237B3C8BC1973EB8EB733DDAEC963EC5FD1DBD83DB313EE3302C3B3AB1733EF91948BE7D77DD3DA49A303E74C6943ED71696BE2A75CE3D21D50C3B7CBC1EBE3FD99EBE5900063D92479BBD4F9B90BE436788BE1117813A1550EE3C371B893E9B6D773E1D3F5F3E8B47883E28DD5FBE0B09E3BD084448BE4D835CBEF9D930BE2946543CEA27433E0B3955BEAE1E74BE74A7113E0AD023BEBA3A95BDAB70FA3D54C40FBE2E56A2BD8DDAFE3DB17CFEBD773C95BD2B3F313D52FD4DBE04E15EBE464B9BBEF15743BC9946563EF894743EC52620BC71695B3E678FB03D1870E3BD7FB984BE44325C3E3000093C4CAD1BBEABF8653E",
      torch_tensor_16_torch.float32: "0x04000000C21293BEE5F3C53DBDA69FBD5B463A3E4002A7BDDD02513EE84225BE7127863D7B9F75BEDDF330BD934F623E7D1A82BEC558E63D9509A7BCD1C24B3E6D02DA3D"
    }
  }
#-}
)",
        "ChainedBiasNet",
        {.rtol = 1e-5},
        []() -> TensorF32 {
            return TensorF32::empty({8, 3});
        },
        TensorF32::randn({8, 10})
    );
}

TEST(LinearTest, ChainedBias) {
    const float k_sqrt_1 = sqrtf(1.0f / 10.0f);
    const float k_sqrt_2 = sqrtf(1.0f / 16.0f);
    check<TensorF32, TensorF32, TensorF32, TensorF32, TensorF32, TensorF32>(
        R"(
#map = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1) -> (d1)>
module {
  func.func @GraphModule(%arg0: tensor<16x10xf32>, %arg1: tensor<16xf32>, %arg2: tensor<8x10xf32>, %arg3: tensor<3x16xf32>, %arg4: tensor<3xf32>) -> tensor<8x3xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<10x16xf32>
    %transposed = linalg.transpose ins(%arg0 : tensor<16x10xf32>) outs(%0 : tensor<10x16xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<8x16xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<8x16xf32>) -> tensor<8x16xf32>
    %3 = linalg.matmul ins(%arg2, %transposed : tensor<8x10xf32>, tensor<10x16xf32>) outs(%2 : tensor<8x16xf32>) -> tensor<8x16xf32>
    %4 = linalg.generic {indexing_maps = [#map, #map1, #map], iterator_types = ["parallel", "parallel"]} ins(%3, %arg1 : tensor<8x16xf32>, tensor<16xf32>) outs(%1 : tensor<8x16xf32>) {
    ^bb0(%in: f32, %in_1: f32, %out: f32):
      %10 = arith.addf %in, %in_1 : f32
      linalg.yield %10 : f32
    } -> tensor<8x16xf32>
    %5 = tensor.empty() : tensor<16x3xf32>
    %transposed_0 = linalg.transpose ins(%arg3 : tensor<3x16xf32>) outs(%5 : tensor<16x3xf32>) permutation = [1, 0] 
    %6 = tensor.empty() : tensor<8x3xf32>
    %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<8x3xf32>) -> tensor<8x3xf32>
    %8 = linalg.matmul ins(%4, %transposed_0 : tensor<8x16xf32>, tensor<16x3xf32>) outs(%7 : tensor<8x3xf32>) -> tensor<8x3xf32>
    %9 = linalg.generic {indexing_maps = [#map, #map1, #map], iterator_types = ["parallel", "parallel"]} ins(%8, %arg4 : tensor<8x3xf32>, tensor<3xf32>) outs(%6 : tensor<8x3xf32>) {
    ^bb0(%in: f32, %in_1: f32, %out: f32):
      %10 = arith.addf %in, %in_1 : f32
      linalg.yield %10 : f32
    } -> tensor<8x3xf32>
    return %9 : tensor<8x3xf32>
  }
}
)",
        "GraphModule",
        {.rtol = 1e-5},
        []() -> TensorF32 {
            return TensorF32::empty({8, 3});
        },
        TensorF32::rand({10, 16}, -k_sqrt_1, k_sqrt_1),
        TensorF32::rand({16}, -k_sqrt_1, k_sqrt_1),
        TensorF32::randn({8, 10}),
        TensorF32::rand({3, 16}, -k_sqrt_2, k_sqrt_2),
        TensorF32::rand({3}, -k_sqrt_2, k_sqrt_2)
    );
}

TEST(LinearTest, WideOutputConst) {
    check<TensorF32, TensorF32>(
        R"(
module {
  func.func @WideOutputNet(%arg0: tensor<8x4xf32>) -> tensor<8x32xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant dense_resource<torch_tensor_32_4_torch.float32> : tensor<32x4xf32>
    %0 = tensor.empty() : tensor<4x32xf32>
    %transposed = linalg.transpose ins(%cst_0 : tensor<32x4xf32>) outs(%0 : tensor<4x32xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<8x32xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<8x32xf32>) -> tensor<8x32xf32>
    %3 = linalg.matmul ins(%arg0, %transposed : tensor<8x4xf32>, tensor<4x32xf32>) outs(%2 : tensor<8x32xf32>) -> tensor<8x32xf32>
    return %3 : tensor<8x32xf32>
  }
}

{-#
  dialect_resources: {
    builtin: {
      torch_tensor_32_4_torch.float32: "0x04000000C0CF9B3E402D6B3D001235BC26E8EDBEB016613E6429883EBE92E13E587FE13ED2F5E43E40C228BCEC6D0FBE60B7E13C480F313E8831B63E264EEC3EC08A67BE1CE7A8BEA825843E4C9E4BBE22CBAF3E28F6A1BD4EA4CFBEC4D81DBE1EC2D23E0075F1BC18FEEF3E2AB2D93E2879DFBD804E193C882E6FBE605400BE74DF643EB0F14B3E10C3B43E38EFDD3D60389B3C2239FC3EE63E9D3E8618A53E64D9813EAC9A373E20D43DBEA076863EA05F2C3E4C7724BE34151EBE584003BE7883C43DC4EDC33E0E5BA6BE90DC07BDC4E217BE5E54A83E1220D03EE008CFBC3AF5C7BE5062B43EA83DBF3EF0F82DBD00FB37BE4C553DBEA051D83C08F2113EAA08C53E00157F3BA06058BDA0B4793D306553BD40DB673D8088E3BB88F8DF3E1CF52ABE1C88473EC0F3F73DF248E83EBA98E43E0C241CBE48D1BEBEE062123DF086FF3EDEB99EBEC699B63E30A8FC3EA8B67EBE2878703EB84B10BE98AA393E8400AF3E620DE6BEA2F6D93E02ABC73E2432293EC80618BE1219B93EE00CA93E04A750BED441CF3E18D3A63E003F42BB408BC63C86F2EF3E18D6C03D3AA2EE3E60CE79BDD29B8C3E0021883BDAA7C03EB0319EBEB8152F3E269E8B3EF83BEB3ED84FEDBE1838233E00AD5E3BECFB7ABE6629FBBEF0DF533DC084F5BDAAA4E4BE34ACD7BE001CCC3A20673C3DBCC8D83EF09BC33EEC7DB03E0C7AD73EDEFAB0BEB87C33BE"
    }
  }
#-}
)",
        "WideOutputNet",
        {.rtol = 1e-5},
        []() -> TensorF32 {
            return TensorF32::empty({8, 32});
        },
        TensorF32::randn({8, 4})
    );
}

TEST(LinearTest, WideOutput) {
    const float k_sqrt = sqrtf(1.0f / 4.0f);
    check<TensorF32, TensorF32, TensorF32>(
        R"(
module {
  func.func @GraphModule(%arg0: tensor<32x4xf32>, %arg1: tensor<8x4xf32>) -> tensor<8x32xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<4x32xf32>
    %transposed = linalg.transpose ins(%arg0 : tensor<32x4xf32>) outs(%0 : tensor<4x32xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<8x32xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<8x32xf32>) -> tensor<8x32xf32>
    %3 = linalg.matmul ins(%arg1, %transposed : tensor<8x4xf32>, tensor<4x32xf32>) outs(%2 : tensor<8x32xf32>) -> tensor<8x32xf32>
    return %3 : tensor<8x32xf32>
  }
}
)",
        "GraphModule",
        {.rtol = 1e-5},
        []() -> TensorF32 {
            return TensorF32::empty({8, 32});
        },
        TensorF32::rand({32, 4}, -k_sqrt, k_sqrt),
        TensorF32::randn({8, 4})
    );
}

TEST(LinearTest, BottleneckConst) {
    check<TensorF32, TensorF32>(
        R"(
module {
  func.func @BottleneckNet(%arg0: tensor<8x32xf32>) -> tensor<8x32xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant dense_resource<torch_tensor_32_2_torch.float32> : tensor<32x2xf32>
    %cst_1 = arith.constant dense_resource<torch_tensor_2_32_torch.float32> : tensor<2x32xf32>
    %0 = tensor.empty() : tensor<32x2xf32>
    %transposed = linalg.transpose ins(%cst_1 : tensor<2x32xf32>) outs(%0 : tensor<32x2xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<8x2xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<8x2xf32>) -> tensor<8x2xf32>
    %3 = linalg.matmul ins(%arg0, %transposed : tensor<8x32xf32>, tensor<32x2xf32>) outs(%2 : tensor<8x2xf32>) -> tensor<8x2xf32>
    %4 = tensor.empty() : tensor<2x32xf32>
    %transposed_2 = linalg.transpose ins(%cst_0 : tensor<32x2xf32>) outs(%4 : tensor<2x32xf32>) permutation = [1, 0] 
    %5 = tensor.empty() : tensor<8x32xf32>
    %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<8x32xf32>) -> tensor<8x32xf32>
    %7 = linalg.matmul ins(%3, %transposed_2 : tensor<8x2xf32>, tensor<2x32xf32>) outs(%6 : tensor<8x32xf32>) -> tensor<8x32xf32>
    return %7 : tensor<8x32xf32>
  }
}

{-#
  dialect_resources: {
    builtin: {
      torch_tensor_32_2_torch.float32: "0x04000000C75EB43B800099BD8991B03DA17A95BD80F2A33DE9E320BC0D5F1E3F36C571BE17178D3E22542F3E1140243F67A4213F03D15CBEA8ED06BF7A054F3D58AF343FF778E0BE411E013FCCA7323F111CB4BE9A09AA3EA6104CBE3449833E7F7DF73EE9AB22BF971F1A3FC52F0D3F72476F3E78FF56BE4EE2023FBE12EF3E1E8A93BE8D8D123FF3ECEB3E4C5A89BB4B640C3D1CAB293F195B083E50BD283FBEA3B0BDC7D9C63EED83C03B673A083F61B8DFBE7B9B773E0873C53EF355263F0ACE27BFA2D3663E9F749D3BF878B1BE209931BF6DD1953D9B9B2DBED8AC21BFEC8018BFBE53103B8E38853D1E4A193F09510A3FE398F93E755D183F9649FABE4DD57DBE",
      torch_tensor_2_32_torch.float32: "0x04000000CC59DC3D8A4BA63C3A0980BBBC3928BE64299F3DCB8FC03D1D811F3E65731F3E3BE6213E35A96EBBFBD64ABD049B1F3C74667A3D8BD4003ED217273E94B9A3BD55DDEEBD5CE2BA3DDBFA8FBD0A9CF83D580CE5BC2FD312BEA03A5FBD5207153E64BC2ABC4BB3293E2DEF193EFB041EBDEECE583B8620A9BD467C35BD6AD6A13DD335903DD2A2FF3D6DEE1C3DB883DB3B4559323E0661DE3D107BE93D6DA2B73DE8D3813DA63A86BDF128BE3DE2C5733D0D9768BD18905FBD109E39BDC0F40A3DE58A0A3E3043EBBD242340BC89CC56BDCF0DEE3DB32A133E476512BC40640DBEFF19FF3D4A3A073EBD0876BC061882BDF8E085BDE5F5183CE4654E3DEF520B3E"
    }
  }
#-}
)",
        "BottleneckNet",
        {.rtol = 1e-5},
        []() -> TensorF32 {
            return TensorF32::empty({8, 32});
        },
        TensorF32::randn({8, 32})
    );
}

TEST(LinearTest, Bottleneck) {
    const float k_sqrt_1 = sqrtf(1.0f / 32.0f);
    const float k_sqrt_2 = sqrtf(1.0f / 2.0f);
    check<TensorF32, TensorF32, TensorF32, TensorF32>(
        R"(
module {
  func.func @GraphModule(%arg0: tensor<2x32xf32>, %arg1: tensor<8x32xf32>, %arg2: tensor<32x2xf32>) -> tensor<8x32xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<32x2xf32>
    %transposed = linalg.transpose ins(%arg0 : tensor<2x32xf32>) outs(%0 : tensor<32x2xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<8x2xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<8x2xf32>) -> tensor<8x2xf32>
    %3 = linalg.matmul ins(%arg1, %transposed : tensor<8x32xf32>, tensor<32x2xf32>) outs(%2 : tensor<8x2xf32>) -> tensor<8x2xf32>
    %4 = tensor.empty() : tensor<2x32xf32>
    %transposed_0 = linalg.transpose ins(%arg2 : tensor<32x2xf32>) outs(%4 : tensor<2x32xf32>) permutation = [1, 0] 
    %5 = tensor.empty() : tensor<8x32xf32>
    %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<8x32xf32>) -> tensor<8x32xf32>
    %7 = linalg.matmul ins(%3, %transposed_0 : tensor<8x2xf32>, tensor<2x32xf32>) outs(%6 : tensor<8x32xf32>) -> tensor<8x32xf32>
    return %7 : tensor<8x32xf32>
  }
}
)",
        "GraphModule",
        {.rtol = 1e-5},
        []() -> TensorF32 {
            return TensorF32::empty({8, 32});
        },
        TensorF32::rand({2, 32}, -k_sqrt_1, k_sqrt_1),
        TensorF32::randn({8, 32}),
        TensorF32::rand({32, 2}, -k_sqrt_2, k_sqrt_2)
    );
}

TEST(LinearTest, SingleSampleConst) {
    check<TensorF32, TensorF32>(
        R"(
module {
  func.func @SingleSampleNet(%arg0: tensor<1x10xf32>) -> tensor<1x5xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant dense_resource<torch_tensor_5_10_torch.float32> : tensor<5x10xf32>
    %0 = tensor.empty() : tensor<10x5xf32>
    %transposed = linalg.transpose ins(%cst_0 : tensor<5x10xf32>) outs(%0 : tensor<10x5xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<1x5xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<1x5xf32>) -> tensor<1x5xf32>
    %3 = linalg.matmul ins(%arg0, %transposed : tensor<1x10xf32>, tensor<10x5xf32>) outs(%2 : tensor<1x5xf32>) -> tensor<1x5xf32>
    return %3 : tensor<1x5xf32>
  }
}

{-#
  dialect_resources: {
    builtin: {
      torch_tensor_5_10_torch.float32: "0x040000007516453E25BD143DB009E5BB2A7796BECA5B0E3E803B2C3E3FAA8E3EFA9D8E3EA2CE903E0177D5BBE86CB5BD6AC18E3CFBF6DF3D6375663EDC73953EA57012BEA1A555BE8227273E91C700BEF65C5E3EF1DD4CBD005383BE7FA9C7BD944B853EF9B598BCDDC8973EDAAE893E3F568DBD55EBC13B974517BE5553A2BD7DC0103E4EFC003ED7A5643E195D8C3DFB56443C1B859F3EDEE6463EDDD4503E673F243E333EE83DC71DF0BD8F152A3E8509DA3DED08D0BDF1F5C7BD7205A6BD7992783D1DD5773ED66C52BE"
    }
  }
#-}
)",
        "SingleSampleNet",
        {.rtol = 1e-5},
        []() -> TensorF32 {
            return TensorF32::empty({1, 5});
        },
        TensorF32::randn({1, 10})
    );
}

TEST(LinearTest, SingleSample) {
    const float k_sqrt = sqrtf(1.0f / 10.0f);
    check<TensorF32, TensorF32, TensorF32>(
        R"(
module {
  func.func @GraphModule(%arg0: tensor<5x10xf32>, %arg1: tensor<1x10xf32>) -> tensor<1x5xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<10x5xf32>
    %transposed = linalg.transpose ins(%arg0 : tensor<5x10xf32>) outs(%0 : tensor<10x5xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<1x5xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<1x5xf32>) -> tensor<1x5xf32>
    %3 = linalg.matmul ins(%arg1, %transposed : tensor<1x10xf32>, tensor<10x5xf32>) outs(%2 : tensor<1x5xf32>) -> tensor<1x5xf32>
    return %3 : tensor<1x5xf32>
  }
}
)",
        "GraphModule",
        {.rtol = 1e-5},
        []() -> TensorF32 {
            return TensorF32::empty({1, 5});
        },
        TensorF32::rand({5, 10}, -k_sqrt, k_sqrt),
        TensorF32::randn({1, 10})
    );
}

TEST(LinearTest, DeepStackConst) {
    check<TensorF32, TensorF32>(
        R"(
module {
  func.func @DeepStackNet(%arg0: tensor<8x10xf32>) -> tensor<8x3xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant dense_resource<torch_tensor_3_8_torch.float32> : tensor<3x8xf32>
    %cst_1 = arith.constant dense_resource<torch_tensor_8_16_torch.float32> : tensor<8x16xf32>
    %cst_2 = arith.constant dense_resource<torch_tensor_16_10_torch.float32> : tensor<16x10xf32>
    %0 = tensor.empty() : tensor<10x16xf32>
    %transposed = linalg.transpose ins(%cst_2 : tensor<16x10xf32>) outs(%0 : tensor<10x16xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<8x16xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<8x16xf32>) -> tensor<8x16xf32>
    %3 = linalg.matmul ins(%arg0, %transposed : tensor<8x10xf32>, tensor<10x16xf32>) outs(%2 : tensor<8x16xf32>) -> tensor<8x16xf32>
    %4 = tensor.empty() : tensor<16x8xf32>
    %transposed_3 = linalg.transpose ins(%cst_1 : tensor<8x16xf32>) outs(%4 : tensor<16x8xf32>) permutation = [1, 0] 
    %5 = tensor.empty() : tensor<8x8xf32>
    %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<8x8xf32>) -> tensor<8x8xf32>
    %7 = linalg.matmul ins(%3, %transposed_3 : tensor<8x16xf32>, tensor<16x8xf32>) outs(%6 : tensor<8x8xf32>) -> tensor<8x8xf32>
    %8 = tensor.empty() : tensor<8x3xf32>
    %transposed_4 = linalg.transpose ins(%cst_0 : tensor<3x8xf32>) outs(%8 : tensor<8x3xf32>) permutation = [1, 0] 
    %9 = linalg.fill ins(%cst : f32) outs(%8 : tensor<8x3xf32>) -> tensor<8x3xf32>
    %10 = linalg.matmul ins(%7, %transposed_4 : tensor<8x8xf32>, tensor<8x3xf32>) outs(%9 : tensor<8x3xf32>) -> tensor<8x3xf32>
    return %10 : tensor<8x3xf32>
  }
}

{-#
  dialect_resources: {
    builtin: {
      torch_tensor_3_8_torch.float32: "0x04000000CDC4B0BC580E2ABEA61C9A3D34CFADBDF315ABBDC757FFBA7DDBADBDCC4D563EC6F69DBE7443E53D5E3898BE7D6E81BEF954373C04828FBE363F91BE753C353D4FD2463E3B94043ECDBF8C3E2B0177BEA6B8233D8590233EC03A2EBE042F6BBE",
      torch_tensor_8_16_torch.float32: "0x04000000148B68BED07E9C3D506E7CBD6043133E340884BDE43C253E8CA602BEC01D543D982E42BEB0E40BBD18EA323E2EB64DBEE81AB63D000E84BC5416213E045AAC3D48F713BEB0B9AC3C58DE213DF01E94BC981D503E409B1E3C82D535BE3C99393E1C3563BE54E4753ED8F9233D80B1BC3BE8B70CBDEE7B5BBE4CF012BED8F44A3D00E863BED00B4A3D5E3A343E00C0ADB87C75993DF0226E3EFA872BBE845B93BD2455673E68EE743D30C6303D5AA340BE165E353E389CAFBDB24F56BE302D283DBC8339BE782745BD80362BBBF0783B3E6261633E244473BE3832743E00A34D3C00EF55BD8439843DA458763E54095BBE901BA6BC8009E8BB00DE683A140F433EF8C2FB3DAC0AF13D02463D3E5001513E30F0033EF09E7A3EC05290BDB8A334BD00FBEEBD6C6E8FBDC018A3BCC069333D9CEE99BDFC4143BEA07D6ABC64F0793EEC96A03D5891293D7A9354BEC61E323E5C1173BEC019193DCE0524BE4CB9693EB02954BDFA9D51BE64EFFA3D584263BEA48119BEC0522E3C8828FA3D9E4A213E000DBBBB6053753C40FAFC3DA80789BD2099303D743B0F3EC0253F3C3C9BF83D4020133EC80B343D209F2C3C0469EE3DE03A9F3D2CB8753E36E5123EDE8452BE10E01B3D6EFD193E485D8B3D80C1BFBBC84E22BEDE497FBEE2AF4EBE8A575F3E10336B3DAE83163E00354E3E78D6633DCA887D3E4C23DDBDD88D47BD00C200BD",
      torch_tensor_16_10_torch.float32: "0x040000007516453E25BD143DB009E5BB2A7796BECA5B0E3E803B2C3E3FAA8E3EFA9D8E3EA2CE903E0177D5BBE86CB5BD6AC18E3CFBF6DF3D6375663EDC73953EA57012BEA1A555BE8227273E91C700BEF65C5E3EF1DD4CBD005383BE7FA9C7BD944B853EF9B598BCDDC8973EDAAE893E3F568DBD55EBC13B974517BE5553A2BD7DC0103E4EFC003ED7A5643E195D8C3DFB56443C1B859F3EDEE6463EDDD4503E673F243E333EE83DC71DF0BD8F152A3E8509DA3DED08D0BDF1F5C7BD7205A6BD7992783D1DD5773ED66C52BE51DAABBC3D1FC0BD03EC543E46A1833EB2F082BCD2ED7CBE752B643E15E7713E440FDCBC0CB8E8BD597DEFBDE3CF883CA59BB83DF43A793EFA53213B5FD908BD7CED1D3DB7B205BD8EA3123D96E78FBBCEA68D3EF83ED8BDCC63FC3D97D19C3DEFE8923EC293903E1681C5BDFF5D71BE622AB93C0A9CA13E3AC648BE3FF9663E58CB9F3E4F1821BE1016183E7585B6BDF9D9EA3DAB5C5D3E727F91BE27DA893EF08F7C3E8904D63DCC4CC0BDE6216A3E66D5553E9FF603BEB714833EAD04533E3BB4F5BAF3237B3C8BC1973EB8EB733DDAEC963EC5FD1DBD83DB313EE3302C3B3AB1733EF91948BE7D77DD3DA49A303E74C6943ED71696BE2A75CE3D21D50C3B7CBC1EBE3FD99EBE5900063D92479BBD4F9B90BE436788BE1117813A1550EE3C371B893E9B6D773E1D3F5F3E8B47883E28DD5FBE0B09E3BD084448BE4D835CBEF9D930BE2946543CEA27433E0B3955BEAE1E74BE74A7113E0AD023BEBA3A95BDAB70FA3D54C40FBE2E56A2BD8DDAFE3DB17CFEBD773C95BD2B3F313D52FD4DBE04E15EBE464B9BBEF15743BC9946563EF894743EC52620BC71695B3E678FB03D1870E3BD7FB984BE44325C3E3000093C4CAD1BBEABF8653E"
    }
  }
#-}
)",
        "DeepStackNet",
        {.rtol = 1e-5},
        []() -> TensorF32 {
            return TensorF32::empty({8, 3});
        },
        TensorF32::randn({8, 10})
    );
}

TEST(LinearTest, DeepStack) {
    const float k_sqrt_1 = sqrtf(1.0f / 10.0f);
    const float k_sqrt_2 = sqrtf(1.0f / 16.0f);
    const float k_sqrt_3 = sqrtf(1.0f / 8.0f);
    check<TensorF32, TensorF32, TensorF32, TensorF32, TensorF32>(
        R"(
module {
  func.func @GraphModule(%arg0: tensor<16x10xf32>, %arg1: tensor<8x10xf32>, %arg2: tensor<8x16xf32>, %arg3: tensor<3x8xf32>) -> tensor<8x3xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<10x16xf32>
    %transposed = linalg.transpose ins(%arg0 : tensor<16x10xf32>) outs(%0 : tensor<10x16xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<8x16xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<8x16xf32>) -> tensor<8x16xf32>
    %3 = linalg.matmul ins(%arg1, %transposed : tensor<8x10xf32>, tensor<10x16xf32>) outs(%2 : tensor<8x16xf32>) -> tensor<8x16xf32>
    %4 = tensor.empty() : tensor<16x8xf32>
    %transposed_0 = linalg.transpose ins(%arg2 : tensor<8x16xf32>) outs(%4 : tensor<16x8xf32>) permutation = [1, 0] 
    %5 = tensor.empty() : tensor<8x8xf32>
    %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<8x8xf32>) -> tensor<8x8xf32>
    %7 = linalg.matmul ins(%3, %transposed_0 : tensor<8x16xf32>, tensor<16x8xf32>) outs(%6 : tensor<8x8xf32>) -> tensor<8x8xf32>
    %8 = tensor.empty() : tensor<8x3xf32>
    %transposed_1 = linalg.transpose ins(%arg3 : tensor<3x8xf32>) outs(%8 : tensor<8x3xf32>) permutation = [1, 0] 
    %9 = linalg.fill ins(%cst : f32) outs(%8 : tensor<8x3xf32>) -> tensor<8x3xf32>
    %10 = linalg.matmul ins(%7, %transposed_1 : tensor<8x8xf32>, tensor<8x3xf32>) outs(%9 : tensor<8x3xf32>) -> tensor<8x3xf32>
    return %10 : tensor<8x3xf32>
  }
}
)",
        "GraphModule",
        {.rtol = 1e-5},
        []() -> TensorF32 {
            return TensorF32::empty({8, 3});
        },
        TensorF32::rand({16, 10}, -k_sqrt_1, k_sqrt_1),
        TensorF32::randn({8, 10}),
        TensorF32::rand({8, 16}, -k_sqrt_2, k_sqrt_2),
        TensorF32::rand({3, 8}, -k_sqrt_3, k_sqrt_3)
    );
}

TEST(LinearTest, SquareConst) {
    check<TensorF32, TensorF32>(
        R"(
module {
  func.func @SquareLinearNet(%arg0: tensor<8x16xf32>) -> tensor<8x16xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant dense_resource<torch_tensor_16_16_torch.float32> : tensor<16x16xf32>
    %0 = tensor.empty() : tensor<16x16xf32>
    %transposed = linalg.transpose ins(%cst_0 : tensor<16x16xf32>) outs(%0 : tensor<16x16xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<8x16xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<8x16xf32>) -> tensor<8x16xf32>
    %3 = linalg.matmul ins(%arg0, %transposed : tensor<8x16xf32>, tensor<16x16xf32>) outs(%2 : tensor<8x16xf32>) -> tensor<8x16xf32>
    return %3 : tensor<8x16xf32>
  }
}

{-#
  dialect_resources: {
    builtin: {
      torch_tensor_16_16_torch.float32: "0x04000000C0CF1B3E402DEB3C0012B5BB26E86DBEB016E13D6429083EBE92613E587F613ED2F5643E40C2A8BBEC6D8FBD60B7613C480FB13D8831363E264E6C3EC08AE7BD1CE728BEA825043E4C9ECBBD22CB2F3E28F621BD4EA44FBEC4D89DBD1EC2523E007571BC18FE6F3E2AB2593E28795FBD804E993B882EEFBD605480BD74DFE43DB0F1CB3D10C3343E38EF5D3D60381B3C22397C3EE63E1D3E8618253E64D9013EAC9AB73D20D4BDBDA076063EA05FAC3D4C77A4BD34159EBD584083BD7883443DC4ED433E0E5B26BE90DC87BCC4E297BD5E54283E1220503EE0084FBC3AF547BE5062343EA83D3F3EF0F8ADBC00FBB7BD4C55BDBDA051583C08F2913DAA08453E0015FF3AA060D8BCA0B4F93C3065D3BC40DBE73C808863BB88F85F3E1CF5AABD1C88C73DC0F3773DF248683EBA98643E0C249CBD48D13EBEE062923CF0867F3EDEB91EBEC699363E30A87C3EA8B6FEBD2878F03DB84B90BD98AAB93D84002F3E620D66BEA2F6593E02AB473E2432A93DC80698BD1219393EE00C293E04A7D0BDD4414F3E18D3263E003FC2BA408B463C86F26F3E18D6403D3AA26E3E60CEF9BCD29B0C3E0021083BDAA7403EB0311EBEB815AF3D269E0B3EF83B6B3ED84F6DBE1838A33D00ADDE3AECFBFABD66297BBEF0DFD33CC08475BDAAA464BE34AC57BE001C4C3A2067BC3CBCC8583EF09B433EEC7D303E0C7A573EDEFA30BEB87CB3BDF0521EBEAC542EBE38D00BBE40D1273CC8481A3E449128BE62FE40BEA44CE63D5A8101BED0F36BBD84FDC53DC050E3BDA05680BDC47AC93D9030C9BD90F66BBD38200C3D5AD922BE883330BE9C8A75BEC06E1ABC5E66293EE65B413EC038FDBBD8752D3E44958B3D30CEB3BD24DB51BE9C142E3E009ED83B9825F6BDEECE353E148B68BED07E9C3D506E7CBD6043133E340884BDE43C253E8CA602BEC01D543D982E42BEB0E40BBD18EA323E2EB64DBEE81AB63D000E84BC5416213E045AAC3D48F713BEB0B9AC3C58DE213DF01E94BC981D503E409B1E3C82D535BE3C99393E1C3563BE54E4753ED8F9233D80B1BC3BE8B70CBDEE7B5BBE4CF012BED8F44A3D00E863BED00B4A3D5E3A343E00C0ADB87C75993DF0226E3EFA872BBE845B93BD2455673E68EE743D30C6303D5AA340BE165E353E389CAFBDB24F56BE302D283DBC8339BE782745BD80362BBBF0783B3E6261633E244473BE3832743E00A34D3C00EF55BD8439843DA458763E54095BBE901BA6BC8009E8BB00DE683A140F433EF8C2FB3DAC0AF13D02463D3E5001513E30F0033EF09E7A3EC05290BDB8A334BD00FBEEBD6C6E8FBDC018A3BCC069333D9CEE99BDFC4143BEA07D6ABC64F0793EEC96A03D5891293D7A9354BEC61E323E5C1173BEC019193DCE0524BE4CB9693EB02954BDFA9D51BE64EFFA3D584263BEA48119BEC0522E3C8828FA3D9E4A213E"
    }
  }
#-}
)",
        "SquareLinearNet",
        {.rtol = 1e-5},
        []() -> TensorF32 {
            return TensorF32::empty({8, 16});
        },
        TensorF32::randn({8, 16})
    );
}

TEST(LinearTest, Square) {
    const float k_sqrt = sqrtf(1.0f / 16.0f);
    check<TensorF32, TensorF32, TensorF32>(
        R"(
module {
  func.func @GraphModule(%arg0: tensor<16x16xf32>, %arg1: tensor<8x16xf32>) -> tensor<8x16xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<16x16xf32>
    %transposed = linalg.transpose ins(%arg0 : tensor<16x16xf32>) outs(%0 : tensor<16x16xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<8x16xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<8x16xf32>) -> tensor<8x16xf32>
    %3 = linalg.matmul ins(%arg1, %transposed : tensor<8x16xf32>, tensor<16x16xf32>) outs(%2 : tensor<8x16xf32>) -> tensor<8x16xf32>
    return %3 : tensor<8x16xf32>
  }
}
)",
        "GraphModule",
        {.rtol = 1e-5},
        []() -> TensorF32 {
            return TensorF32::empty({8, 16});
        },
        TensorF32::rand({16, 16}, -k_sqrt, k_sqrt),
        TensorF32::randn({8, 16})
    );
}

TEST(LinearTest, ScalarOutputConst) {
    check<TensorF32, TensorF32>(
        R"(
module {
  func.func @ScalarOutputNet(%arg0: tensor<8x10xf32>) -> tensor<8x1xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant dense_resource<torch_tensor_1_10_torch.float32> : tensor<1x10xf32>
    %0 = tensor.empty() : tensor<10x1xf32>
    %transposed = linalg.transpose ins(%cst_0 : tensor<1x10xf32>) outs(%0 : tensor<10x1xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<8x1xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<8x1xf32>) -> tensor<8x1xf32>
    %3 = linalg.matmul ins(%arg0, %transposed : tensor<8x10xf32>, tensor<10x1xf32>) outs(%2 : tensor<8x1xf32>) -> tensor<8x1xf32>
    return %3 : tensor<8x1xf32>
  }
}

{-#
  dialect_resources: {
    builtin: {
      torch_tensor_1_10_torch.float32: "0x040000007516453E25BD143DB009E5BB2A7796BECA5B0E3E803B2C3E3FAA8E3EFA9D8E3EA2CE903E0177D5BB"
    }
  }
#-}
)",
        "ScalarOutputNet",
        {.rtol = 1e-5},
        []() -> TensorF32 {
            return TensorF32::empty({8, 1});
        },
        TensorF32::randn({8, 10})
    );
}

TEST(LinearTest, ScalarOutput) {
    const float k_sqrt = sqrtf(1.0f / 10.0f);
    check<TensorF32, TensorF32, TensorF32>(
        R"(
module {
  func.func @GraphModule(%arg0: tensor<1x10xf32>, %arg1: tensor<8x10xf32>) -> tensor<8x1xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<10x1xf32>
    %transposed = linalg.transpose ins(%arg0 : tensor<1x10xf32>) outs(%0 : tensor<10x1xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<8x1xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<8x1xf32>) -> tensor<8x1xf32>
    %3 = linalg.matmul ins(%arg1, %transposed : tensor<8x10xf32>, tensor<10x1xf32>) outs(%2 : tensor<8x1xf32>) -> tensor<8x1xf32>
    return %3 : tensor<8x1xf32>
  }
}
)",
        "GraphModule",
        {.rtol = 1e-5},
        []() -> TensorF32 {
            return TensorF32::empty({8, 1});
        },
        TensorF32::rand({1, 10}, -k_sqrt, k_sqrt),
        TensorF32::randn({8, 10})
    );
}
