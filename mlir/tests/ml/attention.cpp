#include <cmath>
#include <gtest/gtest.h>

#include "helpers.h"

TEST(AttentionTest, SelfAttentionConst) {
    check<TensorF32, TensorF32>(
        R"(
#map = affine_map<(d0, d1, d2) -> (d1, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d2)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1)>
#map4 = affine_map<(d0, d1, d2) -> (d0, d1, 0)>
#map5 = affine_map<(d0, d1) -> (d0, d1)>
#map6 = affine_map<(d0, d1) -> (d1)>
module {
  func.func @SelfAttn8h64dCompile(%arg0: tensor<2x8x16xf32>) -> tensor<2x8x16xf32> {
    %c0_i64 = arith.constant 0 : i64
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant 0xFF800000 : f32
    %cst_1 = arith.constant dense_resource<torch_tensor_16_torch.float32> : tensor<16xf32>
    %cst_2 = arith.constant dense_resource<torch_tensor_16_16_torch.float32> : tensor<16x16xf32>
    %cst_3 = arith.constant dense_resource<torch_tensor_48_torch.float32> : tensor<48xf32>
    %cst_4 = arith.constant dense_resource<torch_tensor_48_16_torch.float32> : tensor<48x16xf32>
    %cst_5 = arith.constant 5.000000e-01 : f32
    %0 = tensor.empty() : tensor<8x2x16xf32>
    %transposed = linalg.transpose ins(%arg0 : tensor<2x8x16xf32>) outs(%0 : tensor<8x2x16xf32>) permutation = [1, 0, 2] 
    %1 = tensor.empty() : tensor<16x48xf32>
    %transposed_6 = linalg.transpose ins(%cst_4 : tensor<48x16xf32>) outs(%1 : tensor<16x48xf32>) permutation = [1, 0] 
    %2 = tensor.empty() : tensor<8x16x48xf32>
    %3 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_6 : tensor<16x48xf32>) outs(%2 : tensor<8x16x48xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<8x16x48xf32>
    %4 = tensor.empty() : tensor<8x2x48xf32>
    %5 = linalg.fill ins(%cst : f32) outs(%4 : tensor<8x2x48xf32>) -> tensor<8x2x48xf32>
    %6 = linalg.batch_matmul ins(%transposed, %3 : tensor<8x2x16xf32>, tensor<8x16x48xf32>) outs(%5 : tensor<8x2x48xf32>) -> tensor<8x2x48xf32>
    %7 = linalg.generic {indexing_maps = [#map1, #map2, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%6, %cst_3 : tensor<8x2x48xf32>, tensor<48xf32>) outs(%4 : tensor<8x2x48xf32>) {
    ^bb0(%in: f32, %in_26: f32, %out: f32):
      %33 = arith.addf %in, %in_26 : f32
      linalg.yield %33 : f32
    } -> tensor<8x2x48xf32>
    %expanded = tensor.expand_shape %7 [[0, 1], [2], [3, 4]] output_shape [1, 8, 2, 3, 16] : tensor<8x2x48xf32> into tensor<1x8x2x3x16xf32>
    %8 = tensor.empty() : tensor<3x8x2x1x16xf32>
    %transposed_7 = linalg.transpose ins(%expanded : tensor<1x8x2x3x16xf32>) outs(%8 : tensor<3x8x2x1x16xf32>) permutation = [3, 1, 2, 0, 4] 
    %collapsed = tensor.collapse_shape %transposed_7 [[0], [1], [2, 3], [4]] : tensor<3x8x2x1x16xf32> into tensor<3x8x2x16xf32>
    %extracted_slice = tensor.extract_slice %collapsed[0, 0, 0, 0] [1, 8, 2, 16] [1, 1, 1, 1] : tensor<3x8x2x16xf32> to tensor<1x8x2x16xf32>
    %extracted_slice_8 = tensor.extract_slice %collapsed[1, 0, 0, 0] [1, 8, 2, 16] [1, 1, 1, 1] : tensor<3x8x2x16xf32> to tensor<1x8x2x16xf32>
    %extracted_slice_9 = tensor.extract_slice %collapsed[2, 0, 0, 0] [1, 8, 2, 16] [1, 1, 1, 1] : tensor<3x8x2x16xf32> to tensor<1x8x2x16xf32>
    %collapsed_10 = tensor.collapse_shape %extracted_slice [[0, 1], [2, 3]] : tensor<1x8x2x16xf32> into tensor<8x32xf32>
    %expanded_11 = tensor.expand_shape %collapsed_10 [[0], [1, 2]] output_shape [8, 8, 4] : tensor<8x32xf32> into tensor<8x8x4xf32>
    %9 = tensor.empty() : tensor<8x8x4xf32>
    %transposed_12 = linalg.transpose ins(%expanded_11 : tensor<8x8x4xf32>) outs(%9 : tensor<8x8x4xf32>) permutation = [1, 0, 2] 
    %collapsed_13 = tensor.collapse_shape %extracted_slice_8 [[0, 1], [2, 3]] : tensor<1x8x2x16xf32> into tensor<8x32xf32>
    %expanded_14 = tensor.expand_shape %collapsed_13 [[0], [1, 2]] output_shape [8, 8, 4] : tensor<8x32xf32> into tensor<8x8x4xf32>
    %collapsed_15 = tensor.collapse_shape %extracted_slice_9 [[0, 1], [2, 3]] : tensor<1x8x2x16xf32> into tensor<8x32xf32>
    %expanded_16 = tensor.expand_shape %collapsed_15 [[0], [1, 2]] output_shape [8, 8, 4] : tensor<8x32xf32> into tensor<8x8x4xf32>
    %transposed_17 = linalg.transpose ins(%expanded_16 : tensor<8x8x4xf32>) outs(%9 : tensor<8x8x4xf32>) permutation = [1, 0, 2] 
    %10 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_12 : tensor<8x8x4xf32>) outs(%9 : tensor<8x8x4xf32>) {
    ^bb0(%in: f32, %out: f32):
      %33 = arith.mulf %in, %cst_5 : f32
      linalg.yield %33 : f32
    } -> tensor<8x8x4xf32>
    %11 = tensor.empty() : tensor<8x4x8xf32>
    %transposed_18 = linalg.transpose ins(%expanded_14 : tensor<8x8x4xf32>) outs(%11 : tensor<8x4x8xf32>) permutation = [1, 2, 0] 
    %12 = tensor.empty() : tensor<8x8x8xf32>
    %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<8x8x8xf32>) -> tensor<8x8x8xf32>
    %14 = linalg.batch_matmul ins(%10, %transposed_18 : tensor<8x8x4xf32>, tensor<8x4x8xf32>) outs(%13 : tensor<8x8x8xf32>) -> tensor<8x8x8xf32>
    %15 = tensor.empty() : tensor<8x8xi64>
    %16 = linalg.fill ins(%c0_i64 : i64) outs(%15 : tensor<8x8xi64>) -> tensor<8x8xi64>
    %17 = tensor.empty() : tensor<8x8xf32>
    %18 = linalg.fill ins(%cst_0 : f32) outs(%17 : tensor<8x8xf32>) -> tensor<8x8xf32>
    %19:2 = linalg.generic {indexing_maps = [#map1, #map3, #map3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%14 : tensor<8x8x8xf32>) outs(%18, %16 : tensor<8x8xf32>, tensor<8x8xi64>) {
    ^bb0(%in: f32, %out: f32, %out_26: i64):
      %33 = linalg.index 2 : index
      %34 = arith.index_cast %33 : index to i64
      %35 = arith.maximumf %in, %out : f32
      %36 = arith.cmpf ogt, %in, %out : f32
      %37 = arith.select %36, %34, %out_26 : i64
      linalg.yield %35, %37 : f32, i64
    } -> (tensor<8x8xf32>, tensor<8x8xi64>)
    %expanded_19 = tensor.expand_shape %19#0 [[0], [1, 2]] output_shape [8, 8, 1] : tensor<8x8xf32> into tensor<8x8x1xf32>
    %20 = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%14, %expanded_19 : tensor<8x8x8xf32>, tensor<8x8x1xf32>) outs(%12 : tensor<8x8x8xf32>) {
    ^bb0(%in: f32, %in_26: f32, %out: f32):
      %33 = arith.subf %in, %in_26 : f32
      linalg.yield %33 : f32
    } -> tensor<8x8x8xf32>
    %21 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%20 : tensor<8x8x8xf32>) outs(%12 : tensor<8x8x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %33 = math.exp %in : f32
      linalg.yield %33 : f32
    } -> tensor<8x8x8xf32>
    %22 = tensor.empty() : tensor<8x8x1xf32>
    %23 = linalg.fill ins(%cst : f32) outs(%22 : tensor<8x8x1xf32>) -> tensor<8x8x1xf32>
    %24 = linalg.generic {indexing_maps = [#map1, #map4], iterator_types = ["parallel", "parallel", "reduction"]} ins(%21 : tensor<8x8x8xf32>) outs(%23 : tensor<8x8x1xf32>) {
    ^bb0(%in: f32, %out: f32):
      %33 = arith.addf %in, %out : f32
      linalg.yield %33 : f32
    } -> tensor<8x8x1xf32>
    %25 = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%21, %24 : tensor<8x8x8xf32>, tensor<8x8x1xf32>) outs(%12 : tensor<8x8x8xf32>) {
    ^bb0(%in: f32, %in_26: f32, %out: f32):
      %33 = arith.divf %in, %in_26 : f32
      linalg.yield %33 : f32
    } -> tensor<8x8x8xf32>
    %26 = linalg.fill ins(%cst : f32) outs(%9 : tensor<8x8x4xf32>) -> tensor<8x8x4xf32>
    %27 = linalg.batch_matmul ins(%25, %transposed_17 : tensor<8x8x8xf32>, tensor<8x8x4xf32>) outs(%26 : tensor<8x8x4xf32>) -> tensor<8x8x4xf32>
    %transposed_20 = linalg.transpose ins(%27 : tensor<8x8x4xf32>) outs(%9 : tensor<8x8x4xf32>) permutation = [1, 0, 2] 
    %collapsed_21 = tensor.collapse_shape %transposed_20 [[0, 1, 2]] : tensor<8x8x4xf32> into tensor<256xf32>
    %expanded_22 = tensor.expand_shape %collapsed_21 [[0, 1]] output_shape [16, 16] : tensor<256xf32> into tensor<16x16xf32>
    %28 = tensor.empty() : tensor<16x16xf32>
    %transposed_23 = linalg.transpose ins(%cst_2 : tensor<16x16xf32>) outs(%28 : tensor<16x16xf32>) permutation = [1, 0] 
    %29 = linalg.fill ins(%cst : f32) outs(%28 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %30 = linalg.matmul ins(%expanded_22, %transposed_23 : tensor<16x16xf32>, tensor<16x16xf32>) outs(%29 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %31 = linalg.generic {indexing_maps = [#map5, #map6, #map5], iterator_types = ["parallel", "parallel"]} ins(%30, %cst_1 : tensor<16x16xf32>, tensor<16xf32>) outs(%28 : tensor<16x16xf32>) {
    ^bb0(%in: f32, %in_26: f32, %out: f32):
      %33 = arith.addf %in, %in_26 : f32
      linalg.yield %33 : f32
    } -> tensor<16x16xf32>
    %expanded_24 = tensor.expand_shape %31 [[0, 1], [2]] output_shape [8, 2, 16] : tensor<16x16xf32> into tensor<8x2x16xf32>
    %32 = tensor.empty() : tensor<2x8x16xf32>
    %transposed_25 = linalg.transpose ins(%expanded_24 : tensor<8x2x16xf32>) outs(%32 : tensor<2x8x16xf32>) permutation = [1, 0, 2] 
    return %transposed_25 : tensor<2x8x16xf32>
  }
}

{-#
  dialect_resources: {
    builtin: {
      torch_tensor_16_torch.float32: "0x0400000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
      torch_tensor_16_16_torch.float32: "0x04000000C0CF1B3E402DEB3C0012B5BB26E86DBEB016E13D6429083EBE92613E587F613ED2F5643E40C2A8BBEC6D8FBD60B7613C480FB13D8831363E264E6C3EC08AE7BD1CE728BEA825043E4C9ECBBD22CB2F3E28F621BD4EA44FBEC4D89DBD1EC2523E007571BC18FE6F3E2AB2593E28795FBD804E993B882EEFBD605480BD74DFE43DB0F1CB3D10C3343E38EF5D3D60381B3C22397C3EE63E1D3E8618253E64D9013EAC9AB73D20D4BDBDA076063EA05FAC3D4C77A4BD34159EBD584083BD7883443DC4ED433E0E5B26BE90DC87BCC4E297BD5E54283E1220503EE0084FBC3AF547BE5062343EA83D3F3EF0F8ADBC00FBB7BD4C55BDBDA051583C08F2913DAA08453E0015FF3AA060D8BCA0B4F93C3065D3BC40DBE73C808863BB88F85F3E1CF5AABD1C88C73DC0F3773DF248683EBA98643E0C249CBD48D13EBEE062923CF0867F3EDEB91EBEC699363E30A87C3EA8B6FEBD2878F03DB84B90BD98AAB93D84002F3E620D66BEA2F6593E02AB473E2432A93DC80698BD1219393EE00C293E04A7D0BDD4414F3E18D3263E003FC2BA408B463C86F26F3E18D6403D3AA26E3E60CEF9BCD29B0C3E0021083BDAA7403EB0311EBEB815AF3D269E0B3EF83B6B3ED84F6DBE1838A33D00ADDE3AECFBFABD66297BBEF0DFD33CC08475BDAAA464BE34AC57BE001C4C3A2067BC3CBCC8583EF09B433EEC7D303E0C7A573EDEFA30BEB87CB3BDF0521EBEAC542EBE38D00BBE40D1273CC8481A3E449128BE62FE40BEA44CE63D5A8101BED0F36BBD84FDC53DC050E3BDA05680BDC47AC93D9030C9BD90F66BBD38200C3D5AD922BE883330BE9C8A75BEC06E1ABC5E66293EE65B413EC038FDBBD8752D3E44958B3D30CEB3BD24DB51BE9C142E3E009ED83B9825F6BDEECE353E148B68BED07E9C3D506E7CBD6043133E340884BDE43C253E8CA602BEC01D543D982E42BEB0E40BBD18EA323E2EB64DBEE81AB63D000E84BC5416213E045AAC3D48F713BEB0B9AC3C58DE213DF01E94BC981D503E409B1E3C82D535BE3C99393E1C3563BE54E4753ED8F9233D80B1BC3BE8B70CBDEE7B5BBE4CF012BED8F44A3D00E863BED00B4A3D5E3A343E00C0ADB87C75993DF0226E3EFA872BBE845B93BD2455673E68EE743D30C6303D5AA340BE165E353E389CAFBDB24F56BE302D283DBC8339BE782745BD80362BBBF0783B3E6261633E244473BE3832743E00A34D3C00EF55BD8439843DA458763E54095BBE901BA6BC8009E8BB00DE683A140F433EF8C2FB3DAC0AF13D02463D3E5001513E30F0033EF09E7A3EC05290BDB8A334BD00FBEEBD6C6E8FBDC018A3BCC069333D9CEE99BDFC4143BEA07D6ABC64F0793EEC96A03D5891293D7A9354BEC61E323E5C1173BEC019193DCE0524BE4CB9693EB02954BDFA9D51BE64EFFA3D584263BEA48119BEC0522E3C8828FA3D9E4A213E",
      torch_tensor_48_torch.float32: "0x04000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
      torch_tensor_48_16_torch.float32: "0x040000004CE83E3D32993C3E92AFAA3D1EDAEABB1CC946BEE9549CBE8F237DBEBAC4883E9907903D7B57383E0F8D7C3E86858B3DE8419B3E336B07BE216774BD0BB21DBD141699BCD94513BEFF76853DFA8596BD242A94BD2922DDBA9E9096BDB697393E02CD88BE4B8CC63D99D383BE9E2E60BE26C51E3C1C9078BE36937BBE83F41C3D3B2F2C3E35A2E53DEAC8733E88E955BE6CC90D3DABA60D3E1DE316BECFAC4BBEC51C5A3E96A649BE0C2F3E3EE71B5FBE8F95E93D8F6E943EDEF7583C0DEE303DE8FE813E0F9703BEFD4012BD9C60293EA29A3F3E542B5F3DB9B59A3C92950EBE980D543CEF91213D4FF4F9BD694343BEB69C99BE612B1EBE870398BEA00004BE06DAC4BD2B24D73C757499BE77D19B3D5B58743DC36C70BE86ABF8BD2FAECC3DC8694BBE6A5B43BEA648353D8925113C2F77123E962E083E2A83CA3D3AE4C6BD63C055BE4E9F173EC59475BE89301EBE51F7FB3D13DFBCBD0E3FF03D9B7A073EA13F92BE0B325D3D75E698BEDD0753BE8129E8BCE2D396BE29FF79BD8D1704BE742F1D3DB08B873EBA7D0B3E93E38C3E645A273E283191BEDCD95BBEB27D523E5B343ABE718786BE63D2C43CD57E37BEDB63ADBDCD083FBE0A1E09BEA5C0683DFA4C8E3ECB406ABD4772173E45C0693C1ED98F3E87EAA2BDB37BF63D6097D23D65FB6BBE5B8B653E4412C33DF43D563EA8B714BDF4AD2FBE9B9CDEBC1B3ABD3D873345BCE5A8653EE45597BE6213BCBD1994D93D5F890FBED3167D3E0E0B30BE7E10203EAC1A363E343F8A3EF8A51F3D0A548A3E659B8BBD60661B3E9191CD3D9BFF703C6FC689BE499159BE7F480A3E785193BEA3EE98BE037B123E47BF243E7138DABCDEAEE8BD06F81EBE26D25ABCF0C4793E5E8CF4BCED421BBE825E773DEF79853EFAF26C3E28366EBEB97B4EBEBD4E2BBE241507BE5DE40ABE0F49623CDD3E573E98B0963E64A6253E4DF67BBD0583F1BD987125BD4DF6F9BD01C8D6BC1D43883E12E104BE649A07BE14A841BE711599BEEC0449BE4EE1A63D847C7F3ECCF87CBDB0209A3CEB560CBE9DDE06BEA7E1663E8E4AD53D82D3453C4EAC5A3E316971BE369F503EF2B08A3EE7797D3E3D5508BE7AEFABBD24256F3E8AB6503E29178B3E95ABF83D7455A63DBE22F73D42A31CBE42F82ABED2A7C73DBF0898BE6CB0123EE14BDF3D288FB2BD2B94C53D1D98843B4B5B03BE9B5E063E991439BE4E44E7BD3802BC3DC2EE853E30685BBE0C2E813DFABE82BD635E65BEF6998A3E5C3616BEAC1340BDFFE6113EB71720BEC69C0EBE9A8743BEEF7A893E051495BE315785BD09A78C3E6B87A0BD9D13C0BD143283BEE772EB3DE3B85ABD4DBA8D3E689C1A3EDC9359BE08647C3CF8DBC9BD65588EBE5E866EBEF7D194BE943F6CBEB466263E26F034BE47DDDB3D1ED7FABD0362623D96823CBD9D7972BEC73054BE5F118D3E1C50CABD4CEB7E3E8A163D3E1115393EF835313D4B168DBE8D728B3E4A11953CB701793DFC517FBEFD9A5D3E948562BEEA7783BD7528993E6B52EC3BF0452D3E9A512FBE223C3A3E1C8735BC1E65D73D83C9FC3DE2E3C8BCEB88213EEA3BA7BDFE1A0F3D4F7486BD46A16E3E39CE883EFCC5513E538F78BE7E63B1BD0421523D77A29CBEA08D9F3DC11DA33C1BE00C3D8956143EEEBFBB3DF8D80D3E8F766C3E3378AB3DBA0C83BE29C3BBBD19348D3D21DBB23DFD53573E402E683E7A95F0BDB9058DBE2E30363EA245943ED1669DBDA5F759BEC3BB30BD1E664F3ED7665ABE1DC39C3EF97A723ED56C96BD650155BEC48BCB3CA011883E6A73863EDABAC23DAF74EDBC63A570BEB52A92BEC20C033EEDB6BC3D5153CBBD4598433E35AF43BDFB85D4BDB78B223EC9DE4E3EDC0FFB3CA17B233E1DDA203E0099983E6EB0743EDD49863E83FC4FBED48355BD0A3690BDE08A70BD9A1C633EFB37373E64B137BE038A5BBC8546B13D2B18963E689078BECA743DBEB8FD83BD4D4308BD35C7E83DD401153EE15115BEBC9143BBD3EF1C3E7F3EBC3D05AD033E497B3E3EFF1C4D3E7E2BA13DD3D795BE39FC8CBE89F40CBED9DFD0BD05E21FBE0F16FBBC65863ABE6A51383ED641A2BD3E8A26BE52D9323E72541B3ECB9918BE9FBE413ED2393FBC94D962BE082E5BBE2C95F4BD838521BE1899C8BC609E16BEC4CC1FBE4A0FD7BD987E073ECE91AD3DF975823EDF3CB83D72302EBE74CC0D3E1E4CACBDB2D709BD7FB58EBECF0D8CBEAE8E693E7485393EC577C9BDD8937DBE97FB883E52508CBE1C3F4F3D44889A3E5466943E3F90B0BD03F4A93D411B31BE48BD143E9FB1533D47378BBED9496F3E7CD7883EA3B9C5BC282A243EAA049CBE52564CBE4074D1BDAE7591BC11B7833ED26AA93C59F3943ECDF15B3E01C9763ECAFB24BD047E5F3EBF45003D79461B3C1C3B36BE0130C53D250F393E007F40BEE05BA9BD5F9F2E3E509F2DBEEE85783ED33545BB0B1428BEC8C056BEF3721FBE989D63BE42C9D7BDC12D11BE16E3F73CE4289DBD02E171BEFEF186BE31CD8CBEC8F8E93D31C0143D9799413EEB7B0DBD6E6A93BDFB26113E9679ACBB8CA11DBD6681EE3DCFD3D03CB2528CBEF5019CBEB9D3533D24C290BD6BF2E83DB55FE53D1ABD843EB312813EAC619A3E794B0ABDBB260CBEA13BC03C86DA153E9285A33D2B92833D49558C3E2F6AC9BD7D5F503ED38743BEBCC8763E873576BE62539ABE78AC8DBE3456643EAECA1C3EB27F0C3CD9117D3E13E4793E068C2F3E10B9F9BDC9EF4CBB37648ABD0BEE01BEFD15C6BDAF1919BE5D32D3BC41FC953EA7EB183ED2E033BEEEB4663E0DEE613E0D1D81BD7A1E8E3E6E6A95BE7C829A3E9D5155BE3AF9403E82B2913ED91A263EABC1083E01132B3E86CC2C3EF5E98FBE9B9A2BBE92728F3E619A1FBEFC25533EFF5A8C3E597B91BE7A057FBE682E46BE1FF29A3CD3741BBE4DBF95BE5EF6E53DD64218BE10A772388949B63B5A62713C5CFC7CBCFE4D97BE8877B9BD91D5873E30C8403E6FB5993E908077BEE9D170BEE0A864BE8BBD84BC527182BD20091F3ED0B7373EEFBA6ABEEDA467BDFCB094BEBD4564BE8F052C3E3EEB4C3EFB413FBE7A2BEE3CC7FBA53D0DA896BE8EE5153DA7DC8B3C4680903D1B779ABED43A2E3E934D373E194784BEB10BC23DB4007FBE66AB5A3EE45C44BC646D3C3E65EB1D3E9B42913EA2E38BBE215E093E4FE474BEA4B9513DEFD82DBD822DDF3D10FA65BE2EE47FBEACE3B1BD74A6453E4408C03D56A077BCE39F743EF602BABDB931553E54DB993E1321D0BCCFF44BBE9DDE3EBE011E0A3D37E68D3EA7244D3E13318F3D6AA5C03C78608BBE9E9B40BE7F6D3DBEF5F5603E890A2E3CFDF1243E898807BE325EE73B81D45A3E454B1C3DE1C125BE294A6D3D5B4F1C3E0E70E0BDD7CE973EB4BE69BEB1B18CBEB4F95ABEAAD0233E8689B9BDBE1AD4BDB008A9BB81FE923E432857BE32448CBEB3F1B33D6551B73D564393BEEB4DF93D076A8A3E459548BC9B2468BC58CF2B3CAEAA46BD199FB4BD890B853EBD3F00BC22BA133CB95037BE1F2C62BC5EA0B5BD60CB113DA8FC04BD761D95BDF4F16EBEEB03B2BD5DDDC1BDE4E7F7BD0A8D83BEEDF6A0BD9F2004BD4A2576BE0887E1BD9E845F3EEA31553ECB131C3E12AEFE3DF12E403EBEF7423EB5005A3E75A5763E16AC893E6DB6D5BCEA20943EFE725CBE7581523EEE86393E1D242D3EB499203EBB0CB93D2DD6753EA40C463E96AE45BE309944BE1A8E983E11781F3E70464EBE61F340BECFEF583E62D4A23D419096BBD0CF0CBEA6D21B3E5C00383E61B480BEF0DE983E795311BEAA0404BE9F19683E4583B43DE29EDCBD4474973EA88104BE4BAEA53D7E9EE13D47EB493E00618ABDA7B13B3D8A4B71BDB86E643EE26FAEBD3A850C3EB026193D3AE7A53D3FF01ABDDC47F6BD398B03BEBEFA1E3ED8FB253E82EBFF3C90AA293EF1AF9B3EFB34433E0E5D4B3E21AACCBCCA5E083EB0C5B7BD6BA083BEE82E34BE87A51CBE85D15F3E006E66BED6EC313DA7A4153E73E00B3E49A8EEBD0391E83D9047843E79899DBCBF10ABBCECE20EBE3BC745BE2E12163DA2979C3EFFC41BBE358F0CBE3FDD71BECEE199BDD9D588BE578D3C3E8BE3583EA9BA433E2C8E87BEFCAF353C4479803EBD00643C24A976BE69969D3C6148B1BD7781893C2EBE9B3E094E663E3DEC943E8478173E4BE99ABE8467E53D60B87FBE74A097BD7D8F313DC68182BE1A8135BEA06091BE9D0738BD7E0B753E13CE78BEC40767BE06539A3E534E10BEA35884BDE70D77BDC24C2C3ED38FB03B33517B3E7FCE483E8D35683EC82E97BD6DBFCABD5CE90F3D9F2278BE91B1703EC743CFBC"
    }
  }
#-}
)",
        "SelfAttn8h64dCompile",
        {},
        []() -> TensorF32 {
            return TensorF32::empty({2, 8, 16});
        },
        TensorF32::randn({2, 8, 16})
    );
}

TEST(AttentionTest, SelfAttention) {
    const float a = sqrtf(6.0f / (64.0f + 192.0f));
    const float b = sqrtf(1.0f / 64.0f);
    check<TensorF32, TensorF32, TensorF32, TensorF32, TensorF32, TensorF32>(
        R"(
#map = affine_map<(d0, d1, d2) -> (d1, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d2)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1)>
#map4 = affine_map<(d0, d1, d2) -> (d0, d1, 0)>
#map5 = affine_map<(d0, d1) -> (d0, d1)>
#map6 = affine_map<(d0, d1) -> (d1)>
module {
  func.func @GraphModule(%arg0: tensor<2x16x64xf32>, %arg1: tensor<192xf32>, %arg2: tensor<192x64xf32>, %arg3: tensor<64x64xf32>, %arg4: tensor<64xf32>) -> tensor<2x16x64xf32> {
    %c0_i64 = arith.constant 0 : i64
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant 0xFF800000 : f32
    %cst_1 = arith.constant 0.35355339059327379 : f64
    %0 = tensor.empty() : tensor<16x2x64xf32>
    %transposed = linalg.transpose ins(%arg0 : tensor<2x16x64xf32>) outs(%0 : tensor<16x2x64xf32>) permutation = [1, 0, 2] 
    %1 = tensor.empty() : tensor<64x192xf32>
    %transposed_2 = linalg.transpose ins(%arg2 : tensor<192x64xf32>) outs(%1 : tensor<64x192xf32>) permutation = [1, 0] 
    %2 = tensor.empty() : tensor<16x64x192xf32>
    %3 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_2 : tensor<64x192xf32>) outs(%2 : tensor<16x64x192xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<16x64x192xf32>
    %4 = tensor.empty() : tensor<16x2x192xf32>
    %5 = linalg.fill ins(%cst : f32) outs(%4 : tensor<16x2x192xf32>) -> tensor<16x2x192xf32>
    %6 = linalg.batch_matmul ins(%transposed, %3 : tensor<16x2x64xf32>, tensor<16x64x192xf32>) outs(%5 : tensor<16x2x192xf32>) -> tensor<16x2x192xf32>
    %7 = linalg.generic {indexing_maps = [#map1, #map2, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%6, %arg1 : tensor<16x2x192xf32>, tensor<192xf32>) outs(%4 : tensor<16x2x192xf32>) {
    ^bb0(%in: f32, %in_22: f32, %out: f32):
      %34 = arith.addf %in, %in_22 : f32
      linalg.yield %34 : f32
    } -> tensor<16x2x192xf32>
    %expanded = tensor.expand_shape %7 [[0, 1], [2], [3, 4]] output_shape [1, 16, 2, 3, 64] : tensor<16x2x192xf32> into tensor<1x16x2x3x64xf32>
    %8 = tensor.empty() : tensor<3x16x2x1x64xf32>
    %transposed_3 = linalg.transpose ins(%expanded : tensor<1x16x2x3x64xf32>) outs(%8 : tensor<3x16x2x1x64xf32>) permutation = [3, 1, 2, 0, 4] 
    %collapsed = tensor.collapse_shape %transposed_3 [[0], [1], [2, 3], [4]] : tensor<3x16x2x1x64xf32> into tensor<3x16x2x64xf32>
    %extracted_slice = tensor.extract_slice %collapsed[0, 0, 0, 0] [1, 16, 2, 64] [1, 1, 1, 1] : tensor<3x16x2x64xf32> to tensor<1x16x2x64xf32>
    %extracted_slice_4 = tensor.extract_slice %collapsed[1, 0, 0, 0] [1, 16, 2, 64] [1, 1, 1, 1] : tensor<3x16x2x64xf32> to tensor<1x16x2x64xf32>
    %extracted_slice_5 = tensor.extract_slice %collapsed[2, 0, 0, 0] [1, 16, 2, 64] [1, 1, 1, 1] : tensor<3x16x2x64xf32> to tensor<1x16x2x64xf32>
    %collapsed_6 = tensor.collapse_shape %extracted_slice [[0, 1], [2, 3]] : tensor<1x16x2x64xf32> into tensor<16x128xf32>
    %expanded_7 = tensor.expand_shape %collapsed_6 [[0], [1, 2]] output_shape [16, 16, 8] : tensor<16x128xf32> into tensor<16x16x8xf32>
    %9 = tensor.empty() : tensor<16x16x8xf32>
    %transposed_8 = linalg.transpose ins(%expanded_7 : tensor<16x16x8xf32>) outs(%9 : tensor<16x16x8xf32>) permutation = [1, 0, 2] 
    %collapsed_9 = tensor.collapse_shape %extracted_slice_4 [[0, 1], [2, 3]] : tensor<1x16x2x64xf32> into tensor<16x128xf32>
    %expanded_10 = tensor.expand_shape %collapsed_9 [[0], [1, 2]] output_shape [16, 16, 8] : tensor<16x128xf32> into tensor<16x16x8xf32>
    %collapsed_11 = tensor.collapse_shape %extracted_slice_5 [[0, 1], [2, 3]] : tensor<1x16x2x64xf32> into tensor<16x128xf32>
    %expanded_12 = tensor.expand_shape %collapsed_11 [[0], [1, 2]] output_shape [16, 16, 8] : tensor<16x128xf32> into tensor<16x16x8xf32>
    %transposed_13 = linalg.transpose ins(%expanded_12 : tensor<16x16x8xf32>) outs(%9 : tensor<16x16x8xf32>) permutation = [1, 0, 2] 
    %10 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_8 : tensor<16x16x8xf32>) outs(%9 : tensor<16x16x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %34 = arith.truncf %cst_1 : f64 to f32
      %35 = arith.mulf %in, %34 : f32
      linalg.yield %35 : f32
    } -> tensor<16x16x8xf32>
    %11 = tensor.empty() : tensor<16x8x16xf32>
    %transposed_14 = linalg.transpose ins(%expanded_10 : tensor<16x16x8xf32>) outs(%11 : tensor<16x8x16xf32>) permutation = [1, 2, 0] 
    %12 = tensor.empty() : tensor<16x16x16xf32>
    %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<16x16x16xf32>) -> tensor<16x16x16xf32>
    %14 = linalg.batch_matmul ins(%10, %transposed_14 : tensor<16x16x8xf32>, tensor<16x8x16xf32>) outs(%13 : tensor<16x16x16xf32>) -> tensor<16x16x16xf32>
    %15 = tensor.empty() : tensor<16x16xi64>
    %16 = linalg.fill ins(%c0_i64 : i64) outs(%15 : tensor<16x16xi64>) -> tensor<16x16xi64>
    %17 = tensor.empty() : tensor<16x16xf32>
    %18 = linalg.fill ins(%cst_0 : f32) outs(%17 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %19:2 = linalg.generic {indexing_maps = [#map1, #map3, #map3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%14 : tensor<16x16x16xf32>) outs(%18, %16 : tensor<16x16xf32>, tensor<16x16xi64>) {
    ^bb0(%in: f32, %out: f32, %out_22: i64):
      %34 = linalg.index 2 : index
      %35 = arith.index_cast %34 : index to i64
      %36 = arith.maximumf %in, %out : f32
      %37 = arith.cmpf ogt, %in, %out : f32
      %38 = arith.select %37, %35, %out_22 : i64
      linalg.yield %36, %38 : f32, i64
    } -> (tensor<16x16xf32>, tensor<16x16xi64>)
    %expanded_15 = tensor.expand_shape %19#0 [[0], [1, 2]] output_shape [16, 16, 1] : tensor<16x16xf32> into tensor<16x16x1xf32>
    %20 = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%14, %expanded_15 : tensor<16x16x16xf32>, tensor<16x16x1xf32>) outs(%12 : tensor<16x16x16xf32>) {
    ^bb0(%in: f32, %in_22: f32, %out: f32):
      %34 = arith.subf %in, %in_22 : f32
      linalg.yield %34 : f32
    } -> tensor<16x16x16xf32>
    %21 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%20 : tensor<16x16x16xf32>) outs(%12 : tensor<16x16x16xf32>) {
    ^bb0(%in: f32, %out: f32):
      %34 = math.exp %in : f32
      linalg.yield %34 : f32
    } -> tensor<16x16x16xf32>
    %22 = tensor.empty() : tensor<16x16x1xf32>
    %23 = linalg.fill ins(%cst : f32) outs(%22 : tensor<16x16x1xf32>) -> tensor<16x16x1xf32>
    %24 = linalg.generic {indexing_maps = [#map1, #map4], iterator_types = ["parallel", "parallel", "reduction"]} ins(%21 : tensor<16x16x16xf32>) outs(%23 : tensor<16x16x1xf32>) {
    ^bb0(%in: f32, %out: f32):
      %34 = arith.addf %in, %out : f32
      linalg.yield %34 : f32
    } -> tensor<16x16x1xf32>
    %25 = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%21, %24 : tensor<16x16x16xf32>, tensor<16x16x1xf32>) outs(%12 : tensor<16x16x16xf32>) {
    ^bb0(%in: f32, %in_22: f32, %out: f32):
      %34 = arith.divf %in, %in_22 : f32
      linalg.yield %34 : f32
    } -> tensor<16x16x16xf32>
    %26 = linalg.fill ins(%cst : f32) outs(%9 : tensor<16x16x8xf32>) -> tensor<16x16x8xf32>
    %27 = linalg.batch_matmul ins(%25, %transposed_13 : tensor<16x16x16xf32>, tensor<16x16x8xf32>) outs(%26 : tensor<16x16x8xf32>) -> tensor<16x16x8xf32>
    %transposed_16 = linalg.transpose ins(%27 : tensor<16x16x8xf32>) outs(%9 : tensor<16x16x8xf32>) permutation = [1, 0, 2] 
    %collapsed_17 = tensor.collapse_shape %transposed_16 [[0, 1, 2]] : tensor<16x16x8xf32> into tensor<2048xf32>
    %expanded_18 = tensor.expand_shape %collapsed_17 [[0, 1]] output_shape [32, 64] : tensor<2048xf32> into tensor<32x64xf32>
    %28 = tensor.empty() : tensor<64x64xf32>
    %transposed_19 = linalg.transpose ins(%arg3 : tensor<64x64xf32>) outs(%28 : tensor<64x64xf32>) permutation = [1, 0] 
    %29 = tensor.empty() : tensor<32x64xf32>
    %30 = linalg.fill ins(%cst : f32) outs(%29 : tensor<32x64xf32>) -> tensor<32x64xf32>
    %31 = linalg.matmul ins(%expanded_18, %transposed_19 : tensor<32x64xf32>, tensor<64x64xf32>) outs(%30 : tensor<32x64xf32>) -> tensor<32x64xf32>
    %32 = linalg.generic {indexing_maps = [#map5, #map6, #map5], iterator_types = ["parallel", "parallel"]} ins(%31, %arg4 : tensor<32x64xf32>, tensor<64xf32>) outs(%29 : tensor<32x64xf32>) {
    ^bb0(%in: f32, %in_22: f32, %out: f32):
      %34 = arith.addf %in, %in_22 : f32
      linalg.yield %34 : f32
    } -> tensor<32x64xf32>
    %expanded_20 = tensor.expand_shape %32 [[0, 1], [2]] output_shape [16, 2, 64] : tensor<32x64xf32> into tensor<16x2x64xf32>
    %33 = tensor.empty() : tensor<2x16x64xf32>
    %transposed_21 = linalg.transpose ins(%expanded_20 : tensor<16x2x64xf32>) outs(%33 : tensor<2x16x64xf32>) permutation = [1, 0, 2] 
    return %transposed_21 : tensor<2x16x64xf32>
  }
}
)",
        "GraphModule",
        {},
        []() -> TensorF32 {
            return TensorF32::empty({2, 16, 64});
        },
        TensorF32::randn({2, 16, 64}),
        TensorF32::zeros({192}),
        TensorF32::rand({192, 64}, -a, a),
        TensorF32::rand({64, 64}, -b, b),
        TensorF32::zeros({64})
    );
}

TEST(AttentionTest, SelfAttention4h128d) {
    const float a = sqrtf(6.0f / (128.0f + 384.0f));
    const float b = sqrtf(1.0f / 128.0f);
    check<TensorF32, TensorF32, TensorF32, TensorF32, TensorF32, TensorF32>(
        R"(
#map = affine_map<(d0, d1, d2) -> (d1, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d2)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1)>
#map4 = affine_map<(d0, d1, d2) -> (d0, d1, 0)>
#map5 = affine_map<(d0, d1) -> (d0, d1)>
#map6 = affine_map<(d0, d1) -> (d1)>
module {
  func.func @GraphModule(%arg0: tensor<2x32x128xf32>, %arg1: tensor<384xf32>, %arg2: tensor<384x128xf32>, %arg3: tensor<128x128xf32>, %arg4: tensor<128xf32>) -> tensor<2x32x128xf32> {
    %c0_i64 = arith.constant 0 : i64
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant 0xFF800000 : f32
    %cst_1 = arith.constant 0.17677669529663689 : f64
    %0 = tensor.empty() : tensor<32x2x128xf32>
    %transposed = linalg.transpose ins(%arg0 : tensor<2x32x128xf32>) outs(%0 : tensor<32x2x128xf32>) permutation = [1, 0, 2] 
    %1 = tensor.empty() : tensor<128x384xf32>
    %transposed_2 = linalg.transpose ins(%arg2 : tensor<384x128xf32>) outs(%1 : tensor<128x384xf32>) permutation = [1, 0] 
    %2 = tensor.empty() : tensor<32x128x384xf32>
    %3 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_2 : tensor<128x384xf32>) outs(%2 : tensor<32x128x384xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<32x128x384xf32>
    %4 = tensor.empty() : tensor<32x2x384xf32>
    %5 = linalg.fill ins(%cst : f32) outs(%4 : tensor<32x2x384xf32>) -> tensor<32x2x384xf32>
    %6 = linalg.batch_matmul ins(%transposed, %3 : tensor<32x2x128xf32>, tensor<32x128x384xf32>) outs(%5 : tensor<32x2x384xf32>) -> tensor<32x2x384xf32>
    %7 = linalg.generic {indexing_maps = [#map1, #map2, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%6, %arg1 : tensor<32x2x384xf32>, tensor<384xf32>) outs(%4 : tensor<32x2x384xf32>) {
    ^bb0(%in: f32, %in_22: f32, %out: f32):
      %32 = arith.addf %in, %in_22 : f32
      linalg.yield %32 : f32
    } -> tensor<32x2x384xf32>
    %expanded = tensor.expand_shape %7 [[0, 1], [2], [3, 4]] output_shape [1, 32, 2, 3, 128] : tensor<32x2x384xf32> into tensor<1x32x2x3x128xf32>
    %8 = tensor.empty() : tensor<3x32x2x1x128xf32>
    %transposed_3 = linalg.transpose ins(%expanded : tensor<1x32x2x3x128xf32>) outs(%8 : tensor<3x32x2x1x128xf32>) permutation = [3, 1, 2, 0, 4] 
    %collapsed = tensor.collapse_shape %transposed_3 [[0], [1], [2, 3], [4]] : tensor<3x32x2x1x128xf32> into tensor<3x32x2x128xf32>
    %extracted_slice = tensor.extract_slice %collapsed[0, 0, 0, 0] [1, 32, 2, 128] [1, 1, 1, 1] : tensor<3x32x2x128xf32> to tensor<1x32x2x128xf32>
    %extracted_slice_4 = tensor.extract_slice %collapsed[1, 0, 0, 0] [1, 32, 2, 128] [1, 1, 1, 1] : tensor<3x32x2x128xf32> to tensor<1x32x2x128xf32>
    %extracted_slice_5 = tensor.extract_slice %collapsed[2, 0, 0, 0] [1, 32, 2, 128] [1, 1, 1, 1] : tensor<3x32x2x128xf32> to tensor<1x32x2x128xf32>
    %collapsed_6 = tensor.collapse_shape %extracted_slice [[0, 1], [2, 3]] : tensor<1x32x2x128xf32> into tensor<32x256xf32>
    %expanded_7 = tensor.expand_shape %collapsed_6 [[0], [1, 2]] output_shape [32, 8, 32] : tensor<32x256xf32> into tensor<32x8x32xf32>
    %9 = tensor.empty() : tensor<8x32x32xf32>
    %transposed_8 = linalg.transpose ins(%expanded_7 : tensor<32x8x32xf32>) outs(%9 : tensor<8x32x32xf32>) permutation = [1, 0, 2] 
    %collapsed_9 = tensor.collapse_shape %extracted_slice_4 [[0, 1], [2, 3]] : tensor<1x32x2x128xf32> into tensor<32x256xf32>
    %expanded_10 = tensor.expand_shape %collapsed_9 [[0], [1, 2]] output_shape [32, 8, 32] : tensor<32x256xf32> into tensor<32x8x32xf32>
    %collapsed_11 = tensor.collapse_shape %extracted_slice_5 [[0, 1], [2, 3]] : tensor<1x32x2x128xf32> into tensor<32x256xf32>
    %expanded_12 = tensor.expand_shape %collapsed_11 [[0], [1, 2]] output_shape [32, 8, 32] : tensor<32x256xf32> into tensor<32x8x32xf32>
    %transposed_13 = linalg.transpose ins(%expanded_12 : tensor<32x8x32xf32>) outs(%9 : tensor<8x32x32xf32>) permutation = [1, 0, 2] 
    %10 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_8 : tensor<8x32x32xf32>) outs(%9 : tensor<8x32x32xf32>) {
    ^bb0(%in: f32, %out: f32):
      %32 = arith.truncf %cst_1 : f64 to f32
      %33 = arith.mulf %in, %32 : f32
      linalg.yield %33 : f32
    } -> tensor<8x32x32xf32>
    %transposed_14 = linalg.transpose ins(%expanded_10 : tensor<32x8x32xf32>) outs(%9 : tensor<8x32x32xf32>) permutation = [1, 2, 0] 
    %11 = linalg.fill ins(%cst : f32) outs(%9 : tensor<8x32x32xf32>) -> tensor<8x32x32xf32>
    %12 = linalg.batch_matmul ins(%10, %transposed_14 : tensor<8x32x32xf32>, tensor<8x32x32xf32>) outs(%11 : tensor<8x32x32xf32>) -> tensor<8x32x32xf32>
    %13 = tensor.empty() : tensor<8x32xi64>
    %14 = linalg.fill ins(%c0_i64 : i64) outs(%13 : tensor<8x32xi64>) -> tensor<8x32xi64>
    %15 = tensor.empty() : tensor<8x32xf32>
    %16 = linalg.fill ins(%cst_0 : f32) outs(%15 : tensor<8x32xf32>) -> tensor<8x32xf32>
    %17:2 = linalg.generic {indexing_maps = [#map1, #map3, #map3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%12 : tensor<8x32x32xf32>) outs(%16, %14 : tensor<8x32xf32>, tensor<8x32xi64>) {
    ^bb0(%in: f32, %out: f32, %out_22: i64):
      %32 = linalg.index 2 : index
      %33 = arith.index_cast %32 : index to i64
      %34 = arith.maximumf %in, %out : f32
      %35 = arith.cmpf ogt, %in, %out : f32
      %36 = arith.select %35, %33, %out_22 : i64
      linalg.yield %34, %36 : f32, i64
    } -> (tensor<8x32xf32>, tensor<8x32xi64>)
    %expanded_15 = tensor.expand_shape %17#0 [[0], [1, 2]] output_shape [8, 32, 1] : tensor<8x32xf32> into tensor<8x32x1xf32>
    %18 = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%12, %expanded_15 : tensor<8x32x32xf32>, tensor<8x32x1xf32>) outs(%9 : tensor<8x32x32xf32>) {
    ^bb0(%in: f32, %in_22: f32, %out: f32):
      %32 = arith.subf %in, %in_22 : f32
      linalg.yield %32 : f32
    } -> tensor<8x32x32xf32>
    %19 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%18 : tensor<8x32x32xf32>) outs(%9 : tensor<8x32x32xf32>) {
    ^bb0(%in: f32, %out: f32):
      %32 = math.exp %in : f32
      linalg.yield %32 : f32
    } -> tensor<8x32x32xf32>
    %20 = tensor.empty() : tensor<8x32x1xf32>
    %21 = linalg.fill ins(%cst : f32) outs(%20 : tensor<8x32x1xf32>) -> tensor<8x32x1xf32>
    %22 = linalg.generic {indexing_maps = [#map1, #map4], iterator_types = ["parallel", "parallel", "reduction"]} ins(%19 : tensor<8x32x32xf32>) outs(%21 : tensor<8x32x1xf32>) {
    ^bb0(%in: f32, %out: f32):
      %32 = arith.addf %in, %out : f32
      linalg.yield %32 : f32
    } -> tensor<8x32x1xf32>
    %23 = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%19, %22 : tensor<8x32x32xf32>, tensor<8x32x1xf32>) outs(%9 : tensor<8x32x32xf32>) {
    ^bb0(%in: f32, %in_22: f32, %out: f32):
      %32 = arith.divf %in, %in_22 : f32
      linalg.yield %32 : f32
    } -> tensor<8x32x32xf32>
    %24 = linalg.batch_matmul ins(%23, %transposed_13 : tensor<8x32x32xf32>, tensor<8x32x32xf32>) outs(%11 : tensor<8x32x32xf32>) -> tensor<8x32x32xf32>
    %25 = tensor.empty() : tensor<32x8x32xf32>
    %transposed_16 = linalg.transpose ins(%24 : tensor<8x32x32xf32>) outs(%25 : tensor<32x8x32xf32>) permutation = [1, 0, 2] 
    %collapsed_17 = tensor.collapse_shape %transposed_16 [[0, 1, 2]] : tensor<32x8x32xf32> into tensor<8192xf32>
    %expanded_18 = tensor.expand_shape %collapsed_17 [[0, 1]] output_shape [64, 128] : tensor<8192xf32> into tensor<64x128xf32>
    %26 = tensor.empty() : tensor<128x128xf32>
    %transposed_19 = linalg.transpose ins(%arg3 : tensor<128x128xf32>) outs(%26 : tensor<128x128xf32>) permutation = [1, 0] 
    %27 = tensor.empty() : tensor<64x128xf32>
    %28 = linalg.fill ins(%cst : f32) outs(%27 : tensor<64x128xf32>) -> tensor<64x128xf32>
    %29 = linalg.matmul ins(%expanded_18, %transposed_19 : tensor<64x128xf32>, tensor<128x128xf32>) outs(%28 : tensor<64x128xf32>) -> tensor<64x128xf32>
    %30 = linalg.generic {indexing_maps = [#map5, #map6, #map5], iterator_types = ["parallel", "parallel"]} ins(%29, %arg4 : tensor<64x128xf32>, tensor<128xf32>) outs(%27 : tensor<64x128xf32>) {
    ^bb0(%in: f32, %in_22: f32, %out: f32):
      %32 = arith.addf %in, %in_22 : f32
      linalg.yield %32 : f32
    } -> tensor<64x128xf32>
    %expanded_20 = tensor.expand_shape %30 [[0, 1], [2]] output_shape [32, 2, 128] : tensor<64x128xf32> into tensor<32x2x128xf32>
    %31 = tensor.empty() : tensor<2x32x128xf32>
    %transposed_21 = linalg.transpose ins(%expanded_20 : tensor<32x2x128xf32>) outs(%31 : tensor<2x32x128xf32>) permutation = [1, 0, 2] 
    return %transposed_21 : tensor<2x32x128xf32>
  }
}
)",
        "GraphModule",
        {},
        []() -> TensorF32 {
            return TensorF32::empty({2, 32, 128});
        },
        TensorF32::randn({2, 32, 128}),
        TensorF32::zeros({384}),
        TensorF32::rand({384, 128}, -a, a),
        TensorF32::rand({128, 128}, -b, b),
        TensorF32::zeros({128})
    );
}

TEST(AttentionTest, SelfAttention1HeadConst) {
    check<TensorF32, TensorF32>(
        R"(
#map = affine_map<(d0, d1, d2) -> (d1, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d2)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1)>
#map4 = affine_map<(d0, d1, d2) -> (d0, d1, 0)>
#map5 = affine_map<(d0, d1) -> (d0, d1)>
#map6 = affine_map<(d0, d1) -> (d1)>
module {
  func.func @SelfAttn1hCompile(%arg0: tensor<4x8x16xf32>) -> tensor<4x8x16xf32> {
    %c0_i64 = arith.constant 0 : i64
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant 0xFF800000 : f32
    %cst_1 = arith.constant dense_resource<torch_tensor_16_torch.float32> : tensor<16xf32>
    %cst_2 = arith.constant dense_resource<torch_tensor_16_16_torch.float32> : tensor<16x16xf32>
    %cst_3 = arith.constant dense_resource<torch_tensor_48_torch.float32> : tensor<48xf32>
    %cst_4 = arith.constant dense_resource<torch_tensor_48_16_torch.float32> : tensor<48x16xf32>
    %cst_5 = arith.constant 2.500000e-01 : f32
    %0 = tensor.empty() : tensor<8x4x16xf32>
    %transposed = linalg.transpose ins(%arg0 : tensor<4x8x16xf32>) outs(%0 : tensor<8x4x16xf32>) permutation = [1, 0, 2] 
    %1 = tensor.empty() : tensor<16x48xf32>
    %transposed_6 = linalg.transpose ins(%cst_4 : tensor<48x16xf32>) outs(%1 : tensor<16x48xf32>) permutation = [1, 0] 
    %2 = tensor.empty() : tensor<8x16x48xf32>
    %3 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_6 : tensor<16x48xf32>) outs(%2 : tensor<8x16x48xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<8x16x48xf32>
    %4 = tensor.empty() : tensor<8x4x48xf32>
    %5 = linalg.fill ins(%cst : f32) outs(%4 : tensor<8x4x48xf32>) -> tensor<8x4x48xf32>
    %6 = linalg.batch_matmul ins(%transposed, %3 : tensor<8x4x16xf32>, tensor<8x16x48xf32>) outs(%5 : tensor<8x4x48xf32>) -> tensor<8x4x48xf32>
    %7 = linalg.generic {indexing_maps = [#map1, #map2, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%6, %cst_3 : tensor<8x4x48xf32>, tensor<48xf32>) outs(%4 : tensor<8x4x48xf32>) {
    ^bb0(%in: f32, %in_22: f32, %out: f32):
      %33 = arith.addf %in, %in_22 : f32
      linalg.yield %33 : f32
    } -> tensor<8x4x48xf32>
    %expanded = tensor.expand_shape %7 [[0, 1], [2], [3, 4]] output_shape [1, 8, 4, 3, 16] : tensor<8x4x48xf32> into tensor<1x8x4x3x16xf32>
    %8 = tensor.empty() : tensor<3x8x4x1x16xf32>
    %transposed_7 = linalg.transpose ins(%expanded : tensor<1x8x4x3x16xf32>) outs(%8 : tensor<3x8x4x1x16xf32>) permutation = [3, 1, 2, 0, 4] 
    %collapsed = tensor.collapse_shape %transposed_7 [[0], [1], [2, 3], [4]] : tensor<3x8x4x1x16xf32> into tensor<3x8x4x16xf32>
    %extracted_slice = tensor.extract_slice %collapsed[0, 0, 0, 0] [1, 8, 4, 16] [1, 1, 1, 1] : tensor<3x8x4x16xf32> to tensor<1x8x4x16xf32>
    %collapsed_8 = tensor.collapse_shape %extracted_slice [[0, 1], [2], [3]] : tensor<1x8x4x16xf32> into tensor<8x4x16xf32>
    %extracted_slice_9 = tensor.extract_slice %collapsed[1, 0, 0, 0] [1, 8, 4, 16] [1, 1, 1, 1] : tensor<3x8x4x16xf32> to tensor<1x8x4x16xf32>
    %collapsed_10 = tensor.collapse_shape %extracted_slice_9 [[0, 1], [2], [3]] : tensor<1x8x4x16xf32> into tensor<8x4x16xf32>
    %extracted_slice_11 = tensor.extract_slice %collapsed[2, 0, 0, 0] [1, 8, 4, 16] [1, 1, 1, 1] : tensor<3x8x4x16xf32> to tensor<1x8x4x16xf32>
    %collapsed_12 = tensor.collapse_shape %extracted_slice_11 [[0, 1], [2], [3]] : tensor<1x8x4x16xf32> into tensor<8x4x16xf32>
    %9 = tensor.empty() : tensor<4x8x16xf32>
    %transposed_13 = linalg.transpose ins(%collapsed_8 : tensor<8x4x16xf32>) outs(%9 : tensor<4x8x16xf32>) permutation = [1, 0, 2] 
    %transposed_14 = linalg.transpose ins(%collapsed_12 : tensor<8x4x16xf32>) outs(%9 : tensor<4x8x16xf32>) permutation = [1, 0, 2] 
    %10 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_13 : tensor<4x8x16xf32>) outs(%9 : tensor<4x8x16xf32>) {
    ^bb0(%in: f32, %out: f32):
      %33 = arith.mulf %in, %cst_5 : f32
      linalg.yield %33 : f32
    } -> tensor<4x8x16xf32>
    %11 = tensor.empty() : tensor<4x16x8xf32>
    %transposed_15 = linalg.transpose ins(%collapsed_10 : tensor<8x4x16xf32>) outs(%11 : tensor<4x16x8xf32>) permutation = [1, 2, 0] 
    %12 = tensor.empty() : tensor<4x8x8xf32>
    %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<4x8x8xf32>) -> tensor<4x8x8xf32>
    %14 = linalg.batch_matmul ins(%10, %transposed_15 : tensor<4x8x16xf32>, tensor<4x16x8xf32>) outs(%13 : tensor<4x8x8xf32>) -> tensor<4x8x8xf32>
    %15 = tensor.empty() : tensor<4x8xi64>
    %16 = linalg.fill ins(%c0_i64 : i64) outs(%15 : tensor<4x8xi64>) -> tensor<4x8xi64>
    %17 = tensor.empty() : tensor<4x8xf32>
    %18 = linalg.fill ins(%cst_0 : f32) outs(%17 : tensor<4x8xf32>) -> tensor<4x8xf32>
    %19:2 = linalg.generic {indexing_maps = [#map1, #map3, #map3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%14 : tensor<4x8x8xf32>) outs(%18, %16 : tensor<4x8xf32>, tensor<4x8xi64>) {
    ^bb0(%in: f32, %out: f32, %out_22: i64):
      %33 = linalg.index 2 : index
      %34 = arith.index_cast %33 : index to i64
      %35 = arith.maximumf %in, %out : f32
      %36 = arith.cmpf ogt, %in, %out : f32
      %37 = arith.select %36, %34, %out_22 : i64
      linalg.yield %35, %37 : f32, i64
    } -> (tensor<4x8xf32>, tensor<4x8xi64>)
    %expanded_16 = tensor.expand_shape %19#0 [[0], [1, 2]] output_shape [4, 8, 1] : tensor<4x8xf32> into tensor<4x8x1xf32>
    %20 = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%14, %expanded_16 : tensor<4x8x8xf32>, tensor<4x8x1xf32>) outs(%12 : tensor<4x8x8xf32>) {
    ^bb0(%in: f32, %in_22: f32, %out: f32):
      %33 = arith.subf %in, %in_22 : f32
      linalg.yield %33 : f32
    } -> tensor<4x8x8xf32>
    %21 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%20 : tensor<4x8x8xf32>) outs(%12 : tensor<4x8x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %33 = math.exp %in : f32
      linalg.yield %33 : f32
    } -> tensor<4x8x8xf32>
    %22 = tensor.empty() : tensor<4x8x1xf32>
    %23 = linalg.fill ins(%cst : f32) outs(%22 : tensor<4x8x1xf32>) -> tensor<4x8x1xf32>
    %24 = linalg.generic {indexing_maps = [#map1, #map4], iterator_types = ["parallel", "parallel", "reduction"]} ins(%21 : tensor<4x8x8xf32>) outs(%23 : tensor<4x8x1xf32>) {
    ^bb0(%in: f32, %out: f32):
      %33 = arith.addf %in, %out : f32
      linalg.yield %33 : f32
    } -> tensor<4x8x1xf32>
    %25 = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%21, %24 : tensor<4x8x8xf32>, tensor<4x8x1xf32>) outs(%12 : tensor<4x8x8xf32>) {
    ^bb0(%in: f32, %in_22: f32, %out: f32):
      %33 = arith.divf %in, %in_22 : f32
      linalg.yield %33 : f32
    } -> tensor<4x8x8xf32>
    %26 = linalg.fill ins(%cst : f32) outs(%9 : tensor<4x8x16xf32>) -> tensor<4x8x16xf32>
    %27 = linalg.batch_matmul ins(%25, %transposed_14 : tensor<4x8x8xf32>, tensor<4x8x16xf32>) outs(%26 : tensor<4x8x16xf32>) -> tensor<4x8x16xf32>
    %transposed_17 = linalg.transpose ins(%27 : tensor<4x8x16xf32>) outs(%0 : tensor<8x4x16xf32>) permutation = [1, 0, 2] 
    %collapsed_18 = tensor.collapse_shape %transposed_17 [[0, 1], [2]] : tensor<8x4x16xf32> into tensor<32x16xf32>
    %28 = tensor.empty() : tensor<16x16xf32>
    %transposed_19 = linalg.transpose ins(%cst_2 : tensor<16x16xf32>) outs(%28 : tensor<16x16xf32>) permutation = [1, 0] 
    %29 = tensor.empty() : tensor<32x16xf32>
    %30 = linalg.fill ins(%cst : f32) outs(%29 : tensor<32x16xf32>) -> tensor<32x16xf32>
    %31 = linalg.matmul ins(%collapsed_18, %transposed_19 : tensor<32x16xf32>, tensor<16x16xf32>) outs(%30 : tensor<32x16xf32>) -> tensor<32x16xf32>
    %32 = linalg.generic {indexing_maps = [#map5, #map6, #map5], iterator_types = ["parallel", "parallel"]} ins(%31, %cst_1 : tensor<32x16xf32>, tensor<16xf32>) outs(%29 : tensor<32x16xf32>) {
    ^bb0(%in: f32, %in_22: f32, %out: f32):
      %33 = arith.addf %in, %in_22 : f32
      linalg.yield %33 : f32
    } -> tensor<32x16xf32>
    %expanded_20 = tensor.expand_shape %32 [[0, 1], [2]] output_shape [8, 4, 16] : tensor<32x16xf32> into tensor<8x4x16xf32>
    %transposed_21 = linalg.transpose ins(%expanded_20 : tensor<8x4x16xf32>) outs(%9 : tensor<4x8x16xf32>) permutation = [1, 0, 2] 
    return %transposed_21 : tensor<4x8x16xf32>
  }
}

{-#
  dialect_resources: {
    builtin: {
      torch_tensor_16_torch.float32: "0x0400000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
      torch_tensor_16_16_torch.float32: "0x04000000C0CF1B3E402DEB3C0012B5BB26E86DBEB016E13D6429083EBE92613E587F613ED2F5643E40C2A8BBEC6D8FBD60B7613C480FB13D8831363E264E6C3EC08AE7BD1CE728BEA825043E4C9ECBBD22CB2F3E28F621BD4EA44FBEC4D89DBD1EC2523E007571BC18FE6F3E2AB2593E28795FBD804E993B882EEFBD605480BD74DFE43DB0F1CB3D10C3343E38EF5D3D60381B3C22397C3EE63E1D3E8618253E64D9013EAC9AB73D20D4BDBDA076063EA05FAC3D4C77A4BD34159EBD584083BD7883443DC4ED433E0E5B26BE90DC87BCC4E297BD5E54283E1220503EE0084FBC3AF547BE5062343EA83D3F3EF0F8ADBC00FBB7BD4C55BDBDA051583C08F2913DAA08453E0015FF3AA060D8BCA0B4F93C3065D3BC40DBE73C808863BB88F85F3E1CF5AABD1C88C73DC0F3773DF248683EBA98643E0C249CBD48D13EBEE062923CF0867F3EDEB91EBEC699363E30A87C3EA8B6FEBD2878F03DB84B90BD98AAB93D84002F3E620D66BEA2F6593E02AB473E2432A93DC80698BD1219393EE00C293E04A7D0BDD4414F3E18D3263E003FC2BA408B463C86F26F3E18D6403D3AA26E3E60CEF9BCD29B0C3E0021083BDAA7403EB0311EBEB815AF3D269E0B3EF83B6B3ED84F6DBE1838A33D00ADDE3AECFBFABD66297BBEF0DFD33CC08475BDAAA464BE34AC57BE001C4C3A2067BC3CBCC8583EF09B433EEC7D303E0C7A573EDEFA30BEB87CB3BDF0521EBEAC542EBE38D00BBE40D1273CC8481A3E449128BE62FE40BEA44CE63D5A8101BED0F36BBD84FDC53DC050E3BDA05680BDC47AC93D9030C9BD90F66BBD38200C3D5AD922BE883330BE9C8A75BEC06E1ABC5E66293EE65B413EC038FDBBD8752D3E44958B3D30CEB3BD24DB51BE9C142E3E009ED83B9825F6BDEECE353E148B68BED07E9C3D506E7CBD6043133E340884BDE43C253E8CA602BEC01D543D982E42BEB0E40BBD18EA323E2EB64DBEE81AB63D000E84BC5416213E045AAC3D48F713BEB0B9AC3C58DE213DF01E94BC981D503E409B1E3C82D535BE3C99393E1C3563BE54E4753ED8F9233D80B1BC3BE8B70CBDEE7B5BBE4CF012BED8F44A3D00E863BED00B4A3D5E3A343E00C0ADB87C75993DF0226E3EFA872BBE845B93BD2455673E68EE743D30C6303D5AA340BE165E353E389CAFBDB24F56BE302D283DBC8339BE782745BD80362BBBF0783B3E6261633E244473BE3832743E00A34D3C00EF55BD8439843DA458763E54095BBE901BA6BC8009E8BB00DE683A140F433EF8C2FB3DAC0AF13D02463D3E5001513E30F0033EF09E7A3EC05290BDB8A334BD00FBEEBD6C6E8FBDC018A3BCC069333D9CEE99BDFC4143BEA07D6ABC64F0793EEC96A03D5891293D7A9354BEC61E323E5C1173BEC019193DCE0524BE4CB9693EB02954BDFA9D51BE64EFFA3D584263BEA48119BEC0522E3C8828FA3D9E4A213E",
      torch_tensor_48_torch.float32: "0x04000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
      torch_tensor_48_16_torch.float32: "0x040000004CE83E3D32993C3E92AFAA3D1EDAEABB1CC946BEE9549CBE8F237DBEBAC4883E9907903D7B57383E0F8D7C3E86858B3DE8419B3E336B07BE216774BD0BB21DBD141699BCD94513BEFF76853DFA8596BD242A94BD2922DDBA9E9096BDB697393E02CD88BE4B8CC63D99D383BE9E2E60BE26C51E3C1C9078BE36937BBE83F41C3D3B2F2C3E35A2E53DEAC8733E88E955BE6CC90D3DABA60D3E1DE316BECFAC4BBEC51C5A3E96A649BE0C2F3E3EE71B5FBE8F95E93D8F6E943EDEF7583C0DEE303DE8FE813E0F9703BEFD4012BD9C60293EA29A3F3E542B5F3DB9B59A3C92950EBE980D543CEF91213D4FF4F9BD694343BEB69C99BE612B1EBE870398BEA00004BE06DAC4BD2B24D73C757499BE77D19B3D5B58743DC36C70BE86ABF8BD2FAECC3DC8694BBE6A5B43BEA648353D8925113C2F77123E962E083E2A83CA3D3AE4C6BD63C055BE4E9F173EC59475BE89301EBE51F7FB3D13DFBCBD0E3FF03D9B7A073EA13F92BE0B325D3D75E698BEDD0753BE8129E8BCE2D396BE29FF79BD8D1704BE742F1D3DB08B873EBA7D0B3E93E38C3E645A273E283191BEDCD95BBEB27D523E5B343ABE718786BE63D2C43CD57E37BEDB63ADBDCD083FBE0A1E09BEA5C0683DFA4C8E3ECB406ABD4772173E45C0693C1ED98F3E87EAA2BDB37BF63D6097D23D65FB6BBE5B8B653E4412C33DF43D563EA8B714BDF4AD2FBE9B9CDEBC1B3ABD3D873345BCE5A8653EE45597BE6213BCBD1994D93D5F890FBED3167D3E0E0B30BE7E10203EAC1A363E343F8A3EF8A51F3D0A548A3E659B8BBD60661B3E9191CD3D9BFF703C6FC689BE499159BE7F480A3E785193BEA3EE98BE037B123E47BF243E7138DABCDEAEE8BD06F81EBE26D25ABCF0C4793E5E8CF4BCED421BBE825E773DEF79853EFAF26C3E28366EBEB97B4EBEBD4E2BBE241507BE5DE40ABE0F49623CDD3E573E98B0963E64A6253E4DF67BBD0583F1BD987125BD4DF6F9BD01C8D6BC1D43883E12E104BE649A07BE14A841BE711599BEEC0449BE4EE1A63D847C7F3ECCF87CBDB0209A3CEB560CBE9DDE06BEA7E1663E8E4AD53D82D3453C4EAC5A3E316971BE369F503EF2B08A3EE7797D3E3D5508BE7AEFABBD24256F3E8AB6503E29178B3E95ABF83D7455A63DBE22F73D42A31CBE42F82ABED2A7C73DBF0898BE6CB0123EE14BDF3D288FB2BD2B94C53D1D98843B4B5B03BE9B5E063E991439BE4E44E7BD3802BC3DC2EE853E30685BBE0C2E813DFABE82BD635E65BEF6998A3E5C3616BEAC1340BDFFE6113EB71720BEC69C0EBE9A8743BEEF7A893E051495BE315785BD09A78C3E6B87A0BD9D13C0BD143283BEE772EB3DE3B85ABD4DBA8D3E689C1A3EDC9359BE08647C3CF8DBC9BD65588EBE5E866EBEF7D194BE943F6CBEB466263E26F034BE47DDDB3D1ED7FABD0362623D96823CBD9D7972BEC73054BE5F118D3E1C50CABD4CEB7E3E8A163D3E1115393EF835313D4B168DBE8D728B3E4A11953CB701793DFC517FBEFD9A5D3E948562BEEA7783BD7528993E6B52EC3BF0452D3E9A512FBE223C3A3E1C8735BC1E65D73D83C9FC3DE2E3C8BCEB88213EEA3BA7BDFE1A0F3D4F7486BD46A16E3E39CE883EFCC5513E538F78BE7E63B1BD0421523D77A29CBEA08D9F3DC11DA33C1BE00C3D8956143EEEBFBB3DF8D80D3E8F766C3E3378AB3DBA0C83BE29C3BBBD19348D3D21DBB23DFD53573E402E683E7A95F0BDB9058DBE2E30363EA245943ED1669DBDA5F759BEC3BB30BD1E664F3ED7665ABE1DC39C3EF97A723ED56C96BD650155BEC48BCB3CA011883E6A73863EDABAC23DAF74EDBC63A570BEB52A92BEC20C033EEDB6BC3D5153CBBD4598433E35AF43BDFB85D4BDB78B223EC9DE4E3EDC0FFB3CA17B233E1DDA203E0099983E6EB0743EDD49863E83FC4FBED48355BD0A3690BDE08A70BD9A1C633EFB37373E64B137BE038A5BBC8546B13D2B18963E689078BECA743DBEB8FD83BD4D4308BD35C7E83DD401153EE15115BEBC9143BBD3EF1C3E7F3EBC3D05AD033E497B3E3EFF1C4D3E7E2BA13DD3D795BE39FC8CBE89F40CBED9DFD0BD05E21FBE0F16FBBC65863ABE6A51383ED641A2BD3E8A26BE52D9323E72541B3ECB9918BE9FBE413ED2393FBC94D962BE082E5BBE2C95F4BD838521BE1899C8BC609E16BEC4CC1FBE4A0FD7BD987E073ECE91AD3DF975823EDF3CB83D72302EBE74CC0D3E1E4CACBDB2D709BD7FB58EBECF0D8CBEAE8E693E7485393EC577C9BDD8937DBE97FB883E52508CBE1C3F4F3D44889A3E5466943E3F90B0BD03F4A93D411B31BE48BD143E9FB1533D47378BBED9496F3E7CD7883EA3B9C5BC282A243EAA049CBE52564CBE4074D1BDAE7591BC11B7833ED26AA93C59F3943ECDF15B3E01C9763ECAFB24BD047E5F3EBF45003D79461B3C1C3B36BE0130C53D250F393E007F40BEE05BA9BD5F9F2E3E509F2DBEEE85783ED33545BB0B1428BEC8C056BEF3721FBE989D63BE42C9D7BDC12D11BE16E3F73CE4289DBD02E171BEFEF186BE31CD8CBEC8F8E93D31C0143D9799413EEB7B0DBD6E6A93BDFB26113E9679ACBB8CA11DBD6681EE3DCFD3D03CB2528CBEF5019CBEB9D3533D24C290BD6BF2E83DB55FE53D1ABD843EB312813EAC619A3E794B0ABDBB260CBEA13BC03C86DA153E9285A33D2B92833D49558C3E2F6AC9BD7D5F503ED38743BEBCC8763E873576BE62539ABE78AC8DBE3456643EAECA1C3EB27F0C3CD9117D3E13E4793E068C2F3E10B9F9BDC9EF4CBB37648ABD0BEE01BEFD15C6BDAF1919BE5D32D3BC41FC953EA7EB183ED2E033BEEEB4663E0DEE613E0D1D81BD7A1E8E3E6E6A95BE7C829A3E9D5155BE3AF9403E82B2913ED91A263EABC1083E01132B3E86CC2C3EF5E98FBE9B9A2BBE92728F3E619A1FBEFC25533EFF5A8C3E597B91BE7A057FBE682E46BE1FF29A3CD3741BBE4DBF95BE5EF6E53DD64218BE10A772388949B63B5A62713C5CFC7CBCFE4D97BE8877B9BD91D5873E30C8403E6FB5993E908077BEE9D170BEE0A864BE8BBD84BC527182BD20091F3ED0B7373EEFBA6ABEEDA467BDFCB094BEBD4564BE8F052C3E3EEB4C3EFB413FBE7A2BEE3CC7FBA53D0DA896BE8EE5153DA7DC8B3C4680903D1B779ABED43A2E3E934D373E194784BEB10BC23DB4007FBE66AB5A3EE45C44BC646D3C3E65EB1D3E9B42913EA2E38BBE215E093E4FE474BEA4B9513DEFD82DBD822DDF3D10FA65BE2EE47FBEACE3B1BD74A6453E4408C03D56A077BCE39F743EF602BABDB931553E54DB993E1321D0BCCFF44BBE9DDE3EBE011E0A3D37E68D3EA7244D3E13318F3D6AA5C03C78608BBE9E9B40BE7F6D3DBEF5F5603E890A2E3CFDF1243E898807BE325EE73B81D45A3E454B1C3DE1C125BE294A6D3D5B4F1C3E0E70E0BDD7CE973EB4BE69BEB1B18CBEB4F95ABEAAD0233E8689B9BDBE1AD4BDB008A9BB81FE923E432857BE32448CBEB3F1B33D6551B73D564393BEEB4DF93D076A8A3E459548BC9B2468BC58CF2B3CAEAA46BD199FB4BD890B853EBD3F00BC22BA133CB95037BE1F2C62BC5EA0B5BD60CB113DA8FC04BD761D95BDF4F16EBEEB03B2BD5DDDC1BDE4E7F7BD0A8D83BEEDF6A0BD9F2004BD4A2576BE0887E1BD9E845F3EEA31553ECB131C3E12AEFE3DF12E403EBEF7423EB5005A3E75A5763E16AC893E6DB6D5BCEA20943EFE725CBE7581523EEE86393E1D242D3EB499203EBB0CB93D2DD6753EA40C463E96AE45BE309944BE1A8E983E11781F3E70464EBE61F340BECFEF583E62D4A23D419096BBD0CF0CBEA6D21B3E5C00383E61B480BEF0DE983E795311BEAA0404BE9F19683E4583B43DE29EDCBD4474973EA88104BE4BAEA53D7E9EE13D47EB493E00618ABDA7B13B3D8A4B71BDB86E643EE26FAEBD3A850C3EB026193D3AE7A53D3FF01ABDDC47F6BD398B03BEBEFA1E3ED8FB253E82EBFF3C90AA293EF1AF9B3EFB34433E0E5D4B3E21AACCBCCA5E083EB0C5B7BD6BA083BEE82E34BE87A51CBE85D15F3E006E66BED6EC313DA7A4153E73E00B3E49A8EEBD0391E83D9047843E79899DBCBF10ABBCECE20EBE3BC745BE2E12163DA2979C3EFFC41BBE358F0CBE3FDD71BECEE199BDD9D588BE578D3C3E8BE3583EA9BA433E2C8E87BEFCAF353C4479803EBD00643C24A976BE69969D3C6148B1BD7781893C2EBE9B3E094E663E3DEC943E8478173E4BE99ABE8467E53D60B87FBE74A097BD7D8F313DC68182BE1A8135BEA06091BE9D0738BD7E0B753E13CE78BEC40767BE06539A3E534E10BEA35884BDE70D77BDC24C2C3ED38FB03B33517B3E7FCE483E8D35683EC82E97BD6DBFCABD5CE90F3D9F2278BE91B1703EC743CFBC"
    }
  }
#-}
)",
        "SelfAttn1hCompile",
        {},
        []() -> TensorF32 {
            return TensorF32::empty({4, 8, 16});
        },
        TensorF32::randn({4, 8, 16})
    );
}

TEST(AttentionTest, SelfAttention1Head) {
    const float a = sqrtf(6.0f / (32.0f + 96.0f));
    const float b = sqrtf(1.0f / 32.0f);
    check<TensorF32, TensorF32, TensorF32, TensorF32, TensorF32, TensorF32>(
        R"(
#map = affine_map<(d0, d1, d2) -> (d1, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d2)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1)>
#map4 = affine_map<(d0, d1, d2) -> (d0, d1, 0)>
#map5 = affine_map<(d0, d1) -> (d0, d1)>
#map6 = affine_map<(d0, d1) -> (d1)>
module {
  func.func @GraphModule(%arg0: tensor<4x8x32xf32>, %arg1: tensor<96xf32>, %arg2: tensor<96x32xf32>, %arg3: tensor<32x32xf32>, %arg4: tensor<32xf32>) -> tensor<4x8x32xf32> {
    %c0_i64 = arith.constant 0 : i64
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant 0xFF800000 : f32
    %cst_1 = arith.constant 0.17677669529663689 : f64
    %0 = tensor.empty() : tensor<8x4x32xf32>
    %transposed = linalg.transpose ins(%arg0 : tensor<4x8x32xf32>) outs(%0 : tensor<8x4x32xf32>) permutation = [1, 0, 2] 
    %1 = tensor.empty() : tensor<32x96xf32>
    %transposed_2 = linalg.transpose ins(%arg2 : tensor<96x32xf32>) outs(%1 : tensor<32x96xf32>) permutation = [1, 0] 
    %2 = tensor.empty() : tensor<8x32x96xf32>
    %3 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_2 : tensor<32x96xf32>) outs(%2 : tensor<8x32x96xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<8x32x96xf32>
    %4 = tensor.empty() : tensor<8x4x96xf32>
    %5 = linalg.fill ins(%cst : f32) outs(%4 : tensor<8x4x96xf32>) -> tensor<8x4x96xf32>
    %6 = linalg.batch_matmul ins(%transposed, %3 : tensor<8x4x32xf32>, tensor<8x32x96xf32>) outs(%5 : tensor<8x4x96xf32>) -> tensor<8x4x96xf32>
    %7 = linalg.generic {indexing_maps = [#map1, #map2, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%6, %arg1 : tensor<8x4x96xf32>, tensor<96xf32>) outs(%4 : tensor<8x4x96xf32>) {
    ^bb0(%in: f32, %in_18: f32, %out: f32):
      %32 = arith.addf %in, %in_18 : f32
      linalg.yield %32 : f32
    } -> tensor<8x4x96xf32>
    %expanded = tensor.expand_shape %7 [[0, 1], [2], [3, 4]] output_shape [1, 8, 4, 3, 32] : tensor<8x4x96xf32> into tensor<1x8x4x3x32xf32>
    %8 = tensor.empty() : tensor<3x8x4x1x32xf32>
    %transposed_3 = linalg.transpose ins(%expanded : tensor<1x8x4x3x32xf32>) outs(%8 : tensor<3x8x4x1x32xf32>) permutation = [3, 1, 2, 0, 4] 
    %collapsed = tensor.collapse_shape %transposed_3 [[0], [1], [2, 3], [4]] : tensor<3x8x4x1x32xf32> into tensor<3x8x4x32xf32>
    %extracted_slice = tensor.extract_slice %collapsed[0, 0, 0, 0] [1, 8, 4, 32] [1, 1, 1, 1] : tensor<3x8x4x32xf32> to tensor<1x8x4x32xf32>
    %collapsed_4 = tensor.collapse_shape %extracted_slice [[0, 1], [2], [3]] : tensor<1x8x4x32xf32> into tensor<8x4x32xf32>
    %extracted_slice_5 = tensor.extract_slice %collapsed[1, 0, 0, 0] [1, 8, 4, 32] [1, 1, 1, 1] : tensor<3x8x4x32xf32> to tensor<1x8x4x32xf32>
    %collapsed_6 = tensor.collapse_shape %extracted_slice_5 [[0, 1], [2], [3]] : tensor<1x8x4x32xf32> into tensor<8x4x32xf32>
    %extracted_slice_7 = tensor.extract_slice %collapsed[2, 0, 0, 0] [1, 8, 4, 32] [1, 1, 1, 1] : tensor<3x8x4x32xf32> to tensor<1x8x4x32xf32>
    %collapsed_8 = tensor.collapse_shape %extracted_slice_7 [[0, 1], [2], [3]] : tensor<1x8x4x32xf32> into tensor<8x4x32xf32>
    %9 = tensor.empty() : tensor<4x8x32xf32>
    %transposed_9 = linalg.transpose ins(%collapsed_4 : tensor<8x4x32xf32>) outs(%9 : tensor<4x8x32xf32>) permutation = [1, 0, 2] 
    %transposed_10 = linalg.transpose ins(%collapsed_8 : tensor<8x4x32xf32>) outs(%9 : tensor<4x8x32xf32>) permutation = [1, 0, 2] 
    %10 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_9 : tensor<4x8x32xf32>) outs(%9 : tensor<4x8x32xf32>) {
    ^bb0(%in: f32, %out: f32):
      %32 = arith.truncf %cst_1 : f64 to f32
      %33 = arith.mulf %in, %32 : f32
      linalg.yield %33 : f32
    } -> tensor<4x8x32xf32>
    %11 = tensor.empty() : tensor<4x32x8xf32>
    %transposed_11 = linalg.transpose ins(%collapsed_6 : tensor<8x4x32xf32>) outs(%11 : tensor<4x32x8xf32>) permutation = [1, 2, 0] 
    %12 = tensor.empty() : tensor<4x8x8xf32>
    %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<4x8x8xf32>) -> tensor<4x8x8xf32>
    %14 = linalg.batch_matmul ins(%10, %transposed_11 : tensor<4x8x32xf32>, tensor<4x32x8xf32>) outs(%13 : tensor<4x8x8xf32>) -> tensor<4x8x8xf32>
    %15 = tensor.empty() : tensor<4x8xi64>
    %16 = linalg.fill ins(%c0_i64 : i64) outs(%15 : tensor<4x8xi64>) -> tensor<4x8xi64>
    %17 = tensor.empty() : tensor<4x8xf32>
    %18 = linalg.fill ins(%cst_0 : f32) outs(%17 : tensor<4x8xf32>) -> tensor<4x8xf32>
    %19:2 = linalg.generic {indexing_maps = [#map1, #map3, #map3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%14 : tensor<4x8x8xf32>) outs(%18, %16 : tensor<4x8xf32>, tensor<4x8xi64>) {
    ^bb0(%in: f32, %out: f32, %out_18: i64):
      %32 = linalg.index 2 : index
      %33 = arith.index_cast %32 : index to i64
      %34 = arith.maximumf %in, %out : f32
      %35 = arith.cmpf ogt, %in, %out : f32
      %36 = arith.select %35, %33, %out_18 : i64
      linalg.yield %34, %36 : f32, i64
    } -> (tensor<4x8xf32>, tensor<4x8xi64>)
    %expanded_12 = tensor.expand_shape %19#0 [[0], [1, 2]] output_shape [4, 8, 1] : tensor<4x8xf32> into tensor<4x8x1xf32>
    %20 = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%14, %expanded_12 : tensor<4x8x8xf32>, tensor<4x8x1xf32>) outs(%12 : tensor<4x8x8xf32>) {
    ^bb0(%in: f32, %in_18: f32, %out: f32):
      %32 = arith.subf %in, %in_18 : f32
      linalg.yield %32 : f32
    } -> tensor<4x8x8xf32>
    %21 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%20 : tensor<4x8x8xf32>) outs(%12 : tensor<4x8x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %32 = math.exp %in : f32
      linalg.yield %32 : f32
    } -> tensor<4x8x8xf32>
    %22 = tensor.empty() : tensor<4x8x1xf32>
    %23 = linalg.fill ins(%cst : f32) outs(%22 : tensor<4x8x1xf32>) -> tensor<4x8x1xf32>
    %24 = linalg.generic {indexing_maps = [#map1, #map4], iterator_types = ["parallel", "parallel", "reduction"]} ins(%21 : tensor<4x8x8xf32>) outs(%23 : tensor<4x8x1xf32>) {
    ^bb0(%in: f32, %out: f32):
      %32 = arith.addf %in, %out : f32
      linalg.yield %32 : f32
    } -> tensor<4x8x1xf32>
    %25 = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%21, %24 : tensor<4x8x8xf32>, tensor<4x8x1xf32>) outs(%12 : tensor<4x8x8xf32>) {
    ^bb0(%in: f32, %in_18: f32, %out: f32):
      %32 = arith.divf %in, %in_18 : f32
      linalg.yield %32 : f32
    } -> tensor<4x8x8xf32>
    %26 = linalg.fill ins(%cst : f32) outs(%9 : tensor<4x8x32xf32>) -> tensor<4x8x32xf32>
    %27 = linalg.batch_matmul ins(%25, %transposed_10 : tensor<4x8x8xf32>, tensor<4x8x32xf32>) outs(%26 : tensor<4x8x32xf32>) -> tensor<4x8x32xf32>
    %transposed_13 = linalg.transpose ins(%27 : tensor<4x8x32xf32>) outs(%0 : tensor<8x4x32xf32>) permutation = [1, 0, 2] 
    %collapsed_14 = tensor.collapse_shape %transposed_13 [[0, 1], [2]] : tensor<8x4x32xf32> into tensor<32x32xf32>
    %28 = tensor.empty() : tensor<32x32xf32>
    %transposed_15 = linalg.transpose ins(%arg3 : tensor<32x32xf32>) outs(%28 : tensor<32x32xf32>) permutation = [1, 0] 
    %29 = linalg.fill ins(%cst : f32) outs(%28 : tensor<32x32xf32>) -> tensor<32x32xf32>
    %30 = linalg.matmul ins(%collapsed_14, %transposed_15 : tensor<32x32xf32>, tensor<32x32xf32>) outs(%29 : tensor<32x32xf32>) -> tensor<32x32xf32>
    %31 = linalg.generic {indexing_maps = [#map5, #map6, #map5], iterator_types = ["parallel", "parallel"]} ins(%30, %arg4 : tensor<32x32xf32>, tensor<32xf32>) outs(%28 : tensor<32x32xf32>) {
    ^bb0(%in: f32, %in_18: f32, %out: f32):
      %32 = arith.addf %in, %in_18 : f32
      linalg.yield %32 : f32
    } -> tensor<32x32xf32>
    %expanded_16 = tensor.expand_shape %31 [[0, 1], [2]] output_shape [8, 4, 32] : tensor<32x32xf32> into tensor<8x4x32xf32>
    %transposed_17 = linalg.transpose ins(%expanded_16 : tensor<8x4x32xf32>) outs(%9 : tensor<4x8x32xf32>) permutation = [1, 0, 2] 
    return %transposed_17 : tensor<4x8x32xf32>
  }
}
)",
        "GraphModule",
        {},
        []() -> TensorF32 {
            return TensorF32::empty({4, 8, 32});
        },
        TensorF32::randn({4, 8, 32}),
        TensorF32::zeros({96}),
        TensorF32::rand({96, 32}, -a, a),
        TensorF32::rand({32, 32}, -b, b),
        TensorF32::zeros({32})
    );
}

TEST(AttentionTest, SelfAttention16h256d) {
    const float a = sqrtf(6.0f / (256.0f + 768.0f));
    const float b = sqrtf(1.0f / 256.0f);
    check<TensorF32, TensorF32, TensorF32, TensorF32, TensorF32, TensorF32>(
        R"(
#map = affine_map<(d0, d1, d2) -> (d1, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d2)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1)>
#map4 = affine_map<(d0, d1, d2) -> (d0, d1, 0)>
#map5 = affine_map<(d0, d1) -> (d0, d1)>
#map6 = affine_map<(d0, d1) -> (d1)>
module {
  func.func @GraphModule(%arg0: tensor<1x16x256xf32>, %arg1: tensor<768xf32>, %arg2: tensor<768x256xf32>, %arg3: tensor<256x256xf32>, %arg4: tensor<256xf32>) -> tensor<1x16x256xf32> {
    %c0_i64 = arith.constant 0 : i64
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant 0xFF800000 : f32
    %cst_1 = arith.constant 2.500000e-01 : f32
    %0 = tensor.empty() : tensor<16x1x256xf32>
    %transposed = linalg.transpose ins(%arg0 : tensor<1x16x256xf32>) outs(%0 : tensor<16x1x256xf32>) permutation = [1, 0, 2] 
    %1 = tensor.empty() : tensor<256x768xf32>
    %transposed_2 = linalg.transpose ins(%arg2 : tensor<768x256xf32>) outs(%1 : tensor<256x768xf32>) permutation = [1, 0] 
    %2 = tensor.empty() : tensor<16x256x768xf32>
    %3 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_2 : tensor<256x768xf32>) outs(%2 : tensor<16x256x768xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<16x256x768xf32>
    %4 = tensor.empty() : tensor<16x1x768xf32>
    %5 = linalg.fill ins(%cst : f32) outs(%4 : tensor<16x1x768xf32>) -> tensor<16x1x768xf32>
    %6 = linalg.batch_matmul ins(%transposed, %3 : tensor<16x1x256xf32>, tensor<16x256x768xf32>) outs(%5 : tensor<16x1x768xf32>) -> tensor<16x1x768xf32>
    %7 = linalg.generic {indexing_maps = [#map1, #map2, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%6, %arg1 : tensor<16x1x768xf32>, tensor<768xf32>) outs(%4 : tensor<16x1x768xf32>) {
    ^bb0(%in: f32, %in_21: f32, %out: f32):
      %31 = arith.addf %in, %in_21 : f32
      linalg.yield %31 : f32
    } -> tensor<16x1x768xf32>
    %expanded = tensor.expand_shape %7 [[0, 1], [2], [3, 4]] output_shape [1, 16, 1, 3, 256] : tensor<16x1x768xf32> into tensor<1x16x1x3x256xf32>
    %8 = tensor.empty() : tensor<3x16x1x1x256xf32>
    %transposed_3 = linalg.transpose ins(%expanded : tensor<1x16x1x3x256xf32>) outs(%8 : tensor<3x16x1x1x256xf32>) permutation = [3, 1, 2, 0, 4] 
    %collapsed = tensor.collapse_shape %transposed_3 [[0], [1], [2, 3], [4]] : tensor<3x16x1x1x256xf32> into tensor<3x16x1x256xf32>
    %extracted_slice = tensor.extract_slice %collapsed[0, 0, 0, 0] [1, 16, 1, 256] [1, 1, 1, 1] : tensor<3x16x1x256xf32> to tensor<1x16x1x256xf32>
    %extracted_slice_4 = tensor.extract_slice %collapsed[1, 0, 0, 0] [1, 16, 1, 256] [1, 1, 1, 1] : tensor<3x16x1x256xf32> to tensor<1x16x1x256xf32>
    %extracted_slice_5 = tensor.extract_slice %collapsed[2, 0, 0, 0] [1, 16, 1, 256] [1, 1, 1, 1] : tensor<3x16x1x256xf32> to tensor<1x16x1x256xf32>
    %collapsed_6 = tensor.collapse_shape %extracted_slice [[0, 1], [2, 3]] : tensor<1x16x1x256xf32> into tensor<16x256xf32>
    %expanded_7 = tensor.expand_shape %collapsed_6 [[0], [1, 2]] output_shape [16, 16, 16] : tensor<16x256xf32> into tensor<16x16x16xf32>
    %9 = tensor.empty() : tensor<16x16x16xf32>
    %transposed_8 = linalg.transpose ins(%expanded_7 : tensor<16x16x16xf32>) outs(%9 : tensor<16x16x16xf32>) permutation = [1, 0, 2] 
    %collapsed_9 = tensor.collapse_shape %extracted_slice_4 [[0, 1], [2, 3]] : tensor<1x16x1x256xf32> into tensor<16x256xf32>
    %expanded_10 = tensor.expand_shape %collapsed_9 [[0], [1, 2]] output_shape [16, 16, 16] : tensor<16x256xf32> into tensor<16x16x16xf32>
    %collapsed_11 = tensor.collapse_shape %extracted_slice_5 [[0, 1], [2, 3]] : tensor<1x16x1x256xf32> into tensor<16x256xf32>
    %expanded_12 = tensor.expand_shape %collapsed_11 [[0], [1, 2]] output_shape [16, 16, 16] : tensor<16x256xf32> into tensor<16x16x16xf32>
    %transposed_13 = linalg.transpose ins(%expanded_12 : tensor<16x16x16xf32>) outs(%9 : tensor<16x16x16xf32>) permutation = [1, 0, 2] 
    %10 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_8 : tensor<16x16x16xf32>) outs(%9 : tensor<16x16x16xf32>) {
    ^bb0(%in: f32, %out: f32):
      %31 = arith.mulf %in, %cst_1 : f32
      linalg.yield %31 : f32
    } -> tensor<16x16x16xf32>
    %transposed_14 = linalg.transpose ins(%expanded_10 : tensor<16x16x16xf32>) outs(%9 : tensor<16x16x16xf32>) permutation = [1, 2, 0] 
    %11 = linalg.fill ins(%cst : f32) outs(%9 : tensor<16x16x16xf32>) -> tensor<16x16x16xf32>
    %12 = linalg.batch_matmul ins(%10, %transposed_14 : tensor<16x16x16xf32>, tensor<16x16x16xf32>) outs(%11 : tensor<16x16x16xf32>) -> tensor<16x16x16xf32>
    %13 = tensor.empty() : tensor<16x16xi64>
    %14 = linalg.fill ins(%c0_i64 : i64) outs(%13 : tensor<16x16xi64>) -> tensor<16x16xi64>
    %15 = tensor.empty() : tensor<16x16xf32>
    %16 = linalg.fill ins(%cst_0 : f32) outs(%15 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %17:2 = linalg.generic {indexing_maps = [#map1, #map3, #map3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%12 : tensor<16x16x16xf32>) outs(%16, %14 : tensor<16x16xf32>, tensor<16x16xi64>) {
    ^bb0(%in: f32, %out: f32, %out_21: i64):
      %31 = linalg.index 2 : index
      %32 = arith.index_cast %31 : index to i64
      %33 = arith.maximumf %in, %out : f32
      %34 = arith.cmpf ogt, %in, %out : f32
      %35 = arith.select %34, %32, %out_21 : i64
      linalg.yield %33, %35 : f32, i64
    } -> (tensor<16x16xf32>, tensor<16x16xi64>)
    %expanded_15 = tensor.expand_shape %17#0 [[0], [1, 2]] output_shape [16, 16, 1] : tensor<16x16xf32> into tensor<16x16x1xf32>
    %18 = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%12, %expanded_15 : tensor<16x16x16xf32>, tensor<16x16x1xf32>) outs(%9 : tensor<16x16x16xf32>) {
    ^bb0(%in: f32, %in_21: f32, %out: f32):
      %31 = arith.subf %in, %in_21 : f32
      linalg.yield %31 : f32
    } -> tensor<16x16x16xf32>
    %19 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%18 : tensor<16x16x16xf32>) outs(%9 : tensor<16x16x16xf32>) {
    ^bb0(%in: f32, %out: f32):
      %31 = math.exp %in : f32
      linalg.yield %31 : f32
    } -> tensor<16x16x16xf32>
    %20 = tensor.empty() : tensor<16x16x1xf32>
    %21 = linalg.fill ins(%cst : f32) outs(%20 : tensor<16x16x1xf32>) -> tensor<16x16x1xf32>
    %22 = linalg.generic {indexing_maps = [#map1, #map4], iterator_types = ["parallel", "parallel", "reduction"]} ins(%19 : tensor<16x16x16xf32>) outs(%21 : tensor<16x16x1xf32>) {
    ^bb0(%in: f32, %out: f32):
      %31 = arith.addf %in, %out : f32
      linalg.yield %31 : f32
    } -> tensor<16x16x1xf32>
    %23 = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%19, %22 : tensor<16x16x16xf32>, tensor<16x16x1xf32>) outs(%9 : tensor<16x16x16xf32>) {
    ^bb0(%in: f32, %in_21: f32, %out: f32):
      %31 = arith.divf %in, %in_21 : f32
      linalg.yield %31 : f32
    } -> tensor<16x16x16xf32>
    %24 = linalg.batch_matmul ins(%23, %transposed_13 : tensor<16x16x16xf32>, tensor<16x16x16xf32>) outs(%11 : tensor<16x16x16xf32>) -> tensor<16x16x16xf32>
    %transposed_16 = linalg.transpose ins(%24 : tensor<16x16x16xf32>) outs(%9 : tensor<16x16x16xf32>) permutation = [1, 0, 2] 
    %collapsed_17 = tensor.collapse_shape %transposed_16 [[0], [1, 2]] : tensor<16x16x16xf32> into tensor<16x256xf32>
    %25 = tensor.empty() : tensor<256x256xf32>
    %transposed_18 = linalg.transpose ins(%arg3 : tensor<256x256xf32>) outs(%25 : tensor<256x256xf32>) permutation = [1, 0] 
    %26 = tensor.empty() : tensor<16x256xf32>
    %27 = linalg.fill ins(%cst : f32) outs(%26 : tensor<16x256xf32>) -> tensor<16x256xf32>
    %28 = linalg.matmul ins(%collapsed_17, %transposed_18 : tensor<16x256xf32>, tensor<256x256xf32>) outs(%27 : tensor<16x256xf32>) -> tensor<16x256xf32>
    %29 = linalg.generic {indexing_maps = [#map5, #map6, #map5], iterator_types = ["parallel", "parallel"]} ins(%28, %arg4 : tensor<16x256xf32>, tensor<256xf32>) outs(%26 : tensor<16x256xf32>) {
    ^bb0(%in: f32, %in_21: f32, %out: f32):
      %31 = arith.addf %in, %in_21 : f32
      linalg.yield %31 : f32
    } -> tensor<16x256xf32>
    %expanded_19 = tensor.expand_shape %29 [[0], [1, 2]] output_shape [16, 1, 256] : tensor<16x256xf32> into tensor<16x1x256xf32>
    %30 = tensor.empty() : tensor<1x16x256xf32>
    %transposed_20 = linalg.transpose ins(%expanded_19 : tensor<16x1x256xf32>) outs(%30 : tensor<1x16x256xf32>) permutation = [1, 0, 2] 
    return %transposed_20 : tensor<1x16x256xf32>
  }
}
)",
        "GraphModule",
        {},
        []() -> TensorF32 {
            return TensorF32::empty({1, 16, 256});
        },
        TensorF32::randn({1, 16, 256}),
        TensorF32::zeros({768}),
        TensorF32::rand({768, 256}, -a, a),
        TensorF32::rand({256, 256}, -b, b),
        TensorF32::zeros({256})
    );
}

TEST(AttentionTest, SelfAttentionSeqFirstConst) {
    check<TensorF32, TensorF32>(
        R"(
#map = affine_map<(d0, d1, d2) -> (d1, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d2)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1)>
#map4 = affine_map<(d0, d1, d2) -> (d0, d1, 0)>
#map5 = affine_map<(d0, d1) -> (d0, d1)>
#map6 = affine_map<(d0, d1) -> (d1)>
module {
  func.func @SelfAttnSeqFirstCompile(%arg0: tensor<8x2x16xf32>) -> tensor<8x2x16xf32> {
    %c0_i64 = arith.constant 0 : i64
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant 0xFF800000 : f32
    %cst_1 = arith.constant dense_resource<torch_tensor_16_torch.float32> : tensor<16xf32>
    %cst_2 = arith.constant dense_resource<torch_tensor_16_16_torch.float32> : tensor<16x16xf32>
    %cst_3 = arith.constant dense_resource<torch_tensor_48_16_torch.float32> : tensor<48x16xf32>
    %cst_4 = arith.constant dense_resource<torch_tensor_48_torch.float32> : tensor<48xf32>
    %cst_5 = arith.constant 5.000000e-01 : f32
    %0 = tensor.empty() : tensor<16x48xf32>
    %transposed = linalg.transpose ins(%cst_3 : tensor<48x16xf32>) outs(%0 : tensor<16x48xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<8x16x48xf32>
    %2 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed : tensor<16x48xf32>) outs(%1 : tensor<8x16x48xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<8x16x48xf32>
    %3 = tensor.empty() : tensor<8x2x48xf32>
    %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<8x2x48xf32>) -> tensor<8x2x48xf32>
    %5 = linalg.batch_matmul ins(%arg0, %2 : tensor<8x2x16xf32>, tensor<8x16x48xf32>) outs(%4 : tensor<8x2x48xf32>) -> tensor<8x2x48xf32>
    %6 = linalg.generic {indexing_maps = [#map1, #map2, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%5, %cst_4 : tensor<8x2x48xf32>, tensor<48xf32>) outs(%3 : tensor<8x2x48xf32>) {
    ^bb0(%in: f32, %in_24: f32, %out: f32):
      %31 = arith.addf %in, %in_24 : f32
      linalg.yield %31 : f32
    } -> tensor<8x2x48xf32>
    %expanded = tensor.expand_shape %6 [[0, 1], [2], [3, 4]] output_shape [1, 8, 2, 3, 16] : tensor<8x2x48xf32> into tensor<1x8x2x3x16xf32>
    %7 = tensor.empty() : tensor<3x8x2x1x16xf32>
    %transposed_6 = linalg.transpose ins(%expanded : tensor<1x8x2x3x16xf32>) outs(%7 : tensor<3x8x2x1x16xf32>) permutation = [3, 1, 2, 0, 4] 
    %collapsed = tensor.collapse_shape %transposed_6 [[0], [1], [2, 3], [4]] : tensor<3x8x2x1x16xf32> into tensor<3x8x2x16xf32>
    %extracted_slice = tensor.extract_slice %collapsed[0, 0, 0, 0] [1, 8, 2, 16] [1, 1, 1, 1] : tensor<3x8x2x16xf32> to tensor<1x8x2x16xf32>
    %extracted_slice_7 = tensor.extract_slice %collapsed[1, 0, 0, 0] [1, 8, 2, 16] [1, 1, 1, 1] : tensor<3x8x2x16xf32> to tensor<1x8x2x16xf32>
    %extracted_slice_8 = tensor.extract_slice %collapsed[2, 0, 0, 0] [1, 8, 2, 16] [1, 1, 1, 1] : tensor<3x8x2x16xf32> to tensor<1x8x2x16xf32>
    %collapsed_9 = tensor.collapse_shape %extracted_slice [[0, 1], [2, 3]] : tensor<1x8x2x16xf32> into tensor<8x32xf32>
    %expanded_10 = tensor.expand_shape %collapsed_9 [[0], [1, 2]] output_shape [8, 8, 4] : tensor<8x32xf32> into tensor<8x8x4xf32>
    %8 = tensor.empty() : tensor<8x8x4xf32>
    %transposed_11 = linalg.transpose ins(%expanded_10 : tensor<8x8x4xf32>) outs(%8 : tensor<8x8x4xf32>) permutation = [1, 0, 2] 
    %collapsed_12 = tensor.collapse_shape %extracted_slice_7 [[0, 1], [2, 3]] : tensor<1x8x2x16xf32> into tensor<8x32xf32>
    %expanded_13 = tensor.expand_shape %collapsed_12 [[0], [1, 2]] output_shape [8, 8, 4] : tensor<8x32xf32> into tensor<8x8x4xf32>
    %collapsed_14 = tensor.collapse_shape %extracted_slice_8 [[0, 1], [2, 3]] : tensor<1x8x2x16xf32> into tensor<8x32xf32>
    %expanded_15 = tensor.expand_shape %collapsed_14 [[0], [1, 2]] output_shape [8, 8, 4] : tensor<8x32xf32> into tensor<8x8x4xf32>
    %transposed_16 = linalg.transpose ins(%expanded_15 : tensor<8x8x4xf32>) outs(%8 : tensor<8x8x4xf32>) permutation = [1, 0, 2] 
    %9 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_11 : tensor<8x8x4xf32>) outs(%8 : tensor<8x8x4xf32>) {
    ^bb0(%in: f32, %out: f32):
      %31 = arith.mulf %in, %cst_5 : f32
      linalg.yield %31 : f32
    } -> tensor<8x8x4xf32>
    %10 = tensor.empty() : tensor<8x4x8xf32>
    %transposed_17 = linalg.transpose ins(%expanded_13 : tensor<8x8x4xf32>) outs(%10 : tensor<8x4x8xf32>) permutation = [1, 2, 0] 
    %11 = tensor.empty() : tensor<8x8x8xf32>
    %12 = linalg.fill ins(%cst : f32) outs(%11 : tensor<8x8x8xf32>) -> tensor<8x8x8xf32>
    %13 = linalg.batch_matmul ins(%9, %transposed_17 : tensor<8x8x4xf32>, tensor<8x4x8xf32>) outs(%12 : tensor<8x8x8xf32>) -> tensor<8x8x8xf32>
    %14 = tensor.empty() : tensor<8x8xi64>
    %15 = linalg.fill ins(%c0_i64 : i64) outs(%14 : tensor<8x8xi64>) -> tensor<8x8xi64>
    %16 = tensor.empty() : tensor<8x8xf32>
    %17 = linalg.fill ins(%cst_0 : f32) outs(%16 : tensor<8x8xf32>) -> tensor<8x8xf32>
    %18:2 = linalg.generic {indexing_maps = [#map1, #map3, #map3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%13 : tensor<8x8x8xf32>) outs(%17, %15 : tensor<8x8xf32>, tensor<8x8xi64>) {
    ^bb0(%in: f32, %out: f32, %out_24: i64):
      %31 = linalg.index 2 : index
      %32 = arith.index_cast %31 : index to i64
      %33 = arith.maximumf %in, %out : f32
      %34 = arith.cmpf ogt, %in, %out : f32
      %35 = arith.select %34, %32, %out_24 : i64
      linalg.yield %33, %35 : f32, i64
    } -> (tensor<8x8xf32>, tensor<8x8xi64>)
    %expanded_18 = tensor.expand_shape %18#0 [[0], [1, 2]] output_shape [8, 8, 1] : tensor<8x8xf32> into tensor<8x8x1xf32>
    %19 = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%13, %expanded_18 : tensor<8x8x8xf32>, tensor<8x8x1xf32>) outs(%11 : tensor<8x8x8xf32>) {
    ^bb0(%in: f32, %in_24: f32, %out: f32):
      %31 = arith.subf %in, %in_24 : f32
      linalg.yield %31 : f32
    } -> tensor<8x8x8xf32>
    %20 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%19 : tensor<8x8x8xf32>) outs(%11 : tensor<8x8x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %31 = math.exp %in : f32
      linalg.yield %31 : f32
    } -> tensor<8x8x8xf32>
    %21 = tensor.empty() : tensor<8x8x1xf32>
    %22 = linalg.fill ins(%cst : f32) outs(%21 : tensor<8x8x1xf32>) -> tensor<8x8x1xf32>
    %23 = linalg.generic {indexing_maps = [#map1, #map4], iterator_types = ["parallel", "parallel", "reduction"]} ins(%20 : tensor<8x8x8xf32>) outs(%22 : tensor<8x8x1xf32>) {
    ^bb0(%in: f32, %out: f32):
      %31 = arith.addf %in, %out : f32
      linalg.yield %31 : f32
    } -> tensor<8x8x1xf32>
    %24 = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%20, %23 : tensor<8x8x8xf32>, tensor<8x8x1xf32>) outs(%11 : tensor<8x8x8xf32>) {
    ^bb0(%in: f32, %in_24: f32, %out: f32):
      %31 = arith.divf %in, %in_24 : f32
      linalg.yield %31 : f32
    } -> tensor<8x8x8xf32>
    %25 = linalg.fill ins(%cst : f32) outs(%8 : tensor<8x8x4xf32>) -> tensor<8x8x4xf32>
    %26 = linalg.batch_matmul ins(%24, %transposed_16 : tensor<8x8x8xf32>, tensor<8x8x4xf32>) outs(%25 : tensor<8x8x4xf32>) -> tensor<8x8x4xf32>
    %transposed_19 = linalg.transpose ins(%26 : tensor<8x8x4xf32>) outs(%8 : tensor<8x8x4xf32>) permutation = [1, 0, 2] 
    %collapsed_20 = tensor.collapse_shape %transposed_19 [[0, 1, 2]] : tensor<8x8x4xf32> into tensor<256xf32>
    %expanded_21 = tensor.expand_shape %collapsed_20 [[0, 1]] output_shape [16, 16] : tensor<256xf32> into tensor<16x16xf32>
    %27 = tensor.empty() : tensor<16x16xf32>
    %transposed_22 = linalg.transpose ins(%cst_2 : tensor<16x16xf32>) outs(%27 : tensor<16x16xf32>) permutation = [1, 0] 
    %28 = linalg.fill ins(%cst : f32) outs(%27 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %29 = linalg.matmul ins(%expanded_21, %transposed_22 : tensor<16x16xf32>, tensor<16x16xf32>) outs(%28 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %30 = linalg.generic {indexing_maps = [#map5, #map6, #map5], iterator_types = ["parallel", "parallel"]} ins(%29, %cst_1 : tensor<16x16xf32>, tensor<16xf32>) outs(%27 : tensor<16x16xf32>) {
    ^bb0(%in: f32, %in_24: f32, %out: f32):
      %31 = arith.addf %in, %in_24 : f32
      linalg.yield %31 : f32
    } -> tensor<16x16xf32>
    %expanded_23 = tensor.expand_shape %30 [[0, 1], [2]] output_shape [8, 2, 16] : tensor<16x16xf32> into tensor<8x2x16xf32>
    return %expanded_23 : tensor<8x2x16xf32>
  }
}

{-#
  dialect_resources: {
    builtin: {
      torch_tensor_16_torch.float32: "0x0400000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
      torch_tensor_16_16_torch.float32: "0x04000000C0CF1B3E402DEB3C0012B5BB26E86DBEB016E13D6429083EBE92613E587F613ED2F5643E40C2A8BBEC6D8FBD60B7613C480FB13D8831363E264E6C3EC08AE7BD1CE728BEA825043E4C9ECBBD22CB2F3E28F621BD4EA44FBEC4D89DBD1EC2523E007571BC18FE6F3E2AB2593E28795FBD804E993B882EEFBD605480BD74DFE43DB0F1CB3D10C3343E38EF5D3D60381B3C22397C3EE63E1D3E8618253E64D9013EAC9AB73D20D4BDBDA076063EA05FAC3D4C77A4BD34159EBD584083BD7883443DC4ED433E0E5B26BE90DC87BCC4E297BD5E54283E1220503EE0084FBC3AF547BE5062343EA83D3F3EF0F8ADBC00FBB7BD4C55BDBDA051583C08F2913DAA08453E0015FF3AA060D8BCA0B4F93C3065D3BC40DBE73C808863BB88F85F3E1CF5AABD1C88C73DC0F3773DF248683EBA98643E0C249CBD48D13EBEE062923CF0867F3EDEB91EBEC699363E30A87C3EA8B6FEBD2878F03DB84B90BD98AAB93D84002F3E620D66BEA2F6593E02AB473E2432A93DC80698BD1219393EE00C293E04A7D0BDD4414F3E18D3263E003FC2BA408B463C86F26F3E18D6403D3AA26E3E60CEF9BCD29B0C3E0021083BDAA7403EB0311EBEB815AF3D269E0B3EF83B6B3ED84F6DBE1838A33D00ADDE3AECFBFABD66297BBEF0DFD33CC08475BDAAA464BE34AC57BE001C4C3A2067BC3CBCC8583EF09B433EEC7D303E0C7A573EDEFA30BEB87CB3BDF0521EBEAC542EBE38D00BBE40D1273CC8481A3E449128BE62FE40BEA44CE63D5A8101BED0F36BBD84FDC53DC050E3BDA05680BDC47AC93D9030C9BD90F66BBD38200C3D5AD922BE883330BE9C8A75BEC06E1ABC5E66293EE65B413EC038FDBBD8752D3E44958B3D30CEB3BD24DB51BE9C142E3E009ED83B9825F6BDEECE353E148B68BED07E9C3D506E7CBD6043133E340884BDE43C253E8CA602BEC01D543D982E42BEB0E40BBD18EA323E2EB64DBEE81AB63D000E84BC5416213E045AAC3D48F713BEB0B9AC3C58DE213DF01E94BC981D503E409B1E3C82D535BE3C99393E1C3563BE54E4753ED8F9233D80B1BC3BE8B70CBDEE7B5BBE4CF012BED8F44A3D00E863BED00B4A3D5E3A343E00C0ADB87C75993DF0226E3EFA872BBE845B93BD2455673E68EE743D30C6303D5AA340BE165E353E389CAFBDB24F56BE302D283DBC8339BE782745BD80362BBBF0783B3E6261633E244473BE3832743E00A34D3C00EF55BD8439843DA458763E54095BBE901BA6BC8009E8BB00DE683A140F433EF8C2FB3DAC0AF13D02463D3E5001513E30F0033EF09E7A3EC05290BDB8A334BD00FBEEBD6C6E8FBDC018A3BCC069333D9CEE99BDFC4143BEA07D6ABC64F0793EEC96A03D5891293D7A9354BEC61E323E5C1173BEC019193DCE0524BE4CB9693EB02954BDFA9D51BE64EFFA3D584263BEA48119BEC0522E3C8828FA3D9E4A213E",
      torch_tensor_48_16_torch.float32: "0x040000004CE83E3D32993C3E92AFAA3D1EDAEABB1CC946BEE9549CBE8F237DBEBAC4883E9907903D7B57383E0F8D7C3E86858B3DE8419B3E336B07BE216774BD0BB21DBD141699BCD94513BEFF76853DFA8596BD242A94BD2922DDBA9E9096BDB697393E02CD88BE4B8CC63D99D383BE9E2E60BE26C51E3C1C9078BE36937BBE83F41C3D3B2F2C3E35A2E53DEAC8733E88E955BE6CC90D3DABA60D3E1DE316BECFAC4BBEC51C5A3E96A649BE0C2F3E3EE71B5FBE8F95E93D8F6E943EDEF7583C0DEE303DE8FE813E0F9703BEFD4012BD9C60293EA29A3F3E542B5F3DB9B59A3C92950EBE980D543CEF91213D4FF4F9BD694343BEB69C99BE612B1EBE870398BEA00004BE06DAC4BD2B24D73C757499BE77D19B3D5B58743DC36C70BE86ABF8BD2FAECC3DC8694BBE6A5B43BEA648353D8925113C2F77123E962E083E2A83CA3D3AE4C6BD63C055BE4E9F173EC59475BE89301EBE51F7FB3D13DFBCBD0E3FF03D9B7A073EA13F92BE0B325D3D75E698BEDD0753BE8129E8BCE2D396BE29FF79BD8D1704BE742F1D3DB08B873EBA7D0B3E93E38C3E645A273E283191BEDCD95BBEB27D523E5B343ABE718786BE63D2C43CD57E37BEDB63ADBDCD083FBE0A1E09BEA5C0683DFA4C8E3ECB406ABD4772173E45C0693C1ED98F3E87EAA2BDB37BF63D6097D23D65FB6BBE5B8B653E4412C33DF43D563EA8B714BDF4AD2FBE9B9CDEBC1B3ABD3D873345BCE5A8653EE45597BE6213BCBD1994D93D5F890FBED3167D3E0E0B30BE7E10203EAC1A363E343F8A3EF8A51F3D0A548A3E659B8BBD60661B3E9191CD3D9BFF703C6FC689BE499159BE7F480A3E785193BEA3EE98BE037B123E47BF243E7138DABCDEAEE8BD06F81EBE26D25ABCF0C4793E5E8CF4BCED421BBE825E773DEF79853EFAF26C3E28366EBEB97B4EBEBD4E2BBE241507BE5DE40ABE0F49623CDD3E573E98B0963E64A6253E4DF67BBD0583F1BD987125BD4DF6F9BD01C8D6BC1D43883E12E104BE649A07BE14A841BE711599BEEC0449BE4EE1A63D847C7F3ECCF87CBDB0209A3CEB560CBE9DDE06BEA7E1663E8E4AD53D82D3453C4EAC5A3E316971BE369F503EF2B08A3EE7797D3E3D5508BE7AEFABBD24256F3E8AB6503E29178B3E95ABF83D7455A63DBE22F73D42A31CBE42F82ABED2A7C73DBF0898BE6CB0123EE14BDF3D288FB2BD2B94C53D1D98843B4B5B03BE9B5E063E991439BE4E44E7BD3802BC3DC2EE853E30685BBE0C2E813DFABE82BD635E65BEF6998A3E5C3616BEAC1340BDFFE6113EB71720BEC69C0EBE9A8743BEEF7A893E051495BE315785BD09A78C3E6B87A0BD9D13C0BD143283BEE772EB3DE3B85ABD4DBA8D3E689C1A3EDC9359BE08647C3CF8DBC9BD65588EBE5E866EBEF7D194BE943F6CBEB466263E26F034BE47DDDB3D1ED7FABD0362623D96823CBD9D7972BEC73054BE5F118D3E1C50CABD4CEB7E3E8A163D3E1115393EF835313D4B168DBE8D728B3E4A11953CB701793DFC517FBEFD9A5D3E948562BEEA7783BD7528993E6B52EC3BF0452D3E9A512FBE223C3A3E1C8735BC1E65D73D83C9FC3DE2E3C8BCEB88213EEA3BA7BDFE1A0F3D4F7486BD46A16E3E39CE883EFCC5513E538F78BE7E63B1BD0421523D77A29CBEA08D9F3DC11DA33C1BE00C3D8956143EEEBFBB3DF8D80D3E8F766C3E3378AB3DBA0C83BE29C3BBBD19348D3D21DBB23DFD53573E402E683E7A95F0BDB9058DBE2E30363EA245943ED1669DBDA5F759BEC3BB30BD1E664F3ED7665ABE1DC39C3EF97A723ED56C96BD650155BEC48BCB3CA011883E6A73863EDABAC23DAF74EDBC63A570BEB52A92BEC20C033EEDB6BC3D5153CBBD4598433E35AF43BDFB85D4BDB78B223EC9DE4E3EDC0FFB3CA17B233E1DDA203E0099983E6EB0743EDD49863E83FC4FBED48355BD0A3690BDE08A70BD9A1C633EFB37373E64B137BE038A5BBC8546B13D2B18963E689078BECA743DBEB8FD83BD4D4308BD35C7E83DD401153EE15115BEBC9143BBD3EF1C3E7F3EBC3D05AD033E497B3E3EFF1C4D3E7E2BA13DD3D795BE39FC8CBE89F40CBED9DFD0BD05E21FBE0F16FBBC65863ABE6A51383ED641A2BD3E8A26BE52D9323E72541B3ECB9918BE9FBE413ED2393FBC94D962BE082E5BBE2C95F4BD838521BE1899C8BC609E16BEC4CC1FBE4A0FD7BD987E073ECE91AD3DF975823EDF3CB83D72302EBE74CC0D3E1E4CACBDB2D709BD7FB58EBECF0D8CBEAE8E693E7485393EC577C9BDD8937DBE97FB883E52508CBE1C3F4F3D44889A3E5466943E3F90B0BD03F4A93D411B31BE48BD143E9FB1533D47378BBED9496F3E7CD7883EA3B9C5BC282A243EAA049CBE52564CBE4074D1BDAE7591BC11B7833ED26AA93C59F3943ECDF15B3E01C9763ECAFB24BD047E5F3EBF45003D79461B3C1C3B36BE0130C53D250F393E007F40BEE05BA9BD5F9F2E3E509F2DBEEE85783ED33545BB0B1428BEC8C056BEF3721FBE989D63BE42C9D7BDC12D11BE16E3F73CE4289DBD02E171BEFEF186BE31CD8CBEC8F8E93D31C0143D9799413EEB7B0DBD6E6A93BDFB26113E9679ACBB8CA11DBD6681EE3DCFD3D03CB2528CBEF5019CBEB9D3533D24C290BD6BF2E83DB55FE53D1ABD843EB312813EAC619A3E794B0ABDBB260CBEA13BC03C86DA153E9285A33D2B92833D49558C3E2F6AC9BD7D5F503ED38743BEBCC8763E873576BE62539ABE78AC8DBE3456643EAECA1C3EB27F0C3CD9117D3E13E4793E068C2F3E10B9F9BDC9EF4CBB37648ABD0BEE01BEFD15C6BDAF1919BE5D32D3BC41FC953EA7EB183ED2E033BEEEB4663E0DEE613E0D1D81BD7A1E8E3E6E6A95BE7C829A3E9D5155BE3AF9403E82B2913ED91A263EABC1083E01132B3E86CC2C3EF5E98FBE9B9A2BBE92728F3E619A1FBEFC25533EFF5A8C3E597B91BE7A057FBE682E46BE1FF29A3CD3741BBE4DBF95BE5EF6E53DD64218BE10A772388949B63B5A62713C5CFC7CBCFE4D97BE8877B9BD91D5873E30C8403E6FB5993E908077BEE9D170BEE0A864BE8BBD84BC527182BD20091F3ED0B7373EEFBA6ABEEDA467BDFCB094BEBD4564BE8F052C3E3EEB4C3EFB413FBE7A2BEE3CC7FBA53D0DA896BE8EE5153DA7DC8B3C4680903D1B779ABED43A2E3E934D373E194784BEB10BC23DB4007FBE66AB5A3EE45C44BC646D3C3E65EB1D3E9B42913EA2E38BBE215E093E4FE474BEA4B9513DEFD82DBD822DDF3D10FA65BE2EE47FBEACE3B1BD74A6453E4408C03D56A077BCE39F743EF602BABDB931553E54DB993E1321D0BCCFF44BBE9DDE3EBE011E0A3D37E68D3EA7244D3E13318F3D6AA5C03C78608BBE9E9B40BE7F6D3DBEF5F5603E890A2E3CFDF1243E898807BE325EE73B81D45A3E454B1C3DE1C125BE294A6D3D5B4F1C3E0E70E0BDD7CE973EB4BE69BEB1B18CBEB4F95ABEAAD0233E8689B9BDBE1AD4BDB008A9BB81FE923E432857BE32448CBEB3F1B33D6551B73D564393BEEB4DF93D076A8A3E459548BC9B2468BC58CF2B3CAEAA46BD199FB4BD890B853EBD3F00BC22BA133CB95037BE1F2C62BC5EA0B5BD60CB113DA8FC04BD761D95BDF4F16EBEEB03B2BD5DDDC1BDE4E7F7BD0A8D83BEEDF6A0BD9F2004BD4A2576BE0887E1BD9E845F3EEA31553ECB131C3E12AEFE3DF12E403EBEF7423EB5005A3E75A5763E16AC893E6DB6D5BCEA20943EFE725CBE7581523EEE86393E1D242D3EB499203EBB0CB93D2DD6753EA40C463E96AE45BE309944BE1A8E983E11781F3E70464EBE61F340BECFEF583E62D4A23D419096BBD0CF0CBEA6D21B3E5C00383E61B480BEF0DE983E795311BEAA0404BE9F19683E4583B43DE29EDCBD4474973EA88104BE4BAEA53D7E9EE13D47EB493E00618ABDA7B13B3D8A4B71BDB86E643EE26FAEBD3A850C3EB026193D3AE7A53D3FF01ABDDC47F6BD398B03BEBEFA1E3ED8FB253E82EBFF3C90AA293EF1AF9B3EFB34433E0E5D4B3E21AACCBCCA5E083EB0C5B7BD6BA083BEE82E34BE87A51CBE85D15F3E006E66BED6EC313DA7A4153E73E00B3E49A8EEBD0391E83D9047843E79899DBCBF10ABBCECE20EBE3BC745BE2E12163DA2979C3EFFC41BBE358F0CBE3FDD71BECEE199BDD9D588BE578D3C3E8BE3583EA9BA433E2C8E87BEFCAF353C4479803EBD00643C24A976BE69969D3C6148B1BD7781893C2EBE9B3E094E663E3DEC943E8478173E4BE99ABE8467E53D60B87FBE74A097BD7D8F313DC68182BE1A8135BEA06091BE9D0738BD7E0B753E13CE78BEC40767BE06539A3E534E10BEA35884BDE70D77BDC24C2C3ED38FB03B33517B3E7FCE483E8D35683EC82E97BD6DBFCABD5CE90F3D9F2278BE91B1703EC743CFBC",
      torch_tensor_48_torch.float32: "0x04000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    }
  }
#-}
)",
        "SelfAttnSeqFirstCompile",
        {},
        []() -> TensorF32 {
            return TensorF32::empty({8, 2, 16});
        },
        TensorF32::randn({8, 2, 16})
    );
}

TEST(AttentionTest, SelfAttentionSeqFirst) {
    const float a = sqrtf(6.0f / (64.0f + 192.0f));
    const float b = sqrtf(1.0f / 64.0f);
    check<TensorF32, TensorF32, TensorF32, TensorF32, TensorF32, TensorF32>(
        R"(
#map = affine_map<(d0, d1, d2) -> (d1, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d2)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1)>
#map4 = affine_map<(d0, d1, d2) -> (d0, d1, 0)>
#map5 = affine_map<(d0, d1) -> (d0, d1)>
#map6 = affine_map<(d0, d1) -> (d1)>
module {
  func.func @GraphModule(%arg0: tensor<16x2x64xf32>, %arg1: tensor<192xf32>, %arg2: tensor<192x64xf32>, %arg3: tensor<64x64xf32>, %arg4: tensor<64xf32>) -> tensor<16x2x64xf32> {
    %c0_i64 = arith.constant 0 : i64
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant 0xFF800000 : f32
    %cst_1 = arith.constant 0.35355339059327379 : f64
    %0 = tensor.empty() : tensor<64x192xf32>
    %transposed = linalg.transpose ins(%arg2 : tensor<192x64xf32>) outs(%0 : tensor<64x192xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<16x64x192xf32>
    %2 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed : tensor<64x192xf32>) outs(%1 : tensor<16x64x192xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<16x64x192xf32>
    %3 = tensor.empty() : tensor<16x2x192xf32>
    %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<16x2x192xf32>) -> tensor<16x2x192xf32>
    %5 = linalg.batch_matmul ins(%arg0, %2 : tensor<16x2x64xf32>, tensor<16x64x192xf32>) outs(%4 : tensor<16x2x192xf32>) -> tensor<16x2x192xf32>
    %6 = linalg.generic {indexing_maps = [#map1, #map2, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%5, %arg1 : tensor<16x2x192xf32>, tensor<192xf32>) outs(%3 : tensor<16x2x192xf32>) {
    ^bb0(%in: f32, %in_20: f32, %out: f32):
      %32 = arith.addf %in, %in_20 : f32
      linalg.yield %32 : f32
    } -> tensor<16x2x192xf32>
    %expanded = tensor.expand_shape %6 [[0, 1], [2], [3, 4]] output_shape [1, 16, 2, 3, 64] : tensor<16x2x192xf32> into tensor<1x16x2x3x64xf32>
    %7 = tensor.empty() : tensor<3x16x2x1x64xf32>
    %transposed_2 = linalg.transpose ins(%expanded : tensor<1x16x2x3x64xf32>) outs(%7 : tensor<3x16x2x1x64xf32>) permutation = [3, 1, 2, 0, 4] 
    %collapsed = tensor.collapse_shape %transposed_2 [[0], [1], [2, 3], [4]] : tensor<3x16x2x1x64xf32> into tensor<3x16x2x64xf32>
    %extracted_slice = tensor.extract_slice %collapsed[0, 0, 0, 0] [1, 16, 2, 64] [1, 1, 1, 1] : tensor<3x16x2x64xf32> to tensor<1x16x2x64xf32>
    %extracted_slice_3 = tensor.extract_slice %collapsed[1, 0, 0, 0] [1, 16, 2, 64] [1, 1, 1, 1] : tensor<3x16x2x64xf32> to tensor<1x16x2x64xf32>
    %extracted_slice_4 = tensor.extract_slice %collapsed[2, 0, 0, 0] [1, 16, 2, 64] [1, 1, 1, 1] : tensor<3x16x2x64xf32> to tensor<1x16x2x64xf32>
    %collapsed_5 = tensor.collapse_shape %extracted_slice [[0, 1], [2, 3]] : tensor<1x16x2x64xf32> into tensor<16x128xf32>
    %expanded_6 = tensor.expand_shape %collapsed_5 [[0], [1, 2]] output_shape [16, 16, 8] : tensor<16x128xf32> into tensor<16x16x8xf32>
    %8 = tensor.empty() : tensor<16x16x8xf32>
    %transposed_7 = linalg.transpose ins(%expanded_6 : tensor<16x16x8xf32>) outs(%8 : tensor<16x16x8xf32>) permutation = [1, 0, 2] 
    %collapsed_8 = tensor.collapse_shape %extracted_slice_3 [[0, 1], [2, 3]] : tensor<1x16x2x64xf32> into tensor<16x128xf32>
    %expanded_9 = tensor.expand_shape %collapsed_8 [[0], [1, 2]] output_shape [16, 16, 8] : tensor<16x128xf32> into tensor<16x16x8xf32>
    %collapsed_10 = tensor.collapse_shape %extracted_slice_4 [[0, 1], [2, 3]] : tensor<1x16x2x64xf32> into tensor<16x128xf32>
    %expanded_11 = tensor.expand_shape %collapsed_10 [[0], [1, 2]] output_shape [16, 16, 8] : tensor<16x128xf32> into tensor<16x16x8xf32>
    %transposed_12 = linalg.transpose ins(%expanded_11 : tensor<16x16x8xf32>) outs(%8 : tensor<16x16x8xf32>) permutation = [1, 0, 2] 
    %9 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_7 : tensor<16x16x8xf32>) outs(%8 : tensor<16x16x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %32 = arith.truncf %cst_1 : f64 to f32
      %33 = arith.mulf %in, %32 : f32
      linalg.yield %33 : f32
    } -> tensor<16x16x8xf32>
    %10 = tensor.empty() : tensor<16x8x16xf32>
    %transposed_13 = linalg.transpose ins(%expanded_9 : tensor<16x16x8xf32>) outs(%10 : tensor<16x8x16xf32>) permutation = [1, 2, 0] 
    %11 = tensor.empty() : tensor<16x16x16xf32>
    %12 = linalg.fill ins(%cst : f32) outs(%11 : tensor<16x16x16xf32>) -> tensor<16x16x16xf32>
    %13 = linalg.batch_matmul ins(%9, %transposed_13 : tensor<16x16x8xf32>, tensor<16x8x16xf32>) outs(%12 : tensor<16x16x16xf32>) -> tensor<16x16x16xf32>
    %14 = tensor.empty() : tensor<16x16xi64>
    %15 = linalg.fill ins(%c0_i64 : i64) outs(%14 : tensor<16x16xi64>) -> tensor<16x16xi64>
    %16 = tensor.empty() : tensor<16x16xf32>
    %17 = linalg.fill ins(%cst_0 : f32) outs(%16 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %18:2 = linalg.generic {indexing_maps = [#map1, #map3, #map3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%13 : tensor<16x16x16xf32>) outs(%17, %15 : tensor<16x16xf32>, tensor<16x16xi64>) {
    ^bb0(%in: f32, %out: f32, %out_20: i64):
      %32 = linalg.index 2 : index
      %33 = arith.index_cast %32 : index to i64
      %34 = arith.maximumf %in, %out : f32
      %35 = arith.cmpf ogt, %in, %out : f32
      %36 = arith.select %35, %33, %out_20 : i64
      linalg.yield %34, %36 : f32, i64
    } -> (tensor<16x16xf32>, tensor<16x16xi64>)
    %expanded_14 = tensor.expand_shape %18#0 [[0], [1, 2]] output_shape [16, 16, 1] : tensor<16x16xf32> into tensor<16x16x1xf32>
    %19 = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%13, %expanded_14 : tensor<16x16x16xf32>, tensor<16x16x1xf32>) outs(%11 : tensor<16x16x16xf32>) {
    ^bb0(%in: f32, %in_20: f32, %out: f32):
      %32 = arith.subf %in, %in_20 : f32
      linalg.yield %32 : f32
    } -> tensor<16x16x16xf32>
    %20 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%19 : tensor<16x16x16xf32>) outs(%11 : tensor<16x16x16xf32>) {
    ^bb0(%in: f32, %out: f32):
      %32 = math.exp %in : f32
      linalg.yield %32 : f32
    } -> tensor<16x16x16xf32>
    %21 = tensor.empty() : tensor<16x16x1xf32>
    %22 = linalg.fill ins(%cst : f32) outs(%21 : tensor<16x16x1xf32>) -> tensor<16x16x1xf32>
    %23 = linalg.generic {indexing_maps = [#map1, #map4], iterator_types = ["parallel", "parallel", "reduction"]} ins(%20 : tensor<16x16x16xf32>) outs(%22 : tensor<16x16x1xf32>) {
    ^bb0(%in: f32, %out: f32):
      %32 = arith.addf %in, %out : f32
      linalg.yield %32 : f32
    } -> tensor<16x16x1xf32>
    %24 = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%20, %23 : tensor<16x16x16xf32>, tensor<16x16x1xf32>) outs(%11 : tensor<16x16x16xf32>) {
    ^bb0(%in: f32, %in_20: f32, %out: f32):
      %32 = arith.divf %in, %in_20 : f32
      linalg.yield %32 : f32
    } -> tensor<16x16x16xf32>
    %25 = linalg.fill ins(%cst : f32) outs(%8 : tensor<16x16x8xf32>) -> tensor<16x16x8xf32>
    %26 = linalg.batch_matmul ins(%24, %transposed_12 : tensor<16x16x16xf32>, tensor<16x16x8xf32>) outs(%25 : tensor<16x16x8xf32>) -> tensor<16x16x8xf32>
    %transposed_15 = linalg.transpose ins(%26 : tensor<16x16x8xf32>) outs(%8 : tensor<16x16x8xf32>) permutation = [1, 0, 2] 
    %collapsed_16 = tensor.collapse_shape %transposed_15 [[0, 1, 2]] : tensor<16x16x8xf32> into tensor<2048xf32>
    %expanded_17 = tensor.expand_shape %collapsed_16 [[0, 1]] output_shape [32, 64] : tensor<2048xf32> into tensor<32x64xf32>
    %27 = tensor.empty() : tensor<64x64xf32>
    %transposed_18 = linalg.transpose ins(%arg3 : tensor<64x64xf32>) outs(%27 : tensor<64x64xf32>) permutation = [1, 0] 
    %28 = tensor.empty() : tensor<32x64xf32>
    %29 = linalg.fill ins(%cst : f32) outs(%28 : tensor<32x64xf32>) -> tensor<32x64xf32>
    %30 = linalg.matmul ins(%expanded_17, %transposed_18 : tensor<32x64xf32>, tensor<64x64xf32>) outs(%29 : tensor<32x64xf32>) -> tensor<32x64xf32>
    %31 = linalg.generic {indexing_maps = [#map5, #map6, #map5], iterator_types = ["parallel", "parallel"]} ins(%30, %arg4 : tensor<32x64xf32>, tensor<64xf32>) outs(%28 : tensor<32x64xf32>) {
    ^bb0(%in: f32, %in_20: f32, %out: f32):
      %32 = arith.addf %in, %in_20 : f32
      linalg.yield %32 : f32
    } -> tensor<32x64xf32>
    %expanded_19 = tensor.expand_shape %31 [[0, 1], [2]] output_shape [16, 2, 64] : tensor<32x64xf32> into tensor<16x2x64xf32>
    return %expanded_19 : tensor<16x2x64xf32>
  }
}
)",
        "GraphModule",
        {},
        []() -> TensorF32 {
            return TensorF32::empty({16, 2, 64});
        },
        TensorF32::randn({16, 2, 64}),
        TensorF32::zeros({192}),
        TensorF32::rand({192, 64}, -a, a),
        TensorF32::rand({64, 64}, -b, b),
        TensorF32::zeros({64})
    );
}

TEST(AttentionTest, CrossAttentionConst) {
    check<TensorF32, TensorF32, TensorF32>(
        R"(
#map = affine_map<(d0, d1, d2) -> (d1, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d2)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1)>
#map4 = affine_map<(d0, d1, d2) -> (d0, d1, 0)>
#map5 = affine_map<(d0, d1) -> (d0, d1)>
#map6 = affine_map<(d0, d1) -> (d1)>
module {
  func.func @CrossAttn4h16dCompile(%arg0: tensor<2x4x16xf32>, %arg1: tensor<2x8x16xf32>) -> tensor<2x4x16xf32> {
    %c0_i64 = arith.constant 0 : i64
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant 0xFF800000 : f32
    %cst_1 = arith.constant dense_resource<torch_tensor_16_torch.float32> : tensor<16xf32>
    %cst_2 = arith.constant dense_resource<torch_tensor_16_16_torch.float32> : tensor<16x16xf32>
    %cst_3 = arith.constant dense_resource<torch_tensor_48_torch.float32> : tensor<48xf32>
    %cst_4 = arith.constant dense_resource<torch_tensor_48_16_torch.float32> : tensor<48x16xf32>
    %cst_5 = arith.constant 5.000000e-01 : f32
    %0 = tensor.empty() : tensor<4x2x16xf32>
    %transposed = linalg.transpose ins(%arg0 : tensor<2x4x16xf32>) outs(%0 : tensor<4x2x16xf32>) permutation = [1, 0, 2] 
    %1 = tensor.empty() : tensor<8x2x16xf32>
    %transposed_6 = linalg.transpose ins(%arg1 : tensor<2x8x16xf32>) outs(%1 : tensor<8x2x16xf32>) permutation = [1, 0, 2] 
    %extracted_slice = tensor.extract_slice %cst_4[0, 0] [16, 16] [1, 1] : tensor<48x16xf32> to tensor<16x16xf32>
    %extracted_slice_7 = tensor.extract_slice %cst_4[16, 0] [32, 16] [1, 1] : tensor<48x16xf32> to tensor<32x16xf32>
    %extracted_slice_8 = tensor.extract_slice %cst_3[0] [16] [1] : tensor<48xf32> to tensor<16xf32>
    %extracted_slice_9 = tensor.extract_slice %cst_3[16] [32] [1] : tensor<48xf32> to tensor<32xf32>
    %2 = tensor.empty() : tensor<16x16xf32>
    %transposed_10 = linalg.transpose ins(%extracted_slice : tensor<16x16xf32>) outs(%2 : tensor<16x16xf32>) permutation = [1, 0] 
    %3 = tensor.empty() : tensor<4x16x16xf32>
    %4 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_10 : tensor<16x16xf32>) outs(%3 : tensor<4x16x16xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<4x16x16xf32>
    %5 = linalg.fill ins(%cst : f32) outs(%0 : tensor<4x2x16xf32>) -> tensor<4x2x16xf32>
    %6 = linalg.batch_matmul ins(%transposed, %4 : tensor<4x2x16xf32>, tensor<4x16x16xf32>) outs(%5 : tensor<4x2x16xf32>) -> tensor<4x2x16xf32>
    %7 = linalg.generic {indexing_maps = [#map1, #map2, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%6, %extracted_slice_8 : tensor<4x2x16xf32>, tensor<16xf32>) outs(%0 : tensor<4x2x16xf32>) {
    ^bb0(%in: f32, %in_31: f32, %out: f32):
      %41 = arith.addf %in, %in_31 : f32
      linalg.yield %41 : f32
    } -> tensor<4x2x16xf32>
    %8 = tensor.empty() : tensor<16x32xf32>
    %transposed_11 = linalg.transpose ins(%extracted_slice_7 : tensor<32x16xf32>) outs(%8 : tensor<16x32xf32>) permutation = [1, 0] 
    %9 = tensor.empty() : tensor<8x16x32xf32>
    %10 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_11 : tensor<16x32xf32>) outs(%9 : tensor<8x16x32xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<8x16x32xf32>
    %11 = tensor.empty() : tensor<8x2x32xf32>
    %12 = linalg.fill ins(%cst : f32) outs(%11 : tensor<8x2x32xf32>) -> tensor<8x2x32xf32>
    %13 = linalg.batch_matmul ins(%transposed_6, %10 : tensor<8x2x16xf32>, tensor<8x16x32xf32>) outs(%12 : tensor<8x2x32xf32>) -> tensor<8x2x32xf32>
    %14 = linalg.generic {indexing_maps = [#map1, #map2, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%13, %extracted_slice_9 : tensor<8x2x32xf32>, tensor<32xf32>) outs(%11 : tensor<8x2x32xf32>) {
    ^bb0(%in: f32, %in_31: f32, %out: f32):
      %41 = arith.addf %in, %in_31 : f32
      linalg.yield %41 : f32
    } -> tensor<8x2x32xf32>
    %expanded = tensor.expand_shape %14 [[0, 1], [2], [3, 4]] output_shape [1, 8, 2, 2, 16] : tensor<8x2x32xf32> into tensor<1x8x2x2x16xf32>
    %15 = tensor.empty() : tensor<2x8x2x1x16xf32>
    %transposed_12 = linalg.transpose ins(%expanded : tensor<1x8x2x2x16xf32>) outs(%15 : tensor<2x8x2x1x16xf32>) permutation = [3, 1, 2, 0, 4] 
    %collapsed = tensor.collapse_shape %transposed_12 [[0], [1], [2, 3], [4]] : tensor<2x8x2x1x16xf32> into tensor<2x8x2x16xf32>
    %extracted_slice_13 = tensor.extract_slice %collapsed[0, 0, 0, 0] [1, 8, 2, 16] [1, 1, 1, 1] : tensor<2x8x2x16xf32> to tensor<1x8x2x16xf32>
    %extracted_slice_14 = tensor.extract_slice %collapsed[1, 0, 0, 0] [1, 8, 2, 16] [1, 1, 1, 1] : tensor<2x8x2x16xf32> to tensor<1x8x2x16xf32>
    %collapsed_15 = tensor.collapse_shape %7 [[0], [1, 2]] : tensor<4x2x16xf32> into tensor<4x32xf32>
    %expanded_16 = tensor.expand_shape %collapsed_15 [[0], [1, 2]] output_shape [4, 8, 4] : tensor<4x32xf32> into tensor<4x8x4xf32>
    %16 = tensor.empty() : tensor<8x4x4xf32>
    %transposed_17 = linalg.transpose ins(%expanded_16 : tensor<4x8x4xf32>) outs(%16 : tensor<8x4x4xf32>) permutation = [1, 0, 2] 
    %collapsed_18 = tensor.collapse_shape %extracted_slice_13 [[0, 1], [2, 3]] : tensor<1x8x2x16xf32> into tensor<8x32xf32>
    %expanded_19 = tensor.expand_shape %collapsed_18 [[0], [1, 2]] output_shape [8, 8, 4] : tensor<8x32xf32> into tensor<8x8x4xf32>
    %collapsed_20 = tensor.collapse_shape %extracted_slice_14 [[0, 1], [2, 3]] : tensor<1x8x2x16xf32> into tensor<8x32xf32>
    %expanded_21 = tensor.expand_shape %collapsed_20 [[0], [1, 2]] output_shape [8, 8, 4] : tensor<8x32xf32> into tensor<8x8x4xf32>
    %17 = tensor.empty() : tensor<8x8x4xf32>
    %transposed_22 = linalg.transpose ins(%expanded_21 : tensor<8x8x4xf32>) outs(%17 : tensor<8x8x4xf32>) permutation = [1, 0, 2] 
    %18 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_17 : tensor<8x4x4xf32>) outs(%16 : tensor<8x4x4xf32>) {
    ^bb0(%in: f32, %out: f32):
      %41 = arith.mulf %in, %cst_5 : f32
      linalg.yield %41 : f32
    } -> tensor<8x4x4xf32>
    %19 = tensor.empty() : tensor<8x4x8xf32>
    %transposed_23 = linalg.transpose ins(%expanded_19 : tensor<8x8x4xf32>) outs(%19 : tensor<8x4x8xf32>) permutation = [1, 2, 0] 
    %20 = linalg.fill ins(%cst : f32) outs(%19 : tensor<8x4x8xf32>) -> tensor<8x4x8xf32>
    %21 = linalg.batch_matmul ins(%18, %transposed_23 : tensor<8x4x4xf32>, tensor<8x4x8xf32>) outs(%20 : tensor<8x4x8xf32>) -> tensor<8x4x8xf32>
    %22 = tensor.empty() : tensor<8x4xi64>
    %23 = linalg.fill ins(%c0_i64 : i64) outs(%22 : tensor<8x4xi64>) -> tensor<8x4xi64>
    %24 = tensor.empty() : tensor<8x4xf32>
    %25 = linalg.fill ins(%cst_0 : f32) outs(%24 : tensor<8x4xf32>) -> tensor<8x4xf32>
    %26:2 = linalg.generic {indexing_maps = [#map1, #map3, #map3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%21 : tensor<8x4x8xf32>) outs(%25, %23 : tensor<8x4xf32>, tensor<8x4xi64>) {
    ^bb0(%in: f32, %out: f32, %out_31: i64):
      %41 = linalg.index 2 : index
      %42 = arith.index_cast %41 : index to i64
      %43 = arith.maximumf %in, %out : f32
      %44 = arith.cmpf ogt, %in, %out : f32
      %45 = arith.select %44, %42, %out_31 : i64
      linalg.yield %43, %45 : f32, i64
    } -> (tensor<8x4xf32>, tensor<8x4xi64>)
    %expanded_24 = tensor.expand_shape %26#0 [[0], [1, 2]] output_shape [8, 4, 1] : tensor<8x4xf32> into tensor<8x4x1xf32>
    %27 = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%21, %expanded_24 : tensor<8x4x8xf32>, tensor<8x4x1xf32>) outs(%19 : tensor<8x4x8xf32>) {
    ^bb0(%in: f32, %in_31: f32, %out: f32):
      %41 = arith.subf %in, %in_31 : f32
      linalg.yield %41 : f32
    } -> tensor<8x4x8xf32>
    %28 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%27 : tensor<8x4x8xf32>) outs(%19 : tensor<8x4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %41 = math.exp %in : f32
      linalg.yield %41 : f32
    } -> tensor<8x4x8xf32>
    %29 = tensor.empty() : tensor<8x4x1xf32>
    %30 = linalg.fill ins(%cst : f32) outs(%29 : tensor<8x4x1xf32>) -> tensor<8x4x1xf32>
    %31 = linalg.generic {indexing_maps = [#map1, #map4], iterator_types = ["parallel", "parallel", "reduction"]} ins(%28 : tensor<8x4x8xf32>) outs(%30 : tensor<8x4x1xf32>) {
    ^bb0(%in: f32, %out: f32):
      %41 = arith.addf %in, %out : f32
      linalg.yield %41 : f32
    } -> tensor<8x4x1xf32>
    %32 = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%28, %31 : tensor<8x4x8xf32>, tensor<8x4x1xf32>) outs(%19 : tensor<8x4x8xf32>) {
    ^bb0(%in: f32, %in_31: f32, %out: f32):
      %41 = arith.divf %in, %in_31 : f32
      linalg.yield %41 : f32
    } -> tensor<8x4x8xf32>
    %33 = linalg.fill ins(%cst : f32) outs(%16 : tensor<8x4x4xf32>) -> tensor<8x4x4xf32>
    %34 = linalg.batch_matmul ins(%32, %transposed_22 : tensor<8x4x8xf32>, tensor<8x8x4xf32>) outs(%33 : tensor<8x4x4xf32>) -> tensor<8x4x4xf32>
    %35 = tensor.empty() : tensor<4x8x4xf32>
    %transposed_25 = linalg.transpose ins(%34 : tensor<8x4x4xf32>) outs(%35 : tensor<4x8x4xf32>) permutation = [1, 0, 2] 
    %collapsed_26 = tensor.collapse_shape %transposed_25 [[0, 1, 2]] : tensor<4x8x4xf32> into tensor<128xf32>
    %expanded_27 = tensor.expand_shape %collapsed_26 [[0, 1]] output_shape [8, 16] : tensor<128xf32> into tensor<8x16xf32>
    %transposed_28 = linalg.transpose ins(%cst_2 : tensor<16x16xf32>) outs(%2 : tensor<16x16xf32>) permutation = [1, 0] 
    %36 = tensor.empty() : tensor<8x16xf32>
    %37 = linalg.fill ins(%cst : f32) outs(%36 : tensor<8x16xf32>) -> tensor<8x16xf32>
    %38 = linalg.matmul ins(%expanded_27, %transposed_28 : tensor<8x16xf32>, tensor<16x16xf32>) outs(%37 : tensor<8x16xf32>) -> tensor<8x16xf32>
    %39 = linalg.generic {indexing_maps = [#map5, #map6, #map5], iterator_types = ["parallel", "parallel"]} ins(%38, %cst_1 : tensor<8x16xf32>, tensor<16xf32>) outs(%36 : tensor<8x16xf32>) {
    ^bb0(%in: f32, %in_31: f32, %out: f32):
      %41 = arith.addf %in, %in_31 : f32
      linalg.yield %41 : f32
    } -> tensor<8x16xf32>
    %expanded_29 = tensor.expand_shape %39 [[0, 1], [2]] output_shape [4, 2, 16] : tensor<8x16xf32> into tensor<4x2x16xf32>
    %40 = tensor.empty() : tensor<2x4x16xf32>
    %transposed_30 = linalg.transpose ins(%expanded_29 : tensor<4x2x16xf32>) outs(%40 : tensor<2x4x16xf32>) permutation = [1, 0, 2] 
    return %transposed_30 : tensor<2x4x16xf32>
  }
}

{-#
  dialect_resources: {
    builtin: {
      torch_tensor_16_torch.float32: "0x0400000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
      torch_tensor_16_16_torch.float32: "0x04000000C0CF1B3E402DEB3C0012B5BB26E86DBEB016E13D6429083EBE92613E587F613ED2F5643E40C2A8BBEC6D8FBD60B7613C480FB13D8831363E264E6C3EC08AE7BD1CE728BEA825043E4C9ECBBD22CB2F3E28F621BD4EA44FBEC4D89DBD1EC2523E007571BC18FE6F3E2AB2593E28795FBD804E993B882EEFBD605480BD74DFE43DB0F1CB3D10C3343E38EF5D3D60381B3C22397C3EE63E1D3E8618253E64D9013EAC9AB73D20D4BDBDA076063EA05FAC3D4C77A4BD34159EBD584083BD7883443DC4ED433E0E5B26BE90DC87BCC4E297BD5E54283E1220503EE0084FBC3AF547BE5062343EA83D3F3EF0F8ADBC00FBB7BD4C55BDBDA051583C08F2913DAA08453E0015FF3AA060D8BCA0B4F93C3065D3BC40DBE73C808863BB88F85F3E1CF5AABD1C88C73DC0F3773DF248683EBA98643E0C249CBD48D13EBEE062923CF0867F3EDEB91EBEC699363E30A87C3EA8B6FEBD2878F03DB84B90BD98AAB93D84002F3E620D66BEA2F6593E02AB473E2432A93DC80698BD1219393EE00C293E04A7D0BDD4414F3E18D3263E003FC2BA408B463C86F26F3E18D6403D3AA26E3E60CEF9BCD29B0C3E0021083BDAA7403EB0311EBEB815AF3D269E0B3EF83B6B3ED84F6DBE1838A33D00ADDE3AECFBFABD66297BBEF0DFD33CC08475BDAAA464BE34AC57BE001C4C3A2067BC3CBCC8583EF09B433EEC7D303E0C7A573EDEFA30BEB87CB3BDF0521EBEAC542EBE38D00BBE40D1273CC8481A3E449128BE62FE40BEA44CE63D5A8101BED0F36BBD84FDC53DC050E3BDA05680BDC47AC93D9030C9BD90F66BBD38200C3D5AD922BE883330BE9C8A75BEC06E1ABC5E66293EE65B413EC038FDBBD8752D3E44958B3D30CEB3BD24DB51BE9C142E3E009ED83B9825F6BDEECE353E148B68BED07E9C3D506E7CBD6043133E340884BDE43C253E8CA602BEC01D543D982E42BEB0E40BBD18EA323E2EB64DBEE81AB63D000E84BC5416213E045AAC3D48F713BEB0B9AC3C58DE213DF01E94BC981D503E409B1E3C82D535BE3C99393E1C3563BE54E4753ED8F9233D80B1BC3BE8B70CBDEE7B5BBE4CF012BED8F44A3D00E863BED00B4A3D5E3A343E00C0ADB87C75993DF0226E3EFA872BBE845B93BD2455673E68EE743D30C6303D5AA340BE165E353E389CAFBDB24F56BE302D283DBC8339BE782745BD80362BBBF0783B3E6261633E244473BE3832743E00A34D3C00EF55BD8439843DA458763E54095BBE901BA6BC8009E8BB00DE683A140F433EF8C2FB3DAC0AF13D02463D3E5001513E30F0033EF09E7A3EC05290BDB8A334BD00FBEEBD6C6E8FBDC018A3BCC069333D9CEE99BDFC4143BEA07D6ABC64F0793EEC96A03D5891293D7A9354BEC61E323E5C1173BEC019193DCE0524BE4CB9693EB02954BDFA9D51BE64EFFA3D584263BEA48119BEC0522E3C8828FA3D9E4A213E",
      torch_tensor_48_torch.float32: "0x04000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
      torch_tensor_48_16_torch.float32: "0x040000004CE83E3D32993C3E92AFAA3D1EDAEABB1CC946BEE9549CBE8F237DBEBAC4883E9907903D7B57383E0F8D7C3E86858B3DE8419B3E336B07BE216774BD0BB21DBD141699BCD94513BEFF76853DFA8596BD242A94BD2922DDBA9E9096BDB697393E02CD88BE4B8CC63D99D383BE9E2E60BE26C51E3C1C9078BE36937BBE83F41C3D3B2F2C3E35A2E53DEAC8733E88E955BE6CC90D3DABA60D3E1DE316BECFAC4BBEC51C5A3E96A649BE0C2F3E3EE71B5FBE8F95E93D8F6E943EDEF7583C0DEE303DE8FE813E0F9703BEFD4012BD9C60293EA29A3F3E542B5F3DB9B59A3C92950EBE980D543CEF91213D4FF4F9BD694343BEB69C99BE612B1EBE870398BEA00004BE06DAC4BD2B24D73C757499BE77D19B3D5B58743DC36C70BE86ABF8BD2FAECC3DC8694BBE6A5B43BEA648353D8925113C2F77123E962E083E2A83CA3D3AE4C6BD63C055BE4E9F173EC59475BE89301EBE51F7FB3D13DFBCBD0E3FF03D9B7A073EA13F92BE0B325D3D75E698BEDD0753BE8129E8BCE2D396BE29FF79BD8D1704BE742F1D3DB08B873EBA7D0B3E93E38C3E645A273E283191BEDCD95BBEB27D523E5B343ABE718786BE63D2C43CD57E37BEDB63ADBDCD083FBE0A1E09BEA5C0683DFA4C8E3ECB406ABD4772173E45C0693C1ED98F3E87EAA2BDB37BF63D6097D23D65FB6BBE5B8B653E4412C33DF43D563EA8B714BDF4AD2FBE9B9CDEBC1B3ABD3D873345BCE5A8653EE45597BE6213BCBD1994D93D5F890FBED3167D3E0E0B30BE7E10203EAC1A363E343F8A3EF8A51F3D0A548A3E659B8BBD60661B3E9191CD3D9BFF703C6FC689BE499159BE7F480A3E785193BEA3EE98BE037B123E47BF243E7138DABCDEAEE8BD06F81EBE26D25ABCF0C4793E5E8CF4BCED421BBE825E773DEF79853EFAF26C3E28366EBEB97B4EBEBD4E2BBE241507BE5DE40ABE0F49623CDD3E573E98B0963E64A6253E4DF67BBD0583F1BD987125BD4DF6F9BD01C8D6BC1D43883E12E104BE649A07BE14A841BE711599BEEC0449BE4EE1A63D847C7F3ECCF87CBDB0209A3CEB560CBE9DDE06BEA7E1663E8E4AD53D82D3453C4EAC5A3E316971BE369F503EF2B08A3EE7797D3E3D5508BE7AEFABBD24256F3E8AB6503E29178B3E95ABF83D7455A63DBE22F73D42A31CBE42F82ABED2A7C73DBF0898BE6CB0123EE14BDF3D288FB2BD2B94C53D1D98843B4B5B03BE9B5E063E991439BE4E44E7BD3802BC3DC2EE853E30685BBE0C2E813DFABE82BD635E65BEF6998A3E5C3616BEAC1340BDFFE6113EB71720BEC69C0EBE9A8743BEEF7A893E051495BE315785BD09A78C3E6B87A0BD9D13C0BD143283BEE772EB3DE3B85ABD4DBA8D3E689C1A3EDC9359BE08647C3CF8DBC9BD65588EBE5E866EBEF7D194BE943F6CBEB466263E26F034BE47DDDB3D1ED7FABD0362623D96823CBD9D7972BEC73054BE5F118D3E1C50CABD4CEB7E3E8A163D3E1115393EF835313D4B168DBE8D728B3E4A11953CB701793DFC517FBEFD9A5D3E948562BEEA7783BD7528993E6B52EC3BF0452D3E9A512FBE223C3A3E1C8735BC1E65D73D83C9FC3DE2E3C8BCEB88213EEA3BA7BDFE1A0F3D4F7486BD46A16E3E39CE883EFCC5513E538F78BE7E63B1BD0421523D77A29CBEA08D9F3DC11DA33C1BE00C3D8956143EEEBFBB3DF8D80D3E8F766C3E3378AB3DBA0C83BE29C3BBBD19348D3D21DBB23DFD53573E402E683E7A95F0BDB9058DBE2E30363EA245943ED1669DBDA5F759BEC3BB30BD1E664F3ED7665ABE1DC39C3EF97A723ED56C96BD650155BEC48BCB3CA011883E6A73863EDABAC23DAF74EDBC63A570BEB52A92BEC20C033EEDB6BC3D5153CBBD4598433E35AF43BDFB85D4BDB78B223EC9DE4E3EDC0FFB3CA17B233E1DDA203E0099983E6EB0743EDD49863E83FC4FBED48355BD0A3690BDE08A70BD9A1C633EFB37373E64B137BE038A5BBC8546B13D2B18963E689078BECA743DBEB8FD83BD4D4308BD35C7E83DD401153EE15115BEBC9143BBD3EF1C3E7F3EBC3D05AD033E497B3E3EFF1C4D3E7E2BA13DD3D795BE39FC8CBE89F40CBED9DFD0BD05E21FBE0F16FBBC65863ABE6A51383ED641A2BD3E8A26BE52D9323E72541B3ECB9918BE9FBE413ED2393FBC94D962BE082E5BBE2C95F4BD838521BE1899C8BC609E16BEC4CC1FBE4A0FD7BD987E073ECE91AD3DF975823EDF3CB83D72302EBE74CC0D3E1E4CACBDB2D709BD7FB58EBECF0D8CBEAE8E693E7485393EC577C9BDD8937DBE97FB883E52508CBE1C3F4F3D44889A3E5466943E3F90B0BD03F4A93D411B31BE48BD143E9FB1533D47378BBED9496F3E7CD7883EA3B9C5BC282A243EAA049CBE52564CBE4074D1BDAE7591BC11B7833ED26AA93C59F3943ECDF15B3E01C9763ECAFB24BD047E5F3EBF45003D79461B3C1C3B36BE0130C53D250F393E007F40BEE05BA9BD5F9F2E3E509F2DBEEE85783ED33545BB0B1428BEC8C056BEF3721FBE989D63BE42C9D7BDC12D11BE16E3F73CE4289DBD02E171BEFEF186BE31CD8CBEC8F8E93D31C0143D9799413EEB7B0DBD6E6A93BDFB26113E9679ACBB8CA11DBD6681EE3DCFD3D03CB2528CBEF5019CBEB9D3533D24C290BD6BF2E83DB55FE53D1ABD843EB312813EAC619A3E794B0ABDBB260CBEA13BC03C86DA153E9285A33D2B92833D49558C3E2F6AC9BD7D5F503ED38743BEBCC8763E873576BE62539ABE78AC8DBE3456643EAECA1C3EB27F0C3CD9117D3E13E4793E068C2F3E10B9F9BDC9EF4CBB37648ABD0BEE01BEFD15C6BDAF1919BE5D32D3BC41FC953EA7EB183ED2E033BEEEB4663E0DEE613E0D1D81BD7A1E8E3E6E6A95BE7C829A3E9D5155BE3AF9403E82B2913ED91A263EABC1083E01132B3E86CC2C3EF5E98FBE9B9A2BBE92728F3E619A1FBEFC25533EFF5A8C3E597B91BE7A057FBE682E46BE1FF29A3CD3741BBE4DBF95BE5EF6E53DD64218BE10A772388949B63B5A62713C5CFC7CBCFE4D97BE8877B9BD91D5873E30C8403E6FB5993E908077BEE9D170BEE0A864BE8BBD84BC527182BD20091F3ED0B7373EEFBA6ABEEDA467BDFCB094BEBD4564BE8F052C3E3EEB4C3EFB413FBE7A2BEE3CC7FBA53D0DA896BE8EE5153DA7DC8B3C4680903D1B779ABED43A2E3E934D373E194784BEB10BC23DB4007FBE66AB5A3EE45C44BC646D3C3E65EB1D3E9B42913EA2E38BBE215E093E4FE474BEA4B9513DEFD82DBD822DDF3D10FA65BE2EE47FBEACE3B1BD74A6453E4408C03D56A077BCE39F743EF602BABDB931553E54DB993E1321D0BCCFF44BBE9DDE3EBE011E0A3D37E68D3EA7244D3E13318F3D6AA5C03C78608BBE9E9B40BE7F6D3DBEF5F5603E890A2E3CFDF1243E898807BE325EE73B81D45A3E454B1C3DE1C125BE294A6D3D5B4F1C3E0E70E0BDD7CE973EB4BE69BEB1B18CBEB4F95ABEAAD0233E8689B9BDBE1AD4BDB008A9BB81FE923E432857BE32448CBEB3F1B33D6551B73D564393BEEB4DF93D076A8A3E459548BC9B2468BC58CF2B3CAEAA46BD199FB4BD890B853EBD3F00BC22BA133CB95037BE1F2C62BC5EA0B5BD60CB113DA8FC04BD761D95BDF4F16EBEEB03B2BD5DDDC1BDE4E7F7BD0A8D83BEEDF6A0BD9F2004BD4A2576BE0887E1BD9E845F3EEA31553ECB131C3E12AEFE3DF12E403EBEF7423EB5005A3E75A5763E16AC893E6DB6D5BCEA20943EFE725CBE7581523EEE86393E1D242D3EB499203EBB0CB93D2DD6753EA40C463E96AE45BE309944BE1A8E983E11781F3E70464EBE61F340BECFEF583E62D4A23D419096BBD0CF0CBEA6D21B3E5C00383E61B480BEF0DE983E795311BEAA0404BE9F19683E4583B43DE29EDCBD4474973EA88104BE4BAEA53D7E9EE13D47EB493E00618ABDA7B13B3D8A4B71BDB86E643EE26FAEBD3A850C3EB026193D3AE7A53D3FF01ABDDC47F6BD398B03BEBEFA1E3ED8FB253E82EBFF3C90AA293EF1AF9B3EFB34433E0E5D4B3E21AACCBCCA5E083EB0C5B7BD6BA083BEE82E34BE87A51CBE85D15F3E006E66BED6EC313DA7A4153E73E00B3E49A8EEBD0391E83D9047843E79899DBCBF10ABBCECE20EBE3BC745BE2E12163DA2979C3EFFC41BBE358F0CBE3FDD71BECEE199BDD9D588BE578D3C3E8BE3583EA9BA433E2C8E87BEFCAF353C4479803EBD00643C24A976BE69969D3C6148B1BD7781893C2EBE9B3E094E663E3DEC943E8478173E4BE99ABE8467E53D60B87FBE74A097BD7D8F313DC68182BE1A8135BEA06091BE9D0738BD7E0B753E13CE78BEC40767BE06539A3E534E10BEA35884BDE70D77BDC24C2C3ED38FB03B33517B3E7FCE483E8D35683EC82E97BD6DBFCABD5CE90F3D9F2278BE91B1703EC743CFBC"
    }
  }
#-}
)",
        "CrossAttn4h16dCompile",
        {},
        []() -> TensorF32 {
            return TensorF32::empty({2, 4, 16});
        },
        TensorF32::randn({2, 4, 16}),
        TensorF32::randn({2, 8, 16})
    );
}

TEST(AttentionTest, CrossAttention) {
    const float a = sqrtf(6.0f / (64.0f + 192.0f));
    const float b = sqrtf(1.0f / 64.0f);
    check<TensorF32, TensorF32, TensorF32, TensorF32, TensorF32, TensorF32, TensorF32>(
        R"(
#map = affine_map<(d0, d1, d2) -> (d1, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d2)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1)>
#map4 = affine_map<(d0, d1, d2) -> (d0, d1, 0)>
#map5 = affine_map<(d0, d1) -> (d0, d1)>
#map6 = affine_map<(d0, d1) -> (d1)>
module {
  func.func @GraphModule(%arg0: tensor<2x8x64xf32>, %arg1: tensor<2x16x64xf32>, %arg2: tensor<192x64xf32>, %arg3: tensor<192xf32>, %arg4: tensor<64x64xf32>, %arg5: tensor<64xf32>) -> tensor<2x8x64xf32> {
    %c0_i64 = arith.constant 0 : i64
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant 0xFF800000 : f32
    %cst_1 = arith.constant 0.35355339059327379 : f64
    %0 = tensor.empty() : tensor<8x2x64xf32>
    %transposed = linalg.transpose ins(%arg0 : tensor<2x8x64xf32>) outs(%0 : tensor<8x2x64xf32>) permutation = [1, 0, 2] 
    %1 = tensor.empty() : tensor<16x2x64xf32>
    %transposed_2 = linalg.transpose ins(%arg1 : tensor<2x16x64xf32>) outs(%1 : tensor<16x2x64xf32>) permutation = [1, 0, 2] 
    %extracted_slice = tensor.extract_slice %arg2[0, 0] [64, 64] [1, 1] : tensor<192x64xf32> to tensor<64x64xf32>
    %extracted_slice_3 = tensor.extract_slice %arg2[64, 0] [128, 64] [1, 1] : tensor<192x64xf32> to tensor<128x64xf32>
    %extracted_slice_4 = tensor.extract_slice %arg3[0] [64] [1] : tensor<192xf32> to tensor<64xf32>
    %extracted_slice_5 = tensor.extract_slice %arg3[64] [128] [1] : tensor<192xf32> to tensor<128xf32>
    %2 = tensor.empty() : tensor<64x64xf32>
    %transposed_6 = linalg.transpose ins(%extracted_slice : tensor<64x64xf32>) outs(%2 : tensor<64x64xf32>) permutation = [1, 0] 
    %3 = tensor.empty() : tensor<8x64x64xf32>
    %4 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_6 : tensor<64x64xf32>) outs(%3 : tensor<8x64x64xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<8x64x64xf32>
    %5 = linalg.fill ins(%cst : f32) outs(%0 : tensor<8x2x64xf32>) -> tensor<8x2x64xf32>
    %6 = linalg.batch_matmul ins(%transposed, %4 : tensor<8x2x64xf32>, tensor<8x64x64xf32>) outs(%5 : tensor<8x2x64xf32>) -> tensor<8x2x64xf32>
    %7 = linalg.generic {indexing_maps = [#map1, #map2, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%6, %extracted_slice_4 : tensor<8x2x64xf32>, tensor<64xf32>) outs(%0 : tensor<8x2x64xf32>) {
    ^bb0(%in: f32, %in_27: f32, %out: f32):
      %41 = arith.addf %in, %in_27 : f32
      linalg.yield %41 : f32
    } -> tensor<8x2x64xf32>
    %8 = tensor.empty() : tensor<64x128xf32>
    %transposed_7 = linalg.transpose ins(%extracted_slice_3 : tensor<128x64xf32>) outs(%8 : tensor<64x128xf32>) permutation = [1, 0] 
    %9 = tensor.empty() : tensor<16x64x128xf32>
    %10 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_7 : tensor<64x128xf32>) outs(%9 : tensor<16x64x128xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<16x64x128xf32>
    %11 = tensor.empty() : tensor<16x2x128xf32>
    %12 = linalg.fill ins(%cst : f32) outs(%11 : tensor<16x2x128xf32>) -> tensor<16x2x128xf32>
    %13 = linalg.batch_matmul ins(%transposed_2, %10 : tensor<16x2x64xf32>, tensor<16x64x128xf32>) outs(%12 : tensor<16x2x128xf32>) -> tensor<16x2x128xf32>
    %14 = linalg.generic {indexing_maps = [#map1, #map2, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%13, %extracted_slice_5 : tensor<16x2x128xf32>, tensor<128xf32>) outs(%11 : tensor<16x2x128xf32>) {
    ^bb0(%in: f32, %in_27: f32, %out: f32):
      %41 = arith.addf %in, %in_27 : f32
      linalg.yield %41 : f32
    } -> tensor<16x2x128xf32>
    %expanded = tensor.expand_shape %14 [[0, 1], [2], [3, 4]] output_shape [1, 16, 2, 2, 64] : tensor<16x2x128xf32> into tensor<1x16x2x2x64xf32>
    %15 = tensor.empty() : tensor<2x16x2x1x64xf32>
    %transposed_8 = linalg.transpose ins(%expanded : tensor<1x16x2x2x64xf32>) outs(%15 : tensor<2x16x2x1x64xf32>) permutation = [3, 1, 2, 0, 4] 
    %collapsed = tensor.collapse_shape %transposed_8 [[0], [1], [2, 3], [4]] : tensor<2x16x2x1x64xf32> into tensor<2x16x2x64xf32>
    %extracted_slice_9 = tensor.extract_slice %collapsed[0, 0, 0, 0] [1, 16, 2, 64] [1, 1, 1, 1] : tensor<2x16x2x64xf32> to tensor<1x16x2x64xf32>
    %extracted_slice_10 = tensor.extract_slice %collapsed[1, 0, 0, 0] [1, 16, 2, 64] [1, 1, 1, 1] : tensor<2x16x2x64xf32> to tensor<1x16x2x64xf32>
    %collapsed_11 = tensor.collapse_shape %7 [[0], [1, 2]] : tensor<8x2x64xf32> into tensor<8x128xf32>
    %expanded_12 = tensor.expand_shape %collapsed_11 [[0], [1, 2]] output_shape [8, 16, 8] : tensor<8x128xf32> into tensor<8x16x8xf32>
    %16 = tensor.empty() : tensor<16x8x8xf32>
    %transposed_13 = linalg.transpose ins(%expanded_12 : tensor<8x16x8xf32>) outs(%16 : tensor<16x8x8xf32>) permutation = [1, 0, 2] 
    %collapsed_14 = tensor.collapse_shape %extracted_slice_9 [[0, 1], [2, 3]] : tensor<1x16x2x64xf32> into tensor<16x128xf32>
    %expanded_15 = tensor.expand_shape %collapsed_14 [[0], [1, 2]] output_shape [16, 16, 8] : tensor<16x128xf32> into tensor<16x16x8xf32>
    %collapsed_16 = tensor.collapse_shape %extracted_slice_10 [[0, 1], [2, 3]] : tensor<1x16x2x64xf32> into tensor<16x128xf32>
    %expanded_17 = tensor.expand_shape %collapsed_16 [[0], [1, 2]] output_shape [16, 16, 8] : tensor<16x128xf32> into tensor<16x16x8xf32>
    %17 = tensor.empty() : tensor<16x16x8xf32>
    %transposed_18 = linalg.transpose ins(%expanded_17 : tensor<16x16x8xf32>) outs(%17 : tensor<16x16x8xf32>) permutation = [1, 0, 2] 
    %18 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_13 : tensor<16x8x8xf32>) outs(%16 : tensor<16x8x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %41 = arith.truncf %cst_1 : f64 to f32
      %42 = arith.mulf %in, %41 : f32
      linalg.yield %42 : f32
    } -> tensor<16x8x8xf32>
    %19 = tensor.empty() : tensor<16x8x16xf32>
    %transposed_19 = linalg.transpose ins(%expanded_15 : tensor<16x16x8xf32>) outs(%19 : tensor<16x8x16xf32>) permutation = [1, 2, 0] 
    %20 = linalg.fill ins(%cst : f32) outs(%19 : tensor<16x8x16xf32>) -> tensor<16x8x16xf32>
    %21 = linalg.batch_matmul ins(%18, %transposed_19 : tensor<16x8x8xf32>, tensor<16x8x16xf32>) outs(%20 : tensor<16x8x16xf32>) -> tensor<16x8x16xf32>
    %22 = tensor.empty() : tensor<16x8xi64>
    %23 = linalg.fill ins(%c0_i64 : i64) outs(%22 : tensor<16x8xi64>) -> tensor<16x8xi64>
    %24 = tensor.empty() : tensor<16x8xf32>
    %25 = linalg.fill ins(%cst_0 : f32) outs(%24 : tensor<16x8xf32>) -> tensor<16x8xf32>
    %26:2 = linalg.generic {indexing_maps = [#map1, #map3, #map3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%21 : tensor<16x8x16xf32>) outs(%25, %23 : tensor<16x8xf32>, tensor<16x8xi64>) {
    ^bb0(%in: f32, %out: f32, %out_27: i64):
      %41 = linalg.index 2 : index
      %42 = arith.index_cast %41 : index to i64
      %43 = arith.maximumf %in, %out : f32
      %44 = arith.cmpf ogt, %in, %out : f32
      %45 = arith.select %44, %42, %out_27 : i64
      linalg.yield %43, %45 : f32, i64
    } -> (tensor<16x8xf32>, tensor<16x8xi64>)
    %expanded_20 = tensor.expand_shape %26#0 [[0], [1, 2]] output_shape [16, 8, 1] : tensor<16x8xf32> into tensor<16x8x1xf32>
    %27 = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%21, %expanded_20 : tensor<16x8x16xf32>, tensor<16x8x1xf32>) outs(%19 : tensor<16x8x16xf32>) {
    ^bb0(%in: f32, %in_27: f32, %out: f32):
      %41 = arith.subf %in, %in_27 : f32
      linalg.yield %41 : f32
    } -> tensor<16x8x16xf32>
    %28 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%27 : tensor<16x8x16xf32>) outs(%19 : tensor<16x8x16xf32>) {
    ^bb0(%in: f32, %out: f32):
      %41 = math.exp %in : f32
      linalg.yield %41 : f32
    } -> tensor<16x8x16xf32>
    %29 = tensor.empty() : tensor<16x8x1xf32>
    %30 = linalg.fill ins(%cst : f32) outs(%29 : tensor<16x8x1xf32>) -> tensor<16x8x1xf32>
    %31 = linalg.generic {indexing_maps = [#map1, #map4], iterator_types = ["parallel", "parallel", "reduction"]} ins(%28 : tensor<16x8x16xf32>) outs(%30 : tensor<16x8x1xf32>) {
    ^bb0(%in: f32, %out: f32):
      %41 = arith.addf %in, %out : f32
      linalg.yield %41 : f32
    } -> tensor<16x8x1xf32>
    %32 = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%28, %31 : tensor<16x8x16xf32>, tensor<16x8x1xf32>) outs(%19 : tensor<16x8x16xf32>) {
    ^bb0(%in: f32, %in_27: f32, %out: f32):
      %41 = arith.divf %in, %in_27 : f32
      linalg.yield %41 : f32
    } -> tensor<16x8x16xf32>
    %33 = linalg.fill ins(%cst : f32) outs(%16 : tensor<16x8x8xf32>) -> tensor<16x8x8xf32>
    %34 = linalg.batch_matmul ins(%32, %transposed_18 : tensor<16x8x16xf32>, tensor<16x16x8xf32>) outs(%33 : tensor<16x8x8xf32>) -> tensor<16x8x8xf32>
    %35 = tensor.empty() : tensor<8x16x8xf32>
    %transposed_21 = linalg.transpose ins(%34 : tensor<16x8x8xf32>) outs(%35 : tensor<8x16x8xf32>) permutation = [1, 0, 2] 
    %collapsed_22 = tensor.collapse_shape %transposed_21 [[0, 1, 2]] : tensor<8x16x8xf32> into tensor<1024xf32>
    %expanded_23 = tensor.expand_shape %collapsed_22 [[0, 1]] output_shape [16, 64] : tensor<1024xf32> into tensor<16x64xf32>
    %transposed_24 = linalg.transpose ins(%arg4 : tensor<64x64xf32>) outs(%2 : tensor<64x64xf32>) permutation = [1, 0] 
    %36 = tensor.empty() : tensor<16x64xf32>
    %37 = linalg.fill ins(%cst : f32) outs(%36 : tensor<16x64xf32>) -> tensor<16x64xf32>
    %38 = linalg.matmul ins(%expanded_23, %transposed_24 : tensor<16x64xf32>, tensor<64x64xf32>) outs(%37 : tensor<16x64xf32>) -> tensor<16x64xf32>
    %39 = linalg.generic {indexing_maps = [#map5, #map6, #map5], iterator_types = ["parallel", "parallel"]} ins(%38, %arg5 : tensor<16x64xf32>, tensor<64xf32>) outs(%36 : tensor<16x64xf32>) {
    ^bb0(%in: f32, %in_27: f32, %out: f32):
      %41 = arith.addf %in, %in_27 : f32
      linalg.yield %41 : f32
    } -> tensor<16x64xf32>
    %expanded_25 = tensor.expand_shape %39 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
    %40 = tensor.empty() : tensor<2x8x64xf32>
    %transposed_26 = linalg.transpose ins(%expanded_25 : tensor<8x2x64xf32>) outs(%40 : tensor<2x8x64xf32>) permutation = [1, 0, 2] 
    return %transposed_26 : tensor<2x8x64xf32>
  }
}
)",
        "GraphModule",
        {},
        []() -> TensorF32 {
            return TensorF32::empty({2, 8, 64});
        },
        TensorF32::randn({2, 8, 64}),
        TensorF32::randn({2, 16, 64}),
        TensorF32::rand({192, 64}, -a, a),
        TensorF32::zeros({192}),
        TensorF32::rand({64, 64}, -b, b),
        TensorF32::zeros({64})
    );
}

TEST(AttentionTest, CrossAttentionLarge) {
    const float a = sqrtf(6.0f / (128.0f + 384.0f));
    const float b = sqrtf(1.0f / 128.0f);
    check<TensorF32, TensorF32, TensorF32, TensorF32, TensorF32, TensorF32, TensorF32>(
        R"(
#map = affine_map<(d0, d1, d2) -> (d1, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d2)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1)>
#map4 = affine_map<(d0, d1, d2) -> (d0, d1, 0)>
#map5 = affine_map<(d0, d1) -> (d0, d1)>
#map6 = affine_map<(d0, d1) -> (d1)>
module {
  func.func @GraphModule(%arg0: tensor<1x4x128xf32>, %arg1: tensor<1x64x128xf32>, %arg2: tensor<384x128xf32>, %arg3: tensor<384xf32>, %arg4: tensor<128x128xf32>, %arg5: tensor<128xf32>) -> tensor<1x4x128xf32> {
    %c0_i64 = arith.constant 0 : i64
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant 0xFF800000 : f32
    %cst_1 = arith.constant 0.17677669529663689 : f64
    %0 = tensor.empty() : tensor<4x1x128xf32>
    %transposed = linalg.transpose ins(%arg0 : tensor<1x4x128xf32>) outs(%0 : tensor<4x1x128xf32>) permutation = [1, 0, 2] 
    %1 = tensor.empty() : tensor<64x1x128xf32>
    %transposed_2 = linalg.transpose ins(%arg1 : tensor<1x64x128xf32>) outs(%1 : tensor<64x1x128xf32>) permutation = [1, 0, 2] 
    %extracted_slice = tensor.extract_slice %arg2[0, 0] [128, 128] [1, 1] : tensor<384x128xf32> to tensor<128x128xf32>
    %extracted_slice_3 = tensor.extract_slice %arg2[128, 0] [256, 128] [1, 1] : tensor<384x128xf32> to tensor<256x128xf32>
    %extracted_slice_4 = tensor.extract_slice %arg3[0] [128] [1] : tensor<384xf32> to tensor<128xf32>
    %extracted_slice_5 = tensor.extract_slice %arg3[128] [256] [1] : tensor<384xf32> to tensor<256xf32>
    %2 = tensor.empty() : tensor<128x128xf32>
    %transposed_6 = linalg.transpose ins(%extracted_slice : tensor<128x128xf32>) outs(%2 : tensor<128x128xf32>) permutation = [1, 0] 
    %3 = tensor.empty() : tensor<4x128x128xf32>
    %4 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_6 : tensor<128x128xf32>) outs(%3 : tensor<4x128x128xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<4x128x128xf32>
    %5 = linalg.fill ins(%cst : f32) outs(%0 : tensor<4x1x128xf32>) -> tensor<4x1x128xf32>
    %6 = linalg.batch_matmul ins(%transposed, %4 : tensor<4x1x128xf32>, tensor<4x128x128xf32>) outs(%5 : tensor<4x1x128xf32>) -> tensor<4x1x128xf32>
    %7 = linalg.generic {indexing_maps = [#map1, #map2, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%6, %extracted_slice_4 : tensor<4x1x128xf32>, tensor<128xf32>) outs(%0 : tensor<4x1x128xf32>) {
    ^bb0(%in: f32, %in_26: f32, %out: f32):
      %41 = arith.addf %in, %in_26 : f32
      linalg.yield %41 : f32
    } -> tensor<4x1x128xf32>
    %8 = tensor.empty() : tensor<128x256xf32>
    %transposed_7 = linalg.transpose ins(%extracted_slice_3 : tensor<256x128xf32>) outs(%8 : tensor<128x256xf32>) permutation = [1, 0] 
    %9 = tensor.empty() : tensor<64x128x256xf32>
    %10 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_7 : tensor<128x256xf32>) outs(%9 : tensor<64x128x256xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<64x128x256xf32>
    %11 = tensor.empty() : tensor<64x1x256xf32>
    %12 = linalg.fill ins(%cst : f32) outs(%11 : tensor<64x1x256xf32>) -> tensor<64x1x256xf32>
    %13 = linalg.batch_matmul ins(%transposed_2, %10 : tensor<64x1x128xf32>, tensor<64x128x256xf32>) outs(%12 : tensor<64x1x256xf32>) -> tensor<64x1x256xf32>
    %14 = linalg.generic {indexing_maps = [#map1, #map2, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%13, %extracted_slice_5 : tensor<64x1x256xf32>, tensor<256xf32>) outs(%11 : tensor<64x1x256xf32>) {
    ^bb0(%in: f32, %in_26: f32, %out: f32):
      %41 = arith.addf %in, %in_26 : f32
      linalg.yield %41 : f32
    } -> tensor<64x1x256xf32>
    %expanded = tensor.expand_shape %14 [[0, 1], [2], [3, 4]] output_shape [1, 64, 1, 2, 128] : tensor<64x1x256xf32> into tensor<1x64x1x2x128xf32>
    %15 = tensor.empty() : tensor<2x64x1x1x128xf32>
    %transposed_8 = linalg.transpose ins(%expanded : tensor<1x64x1x2x128xf32>) outs(%15 : tensor<2x64x1x1x128xf32>) permutation = [3, 1, 2, 0, 4] 
    %collapsed = tensor.collapse_shape %transposed_8 [[0], [1], [2, 3], [4]] : tensor<2x64x1x1x128xf32> into tensor<2x64x1x128xf32>
    %extracted_slice_9 = tensor.extract_slice %collapsed[0, 0, 0, 0] [1, 64, 1, 128] [1, 1, 1, 1] : tensor<2x64x1x128xf32> to tensor<1x64x1x128xf32>
    %extracted_slice_10 = tensor.extract_slice %collapsed[1, 0, 0, 0] [1, 64, 1, 128] [1, 1, 1, 1] : tensor<2x64x1x128xf32> to tensor<1x64x1x128xf32>
    %collapsed_11 = tensor.collapse_shape %7 [[0], [1, 2]] : tensor<4x1x128xf32> into tensor<4x128xf32>
    %expanded_12 = tensor.expand_shape %collapsed_11 [[0], [1, 2]] output_shape [4, 4, 32] : tensor<4x128xf32> into tensor<4x4x32xf32>
    %16 = tensor.empty() : tensor<4x4x32xf32>
    %transposed_13 = linalg.transpose ins(%expanded_12 : tensor<4x4x32xf32>) outs(%16 : tensor<4x4x32xf32>) permutation = [1, 0, 2] 
    %collapsed_14 = tensor.collapse_shape %extracted_slice_9 [[0, 1], [2, 3]] : tensor<1x64x1x128xf32> into tensor<64x128xf32>
    %expanded_15 = tensor.expand_shape %collapsed_14 [[0], [1, 2]] output_shape [64, 4, 32] : tensor<64x128xf32> into tensor<64x4x32xf32>
    %collapsed_16 = tensor.collapse_shape %extracted_slice_10 [[0, 1], [2, 3]] : tensor<1x64x1x128xf32> into tensor<64x128xf32>
    %expanded_17 = tensor.expand_shape %collapsed_16 [[0], [1, 2]] output_shape [64, 4, 32] : tensor<64x128xf32> into tensor<64x4x32xf32>
    %17 = tensor.empty() : tensor<4x64x32xf32>
    %transposed_18 = linalg.transpose ins(%expanded_17 : tensor<64x4x32xf32>) outs(%17 : tensor<4x64x32xf32>) permutation = [1, 0, 2] 
    %18 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%transposed_13 : tensor<4x4x32xf32>) outs(%16 : tensor<4x4x32xf32>) {
    ^bb0(%in: f32, %out: f32):
      %41 = arith.truncf %cst_1 : f64 to f32
      %42 = arith.mulf %in, %41 : f32
      linalg.yield %42 : f32
    } -> tensor<4x4x32xf32>
    %19 = tensor.empty() : tensor<4x32x64xf32>
    %transposed_19 = linalg.transpose ins(%expanded_15 : tensor<64x4x32xf32>) outs(%19 : tensor<4x32x64xf32>) permutation = [1, 2, 0] 
    %20 = tensor.empty() : tensor<4x4x64xf32>
    %21 = linalg.fill ins(%cst : f32) outs(%20 : tensor<4x4x64xf32>) -> tensor<4x4x64xf32>
    %22 = linalg.batch_matmul ins(%18, %transposed_19 : tensor<4x4x32xf32>, tensor<4x32x64xf32>) outs(%21 : tensor<4x4x64xf32>) -> tensor<4x4x64xf32>
    %23 = tensor.empty() : tensor<4x4xi64>
    %24 = linalg.fill ins(%c0_i64 : i64) outs(%23 : tensor<4x4xi64>) -> tensor<4x4xi64>
    %25 = tensor.empty() : tensor<4x4xf32>
    %26 = linalg.fill ins(%cst_0 : f32) outs(%25 : tensor<4x4xf32>) -> tensor<4x4xf32>
    %27:2 = linalg.generic {indexing_maps = [#map1, #map3, #map3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%22 : tensor<4x4x64xf32>) outs(%26, %24 : tensor<4x4xf32>, tensor<4x4xi64>) {
    ^bb0(%in: f32, %out: f32, %out_26: i64):
      %41 = linalg.index 2 : index
      %42 = arith.index_cast %41 : index to i64
      %43 = arith.maximumf %in, %out : f32
      %44 = arith.cmpf ogt, %in, %out : f32
      %45 = arith.select %44, %42, %out_26 : i64
      linalg.yield %43, %45 : f32, i64
    } -> (tensor<4x4xf32>, tensor<4x4xi64>)
    %expanded_20 = tensor.expand_shape %27#0 [[0], [1, 2]] output_shape [4, 4, 1] : tensor<4x4xf32> into tensor<4x4x1xf32>
    %28 = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%22, %expanded_20 : tensor<4x4x64xf32>, tensor<4x4x1xf32>) outs(%20 : tensor<4x4x64xf32>) {
    ^bb0(%in: f32, %in_26: f32, %out: f32):
      %41 = arith.subf %in, %in_26 : f32
      linalg.yield %41 : f32
    } -> tensor<4x4x64xf32>
    %29 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%28 : tensor<4x4x64xf32>) outs(%20 : tensor<4x4x64xf32>) {
    ^bb0(%in: f32, %out: f32):
      %41 = math.exp %in : f32
      linalg.yield %41 : f32
    } -> tensor<4x4x64xf32>
    %30 = tensor.empty() : tensor<4x4x1xf32>
    %31 = linalg.fill ins(%cst : f32) outs(%30 : tensor<4x4x1xf32>) -> tensor<4x4x1xf32>
    %32 = linalg.generic {indexing_maps = [#map1, #map4], iterator_types = ["parallel", "parallel", "reduction"]} ins(%29 : tensor<4x4x64xf32>) outs(%31 : tensor<4x4x1xf32>) {
    ^bb0(%in: f32, %out: f32):
      %41 = arith.addf %in, %out : f32
      linalg.yield %41 : f32
    } -> tensor<4x4x1xf32>
    %33 = linalg.generic {indexing_maps = [#map1, #map4, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%29, %32 : tensor<4x4x64xf32>, tensor<4x4x1xf32>) outs(%20 : tensor<4x4x64xf32>) {
    ^bb0(%in: f32, %in_26: f32, %out: f32):
      %41 = arith.divf %in, %in_26 : f32
      linalg.yield %41 : f32
    } -> tensor<4x4x64xf32>
    %34 = linalg.fill ins(%cst : f32) outs(%16 : tensor<4x4x32xf32>) -> tensor<4x4x32xf32>
    %35 = linalg.batch_matmul ins(%33, %transposed_18 : tensor<4x4x64xf32>, tensor<4x64x32xf32>) outs(%34 : tensor<4x4x32xf32>) -> tensor<4x4x32xf32>
    %transposed_21 = linalg.transpose ins(%35 : tensor<4x4x32xf32>) outs(%16 : tensor<4x4x32xf32>) permutation = [1, 0, 2] 
    %collapsed_22 = tensor.collapse_shape %transposed_21 [[0], [1, 2]] : tensor<4x4x32xf32> into tensor<4x128xf32>
    %transposed_23 = linalg.transpose ins(%arg4 : tensor<128x128xf32>) outs(%2 : tensor<128x128xf32>) permutation = [1, 0] 
    %36 = tensor.empty() : tensor<4x128xf32>
    %37 = linalg.fill ins(%cst : f32) outs(%36 : tensor<4x128xf32>) -> tensor<4x128xf32>
    %38 = linalg.matmul ins(%collapsed_22, %transposed_23 : tensor<4x128xf32>, tensor<128x128xf32>) outs(%37 : tensor<4x128xf32>) -> tensor<4x128xf32>
    %39 = linalg.generic {indexing_maps = [#map5, #map6, #map5], iterator_types = ["parallel", "parallel"]} ins(%38, %arg5 : tensor<4x128xf32>, tensor<128xf32>) outs(%36 : tensor<4x128xf32>) {
    ^bb0(%in: f32, %in_26: f32, %out: f32):
      %41 = arith.addf %in, %in_26 : f32
      linalg.yield %41 : f32
    } -> tensor<4x128xf32>
    %expanded_24 = tensor.expand_shape %39 [[0], [1, 2]] output_shape [4, 1, 128] : tensor<4x128xf32> into tensor<4x1x128xf32>
    %40 = tensor.empty() : tensor<1x4x128xf32>
    %transposed_25 = linalg.transpose ins(%expanded_24 : tensor<4x1x128xf32>) outs(%40 : tensor<1x4x128xf32>) permutation = [1, 0, 2] 
    return %transposed_25 : tensor<1x4x128xf32>
  }
}
)",
        "GraphModule",
        {},
        []() -> TensorF32 {
            return TensorF32::empty({1, 4, 128});
        },
        TensorF32::randn({1, 4, 128}),
        TensorF32::randn({1, 64, 128}),
        TensorF32::rand({384, 128}, -a, a),
        TensorF32::zeros({384}),
        TensorF32::rand({128, 128}, -b, b),
        TensorF32::zeros({128})
    );
}
