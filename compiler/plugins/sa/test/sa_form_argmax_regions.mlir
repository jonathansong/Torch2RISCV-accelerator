// sa-form-argmax-regions (docs/device_argmax_design.md §8, A3): decode's
// lm_head (the GEMV), its dequantizing epilogue and greedy decoding's block
// argmax in one flow.dispatch.region. The epilogue's 1-D generics get copies
// over the GEMV's [N / D, D] (their [N] inputs expanded, scalars as they are),
// the logits' reshape for the result moves after the region.
// RUN: iree-opt --iree-sa-form-argmax-regions="force=true" %s | FileCheck %s

#x = affine_map<(d0, d1, d2) -> (d2)>
#w = affine_map<(d0, d1, d2) -> (d0, d2, d1)>
#o = affine_map<(d0, d1, d2) -> (d0, d1)>
#id = affine_map<(d0) -> (d0)>
#sc = affine_map<(d0) -> ()>
#r2 = affine_map<(d0, d1) -> (d0, d1)>
#r1 = affine_map<(d0, d1) -> (d0)>
// CHECK-LABEL: func.func @lm_head_argmax
// the column scales seen as [8, 16] (outside: a reshape of the argument)
// CHECK:       %[[SW:.+]] = tensor.expand_shape %{{.+}} {{\[\[}}0, 1]] output_shape [8, 16] : tensor<128xf32> into tensor<8x16xf32>
// CHECK:       %[[R:.+]]:3 = flow.dispatch.region -> (tensor<2xi32>, tensor<2xf32>, tensor<128xf32>)
// CHECK:         %[[ACC:.+]] = linalg.generic {{.*}}iterator_types = ["parallel", "parallel", "reduction"]
// the epilogue over the accumulator's [8, 16]
// CHECK:         linalg.generic {{.*}}iterator_types = ["parallel", "parallel"]} ins(%[[ACC]], %[[SW]] : tensor<8x16xi32>, tensor<8x16xf32>)
// CHECK:           arith.sitofp
// CHECK:         %[[LG:.+]] = linalg.generic {{.*}}iterator_types = ["parallel", "parallel"]} ins(%{{.+}}, %{{.+}} : tensor<8x16xf32>, tensor<f32>)
// CHECK:         %[[FLAT:.+]] = tensor.collapse_shape %[[LG]] {{\[\[}}0, 1]] : tensor<8x16xf32> into tensor<128xf32>
// CHECK:         tensor.expand_shape %[[FLAT]] {{\[\[}}0, 1]] output_shape [2, 64]
// CHECK:           arith.cmpf ogt
// CHECK:           arith.trunci
// CHECK:         flow.return %{{.+}}, %{{.+}}, %[[FLAT]]
// CHECK:       tensor.expand_shape %[[R]]#2 {{\[\[}}0, 1, 2]] output_shape [1, 1, 128]
func.func @lm_head_argmax(%xq: tensor<32xi8>, %wq: tensor<8x32x16xi8>, %sw: tensor<128xf32>, %s: tensor<f32>)
    -> (tensor<1x1x128xf32>, tensor<2xf32>, tensor<2xi32>) {
  %c0 = arith.constant 0 : i32
  %z64 = arith.constant 0 : i64
  %ninf = arith.constant 0xFF800000 : f32
  %cst = arith.constant 0.00787401571 : f32
  %e = tensor.empty() : tensor<8x16xi32>
  %z = linalg.fill ins(%c0 : i32) outs(%e : tensor<8x16xi32>) -> tensor<8x16xi32>
  %acc = linalg.generic {indexing_maps = [#x, #w, #o], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%xq, %wq : tensor<32xi8>, tensor<8x32x16xi8>) outs(%z : tensor<8x16xi32>) {
  ^bb0(%a: i8, %b: i8, %c: i32):
    %0 = arith.extsi %a : i8 to i32
    %1 = arith.extsi %b : i8 to i32
    %2 = arith.muli %0, %1 : i32
    %3 = arith.addi %c, %2 : i32
    linalg.yield %3 : i32
  } -> tensor<8x16xi32>
  %flat = tensor.collapse_shape %acc [[0, 1]] : tensor<8x16xi32> into tensor<128xi32>
  %e1 = tensor.empty() : tensor<128xf32>
  %f = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel"]}
      ins(%flat, %sw : tensor<128xi32>, tensor<128xf32>) outs(%e1 : tensor<128xf32>) {
  ^bb0(%a: i32, %b: f32, %c: f32):
    %0 = arith.sitofp %a : i32 to f32
    %1 = arith.mulf %0, %b : f32
    linalg.yield %1 : f32
  } -> tensor<128xf32>
  %e2 = tensor.empty() : tensor<128xf32>
  %lg = linalg.generic {indexing_maps = [#id, #sc, #id], iterator_types = ["parallel"]}
      ins(%f, %s : tensor<128xf32>, tensor<f32>) outs(%e2 : tensor<128xf32>) {
  ^bb0(%a: f32, %b: f32, %c: f32):
    %0 = arith.mulf %b, %cst : f32
    %1 = arith.mulf %a, %0 : f32
    linalg.yield %1 : f32
  } -> tensor<128xf32>
  %out = tensor.expand_shape %lg [[0, 1, 2]] output_shape [1, 1, 128] : tensor<128xf32> into tensor<1x1x128xf32>
  %blocks = tensor.expand_shape %lg [[0, 1]] output_shape [2, 64] : tensor<128xf32> into tensor<2x64xf32>
  %em = tensor.empty() : tensor<2xf32>
  %m0 = linalg.fill ins(%ninf : f32) outs(%em : tensor<2xf32>) -> tensor<2xf32>
  %ei = tensor.empty() : tensor<2xi64>
  %i0 = linalg.fill ins(%z64 : i64) outs(%ei : tensor<2xi64>) -> tensor<2xi64>
  %mi:2 = linalg.generic {indexing_maps = [#r2, #r1, #r1], iterator_types = ["parallel", "reduction"]}
      ins(%blocks : tensor<2x64xf32>) outs(%m0, %i0 : tensor<2xf32>, tensor<2xi64>) {
  ^bb0(%in: f32, %m: f32, %i: i64):
    %0 = linalg.index 1 : index
    %1 = arith.index_cast %0 : index to i64
    %2 = arith.maximumf %in, %m : f32
    %3 = arith.cmpf ogt, %in, %m : f32
    %4 = arith.select %3, %1, %i : i64
    linalg.yield %2, %4 : f32, i64
  } -> (tensor<2xf32>, tensor<2xi64>)
  %e3 = tensor.empty() : tensor<2xi32>
  %idx = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%mi#1 : tensor<2xi64>) outs(%e3 : tensor<2xi32>) {
  ^bb0(%a: i64, %b: i32):
    %0 = arith.trunci %a : i64 to i32
    linalg.yield %0 : i32
  } -> tensor<2xi32>
  return %out, %mi#0, %idx : tensor<1x1x128xf32>, tensor<2xf32>, tensor<2xi32>
}
