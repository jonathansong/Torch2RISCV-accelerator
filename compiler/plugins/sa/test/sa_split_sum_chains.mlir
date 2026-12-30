// A fused MoE layer's sum of terms (docs/moe_small_items_design.md K1): one generic per term, the
// partial sums in their order (bit-exact), the rest of the body last; a widely shared zero fill
// becomes one per contraction. Only in a fused MoE layer: an int8 contraction of an x computed
// in the function.
// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(func.func(sa-unshare-fills,sa-split-sum-chains))" %s | FileCheck %s

#id = affine_map<(d0) -> (d0)>
#sc = affine_map<(d0) -> ()>
#x = affine_map<(d0, d1, d2) -> (d2)>
#w = affine_map<(d0, d1, d2) -> (d0, d2, d1)>
#o = affine_map<(d0, d1, d2) -> (d0, d1)>

// CHECK-LABEL: func.func @sum_of_three
// CHECK-DAG:   %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-COUNT-3: linalg.fill
// CHECK:       %[[S0:.*]] = linalg.generic {{.*}} ins(%{{.*}}, %{{.*}} : tensor<16xf32>, tensor<f32>)
// CHECK:         %[[M0:.*]] = arith.mulf
// CHECK:         arith.addf %[[M0]], %[[ZERO]]
// CHECK:       %[[S1:.*]] = linalg.generic {{.*}} ins(%{{.*}}, %{{.*}}, %[[S0]] : tensor<16xf32>, tensor<f32>, tensor<16xf32>)
// CHECK:         ^bb0(%{{.*}}: f32, %{{.*}}: f32, %[[P0:.*]]: f32, %{{.*}}: f32):
// CHECK:         %[[M1:.*]] = arith.mulf
// CHECK:         arith.addf %[[P0]], %[[M1]]
// CHECK:       %[[S2:.*]] = linalg.generic {{.*}} ins(%{{.*}}, %{{.*}}, %[[S1]] : tensor<16xf32>, tensor<f32>, tensor<16xf32>)
// CHECK:       linalg.generic {{.*}} ins(%{{.*}}, %[[S2]] : tensor<16xf32>, tensor<16xf32>)
// CHECK:         arith.mulf
// CHECK:         arith.addf
// CHECK-NOT:   linalg.generic
// CHECK:       return
func.func @sum_of_three(%xf: tensor<16xf32>, %w: tensor<1x16x16xi8>, %t0: tensor<16xf32>, %t1: tensor<16xf32>,
                        %t2: tensor<16xf32>, %s0: tensor<f32>, %s1: tensor<f32>, %s2: tensor<f32>,
                        %res: tensor<16xf32>) -> (tensor<1x16xi32>, tensor<1x16xi32>, tensor<1x16xi32>, tensor<16xf32>) {
  %c0 = arith.constant 0 : i32
  %z = arith.constant 0.0 : f32
  %half = arith.constant 0.5 : f32
  // x computed here (an expert's h_q), read by three contractions sharing one fill
  %xe = tensor.empty() : tensor<16xi8>
  %x = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]} ins(%xf : tensor<16xf32>) outs(%xe : tensor<16xi8>) {
  ^bb0(%a: f32, %b: i8):
    %q = arith.fptosi %a : f32 to i8
    linalg.yield %q : i8
  } -> tensor<16xi8>
  %ae = tensor.empty() : tensor<1x16xi32>
  %f = linalg.fill ins(%c0 : i32) outs(%ae : tensor<1x16xi32>) -> tensor<1x16xi32>
  %d0 = linalg.generic {indexing_maps = [#x, #w, #o], iterator_types = ["parallel", "parallel", "reduction"]} ins(%x, %w : tensor<16xi8>, tensor<1x16x16xi8>) outs(%f : tensor<1x16xi32>) {
  ^bb0(%a: i8, %b: i8, %c: i32):
    %a32 = arith.extsi %a : i8 to i32
    %b32 = arith.extsi %b : i8 to i32
    %m = arith.muli %a32, %b32 : i32
    %s = arith.addi %c, %m : i32
    linalg.yield %s : i32
  } -> tensor<1x16xi32>
  %d1 = linalg.generic {indexing_maps = [#x, #w, #o], iterator_types = ["parallel", "parallel", "reduction"]} ins(%x, %w : tensor<16xi8>, tensor<1x16x16xi8>) outs(%f : tensor<1x16xi32>) {
  ^bb0(%a: i8, %b: i8, %c: i32):
    %a32 = arith.extsi %a : i8 to i32
    %b32 = arith.extsi %b : i8 to i32
    %m = arith.muli %a32, %b32 : i32
    %s = arith.addi %c, %m : i32
    linalg.yield %s : i32
  } -> tensor<1x16xi32>
  %d2 = linalg.generic {indexing_maps = [#x, #w, #o], iterator_types = ["parallel", "parallel", "reduction"]} ins(%x, %w : tensor<16xi8>, tensor<1x16x16xi8>) outs(%f : tensor<1x16xi32>) {
  ^bb0(%a: i8, %b: i8, %c: i32):
    %a32 = arith.extsi %a : i8 to i32
    %b32 = arith.extsi %b : i8 to i32
    %m = arith.muli %a32, %b32 : i32
    %s = arith.addi %c, %m : i32
    linalg.yield %s : i32
  } -> tensor<1x16xi32>
  // the terms' sum, then the residual: s = ((t0 s0 + 0) + t1 s1) + t2 s2; out = res + s / 2
  %oe = tensor.empty() : tensor<16xf32>
  %out = linalg.generic {indexing_maps = [#id, #sc, #id, #sc, #id, #sc, #id, #id], iterator_types = ["parallel"]}
      ins(%t0, %s0, %t1, %s1, %t2, %s2, %res : tensor<16xf32>, tensor<f32>, tensor<16xf32>, tensor<f32>, tensor<16xf32>, tensor<f32>, tensor<16xf32>)
      outs(%oe : tensor<16xf32>) {
  ^bb0(%a0: f32, %b0: f32, %a1: f32, %b1: f32, %a2: f32, %b2: f32, %r: f32, %out: f32):
    %m0 = arith.mulf %a0, %b0 : f32
    %p0 = arith.addf %m0, %z : f32
    %m1 = arith.mulf %a1, %b1 : f32
    %p1 = arith.addf %p0, %m1 : f32
    %m2 = arith.mulf %a2, %b2 : f32
    %p2 = arith.addf %p1, %m2 : f32
    %h = arith.mulf %p2, %half : f32
    %y = arith.addf %r, %h : f32
    linalg.yield %y : f32
  } -> tensor<16xf32>
  return %d0, %d1, %d2, %out : tensor<1x16xi32>, tensor<1x16xi32>, tensor<1x16xi32>, tensor<16xf32>
}

// -----

#id = affine_map<(d0) -> (d0)>

// Not a fused MoE layer (no contraction of a computed x): left as it is.
// CHECK-LABEL: func.func @not_moe
// CHECK-COUNT-1: linalg.generic
// CHECK-NOT:   linalg.generic
func.func @not_moe(%t0: tensor<16xf32>, %t1: tensor<16xf32>, %t2: tensor<16xf32>, %t3: tensor<16xf32>) -> tensor<16xf32> {
  %oe = tensor.empty() : tensor<16xf32>
  %out = linalg.generic {indexing_maps = [#id, #id, #id, #id, #id], iterator_types = ["parallel"]}
      ins(%t0, %t1, %t2, %t3 : tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>) outs(%oe : tensor<16xf32>) {
  ^bb0(%a: f32, %b: f32, %c: f32, %d: f32, %out: f32):
    %p0 = arith.addf %a, %b : f32
    %p1 = arith.addf %p0, %c : f32
    %p2 = arith.addf %p1, %d : f32
    linalg.yield %p2 : f32
  } -> tensor<16xf32>
  return %out : tensor<16xf32>
}
