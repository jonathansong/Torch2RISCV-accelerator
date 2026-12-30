// FuseMoeExperts (docs/moe_small_items_design.md §3.2, K1): with a decode Top-k of k > 2, everything that
// depends on it up to the experts' sum (the downs over this layer's table, their epilogues, the sum)
// in one dispatch region; the Top-k's own region stays.
// RUN: iree-opt --split-input-file --iree-sa-fuse-moe-experts="force=true report=true" %s 2>&1 | FileCheck %s

#x = affine_map<(d0, d1) -> (d1)>
#w = affine_map<(d0, d1) -> (d1, d0)>
#o = affine_map<(d0, d1) -> (d0)>
#id = affine_map<(d0) -> (d0)>
// CHECK:       sa fuse-moe-experts: 1 MoE layers in one dispatch each
// CHECK-LABEL: func.func @top3
// CHECK:       %[[R:.+]]:2 = flow.dispatch.region {{.*}} attributes {sa.moe.experts = 4 : i64, sa.moe.kind = "topk", sa.moe.top_k = 3 : i64}
// CHECK:       %[[F:.+]] = flow.dispatch.region -> (tensor<16xf32>) attributes {sa.moe.experts_fused = 3 : i64}
// CHECK:         tensor.extract %[[R]]#1
// CHECK-COUNT-3: linalg.generic {{.*}} iterator_types = ["parallel", "reduction"]
// CHECK:         flow.return
// CHECK:       return %[[F]]
util.global private @table : tensor<4x32x16xi8>
func.func @top3(%x: tensor<32xi8>, %scores: tensor<4xf32>) -> tensor<16xf32> {
  %r:2 = flow.dispatch.region -> (tensor<3xf32>, tensor<3xi32>) attributes {sa.moe.experts = 4 : i64, sa.moe.kind = "topk", sa.moe.top_k = 3 : i64} {
    %v = tensor.empty() : tensor<3xf32>
    %i = tensor.empty() : tensor<3xi32>
    flow.return %v, %i : tensor<3xf32>, tensor<3xi32>
  }
  %table = util.global.load @table : tensor<4x32x16xi8>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %z = arith.constant 0 : i32
  %fe = tensor.empty() : tensor<16xf32>
  %ae = tensor.empty() : tensor<16xi32>
  %a = linalg.fill ins(%z : i32) outs(%ae : tensor<16xi32>) -> tensor<16xi32>
  %i0 = tensor.extract %r#1[%c0] : tensor<3xi32>
  %i1 = tensor.extract %r#1[%c1] : tensor<3xi32>
  %i2 = tensor.extract %r#1[%c2] : tensor<3xi32>
  %x0 = arith.index_cast %i0 : i32 to index
  %x1 = arith.index_cast %i1 : i32 to index
  %x2 = arith.index_cast %i2 : i32 to index
  %t0 = tensor.extract_slice %table[%x0, 0, 0] [1, 32, 16] [1, 1, 1] : tensor<4x32x16xi8> to tensor<32x16xi8>
  %t1 = tensor.extract_slice %table[%x1, 0, 0] [1, 32, 16] [1, 1, 1] : tensor<4x32x16xi8> to tensor<32x16xi8>
  %t2 = tensor.extract_slice %table[%x2, 0, 0] [1, 32, 16] [1, 1, 1] : tensor<4x32x16xi8> to tensor<32x16xi8>
  %acc0 = linalg.generic {indexing_maps = [#x, #w, #o], iterator_types = ["parallel", "reduction"]}
      ins(%x, %t0 : tensor<32xi8>, tensor<32x16xi8>) outs(%a : tensor<16xi32>) {
  ^bb0(%p: i8, %q: i8, %acc: i32):
    %pe = arith.extsi %p : i8 to i32
    %qe = arith.extsi %q : i8 to i32
    %m = arith.muli %pe, %qe : i32
    %s = arith.addi %m, %acc : i32
    linalg.yield %s : i32
  } -> tensor<16xi32>
  %acc1 = linalg.generic {indexing_maps = [#x, #w, #o], iterator_types = ["parallel", "reduction"]}
      ins(%x, %t1 : tensor<32xi8>, tensor<32x16xi8>) outs(%a : tensor<16xi32>) {
  ^bb0(%p: i8, %q: i8, %acc: i32):
    %pe = arith.extsi %p : i8 to i32
    %qe = arith.extsi %q : i8 to i32
    %m = arith.muli %pe, %qe : i32
    %s = arith.addi %m, %acc : i32
    linalg.yield %s : i32
  } -> tensor<16xi32>
  %acc2 = linalg.generic {indexing_maps = [#x, #w, #o], iterator_types = ["parallel", "reduction"]}
      ins(%x, %t2 : tensor<32xi8>, tensor<32x16xi8>) outs(%a : tensor<16xi32>) {
  ^bb0(%p: i8, %q: i8, %acc: i32):
    %pe = arith.extsi %p : i8 to i32
    %qe = arith.extsi %q : i8 to i32
    %m = arith.muli %pe, %qe : i32
    %s = arith.addi %m, %acc : i32
    linalg.yield %s : i32
  } -> tensor<16xi32>
  // the terms' sum, weighted by nothing here: one generic over the three
  %y = linalg.generic {indexing_maps = [#id, #id, #id, #id], iterator_types = ["parallel"]}
      ins(%acc0, %acc1, %acc2 : tensor<16xi32>, tensor<16xi32>, tensor<16xi32>) outs(%fe : tensor<16xf32>) {
  ^bb0(%p: i32, %q: i32, %u: i32, %o: f32):
    %pf = arith.sitofp %p : i32 to f32
    %qf = arith.sitofp %q : i32 to f32
    %uf = arith.sitofp %u : i32 to f32
    %s0 = arith.addf %pf, %qf : f32
    %s1 = arith.addf %s0, %uf : f32
    linalg.yield %s1 : f32
  } -> tensor<16xf32>
  return %y : tensor<16xf32>
}
