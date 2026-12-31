// iree-sa-group-moe-rows (docs/moe_prefill_design.md §4.2, §4.3, G2): an M-row router
// Top-k whose ids are read only by the gathers at (ids[r, j], r) gets the grouping
// (sa.moe.group) in its region.
// RUN: iree-opt --split-input-file --iree-sa-group-moe-rows="force=true" %s | FileCheck %s

// Each (r, j) gathered once: the grouping on the i32 ids in the region, its table
// 1 + 3 * P_max + M k = 17 words (P_max = (4 + 4) / 2).
// CHECK-LABEL: func.func @gathered
// CHECK:       %[[R:.+]]:5 = flow.dispatch.region -> ({{.*}}, tensor<17xi32>)
// CHECK-SAME:    sa.moe.grouped
// CHECK-SAME:    sa.moe.kind = "topk"
// CHECK:         %[[T:.+]]:2 = iree_linalg_ext.topk
// CHECK:         %[[E:.+]] = tensor.empty() : tensor<17xi32>
// CHECK:         %[[G:.+]] = linalg.generic
// CHECK-SAME:      iterator_types = ["parallel", "reduction", "reduction"]
// CHECK-SAME:      ins(%[[T]]#1 : tensor<2x2xi32>) outs(%[[E]] : tensor<17xi32>)
// CHECK-SAME:      sa.moe.group = array<i64: 2, 2, 4, 4>
// CHECK:         flow.return {{.*}}, %[[G]] :
func.func @gathered(%s: tensor<2x4xf32>, %y: tensor<2x4x8xf32>) -> tensor<2x8xf32> {
  %ninf = arith.constant 0xFF800000 : f32
  %imax = arith.constant 2147483647 : i32
  %e0 = tensor.empty() : tensor<2x2xf32>
  %e1 = tensor.empty() : tensor<2x2xi32>
  %f0 = linalg.fill ins(%ninf : f32) outs(%e0 : tensor<2x2xf32>) -> tensor<2x2xf32>
  %f1 = linalg.fill ins(%imax : i32) outs(%e1 : tensor<2x2xi32>) -> tensor<2x2xi32>
  %r:3 = flow.dispatch.region -> (tensor<2x2xf32>, tensor<2x2xi32>, tensor<2x2xi64>) attributes {sa.moe.experts = 4 : i64, sa.moe.kind = "topk", sa.moe.top_k = 2 : i64} {
    %t:2 = iree_linalg_ext.topk {sa.moe.experts = 4 : i64, sa.moe.top_k = 2 : i64} dimension(1) ins(%s : tensor<2x4xf32>) outs(%f0, %f1 : tensor<2x2xf32>, tensor<2x2xi32>) {
    ^bb0(%a: f32, %b: f32):
      %c = arith.cmpf ogt, %a, %b : f32
      iree_linalg_ext.yield %c : i1
    } -> tensor<2x2xf32>, tensor<2x2xi32>
    %x = arith.extsi %t#1 : tensor<2x2xi32> to tensor<2x2xi64>
    flow.return %t#0, %t#1, %x : tensor<2x2xf32>, tensor<2x2xi32>, tensor<2x2xi64>
  }
  %y0 = tensor.extract_slice %y[0, 0, 0] [1, 4, 8] [1, 1, 1] : tensor<2x4x8xf32> to tensor<4x8xf32>
  %i0 = tensor.extract_slice %r#2[0, 0] [1, 2] [1, 1] : tensor<2x2xi64> to tensor<1x2xi64>
  %c0 = tensor.collapse_shape %i0 [[0, 1]] : tensor<1x2xi64> into tensor<2xi64>
  %i00 = tensor.extract_slice %c0[0] [1] [1] : tensor<2xi64> to tensor<1xi64>
  %i01 = tensor.extract_slice %c0[1] [1] [1] : tensor<2xi64> to tensor<1xi64>
  %o0 = tensor.empty() : tensor<1x8xf32>
  %g0 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%i00, %i01 : tensor<1xi64>, tensor<1xi64>) outs(%o0 : tensor<1x8xf32>) {
  ^bb0(%a: i64, %b: i64, %out: f32):
    %j = linalg.index 1 : index
    %ia = arith.index_cast %a : i64 to index
    %va = tensor.extract %y0[%ia, %j] : tensor<4x8xf32>
    %ib = arith.index_cast %b : i64 to index
    %vb = tensor.extract %y0[%ib, %j] : tensor<4x8xf32>
    %sum = arith.addf %va, %vb : f32
    linalg.yield %sum : f32
  } -> tensor<1x8xf32>
  %y1 = tensor.extract_slice %y[1, 0, 0] [1, 4, 8] [1, 1, 1] : tensor<2x4x8xf32> to tensor<4x8xf32>
  %i1 = tensor.extract_slice %r#2[1, 0] [1, 2] [1, 1] : tensor<2x2xi64> to tensor<1x2xi64>
  %c1 = tensor.collapse_shape %i1 [[0, 1]] : tensor<1x2xi64> into tensor<2xi64>
  %i10 = tensor.extract_slice %c1[0] [1] [1] : tensor<2xi64> to tensor<1xi64>
  %i11 = tensor.extract_slice %c1[1] [1] [1] : tensor<2xi64> to tensor<1xi64>
  %o1 = tensor.empty() : tensor<1x8xf32>
  %g1 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%i10, %i11 : tensor<1xi64>, tensor<1xi64>) outs(%o1 : tensor<1x8xf32>) {
  ^bb0(%a: i64, %b: i64, %out: f32):
    %j = linalg.index 1 : index
    %ia = arith.index_cast %a : i64 to index
    %va = tensor.extract %y1[%ia, %j] : tensor<4x8xf32>
    %ib = arith.index_cast %b : i64 to index
    %vb = tensor.extract %y1[%ib, %j] : tensor<4x8xf32>
    %sum = arith.addf %va, %vb : f32
    linalg.yield %sum : f32
  } -> tensor<1x8xf32>
  %out = tensor.concat dim(0) %g0, %g1 : (tensor<1x8xf32>, tensor<1x8xf32>) -> tensor<2x8xf32>
  return %out : tensor<2x8xf32>
}

// -----

// The ids read elsewhere too (returned): no grouping.
// CHECK-LABEL: func.func @ids_returned
// CHECK-NOT:   sa.moe.group
// CHECK:       return
func.func @ids_returned(%s: tensor<2x4xf32>, %y: tensor<2x4x8xf32>) -> (tensor<2x8xf32>, tensor<2x2xi64>) {
  %ninf = arith.constant 0xFF800000 : f32
  %imax = arith.constant 2147483647 : i32
  %e0 = tensor.empty() : tensor<2x2xf32>
  %e1 = tensor.empty() : tensor<2x2xi32>
  %f0 = linalg.fill ins(%ninf : f32) outs(%e0 : tensor<2x2xf32>) -> tensor<2x2xf32>
  %f1 = linalg.fill ins(%imax : i32) outs(%e1 : tensor<2x2xi32>) -> tensor<2x2xi32>
  %r:3 = flow.dispatch.region -> (tensor<2x2xf32>, tensor<2x2xi32>, tensor<2x2xi64>) attributes {sa.moe.experts = 4 : i64, sa.moe.kind = "topk", sa.moe.top_k = 2 : i64} {
    %t:2 = iree_linalg_ext.topk {sa.moe.experts = 4 : i64, sa.moe.top_k = 2 : i64} dimension(1) ins(%s : tensor<2x4xf32>) outs(%f0, %f1 : tensor<2x2xf32>, tensor<2x2xi32>) {
    ^bb0(%a: f32, %b: f32):
      %c = arith.cmpf ogt, %a, %b : f32
      iree_linalg_ext.yield %c : i1
    } -> tensor<2x2xf32>, tensor<2x2xi32>
    %x = arith.extsi %t#1 : tensor<2x2xi32> to tensor<2x2xi64>
    flow.return %t#0, %t#1, %x : tensor<2x2xf32>, tensor<2x2xi32>, tensor<2x2xi64>
  }
  %y0 = tensor.extract_slice %y[0, 0, 0] [1, 4, 8] [1, 1, 1] : tensor<2x4x8xf32> to tensor<4x8xf32>
  %i0 = tensor.extract_slice %r#2[0, 0] [1, 2] [1, 1] : tensor<2x2xi64> to tensor<1x2xi64>
  %c0 = tensor.collapse_shape %i0 [[0, 1]] : tensor<1x2xi64> into tensor<2xi64>
  %i00 = tensor.extract_slice %c0[0] [1] [1] : tensor<2xi64> to tensor<1xi64>
  %i01 = tensor.extract_slice %c0[1] [1] [1] : tensor<2xi64> to tensor<1xi64>
  %o0 = tensor.empty() : tensor<1x8xf32>
  %g0 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%i00, %i01 : tensor<1xi64>, tensor<1xi64>) outs(%o0 : tensor<1x8xf32>) {
  ^bb0(%a: i64, %b: i64, %out: f32):
    %j = linalg.index 1 : index
    %ia = arith.index_cast %a : i64 to index
    %va = tensor.extract %y0[%ia, %j] : tensor<4x8xf32>
    %ib = arith.index_cast %b : i64 to index
    %vb = tensor.extract %y0[%ib, %j] : tensor<4x8xf32>
    %sum = arith.addf %va, %vb : f32
    linalg.yield %sum : f32
  } -> tensor<1x8xf32>
  %y1 = tensor.extract_slice %y[1, 0, 0] [1, 4, 8] [1, 1, 1] : tensor<2x4x8xf32> to tensor<4x8xf32>
  %i1 = tensor.extract_slice %r#2[1, 0] [1, 2] [1, 1] : tensor<2x2xi64> to tensor<1x2xi64>
  %c1 = tensor.collapse_shape %i1 [[0, 1]] : tensor<1x2xi64> into tensor<2xi64>
  %i10 = tensor.extract_slice %c1[0] [1] [1] : tensor<2xi64> to tensor<1xi64>
  %i11 = tensor.extract_slice %c1[1] [1] [1] : tensor<2xi64> to tensor<1xi64>
  %o1 = tensor.empty() : tensor<1x8xf32>
  %g1 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%i10, %i11 : tensor<1xi64>, tensor<1xi64>) outs(%o1 : tensor<1x8xf32>) {
  ^bb0(%a: i64, %b: i64, %out: f32):
    %j = linalg.index 1 : index
    %ia = arith.index_cast %a : i64 to index
    %va = tensor.extract %y1[%ia, %j] : tensor<4x8xf32>
    %ib = arith.index_cast %b : i64 to index
    %vb = tensor.extract %y1[%ib, %j] : tensor<4x8xf32>
    %sum = arith.addf %va, %vb : f32
    linalg.yield %sum : f32
  } -> tensor<1x8xf32>
  %out = tensor.concat dim(0) %g0, %g1 : (tensor<1x8xf32>, tensor<1x8xf32>) -> tensor<2x8xf32>
  return %out, %r#2 : tensor<2x8xf32>, tensor<2x2xi64>
}

// -----

// Row 1 not gathered: no grouping.
// CHECK-LABEL: func.func @row_missing
// CHECK-NOT:   sa.moe.group
// CHECK:       return
func.func @row_missing(%s: tensor<2x4xf32>, %y: tensor<2x4x8xf32>) -> tensor<1x8xf32> {
  %ninf = arith.constant 0xFF800000 : f32
  %imax = arith.constant 2147483647 : i32
  %e0 = tensor.empty() : tensor<2x2xf32>
  %e1 = tensor.empty() : tensor<2x2xi32>
  %f0 = linalg.fill ins(%ninf : f32) outs(%e0 : tensor<2x2xf32>) -> tensor<2x2xf32>
  %f1 = linalg.fill ins(%imax : i32) outs(%e1 : tensor<2x2xi32>) -> tensor<2x2xi32>
  %r:3 = flow.dispatch.region -> (tensor<2x2xf32>, tensor<2x2xi32>, tensor<2x2xi64>) attributes {sa.moe.experts = 4 : i64, sa.moe.kind = "topk", sa.moe.top_k = 2 : i64} {
    %t:2 = iree_linalg_ext.topk {sa.moe.experts = 4 : i64, sa.moe.top_k = 2 : i64} dimension(1) ins(%s : tensor<2x4xf32>) outs(%f0, %f1 : tensor<2x2xf32>, tensor<2x2xi32>) {
    ^bb0(%a: f32, %b: f32):
      %c = arith.cmpf ogt, %a, %b : f32
      iree_linalg_ext.yield %c : i1
    } -> tensor<2x2xf32>, tensor<2x2xi32>
    %x = arith.extsi %t#1 : tensor<2x2xi32> to tensor<2x2xi64>
    flow.return %t#0, %t#1, %x : tensor<2x2xf32>, tensor<2x2xi32>, tensor<2x2xi64>
  }
  %y0 = tensor.extract_slice %y[0, 0, 0] [1, 4, 8] [1, 1, 1] : tensor<2x4x8xf32> to tensor<4x8xf32>
  %i0 = tensor.extract_slice %r#2[0, 0] [1, 2] [1, 1] : tensor<2x2xi64> to tensor<1x2xi64>
  %c0 = tensor.collapse_shape %i0 [[0, 1]] : tensor<1x2xi64> into tensor<2xi64>
  %i00 = tensor.extract_slice %c0[0] [1] [1] : tensor<2xi64> to tensor<1xi64>
  %i01 = tensor.extract_slice %c0[1] [1] [1] : tensor<2xi64> to tensor<1xi64>
  %o0 = tensor.empty() : tensor<1x8xf32>
  %g0 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%i00, %i01 : tensor<1xi64>, tensor<1xi64>) outs(%o0 : tensor<1x8xf32>) {
  ^bb0(%a: i64, %b: i64, %out: f32):
    %j = linalg.index 1 : index
    %ia = arith.index_cast %a : i64 to index
    %va = tensor.extract %y0[%ia, %j] : tensor<4x8xf32>
    %ib = arith.index_cast %b : i64 to index
    %vb = tensor.extract %y0[%ib, %j] : tensor<4x8xf32>
    %sum = arith.addf %va, %vb : f32
    linalg.yield %sum : f32
  } -> tensor<1x8xf32>
  return %g0 : tensor<1x8xf32>
}

// -----

// (1, 0) gathered twice, (1, 1) never: no grouping.
// CHECK-LABEL: func.func @id_twice
// CHECK-NOT:   sa.moe.group
// CHECK:       return
func.func @id_twice(%s: tensor<2x4xf32>, %y: tensor<2x4x8xf32>) -> tensor<2x8xf32> {
  %ninf = arith.constant 0xFF800000 : f32
  %imax = arith.constant 2147483647 : i32
  %e0 = tensor.empty() : tensor<2x2xf32>
  %e1 = tensor.empty() : tensor<2x2xi32>
  %f0 = linalg.fill ins(%ninf : f32) outs(%e0 : tensor<2x2xf32>) -> tensor<2x2xf32>
  %f1 = linalg.fill ins(%imax : i32) outs(%e1 : tensor<2x2xi32>) -> tensor<2x2xi32>
  %r:3 = flow.dispatch.region -> (tensor<2x2xf32>, tensor<2x2xi32>, tensor<2x2xi64>) attributes {sa.moe.experts = 4 : i64, sa.moe.kind = "topk", sa.moe.top_k = 2 : i64} {
    %t:2 = iree_linalg_ext.topk {sa.moe.experts = 4 : i64, sa.moe.top_k = 2 : i64} dimension(1) ins(%s : tensor<2x4xf32>) outs(%f0, %f1 : tensor<2x2xf32>, tensor<2x2xi32>) {
    ^bb0(%a: f32, %b: f32):
      %c = arith.cmpf ogt, %a, %b : f32
      iree_linalg_ext.yield %c : i1
    } -> tensor<2x2xf32>, tensor<2x2xi32>
    %x = arith.extsi %t#1 : tensor<2x2xi32> to tensor<2x2xi64>
    flow.return %t#0, %t#1, %x : tensor<2x2xf32>, tensor<2x2xi32>, tensor<2x2xi64>
  }
  %y0 = tensor.extract_slice %y[0, 0, 0] [1, 4, 8] [1, 1, 1] : tensor<2x4x8xf32> to tensor<4x8xf32>
  %i0 = tensor.extract_slice %r#2[0, 0] [1, 2] [1, 1] : tensor<2x2xi64> to tensor<1x2xi64>
  %c0 = tensor.collapse_shape %i0 [[0, 1]] : tensor<1x2xi64> into tensor<2xi64>
  %i00 = tensor.extract_slice %c0[0] [1] [1] : tensor<2xi64> to tensor<1xi64>
  %i01 = tensor.extract_slice %c0[1] [1] [1] : tensor<2xi64> to tensor<1xi64>
  %o0 = tensor.empty() : tensor<1x8xf32>
  %g0 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%i00, %i01 : tensor<1xi64>, tensor<1xi64>) outs(%o0 : tensor<1x8xf32>) {
  ^bb0(%a: i64, %b: i64, %out: f32):
    %j = linalg.index 1 : index
    %ia = arith.index_cast %a : i64 to index
    %va = tensor.extract %y0[%ia, %j] : tensor<4x8xf32>
    %ib = arith.index_cast %b : i64 to index
    %vb = tensor.extract %y0[%ib, %j] : tensor<4x8xf32>
    %sum = arith.addf %va, %vb : f32
    linalg.yield %sum : f32
  } -> tensor<1x8xf32>
  %y1 = tensor.extract_slice %y[1, 0, 0] [1, 4, 8] [1, 1, 1] : tensor<2x4x8xf32> to tensor<4x8xf32>
  %i1 = tensor.extract_slice %r#2[1, 0] [1, 2] [1, 1] : tensor<2x2xi64> to tensor<1x2xi64>
  %c1 = tensor.collapse_shape %i1 [[0, 1]] : tensor<1x2xi64> into tensor<2xi64>
  %i10 = tensor.extract_slice %c1[0] [1] [1] : tensor<2xi64> to tensor<1xi64>
  %i11 = tensor.extract_slice %c1[0] [1] [1] : tensor<2xi64> to tensor<1xi64>
  %o1 = tensor.empty() : tensor<1x8xf32>
  %g1 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%i10, %i11 : tensor<1xi64>, tensor<1xi64>) outs(%o1 : tensor<1x8xf32>) {
  ^bb0(%a: i64, %b: i64, %out: f32):
    %j = linalg.index 1 : index
    %ia = arith.index_cast %a : i64 to index
    %va = tensor.extract %y1[%ia, %j] : tensor<4x8xf32>
    %ib = arith.index_cast %b : i64 to index
    %vb = tensor.extract %y1[%ib, %j] : tensor<4x8xf32>
    %sum = arith.addf %va, %vb : f32
    linalg.yield %sum : f32
  } -> tensor<1x8xf32>
  %out = tensor.concat dim(0) %g0, %g1 : (tensor<1x8xf32>, tensor<1x8xf32>) -> tensor<2x8xf32>
  return %out : tensor<2x8xf32>
}

// -----

// A grouping given on the i32 ids (a test's input): moved into the region.
// CHECK-LABEL: func.func @given
// CHECK:       %[[R:.+]]:{{[0-9]+}} = flow.dispatch.region
// CHECK-SAME:    sa.moe.grouped
// CHECK:         %[[T:.+]]:2 = iree_linalg_ext.topk
// CHECK:         %[[G:.+]] = linalg.generic
// CHECK-SAME:      ins(%[[T]]#1 : tensor<2x2xi32>)
// CHECK-SAME:      sa.moe.group = array<i64: 2, 2, 4, 4>
// CHECK:         flow.return {{.*}}, %[[G]] :
// CHECK:       return %[[R]]#2, %[[R]]#4
func.func @given(%s: tensor<2x4xf32>, %y: tensor<2x4x8xf32>) -> (tensor<2x2xi64>, tensor<17xi32>) {
  %ninf = arith.constant 0xFF800000 : f32
  %imax = arith.constant 2147483647 : i32
  %e0 = tensor.empty() : tensor<2x2xf32>
  %e1 = tensor.empty() : tensor<2x2xi32>
  %f0 = linalg.fill ins(%ninf : f32) outs(%e0 : tensor<2x2xf32>) -> tensor<2x2xf32>
  %f1 = linalg.fill ins(%imax : i32) outs(%e1 : tensor<2x2xi32>) -> tensor<2x2xi32>
  %r:3 = flow.dispatch.region -> (tensor<2x2xf32>, tensor<2x2xi32>, tensor<2x2xi64>) attributes {sa.moe.experts = 4 : i64, sa.moe.kind = "topk", sa.moe.top_k = 2 : i64} {
    %t:2 = iree_linalg_ext.topk {sa.moe.experts = 4 : i64, sa.moe.top_k = 2 : i64} dimension(1) ins(%s : tensor<2x4xf32>) outs(%f0, %f1 : tensor<2x2xf32>, tensor<2x2xi32>) {
    ^bb0(%a: f32, %b: f32):
      %c = arith.cmpf ogt, %a, %b : f32
      iree_linalg_ext.yield %c : i1
    } -> tensor<2x2xf32>, tensor<2x2xi32>
    %x = arith.extsi %t#1 : tensor<2x2xi32> to tensor<2x2xi64>
    flow.return %t#0, %t#1, %x : tensor<2x2xf32>, tensor<2x2xi32>, tensor<2x2xi64>
  }
  %te = tensor.empty() : tensor<17xi32>
  %tab = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>], iterator_types = ["parallel", "reduction", "reduction"]} ins(%r#1 : tensor<2x2xi32>) outs(%te : tensor<17xi32>) attrs = {sa.moe.group = array<i64: 2, 2, 4, 4>} {
  ^bb0(%in: i32, %o: i32):
    linalg.yield %in : i32
  } -> tensor<17xi32>
  return %r#2, %tab : tensor<2x2xi64>, tensor<17xi32>
}
