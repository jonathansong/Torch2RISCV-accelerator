// The grouping after a chunk's Top-k (docs/moe_prefill_design.md §4.3, G2): a
// generic tagged sa.moe.group on the Top-k's i32 ids. The core writes its table
// (a 4th buffer in sa.moe.addresses) after the ids; no element-wise work.
// RUN: iree-opt --split-input-file --iree-sa-to-sahl --iree-sahl-to-sahw --verify-diagnostics %s | FileCheck %s

// CHECK-LABEL: sahw.template "topk_group"
// CHECK-SAME:    sa.moe.addresses = array<i64: 0, -1, 1, 0, 0, 0, 1, -1, 1, 0, 0, 0, 2, -1, 1, 0, 0, 0, 3, -1, 1, 0, 0, 0>
// CHECK-SAME:    sa.moe.group = array<i64: 16, 8, 32, 80>
// CHECK-SAME:    sa.moe.ids64
// CHECK-SAME:    sa.moe.raw_topk = 32 : i64
// CHECK-SAME:    sa.moe.rows = 16 : i64
// CHECK-SAME:    sa.riscv_only
// CHECK-NOT:   sahw.ve
#pl = #hal.pipeline.layout<constants = 0, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
#id = affine_map<(d0, d1) -> (d0, d1)>
func.func @topk_group() {
  %c0 = arith.constant 0 : index
  %ninf = arith.constant 0xFF800000 : f32
  %big = arith.constant 2147483647 : i32
  %scores = hal.interface.binding.subspan layout(#pl) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : memref<16x32xf32, #hal.descriptor_type<storage_buffer>>
  %values = hal.interface.binding.subspan layout(#pl) binding(1) alignment(64) offset(%c0) : memref<16x8xf32, #hal.descriptor_type<storage_buffer>>
  %ids64 = hal.interface.binding.subspan layout(#pl) binding(2) alignment(64) offset(%c0) : memref<16x8xi64, #hal.descriptor_type<storage_buffer>>
  %table = hal.interface.binding.subspan layout(#pl) binding(3) alignment(64) offset(%c0) : memref<369xi32, #hal.descriptor_type<storage_buffer>>
  %vals = memref.alloc() : memref<16x8xf32>
  %ids = memref.alloc() : memref<16x8xi32>
  linalg.fill ins(%ninf : f32) outs(%vals : memref<16x8xf32>)
  linalg.fill ins(%big : i32) outs(%ids : memref<16x8xi32>)
  iree_linalg_ext.topk {sa.moe.experts = 32 : i64, sa.moe.top_k = 8 : i64} dimension(1)
      ins(%scores : memref<16x32xf32, #hal.descriptor_type<storage_buffer>>)
      outs(%vals, %ids : memref<16x8xf32>, memref<16x8xi32>) {
  ^bb0(%a: f32, %b: f32):
    %gt = arith.cmpf ogt, %a, %b : f32
    iree_linalg_ext.yield %gt : i1
  }
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%ids : memref<16x8xi32>) outs(%ids64 : memref<16x8xi64, #hal.descriptor_type<storage_buffer>>) {
  ^bb0(%i: i32, %o: i64):
    %e = arith.extsi %i : i32 to i64
    linalg.yield %e : i64
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>], iterator_types = ["parallel", "reduction", "reduction"]}
      ins(%ids : memref<16x8xi32>) outs(%table : memref<369xi32, #hal.descriptor_type<storage_buffer>>)
      attrs = {sa.moe.group = array<i64: 16, 8, 32, 80>} {
  ^bb0(%i: i32, %o: i32):
    linalg.yield %i : i32
  }
  memref.copy %vals, %values : memref<16x8xf32> to memref<16x8xf32, #hal.descriptor_type<storage_buffer>>
  return
}

// -----

// A grouping whose [M, k, E, P_max] does not match its Top-k and table: an error.
#pl2 = #hal.pipeline.layout<constants = 0, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
#id = affine_map<(d0, d1) -> (d0, d1)>
// expected-error @+1 {{an MoE grouping of another shape than its Top-k}}
func.func @group_mismatch() {
  %c0 = arith.constant 0 : index
  %ninf = arith.constant 0xFF800000 : f32
  %big = arith.constant 2147483647 : i32
  %scores = hal.interface.binding.subspan layout(#pl2) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : memref<16x32xf32, #hal.descriptor_type<storage_buffer>>
  %values = hal.interface.binding.subspan layout(#pl2) binding(1) alignment(64) offset(%c0) : memref<16x8xf32, #hal.descriptor_type<storage_buffer>>
  %ids64 = hal.interface.binding.subspan layout(#pl2) binding(2) alignment(64) offset(%c0) : memref<16x8xi64, #hal.descriptor_type<storage_buffer>>
  %table = hal.interface.binding.subspan layout(#pl2) binding(3) alignment(64) offset(%c0) : memref<369xi32, #hal.descriptor_type<storage_buffer>>
  %vals = memref.alloc() : memref<16x8xf32>
  %ids = memref.alloc() : memref<16x8xi32>
  linalg.fill ins(%ninf : f32) outs(%vals : memref<16x8xf32>)
  linalg.fill ins(%big : i32) outs(%ids : memref<16x8xi32>)
  iree_linalg_ext.topk {sa.moe.experts = 32 : i64, sa.moe.top_k = 8 : i64} dimension(1)
      ins(%scores : memref<16x32xf32, #hal.descriptor_type<storage_buffer>>)
      outs(%vals, %ids : memref<16x8xf32>, memref<16x8xi32>) {
  ^bb0(%a: f32, %b: f32):
    %gt = arith.cmpf ogt, %a, %b : f32
    iree_linalg_ext.yield %gt : i1
  }
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%ids : memref<16x8xi32>) outs(%ids64 : memref<16x8xi64, #hal.descriptor_type<storage_buffer>>) {
  ^bb0(%i: i32, %o: i64):
    %e = arith.extsi %i : i32 to i64
    linalg.yield %e : i64
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>], iterator_types = ["parallel", "reduction", "reduction"]}
      ins(%ids : memref<16x8xi32>) outs(%table : memref<369xi32, #hal.descriptor_type<storage_buffer>>)
      attrs = {sa.moe.group = array<i64: 16, 8, 32, 81>} {
  ^bb0(%i: i32, %o: i32):
    linalg.yield %i : i32
  }
  memref.copy %vals, %values : memref<16x8xf32> to memref<16x8xf32, #hal.descriptor_type<storage_buffer>>
  return
}
