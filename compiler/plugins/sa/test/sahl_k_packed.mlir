// The packed K cache's group write (docs/long_context_attention.md §6): 16 rows of
// kc at the attention length T transposed into a [hd, 16] group, stored at kp's
// group T / 16 (an offset IREE clamps to the static bound: min(T / 16, 18), T at
// most max_dynamic, so never taken; exact as T is a multiple of 16).
// RUN: iree-opt --split-input-file --iree-sahl-to-sahw="d=16 max-dynamic=256" %s | FileCheck %s

// An int8 [D, C] -> [C, D] transpose: TRANSPOSE (not a copy), its source at row T.
// CHECK-LABEL: sahw.template "k_group_transpose"
// CHECK: sahw.base binding(0) {constant = 1 : i64, mul = 1024 : i64}
// CHECK: sahw.ld
// CHECK: sahw.transpose {{.*}}length = 16384 : i64, {{.*}}stride = 64 : i64
// CHECK-NOT: sahw.ve
// CHECK: sahw.st
#layout = #hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>]>
func.func @k_group_transpose() {
  %c0 = arith.constant 0 : index
  %0 = hal.interface.constant.load layout(#layout) ordinal(0) : i32
  %1 = hal.interface.constant.load layout(#layout) ordinal(1) : i32
  %2 = arith.index_castui %0 : i32 to index
  %3 = arith.index_castui %1 : i32 to index
  %5 = hal.interface.binding.subspan layout(#layout) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : memref<528x1024xi8, #hal.descriptor_type<storage_buffer>>
  %6 = hal.interface.binding.subspan layout(#layout) binding(1) alignment(64) offset(%2) : memref<1024x16xi8, strided<[16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %7 = iree_tensor_ext.dispatch.workload.ordinal %3, 0 : index
  %subview = memref.subview %5[%7, 0] [16, 1024] [1, 1] : memref<528x1024xi8, #hal.descriptor_type<storage_buffer>> to memref<16x1024xi8, strided<[1024, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %alloc = memref.alloc() : memref<1024x16xi8>
  %alloc_0 = memref.alloc() : memref<16x1024xi8>
  sahl.load %subview, %alloc_0 : memref<16x1024xi8, strided<[1024, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>, memref<16x1024xi8>
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%alloc_0 : memref<16x1024xi8>) outs(%alloc : memref<1024x16xi8>) {
  ^bb0(%in: i8, %out: i8):
    linalg.yield %in : i8
  }
  sahl.store %alloc, %6 : memref<1024x16xi8>, memref<1024x16xi8, strided<[16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  return
}

// -----

// The group's store at group min(T / 16, 18) of a binding at a layer's offset: a BASE
// tagged with the second push constant's bytes (T 2048 / 16 = T * 128) as a PARAM
// added to the ST's address; no FENCE (no id read from DDR).
// CHECK-LABEL: sahw.template "k_group_store"
// CHECK-NOT: sahw.fence
// CHECK: [[P:%.+]] = sahw.param {constant = 2 : i64, mul = 128 : i64}
// CHECK: sahw.st %{{.+}} dyn([[P]]) {{.*}}dyn_add = array<i1: true>, dyn_fields = array<i32: 1>
#layout2 = #hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>]>
func.func @k_group_store() {
  %c16_i64 = arith.constant 16 : i64
  %c18_i64 = arith.constant 18 : i64
  %0 = hal.interface.constant.load layout(#layout2) ordinal(0) : i32
  %1 = hal.interface.constant.load layout(#layout2) ordinal(1) : i32
  %2 = hal.interface.constant.load layout(#layout2) ordinal(2) : i32
  %4 = arith.index_castui %0 : i32 to index
  %5 = arith.index_castui %1 : i32 to index
  %10 = arith.index_castui %2 : i32 to index
  %12 = hal.interface.binding.subspan layout(#layout2) binding(0) alignment(64) offset(%4) flags(ReadOnly) : memref<8x128x16xi8, strided<[2048, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %13 = hal.interface.binding.subspan layout(#layout2) binding(1) alignment(64) offset(%5) : memref<8x18x128x16xi8, strided<[36864, 2048, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %14 = iree_tensor_ext.dispatch.workload.ordinal %10, 0 : index
  %15 = arith.index_cast %14 : index to i64
  %16 = arith.divui %15, %c16_i64 : i64
  %17 = arith.minui %16, %c18_i64 : i64
  %18 = arith.index_castui %17 : i64 to index
  %subview = memref.subview %13[0, %18, 0, 0] [8, 1, 128, 16] [1, 1, 1, 1] : memref<8x18x128x16xi8, strided<[36864, 2048, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> to memref<8x128x16xi8, strided<[36864, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %alloc = memref.alloc() : memref<8x128x16xi8>
  sahl.load %12, %alloc : memref<8x128x16xi8, strided<[2048, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>, memref<8x128x16xi8>
  %alloc_0 = memref.alloc() : memref<8x128x16xi8>
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%alloc : memref<8x128x16xi8>) outs(%alloc_0 : memref<8x128x16xi8>) {
  ^bb0(%in: i8, %out: i8):
    linalg.yield %in : i8
  }
  sahl.store %alloc_0, %subview : memref<8x128x16xi8>, memref<8x128x16xi8, strided<[36864, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  return
}
