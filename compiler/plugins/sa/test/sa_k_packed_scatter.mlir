// sa-to-sahl's scatter of rows at r * stride + a push constant: the packed K
// cache's group store (docs/long_context_attention.md §6.1; Qwen3, 2 layers,
// max_len 2048, dispatch main 14 before sa-to-sahl). hf_generic's index_copy on
// the layer's [8 * 130, 128 * 16] view, rows h * 130 + T / 16 - n + 1 (an i64
// the host computes), fused by IREE with the transpose of kc's 16 rows: one
// strided sahl.store (no scatter, no index generic), lowered as LD, one
// TRANSPOSE of [16, 1024] -> [1024, 16] and one ST of 8 rows of 2048 bytes,
// 130 * 2048 bytes apart, at the push constant's group (a PARAM x 2048).
// RUN: iree-opt --iree-sa-to-sahl %s | FileCheck %s
// RUN: iree-opt --iree-sa-to-sahl --iree-sahl-to-sahw="d=16 max-dynamic=2048" %s | FileCheck %s --check-prefix=LOW
// CHECK-LABEL: func.func @main$async_dispatch_14_scatter_1040x128x16xi8_dispatch_tensor_store
// CHECK-NOT: iree_linalg_ext.scatter
// CHECK-NOT: linalg.index
// CHECK: memref.subview %{{.+}}[%{{.+}}, 0, 0] [8, 128, 16] [130, 1, 1]
// CHECK: sahl.store
// LOW: [[P:%.+]] = sahw.param {constant = 1 : i64, mul = 2048 : i64}
// LOW: sahw.ld
// LOW-NEXT: sahw.transpose {{.*}}length = 16384 : i64, {{.*}}stride = 64 : i64
// LOW-NEXT: sahw.st %{{.+}} dyn([[P]]) {{.*}}pitch = 266240 : i64, row_bytes = 2048 : i64, rows = 8 : i64}
func.func @main$async_dispatch_14_scatter_1040x128x16xi8_dispatch_tensor_store() {
  %c32_i64 = arith.constant 32 : i64
  %c130_i64 = arith.constant 130 : i64
  %c0 = arith.constant 0 : index
  %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = None>) ordinal(0) : i32
  %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = None>) ordinal(1) : i32
  %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = None>) ordinal(2) : i32
  %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = None>) ordinal(3) : i32
  %4 = arith.index_castui %0 : i32 to index
  %5 = arith.extui %1 : i32 to i64
  %6 = arith.extui %2 : i32 to i64
  %7 = arith.shli %6, %c32_i64 : i64
  %8 = arith.ori %5, %7 : i64
  %9 = arith.index_castui %3 : i32 to index
  %10:3 = util.assume.int 
      %4[<umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>], 
      %8<umin = 0, umax = 562949953421311>, 
      %9[<umin = 0, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>]
    : index, i64, index
  %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = None>) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : memref<4112x8x128xi8, #hal.descriptor_type<storage_buffer>>
  %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = None>) binding(1) alignment(64) offset(%10#0) flags("None") : memref<1040x128x16xi8, strided<[2048, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %13 = iree_tensor_ext.dispatch.workload.ordinal %10#2, 0 : index
  %alloc = memref.alloc() : memref<8xi64>
  %alloc_0 = memref.alloc() : memref<8x128x16xi8>
  linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%alloc : memref<8xi64>) {
  ^bb0(%out: i64):
    %14 = linalg.index 0 : index
    %15 = arith.index_cast %14 : index to i64
    %16 = arith.muli %15, %c130_i64 : i64
    %17 = arith.addi %16, %10#1 : i64
    linalg.yield %17 : i64
  }
  %subview = memref.subview %11[%13, 0, 0] [16, 8, 128] [1, 1, 1] : memref<4112x8x128xi8, #hal.descriptor_type<storage_buffer>> to memref<16x8x128xi8, strided<[1024, 128, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%subview : memref<16x8x128xi8, strided<[1024, 128, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) outs(%alloc_0 : memref<8x128x16xi8>) {
  ^bb0(%in: i8, %out: i8):
    linalg.yield %in : i8
  }
  iree_linalg_ext.scatter dimension_map = [0] unique_indices(true) ins(%alloc_0, %alloc : memref<8x128x16xi8>, memref<8xi64>) outs(%12 : memref<1040x128x16xi8, strided<[2048, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) {
  ^bb0(%arg0: i8, %arg1: i8):
    iree_linalg_ext.yield %arg0 : i8
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%12 : memref<1040x128x16xi8, strided<[2048, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) outs(%12 : memref<1040x128x16xi8, strided<[2048, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) {
  ^bb0(%in: i8, %out: i8):
    linalg.yield %in : i8
  }
  return
}
