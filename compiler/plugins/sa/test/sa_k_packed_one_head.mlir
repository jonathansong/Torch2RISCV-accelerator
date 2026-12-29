// The packed K cache's group write with one KV head (docs/long_context_attention.md
// §6.1; Gemma-3-270M, 2 layers, max_len 256, dispatch main 13 before sa-to-sahl):
// two groups a step (hf_generic: one index alone became a dispatch of its own),
// kc's 2 x 16 rows transposed as a batch, [2, 16, 256] -> [2, 256, 16] (the result's
// map (d0, d2, d1)), into the layer's kp [18, 256, 16] at the push constant's
// group: LD, one TRANSPOSE a group (256 words of 16 bytes apart), one ST of the two
// groups (contiguous: one head) at a PARAM x 4096.
// RUN: iree-opt --iree-sa-to-sahl %s | FileCheck %s
// RUN: iree-opt --iree-sa-to-sahl --iree-sahl-to-sahw="d=16 max-dynamic=256" %s | FileCheck %s --check-prefix=LOW
// CHECK-LABEL: func.func @main$async_dispatch_13_scatter_18x256x16xi8_dispatch_tensor_store
// CHECK-NOT: iree_linalg_ext.scatter
// CHECK: memref.subview %{{.+}}[%{{.+}}, 0, 0] [2, 256, 16] [1, 1, 1]
// CHECK: sahl.store
// LOW: [[P:%.+]] = sahw.param {constant = 2 : i64, mul = 4096 : i64}
// LOW: sahw.ld
// LOW-NEXT: sahw.transpose {dst = [[D0:[0-9]+]] : i64, length = 4096 : i64, src = [[S0:[0-9]+]] : i64, stride = 16 : i64
// LOW-NEXT: sahw.transpose {dst = {{[0-9]+}} : i64, length = 4096 : i64, src = {{[0-9]+}} : i64, stride = 16 : i64
// LOW-NEXT: sahw.st %{{.+}} dyn([[P]]) {{.*}}laddr = [[D0]] : i64, pitch = 8192 : i64, row_bytes = 8192 : i64, rows = 1 : i64}
func.func @main$async_dispatch_13_scatter_18x256x16xi8_dispatch_tensor_store() {
  %c32_i64 = arith.constant 32 : i64
  %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(0) : i32
  %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(1) : i32
  %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(2) : i32
  %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(3) : i32
  %4 = arith.index_castui %0 : i32 to index
  %5 = arith.index_castui %1 : i32 to index
  %6 = arith.extui %2 : i32 to i64
  %7 = arith.extui %3 : i32 to i64
  %8 = arith.shli %7, %c32_i64 : i64
  %9 = arith.ori %6, %8 : i64
  %10:2 = util.assume.int 
      %4[<umin = 10944, umax = 10944, udiv = 10944>, <umin = 15040, umax = 15040, udiv = 15040>, <umin = 26688, umax = 26688, udiv = 26688>, <umin = 26688, umax = 26688, udiv = 26688>, <umin = 26688, umax = 26688, udiv = 26688>, <umin = 26688, umax = 26688, udiv = 26688>, <umin = 26688, umax = 26688, udiv = 26688>, <umin = 26688, umax = 26688, udiv = 26688>, <umin = 27712, umax = 27712, udiv = 27712>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 164864, umax = 164864, udiv = 164864>, <umin = 166912, umax = 166912, udiv = 166912>, <umin = 168960, umax = 168960, udiv = 168960>, <umin = 171008, umax = 171008, udiv = 171008>, <umin = 173056, umax = 173056, udiv = 173056>, <umin = 175104, umax = 175104, udiv = 175104>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 26688, umax = 26688, udiv = 26688>, <umin = 26688, umax = 26688, udiv = 26688>, <umin = 26688, umax = 26688, udiv = 26688>, <umin = 26688, umax = 26688, udiv = 26688>, <umin = 26688, umax = 26688, udiv = 26688>, <umin = 26688, umax = 26688, udiv = 26688>, <umin = 27712, umax = 27712, udiv = 27712>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 164864, umax = 164864, udiv = 164864>, <umin = 166912, umax = 166912, udiv = 166912>, <umin = 168960, umax = 168960, udiv = 168960>, <umin = 171008, umax = 171008, udiv = 171008>, <umin = 173056, umax = 173056, udiv = 173056>, <umin = 175104, umax = 175104, udiv = 175104>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 163840, umax = 163840, udiv = 163840>], 
      %5[<umin = 204800, umax = 204800, udiv = 204800>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>, <umin = 348160, umax = 348160, udiv = 348160>]
    : index, index
  %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : memref<2x16x256xi8, strided<[4096, 256, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(1) alignment(64) offset(%10#1) flags("None") : memref<18x256x16xi8, strided<[4096, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %alloc = memref.alloc() : memref<2xi64>
  %alloc_0 = memref.alloc() : memref<2x256x16xi8>
  linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%alloc : memref<2xi64>) {
  ^bb0(%out: i64):
    %13 = linalg.index 0 : index
    %14 = arith.index_cast %13 : index to i64
    %15 = arith.addi %14, %9 : i64
    linalg.yield %15 : i64
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%11 : memref<2x16x256xi8, strided<[4096, 256, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) outs(%alloc_0 : memref<2x256x16xi8>) {
  ^bb0(%in: i8, %out: i8):
    linalg.yield %in : i8
  }
  iree_linalg_ext.scatter dimension_map = [0] unique_indices(true) ins(%alloc_0, %alloc : memref<2x256x16xi8>, memref<2xi64>) outs(%12 : memref<18x256x16xi8, strided<[4096, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) {
  ^bb0(%arg0: i8, %arg1: i8):
    iree_linalg_ext.yield %arg0 : i8
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%12 : memref<18x256x16xi8, strided<[4096, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) outs(%12 : memref<18x256x16xi8, strided<[4096, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) {
  ^bb0(%in: i8, %out: i8):
    linalg.yield %in : i8
  }
  return
}
