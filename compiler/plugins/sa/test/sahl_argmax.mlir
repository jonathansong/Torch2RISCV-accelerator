// Greedy decoding's block argmax (docs/device_argmax_design.md §3.3): torch's
// max(dim) over blocks of B = 64 logits, lowered to one VE REDUCE ARGMAX (red 3,
// rowlen B / D) whose words carry the maximum in lane 0 (stored as the
// broadcast layout's lane 0) and the index in lane 1, moved to lane 0 as int32
// by a SWAPNEG copy (A = -1) and stored after a transpose. The index result's
// i64 -> i32 truncation reads those int32 words. Without --iree-sa-argmax the
// target has no such reduction.
// RUN: iree-opt --iree-sahl-to-sahw="d=16 argmax=1" %s | FileCheck %s
// RUN: not iree-opt --iree-sahl-to-sahw="d=16" %s 2>&1 | FileCheck %s --check-prefix=NOCAP

// CHECK-LABEL: sahw.template "block_argmax"
// CHECK: sahw.ld %0 {ddr = 0 : i64, laddr = [[X:[0-9]+]] : i64
// CHECK-NEXT: sahw.ve {a = 1.000000e+00 : f32, {{.*}}dst = [[M:[0-9]+]] : i64, {{.*}}length = 256 : i64, op = 5 : i64, reduce = 3 : i64, rowlen = 4 : i64, src1 = [[X]] : i64, {{.*}}types = 15 : i64}
// CHECK-NEXT: sahw.ve {a = -1.000000e+00 : f32, {{.*}}dst = [[I:[0-9]+]] : i64, {{.*}}length = 64 : i64, op = 5 : i64, src1 = [[M]] : i64, src2 = 0 : i64, swapneg, types = 10 : i64}
// CHECK-NEXT: sahw.transpose {dst = [[IP:[0-9]+]] : i64, length = 256 : i64, src = [[I]] : i64, stride = 1 : i64, types = 10 : i64}
// CHECK-NEXT: sahw.ve {{{.*}}dst = [[I32:[0-9]+]] : i64, {{.*}}src1 = [[IP]] : i64, {{.*}}types = 10 : i64}
// CHECK-NEXT: sahw.transpose {dst = [[MP:[0-9]+]] : i64, length = 256 : i64, src = [[M]] : i64, stride = 1 : i64, types = 15 : i64}
// CHECK-NEXT: sahw.st %1 {ddr = 0 : i64, laddr = [[MP]] : i64
// CHECK-NEXT: sahw.st %2 {ddr = 0 : i64, laddr = [[I32]] : i64
// NOCAP: a block argmax for a target without REDUCE ARGMAX
#map = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1) -> (d0)>
#map2 = affine_map<(d0) -> (d0)>
#pipeline_layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
func.func @block_argmax() {
  %c0 = arith.constant 0 : index
  %ninf = arith.constant 0xFF800000 : f32
  %z = arith.constant 0 : i64
  %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : memref<4x64xf32, #hal.descriptor_type<storage_buffer>>
  %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) : memref<4xf32, #hal.descriptor_type<storage_buffer>>
  %2 = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) alignment(64) offset(%c0) : memref<4xi32, #hal.descriptor_type<storage_buffer>>
  %x = memref.alloc() : memref<4x64xf32>
  sahl.load %0, %x : memref<4x64xf32, #hal.descriptor_type<storage_buffer>>, memref<4x64xf32>
  %m = memref.alloc() : memref<4xf32>
  %i = memref.alloc() : memref<4xi64>
  %i32 = memref.alloc() : memref<4xi32>
  linalg.fill ins(%ninf : f32) outs(%m : memref<4xf32>)
  linalg.fill ins(%z : i64) outs(%i : memref<4xi64>)
  linalg.generic {indexing_maps = [#map, #map1, #map1], iterator_types = ["parallel", "reduction"]} ins(%x : memref<4x64xf32>) outs(%m, %i : memref<4xf32>, memref<4xi64>) {
  ^bb0(%in: f32, %out: f32, %out_1: i64):
    %3 = linalg.index 1 : index
    %4 = arith.index_cast %3 : index to i64
    %5 = arith.maximumf %in, %out : f32
    %6 = arith.cmpf ogt, %in, %out : f32
    %7 = arith.select %6, %4, %out_1 : i64
    linalg.yield %5, %7 : f32, i64
  }
  linalg.generic {indexing_maps = [#map2, #map2], iterator_types = ["parallel"]} ins(%i : memref<4xi64>) outs(%i32 : memref<4xi32>) {
  ^bb0(%in: i64, %out: i32):
    %8 = arith.trunci %in : i64 to i32
    linalg.yield %8 : i32
  }
  sahl.store %m, %1 : memref<4xf32>, memref<4xf32, #hal.descriptor_type<storage_buffer>>
  sahl.store %i32, %2 : memref<4xi32>, memref<4xi32, #hal.descriptor_type<storage_buffer>>
  return
}
