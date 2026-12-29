// sahl-to-sahw: a generic whose result map is a permutation other than an int8
// [D, C] transpose fails (it used to lower as a copy, the permutation lost).
// RUN: not iree-opt --iree-sahl-to-sahw="d=16" %s 2>&1 | FileCheck %s
// CHECK: generic with a permuted result other than an int8 [D, C] transpose
#layout3 = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>]>
func.func @permuted_f32() {
  %c0 = arith.constant 0 : index
  %0 = hal.interface.binding.subspan layout(#layout3) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : memref<16x32xf32, #hal.descriptor_type<storage_buffer>>
  %1 = hal.interface.binding.subspan layout(#layout3) binding(1) alignment(64) offset(%c0) : memref<32x16xf32, #hal.descriptor_type<storage_buffer>>
  %a = memref.alloc() : memref<16x32xf32>
  %b = memref.alloc() : memref<32x16xf32>
  sahl.load %0, %a : memref<16x32xf32, #hal.descriptor_type<storage_buffer>>, memref<16x32xf32>
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%a : memref<16x32xf32>) outs(%b : memref<32x16xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  }
  sahl.store %b, %1 : memref<32x16xf32>, memref<32x16xf32, #hal.descriptor_type<storage_buffer>>
  return
}
