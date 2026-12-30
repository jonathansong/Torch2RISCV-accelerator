// gemv_acc (docs/moe_small_items_design.md K1): a GEMV of a local int8 x (a fused MoE layer's down: x
// is the expert's h_q, computed in the dispatch) into a local int32 accumulator, which the generic
// lowering reads; no store of its own. The strips in groups of at most 8 per command.
// RUN: iree-opt --iree-sa-to-sahl="d=16 gemv-ports=4" %s | FileCheck %s --check-prefix=K
// RUN: iree-opt --iree-sa-to-sahl="d=16 gemv-ports=4" --iree-sahl-plan-memory --iree-sahl-expand-kernels="d=16 gemv-ports=4" %s | FileCheck %s --check-prefix=EXP

// K-LABEL: func.func @down_of_local_x
// K:       sahl.kernel "gemv_acc"
// K:         linalg.fill
// K:         sahl.load
// K:         linalg.generic
// K-SAME:      sahl.anchor

// EXP-LABEL: func.func @down_of_local_x
// EXP-NOT:   sahl.kernel
// EXP:       %[[X:.*]] = memref.alloc() {sa.layout = "packed", sa.mem = "spad_a"} : memref<32xi8>
// EXP:       %[[ACC:.*]] = memref.alloc() {sa.layout = "packed", sa.mem = "acc"} : memref<16x16xi32>
// EXP:       sahl.gemv %[[X]], %{{.*}}, %{{.*}} : memref<32xi8>, memref<8x32x16xi8, {{.*}}>, memref<8x16xi32, strided<[16, 1]>>
// EXP:       sahl.gemv %[[X]], %{{.*}}, %{{.*}} : memref<32xi8>, memref<8x32x16xi8, {{.*}}>, memref<8x16xi32, strided<[16, 1], offset: 128>>
// EXP-NOT:   sahl.gemv
// EXP:       linalg.generic
// EXP:       sahl.store
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>]>
#id = affine_map<(d0) -> (d0)>
func.func @down_of_local_x() {
  %c0 = arith.constant 0 : index
  %c0_i32 = arith.constant 0 : i32
  %0 = hal.interface.binding.subspan layout(#layout) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : memref<32xf32, #hal.descriptor_type<storage_buffer>>
  %1 = hal.interface.binding.subspan layout(#layout) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : memref<16x32x16xi8, #hal.descriptor_type<storage_buffer>>
  %2 = hal.interface.binding.subspan layout(#layout) binding(2) alignment(64) offset(%c0) : memref<256xf32, #hal.descriptor_type<storage_buffer>>
  // x: computed in the dispatch (here a conversion of a loaded vector)
  %hf = memref.alloc() : memref<32xf32>
  sahl.load %0, %hf : memref<32xf32, #hal.descriptor_type<storage_buffer>>, memref<32xf32>
  %x = memref.alloc() : memref<32xi8>
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]} ins(%hf : memref<32xf32>) outs(%x : memref<32xi8>) {
  ^bb0(%a: f32, %b: i8):
    %q = sahl.to_i8 %a
    linalg.yield %q : i8
  }
  // acc[t, j] = sum_k x[k] w[t, k, j]
  %acc = memref.alloc() : memref<16x16xi32>
  linalg.fill ins(%c0_i32 : i32) outs(%acc : memref<16x16xi32>)
  %w = memref.alloc() : memref<16x32x16xi8>
  sahl.load %1, %w : memref<16x32x16xi8, #hal.descriptor_type<storage_buffer>>, memref<16x32x16xi8>
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>],
                  iterator_types = ["parallel", "parallel", "reduction"]} ins(%x, %w : memref<32xi8>, memref<16x32x16xi8>) outs(%acc : memref<16x16xi32>) {
  ^bb0(%a: i8, %b: i8, %c: i32):
    %a32 = arith.extsi %a : i8 to i32
    %b32 = arith.extsi %b : i8 to i32
    %m = arith.muli %a32, %b32 : i32
    %s = arith.addi %c, %m : i32
    linalg.yield %s : i32
  }
  // the dequantization (the generic lowering), then the store
  %flat = memref.collapse_shape %acc [[0, 1]] : memref<16x16xi32> into memref<256xi32>
  %y = memref.alloc() : memref<256xf32>
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]} ins(%flat : memref<256xi32>) outs(%y : memref<256xf32>) {
  ^bb0(%a: i32, %b: f32):
    %f = arith.sitofp %a : i32 to f32
    linalg.yield %f : f32
  }
  sahl.store %y, %2 : memref<256xf32>, memref<256xf32, #hal.descriptor_type<storage_buffer>>
  return
}
