// sahl.gemv of two rows of x with a row pitch (docs/multirow_gemv_design.md §4.7):
// acc a view [2, S, D] of a [2, N, D] buffer, row m's strips at word m N + s, so
// the LD in mode GEMV carries gemv_rpitch = N (descriptor w4[15:0], CAPS bit 29);
// a view whose rows are contiguous ([2, S, D] of [2, S, D]) needs no pitch; a
// unit without the row pitch refuses the first.
// RUN: iree-opt --iree-sahl-to-sahw="d=16 gemv-ports=4 gemv-mr=2 gemv-rpitch=1" %s | FileCheck %s
// RUN: iree-opt --iree-sahl-to-sahw="d=16 gemv-ports=4 gemv-mr=2" --verify-diagnostics %s
// CHECK-LABEL: sahw.template "gemv_rpitch"
// CHECK: sahw.ld %{{.+}} {cstep = 1 : i64, ddr = 0 : i64, gemv_rows = 2 : i64, gemv_rpitch = 12 : i64, laddr = [[C:[0-9]+]] : i64, mode = 2 : i64, pitch = 4608 : i64, row_bytes = 4608 : i64, rows = 4 : i64}
// CHECK-NEXT: sahw.ld %{{.+}} {cstep = 1 : i64, ddr = 18432 : i64, gemv_rows = 2 : i64, gemv_rpitch = 12 : i64, laddr = {{[0-9]+}} : i64, mode = 2 : i64, pitch = 4608 : i64, row_bytes = 4608 : i64, rows = 4 : i64}
// CHECK-LABEL: sahw.template "gemv_rows3"
// CHECK: sahw.ld %{{.+}} {cstep = 1 : i64, ddr = 0 : i64, gemv_rows = 2 : i64, laddr = {{[0-9]+}} : i64, mode = 2 : i64, pitch = 4608 : i64, row_bytes = 4608 : i64, rows = 4 : i64}
#gemv_layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>]>
// expected-error @below {{gemv: a row pitch on a unit without it (CAPS bit 29)}}
func.func @gemv_rpitch() {
  %c0 = arith.constant 0 : index
  %0 = hal.interface.binding.subspan layout(#gemv_layout) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : memref<2x288xi8, #hal.descriptor_type<storage_buffer>>
  %1 = hal.interface.binding.subspan layout(#gemv_layout) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : memref<12x288x16xi8, #hal.descriptor_type<storage_buffer>>
  %2 = hal.interface.binding.subspan layout(#gemv_layout) binding(2) alignment(64) offset(%c0) : memref<2x12x16xi32, #hal.descriptor_type<storage_buffer>>
  %x = memref.alloc() {sa.layout = "packed", sa.mem = "spad_a"} : memref<2x288xi8>
  sahl.load %0, %x : memref<2x288xi8, #hal.descriptor_type<storage_buffer>>, memref<2x288xi8>
  %acc = memref.alloc() {sa.layout = "packed", sa.mem = "acc"} : memref<2x12x16xi32>
  %w0 = memref.subview %1[0, 0, 0] [4, 288, 16] [1, 1, 1] : memref<12x288x16xi8, #hal.descriptor_type<storage_buffer>> to memref<4x288x16xi8, strided<[4608, 16, 1]>, #hal.descriptor_type<storage_buffer>>
  %a0 = memref.subview %acc[0, 0, 0] [2, 4, 16] [1, 1, 1] : memref<2x12x16xi32> to memref<2x4x16xi32, strided<[192, 16, 1]>>
  sahl.gemv %x, %w0, %a0 : memref<2x288xi8>, memref<4x288x16xi8, strided<[4608, 16, 1]>, #hal.descriptor_type<storage_buffer>>, memref<2x4x16xi32, strided<[192, 16, 1]>>
  %w1 = memref.subview %1[4, 0, 0] [4, 288, 16] [1, 1, 1] : memref<12x288x16xi8, #hal.descriptor_type<storage_buffer>> to memref<4x288x16xi8, strided<[4608, 16, 1], offset: 18432>, #hal.descriptor_type<storage_buffer>>
  %a1 = memref.subview %acc[0, 4, 0] [2, 4, 16] [1, 1, 1] : memref<2x12x16xi32> to memref<2x4x16xi32, strided<[192, 16, 1], offset: 64>>
  sahl.gemv %x, %w1, %a1 : memref<2x288xi8>, memref<4x288x16xi8, strided<[4608, 16, 1], offset: 18432>, #hal.descriptor_type<storage_buffer>>, memref<2x4x16xi32, strided<[192, 16, 1], offset: 64>>
  sahl.store %acc, %2 : memref<2x12x16xi32>, memref<2x12x16xi32, #hal.descriptor_type<storage_buffer>>
  return
}

func.func @gemv_rows3() {
  %c0 = arith.constant 0 : index
  %0 = hal.interface.binding.subspan layout(#gemv_layout) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : memref<2x288xi8, #hal.descriptor_type<storage_buffer>>
  %1 = hal.interface.binding.subspan layout(#gemv_layout) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : memref<4x288x16xi8, #hal.descriptor_type<storage_buffer>>
  %2 = hal.interface.binding.subspan layout(#gemv_layout) binding(2) alignment(64) offset(%c0) : memref<2x4x16xi32, #hal.descriptor_type<storage_buffer>>
  %x = memref.alloc() {sa.layout = "packed", sa.mem = "spad_a"} : memref<2x288xi8>
  sahl.load %0, %x : memref<2x288xi8, #hal.descriptor_type<storage_buffer>>, memref<2x288xi8>
  %acc = memref.alloc() {sa.layout = "packed", sa.mem = "acc"} : memref<2x4x16xi32>
  sahl.gemv %x, %1, %acc : memref<2x288xi8>, memref<4x288x16xi8, #hal.descriptor_type<storage_buffer>>, memref<2x4x16xi32>
  sahl.store %acc, %2 : memref<2x4x16xi32>, memref<2x4x16xi32, #hal.descriptor_type<storage_buffer>>
  return
}
