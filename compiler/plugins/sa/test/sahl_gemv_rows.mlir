// sahl.gemv of two rows of x (GEMV_MR = 2, docs/multirow_gemv_design.md §4.1):
// one LD in mode GEMV with gemv_rows = 2 (x [2, K] contiguous in SPAD_A, acc
// [2 S, D]: row m's strip s at word m S + s), and its error on a unit of one row.
// RUN: iree-opt --iree-sahl-to-sahw="d=16 gemv-ports=4 gemv-mr=2" %s | FileCheck %s
// RUN: iree-opt --iree-sahl-to-sahw="d=16 gemv-ports=4" --verify-diagnostics %s
// CHECK-LABEL: sahw.template "gemv_rows"
// CHECK: sahw.ld %{{.+}} {ddr = 0 : i64, laddr = [[X:[0-9]+]] : i64, pitch = 576 : i64, row_bytes = 576 : i64, rows = 1 : i64}
// CHECK-NEXT: sahw.ld %{{.+}} {cstep = 1 : i64, ddr = 0 : i64, gemv_rows = 2 : i64, laddr = [[C:[0-9]+]] : i64, mode = 2 : i64, pitch = 4608 : i64, row_bytes = 4608 : i64, rows = 4 : i64}
// CHECK-NEXT: sahw.st %{{.+}} {ddr = 0 : i64, laddr = [[C]] : i64, pitch = 512 : i64, row_bytes = 512 : i64, rows = 1 : i64}
#gemv_layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>]>
// expected-error @below {{gemv: rows of x beyond the unit's GEMV_MR}}
func.func @gemv_rows() {
  %c0 = arith.constant 0 : index
  %0 = hal.interface.binding.subspan layout(#gemv_layout) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : memref<2x288xi8, #hal.descriptor_type<storage_buffer>>
  %1 = hal.interface.binding.subspan layout(#gemv_layout) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : memref<4x288x16xi8, #hal.descriptor_type<storage_buffer>>
  %2 = hal.interface.binding.subspan layout(#gemv_layout) binding(2) alignment(64) offset(%c0) : memref<8x16xi32, #hal.descriptor_type<storage_buffer>>
  %x = memref.alloc() {sa.layout = "packed", sa.mem = "spad_a"} : memref<2x288xi8>
  sahl.load %0, %x : memref<2x288xi8, #hal.descriptor_type<storage_buffer>>, memref<2x288xi8>
  %acc = memref.alloc() {sa.layout = "packed", sa.mem = "acc"} : memref<8x16xi32>
  sahl.gemv %x, %1, %acc : memref<2x288xi8>, memref<4x288x16xi8, #hal.descriptor_type<storage_buffer>>, memref<8x16xi32>
  sahl.store %acc, %2 : memref<8x16xi32>, memref<8x16xi32, #hal.descriptor_type<storage_buffer>>
  return
}
