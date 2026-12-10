// sahl-tile: flat pieces when an operation reads a reduction's result (IREE
// v3.14 forms an int8 quantization by the absolute maximum into the dispatch of
// the maximum; here a scale by it). sahl_tile.mlir's SiLU + abs-max, the SiLU's
// values then divided by the maximum (16384 elements, five pieces of 3280):
// first the pieces without the division (the maximum complete: the later
// pieces accumulate, each stores the maximum as before), then the pieces again,
// the SiLU computed again (its loads, not the maximum's reduction or store) and
// divided by the whole vector's maximum, each piece storing its results.
// RUN: iree-opt --iree-sahl-tile %s | FileCheck %s
// RUN: iree-opt --iree-sahl-tile --iree-sahl-to-sahw --iree-sahw-fuse-ve %s | FileCheck %s --check-prefix=LOW
// CHECK-LABEL: func.func @two_pass_scale_by_max
// CHECK: sahl.reserve %[[MAX:.+]] {bcast} : memref<f32>
// CHECK-NEXT: linalg.fill ins(%{{.+}} : f32) outs(%[[MAX]] : memref<f32>)
// First pass: the maximum over the five pieces, only it stored.
// CHECK-COUNT-5: iterator_types = ["reduction"]
// CHECK-NOT: memref<3280xf32>, memref<f32>
// CHECK: sahl.store %[[MAX]], %{{.+}} : memref<f32>
// Second pass: no reduction; the SiLU again, the division by the maximum, the results stored.
// CHECK: sahl.scope {
// CHECK-NOT: iterator_types = ["reduction"]
// CHECK: memref.subview %{{.+}}[0] [3280] [1]
// CHECK: linalg.generic
// CHECK: linalg.generic {{.*}}ins(%{{.+}}, %[[MAX]] : memref<3280xf32>, memref<f32>)
// CHECK: sahl.store %{{.+}}, %{{.+}} : memref<3280xf32>
// CHECK-NOT: iterator_types = ["reduction"]
// CHECK: sahl.store %{{.+}}, %{{.+}} : memref<3264xf32>
// CHECK-NOT: sahl.scope
// CHECK: return
// LOW-LABEL: sahw.template "two_pass_scale_by_max"
// LOW-COUNT-5: sahw.st %{{.+}} {ddr = 1024 : i64, {{.*}}row_bytes = 8 : i64
// LOW-COUNT-4: sahw.st %{{.+}} {ddr = {{[0-9]+}} : i64, laddr = {{[0-9]+}} : i64, pitch = 13120 : i64, row_bytes = 13120 : i64
// LOW: sahw.st %{{.+}} {ddr = 252288 : i64, {{.*}}row_bytes = 13056 : i64

func.func @two_pass_scale_by_max() {
  %cst = arith.constant 1.000000e+00 : f32
  %cst_0 = arith.constant 0xFF800000 : f32
  %c3200 = arith.constant 3200 : index
  %c134272 = arith.constant 134272 : index
  %c1024 = arith.constant 1024 : index
  %c199808 = arith.constant 199808 : index
  %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c3200) flags("ReadOnly|Indirect") : memref<32768xf32, strided<[1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c134272) flags("ReadOnly|Indirect") : memref<16384xf32, strided<[1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c1024) flags(Indirect) : memref<f32, strided<[], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c199808) flags(Indirect) : memref<16384xf32, strided<[1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %alloc = memref.alloc() : memref<f32>
  %alloc_1 = memref.alloc() : memref<16384xf32>
  %subview = memref.subview %0[16384] [16384] [1] : memref<32768xf32, strided<[1], offset: ?>, #hal.descriptor_type<storage_buffer>> to memref<16384xf32, strided<[1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %subview_2 = memref.subview %0[0] [16384] [1] : memref<32768xf32, strided<[1], offset: ?>, #hal.descriptor_type<storage_buffer>> to memref<16384xf32, strided<[1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  linalg.fill ins(%cst_0 : f32) outs(%alloc : memref<f32>)
  %alloc_3 = memref.alloc() : memref<16384xf32>
  sahl.load %subview_2, %alloc_3 : memref<16384xf32, strided<[1], offset: ?>, #hal.descriptor_type<storage_buffer>>, memref<16384xf32>
  %alloc_4 = memref.alloc() : memref<16384xf32>
  sahl.load %1, %alloc_4 : memref<16384xf32, strided<[1], offset: ?>, #hal.descriptor_type<storage_buffer>>, memref<16384xf32>
  %alloc_5 = memref.alloc() : memref<16384xf32>
  sahl.load %subview, %alloc_5 : memref<16384xf32, strided<[1], offset: ?>, #hal.descriptor_type<storage_buffer>>, memref<16384xf32>
  linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%alloc_3, %alloc_4, %alloc_5 : memref<16384xf32>, memref<16384xf32>, memref<16384xf32>) outs(%alloc_1 : memref<16384xf32>) {
  ^bb0(%in: f32, %in_6: f32, %in_7: f32, %out: f32):
    %4 = arith.addf %in_6, %cst : f32
    %5 = arith.divf %cst, %4 : f32
    %6 = arith.mulf %in, %5 : f32
    %7 = arith.mulf %6, %in_7 : f32
    linalg.yield %7 : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%alloc_1 : memref<16384xf32>) outs(%alloc : memref<f32>) {
  ^bb0(%in: f32, %out: f32):
    %4 = math.absf %in : f32
    %5 = arith.maximumf %4, %out : f32
    linalg.yield %5 : f32
  }
  %alloc_6 = memref.alloc() : memref<16384xf32>
  linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%alloc_1, %alloc : memref<16384xf32>, memref<f32>) outs(%alloc_6 : memref<16384xf32>) {
  ^bb0(%in: f32, %in_8: f32, %out: f32):
    %4 = arith.divf %cst, %in_8 : f32
    %5 = arith.mulf %in, %4 : f32
    linalg.yield %5 : f32
  }
  sahl.store %alloc, %2 : memref<f32>, memref<f32, strided<[], offset: ?>, #hal.descriptor_type<storage_buffer>>
  sahl.store %alloc_6, %3 : memref<16384xf32>, memref<16384xf32, strided<[1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  return
}

