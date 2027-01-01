// sahw-entries: a computed entry's positions padded to one stride
// (docs/moe_prefill_design.md §4.5).
// RUN: iree-opt --iree-sahw-entries %s | FileCheck %s

// Position 0 is three descriptors (a LOOP of one command counts two), position 1
// one: the stride 3, two nops after position 1's command, the LDPARAM's factor
// 3 (PARAM = S * 3) and the jump's stride 3. The last position is not padded.
// CHECK-LABEL: sahw.template "pairs"
// CHECK:      sahw.ldparam %{{.+}}, %{{.+}} {add = 0 : i64, addr = 0 : i64, mul = 3 : i64, sa.entry_stride}
// CHECK-NEXT: sahw.jump dyn(%{{.+}}) {dyn_add = array<i1: true>, dyn_fields = array<i32: 1>, offset = 1 : i64, stride = 3 : i64}
// CHECK-NEXT: sahw.entry {index = 0 : i64}
// CHECK-NEXT: sahw.ve
// CHECK-NEXT: sahw.loop
// CHECK:      sahw.entry {index = 1 : i64}
// CHECK-NEXT: sahw.ve
// CHECK-NEXT: sahw.nop
// CHECK-NEXT: sahw.nop
// CHECK-NEXT: sahw.entry {index = 2 : i64}
// CHECK-NEXT: sahw.ve
// CHECK-NEXT: {{^ *}}}
sahw.template "pairs" attributes {bindings = 1 : i64, constants = 0 : i64} {
  %t = sahw.base binding(0)
  %s = sahw.private
  %k1 = sahw.private
  %k2 = sahw.private
  sahw.body {
    sahw.ldparam %s, %t {addr = 0 : i64, mul = 1 : i64, add = 0 : i64, sa.entry_stride}
    sahw.jump dyn(%s) {offset = 1 : i64, dyn_fields = array<i32: 1>, dyn_add = array<i1: true>}
    sahw.entry {index = 0 : i64}
    sahw.ve {src1 = 805306368 : i64, src2 = 805306404 : i64, dst = 805306440 : i64, length = 16 : i64, op = 0 : i64, types = 15 : i64, fp = true, imm = 0.0 : f32, a = 1.0 : f32, b = -0.0 : f32}
    sahw.loop 2, %k1 step 0, %k2 step 0 {
      sahw.ve {src1 = 805306368 : i64, src2 = 805306404 : i64, dst = 805306440 : i64, length = 16 : i64, op = 0 : i64, types = 15 : i64, fp = true, imm = 0.0 : f32, a = 1.0 : f32, b = -0.0 : f32}
    }
    sahw.entry {index = 1 : i64}
    sahw.ve {src1 = 805306368 : i64, src2 = 805306404 : i64, dst = 805306440 : i64, length = 16 : i64, op = 0 : i64, types = 15 : i64, fp = true, imm = 0.0 : f32, a = 1.0 : f32, b = -0.0 : f32}
    sahw.entry {index = 2 : i64}
    sahw.ve {src1 = 805306368 : i64, src2 = 805306404 : i64, dst = 805306440 : i64, length = 16 : i64, op = 0 : i64, types = 15 : i64, fp = true, imm = 0.0 : f32, a = 1.0 : f32, b = -0.0 : f32}
  }
}
