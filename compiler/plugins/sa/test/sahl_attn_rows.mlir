// A prefill chunk's attention with fewer rows than D (M = 2: SmolLM2-135M-W8A8,
// hf_generic --prefill 2, D = 16, 4 GEMV ports; the dispatch as sa-to-sahl gets
// it). The chunk kernel takes D rows; these rows match one decode attention
// kernel each (bit-exact with decode), the K / V conversion they share cloned
// into the second (docs/multirow_gemv_design.md §5). Before, the kernel was
// left unexpanded and the dispatch ran on the host.
// RUN: iree-opt --iree-sa-to-sahl="d=16 gemv-ports=4" %s | FileCheck %s
// RUN: iree-opt --iree-sa-to-sahl="d=16 gemv-ports=4" --iree-sahl-schedule \
// RUN:   --iree-sahl-expand-kernels="d=16 gemv-ports=4" %s | FileCheck %s --check-prefix=EXP

// CHECK-LABEL: func.func @prefill$async_dispatch_16
// CHECK-NOT:   attn_chunk
// CHECK:       sahl.kernel "attn_layer"
// CHECK-NOT:   attn_chunk
// CHECK:       sahl.kernel "attn_layer"
// CHECK-NOT:   sahl.kernel "attn_

// EXP-LABEL: func.func @prefill$async_dispatch_16
// EXP-NOT:   sa.unexpanded
// EXP:       sahl.gemv
// EXP-NOT:   sa.unexpanded
// EXP:       sahl.store
// EXP-NOT:   sa.unexpanded
// EXP:       sahl.store
// EXP-NOT:   sa.unexpanded

func.func @prefill$async_dispatch_16_matmul_like_3x3x4x16xD_i32() {
  %c9 = arith.constant 9 : index
  %c32 = arith.constant 32 : index
  %c2 = arith.constant 2 : index
  %c32_i64 = arith.constant 32 : i64
  %cst = arith.constant 1.250000e-01 : f32
  %c0_i64 = arith.constant 0 : i64
  %cst_0 = arith.constant 0.00787401571 : f32
  %cst_1 = arith.constant 1.000000e+00 : f32
  %cst_2 = arith.constant 0.000000e+00 : f32
  %cst_3 = arith.constant 0x7F800000 : f32
  %cst_4 = arith.constant 3.40282347E+38 : f32
  %cst_5 = arith.constant 0xFF800000 : f32
  %cst_6 = arith.constant -3.40282347E+38 : f32
  %cst_7 = arith.constant -1.270000e+02 : f32
  %cst_8 = arith.constant 1.270000e+02 : f32
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %c1024768 = arith.constant 1024768 : index
  %c959232 = arith.constant 959232 : index
  %c0_i32 = arith.constant 0 : i32
  %0 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
  %1 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
  %2 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
  %3 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
  %4 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
  %5 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
  %6 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
  %7 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
  %8 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(8) : i32
  %9 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(9) : i32
  %10 = arith.index_castui %0 : i32 to index
  %11 = arith.index_castui %0 : i32 to index
  %12 = arith.index_castui %1 : i32 to index
  %13 = arith.index_castui %2 : i32 to index
  %14 = arith.index_castui %3 : i32 to index
  %15 = arith.index_castui %4 : i32 to index
  %16 = arith.extui %5 : i32 to i64
  %17 = arith.extui %6 : i32 to i64
  %18 = arith.shli %17, %c32_i64 : i64
  %19 = arith.ori %16, %18 : i64
  %20 = arith.index_castui %19 : i64 to index
  %21 = arith.index_castui %7 : i32 to index
  %22 = arith.bitcast %8 : i32 to f32
  %23 = arith.index_castui %9 : i32 to index
  %24:9 = util.assume.int 
      %10[<umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>], 
      %11[<umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>], 
      %12[<umin = 1376000, umax = 1376000, udiv = 1376000>, <umin = 1372928, umax = 1372928, udiv = 1372928>, <umin = 1369856, umax = 1369856, udiv = 1369856>, <umin = 1366784, umax = 1366784, udiv = 1366784>, <umin = 1363712, umax = 1363712, udiv = 1363712>, <umin = 1360640, umax = 1360640, udiv = 1360640>, <umin = 1357568, umax = 1357568, udiv = 1357568>, <umin = 1354496, umax = 1354496, udiv = 1354496>, <umin = 1351424, umax = 1351424, udiv = 1351424>, <umin = 1348352, umax = 1348352, udiv = 1348352>, <umin = 1345280, umax = 1345280, udiv = 1345280>, <umin = 1342208, umax = 1342208, udiv = 1342208>, <umin = 1339136, umax = 1339136, udiv = 1339136>, <umin = 1336064, umax = 1336064, udiv = 1336064>, <umin = 1332992, umax = 1332992, udiv = 1332992>, <umin = 1329920, umax = 1329920, udiv = 1329920>, <umin = 1326848, umax = 1326848, udiv = 1326848>, <umin = 1323776, umax = 1323776, udiv = 1323776>, <umin = 1320704, umax = 1320704, udiv = 1320704>, <umin = 1317632, umax = 1317632, udiv = 1317632>, <umin = 1314560, umax = 1314560, udiv = 1314560>, <umin = 1311488, umax = 1311488, udiv = 1311488>, <umin = 1308416, umax = 1308416, udiv = 1308416>, <umin = 1305344, umax = 1305344, udiv = 1305344>, <umin = 1302272, umax = 1302272, udiv = 1302272>, <umin = 1299200, umax = 1299200, udiv = 1299200>, <umin = 1296128, umax = 1296128, udiv = 1296128>, <umin = 1293056, umax = 1293056, udiv = 1293056>, <umin = 1289984, umax = 1289984, udiv = 1289984>, <umin = 1286912, umax = 1286912, udiv = 1286912>, <umin = 1376000, umax = 1376000, udiv = 1376000>, <umin = 1372928, umax = 1372928, udiv = 1372928>, <umin = 1369856, umax = 1369856, udiv = 1369856>, <umin = 1366784, umax = 1366784, udiv = 1366784>, <umin = 1363712, umax = 1363712, udiv = 1363712>, <umin = 1360640, umax = 1360640, udiv = 1360640>, <umin = 1357568, umax = 1357568, udiv = 1357568>, <umin = 1354496, umax = 1354496, udiv = 1354496>, <umin = 1351424, umax = 1351424, udiv = 1351424>, <umin = 1348352, umax = 1348352, udiv = 1348352>, <umin = 1345280, umax = 1345280, udiv = 1345280>, <umin = 1342208, umax = 1342208, udiv = 1342208>, <umin = 1339136, umax = 1339136, udiv = 1339136>, <umin = 1336064, umax = 1336064, udiv = 1336064>, <umin = 1332992, umax = 1332992, udiv = 1332992>, <umin = 1329920, umax = 1329920, udiv = 1329920>, <umin = 1326848, umax = 1326848, udiv = 1326848>, <umin = 1323776, umax = 1323776, udiv = 1323776>, <umin = 1320704, umax = 1320704, udiv = 1320704>, <umin = 1317632, umax = 1317632, udiv = 1317632>, <umin = 1314560, umax = 1314560, udiv = 1314560>, <umin = 1311488, umax = 1311488, udiv = 1311488>, <umin = 1308416, umax = 1308416, udiv = 1308416>, <umin = 1305344, umax = 1305344, udiv = 1305344>, <umin = 1302272, umax = 1302272, udiv = 1302272>, <umin = 1299200, umax = 1299200, udiv = 1299200>, <umin = 1296128, umax = 1296128, udiv = 1296128>, <umin = 1293056, umax = 1293056, udiv = 1293056>, <umin = 1289984, umax = 1289984, udiv = 1289984>, <umin = 1286912, umax = 1286912, udiv = 1286912>], 
      %13[<umin = 1474560, umax = 1474560, udiv = 1474560>, <umin = 1526784, umax = 1526784, udiv = 1526784>, <umin = 1579008, umax = 1579008, udiv = 1579008>, <umin = 1631232, umax = 1631232, udiv = 1631232>, <umin = 1683456, umax = 1683456, udiv = 1683456>, <umin = 1735680, umax = 1735680, udiv = 1735680>, <umin = 1787904, umax = 1787904, udiv = 1787904>, <umin = 1840128, umax = 1840128, udiv = 1840128>, <umin = 1892352, umax = 1892352, udiv = 1892352>, <umin = 1944576, umax = 1944576, udiv = 1944576>, <umin = 1996800, umax = 1996800, udiv = 1996800>, <umin = 2049024, umax = 2049024, udiv = 2049024>, <umin = 2101248, umax = 2101248, udiv = 2101248>, <umin = 2153472, umax = 2153472, udiv = 2153472>, <umin = 2205696, umax = 2205696, udiv = 2205696>, <umin = 2257920, umax = 2257920, udiv = 2257920>, <umin = 2310144, umax = 2310144, udiv = 2310144>, <umin = 2362368, umax = 2362368, udiv = 2362368>, <umin = 2414592, umax = 2414592, udiv = 2414592>, <umin = 2466816, umax = 2466816, udiv = 2466816>, <umin = 2519040, umax = 2519040, udiv = 2519040>, <umin = 2571264, umax = 2571264, udiv = 2571264>, <umin = 2623488, umax = 2623488, udiv = 2623488>, <umin = 2675712, umax = 2675712, udiv = 2675712>, <umin = 2727936, umax = 2727936, udiv = 2727936>, <umin = 2780160, umax = 2780160, udiv = 2780160>, <umin = 2832384, umax = 2832384, udiv = 2832384>, <umin = 2884608, umax = 2884608, udiv = 2884608>, <umin = 2936832, umax = 2936832, udiv = 2936832>, <umin = 2989056, umax = 2989056, udiv = 2989056>, <umin = 1474560, umax = 1474560, udiv = 1474560>, <umin = 1526784, umax = 1526784, udiv = 1526784>, <umin = 1579008, umax = 1579008, udiv = 1579008>, <umin = 1631232, umax = 1631232, udiv = 1631232>, <umin = 1683456, umax = 1683456, udiv = 1683456>, <umin = 1735680, umax = 1735680, udiv = 1735680>, <umin = 1787904, umax = 1787904, udiv = 1787904>, <umin = 1840128, umax = 1840128, udiv = 1840128>, <umin = 1892352, umax = 1892352, udiv = 1892352>, <umin = 1944576, umax = 1944576, udiv = 1944576>, <umin = 1996800, umax = 1996800, udiv = 1996800>, <umin = 2049024, umax = 2049024, udiv = 2049024>, <umin = 2101248, umax = 2101248, udiv = 2101248>, <umin = 2153472, umax = 2153472, udiv = 2153472>, <umin = 2205696, umax = 2205696, udiv = 2205696>, <umin = 2257920, umax = 2257920, udiv = 2257920>, <umin = 2310144, umax = 2310144, udiv = 2310144>, <umin = 2362368, umax = 2362368, udiv = 2362368>, <umin = 2414592, umax = 2414592, udiv = 2414592>, <umin = 2466816, umax = 2466816, udiv = 2466816>, <umin = 2519040, umax = 2519040, udiv = 2519040>, <umin = 2571264, umax = 2571264, udiv = 2571264>, <umin = 2623488, umax = 2623488, udiv = 2623488>, <umin = 2675712, umax = 2675712, udiv = 2675712>, <umin = 2727936, umax = 2727936, udiv = 2727936>, <umin = 2780160, umax = 2780160, udiv = 2780160>, <umin = 2832384, umax = 2832384, udiv = 2832384>, <umin = 2884608, umax = 2884608, udiv = 2884608>, <umin = 2936832, umax = 2936832, udiv = 2936832>, <umin = 2989056, umax = 2989056, udiv = 2989056>], 
      %14[<umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 9216, umax = 9216, udiv = 9216>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 9216, umax = 9216, udiv = 9216>], 
      %15[<umin = 0, umax = 7680>, <umin = 0, umax = 7424>, <umin = 0, umax = 7168>, <umin = 0, umax = 6912>, <umin = 0, umax = 6656>, <umin = 0, umax = 6400>, <umin = 0, umax = 6144>, <umin = 0, umax = 5888>, <umin = 0, umax = 5632>, <umin = 0, umax = 5376>, <umin = 0, umax = 5120>, <umin = 0, umax = 4864>, <umin = 0, umax = 4608>, <umin = 0, umax = 4352>, <umin = 0, umax = 4096>, <umin = 0, umax = 3840>, <umin = 0, umax = 3584>, <umin = 0, umax = 3328>, <umin = 0, umax = 3072>, <umin = 0, umax = 2816>, <umin = 0, umax = 2560>, <umin = 0, umax = 2304>, <umin = 0, umax = 2048>, <umin = 0, umax = 1792>, <umin = 0, umax = 1536>, <umin = 0, umax = 1280>, <umin = 0, umax = 1024>, <umin = 0, umax = 768>, <umin = 0, umax = 512>, <umin = 0, umax = 256>, <umin = 0, umax = 7680>, <umin = 0, umax = 7424>, <umin = 0, umax = 7168>, <umin = 0, umax = 6912>, <umin = 0, umax = 6656>, <umin = 0, umax = 6400>, <umin = 0, umax = 6144>, <umin = 0, umax = 5888>, <umin = 0, umax = 5632>, <umin = 0, umax = 5376>, <umin = 0, umax = 5120>, <umin = 0, umax = 4864>, <umin = 0, umax = 4608>, <umin = 0, umax = 4352>, <umin = 0, umax = 4096>, <umin = 0, umax = 3840>, <umin = 0, umax = 3584>, <umin = 0, umax = 3328>, <umin = 0, umax = 3072>, <umin = 0, umax = 2816>, <umin = 0, umax = 2560>, <umin = 0, umax = 2304>, <umin = 0, umax = 2048>, <umin = 0, umax = 1792>, <umin = 0, umax = 1536>, <umin = 0, umax = 1280>, <umin = 0, umax = 1024>, <umin = 0, umax = 768>, <umin = 0, umax = 512>, <umin = 0, umax = 256>], 
      %20<umin = 0, umax = 9007199254740991>, 
      %21<umin = 0, umax = 272>, 
      %23[<umin = 0, umax = 0>, <umin = 256, umax = 256, udiv = 256>, <umin = 512, umax = 512, udiv = 512>, <umin = 768, umax = 768, udiv = 768>, <umin = 1024, umax = 1024, udiv = 1024>, <umin = 1280, umax = 1280, udiv = 1280>, <umin = 1536, umax = 1536, udiv = 1536>, <umin = 1792, umax = 1792, udiv = 1792>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 2304, umax = 2304, udiv = 2304>, <umin = 2560, umax = 2560, udiv = 2560>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 3072, umax = 3072, udiv = 3072>, <umin = 3328, umax = 3328, udiv = 3328>, <umin = 3584, umax = 3584, udiv = 3584>, <umin = 3840, umax = 3840, udiv = 3840>, <umin = 4096, umax = 4096, udiv = 4096>, <umin = 4352, umax = 4352, udiv = 4352>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4864, umax = 4864, udiv = 4864>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5376, umax = 5376, udiv = 5376>, <umin = 5632, umax = 5632, udiv = 5632>, <umin = 5888, umax = 5888, udiv = 5888>, <umin = 6144, umax = 6144, udiv = 6144>, <umin = 6400, umax = 6400, udiv = 6400>, <umin = 6656, umax = 6656, udiv = 6656>, <umin = 6912, umax = 6912, udiv = 6912>, <umin = 7168, umax = 7168, udiv = 7168>, <umin = 7424, umax = 7424, udiv = 7424>, <umin = 0, umax = 0>, <umin = 256, umax = 256, udiv = 256>, <umin = 512, umax = 512, udiv = 512>, <umin = 768, umax = 768, udiv = 768>, <umin = 1024, umax = 1024, udiv = 1024>, <umin = 1280, umax = 1280, udiv = 1280>, <umin = 1536, umax = 1536, udiv = 1536>, <umin = 1792, umax = 1792, udiv = 1792>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 2304, umax = 2304, udiv = 2304>, <umin = 2560, umax = 2560, udiv = 2560>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 3072, umax = 3072, udiv = 3072>, <umin = 3328, umax = 3328, udiv = 3328>, <umin = 3584, umax = 3584, udiv = 3584>, <umin = 3840, umax = 3840, udiv = 3840>, <umin = 4096, umax = 4096, udiv = 4096>, <umin = 4352, umax = 4352, udiv = 4352>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4864, umax = 4864, udiv = 4864>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5376, umax = 5376, udiv = 5376>, <umin = 5632, umax = 5632, udiv = 5632>, <umin = 5888, umax = 5888, udiv = 5888>, <umin = 6144, umax = 6144, udiv = 6144>, <umin = 6400, umax = 6400, udiv = 6400>, <umin = 6656, umax = 6656, udiv = 6656>, <umin = 6912, umax = 6912, udiv = 6912>, <umin = 7168, umax = 7168, udiv = 7168>, <umin = 7424, umax = 7424, udiv = 7424>]
    : index, index, index, index, index, index, index, index, index
  %25 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%24#0) flags("ReadOnly|Indirect") : memref<1x2x1x9x1x32x2x1xf32, strided<[1152, 576, 576, 64, 64, 2, 1, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %26 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : memref<2xi64, #hal.descriptor_type<storage_buffer>>
  %27 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c1024768) flags(ReadOnly) : memref<256x64xf32, strided<[64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %28 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c959232) flags(ReadOnly) : memref<256x64xf32, strided<[64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %29 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%24#1) flags("ReadOnly|Indirect") : memref<1x2x3x3x64xf32, strided<[1152, 576, 192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %30 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%24#2) flags(ReadOnly) : memref<3x3x64xf32, strided<[192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %31 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags(ReadOnly) : memref<7680x3x64xi8, #hal.descriptor_type<storage_buffer>>
  %32 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%24#3) flags(ReadOnly) : memref<3x4x272x16xi8, strided<[17408, 4352, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %33 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%24#4) flags(Indirect) : memref<2x3x3x4x16xf32, strided<[576, 192, 64, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %34 = iree_tensor_ext.dispatch.workload.ordinal %24#5, 0 : index
  %35 = iree_tensor_ext.dispatch.workload.ordinal %24#6, 1 : index
  %36 = iree_tensor_ext.dispatch.workload.ordinal %24#7, 2 : index
  %37 = util.assume.int %34<umin = 0, umax = 256> : index
  %38 = util.assume.int %35<umin = 0, umax = 256> : index
  %39 = util.assume.int %36<umin = 0, umax = 256> : index
  %subview = memref.subview %25[0, 0, 0, 0, 0, 0, 0, 0] [1, 1, 1, 9, 1, 32, 2, 1] [1, 1, 1, 1, 1, 1, 1, 1] : memref<1x2x1x9x1x32x2x1xf32, strided<[1152, 576, 576, 64, 64, 2, 1, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> to memref<1x9x1x32x2x1xf32, strided<[1152, 64, 64, 2, 1, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %alloc = memref.alloc() : memref<576xf32>
  linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%alloc : memref<576xf32>) {
  ^bb0(%out: f32):
    %40 = linalg.index 0 : index
    %41 = arith.remsi %40, %c2 : index
    %42 = arith.divsi %40, %c2 : index
    %43 = arith.remsi %42, %c32 : index
    %44 = arith.divsi %42, %c32 : index
    %45 = arith.remsi %44, %c9 : index
    %46 = arith.subi %c1, %41 : index
    %47 = memref.load %subview[%c0, %45, %c0, %43, %46, %c0] : memref<1x9x1x32x2x1xf32, strided<[1152, 64, 64, 2, 1, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
    %48 = arith.negf %47 : f32
    %49 = arith.cmpi eq, %46, %c1 : index
    %50 = arith.select %49, %48, %47 : f32
    linalg.yield %50 : f32
  }
  %expand_shape = memref.expand_shape %alloc [[0, 1, 2]] output_shape [3, 3, 64] : memref<576xf32> into memref<3x3x64xf32>
  %subview_9 = memref.subview %25[0, 1, 0, 0, 0, 0, 0, 0] [1, 1, 1, 9, 1, 32, 2, 1] [1, 1, 1, 1, 1, 1, 1, 1] : memref<1x2x1x9x1x32x2x1xf32, strided<[1152, 576, 576, 64, 64, 2, 1, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> to memref<1x9x1x32x2x1xf32, strided<[1152, 64, 64, 2, 1, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %alloc_10 = memref.alloc() : memref<576xf32>
  linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%alloc_10 : memref<576xf32>) {
  ^bb0(%out: f32):
    %40 = linalg.index 0 : index
    %41 = arith.remsi %40, %c2 : index
    %42 = arith.divsi %40, %c2 : index
    %43 = arith.remsi %42, %c32 : index
    %44 = arith.divsi %42, %c32 : index
    %45 = arith.remsi %44, %c9 : index
    %46 = arith.subi %c1, %41 : index
    %47 = memref.load %subview_9[%c0, %45, %c0, %43, %46, %c0] : memref<1x9x1x32x2x1xf32, strided<[1152, 64, 64, 2, 1, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
    %48 = arith.negf %47 : f32
    %49 = arith.cmpi eq, %46, %c1 : index
    %50 = arith.select %49, %48, %47 : f32
    linalg.yield %50 : f32
  }
  %expand_shape_11 = memref.expand_shape %alloc_10 [[0, 1, 2]] output_shape [3, 3, 64] : memref<576xf32> into memref<3x3x64xf32>
  %alloc_12 = memref.alloc() : memref<64xf32>
  %subview_13 = memref.subview %26[0] [1] [1] : memref<2xi64, #hal.descriptor_type<storage_buffer>> to memref<i64, strided<[]>, #hal.descriptor_type<storage_buffer>>
  %alloc_14 = memref.alloc() : memref<64xf32>
  linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%subview_13 : memref<i64, strided<[]>, #hal.descriptor_type<storage_buffer>>) outs(%alloc_14 : memref<64xf32>) {
  ^bb0(%in: i64, %out: f32):
    %40 = arith.index_cast %in : i64 to index
    %41 = linalg.index 0 : index
    %42 = memref.load %27[%40, %41] : memref<256x64xf32, strided<[64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
    linalg.yield %42 : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%subview_13 : memref<i64, strided<[]>, #hal.descriptor_type<storage_buffer>>) outs(%alloc_12 : memref<64xf32>) {
  ^bb0(%in: i64, %out: f32):
    %40 = arith.index_cast %in : i64 to index
    %41 = linalg.index 0 : index
    %42 = memref.load %28[%40, %41] : memref<256x64xf32, strided<[64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
    linalg.yield %42 : f32
  }
  %alloc_15 = memref.alloc() : memref<3x3x64xi32>
  %alloc_16 = memref.alloc() : memref<3x3xf32>
  linalg.fill ins(%cst_5 : f32) outs(%alloc_16 : memref<3x3xf32>)
  %alloc_17 = memref.alloc() : memref<3x3x64xf32>
  %subview_18 = memref.subview %29[0, 0, 0, 0, 0] [1, 1, 3, 3, 64] [1, 1, 1, 1, 1] : memref<1x2x3x3x64xf32, strided<[1152, 576, 192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> to memref<3x3x64xf32, strided<[192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%subview_18, %alloc_14, %expand_shape, %alloc_12, %30 : memref<3x3x64xf32, strided<[192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>, memref<64xf32>, memref<3x3x64xf32>, memref<64xf32>, memref<3x3x64xf32, strided<[192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) outs(%alloc_17 : memref<3x3x64xf32>) {
  ^bb0(%in: f32, %in_49: f32, %in_50: f32, %in_51: f32, %in_52: f32, %out: f32):
    %40 = arith.mulf %in_50, %in_51 : f32
    %41 = arith.mulf %in, %in_49 : f32
    %42 = arith.addf %41, %40 : f32
    %43 = arith.mulf %42, %in_52 : f32
    linalg.yield %43 : f32
  }
  %alloc_19 = memref.alloc() : memref<3x3xf32>
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%alloc_16 : memref<3x3xf32>) outs(%alloc_19 : memref<3x3xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%alloc_17 : memref<3x3x64xf32>) outs(%alloc_19 : memref<3x3xf32>) {
  ^bb0(%in: f32, %out: f32):
    %40 = math.absf %in : f32
    %41 = arith.maximumf %40, %out : f32
    linalg.yield %41 : f32
  }
  %alloc_20 = memref.alloc() : memref<3x3xf32>
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%alloc_19 : memref<3x3xf32>) outs(%alloc_20 : memref<3x3xf32>) {
  ^bb0(%in: f32, %out: f32):
    %40 = arith.mulf %in, %cst_0 : f32
    linalg.yield %40 : f32
  }
  %alloc_21 = memref.alloc() : memref<3x3x64xi32>
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%alloc_17, %alloc_20 : memref<3x3x64xf32>, memref<3x3xf32>) outs(%alloc_21 : memref<3x3x64xi32>) {
  ^bb0(%in: f32, %in_49: f32, %out: i32):
    %40 = arith.divf %cst_1, %in_49 : f32
    %41 = arith.mulf %in, %40 : f32
    %42 = arith.cmpf une, %41, %41 : f32
    %43 = arith.select %42, %cst_2, %41 : f32
    %44 = arith.cmpf oeq, %43, %cst_3 : f32
    %45 = arith.select %44, %cst_4, %43 : f32
    %46 = arith.cmpf oeq, %45, %cst_5 : f32
    %47 = arith.select %46, %cst_6, %45 : f32
    %48 = math.roundeven %47 : f32
    %49 = arith.cmpf ult, %48, %cst_7 : f32
    %50 = arith.select %49, %cst_7, %48 : f32
    %51 = arith.cmpf ugt, %50, %cst_8 : f32
    %52 = arith.select %51, %cst_8, %50 : f32
    %53 = arith.fptosi %52 : f32 to i8
    %54 = arith.extsi %53 : i8 to i32
    linalg.yield %54 : i32
  }
  %subview_22 = memref.subview %26[1] [1] [1] : memref<2xi64, #hal.descriptor_type<storage_buffer>> to memref<i64, strided<[], offset: 1>, #hal.descriptor_type<storage_buffer>>
  %alloc_23 = memref.alloc() : memref<64xf32>
  linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%subview_22 : memref<i64, strided<[], offset: 1>, #hal.descriptor_type<storage_buffer>>) outs(%alloc_23 : memref<64xf32>) {
  ^bb0(%in: i64, %out: f32):
    %40 = arith.index_cast %in : i64 to index
    %41 = linalg.index 0 : index
    %42 = memref.load %27[%40, %41] : memref<256x64xf32, strided<[64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
    linalg.yield %42 : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%subview_22 : memref<i64, strided<[], offset: 1>, #hal.descriptor_type<storage_buffer>>) outs(%alloc_12 : memref<64xf32>) {
  ^bb0(%in: i64, %out: f32):
    %40 = arith.index_cast %in : i64 to index
    %41 = linalg.index 0 : index
    %42 = memref.load %28[%40, %41] : memref<256x64xf32, strided<[64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
    linalg.yield %42 : f32
  }
  %subview_24 = memref.subview %29[0, 1, 0, 0, 0] [1, 1, 3, 3, 64] [1, 1, 1, 1, 1] : memref<1x2x3x3x64xf32, strided<[1152, 576, 192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> to memref<3x3x64xf32, strided<[192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%subview_24, %alloc_23, %expand_shape_11, %alloc_12, %30 : memref<3x3x64xf32, strided<[192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>, memref<64xf32>, memref<3x3x64xf32>, memref<64xf32>, memref<3x3x64xf32, strided<[192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) outs(%alloc_17 : memref<3x3x64xf32>) {
  ^bb0(%in: f32, %in_49: f32, %in_50: f32, %in_51: f32, %in_52: f32, %out: f32):
    %40 = arith.mulf %in_50, %in_51 : f32
    %41 = arith.mulf %in, %in_49 : f32
    %42 = arith.addf %41, %40 : f32
    %43 = arith.mulf %42, %in_52 : f32
    linalg.yield %43 : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%alloc_17 : memref<3x3x64xf32>) outs(%alloc_16 : memref<3x3xf32>) {
  ^bb0(%in: f32, %out: f32):
    %40 = math.absf %in : f32
    %41 = arith.maximumf %40, %out : f32
    linalg.yield %41 : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%alloc_16 : memref<3x3xf32>) outs(%alloc_16 : memref<3x3xf32>) {
  ^bb0(%in: f32, %out: f32):
    %40 = arith.mulf %in, %cst_0 : f32
    linalg.yield %40 : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%alloc_17, %alloc_16 : memref<3x3x64xf32>, memref<3x3xf32>) outs(%alloc_15 : memref<3x3x64xi32>) {
  ^bb0(%in: f32, %in_49: f32, %out: i32):
    %40 = arith.divf %cst_1, %in_49 : f32
    %41 = arith.mulf %in, %40 : f32
    %42 = arith.cmpf une, %41, %41 : f32
    %43 = arith.select %42, %cst_2, %41 : f32
    %44 = arith.cmpf oeq, %43, %cst_3 : f32
    %45 = arith.select %44, %cst_4, %43 : f32
    %46 = arith.cmpf oeq, %45, %cst_5 : f32
    %47 = arith.select %46, %cst_6, %45 : f32
    %48 = math.roundeven %47 : f32
    %49 = arith.cmpf ult, %48, %cst_7 : f32
    %50 = arith.select %49, %cst_7, %48 : f32
    %51 = arith.cmpf ugt, %50, %cst_8 : f32
    %52 = arith.select %51, %cst_8, %50 : f32
    %53 = arith.fptosi %52 : f32 to i8
    %54 = arith.extsi %53 : i8 to i32
    linalg.yield %54 : i32
  }
  %alloc_25 = memref.alloc(%37) : memref<3x3x?xf32>
  %alloc_26 = memref.alloc(%37) : memref<3x3x?xi64>
  %alloc_27 = memref.alloc(%37) : memref<3x64x?xi32>
  %subview_28 = memref.subview %31[%24#8, 0, 0] [%37, 3, 64] [1, 1, 1] : memref<7680x3x64xi8, #hal.descriptor_type<storage_buffer>> to memref<?x3x64xi8, strided<[192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  linalg.fill ins(%c0_i64 : i64) outs(%alloc_26 : memref<3x3x?xi64>)
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%subview_28 : memref<?x3x64xi8, strided<[192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) outs(%alloc_27 : memref<3x64x?xi32>) {
  ^bb0(%in: i8, %out: i32):
    %40 = arith.extsi %in : i8 to i32
    linalg.yield %40 : i32
  }
  %alloc_29 = memref.alloc(%37) : memref<3x3x?xi64>
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%alloc_26 : memref<3x3x?xi64>) outs(%alloc_29 : memref<3x3x?xi64>) {
  ^bb0(%in: i64, %out: i64):
    linalg.yield %in : i64
  }
  linalg.batch_matmul ins(%alloc_21, %alloc_27 : memref<3x3x64xi32>, memref<3x64x?xi32>) outs(%alloc_29 : memref<3x3x?xi64>)
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%alloc_29, %alloc_20 : memref<3x3x?xi64>, memref<3x3xf32>) outs(%alloc_25 : memref<3x3x?xf32>) {
  ^bb0(%in: i64, %in_49: f32, %out: f32):
    %40 = arith.trunci %in : i64 to i32
    %41 = arith.sitofp %40 : i32 to f32
    %42 = arith.mulf %41, %in_49 : f32
    %43 = arith.mulf %42, %cst : f32
    linalg.yield %43 : f32
  }
  %collapse_shape = memref.collapse_shape %alloc_25 [[0, 1], [2]] : memref<3x3x?xf32> into memref<9x?xf32>
  %alloc_30 = memref.alloc(%38) : memref<9x?xi8>
  %alloc_31 = memref.alloc() : memref<9xf32>
  %alloc_32 = memref.alloc() : memref<9xf32>
  linalg.fill ins(%cst_5 : f32) outs(%alloc_32 : memref<9xf32>)
  %alloc_33 = memref.alloc() : memref<9xf32>
  linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%alloc_32 : memref<9xf32>) outs(%alloc_33 : memref<9xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%subview_13, %collapse_shape : memref<i64, strided<[]>, #hal.descriptor_type<storage_buffer>>, memref<9x?xf32>) outs(%alloc_33 : memref<9xf32>) {
  ^bb0(%in: i64, %in_49: f32, %out: f32):
    %40 = linalg.index 1 : index
    %41 = arith.index_cast %40 : index to i64
    %42 = arith.cmpi sle, %41, %in : i64
    %43 = arith.select %42, %in_49, %cst_5 : f32
    %44 = arith.maximumf %43, %out : f32
    linalg.yield %44 : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%subview_13, %collapse_shape, %alloc_33 : memref<i64, strided<[]>, #hal.descriptor_type<storage_buffer>>, memref<9x?xf32>, memref<9xf32>) outs(%alloc_30 : memref<9x?xi8>) {
  ^bb0(%in: i64, %in_49: f32, %in_50: f32, %out: i8):
    %40 = linalg.index 1 : index
    %41 = arith.subf %in_49, %in_50 : f32
    %42 = math.exp %41 : f32
    %43 = arith.index_cast %40 : index to i64
    %44 = arith.cmpi sle, %43, %in : i64
    %45 = arith.select %44, %42, %cst_2 : f32
    %46 = arith.mulf %45, %cst_8 : f32
    %47 = arith.cmpf une, %46, %46 : f32
    %48 = arith.select %47, %cst_2, %46 : f32
    %49 = arith.cmpf oeq, %48, %cst_3 : f32
    %50 = arith.select %49, %cst_4, %48 : f32
    %51 = arith.cmpf oeq, %50, %cst_5 : f32
    %52 = arith.select %51, %cst_6, %50 : f32
    %53 = math.roundeven %52 : f32
    %54 = arith.cmpf ult, %53, %cst_7 : f32
    %55 = arith.select %54, %cst_7, %53 : f32
    %56 = arith.cmpf ugt, %55, %cst_8 : f32
    %57 = arith.select %56, %cst_8, %55 : f32
    %58 = arith.fptosi %57 : f32 to i8
    linalg.yield %58 : i8
  }
  %expand_shape_34 = memref.expand_shape %alloc_30 [[0, 1], [2]] output_shape [3, 3, %37] : memref<9x?xi8> into memref<3x3x?xi8>
  linalg.fill ins(%cst_2 : f32) outs(%alloc_31 : memref<9xf32>)
  %alloc_35 = memref.alloc() : memref<9xf32>
  linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%alloc_31 : memref<9xf32>) outs(%alloc_35 : memref<9xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%alloc_30 : memref<9x?xi8>) outs(%alloc_35 : memref<9xf32>) {
  ^bb0(%in: i8, %out: f32):
    %40 = arith.sitofp %in : i8 to f32
    %41 = arith.addf %40, %out : f32
    linalg.yield %41 : f32
  }
  %expand_shape_36 = memref.expand_shape %alloc_35 [[0, 1]] output_shape [3, 3] : memref<9xf32> into memref<3x3xf32>
  %alloc_37 = memref.alloc() : memref<3x3x4x16xf32>
  %alloc_38 = memref.alloc() : memref<3x3x4x16xi32>
  %alloc_39 = memref.alloc(%39) : memref<3x4x?x16xi32>
  %subview_40 = memref.subview %32[0, 0, 0, 0] [3, 4, %39, 16] [1, 1, 1, 1] : memref<3x4x272x16xi8, strided<[17408, 4352, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> to memref<3x4x?x16xi8, strided<[17408, 4352, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %alloc_41 = memref.alloc(%38) : memref<3x3x?xi32>
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%subview_40 : memref<3x4x?x16xi8, strided<[17408, 4352, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) outs(%alloc_39 : memref<3x4x?x16xi32>) {
  ^bb0(%in: i8, %out: i32):
    %40 = arith.extsi %in : i8 to i32
    linalg.yield %40 : i32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expand_shape_34 : memref<3x3x?xi8>) outs(%alloc_41 : memref<3x3x?xi32>) {
  ^bb0(%in: i8, %out: i32):
    %40 = arith.extsi %in : i8 to i32
    linalg.yield %40 : i32
  }
  linalg.fill ins(%c0_i32 : i32) outs(%alloc_38 : memref<3x3x4x16xi32>)
  %alloc_42 = memref.alloc() : memref<3x3x4x16xi32>
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%alloc_38 : memref<3x3x4x16xi32>) outs(%alloc_42 : memref<3x3x4x16xi32>) {
  ^bb0(%in: i32, %out: i32):
    linalg.yield %in : i32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%alloc_41, %alloc_39 : memref<3x3x?xi32>, memref<3x4x?x16xi32>) outs(%alloc_42 : memref<3x3x4x16xi32>) {
  ^bb0(%in: i32, %in_49: i32, %out: i32):
    %40 = arith.muli %in, %in_49 : i32
    %41 = arith.addi %40, %out : i32
    linalg.yield %41 : i32
  }
  %alloc_43 = memref.alloc() : memref<3x3x4x16xf32>
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%alloc_42, %expand_shape_36 : memref<3x3x4x16xi32>, memref<3x3xf32>) outs(%alloc_43 : memref<3x3x4x16xf32>) {
  ^bb0(%in: i32, %in_49: f32, %out: f32):
    %40 = arith.divf %cst_1, %in_49 : f32
    %41 = arith.mulf %40, %cst_8 : f32
    %42 = arith.sitofp %in : i32 to f32
    %43 = arith.mulf %42, %41 : f32
    %44 = arith.mulf %43, %22 : f32
    linalg.yield %44 : f32
  }
  linalg.batch_matmul ins(%alloc_15, %alloc_27 : memref<3x3x64xi32>, memref<3x64x?xi32>) outs(%alloc_26 : memref<3x3x?xi64>)
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%alloc_26, %alloc_16 : memref<3x3x?xi64>, memref<3x3xf32>) outs(%alloc_25 : memref<3x3x?xf32>) {
  ^bb0(%in: i64, %in_49: f32, %out: f32):
    %40 = arith.trunci %in : i64 to i32
    %41 = arith.sitofp %40 : i32 to f32
    %42 = arith.mulf %41, %in_49 : f32
    %43 = arith.mulf %42, %cst : f32
    linalg.yield %43 : f32
  }
  %collapse_shape_44 = memref.collapse_shape %alloc_25 [[0, 1], [2]] : memref<3x3x?xf32> into memref<9x?xf32>
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%subview_22, %collapse_shape_44 : memref<i64, strided<[], offset: 1>, #hal.descriptor_type<storage_buffer>>, memref<9x?xf32>) outs(%alloc_32 : memref<9xf32>) {
  ^bb0(%in: i64, %in_49: f32, %out: f32):
    %40 = linalg.index 1 : index
    %41 = arith.index_cast %40 : index to i64
    %42 = arith.cmpi sle, %41, %in : i64
    %43 = arith.select %42, %in_49, %cst_5 : f32
    %44 = arith.maximumf %43, %out : f32
    linalg.yield %44 : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%subview_22, %collapse_shape_44, %alloc_32 : memref<i64, strided<[], offset: 1>, #hal.descriptor_type<storage_buffer>>, memref<9x?xf32>, memref<9xf32>) outs(%alloc_30 : memref<9x?xi8>) {
  ^bb0(%in: i64, %in_49: f32, %in_50: f32, %out: i8):
    %40 = linalg.index 1 : index
    %41 = arith.subf %in_49, %in_50 : f32
    %42 = math.exp %41 : f32
    %43 = arith.index_cast %40 : index to i64
    %44 = arith.cmpi sle, %43, %in : i64
    %45 = arith.select %44, %42, %cst_2 : f32
    %46 = arith.mulf %45, %cst_8 : f32
    %47 = arith.cmpf une, %46, %46 : f32
    %48 = arith.select %47, %cst_2, %46 : f32
    %49 = arith.cmpf oeq, %48, %cst_3 : f32
    %50 = arith.select %49, %cst_4, %48 : f32
    %51 = arith.cmpf oeq, %50, %cst_5 : f32
    %52 = arith.select %51, %cst_6, %50 : f32
    %53 = math.roundeven %52 : f32
    %54 = arith.cmpf ult, %53, %cst_7 : f32
    %55 = arith.select %54, %cst_7, %53 : f32
    %56 = arith.cmpf ugt, %55, %cst_8 : f32
    %57 = arith.select %56, %cst_8, %55 : f32
    %58 = arith.fptosi %57 : f32 to i8
    linalg.yield %58 : i8
  }
  %expand_shape_45 = memref.expand_shape %alloc_30 [[0, 1], [2]] output_shape [3, 3, %37] : memref<9x?xi8> into memref<3x3x?xi8>
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%alloc_30 : memref<9x?xi8>) outs(%alloc_31 : memref<9xf32>) {
  ^bb0(%in: i8, %out: f32):
    %40 = arith.sitofp %in : i8 to f32
    %41 = arith.addf %40, %out : f32
    linalg.yield %41 : f32
  }
  %expand_shape_46 = memref.expand_shape %alloc_31 [[0, 1]] output_shape [3, 3] : memref<9xf32> into memref<3x3xf32>
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expand_shape_45 : memref<3x3x?xi8>) outs(%alloc_41 : memref<3x3x?xi32>) {
  ^bb0(%in: i8, %out: i32):
    %40 = arith.extsi %in : i8 to i32
    linalg.yield %40 : i32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%alloc_41, %alloc_39 : memref<3x3x?xi32>, memref<3x4x?x16xi32>) outs(%alloc_38 : memref<3x3x4x16xi32>) {
  ^bb0(%in: i32, %in_49: i32, %out: i32):
    %40 = arith.muli %in, %in_49 : i32
    %41 = arith.addi %40, %out : i32
    linalg.yield %41 : i32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%alloc_38, %expand_shape_46 : memref<3x3x4x16xi32>, memref<3x3xf32>) outs(%alloc_37 : memref<3x3x4x16xf32>) {
  ^bb0(%in: i32, %in_49: f32, %out: f32):
    %40 = arith.divf %cst_1, %in_49 : f32
    %41 = arith.mulf %40, %cst_8 : f32
    %42 = arith.sitofp %in : i32 to f32
    %43 = arith.mulf %42, %41 : f32
    %44 = arith.mulf %43, %22 : f32
    linalg.yield %44 : f32
  }
  %subview_47 = memref.subview %33[0, 0, 0, 0, 0] [1, 3, 3, 4, 16] [1, 1, 1, 1, 1] : memref<2x3x3x4x16xf32, strided<[576, 192, 64, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> to memref<3x3x4x16xf32, strided<[192, 64, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%alloc_43 : memref<3x3x4x16xf32>) outs(%subview_47 : memref<3x3x4x16xf32, strided<[192, 64, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  }
  %subview_48 = memref.subview %33[1, 0, 0, 0, 0] [1, 3, 3, 4, 16] [1, 1, 1, 1, 1] : memref<2x3x3x4x16xf32, strided<[576, 192, 64, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> to memref<3x3x4x16xf32, strided<[192, 64, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%alloc_37 : memref<3x3x4x16xf32>) outs(%subview_48 : memref<3x3x4x16xf32, strided<[192, 64, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  }
  return
}

