// Two decode rows of different sequences in one dispatch (decode2:
// SmolLM2-135M-W8A8, hf_generic --slots 2 with both slots' V in one buffer, an
// early layout; D = 16, 4 GEMV ports; the dispatch as sa-to-sahl gets it).
// Bufferization reuses one local buffer for both rows' V conversion, and row
// 1's conversion comes after its scores. Each row's p.V must take the last
// writer of the buffer before it (docs/multirow_gemv_design.md §5.3); before,
// row 1's kernel took row 0's V load and conversion (a dominance error).
// RUN: iree-opt --iree-sa-to-sahl="d=16 gemv-ports=4" %s | FileCheck %s
// RUN: iree-opt --iree-sa-to-sahl="d=16 gemv-ports=4" --iree-sahl-schedule \
// RUN:   --iree-sahl-expand-kernels="d=16 gemv-ports=4" %s | FileCheck %s --check-prefix=EXP

// CHECK-LABEL: func.func @decode2$async_dispatch_16
// CHECK:       sahl.kernel "attn_layer"
// CHECK:       sahl.kernel "attn_layer"
// CHECK-NOT:   sahl.kernel "attn_layer"

// EXP-LABEL:   func.func @decode2$async_dispatch_16
// EXP-NOT:     sa.unexpanded
// EXP:         sahl.gemv
// EXP-NOT:     sa.unexpanded

func.func @decode2$async_dispatch_16_matmul_like_3x3x4x16xD_i32() {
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
  %0 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
  %1 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
  %2 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
  %3 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
  %4 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
  %5 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
  %6 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
  %7 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
  %8 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(8) : i32
  %9 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(9) : i32
  %10 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(10) : i32
  %11 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(11) : i32
  %12 = arith.index_castui %0 : i32 to index
  %13 = arith.index_castui %0 : i32 to index
  %14 = arith.index_castui %1 : i32 to index
  %15 = arith.index_castui %2 : i32 to index
  %16 = arith.index_castui %3 : i32 to index
  %17 = arith.index_castui %4 : i32 to index
  %18 = arith.extui %5 : i32 to i64
  %19 = arith.extui %6 : i32 to i64
  %20 = arith.shli %19, %c32_i64 : i64
  %21 = arith.ori %18, %20 : i64
  %22 = arith.index_castui %21 : i64 to index
  %23 = arith.index_castui %7 : i32 to index
  %24 = arith.index_castui %8 : i32 to index
  %25 = arith.bitcast %9 : i32 to f32
  %26 = arith.index_castui %10 : i32 to index
  %27 = arith.index_castui %11 : i32 to index
  %28:11 = util.assume.int 
      %12[<umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>], 
      %13[<umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>], 
      %14[<umin = 1376000, umax = 1376000, udiv = 1376000>, <umin = 1372928, umax = 1372928, udiv = 1372928>, <umin = 1369856, umax = 1369856, udiv = 1369856>, <umin = 1366784, umax = 1366784, udiv = 1366784>, <umin = 1363712, umax = 1363712, udiv = 1363712>, <umin = 1360640, umax = 1360640, udiv = 1360640>, <umin = 1357568, umax = 1357568, udiv = 1357568>, <umin = 1354496, umax = 1354496, udiv = 1354496>, <umin = 1351424, umax = 1351424, udiv = 1351424>, <umin = 1348352, umax = 1348352, udiv = 1348352>, <umin = 1345280, umax = 1345280, udiv = 1345280>, <umin = 1342208, umax = 1342208, udiv = 1342208>, <umin = 1339136, umax = 1339136, udiv = 1339136>, <umin = 1336064, umax = 1336064, udiv = 1336064>, <umin = 1332992, umax = 1332992, udiv = 1332992>, <umin = 1329920, umax = 1329920, udiv = 1329920>, <umin = 1326848, umax = 1326848, udiv = 1326848>, <umin = 1323776, umax = 1323776, udiv = 1323776>, <umin = 1320704, umax = 1320704, udiv = 1320704>, <umin = 1317632, umax = 1317632, udiv = 1317632>, <umin = 1314560, umax = 1314560, udiv = 1314560>, <umin = 1311488, umax = 1311488, udiv = 1311488>, <umin = 1308416, umax = 1308416, udiv = 1308416>, <umin = 1305344, umax = 1305344, udiv = 1305344>, <umin = 1302272, umax = 1302272, udiv = 1302272>, <umin = 1299200, umax = 1299200, udiv = 1299200>, <umin = 1296128, umax = 1296128, udiv = 1296128>, <umin = 1293056, umax = 1293056, udiv = 1293056>, <umin = 1289984, umax = 1289984, udiv = 1289984>, <umin = 1286912, umax = 1286912, udiv = 1286912>], 
      %15[<umin = 2949120, umax = 2949120, udiv = 2949120>, <umin = 3053568, umax = 3053568, udiv = 3053568>, <umin = 3158016, umax = 3158016, udiv = 3158016>, <umin = 3262464, umax = 3262464, udiv = 3262464>, <umin = 3366912, umax = 3366912, udiv = 3366912>, <umin = 3471360, umax = 3471360, udiv = 3471360>, <umin = 3575808, umax = 3575808, udiv = 3575808>, <umin = 3680256, umax = 3680256, udiv = 3680256>, <umin = 3784704, umax = 3784704, udiv = 3784704>, <umin = 3889152, umax = 3889152, udiv = 3889152>, <umin = 3993600, umax = 3993600, udiv = 3993600>, <umin = 4098048, umax = 4098048, udiv = 4098048>, <umin = 4202496, umax = 4202496, udiv = 4202496>, <umin = 4306944, umax = 4306944, udiv = 4306944>, <umin = 4411392, umax = 4411392, udiv = 4411392>, <umin = 4515840, umax = 4515840, udiv = 4515840>, <umin = 4620288, umax = 4620288, udiv = 4620288>, <umin = 4724736, umax = 4724736, udiv = 4724736>, <umin = 4829184, umax = 4829184, udiv = 4829184>, <umin = 4933632, umax = 4933632, udiv = 4933632>, <umin = 5038080, umax = 5038080, udiv = 5038080>, <umin = 5142528, umax = 5142528, udiv = 5142528>, <umin = 5246976, umax = 5246976, udiv = 5246976>, <umin = 5351424, umax = 5351424, udiv = 5351424>, <umin = 5455872, umax = 5455872, udiv = 5455872>, <umin = 5560320, umax = 5560320, udiv = 5560320>, <umin = 5664768, umax = 5664768, udiv = 5664768>, <umin = 5769216, umax = 5769216, udiv = 5769216>, <umin = 5873664, umax = 5873664, udiv = 5873664>, <umin = 5978112, umax = 5978112, udiv = 5978112>], 
      %16[<umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 14016, umax = 14016, udiv = 14016>, <umin = 9216, umax = 9216, udiv = 9216>], 
      %17[<umin = 0, umax = 15360>, <umin = 0, umax = 15104>, <umin = 0, umax = 14848>, <umin = 0, umax = 14592>, <umin = 0, umax = 14336>, <umin = 0, umax = 14080>, <umin = 0, umax = 13824>, <umin = 0, umax = 13568>, <umin = 0, umax = 13312>, <umin = 0, umax = 13056>, <umin = 0, umax = 12800>, <umin = 0, umax = 12544>, <umin = 0, umax = 12288>, <umin = 0, umax = 12032>, <umin = 0, umax = 11776>, <umin = 0, umax = 11520>, <umin = 0, umax = 11264>, <umin = 0, umax = 11008>, <umin = 0, umax = 10752>, <umin = 0, umax = 10496>, <umin = 0, umax = 10240>, <umin = 0, umax = 9984>, <umin = 0, umax = 9728>, <umin = 0, umax = 9472>, <umin = 0, umax = 9216>, <umin = 0, umax = 8960>, <umin = 0, umax = 8704>, <umin = 0, umax = 8448>, <umin = 0, umax = 8192>, <umin = 0, umax = 7936>], 
      %22<umin = 0, umax = 9007199254740991>, 
      %23<umin = 0, umax = 272>, 
      %24[<umin = 0, umax = 7680>, <umin = 0, umax = 7424>, <umin = 0, umax = 7168>, <umin = 0, umax = 6912>, <umin = 0, umax = 6656>, <umin = 0, umax = 6400>, <umin = 0, umax = 6144>, <umin = 0, umax = 5888>, <umin = 0, umax = 5632>, <umin = 0, umax = 5376>, <umin = 0, umax = 5120>, <umin = 0, umax = 4864>, <umin = 0, umax = 4608>, <umin = 0, umax = 4352>, <umin = 0, umax = 4096>, <umin = 0, umax = 3840>, <umin = 0, umax = 3584>, <umin = 0, umax = 3328>, <umin = 0, umax = 3072>, <umin = 0, umax = 2816>, <umin = 0, umax = 2560>, <umin = 0, umax = 2304>, <umin = 0, umax = 2048>, <umin = 0, umax = 1792>, <umin = 0, umax = 1536>, <umin = 0, umax = 1280>, <umin = 0, umax = 1024>, <umin = 0, umax = 768>, <umin = 0, umax = 512>, <umin = 0, umax = 256>], 
      %26[<umin = 0, umax = 0>, <umin = 256, umax = 256, udiv = 256>, <umin = 512, umax = 512, udiv = 512>, <umin = 768, umax = 768, udiv = 768>, <umin = 1024, umax = 1024, udiv = 1024>, <umin = 1280, umax = 1280, udiv = 1280>, <umin = 1536, umax = 1536, udiv = 1536>, <umin = 1792, umax = 1792, udiv = 1792>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 2304, umax = 2304, udiv = 2304>, <umin = 2560, umax = 2560, udiv = 2560>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 3072, umax = 3072, udiv = 3072>, <umin = 3328, umax = 3328, udiv = 3328>, <umin = 3584, umax = 3584, udiv = 3584>, <umin = 3840, umax = 3840, udiv = 3840>, <umin = 4096, umax = 4096, udiv = 4096>, <umin = 4352, umax = 4352, udiv = 4352>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4864, umax = 4864, udiv = 4864>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5376, umax = 5376, udiv = 5376>, <umin = 5632, umax = 5632, udiv = 5632>, <umin = 5888, umax = 5888, udiv = 5888>, <umin = 6144, umax = 6144, udiv = 6144>, <umin = 6400, umax = 6400, udiv = 6400>, <umin = 6656, umax = 6656, udiv = 6656>, <umin = 6912, umax = 6912, udiv = 6912>, <umin = 7168, umax = 7168, udiv = 7168>, <umin = 7424, umax = 7424, udiv = 7424>], 
      %27[<umin = 7680, umax = 7680, udiv = 7680>, <umin = 7936, umax = 7936, udiv = 7936>, <umin = 8192, umax = 8192, udiv = 8192>, <umin = 8448, umax = 8448, udiv = 8448>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8960, umax = 8960, udiv = 8960>, <umin = 9216, umax = 9216, udiv = 9216>, <umin = 9472, umax = 9472, udiv = 9472>, <umin = 9728, umax = 9728, udiv = 9728>, <umin = 9984, umax = 9984, udiv = 9984>, <umin = 10240, umax = 10240, udiv = 10240>, <umin = 10496, umax = 10496, udiv = 10496>, <umin = 10752, umax = 10752, udiv = 10752>, <umin = 11008, umax = 11008, udiv = 11008>, <umin = 11264, umax = 11264, udiv = 11264>, <umin = 11520, umax = 11520, udiv = 11520>, <umin = 11776, umax = 11776, udiv = 11776>, <umin = 12032, umax = 12032, udiv = 12032>, <umin = 12288, umax = 12288, udiv = 12288>, <umin = 12544, umax = 12544, udiv = 12544>, <umin = 12800, umax = 12800, udiv = 12800>, <umin = 13056, umax = 13056, udiv = 13056>, <umin = 13312, umax = 13312, udiv = 13312>, <umin = 13568, umax = 13568, udiv = 13568>, <umin = 13824, umax = 13824, udiv = 13824>, <umin = 14080, umax = 14080, udiv = 14080>, <umin = 14336, umax = 14336, udiv = 14336>, <umin = 14592, umax = 14592, udiv = 14592>, <umin = 14848, umax = 14848, udiv = 14848>, <umin = 15104, umax = 15104, udiv = 15104>]
    : index, index, index, index, index, index, index, index, index, index, index
  %29 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%28#0) flags("ReadOnly|Indirect") : memref<1x2x1x9x1x32x2x1xf32, strided<[1152, 576, 576, 64, 64, 2, 1, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %30 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : memref<2xi64, #hal.descriptor_type<storage_buffer>>
  %31 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c1024768) flags(ReadOnly) : memref<256x64xf32, strided<[64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %32 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c959232) flags(ReadOnly) : memref<256x64xf32, strided<[64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %33 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%28#1) flags("ReadOnly|Indirect") : memref<1x2x3x3x64xf32, strided<[1152, 576, 192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %34 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%28#2) flags(ReadOnly) : memref<3x3x64xf32, strided<[192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %35 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags(ReadOnly) : memref<15360x3x64xi8, #hal.descriptor_type<storage_buffer>>
  %36 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%28#3) flags(ReadOnly) : memref<6528x16xi8, strided<[16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %37 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%28#4) flags(Indirect) : memref<2x3x3x4x16xf32, strided<[576, 192, 64, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %38 = iree_tensor_ext.dispatch.workload.ordinal %28#5, 0 : index
  %39 = iree_tensor_ext.dispatch.workload.ordinal %28#6, 1 : index
  %40 = iree_tensor_ext.dispatch.workload.ordinal %28#7, 2 : index
  %41 = iree_tensor_ext.dispatch.workload.ordinal %28#8, 3 : index
  %42 = util.assume.int %38<umin = 0, umax = 256> : index
  %43 = util.assume.int %39<umin = 0, umax = 256> : index
  %44 = util.assume.int %40<umin = 0, umax = 256> : index
  %45 = util.assume.int %41<umin = 0, umax = 256> : index
  %subview = memref.subview %29[0, 0, 0, 0, 0, 0, 0, 0] [1, 1, 1, 9, 1, 32, 2, 1] [1, 1, 1, 1, 1, 1, 1, 1] : memref<1x2x1x9x1x32x2x1xf32, strided<[1152, 576, 576, 64, 64, 2, 1, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> to memref<1x9x1x32x2x1xf32, strided<[1152, 64, 64, 2, 1, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %alloc = memref.alloc() : memref<576xf32>
  linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%alloc : memref<576xf32>) {
  ^bb0(%out: f32):
    %46 = linalg.index 0 : index
    %47 = arith.remsi %46, %c2 : index
    %48 = arith.divsi %46, %c2 : index
    %49 = arith.remsi %48, %c32 : index
    %50 = arith.divsi %48, %c32 : index
    %51 = arith.remsi %50, %c9 : index
    %52 = arith.subi %c1, %47 : index
    %53 = memref.load %subview[%c0, %51, %c0, %49, %52, %c0] : memref<1x9x1x32x2x1xf32, strided<[1152, 64, 64, 2, 1, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
    %54 = arith.negf %53 : f32
    %55 = arith.cmpi eq, %52, %c1 : index
    %56 = arith.select %55, %54, %53 : f32
    linalg.yield %56 : f32
  }
  %expand_shape = memref.expand_shape %alloc [[0, 1, 2]] output_shape [3, 3, 64] : memref<576xf32> into memref<3x3x64xf32>
  %subview_9 = memref.subview %29[0, 1, 0, 0, 0, 0, 0, 0] [1, 1, 1, 9, 1, 32, 2, 1] [1, 1, 1, 1, 1, 1, 1, 1] : memref<1x2x1x9x1x32x2x1xf32, strided<[1152, 576, 576, 64, 64, 2, 1, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> to memref<1x9x1x32x2x1xf32, strided<[1152, 64, 64, 2, 1, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %alloc_10 = memref.alloc() : memref<576xf32>
  linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%alloc_10 : memref<576xf32>) {
  ^bb0(%out: f32):
    %46 = linalg.index 0 : index
    %47 = arith.remsi %46, %c2 : index
    %48 = arith.divsi %46, %c2 : index
    %49 = arith.remsi %48, %c32 : index
    %50 = arith.divsi %48, %c32 : index
    %51 = arith.remsi %50, %c9 : index
    %52 = arith.subi %c1, %47 : index
    %53 = memref.load %subview_9[%c0, %51, %c0, %49, %52, %c0] : memref<1x9x1x32x2x1xf32, strided<[1152, 64, 64, 2, 1, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
    %54 = arith.negf %53 : f32
    %55 = arith.cmpi eq, %52, %c1 : index
    %56 = arith.select %55, %54, %53 : f32
    linalg.yield %56 : f32
  }
  %expand_shape_11 = memref.expand_shape %alloc_10 [[0, 1, 2]] output_shape [3, 3, 64] : memref<576xf32> into memref<3x3x64xf32>
  %alloc_12 = memref.alloc() : memref<64xf32>
  %subview_13 = memref.subview %30[0] [1] [1] : memref<2xi64, #hal.descriptor_type<storage_buffer>> to memref<i64, strided<[]>, #hal.descriptor_type<storage_buffer>>
  %alloc_14 = memref.alloc() : memref<64xf32>
  linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%subview_13 : memref<i64, strided<[]>, #hal.descriptor_type<storage_buffer>>) outs(%alloc_14 : memref<64xf32>) {
  ^bb0(%in: i64, %out: f32):
    %46 = arith.index_cast %in : i64 to index
    %47 = linalg.index 0 : index
    %48 = memref.load %31[%46, %47] : memref<256x64xf32, strided<[64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
    linalg.yield %48 : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%subview_13 : memref<i64, strided<[]>, #hal.descriptor_type<storage_buffer>>) outs(%alloc_12 : memref<64xf32>) {
  ^bb0(%in: i64, %out: f32):
    %46 = arith.index_cast %in : i64 to index
    %47 = linalg.index 0 : index
    %48 = memref.load %32[%46, %47] : memref<256x64xf32, strided<[64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
    linalg.yield %48 : f32
  }
  %alloc_15 = memref.alloc() : memref<3x3x64xi32>
  %alloc_16 = memref.alloc() : memref<3x3xf32>
  %alloc_17 = memref.alloc() : memref<3x3xf32>
  linalg.fill ins(%cst_5 : f32) outs(%alloc_17 : memref<3x3xf32>)
  %alloc_18 = memref.alloc() : memref<3x3x64xf32>
  %subview_19 = memref.subview %33[0, 0, 0, 0, 0] [1, 1, 3, 3, 64] [1, 1, 1, 1, 1] : memref<1x2x3x3x64xf32, strided<[1152, 576, 192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> to memref<3x3x64xf32, strided<[192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%subview_19, %alloc_14, %expand_shape, %alloc_12, %34 : memref<3x3x64xf32, strided<[192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>, memref<64xf32>, memref<3x3x64xf32>, memref<64xf32>, memref<3x3x64xf32, strided<[192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) outs(%alloc_18 : memref<3x3x64xf32>) {
  ^bb0(%in: f32, %in_55: f32, %in_56: f32, %in_57: f32, %in_58: f32, %out: f32):
    %46 = arith.mulf %in_56, %in_57 : f32
    %47 = arith.mulf %in, %in_55 : f32
    %48 = arith.addf %47, %46 : f32
    %49 = arith.mulf %48, %in_58 : f32
    linalg.yield %49 : f32
  }
  %alloc_20 = memref.alloc() : memref<3x3xf32>
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%alloc_17 : memref<3x3xf32>) outs(%alloc_20 : memref<3x3xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%alloc_18 : memref<3x3x64xf32>) outs(%alloc_20 : memref<3x3xf32>) {
  ^bb0(%in: f32, %out: f32):
    %46 = math.absf %in : f32
    %47 = arith.maximumf %46, %out : f32
    linalg.yield %47 : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%alloc_20 : memref<3x3xf32>) outs(%alloc_16 : memref<3x3xf32>) {
  ^bb0(%in: f32, %out: f32):
    %46 = arith.mulf %in, %cst_0 : f32
    linalg.yield %46 : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%alloc_18, %alloc_16 : memref<3x3x64xf32>, memref<3x3xf32>) outs(%alloc_15 : memref<3x3x64xi32>) {
  ^bb0(%in: f32, %in_55: f32, %out: i32):
    %46 = arith.divf %cst_1, %in_55 : f32
    %47 = arith.mulf %in, %46 : f32
    %48 = arith.cmpf une, %47, %47 : f32
    %49 = arith.select %48, %cst_2, %47 : f32
    %50 = arith.cmpf oeq, %49, %cst_3 : f32
    %51 = arith.select %50, %cst_4, %49 : f32
    %52 = arith.cmpf oeq, %51, %cst_5 : f32
    %53 = arith.select %52, %cst_6, %51 : f32
    %54 = math.roundeven %53 : f32
    %55 = arith.cmpf ult, %54, %cst_7 : f32
    %56 = arith.select %55, %cst_7, %54 : f32
    %57 = arith.cmpf ugt, %56, %cst_8 : f32
    %58 = arith.select %57, %cst_8, %56 : f32
    %59 = arith.fptosi %58 : f32 to i8
    %60 = arith.extsi %59 : i8 to i32
    linalg.yield %60 : i32
  }
  %alloc_21 = memref.alloc(%42) : memref<3x3x?xf32>
  %alloc_22 = memref.alloc(%42) : memref<3x3x?xi64>
  %alloc_23 = memref.alloc(%42) : memref<3x64x?xi32>
  %subview_24 = memref.subview %35[%28#9, 0, 0] [%42, 3, 64] [1, 1, 1] : memref<15360x3x64xi8, #hal.descriptor_type<storage_buffer>> to memref<?x3x64xi8, strided<[192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  linalg.fill ins(%c0_i64 : i64) outs(%alloc_22 : memref<3x3x?xi64>)
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%subview_24 : memref<?x3x64xi8, strided<[192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) outs(%alloc_23 : memref<3x64x?xi32>) {
  ^bb0(%in: i8, %out: i32):
    %46 = arith.extsi %in : i8 to i32
    linalg.yield %46 : i32
  }
  linalg.batch_matmul ins(%alloc_15, %alloc_23 : memref<3x3x64xi32>, memref<3x64x?xi32>) outs(%alloc_22 : memref<3x3x?xi64>)
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%alloc_22, %alloc_16 : memref<3x3x?xi64>, memref<3x3xf32>) outs(%alloc_21 : memref<3x3x?xf32>) {
  ^bb0(%in: i64, %in_55: f32, %out: f32):
    %46 = arith.trunci %in : i64 to i32
    %47 = arith.sitofp %46 : i32 to f32
    %48 = arith.mulf %47, %in_55 : f32
    %49 = arith.mulf %48, %cst : f32
    linalg.yield %49 : f32
  }
  %collapse_shape = memref.collapse_shape %alloc_21 [[0, 1], [2]] : memref<3x3x?xf32> into memref<9x?xf32>
  %alloc_25 = memref.alloc(%43) : memref<9x?xi8>
  %alloc_26 = memref.alloc() : memref<9xf32>
  %alloc_27 = memref.alloc() : memref<9xf32>
  linalg.fill ins(%cst_5 : f32) outs(%alloc_27 : memref<9xf32>)
  %alloc_28 = memref.alloc() : memref<9xf32>
  linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%alloc_27 : memref<9xf32>) outs(%alloc_28 : memref<9xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%subview_13, %collapse_shape : memref<i64, strided<[]>, #hal.descriptor_type<storage_buffer>>, memref<9x?xf32>) outs(%alloc_28 : memref<9xf32>) {
  ^bb0(%in: i64, %in_55: f32, %out: f32):
    %46 = linalg.index 1 : index
    %47 = arith.index_cast %46 : index to i64
    %48 = arith.cmpi sle, %47, %in : i64
    %49 = arith.select %48, %in_55, %cst_5 : f32
    %50 = arith.maximumf %49, %out : f32
    linalg.yield %50 : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%subview_13, %collapse_shape, %alloc_28 : memref<i64, strided<[]>, #hal.descriptor_type<storage_buffer>>, memref<9x?xf32>, memref<9xf32>) outs(%alloc_25 : memref<9x?xi8>) {
  ^bb0(%in: i64, %in_55: f32, %in_56: f32, %out: i8):
    %46 = linalg.index 1 : index
    %47 = arith.subf %in_55, %in_56 : f32
    %48 = math.exp %47 : f32
    %49 = arith.index_cast %46 : index to i64
    %50 = arith.cmpi sle, %49, %in : i64
    %51 = arith.select %50, %48, %cst_2 : f32
    %52 = arith.mulf %51, %cst_8 : f32
    %53 = arith.cmpf une, %52, %52 : f32
    %54 = arith.select %53, %cst_2, %52 : f32
    %55 = arith.cmpf oeq, %54, %cst_3 : f32
    %56 = arith.select %55, %cst_4, %54 : f32
    %57 = arith.cmpf oeq, %56, %cst_5 : f32
    %58 = arith.select %57, %cst_6, %56 : f32
    %59 = math.roundeven %58 : f32
    %60 = arith.cmpf ult, %59, %cst_7 : f32
    %61 = arith.select %60, %cst_7, %59 : f32
    %62 = arith.cmpf ugt, %61, %cst_8 : f32
    %63 = arith.select %62, %cst_8, %61 : f32
    %64 = arith.fptosi %63 : f32 to i8
    linalg.yield %64 : i8
  }
  %expand_shape_29 = memref.expand_shape %alloc_25 [[0, 1], [2]] output_shape [3, 3, %42] : memref<9x?xi8> into memref<3x3x?xi8>
  linalg.fill ins(%cst_2 : f32) outs(%alloc_26 : memref<9xf32>)
  %alloc_30 = memref.alloc() : memref<9xf32>
  linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%alloc_26 : memref<9xf32>) outs(%alloc_30 : memref<9xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%alloc_25 : memref<9x?xi8>) outs(%alloc_30 : memref<9xf32>) {
  ^bb0(%in: i8, %out: f32):
    %46 = arith.sitofp %in : i8 to f32
    %47 = arith.addf %46, %out : f32
    linalg.yield %47 : f32
  }
  %expand_shape_31 = memref.expand_shape %alloc_30 [[0, 1]] output_shape [3, 3] : memref<9xf32> into memref<3x3xf32>
  %expand_shape_32 = memref.expand_shape %36 [[0, 1], [2]] output_shape [24, 272, 16] : memref<6528x16xi8, strided<[16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> into memref<24x272x16xi8, strided<[4352, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %subview_33 = memref.subview %expand_shape_32[0, 0, 0] [12, %44, 16] [1, 1, 1] : memref<24x272x16xi8, strided<[4352, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> to memref<12x?x16xi8, strided<[4352, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %expand_shape_34 = memref.expand_shape %subview_33 [[0, 1], [2], [3]] output_shape [3, 4, %44, 16] : memref<12x?x16xi8, strided<[4352, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> into memref<3x4x?x16xi8, strided<[17408, 4352, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %alloc_35 = memref.alloc() : memref<3x3x4x16xf32>
  %alloc_36 = memref.alloc() : memref<3x3x4x16xi32>
  %alloc_37 = memref.alloc(%44) : memref<3x4x?x16xi32>
  %alloc_38 = memref.alloc(%43) : memref<3x3x?xi32>
  linalg.fill ins(%c0_i32 : i32) outs(%alloc_36 : memref<3x3x4x16xi32>)
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expand_shape_29 : memref<3x3x?xi8>) outs(%alloc_38 : memref<3x3x?xi32>) {
  ^bb0(%in: i8, %out: i32):
    %46 = arith.extsi %in : i8 to i32
    linalg.yield %46 : i32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%expand_shape_34 : memref<3x4x?x16xi8, strided<[17408, 4352, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) outs(%alloc_37 : memref<3x4x?x16xi32>) {
  ^bb0(%in: i8, %out: i32):
    %46 = arith.extsi %in : i8 to i32
    linalg.yield %46 : i32
  }
  %alloc_39 = memref.alloc() : memref<3x3x4x16xi32>
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%alloc_36 : memref<3x3x4x16xi32>) outs(%alloc_39 : memref<3x3x4x16xi32>) {
  ^bb0(%in: i32, %out: i32):
    linalg.yield %in : i32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%alloc_38, %alloc_37 : memref<3x3x?xi32>, memref<3x4x?x16xi32>) outs(%alloc_39 : memref<3x3x4x16xi32>) {
  ^bb0(%in: i32, %in_55: i32, %out: i32):
    %46 = arith.muli %in, %in_55 : i32
    %47 = arith.addi %46, %out : i32
    linalg.yield %47 : i32
  }
  %alloc_40 = memref.alloc() : memref<3x3x4x16xf32>
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%alloc_39, %expand_shape_31 : memref<3x3x4x16xi32>, memref<3x3xf32>) outs(%alloc_40 : memref<3x3x4x16xf32>) {
  ^bb0(%in: i32, %in_55: f32, %out: f32):
    %46 = arith.divf %cst_1, %in_55 : f32
    %47 = arith.mulf %46, %cst_8 : f32
    %48 = arith.sitofp %in : i32 to f32
    %49 = arith.mulf %48, %47 : f32
    %50 = arith.mulf %49, %25 : f32
    linalg.yield %50 : f32
  }
  %subview_41 = memref.subview %30[1] [1] [1] : memref<2xi64, #hal.descriptor_type<storage_buffer>> to memref<i64, strided<[], offset: 1>, #hal.descriptor_type<storage_buffer>>
  %alloc_42 = memref.alloc() : memref<64xf32>
  linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%subview_41 : memref<i64, strided<[], offset: 1>, #hal.descriptor_type<storage_buffer>>) outs(%alloc_42 : memref<64xf32>) {
  ^bb0(%in: i64, %out: f32):
    %46 = arith.index_cast %in : i64 to index
    %47 = linalg.index 0 : index
    %48 = memref.load %31[%46, %47] : memref<256x64xf32, strided<[64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
    linalg.yield %48 : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%subview_41 : memref<i64, strided<[], offset: 1>, #hal.descriptor_type<storage_buffer>>) outs(%alloc_12 : memref<64xf32>) {
  ^bb0(%in: i64, %out: f32):
    %46 = arith.index_cast %in : i64 to index
    %47 = linalg.index 0 : index
    %48 = memref.load %32[%46, %47] : memref<256x64xf32, strided<[64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
    linalg.yield %48 : f32
  }
  %subview_43 = memref.subview %33[0, 1, 0, 0, 0] [1, 1, 3, 3, 64] [1, 1, 1, 1, 1] : memref<1x2x3x3x64xf32, strided<[1152, 576, 192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> to memref<3x3x64xf32, strided<[192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%subview_43, %alloc_42, %expand_shape_11, %alloc_12, %34 : memref<3x3x64xf32, strided<[192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>, memref<64xf32>, memref<3x3x64xf32>, memref<64xf32>, memref<3x3x64xf32, strided<[192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) outs(%alloc_18 : memref<3x3x64xf32>) {
  ^bb0(%in: f32, %in_55: f32, %in_56: f32, %in_57: f32, %in_58: f32, %out: f32):
    %46 = arith.mulf %in_56, %in_57 : f32
    %47 = arith.mulf %in, %in_55 : f32
    %48 = arith.addf %47, %46 : f32
    %49 = arith.mulf %48, %in_58 : f32
    linalg.yield %49 : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%alloc_18 : memref<3x3x64xf32>) outs(%alloc_17 : memref<3x3xf32>) {
  ^bb0(%in: f32, %out: f32):
    %46 = math.absf %in : f32
    %47 = arith.maximumf %46, %out : f32
    linalg.yield %47 : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%alloc_17 : memref<3x3xf32>) outs(%alloc_16 : memref<3x3xf32>) {
  ^bb0(%in: f32, %out: f32):
    %46 = arith.mulf %in, %cst_0 : f32
    linalg.yield %46 : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%alloc_18, %alloc_16 : memref<3x3x64xf32>, memref<3x3xf32>) outs(%alloc_15 : memref<3x3x64xi32>) {
  ^bb0(%in: f32, %in_55: f32, %out: i32):
    %46 = arith.divf %cst_1, %in_55 : f32
    %47 = arith.mulf %in, %46 : f32
    %48 = arith.cmpf une, %47, %47 : f32
    %49 = arith.select %48, %cst_2, %47 : f32
    %50 = arith.cmpf oeq, %49, %cst_3 : f32
    %51 = arith.select %50, %cst_4, %49 : f32
    %52 = arith.cmpf oeq, %51, %cst_5 : f32
    %53 = arith.select %52, %cst_6, %51 : f32
    %54 = math.roundeven %53 : f32
    %55 = arith.cmpf ult, %54, %cst_7 : f32
    %56 = arith.select %55, %cst_7, %54 : f32
    %57 = arith.cmpf ugt, %56, %cst_8 : f32
    %58 = arith.select %57, %cst_8, %56 : f32
    %59 = arith.fptosi %58 : f32 to i8
    %60 = arith.extsi %59 : i8 to i32
    linalg.yield %60 : i32
  }
  %alloc_44 = memref.alloc(%45) : memref<3x3x?xf32>
  %alloc_45 = memref.alloc(%45) : memref<3x3x?xi64>
  %alloc_46 = memref.alloc(%45) : memref<3x64x?xi32>
  %subview_47 = memref.subview %35[%28#10, 0, 0] [%45, 3, 64] [1, 1, 1] : memref<15360x3x64xi8, #hal.descriptor_type<storage_buffer>> to memref<?x3x64xi8, strided<[192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  linalg.fill ins(%c0_i64 : i64) outs(%alloc_45 : memref<3x3x?xi64>)
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%subview_47 : memref<?x3x64xi8, strided<[192, 64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) outs(%alloc_46 : memref<3x64x?xi32>) {
  ^bb0(%in: i8, %out: i32):
    %46 = arith.extsi %in : i8 to i32
    linalg.yield %46 : i32
  }
  linalg.batch_matmul ins(%alloc_15, %alloc_46 : memref<3x3x64xi32>, memref<3x64x?xi32>) outs(%alloc_45 : memref<3x3x?xi64>)
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%alloc_45, %alloc_16 : memref<3x3x?xi64>, memref<3x3xf32>) outs(%alloc_44 : memref<3x3x?xf32>) {
  ^bb0(%in: i64, %in_55: f32, %out: f32):
    %46 = arith.trunci %in : i64 to i32
    %47 = arith.sitofp %46 : i32 to f32
    %48 = arith.mulf %47, %in_55 : f32
    %49 = arith.mulf %48, %cst : f32
    linalg.yield %49 : f32
  }
  %collapse_shape_48 = memref.collapse_shape %alloc_44 [[0, 1], [2]] : memref<3x3x?xf32> into memref<9x?xf32>
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%subview_13, %collapse_shape_48 : memref<i64, strided<[]>, #hal.descriptor_type<storage_buffer>>, memref<9x?xf32>) outs(%alloc_27 : memref<9xf32>) {
  ^bb0(%in: i64, %in_55: f32, %out: f32):
    %46 = linalg.index 1 : index
    %47 = arith.index_cast %46 : index to i64
    %48 = arith.cmpi sle, %47, %in : i64
    %49 = arith.select %48, %in_55, %cst_5 : f32
    %50 = arith.maximumf %49, %out : f32
    linalg.yield %50 : f32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%subview_13, %collapse_shape_48, %alloc_27 : memref<i64, strided<[]>, #hal.descriptor_type<storage_buffer>>, memref<9x?xf32>, memref<9xf32>) outs(%alloc_25 : memref<9x?xi8>) {
  ^bb0(%in: i64, %in_55: f32, %in_56: f32, %out: i8):
    %46 = linalg.index 1 : index
    %47 = arith.subf %in_55, %in_56 : f32
    %48 = math.exp %47 : f32
    %49 = arith.index_cast %46 : index to i64
    %50 = arith.cmpi sle, %49, %in : i64
    %51 = arith.select %50, %48, %cst_2 : f32
    %52 = arith.mulf %51, %cst_8 : f32
    %53 = arith.cmpf une, %52, %52 : f32
    %54 = arith.select %53, %cst_2, %52 : f32
    %55 = arith.cmpf oeq, %54, %cst_3 : f32
    %56 = arith.select %55, %cst_4, %54 : f32
    %57 = arith.cmpf oeq, %56, %cst_5 : f32
    %58 = arith.select %57, %cst_6, %56 : f32
    %59 = math.roundeven %58 : f32
    %60 = arith.cmpf ult, %59, %cst_7 : f32
    %61 = arith.select %60, %cst_7, %59 : f32
    %62 = arith.cmpf ugt, %61, %cst_8 : f32
    %63 = arith.select %62, %cst_8, %61 : f32
    %64 = arith.fptosi %63 : f32 to i8
    linalg.yield %64 : i8
  }
  %expand_shape_49 = memref.expand_shape %alloc_25 [[0, 1], [2]] output_shape [3, 3, %45] : memref<9x?xi8> into memref<3x3x?xi8>
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%alloc_25 : memref<9x?xi8>) outs(%alloc_26 : memref<9xf32>) {
  ^bb0(%in: i8, %out: f32):
    %46 = arith.sitofp %in : i8 to f32
    %47 = arith.addf %46, %out : f32
    linalg.yield %47 : f32
  }
  %expand_shape_50 = memref.expand_shape %alloc_26 [[0, 1]] output_shape [3, 3] : memref<9xf32> into memref<3x3xf32>
  %subview_51 = memref.subview %expand_shape_32[12, 0, 0] [12, %44, 16] [1, 1, 1] : memref<24x272x16xi8, strided<[4352, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> to memref<12x?x16xi8, strided<[4352, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %expand_shape_52 = memref.expand_shape %subview_51 [[0, 1], [2], [3]] output_shape [3, 4, %44, 16] : memref<12x?x16xi8, strided<[4352, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> into memref<3x4x?x16xi8, strided<[17408, 4352, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expand_shape_49 : memref<3x3x?xi8>) outs(%alloc_38 : memref<3x3x?xi32>) {
  ^bb0(%in: i8, %out: i32):
    %46 = arith.extsi %in : i8 to i32
    linalg.yield %46 : i32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%expand_shape_52 : memref<3x4x?x16xi8, strided<[17408, 4352, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) outs(%alloc_37 : memref<3x4x?x16xi32>) {
  ^bb0(%in: i8, %out: i32):
    %46 = arith.extsi %in : i8 to i32
    linalg.yield %46 : i32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%alloc_38, %alloc_37 : memref<3x3x?xi32>, memref<3x4x?x16xi32>) outs(%alloc_36 : memref<3x3x4x16xi32>) {
  ^bb0(%in: i32, %in_55: i32, %out: i32):
    %46 = arith.muli %in, %in_55 : i32
    %47 = arith.addi %46, %out : i32
    linalg.yield %47 : i32
  }
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%alloc_36, %expand_shape_50 : memref<3x3x4x16xi32>, memref<3x3xf32>) outs(%alloc_35 : memref<3x3x4x16xf32>) {
  ^bb0(%in: i32, %in_55: f32, %out: f32):
    %46 = arith.divf %cst_1, %in_55 : f32
    %47 = arith.mulf %46, %cst_8 : f32
    %48 = arith.sitofp %in : i32 to f32
    %49 = arith.mulf %48, %47 : f32
    %50 = arith.mulf %49, %25 : f32
    linalg.yield %50 : f32
  }
  %subview_53 = memref.subview %37[0, 0, 0, 0, 0] [1, 3, 3, 4, 16] [1, 1, 1, 1, 1] : memref<2x3x3x4x16xf32, strided<[576, 192, 64, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> to memref<3x3x4x16xf32, strided<[192, 64, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%alloc_40 : memref<3x3x4x16xf32>) outs(%subview_53 : memref<3x3x4x16xf32, strided<[192, 64, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  }
  %subview_54 = memref.subview %37[1, 0, 0, 0, 0] [1, 3, 3, 4, 16] [1, 1, 1, 1, 1] : memref<2x3x3x4x16xf32, strided<[576, 192, 64, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> to memref<3x3x4x16xf32, strided<[192, 64, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%alloc_35 : memref<3x3x4x16xf32>) outs(%subview_54 : memref<3x3x4x16xf32, strided<[192, 64, 16, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  }
  return
}
