hal.executable public @main$async_dispatch_7 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_7_matvec_like_16x16x640_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_7_matvec_like_16x16x640_i8xi8xi32() {
        %cst = arith.constant 1.270000e+02 : f32
        %cst_0 = arith.constant -1.270000e+02 : f32
        %cst_1 = arith.constant -3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 0.000000e+00 : f32
        %cst_6 = arith.constant 0.00787401571 : f32
        %c2560 = arith.constant 2560 : index
        %c0 = arith.constant 0 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = arith.index_castui %0 : i32 to index
        %5 = arith.index_castui %1 : i32 to index
        %6 = arith.index_castui %2 : i32 to index
        %7 = arith.bitcast %3 : i32 to f32
        %8:3 = util.assume.int 
            %4[<umin = 5184, umax = 5184, udiv = 5184>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 2624, umax = 2624, udiv = 2624>], 
            %5[<umin = 1450496, umax = 1450496, udiv = 1450496>, <umin = 1439232, umax = 1439232, udiv = 1439232>, <umin = 1427968, umax = 1427968, udiv = 1427968>, <umin = 1416704, umax = 1416704, udiv = 1416704>, <umin = 1405440, umax = 1405440, udiv = 1405440>, <umin = 1394176, umax = 1394176, udiv = 1394176>, <umin = 1382912, umax = 1382912, udiv = 1382912>, <umin = 1371648, umax = 1371648, udiv = 1371648>, <umin = 1360384, umax = 1360384, udiv = 1360384>, <umin = 1349120, umax = 1349120, udiv = 1349120>, <umin = 1337856, umax = 1337856, udiv = 1337856>, <umin = 1326592, umax = 1326592, udiv = 1326592>, <umin = 1315328, umax = 1315328, udiv = 1315328>, <umin = 1304064, umax = 1304064, udiv = 1304064>, <umin = 1292800, umax = 1292800, udiv = 1292800>, <umin = 1281536, umax = 1281536, udiv = 1281536>, <umin = 1270272, umax = 1270272, udiv = 1270272>, <umin = 1259008, umax = 1259008, udiv = 1259008>], 
            %6[<umin = 3648, umax = 3648, udiv = 3648>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 5312, umax = 5312, udiv = 5312>, <umin = 5312, umax = 5312, udiv = 5312>, <umin = 5312, umax = 5312, udiv = 5312>, <umin = 5312, umax = 5312, udiv = 5312>, <umin = 5312, umax = 5312, udiv = 5312>, <umin = 5312, umax = 5312, udiv = 5312>, <umin = 5312, umax = 5312, udiv = 5312>, <umin = 5312, umax = 5312, udiv = 5312>, <umin = 5312, umax = 5312, udiv = 5312>, <umin = 5312, umax = 5312, udiv = 5312>, <umin = 5312, umax = 5312, udiv = 5312>, <umin = 5696, umax = 5696, udiv = 5696>]
          : index, index, index
        %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<640xi8>>
        %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x640x16xi8>>
        %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%8#1) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16xf32>>
        %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2560) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %13 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%8#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16xi8>>
        %14 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0], sizes = [640], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<640xi8>> -> tensor<640xi8>
        %15 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0, 0], sizes = [16, 640, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x640x16xi8>> -> tensor<16x640x16xi8>
        %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [16, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16xf32>> -> tensor<16x16xf32>
        %17 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %18 = tensor.empty() : tensor<16x16xi8>
        %19 = tensor.empty() : tensor<16x16xi32>
        %20 = linalg.fill ins(%c0_i32 : i32) outs(%19 : tensor<16x16xi32>) -> tensor<16x16xi32>
        %21 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%14, %15 : tensor<640xi8>, tensor<16x640x16xi8>) outs(%20 : tensor<16x16xi32>) {
        ^bb0(%in: i8, %in_7: i8, %out: i32):
          %23 = arith.extsi %in : i8 to i32
          %24 = arith.extsi %in_7 : i8 to i32
          %25 = arith.muli %23, %24 : i32
          %26 = arith.addi %out, %25 : i32
          linalg.yield %26 : i32
        } -> tensor<16x16xi32>
        %22 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%21, %16, %17 : tensor<16x16xi32>, tensor<16x16xf32>, tensor<f32>) outs(%18 : tensor<16x16xi8>) {
        ^bb0(%in: i32, %in_7: f32, %in_8: f32, %out: i8):
          %23 = arith.sitofp %in : i32 to f32
          %24 = arith.mulf %23, %in_7 : f32
          %25 = arith.mulf %in_8, %cst_6 : f32
          %26 = arith.mulf %24, %25 : f32
          %27 = arith.mulf %26, %7 : f32
          %28 = arith.cmpf une, %27, %27 : f32
          %29 = arith.select %28, %cst_5, %27 : f32
          %30 = arith.cmpf oeq, %29, %cst_4 : f32
          %31 = arith.select %30, %cst_3, %29 : f32
          %32 = arith.cmpf oeq, %31, %cst_2 : f32
          %33 = arith.select %32, %cst_1, %31 : f32
          %34 = math.roundeven %33 : f32
          %35 = arith.cmpf ult, %34, %cst_0 : f32
          %36 = arith.select %35, %cst_0, %34 : f32
          %37 = arith.cmpf ugt, %36, %cst : f32
          %38 = arith.select %37, %cst, %36 : f32
          %39 = arith.fptosi %38 : f32 to i8
          linalg.yield %39 : i8
        } -> tensor<16x16xi8>
        iree_tensor_ext.dispatch.tensor.store %22, %13, offsets = [0, 0], sizes = [16, 16], strides = [1, 1] : tensor<16x16xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16xi8>>
        return
      }
    }
  }
}
