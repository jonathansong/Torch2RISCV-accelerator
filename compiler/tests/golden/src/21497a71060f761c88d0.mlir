hal.executable public @prefill$async_dispatch_87 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_87_elementwise_8x64_f32xf32xf32xf32xi8 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_87_elementwise_8x64_f32xf32xf32xf32xi8() {
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %cst = arith.constant 1.270000e+02 : f32
        %cst_0 = arith.constant -1.270000e+02 : f32
        %cst_1 = arith.constant -3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 0.000000e+00 : f32
        %c8 = arith.constant 8 : index
        %c0 = arith.constant 0 : index
        %c268800 = arith.constant 268800 : index
        %c269056 = arith.constant 269056 : index
        %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = arith.index_castui %0 : i32 to index
        %5 = arith.index_castui %1 : i32 to index
        %6 = arith.index_castui %2 : i32 to index
        %7 = arith.index_castui %3 : i32 to index
        %8:4 = util.assume.int 
            %4[<umin = 294976, umax = 294976, udiv = 294976>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 294976, umax = 294976, udiv = 294976>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>, <umin = 303168, umax = 303168, udiv = 303168>], 
            %5[<umin = 321600, umax = 321600, udiv = 321600>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 321600, umax = 321600, udiv = 321600>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>, <umin = 329792, umax = 329792, udiv = 329792>], 
            %6[<umin = 3983360, umax = 3983360, udiv = 3983360>, <umin = 3985408, umax = 3985408, udiv = 3985408>, <umin = 3987456, umax = 3987456, udiv = 3987456>, <umin = 3989504, umax = 3989504, udiv = 3989504>, <umin = 3991552, umax = 3991552, udiv = 3991552>, <umin = 3993600, umax = 3993600, udiv = 3993600>, <umin = 3995648, umax = 3995648, udiv = 3995648>, <umin = 3997696, umax = 3997696, udiv = 3997696>, <umin = 3999744, umax = 3999744, udiv = 3999744>, <umin = 4001792, umax = 4001792, udiv = 4001792>, <umin = 4003840, umax = 4003840, udiv = 4003840>, <umin = 4005888, umax = 4005888, udiv = 4005888>, <umin = 4007936, umax = 4007936, udiv = 4007936>, <umin = 4009984, umax = 4009984, udiv = 4009984>, <umin = 4012032, umax = 4012032, udiv = 4012032>, <umin = 4014080, umax = 4014080, udiv = 4014080>, <umin = 3983360, umax = 3983360, udiv = 3983360>, <umin = 3985408, umax = 3985408, udiv = 3985408>, <umin = 3987456, umax = 3987456, udiv = 3987456>, <umin = 3989504, umax = 3989504, udiv = 3989504>, <umin = 3991552, umax = 3991552, udiv = 3991552>, <umin = 3993600, umax = 3993600, udiv = 3993600>, <umin = 3995648, umax = 3995648, udiv = 3995648>, <umin = 3997696, umax = 3997696, udiv = 3997696>, <umin = 3999744, umax = 3999744, udiv = 3999744>, <umin = 4001792, umax = 4001792, udiv = 4001792>, <umin = 4003840, umax = 4003840, udiv = 4003840>, <umin = 4005888, umax = 4005888, udiv = 4005888>, <umin = 4007936, umax = 4007936, udiv = 4007936>, <umin = 4009984, umax = 4009984, udiv = 4009984>, <umin = 4012032, umax = 4012032, udiv = 4012032>, <umin = 4014080, umax = 4014080, udiv = 4014080>], 
            %7[<umin = 262144, umax = 262144, udiv = 262144>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 262144, umax = 262144, udiv = 262144>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>, <umin = 336448, umax = 336448, udiv = 336448>]
          : index, index, index, index
        %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x8x1x32x2x1xf32>>
        %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x64xf32>>
        %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c268800) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c269056) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %13 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%8#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x64xf32>>
        %14 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8x64xi8>>
        %15 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0], sizes = [8, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x64xf32>> -> tensor<8x64xf32>
        %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %17 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %18 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0, 0], sizes = [8, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x64xf32>> -> tensor<8x64xf32>
        %19 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 13, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 8, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x8x1x32x2x1xf32>> -> tensor<1x8x1x32x2x1xf32>
        %20 = tensor.empty() : tensor<8x64xi8>
        %21 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15, %16, %17, %18 : tensor<8x64xf32>, tensor<64xf32>, tensor<64xf32>, tensor<8x64xf32>) outs(%20 : tensor<8x64xi8>) {
        ^bb0(%in: f32, %in_6: f32, %in_7: f32, %in_8: f32, %out: i8):
          %22 = linalg.index 0 : index
          %23 = arith.remsi %22, %c8 : index
          %24 = linalg.index 1 : index
          %25 = arith.remsi %24, %c2 : index
          %26 = arith.divsi %24, %c2 : index
          %27 = arith.subi %c1, %25 : index
          %extracted = tensor.extract %19[%c0, %23, %c0, %26, %27, %c0] : tensor<1x8x1x32x2x1xf32>
          %28 = arith.negf %extracted : f32
          %29 = arith.cmpi eq, %27, %c1 : index
          %30 = arith.select %29, %28, %extracted : f32
          %31 = arith.mulf %30, %in_7 : f32
          %32 = arith.mulf %in, %in_6 : f32
          %33 = arith.addf %32, %31 : f32
          %34 = arith.mulf %33, %in_8 : f32
          %35 = arith.cmpf une, %34, %34 : f32
          %36 = arith.select %35, %cst_5, %34 : f32
          %37 = arith.cmpf oeq, %36, %cst_4 : f32
          %38 = arith.select %37, %cst_3, %36 : f32
          %39 = arith.cmpf oeq, %38, %cst_2 : f32
          %40 = arith.select %39, %cst_1, %38 : f32
          %41 = math.roundeven %40 : f32
          %42 = arith.cmpf ult, %41, %cst_0 : f32
          %43 = arith.select %42, %cst_0, %41 : f32
          %44 = arith.cmpf ugt, %43, %cst : f32
          %45 = arith.select %44, %cst, %43 : f32
          %46 = arith.fptosi %45 : f32 to i8
          linalg.yield %46 : i8
        } -> tensor<8x64xi8>
        iree_tensor_ext.dispatch.tensor.store %21, %14, offsets = [0, 0], sizes = [8, 64], strides = [1, 1] : tensor<8x64xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8x64xi8>>
        return
      }
    }
  }
}
