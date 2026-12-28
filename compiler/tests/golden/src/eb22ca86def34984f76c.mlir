hal.executable public @main$async_dispatch_45 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_45_elementwise_256_f32xf32xf32xf32xi8 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_45_elementwise_256_f32xf32xf32xf32xi8() {
        %c1 = arith.constant 1 : index
        %c128 = arith.constant 128 : index
        %c2 = arith.constant 2 : index
        %cst = arith.constant 1.270000e+02 : f32
        %cst_0 = arith.constant -1.270000e+02 : f32
        %cst_1 = arith.constant -3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 0.000000e+00 : f32
        %c0 = arith.constant 0 : index
        %c3232256 = arith.constant 3232256 : index
        %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = arith.index_castui %0 : i32 to index
        %5 = arith.index_castui %0 : i32 to index
        %6 = arith.index_castui %1 : i32 to index
        %7 = arith.index_castui %2 : i32 to index
        %8 = arith.index_castui %3 : i32 to index
        %9:5 = util.assume.int 
            %4[<umin = 6016, umax = 6016, udiv = 6016>, <umin = 227328, umax = 227328, udiv = 227328>, <umin = 227392, umax = 227392, udiv = 227392>, <umin = 223232, umax = 223232, udiv = 223232>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 128, umax = 128, udiv = 128>, <umin = 227392, umax = 227392, udiv = 227392>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227328, umax = 227328, udiv = 227328>, <umin = 227392, umax = 227392, udiv = 227392>, <umin = 223232, umax = 223232, udiv = 223232>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 128, umax = 128, udiv = 128>, <umin = 227392, umax = 227392, udiv = 227392>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>], 
            %5[<umin = 6016, umax = 6016, udiv = 6016>, <umin = 227328, umax = 227328, udiv = 227328>, <umin = 227392, umax = 227392, udiv = 227392>, <umin = 223232, umax = 223232, udiv = 223232>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 128, umax = 128, udiv = 128>, <umin = 227392, umax = 227392, udiv = 227392>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227328, umax = 227328, udiv = 227328>, <umin = 227392, umax = 227392, udiv = 227392>, <umin = 223232, umax = 223232, udiv = 223232>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 128, umax = 128, udiv = 128>, <umin = 227392, umax = 227392, udiv = 227392>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>, <umin = 227456, umax = 227456, udiv = 227456>], 
            %6[<umin = 4992, umax = 4992, udiv = 4992>, <umin = 32896, umax = 32896, udiv = 32896>, <umin = 34944, umax = 34944, udiv = 34944>, <umin = 36992, umax = 36992, udiv = 36992>, <umin = 39040, umax = 39040, udiv = 39040>, <umin = 1024, umax = 1024, udiv = 1024>, <umin = 3072, umax = 3072, udiv = 3072>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 27712, umax = 27712, udiv = 27712>, <umin = 29760, umax = 29760, udiv = 29760>, <umin = 230400, umax = 230400, udiv = 230400>, <umin = 232448, umax = 232448, udiv = 232448>, <umin = 234496, umax = 234496, udiv = 234496>, <umin = 236544, umax = 236544, udiv = 236544>, <umin = 238592, umax = 238592, udiv = 238592>, <umin = 240640, umax = 240640, udiv = 240640>, <umin = 82944, umax = 82944, udiv = 82944>, <umin = 32896, umax = 32896, udiv = 32896>, <umin = 34944, umax = 34944, udiv = 34944>, <umin = 36992, umax = 36992, udiv = 36992>, <umin = 39040, umax = 39040, udiv = 39040>, <umin = 1024, umax = 1024, udiv = 1024>, <umin = 3072, umax = 3072, udiv = 3072>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 27712, umax = 27712, udiv = 27712>, <umin = 29760, umax = 29760, udiv = 29760>, <umin = 230400, umax = 230400, udiv = 230400>, <umin = 232448, umax = 232448, udiv = 232448>, <umin = 234496, umax = 234496, udiv = 234496>, <umin = 236544, umax = 236544, udiv = 236544>, <umin = 238592, umax = 238592, udiv = 238592>, <umin = 240640, umax = 240640, udiv = 240640>, <umin = 82944, umax = 82944, udiv = 82944>], 
            %7[<umin = 2560, umax = 2560, udiv = 2560>, <umin = 31872, umax = 31872, udiv = 31872>, <umin = 30848, umax = 30848, udiv = 30848>, <umin = 35968, umax = 35968, udiv = 35968>, <umin = 38016, umax = 38016, udiv = 38016>, <umin = 0, umax = 0>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 4096, umax = 4096, udiv = 4096>, <umin = 26688, umax = 26688, udiv = 26688>, <umin = 28736, umax = 28736, udiv = 28736>, <umin = 229376, umax = 229376, udiv = 229376>, <umin = 231424, umax = 231424, udiv = 231424>, <umin = 233472, umax = 233472, udiv = 233472>, <umin = 235520, umax = 235520, udiv = 235520>, <umin = 237568, umax = 237568, udiv = 237568>, <umin = 239616, umax = 239616, udiv = 239616>, <umin = 81920, umax = 81920, udiv = 81920>, <umin = 31872, umax = 31872, udiv = 31872>, <umin = 30848, umax = 30848, udiv = 30848>, <umin = 35968, umax = 35968, udiv = 35968>, <umin = 38016, umax = 38016, udiv = 38016>, <umin = 0, umax = 0>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 4096, umax = 4096, udiv = 4096>, <umin = 26688, umax = 26688, udiv = 26688>, <umin = 28736, umax = 28736, udiv = 28736>, <umin = 229376, umax = 229376, udiv = 229376>, <umin = 231424, umax = 231424, udiv = 231424>, <umin = 233472, umax = 233472, udiv = 233472>, <umin = 235520, umax = 235520, udiv = 235520>, <umin = 237568, umax = 237568, udiv = 237568>, <umin = 239616, umax = 239616, udiv = 239616>, <umin = 81920, umax = 81920, udiv = 81920>], 
            %8[<umin = 4544, umax = 4544, udiv = 4544>, <umin = 33920, umax = 33920, udiv = 33920>, <umin = 228416, umax = 228416, udiv = 228416>, <umin = 34944, umax = 34944, udiv = 34944>, <umin = 228480, umax = 228480, udiv = 228480>, <umin = 228480, umax = 228480, udiv = 228480>, <umin = 1152, umax = 1152, udiv = 1152>, <umin = 228416, umax = 228416, udiv = 228416>, <umin = 228480, umax = 228480, udiv = 228480>, <umin = 228480, umax = 228480, udiv = 228480>, <umin = 228480, umax = 228480, udiv = 228480>, <umin = 228480, umax = 228480, udiv = 228480>, <umin = 228480, umax = 228480, udiv = 228480>, <umin = 228480, umax = 228480, udiv = 228480>, <umin = 228480, umax = 228480, udiv = 228480>, <umin = 228480, umax = 228480, udiv = 228480>, <umin = 228480, umax = 228480, udiv = 228480>, <umin = 33920, umax = 33920, udiv = 33920>, <umin = 228416, umax = 228416, udiv = 228416>, <umin = 34944, umax = 34944, udiv = 34944>, <umin = 228480, umax = 228480, udiv = 228480>, <umin = 228480, umax = 228480, udiv = 228480>, <umin = 1152, umax = 1152, udiv = 1152>, <umin = 228416, umax = 228416, udiv = 228416>, <umin = 228480, umax = 228480, udiv = 228480>, <umin = 228480, umax = 228480, udiv = 228480>, <umin = 228480, umax = 228480, udiv = 228480>, <umin = 228480, umax = 228480, udiv = 228480>, <umin = 228480, umax = 228480, udiv = 228480>, <umin = 228480, umax = 228480, udiv = 228480>, <umin = 228480, umax = 228480, udiv = 228480>, <umin = 228480, umax = 228480, udiv = 228480>, <umin = 228480, umax = 228480, udiv = 228480>]
          : index, index, index, index, index
        %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%9#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x1x1x128x2x1xf32>>
        %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%9#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%9#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %13 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%9#3) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %14 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c3232256) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %15 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%9#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xi8>>
        %16 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 128, 2, 1], strides = [1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x1x1x128x2x1xf32>> -> tensor<1x1x1x128x2x1xf32>
        %17 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %18 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %19 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %20 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %21 = tensor.empty() : tensor<256xi8>
        %22 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%17, %18, %19, %20 : tensor<256xf32>, tensor<256xf32>, tensor<256xf32>, tensor<256xf32>) outs(%21 : tensor<256xi8>) {
        ^bb0(%in: f32, %in_6: f32, %in_7: f32, %in_8: f32, %out: i8):
          %23 = linalg.index 0 : index
          %24 = arith.remsi %23, %c2 : index
          %25 = arith.divsi %23, %c2 : index
          %26 = arith.remsi %25, %c128 : index
          %27 = arith.subi %c1, %24 : index
          %extracted = tensor.extract %16[%c0, %c0, %c0, %26, %27, %c0] : tensor<1x1x1x128x2x1xf32>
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
        } -> tensor<256xi8>
        iree_tensor_ext.dispatch.tensor.store %22, %15, offsets = [0], sizes = [256], strides = [1] : tensor<256xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xi8>>
        return
      }
    }
  }
}
