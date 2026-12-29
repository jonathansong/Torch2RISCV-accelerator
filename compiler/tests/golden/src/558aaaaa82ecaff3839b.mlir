hal.executable public @main$async_dispatch_35 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_35_elementwise_256_f32xf32xf32xi8 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_35_elementwise_256_f32xf32xf32xi8() {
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
        %cst_6 = arith.constant 6.91865158 : f32
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = arith.index_castui %0 : i32 to index
        %5 = arith.index_castui %0 : i32 to index
        %6 = arith.index_castui %1 : i32 to index
        %7 = arith.index_castui %2 : i32 to index
        %8 = arith.index_castui %3 : i32 to index
        %9:5 = util.assume.int 
            %4[<umin = 4992, umax = 4992, udiv = 4992>, <umin = 2304, umax = 2304, udiv = 2304>, <umin = 256, umax = 256, udiv = 256>, <umin = 256, umax = 256, udiv = 256>, <umin = 256, umax = 256, udiv = 256>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 2304, umax = 2304, udiv = 2304>, <umin = 256, umax = 256, udiv = 256>, <umin = 256, umax = 256, udiv = 256>, <umin = 256, umax = 256, udiv = 256>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 163840, umax = 163840, udiv = 163840>], 
            %5[<umin = 4992, umax = 4992, udiv = 4992>, <umin = 2304, umax = 2304, udiv = 2304>, <umin = 256, umax = 256, udiv = 256>, <umin = 256, umax = 256, udiv = 256>, <umin = 256, umax = 256, udiv = 256>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 2304, umax = 2304, udiv = 2304>, <umin = 256, umax = 256, udiv = 256>, <umin = 256, umax = 256, udiv = 256>, <umin = 256, umax = 256, udiv = 256>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 163840, umax = 163840, udiv = 163840>], 
            %6[<umin = 9920, umax = 9920, udiv = 9920>, <umin = 1280, umax = 1280, udiv = 1280>, <umin = 4352, umax = 4352, udiv = 4352>, <umin = 6400, umax = 6400, udiv = 6400>, <umin = 8448, umax = 8448, udiv = 8448>, <umin = 27712, umax = 27712, udiv = 27712>, <umin = 29760, umax = 29760, udiv = 29760>, <umin = 31808, umax = 31808, udiv = 31808>, <umin = 33856, umax = 33856, udiv = 33856>, <umin = 35904, umax = 35904, udiv = 35904>, <umin = 37952, umax = 37952, udiv = 37952>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 165888, umax = 165888, udiv = 165888>, <umin = 167936, umax = 167936, udiv = 167936>, <umin = 169984, umax = 169984, udiv = 169984>, <umin = 172032, umax = 172032, udiv = 172032>, <umin = 174080, umax = 174080, udiv = 174080>, <umin = 1280, umax = 1280, udiv = 1280>, <umin = 4352, umax = 4352, udiv = 4352>, <umin = 6400, umax = 6400, udiv = 6400>, <umin = 8448, umax = 8448, udiv = 8448>, <umin = 27712, umax = 27712, udiv = 27712>, <umin = 29760, umax = 29760, udiv = 29760>, <umin = 31808, umax = 31808, udiv = 31808>, <umin = 33856, umax = 33856, udiv = 33856>, <umin = 35904, umax = 35904, udiv = 35904>, <umin = 37952, umax = 37952, udiv = 37952>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 165888, umax = 165888, udiv = 165888>, <umin = 167936, umax = 167936, udiv = 167936>, <umin = 169984, umax = 169984, udiv = 169984>, <umin = 172032, umax = 172032, udiv = 172032>, <umin = 174080, umax = 174080, udiv = 174080>], 
            %7[<umin = 2624, umax = 2624, udiv = 2624>, <umin = 256, umax = 256, udiv = 256>, <umin = 3328, umax = 3328, udiv = 3328>, <umin = 5376, umax = 5376, udiv = 5376>, <umin = 7424, umax = 7424, udiv = 7424>, <umin = 26688, umax = 26688, udiv = 26688>, <umin = 28736, umax = 28736, udiv = 28736>, <umin = 30784, umax = 30784, udiv = 30784>, <umin = 32832, umax = 32832, udiv = 32832>, <umin = 34880, umax = 34880, udiv = 34880>, <umin = 36928, umax = 36928, udiv = 36928>, <umin = 38976, umax = 38976, udiv = 38976>, <umin = 164864, umax = 164864, udiv = 164864>, <umin = 166912, umax = 166912, udiv = 166912>, <umin = 168960, umax = 168960, udiv = 168960>, <umin = 171008, umax = 171008, udiv = 171008>, <umin = 173056, umax = 173056, udiv = 173056>, <umin = 256, umax = 256, udiv = 256>, <umin = 3328, umax = 3328, udiv = 3328>, <umin = 5376, umax = 5376, udiv = 5376>, <umin = 7424, umax = 7424, udiv = 7424>, <umin = 26688, umax = 26688, udiv = 26688>, <umin = 28736, umax = 28736, udiv = 28736>, <umin = 30784, umax = 30784, udiv = 30784>, <umin = 32832, umax = 32832, udiv = 32832>, <umin = 34880, umax = 34880, udiv = 34880>, <umin = 36928, umax = 36928, udiv = 36928>, <umin = 38976, umax = 38976, udiv = 38976>, <umin = 164864, umax = 164864, udiv = 164864>, <umin = 166912, umax = 166912, udiv = 166912>, <umin = 168960, umax = 168960, udiv = 168960>, <umin = 171008, umax = 171008, udiv = 171008>, <umin = 173056, umax = 173056, udiv = 173056>], 
            %8[<umin = 3648, umax = 3648, udiv = 3648>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 208896, umax = 208896, udiv = 208896>, <umin = 208896, umax = 208896, udiv = 208896>, <umin = 208896, umax = 208896, udiv = 208896>, <umin = 208896, umax = 208896, udiv = 208896>, <umin = 208896, umax = 208896, udiv = 208896>, <umin = 208896, umax = 208896, udiv = 208896>, <umin = 208896, umax = 208896, udiv = 208896>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 164864, umax = 164864, udiv = 164864>, <umin = 164864, umax = 164864, udiv = 164864>, <umin = 164864, umax = 164864, udiv = 164864>, <umin = 164864, umax = 164864, udiv = 164864>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 208896, umax = 208896, udiv = 208896>, <umin = 208896, umax = 208896, udiv = 208896>, <umin = 208896, umax = 208896, udiv = 208896>, <umin = 208896, umax = 208896, udiv = 208896>, <umin = 208896, umax = 208896, udiv = 208896>, <umin = 208896, umax = 208896, udiv = 208896>, <umin = 208896, umax = 208896, udiv = 208896>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 164864, umax = 164864, udiv = 164864>, <umin = 164864, umax = 164864, udiv = 164864>, <umin = 164864, umax = 164864, udiv = 164864>, <umin = 164864, umax = 164864, udiv = 164864>]
          : index, index, index, index, index
        %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%9#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x1x1x128x2x1xf32>>
        %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%9#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%9#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %13 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%9#3) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %14 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%9#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xi8>>
        %15 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 128, 2, 1], strides = [1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x1x1x128x2x1xf32>> -> tensor<1x1x1x128x2x1xf32>
        %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %17 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %18 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %19 = tensor.empty() : tensor<256xi8>
        %20 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%16, %17, %18 : tensor<256xf32>, tensor<256xf32>, tensor<256xf32>) outs(%19 : tensor<256xi8>) {
        ^bb0(%in: f32, %in_7: f32, %in_8: f32, %out: i8):
          %21 = linalg.index 0 : index
          %22 = arith.remsi %21, %c2 : index
          %23 = arith.divsi %21, %c2 : index
          %24 = arith.remsi %23, %c128 : index
          %25 = arith.subi %c1, %22 : index
          %extracted = tensor.extract %15[%c0, %c0, %c0, %24, %25, %c0] : tensor<1x1x1x128x2x1xf32>
          %26 = arith.negf %extracted : f32
          %27 = arith.cmpi eq, %25, %c1 : index
          %28 = arith.select %27, %26, %extracted : f32
          %29 = arith.mulf %28, %in_8 : f32
          %30 = arith.mulf %in, %in_7 : f32
          %31 = arith.addf %30, %29 : f32
          %32 = arith.mulf %31, %cst_6 : f32
          %33 = arith.cmpf une, %32, %32 : f32
          %34 = arith.select %33, %cst_5, %32 : f32
          %35 = arith.cmpf oeq, %34, %cst_4 : f32
          %36 = arith.select %35, %cst_3, %34 : f32
          %37 = arith.cmpf oeq, %36, %cst_2 : f32
          %38 = arith.select %37, %cst_1, %36 : f32
          %39 = math.roundeven %38 : f32
          %40 = arith.cmpf ult, %39, %cst_0 : f32
          %41 = arith.select %40, %cst_0, %39 : f32
          %42 = arith.cmpf ugt, %41, %cst : f32
          %43 = arith.select %42, %cst, %41 : f32
          %44 = arith.fptosi %43 : f32 to i8
          linalg.yield %44 : i8
        } -> tensor<256xi8>
        iree_tensor_ext.dispatch.tensor.store %20, %14, offsets = [0], sizes = [256], strides = [1] : tensor<256xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xi8>>
        return
      }
    }
  }
}
