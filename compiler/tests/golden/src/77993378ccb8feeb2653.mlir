hal.executable public @prefill$async_dispatch_27 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_27_elementwise_256_f32xi64xf32xf32xf32xi8 ordinal(0) layout(#hal.pipeline.layout<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_27_elementwise_256_f32xi64xf32xf32xf32xi8() {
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
        %0 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
        %7 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
        %8 = arith.index_castui %0 : i32 to index
        %9 = arith.index_castui %1 : i32 to index
        %10 = arith.index_castui %2 : i32 to index
        %11 = arith.index_castui %3 : i32 to index
        %12 = arith.index_castui %4 : i32 to index
        %13 = arith.index_castui %5 : i32 to index
        %14 = arith.index_castui %6 : i32 to index
        %15 = arith.index_castui %7 : i32 to index
        %16:8 = util.assume.int 
            %8[<umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 2818560, umax = 2818560, udiv = 2818560>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 2818560, umax = 2818560, udiv = 2818560>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 2818560, umax = 2818560, udiv = 2818560>], 
            %9[<umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 3342848, umax = 3342848, udiv = 3342848>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 3342848, umax = 3342848, udiv = 3342848>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 3342848, umax = 3342848, udiv = 3342848>], 
            %10[<umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 4981248, umax = 4981248, udiv = 4981248>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 4981248, umax = 4981248, udiv = 4981248>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 4981248, umax = 4981248, udiv = 4981248>], 
            %11[<umin = 0, umax = 0>, <umin = 206848, umax = 206848, udiv = 206848>, <umin = 0, umax = 0>, <umin = 206848, umax = 206848, udiv = 206848>, <umin = 0, umax = 0>, <umin = 206848, umax = 206848, udiv = 206848>], 
            %12[<umin = 0, umax = 0>, <umin = 206848, umax = 206848, udiv = 206848>, <umin = 0, umax = 0>, <umin = 206848, umax = 206848, udiv = 206848>, <umin = 0, umax = 0>, <umin = 206848, umax = 206848, udiv = 206848>], 
            %13[<umin = 1024, umax = 1024, udiv = 1024>, <umin = 7168, umax = 7168, udiv = 7168>, <umin = 1024, umax = 1024, udiv = 1024>, <umin = 7168, umax = 7168, udiv = 7168>, <umin = 1024, umax = 1024, udiv = 1024>, <umin = 7168, umax = 7168, udiv = 7168>], 
            %14[<umin = 2048, umax = 2048, udiv = 2048>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 207872, umax = 207872, udiv = 207872>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 207872, umax = 207872, udiv = 207872>], 
            %15[<umin = 3072, umax = 3072, udiv = 3072>, <umin = 208896, umax = 208896, udiv = 208896>, <umin = 3072, umax = 3072, udiv = 3072>, <umin = 208896, umax = 208896, udiv = 208896>, <umin = 3072, umax = 3072, udiv = 3072>, <umin = 208896, umax = 208896, udiv = 208896>]
          : index, index, index, index, index, index, index, index
        %17 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>>
        %18 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%16#0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x256xf32>>
        %19 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%16#1) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x256xf32>>
        %20 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%16#3) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x1x1x128x2x1xf32>>
        %21 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%16#4) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %22 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%16#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %23 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%16#5) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xf32>>
        %24 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%16#6) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xf32>>
        %25 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%16#7) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xi8>>
        %26 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [0, 0], sizes = [512, 256], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x256xf32>> -> tensor<512x256xf32>
        %27 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [0, 0], sizes = [512, 256], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x256xf32>> -> tensor<512x256xf32>
        %28 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 128, 2, 1], strides = [1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x1x1x128x2x1xf32>> -> tensor<1x1x1x128x2x1xf32>
        %29 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %30 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %31 = tensor.empty() : tensor<256xi8>
        %32 = tensor.empty() : tensor<256xf32>
        %33 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [0], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %34:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%29, %33, %30 : tensor<256xf32>, tensor<i64>, tensor<256xf32>) outs(%32, %32, %31 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_6: i64, %in_7: f32, %out: f32, %out_8: f32, %out_9: i8):
          %35 = linalg.index 0 : index
          %36 = arith.index_cast %in_6 : i64 to index
          %extracted = tensor.extract %26[%36, %35] : tensor<512x256xf32>
          %extracted_10 = tensor.extract %27[%36, %35] : tensor<512x256xf32>
          %37 = arith.remsi %35, %c2 : index
          %38 = arith.divsi %35, %c2 : index
          %39 = arith.remsi %38, %c128 : index
          %40 = arith.subi %c1, %37 : index
          %extracted_11 = tensor.extract %28[%c0, %c0, %c0, %39, %40, %c0] : tensor<1x1x1x128x2x1xf32>
          %41 = arith.negf %extracted_11 : f32
          %42 = arith.cmpi eq, %40, %c1 : index
          %43 = arith.select %42, %41, %extracted_11 : f32
          %44 = arith.mulf %43, %extracted : f32
          %45 = arith.mulf %in, %extracted_10 : f32
          %46 = arith.addf %45, %44 : f32
          %47 = arith.mulf %46, %in_7 : f32
          %48 = arith.cmpf une, %47, %47 : f32
          %49 = arith.select %48, %cst_5, %47 : f32
          %50 = arith.cmpf oeq, %49, %cst_4 : f32
          %51 = arith.select %50, %cst_3, %49 : f32
          %52 = arith.cmpf oeq, %51, %cst_2 : f32
          %53 = arith.select %52, %cst_1, %51 : f32
          %54 = math.roundeven %53 : f32
          %55 = arith.cmpf ult, %54, %cst_0 : f32
          %56 = arith.select %55, %cst_0, %54 : f32
          %57 = arith.cmpf ugt, %56, %cst : f32
          %58 = arith.select %57, %cst, %56 : f32
          %59 = arith.fptosi %58 : f32 to i8
          linalg.yield %extracted, %extracted_10, %59 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        iree_tensor_ext.dispatch.tensor.store %34#0, %23, offsets = [0], sizes = [256], strides = [1] : tensor<256xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xf32>>
        iree_tensor_ext.dispatch.tensor.store %34#1, %24, offsets = [0], sizes = [256], strides = [1] : tensor<256xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xf32>>
        iree_tensor_ext.dispatch.tensor.store %34#2, %25, offsets = [0], sizes = [256], strides = [1] : tensor<256xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xi8>>
        return
      }
    }
  }
}
