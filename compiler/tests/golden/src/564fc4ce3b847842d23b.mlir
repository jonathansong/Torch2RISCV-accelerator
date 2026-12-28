hal.executable public @prefill$async_dispatch_102 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_102_elementwise_256_f32xi64xf32xf32xf32xi8 ordinal(0) layout(#hal.pipeline.layout<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_102_elementwise_256_f32xi64xf32xf32xf32xi8() {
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
        %0 = hal.interface.constant.load layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = hal.interface.constant.load layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
        %7 = arith.index_castui %0 : i32 to index
        %8 = arith.index_castui %1 : i32 to index
        %9 = arith.index_castui %2 : i32 to index
        %10 = arith.index_castui %3 : i32 to index
        %11 = arith.index_castui %3 : i32 to index
        %12 = arith.index_castui %4 : i32 to index
        %13 = arith.index_castui %5 : i32 to index
        %14 = arith.index_castui %6 : i32 to index
        %15:8 = util.assume.int 
            %7[<umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 2818560, umax = 2818560, udiv = 2818560>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 2818560, umax = 2818560, udiv = 2818560>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 2818560, umax = 2818560, udiv = 2818560>], 
            %8[<umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 3342848, umax = 3342848, udiv = 3342848>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 3342848, umax = 3342848, udiv = 3342848>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 3342848, umax = 3342848, udiv = 3342848>], 
            %9[<umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 4981248, umax = 4981248, udiv = 4981248>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 4981248, umax = 4981248, udiv = 4981248>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 4981248, umax = 4981248, udiv = 4981248>], 
            %10[<umin = 7168, umax = 7168, udiv = 7168>, <umin = 24576, umax = 24576, udiv = 24576>, <umin = 7168, umax = 7168, udiv = 7168>, <umin = 24576, umax = 24576, udiv = 24576>, <umin = 7168, umax = 7168, udiv = 7168>, <umin = 24576, umax = 24576, udiv = 24576>], 
            %11[<umin = 7168, umax = 7168, udiv = 7168>, <umin = 24576, umax = 24576, udiv = 24576>, <umin = 7168, umax = 7168, udiv = 7168>, <umin = 24576, umax = 24576, udiv = 24576>, <umin = 7168, umax = 7168, udiv = 7168>, <umin = 24576, umax = 24576, udiv = 24576>], 
            %12[<umin = 172032, umax = 172032, udiv = 172032>, <umin = 111680, umax = 111680, udiv = 111680>, <umin = 172032, umax = 172032, udiv = 172032>, <umin = 111680, umax = 111680, udiv = 111680>, <umin = 172032, umax = 172032, udiv = 172032>, <umin = 111680, umax = 111680, udiv = 111680>], 
            %13[<umin = 173056, umax = 173056, udiv = 173056>, <umin = 112704, umax = 112704, udiv = 112704>, <umin = 173056, umax = 173056, udiv = 173056>, <umin = 112704, umax = 112704, udiv = 112704>, <umin = 173056, umax = 173056, udiv = 173056>, <umin = 112704, umax = 112704, udiv = 112704>], 
            %14[<umin = 40000, umax = 40000, udiv = 40000>, <umin = 113728, umax = 113728, udiv = 113728>, <umin = 40000, umax = 40000, udiv = 40000>, <umin = 113728, umax = 113728, udiv = 113728>, <umin = 40000, umax = 40000, udiv = 40000>, <umin = 113728, umax = 113728, udiv = 113728>]
          : index, index, index, index, index, index, index, index
        %16 = hal.interface.binding.subspan layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>>
        %17 = hal.interface.binding.subspan layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%15#0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x256xf32>>
        %18 = hal.interface.binding.subspan layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%15#1) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x256xf32>>
        %19 = hal.interface.binding.subspan layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%15#3) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x1x1x128x2x1xf32>>
        %20 = hal.interface.binding.subspan layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%15#4) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %21 = hal.interface.binding.subspan layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%15#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %22 = hal.interface.binding.subspan layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%15#5) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xf32>>
        %23 = hal.interface.binding.subspan layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%15#6) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xf32>>
        %24 = hal.interface.binding.subspan layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%15#7) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xi8>>
        %25 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [0, 0], sizes = [512, 256], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x256xf32>> -> tensor<512x256xf32>
        %26 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [0, 0], sizes = [512, 256], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x256xf32>> -> tensor<512x256xf32>
        %27 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 128, 2, 1], strides = [1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x1x1x128x2x1xf32>> -> tensor<1x1x1x128x2x1xf32>
        %28 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %29 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %30 = tensor.empty() : tensor<256xi8>
        %31 = tensor.empty() : tensor<256xf32>
        %32 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [15], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %33:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%28, %32, %29 : tensor<256xf32>, tensor<i64>, tensor<256xf32>) outs(%31, %31, %30 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_6: i64, %in_7: f32, %out: f32, %out_8: f32, %out_9: i8):
          %34 = linalg.index 0 : index
          %35 = arith.index_cast %in_6 : i64 to index
          %extracted = tensor.extract %25[%35, %34] : tensor<512x256xf32>
          %extracted_10 = tensor.extract %26[%35, %34] : tensor<512x256xf32>
          %36 = arith.remsi %34, %c2 : index
          %37 = arith.divsi %34, %c2 : index
          %38 = arith.remsi %37, %c128 : index
          %39 = arith.subi %c1, %36 : index
          %extracted_11 = tensor.extract %27[%c0, %c0, %c0, %38, %39, %c0] : tensor<1x1x1x128x2x1xf32>
          %40 = arith.negf %extracted_11 : f32
          %41 = arith.cmpi eq, %39, %c1 : index
          %42 = arith.select %41, %40, %extracted_11 : f32
          %43 = arith.mulf %42, %extracted : f32
          %44 = arith.mulf %in, %extracted_10 : f32
          %45 = arith.addf %44, %43 : f32
          %46 = arith.mulf %45, %in_7 : f32
          %47 = arith.cmpf une, %46, %46 : f32
          %48 = arith.select %47, %cst_5, %46 : f32
          %49 = arith.cmpf oeq, %48, %cst_4 : f32
          %50 = arith.select %49, %cst_3, %48 : f32
          %51 = arith.cmpf oeq, %50, %cst_2 : f32
          %52 = arith.select %51, %cst_1, %50 : f32
          %53 = math.roundeven %52 : f32
          %54 = arith.cmpf ult, %53, %cst_0 : f32
          %55 = arith.select %54, %cst_0, %53 : f32
          %56 = arith.cmpf ugt, %55, %cst : f32
          %57 = arith.select %56, %cst, %55 : f32
          %58 = arith.fptosi %57 : f32 to i8
          linalg.yield %extracted, %extracted_10, %58 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        iree_tensor_ext.dispatch.tensor.store %33#0, %22, offsets = [0], sizes = [256], strides = [1] : tensor<256xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xf32>>
        iree_tensor_ext.dispatch.tensor.store %33#1, %23, offsets = [0], sizes = [256], strides = [1] : tensor<256xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xf32>>
        iree_tensor_ext.dispatch.tensor.store %33#2, %24, offsets = [0], sizes = [256], strides = [1] : tensor<256xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xi8>>
        return
      }
    }
  }
}
