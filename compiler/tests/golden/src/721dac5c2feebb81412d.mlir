hal.executable public @prefill$async_dispatch_132 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_132_matmul_like_8x2xDx16x128_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2, %arg3)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_132_matmul_like_8x2xDx16x128_i32() {
        %c16 = arith.constant 16 : index
        %cst = arith.constant 1.000000e+00 : f32
        %cst_0 = arith.constant 0x7F800000 : f32
        %cst_1 = arith.constant 3.40282347E+38 : f32
        %cst_2 = arith.constant -3.40282347E+38 : f32
        %cst_3 = arith.constant -1.270000e+02 : f32
        %cst_4 = arith.constant 1.270000e+02 : f32
        %cst_5 = arith.constant 0xFF800000 : f32
        %cst_6 = arith.constant 0.00787401571 : f32
        %c1 = arith.constant 1 : index
        %cst_7 = arith.constant 0.000000e+00 : f32
        %cst_8 = arith.constant 7.812500e-03 : f32
        %cst_9 = arith.constant 9.99999997E-7 : f32
        %c0 = arith.constant 0 : index
        %c1777152 = arith.constant 1777152 : index
        %c728576 = arith.constant 728576 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
        %7 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
        %8 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(8) : i32
        %9 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(9) : i32
        %10 = arith.index_castui %0 : i32 to index
        %11 = arith.index_castui %0 : i32 to index
        %12 = arith.index_castui %1 : i32 to index
        %13 = arith.index_castui %2 : i32 to index
        %14 = arith.index_castui %3 : i32 to index
        %15 = arith.index_castui %4 : i32 to index
        %16 = arith.index_castui %5 : i32 to index
        %17 = arith.index_castui %6 : i32 to index
        %18 = arith.index_castui %7 : i32 to index
        %19 = arith.bitcast %8 : i32 to f32
        %20 = arith.bitcast %9 : i32 to f32
        %21:9 = util.assume.int 
            %10[<umin = 147520, umax = 147520, udiv = 147520>, <umin = 211968, umax = 211968, udiv = 211968>, <umin = 147520, umax = 147520, udiv = 147520>, <umin = 211968, umax = 211968, udiv = 211968>], 
            %11[<umin = 147520, umax = 147520, udiv = 147520>, <umin = 211968, umax = 211968, udiv = 211968>, <umin = 147520, umax = 147520, udiv = 147520>, <umin = 211968, umax = 211968, udiv = 211968>], 
            %12[<umin = 728064, umax = 728064, udiv = 728064>, <umin = 702464, umax = 702464, udiv = 702464>, <umin = 728064, umax = 728064, udiv = 728064>, <umin = 702464, umax = 702464, udiv = 702464>], 
            %13[<umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 10567680, umax = 10567680, udiv = 10567680>], 
            %14[<umin = 4210688, umax = 4210688, udiv = 4210688>, <umin = 8454144, umax = 8454144, udiv = 8454144>, <umin = 4210688, umax = 4210688, udiv = 4210688>, <umin = 8454144, umax = 8454144, udiv = 8454144>], 
            %15[<umin = 345152, umax = 345152, udiv = 345152>, <umin = 0, umax = 0>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 0, umax = 0>], 
            %16<umin = 0, umax = 129>, 
            %17<umin = 0, umax = 2064, udiv = 16>, 
            %18<umin = 0, umax = 2064>
          : index, index, index, index, index, index, index, index, index
        %22 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%21#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x128x16xf32>>
        %23 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%21#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>>
        %24 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%21#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>>
        %25 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>>
        %26 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c1777152) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x128xf32>>
        %27 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c728576) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x128xf32>>
        %28 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%21#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x130x128x16xi8>>
        %29 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%21#4) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x8x2064x16xi8>>
        %30 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%21#5) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x8x16xf32>>
        %31 = iree_tensor_ext.dispatch.workload.ordinal %21#6, 0 : index
        %32 = iree_tensor_ext.dispatch.workload.ordinal %21#7, 1 : index
        %33 = iree_tensor_ext.dispatch.workload.ordinal %21#8, 2 : index
        %34 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [0, 0, 0], sizes = [16, 128, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x128x16xf32>> -> tensor<16x128x16xf32>
        %35 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0], sizes = [128], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>> -> tensor<128xf32>
        %36 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [0, 0], sizes = [2048, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x128xf32>> -> tensor<2048x128xf32>
        %37 = iree_tensor_ext.dispatch.tensor.load %27, offsets = [0, 0], sizes = [2048, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x128xf32>> -> tensor<2048x128xf32>
        %38 = util.assume.int %31<umin = 0, umax = 2048> : index
        %39 = util.assume.int %32<umin = 0, umax = 2048> : index
        %40 = util.assume.int %33<umin = 0, umax = 2048> : index
        %collapsed = tensor.collapse_shape %34 [[0], [1, 2]] : tensor<16x128x16xf32> into tensor<16x2048xf32>
        %expanded = tensor.expand_shape %collapsed [[0, 1], [2, 3, 4]] output_shape [1, 16, 8, 2, 128] : tensor<16x2048xf32> into tensor<1x16x8x2x128xf32>
        %extracted_slice = tensor.extract_slice %expanded[0, 0, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_10 = tensor.collapse_shape %extracted_slice [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %41 = tensor.empty() : tensor<16x128xf32>
        %42 = tensor.empty() : tensor<16xf32>
        %43 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 0, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %44 = linalg.fill ins(%cst_7 : f32) outs(%42 : tensor<16xf32>) -> tensor<16xf32>
        %45 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%43 : tensor<16x128xf32>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %in : f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %46 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_10, %45, %35 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %out: f32):
          %368 = arith.mulf %in_168, %cst_8 : f32
          %369 = arith.addf %368, %cst_9 : f32
          %370 = math.rsqrt %369 : f32
          %371 = arith.mulf %in, %370 : f32
          %372 = arith.mulf %371, %in_169 : f32
          linalg.yield %372 : f32
        } -> tensor<16x128xf32>
        %expanded_11 = tensor.expand_shape %46 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %47 = tensor.empty() : tensor<1x16x1x64x2x1xf32>
        %48 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%47 : tensor<1x16x1x64x2x1xf32>) {
        ^bb0(%out: f32):
          %368 = linalg.index 1 : index
          %369 = linalg.index 3 : index
          %370 = linalg.index 4 : index
          %371 = arith.subi %c1, %370 : index
          %extracted = tensor.extract %expanded_11[%c0, %368, %c0, %369, %371, %c0] : tensor<1x16x1x64x2x1xf32>
          %372 = arith.negf %extracted : f32
          %373 = arith.cmpi eq, %371, %c1 : index
          %374 = arith.select %373, %372, %extracted : f32
          linalg.yield %374 : f32
        } -> tensor<1x16x1x64x2x1xf32>
        %collapsed_12 = tensor.collapse_shape %48 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x64x2x1xf32> into tensor<16x128xf32>
        %49 = tensor.empty() : tensor<128xf32>
        %50 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %51 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%50 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %36[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %52 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%50 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %37[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %53 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%46, %51, %collapsed_12, %52 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %in_170: f32, %out: f32):
          %368 = arith.mulf %in_169, %in_170 : f32
          %369 = arith.mulf %in, %in_168 : f32
          %370 = arith.addf %369, %368 : f32
          linalg.yield %370 : f32
        } -> tensor<16x128xf32>
        %extracted_slice_13 = tensor.extract_slice %expanded[0, 1, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_14 = tensor.collapse_shape %extracted_slice_13 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %54 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 1, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %55 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%54 : tensor<16x128xf32>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %in : f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %56 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_14, %55, %35 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %out: f32):
          %368 = arith.mulf %in_168, %cst_8 : f32
          %369 = arith.addf %368, %cst_9 : f32
          %370 = math.rsqrt %369 : f32
          %371 = arith.mulf %in, %370 : f32
          %372 = arith.mulf %371, %in_169 : f32
          linalg.yield %372 : f32
        } -> tensor<16x128xf32>
        %expanded_15 = tensor.expand_shape %56 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %57 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%47 : tensor<1x16x1x64x2x1xf32>) {
        ^bb0(%out: f32):
          %368 = linalg.index 1 : index
          %369 = linalg.index 3 : index
          %370 = linalg.index 4 : index
          %371 = arith.subi %c1, %370 : index
          %extracted = tensor.extract %expanded_15[%c0, %368, %c0, %369, %371, %c0] : tensor<1x16x1x64x2x1xf32>
          %372 = arith.negf %extracted : f32
          %373 = arith.cmpi eq, %371, %c1 : index
          %374 = arith.select %373, %372, %extracted : f32
          linalg.yield %374 : f32
        } -> tensor<1x16x1x64x2x1xf32>
        %collapsed_16 = tensor.collapse_shape %57 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x64x2x1xf32> into tensor<16x128xf32>
        %58 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [1], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %59 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%58 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %36[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %60 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%58 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %37[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %61 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%56, %59, %collapsed_16, %60 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %in_170: f32, %out: f32):
          %368 = arith.mulf %in_169, %in_170 : f32
          %369 = arith.mulf %in, %in_168 : f32
          %370 = arith.addf %369, %368 : f32
          linalg.yield %370 : f32
        } -> tensor<16x128xf32>
        %extracted_slice_17 = tensor.extract_slice %expanded[0, 2, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_18 = tensor.collapse_shape %extracted_slice_17 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %62 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 2, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %63 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%62 : tensor<16x128xf32>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %in : f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %64 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_18, %63, %35 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %out: f32):
          %368 = arith.mulf %in_168, %cst_8 : f32
          %369 = arith.addf %368, %cst_9 : f32
          %370 = math.rsqrt %369 : f32
          %371 = arith.mulf %in, %370 : f32
          %372 = arith.mulf %371, %in_169 : f32
          linalg.yield %372 : f32
        } -> tensor<16x128xf32>
        %expanded_19 = tensor.expand_shape %64 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %65 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%47 : tensor<1x16x1x64x2x1xf32>) {
        ^bb0(%out: f32):
          %368 = linalg.index 1 : index
          %369 = linalg.index 3 : index
          %370 = linalg.index 4 : index
          %371 = arith.subi %c1, %370 : index
          %extracted = tensor.extract %expanded_19[%c0, %368, %c0, %369, %371, %c0] : tensor<1x16x1x64x2x1xf32>
          %372 = arith.negf %extracted : f32
          %373 = arith.cmpi eq, %371, %c1 : index
          %374 = arith.select %373, %372, %extracted : f32
          linalg.yield %374 : f32
        } -> tensor<1x16x1x64x2x1xf32>
        %collapsed_20 = tensor.collapse_shape %65 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x64x2x1xf32> into tensor<16x128xf32>
        %66 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [2], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %67 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%66 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %36[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %68 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%66 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %37[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %69 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%64, %67, %collapsed_20, %68 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %in_170: f32, %out: f32):
          %368 = arith.mulf %in_169, %in_170 : f32
          %369 = arith.mulf %in, %in_168 : f32
          %370 = arith.addf %369, %368 : f32
          linalg.yield %370 : f32
        } -> tensor<16x128xf32>
        %extracted_slice_21 = tensor.extract_slice %expanded[0, 3, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_22 = tensor.collapse_shape %extracted_slice_21 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %70 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 3, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %71 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%70 : tensor<16x128xf32>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %in : f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %72 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_22, %71, %35 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %out: f32):
          %368 = arith.mulf %in_168, %cst_8 : f32
          %369 = arith.addf %368, %cst_9 : f32
          %370 = math.rsqrt %369 : f32
          %371 = arith.mulf %in, %370 : f32
          %372 = arith.mulf %371, %in_169 : f32
          linalg.yield %372 : f32
        } -> tensor<16x128xf32>
        %expanded_23 = tensor.expand_shape %72 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %73 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%47 : tensor<1x16x1x64x2x1xf32>) {
        ^bb0(%out: f32):
          %368 = linalg.index 1 : index
          %369 = linalg.index 3 : index
          %370 = linalg.index 4 : index
          %371 = arith.subi %c1, %370 : index
          %extracted = tensor.extract %expanded_23[%c0, %368, %c0, %369, %371, %c0] : tensor<1x16x1x64x2x1xf32>
          %372 = arith.negf %extracted : f32
          %373 = arith.cmpi eq, %371, %c1 : index
          %374 = arith.select %373, %372, %extracted : f32
          linalg.yield %374 : f32
        } -> tensor<1x16x1x64x2x1xf32>
        %collapsed_24 = tensor.collapse_shape %73 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x64x2x1xf32> into tensor<16x128xf32>
        %74 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [3], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %75 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%74 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %36[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %76 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%74 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %37[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %77 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%72, %75, %collapsed_24, %76 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %in_170: f32, %out: f32):
          %368 = arith.mulf %in_169, %in_170 : f32
          %369 = arith.mulf %in, %in_168 : f32
          %370 = arith.addf %369, %368 : f32
          linalg.yield %370 : f32
        } -> tensor<16x128xf32>
        %extracted_slice_25 = tensor.extract_slice %expanded[0, 4, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_26 = tensor.collapse_shape %extracted_slice_25 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %78 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 4, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %79 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%78 : tensor<16x128xf32>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %in : f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %80 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_26, %79, %35 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %out: f32):
          %368 = arith.mulf %in_168, %cst_8 : f32
          %369 = arith.addf %368, %cst_9 : f32
          %370 = math.rsqrt %369 : f32
          %371 = arith.mulf %in, %370 : f32
          %372 = arith.mulf %371, %in_169 : f32
          linalg.yield %372 : f32
        } -> tensor<16x128xf32>
        %expanded_27 = tensor.expand_shape %80 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %81 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%47 : tensor<1x16x1x64x2x1xf32>) {
        ^bb0(%out: f32):
          %368 = linalg.index 1 : index
          %369 = linalg.index 3 : index
          %370 = linalg.index 4 : index
          %371 = arith.subi %c1, %370 : index
          %extracted = tensor.extract %expanded_27[%c0, %368, %c0, %369, %371, %c0] : tensor<1x16x1x64x2x1xf32>
          %372 = arith.negf %extracted : f32
          %373 = arith.cmpi eq, %371, %c1 : index
          %374 = arith.select %373, %372, %extracted : f32
          linalg.yield %374 : f32
        } -> tensor<1x16x1x64x2x1xf32>
        %collapsed_28 = tensor.collapse_shape %81 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x64x2x1xf32> into tensor<16x128xf32>
        %82 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [4], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %83 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%82 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %36[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %84 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%82 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %37[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %85 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%80, %83, %collapsed_28, %84 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %in_170: f32, %out: f32):
          %368 = arith.mulf %in_169, %in_170 : f32
          %369 = arith.mulf %in, %in_168 : f32
          %370 = arith.addf %369, %368 : f32
          linalg.yield %370 : f32
        } -> tensor<16x128xf32>
        %extracted_slice_29 = tensor.extract_slice %expanded[0, 5, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_30 = tensor.collapse_shape %extracted_slice_29 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %86 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 5, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %87 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%86 : tensor<16x128xf32>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %in : f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %88 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_30, %87, %35 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %out: f32):
          %368 = arith.mulf %in_168, %cst_8 : f32
          %369 = arith.addf %368, %cst_9 : f32
          %370 = math.rsqrt %369 : f32
          %371 = arith.mulf %in, %370 : f32
          %372 = arith.mulf %371, %in_169 : f32
          linalg.yield %372 : f32
        } -> tensor<16x128xf32>
        %expanded_31 = tensor.expand_shape %88 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %89 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%47 : tensor<1x16x1x64x2x1xf32>) {
        ^bb0(%out: f32):
          %368 = linalg.index 1 : index
          %369 = linalg.index 3 : index
          %370 = linalg.index 4 : index
          %371 = arith.subi %c1, %370 : index
          %extracted = tensor.extract %expanded_31[%c0, %368, %c0, %369, %371, %c0] : tensor<1x16x1x64x2x1xf32>
          %372 = arith.negf %extracted : f32
          %373 = arith.cmpi eq, %371, %c1 : index
          %374 = arith.select %373, %372, %extracted : f32
          linalg.yield %374 : f32
        } -> tensor<1x16x1x64x2x1xf32>
        %collapsed_32 = tensor.collapse_shape %89 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x64x2x1xf32> into tensor<16x128xf32>
        %90 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [5], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %91 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%90 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %36[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %92 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%90 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %37[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %93 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%88, %91, %collapsed_32, %92 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %in_170: f32, %out: f32):
          %368 = arith.mulf %in_169, %in_170 : f32
          %369 = arith.mulf %in, %in_168 : f32
          %370 = arith.addf %369, %368 : f32
          linalg.yield %370 : f32
        } -> tensor<16x128xf32>
        %extracted_slice_33 = tensor.extract_slice %expanded[0, 6, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_34 = tensor.collapse_shape %extracted_slice_33 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %94 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 6, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %95 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%94 : tensor<16x128xf32>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %in : f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %96 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_34, %95, %35 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %out: f32):
          %368 = arith.mulf %in_168, %cst_8 : f32
          %369 = arith.addf %368, %cst_9 : f32
          %370 = math.rsqrt %369 : f32
          %371 = arith.mulf %in, %370 : f32
          %372 = arith.mulf %371, %in_169 : f32
          linalg.yield %372 : f32
        } -> tensor<16x128xf32>
        %expanded_35 = tensor.expand_shape %96 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %97 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%47 : tensor<1x16x1x64x2x1xf32>) {
        ^bb0(%out: f32):
          %368 = linalg.index 1 : index
          %369 = linalg.index 3 : index
          %370 = linalg.index 4 : index
          %371 = arith.subi %c1, %370 : index
          %extracted = tensor.extract %expanded_35[%c0, %368, %c0, %369, %371, %c0] : tensor<1x16x1x64x2x1xf32>
          %372 = arith.negf %extracted : f32
          %373 = arith.cmpi eq, %371, %c1 : index
          %374 = arith.select %373, %372, %extracted : f32
          linalg.yield %374 : f32
        } -> tensor<1x16x1x64x2x1xf32>
        %collapsed_36 = tensor.collapse_shape %97 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x64x2x1xf32> into tensor<16x128xf32>
        %98 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [6], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %99 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%98 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %36[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %100 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%98 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %37[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %101 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%96, %99, %collapsed_36, %100 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %in_170: f32, %out: f32):
          %368 = arith.mulf %in_169, %in_170 : f32
          %369 = arith.mulf %in, %in_168 : f32
          %370 = arith.addf %369, %368 : f32
          linalg.yield %370 : f32
        } -> tensor<16x128xf32>
        %extracted_slice_37 = tensor.extract_slice %expanded[0, 7, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_38 = tensor.collapse_shape %extracted_slice_37 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %102 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 7, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %103 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%102 : tensor<16x128xf32>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %in : f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %104 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_38, %103, %35 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %out: f32):
          %368 = arith.mulf %in_168, %cst_8 : f32
          %369 = arith.addf %368, %cst_9 : f32
          %370 = math.rsqrt %369 : f32
          %371 = arith.mulf %in, %370 : f32
          %372 = arith.mulf %371, %in_169 : f32
          linalg.yield %372 : f32
        } -> tensor<16x128xf32>
        %expanded_39 = tensor.expand_shape %104 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %105 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%47 : tensor<1x16x1x64x2x1xf32>) {
        ^bb0(%out: f32):
          %368 = linalg.index 1 : index
          %369 = linalg.index 3 : index
          %370 = linalg.index 4 : index
          %371 = arith.subi %c1, %370 : index
          %extracted = tensor.extract %expanded_39[%c0, %368, %c0, %369, %371, %c0] : tensor<1x16x1x64x2x1xf32>
          %372 = arith.negf %extracted : f32
          %373 = arith.cmpi eq, %371, %c1 : index
          %374 = arith.select %373, %372, %extracted : f32
          linalg.yield %374 : f32
        } -> tensor<1x16x1x64x2x1xf32>
        %collapsed_40 = tensor.collapse_shape %105 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x64x2x1xf32> into tensor<16x128xf32>
        %106 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [7], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %107 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%106 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %36[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %108 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%106 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %37[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %109 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%104, %107, %collapsed_40, %108 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %in_170: f32, %out: f32):
          %368 = arith.mulf %in_169, %in_170 : f32
          %369 = arith.mulf %in, %in_168 : f32
          %370 = arith.addf %369, %368 : f32
          linalg.yield %370 : f32
        } -> tensor<16x128xf32>
        %extracted_slice_41 = tensor.extract_slice %expanded[0, 8, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_42 = tensor.collapse_shape %extracted_slice_41 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %110 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 8, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %111 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%110 : tensor<16x128xf32>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %in : f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %112 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_42, %111, %35 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %out: f32):
          %368 = arith.mulf %in_168, %cst_8 : f32
          %369 = arith.addf %368, %cst_9 : f32
          %370 = math.rsqrt %369 : f32
          %371 = arith.mulf %in, %370 : f32
          %372 = arith.mulf %371, %in_169 : f32
          linalg.yield %372 : f32
        } -> tensor<16x128xf32>
        %expanded_43 = tensor.expand_shape %112 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %113 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%47 : tensor<1x16x1x64x2x1xf32>) {
        ^bb0(%out: f32):
          %368 = linalg.index 1 : index
          %369 = linalg.index 3 : index
          %370 = linalg.index 4 : index
          %371 = arith.subi %c1, %370 : index
          %extracted = tensor.extract %expanded_43[%c0, %368, %c0, %369, %371, %c0] : tensor<1x16x1x64x2x1xf32>
          %372 = arith.negf %extracted : f32
          %373 = arith.cmpi eq, %371, %c1 : index
          %374 = arith.select %373, %372, %extracted : f32
          linalg.yield %374 : f32
        } -> tensor<1x16x1x64x2x1xf32>
        %collapsed_44 = tensor.collapse_shape %113 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x64x2x1xf32> into tensor<16x128xf32>
        %114 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [8], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %115 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%114 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %36[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %116 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%114 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %37[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %117 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%112, %115, %collapsed_44, %116 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %in_170: f32, %out: f32):
          %368 = arith.mulf %in_169, %in_170 : f32
          %369 = arith.mulf %in, %in_168 : f32
          %370 = arith.addf %369, %368 : f32
          linalg.yield %370 : f32
        } -> tensor<16x128xf32>
        %extracted_slice_45 = tensor.extract_slice %expanded[0, 9, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_46 = tensor.collapse_shape %extracted_slice_45 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %118 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 9, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %119 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%118 : tensor<16x128xf32>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %in : f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %120 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_46, %119, %35 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %out: f32):
          %368 = arith.mulf %in_168, %cst_8 : f32
          %369 = arith.addf %368, %cst_9 : f32
          %370 = math.rsqrt %369 : f32
          %371 = arith.mulf %in, %370 : f32
          %372 = arith.mulf %371, %in_169 : f32
          linalg.yield %372 : f32
        } -> tensor<16x128xf32>
        %expanded_47 = tensor.expand_shape %120 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %121 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%47 : tensor<1x16x1x64x2x1xf32>) {
        ^bb0(%out: f32):
          %368 = linalg.index 1 : index
          %369 = linalg.index 3 : index
          %370 = linalg.index 4 : index
          %371 = arith.subi %c1, %370 : index
          %extracted = tensor.extract %expanded_47[%c0, %368, %c0, %369, %371, %c0] : tensor<1x16x1x64x2x1xf32>
          %372 = arith.negf %extracted : f32
          %373 = arith.cmpi eq, %371, %c1 : index
          %374 = arith.select %373, %372, %extracted : f32
          linalg.yield %374 : f32
        } -> tensor<1x16x1x64x2x1xf32>
        %collapsed_48 = tensor.collapse_shape %121 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x64x2x1xf32> into tensor<16x128xf32>
        %122 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [9], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %123 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%122 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %36[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %124 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%122 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %37[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %125 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%120, %123, %collapsed_48, %124 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %in_170: f32, %out: f32):
          %368 = arith.mulf %in_169, %in_170 : f32
          %369 = arith.mulf %in, %in_168 : f32
          %370 = arith.addf %369, %368 : f32
          linalg.yield %370 : f32
        } -> tensor<16x128xf32>
        %extracted_slice_49 = tensor.extract_slice %expanded[0, 10, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_50 = tensor.collapse_shape %extracted_slice_49 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %126 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 10, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %127 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%126 : tensor<16x128xf32>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %in : f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %128 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_50, %127, %35 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %out: f32):
          %368 = arith.mulf %in_168, %cst_8 : f32
          %369 = arith.addf %368, %cst_9 : f32
          %370 = math.rsqrt %369 : f32
          %371 = arith.mulf %in, %370 : f32
          %372 = arith.mulf %371, %in_169 : f32
          linalg.yield %372 : f32
        } -> tensor<16x128xf32>
        %expanded_51 = tensor.expand_shape %128 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %129 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%47 : tensor<1x16x1x64x2x1xf32>) {
        ^bb0(%out: f32):
          %368 = linalg.index 1 : index
          %369 = linalg.index 3 : index
          %370 = linalg.index 4 : index
          %371 = arith.subi %c1, %370 : index
          %extracted = tensor.extract %expanded_51[%c0, %368, %c0, %369, %371, %c0] : tensor<1x16x1x64x2x1xf32>
          %372 = arith.negf %extracted : f32
          %373 = arith.cmpi eq, %371, %c1 : index
          %374 = arith.select %373, %372, %extracted : f32
          linalg.yield %374 : f32
        } -> tensor<1x16x1x64x2x1xf32>
        %collapsed_52 = tensor.collapse_shape %129 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x64x2x1xf32> into tensor<16x128xf32>
        %130 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [10], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %131 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%130 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %36[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %132 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%130 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %37[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %133 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%128, %131, %collapsed_52, %132 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %in_170: f32, %out: f32):
          %368 = arith.mulf %in_169, %in_170 : f32
          %369 = arith.mulf %in, %in_168 : f32
          %370 = arith.addf %369, %368 : f32
          linalg.yield %370 : f32
        } -> tensor<16x128xf32>
        %extracted_slice_53 = tensor.extract_slice %expanded[0, 11, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_54 = tensor.collapse_shape %extracted_slice_53 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %134 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 11, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %135 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%134 : tensor<16x128xf32>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %in : f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %136 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_54, %135, %35 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %out: f32):
          %368 = arith.mulf %in_168, %cst_8 : f32
          %369 = arith.addf %368, %cst_9 : f32
          %370 = math.rsqrt %369 : f32
          %371 = arith.mulf %in, %370 : f32
          %372 = arith.mulf %371, %in_169 : f32
          linalg.yield %372 : f32
        } -> tensor<16x128xf32>
        %expanded_55 = tensor.expand_shape %136 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %137 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%47 : tensor<1x16x1x64x2x1xf32>) {
        ^bb0(%out: f32):
          %368 = linalg.index 1 : index
          %369 = linalg.index 3 : index
          %370 = linalg.index 4 : index
          %371 = arith.subi %c1, %370 : index
          %extracted = tensor.extract %expanded_55[%c0, %368, %c0, %369, %371, %c0] : tensor<1x16x1x64x2x1xf32>
          %372 = arith.negf %extracted : f32
          %373 = arith.cmpi eq, %371, %c1 : index
          %374 = arith.select %373, %372, %extracted : f32
          linalg.yield %374 : f32
        } -> tensor<1x16x1x64x2x1xf32>
        %collapsed_56 = tensor.collapse_shape %137 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x64x2x1xf32> into tensor<16x128xf32>
        %138 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [11], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %139 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%138 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %36[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %140 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%138 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %37[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %141 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%136, %139, %collapsed_56, %140 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %in_170: f32, %out: f32):
          %368 = arith.mulf %in_169, %in_170 : f32
          %369 = arith.mulf %in, %in_168 : f32
          %370 = arith.addf %369, %368 : f32
          linalg.yield %370 : f32
        } -> tensor<16x128xf32>
        %extracted_slice_57 = tensor.extract_slice %expanded[0, 12, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_58 = tensor.collapse_shape %extracted_slice_57 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %142 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 12, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %143 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%142 : tensor<16x128xf32>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %in : f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %144 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_58, %143, %35 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %out: f32):
          %368 = arith.mulf %in_168, %cst_8 : f32
          %369 = arith.addf %368, %cst_9 : f32
          %370 = math.rsqrt %369 : f32
          %371 = arith.mulf %in, %370 : f32
          %372 = arith.mulf %371, %in_169 : f32
          linalg.yield %372 : f32
        } -> tensor<16x128xf32>
        %expanded_59 = tensor.expand_shape %144 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %145 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%47 : tensor<1x16x1x64x2x1xf32>) {
        ^bb0(%out: f32):
          %368 = linalg.index 1 : index
          %369 = linalg.index 3 : index
          %370 = linalg.index 4 : index
          %371 = arith.subi %c1, %370 : index
          %extracted = tensor.extract %expanded_59[%c0, %368, %c0, %369, %371, %c0] : tensor<1x16x1x64x2x1xf32>
          %372 = arith.negf %extracted : f32
          %373 = arith.cmpi eq, %371, %c1 : index
          %374 = arith.select %373, %372, %extracted : f32
          linalg.yield %374 : f32
        } -> tensor<1x16x1x64x2x1xf32>
        %collapsed_60 = tensor.collapse_shape %145 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x64x2x1xf32> into tensor<16x128xf32>
        %146 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [12], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %147 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%146 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %36[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %148 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%146 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %37[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %149 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%144, %147, %collapsed_60, %148 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %in_170: f32, %out: f32):
          %368 = arith.mulf %in_169, %in_170 : f32
          %369 = arith.mulf %in, %in_168 : f32
          %370 = arith.addf %369, %368 : f32
          linalg.yield %370 : f32
        } -> tensor<16x128xf32>
        %extracted_slice_61 = tensor.extract_slice %expanded[0, 13, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_62 = tensor.collapse_shape %extracted_slice_61 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %150 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 13, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %151 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%150 : tensor<16x128xf32>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %in : f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %152 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_62, %151, %35 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %out: f32):
          %368 = arith.mulf %in_168, %cst_8 : f32
          %369 = arith.addf %368, %cst_9 : f32
          %370 = math.rsqrt %369 : f32
          %371 = arith.mulf %in, %370 : f32
          %372 = arith.mulf %371, %in_169 : f32
          linalg.yield %372 : f32
        } -> tensor<16x128xf32>
        %expanded_63 = tensor.expand_shape %152 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %153 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%47 : tensor<1x16x1x64x2x1xf32>) {
        ^bb0(%out: f32):
          %368 = linalg.index 1 : index
          %369 = linalg.index 3 : index
          %370 = linalg.index 4 : index
          %371 = arith.subi %c1, %370 : index
          %extracted = tensor.extract %expanded_63[%c0, %368, %c0, %369, %371, %c0] : tensor<1x16x1x64x2x1xf32>
          %372 = arith.negf %extracted : f32
          %373 = arith.cmpi eq, %371, %c1 : index
          %374 = arith.select %373, %372, %extracted : f32
          linalg.yield %374 : f32
        } -> tensor<1x16x1x64x2x1xf32>
        %collapsed_64 = tensor.collapse_shape %153 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x64x2x1xf32> into tensor<16x128xf32>
        %154 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [13], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %155 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%154 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %36[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %156 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%154 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %37[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %157 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%152, %155, %collapsed_64, %156 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %in_170: f32, %out: f32):
          %368 = arith.mulf %in_169, %in_170 : f32
          %369 = arith.mulf %in, %in_168 : f32
          %370 = arith.addf %369, %368 : f32
          linalg.yield %370 : f32
        } -> tensor<16x128xf32>
        %extracted_slice_65 = tensor.extract_slice %expanded[0, 14, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_66 = tensor.collapse_shape %extracted_slice_65 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %158 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 14, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %159 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%158 : tensor<16x128xf32>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %in : f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %160 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_66, %159, %35 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %out: f32):
          %368 = arith.mulf %in_168, %cst_8 : f32
          %369 = arith.addf %368, %cst_9 : f32
          %370 = math.rsqrt %369 : f32
          %371 = arith.mulf %in, %370 : f32
          %372 = arith.mulf %371, %in_169 : f32
          linalg.yield %372 : f32
        } -> tensor<16x128xf32>
        %expanded_67 = tensor.expand_shape %160 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %161 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%47 : tensor<1x16x1x64x2x1xf32>) {
        ^bb0(%out: f32):
          %368 = linalg.index 1 : index
          %369 = linalg.index 3 : index
          %370 = linalg.index 4 : index
          %371 = arith.subi %c1, %370 : index
          %extracted = tensor.extract %expanded_67[%c0, %368, %c0, %369, %371, %c0] : tensor<1x16x1x64x2x1xf32>
          %372 = arith.negf %extracted : f32
          %373 = arith.cmpi eq, %371, %c1 : index
          %374 = arith.select %373, %372, %extracted : f32
          linalg.yield %374 : f32
        } -> tensor<1x16x1x64x2x1xf32>
        %collapsed_68 = tensor.collapse_shape %161 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x64x2x1xf32> into tensor<16x128xf32>
        %162 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [14], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %163 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%162 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %36[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %164 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%162 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %37[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %165 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%160, %163, %collapsed_68, %164 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %in_170: f32, %out: f32):
          %368 = arith.mulf %in_169, %in_170 : f32
          %369 = arith.mulf %in, %in_168 : f32
          %370 = arith.addf %369, %368 : f32
          linalg.yield %370 : f32
        } -> tensor<16x128xf32>
        %extracted_slice_69 = tensor.extract_slice %expanded[0, 15, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_70 = tensor.collapse_shape %extracted_slice_69 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %166 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 15, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %167 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%166 : tensor<16x128xf32>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %in : f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %168 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_70, %167, %35 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %out: f32):
          %368 = arith.mulf %in_168, %cst_8 : f32
          %369 = arith.addf %368, %cst_9 : f32
          %370 = math.rsqrt %369 : f32
          %371 = arith.mulf %in, %370 : f32
          %372 = arith.mulf %371, %in_169 : f32
          linalg.yield %372 : f32
        } -> tensor<16x128xf32>
        %expanded_71 = tensor.expand_shape %168 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %169 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%47 : tensor<1x16x1x64x2x1xf32>) {
        ^bb0(%out: f32):
          %368 = linalg.index 1 : index
          %369 = linalg.index 3 : index
          %370 = linalg.index 4 : index
          %371 = arith.subi %c1, %370 : index
          %extracted = tensor.extract %expanded_71[%c0, %368, %c0, %369, %371, %c0] : tensor<1x16x1x64x2x1xf32>
          %372 = arith.negf %extracted : f32
          %373 = arith.cmpi eq, %371, %c1 : index
          %374 = arith.select %373, %372, %extracted : f32
          linalg.yield %374 : f32
        } -> tensor<1x16x1x64x2x1xf32>
        %collapsed_72 = tensor.collapse_shape %169 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x64x2x1xf32> into tensor<16x128xf32>
        %170 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [15], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %171 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%170 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %36[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %172 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%170 : tensor<i64>) outs(%49 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %368 = arith.index_cast %in : i64 to index
          %369 = linalg.index 0 : index
          %extracted = tensor.extract %37[%368, %369] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %173 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%168, %171, %collapsed_72, %172 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>) outs(%41 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_168: f32, %in_169: f32, %in_170: f32, %out: f32):
          %368 = arith.mulf %in_169, %in_170 : f32
          %369 = arith.mulf %in, %in_168 : f32
          %370 = arith.addf %369, %368 : f32
          linalg.yield %370 : f32
        } -> tensor<16x128xf32>
        %174 = linalg.fill ins(%cst_5 : f32) outs(%42 : tensor<16xf32>) -> tensor<16xf32>
        %175 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%53 : tensor<16x128xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = math.absf %in : f32
          %369 = arith.maximumf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %176 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%175 : tensor<16xf32>) outs(%42 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %cst_6 : f32
          linalg.yield %368 : f32
        } -> tensor<16xf32>
        %expanded_73 = tensor.expand_shape %176 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %177 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%61 : tensor<16x128xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = math.absf %in : f32
          %369 = arith.maximumf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %178 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%177 : tensor<16xf32>) outs(%42 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %cst_6 : f32
          linalg.yield %368 : f32
        } -> tensor<16xf32>
        %expanded_74 = tensor.expand_shape %178 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %179 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%69 : tensor<16x128xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = math.absf %in : f32
          %369 = arith.maximumf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %180 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%179 : tensor<16xf32>) outs(%42 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %cst_6 : f32
          linalg.yield %368 : f32
        } -> tensor<16xf32>
        %expanded_75 = tensor.expand_shape %180 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %181 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%77 : tensor<16x128xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = math.absf %in : f32
          %369 = arith.maximumf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %182 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%181 : tensor<16xf32>) outs(%42 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %cst_6 : f32
          linalg.yield %368 : f32
        } -> tensor<16xf32>
        %expanded_76 = tensor.expand_shape %182 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %183 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%85 : tensor<16x128xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = math.absf %in : f32
          %369 = arith.maximumf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %184 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%183 : tensor<16xf32>) outs(%42 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %cst_6 : f32
          linalg.yield %368 : f32
        } -> tensor<16xf32>
        %expanded_77 = tensor.expand_shape %184 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %185 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%93 : tensor<16x128xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = math.absf %in : f32
          %369 = arith.maximumf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %186 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%185 : tensor<16xf32>) outs(%42 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %cst_6 : f32
          linalg.yield %368 : f32
        } -> tensor<16xf32>
        %expanded_78 = tensor.expand_shape %186 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %187 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%101 : tensor<16x128xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = math.absf %in : f32
          %369 = arith.maximumf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %188 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%187 : tensor<16xf32>) outs(%42 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %cst_6 : f32
          linalg.yield %368 : f32
        } -> tensor<16xf32>
        %expanded_79 = tensor.expand_shape %188 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %189 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%109 : tensor<16x128xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = math.absf %in : f32
          %369 = arith.maximumf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %190 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%189 : tensor<16xf32>) outs(%42 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %cst_6 : f32
          linalg.yield %368 : f32
        } -> tensor<16xf32>
        %expanded_80 = tensor.expand_shape %190 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %191 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%117 : tensor<16x128xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = math.absf %in : f32
          %369 = arith.maximumf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %192 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%191 : tensor<16xf32>) outs(%42 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %cst_6 : f32
          linalg.yield %368 : f32
        } -> tensor<16xf32>
        %expanded_81 = tensor.expand_shape %192 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %193 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%125 : tensor<16x128xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = math.absf %in : f32
          %369 = arith.maximumf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %194 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%193 : tensor<16xf32>) outs(%42 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %cst_6 : f32
          linalg.yield %368 : f32
        } -> tensor<16xf32>
        %expanded_82 = tensor.expand_shape %194 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %195 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%133 : tensor<16x128xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = math.absf %in : f32
          %369 = arith.maximumf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %196 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%195 : tensor<16xf32>) outs(%42 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %cst_6 : f32
          linalg.yield %368 : f32
        } -> tensor<16xf32>
        %expanded_83 = tensor.expand_shape %196 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %197 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%141 : tensor<16x128xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = math.absf %in : f32
          %369 = arith.maximumf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %198 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%197 : tensor<16xf32>) outs(%42 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %cst_6 : f32
          linalg.yield %368 : f32
        } -> tensor<16xf32>
        %expanded_84 = tensor.expand_shape %198 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %199 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%149 : tensor<16x128xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = math.absf %in : f32
          %369 = arith.maximumf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %200 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%199 : tensor<16xf32>) outs(%42 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %cst_6 : f32
          linalg.yield %368 : f32
        } -> tensor<16xf32>
        %expanded_85 = tensor.expand_shape %200 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %201 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%157 : tensor<16x128xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = math.absf %in : f32
          %369 = arith.maximumf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %202 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%201 : tensor<16xf32>) outs(%42 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %cst_6 : f32
          linalg.yield %368 : f32
        } -> tensor<16xf32>
        %expanded_86 = tensor.expand_shape %202 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %203 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%165 : tensor<16x128xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = math.absf %in : f32
          %369 = arith.maximumf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %204 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%203 : tensor<16xf32>) outs(%42 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %cst_6 : f32
          linalg.yield %368 : f32
        } -> tensor<16xf32>
        %expanded_87 = tensor.expand_shape %204 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %205 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%173 : tensor<16x128xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = math.absf %in : f32
          %369 = arith.maximumf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %206 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%205 : tensor<16xf32>) outs(%42 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %368 = arith.mulf %in, %cst_6 : f32
          linalg.yield %368 : f32
        } -> tensor<16xf32>
        %expanded_88 = tensor.expand_shape %206 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %207 = tensor.empty() : tensor<16x128xi32>
        %208 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%53, %176 : tensor<16x128xf32>, tensor<16xf32>) outs(%207 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_168: f32, %out: i32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %in, %368 : f32
          %370 = arith.cmpf une, %369, %369 : f32
          %371 = arith.select %370, %cst_7, %369 : f32
          %372 = arith.cmpf oeq, %371, %cst_0 : f32
          %373 = arith.select %372, %cst_1, %371 : f32
          %374 = arith.cmpf oeq, %373, %cst_5 : f32
          %375 = arith.select %374, %cst_2, %373 : f32
          %376 = math.roundeven %375 : f32
          %377 = arith.cmpf ult, %376, %cst_3 : f32
          %378 = arith.select %377, %cst_3, %376 : f32
          %379 = arith.cmpf ugt, %378, %cst_4 : f32
          %380 = arith.select %379, %cst_4, %378 : f32
          %381 = arith.fptosi %380 : f32 to i8
          %382 = arith.extsi %381 : i8 to i32
          linalg.yield %382 : i32
        } -> tensor<16x128xi32>
        %expanded_89 = tensor.expand_shape %208 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %209 = tensor.empty(%38) : tensor<8x2x?x16xf32>
        %210 = tensor.empty(%38) : tensor<8x2x?x16xi32>
        %211 = tensor.empty(%38) : tensor<8x?x128x16xi32>
        %212 = iree_tensor_ext.dispatch.tensor.load %28, offsets = [0, 1, 0, 0], sizes = [8, %38, 128, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x130x128x16xi8>> -> tensor<8x?x128x16xi8>
        %213 = linalg.fill ins(%c0_i32 : i32) outs(%210 : tensor<8x2x?x16xi32>) -> tensor<8x2x?x16xi32>
        %214 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%212 : tensor<8x?x128x16xi8>) outs(%211 : tensor<8x?x128x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %368 = arith.extsi %in : i8 to i32
          linalg.yield %368 : i32
        } -> tensor<8x?x128x16xi32>
        %215 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%expanded_89, %214 : tensor<8x2x128xi32>, tensor<8x?x128x16xi32>) outs(%213 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x?x16xi32>
        %216 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%215, %expanded_73 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%209 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.sitofp %in : i32 to f32
          %369 = arith.mulf %368, %in_168 : f32
          %370 = arith.mulf %369, %19 : f32
          linalg.yield %370 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_90 = tensor.collapse_shape %216 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %217 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%50, %collapsed_90 : tensor<i64>, tensor<16x?xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_168: f32, %out: f32):
          %368 = linalg.index 1 : index
          %369 = arith.index_cast %368 : index to i64
          %370 = arith.cmpi sle, %369, %in : i64
          %371 = arith.select %370, %in_168, %cst_5 : f32
          %372 = arith.maximumf %371, %out : f32
          linalg.yield %372 : f32
        } -> tensor<16xf32>
        %218 = tensor.empty(%39) : tensor<16x?xi8>
        %219 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%50, %collapsed_90, %217 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%218 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_168: f32, %in_169: f32, %out: i8):
          %368 = linalg.index 1 : index
          %369 = arith.remsi %368, %c16 : index
          %370 = arith.divsi %368, %c16 : index
          %371 = arith.subf %in_168, %in_169 : f32
          %372 = math.exp %371 : f32
          %373 = arith.muli %370, %c16 overflow<nsw> : index
          %374 = arith.addi %369, %373 : index
          %375 = arith.index_cast %374 : index to i64
          %376 = arith.cmpi sle, %375, %in : i64
          %377 = arith.select %376, %372, %cst_7 : f32
          %378 = arith.mulf %377, %cst_4 : f32
          %379 = arith.cmpf une, %378, %378 : f32
          %380 = arith.select %379, %cst_7, %378 : f32
          %381 = arith.cmpf oeq, %380, %cst_0 : f32
          %382 = arith.select %381, %cst_1, %380 : f32
          %383 = arith.cmpf oeq, %382, %cst_5 : f32
          %384 = arith.select %383, %cst_2, %382 : f32
          %385 = math.roundeven %384 : f32
          %386 = arith.cmpf ult, %385, %cst_3 : f32
          %387 = arith.select %386, %cst_3, %385 : f32
          %388 = arith.cmpf ugt, %387, %cst_4 : f32
          %389 = arith.select %388, %cst_4, %387 : f32
          %390 = arith.fptosi %389 : f32 to i8
          linalg.yield %390 : i8
        } -> tensor<16x?xi8>
        %220 = arith.muli %38, %c16 overflow<nsw> : index
        %expanded_91 = tensor.expand_shape %219 [[0, 1], [2]] output_shape [8, 2, %220] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %221 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%219 : tensor<16x?xi8>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %368 = arith.sitofp %in : i8 to f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %expanded_92 = tensor.expand_shape %221 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %222 = tensor.empty() : tensor<8x2x8x16xf32>
        %223 = tensor.empty() : tensor<8x2x8x16xi32>
        %224 = tensor.empty(%40) : tensor<8x8x?x16xi32>
        %225 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [0, 0, 0, 0], sizes = [8, 8, %40, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x8x2064x16xi8>> -> tensor<8x8x?x16xi8>
        %226 = tensor.empty(%39) : tensor<8x2x?xi32>
        %227 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%225 : tensor<8x8x?x16xi8>) outs(%224 : tensor<8x8x?x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %368 = arith.extsi %in : i8 to i32
          linalg.yield %368 : i32
        } -> tensor<8x8x?x16xi32>
        %228 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_91 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %368 = arith.extsi %in : i8 to i32
          linalg.yield %368 : i32
        } -> tensor<8x2x?xi32>
        %229 = linalg.fill ins(%c0_i32 : i32) outs(%223 : tensor<8x2x8x16xi32>) -> tensor<8x2x8x16xi32>
        %230 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%228, %227 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%229 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x8x16xi32>
        %231 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%230, %expanded_92 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %368, %cst_4 : f32
          %370 = arith.sitofp %in : i32 to f32
          %371 = arith.mulf %370, %369 : f32
          %372 = arith.mulf %371, %20 : f32
          linalg.yield %372 : f32
        } -> tensor<8x2x8x16xf32>
        %232 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%61, %178 : tensor<16x128xf32>, tensor<16xf32>) outs(%207 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_168: f32, %out: i32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %in, %368 : f32
          %370 = arith.cmpf une, %369, %369 : f32
          %371 = arith.select %370, %cst_7, %369 : f32
          %372 = arith.cmpf oeq, %371, %cst_0 : f32
          %373 = arith.select %372, %cst_1, %371 : f32
          %374 = arith.cmpf oeq, %373, %cst_5 : f32
          %375 = arith.select %374, %cst_2, %373 : f32
          %376 = math.roundeven %375 : f32
          %377 = arith.cmpf ult, %376, %cst_3 : f32
          %378 = arith.select %377, %cst_3, %376 : f32
          %379 = arith.cmpf ugt, %378, %cst_4 : f32
          %380 = arith.select %379, %cst_4, %378 : f32
          %381 = arith.fptosi %380 : f32 to i8
          %382 = arith.extsi %381 : i8 to i32
          linalg.yield %382 : i32
        } -> tensor<16x128xi32>
        %expanded_93 = tensor.expand_shape %232 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %233 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%expanded_93, %214 : tensor<8x2x128xi32>, tensor<8x?x128x16xi32>) outs(%213 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x?x16xi32>
        %234 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%233, %expanded_74 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%209 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.sitofp %in : i32 to f32
          %369 = arith.mulf %368, %in_168 : f32
          %370 = arith.mulf %369, %19 : f32
          linalg.yield %370 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_94 = tensor.collapse_shape %234 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %235 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%58, %collapsed_94 : tensor<i64>, tensor<16x?xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_168: f32, %out: f32):
          %368 = linalg.index 1 : index
          %369 = arith.index_cast %368 : index to i64
          %370 = arith.cmpi sle, %369, %in : i64
          %371 = arith.select %370, %in_168, %cst_5 : f32
          %372 = arith.maximumf %371, %out : f32
          linalg.yield %372 : f32
        } -> tensor<16xf32>
        %236 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%58, %collapsed_94, %235 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%218 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_168: f32, %in_169: f32, %out: i8):
          %368 = linalg.index 1 : index
          %369 = arith.remsi %368, %c16 : index
          %370 = arith.divsi %368, %c16 : index
          %371 = arith.subf %in_168, %in_169 : f32
          %372 = math.exp %371 : f32
          %373 = arith.muli %370, %c16 overflow<nsw> : index
          %374 = arith.addi %369, %373 : index
          %375 = arith.index_cast %374 : index to i64
          %376 = arith.cmpi sle, %375, %in : i64
          %377 = arith.select %376, %372, %cst_7 : f32
          %378 = arith.mulf %377, %cst_4 : f32
          %379 = arith.cmpf une, %378, %378 : f32
          %380 = arith.select %379, %cst_7, %378 : f32
          %381 = arith.cmpf oeq, %380, %cst_0 : f32
          %382 = arith.select %381, %cst_1, %380 : f32
          %383 = arith.cmpf oeq, %382, %cst_5 : f32
          %384 = arith.select %383, %cst_2, %382 : f32
          %385 = math.roundeven %384 : f32
          %386 = arith.cmpf ult, %385, %cst_3 : f32
          %387 = arith.select %386, %cst_3, %385 : f32
          %388 = arith.cmpf ugt, %387, %cst_4 : f32
          %389 = arith.select %388, %cst_4, %387 : f32
          %390 = arith.fptosi %389 : f32 to i8
          linalg.yield %390 : i8
        } -> tensor<16x?xi8>
        %expanded_95 = tensor.expand_shape %236 [[0, 1], [2]] output_shape [8, 2, %220] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %237 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%236 : tensor<16x?xi8>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %368 = arith.sitofp %in : i8 to f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %expanded_96 = tensor.expand_shape %237 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %238 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_95 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %368 = arith.extsi %in : i8 to i32
          linalg.yield %368 : i32
        } -> tensor<8x2x?xi32>
        %239 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%238, %227 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%229 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x8x16xi32>
        %240 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%239, %expanded_96 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %368, %cst_4 : f32
          %370 = arith.sitofp %in : i32 to f32
          %371 = arith.mulf %370, %369 : f32
          %372 = arith.mulf %371, %20 : f32
          linalg.yield %372 : f32
        } -> tensor<8x2x8x16xf32>
        %241 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%69, %180 : tensor<16x128xf32>, tensor<16xf32>) outs(%207 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_168: f32, %out: i32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %in, %368 : f32
          %370 = arith.cmpf une, %369, %369 : f32
          %371 = arith.select %370, %cst_7, %369 : f32
          %372 = arith.cmpf oeq, %371, %cst_0 : f32
          %373 = arith.select %372, %cst_1, %371 : f32
          %374 = arith.cmpf oeq, %373, %cst_5 : f32
          %375 = arith.select %374, %cst_2, %373 : f32
          %376 = math.roundeven %375 : f32
          %377 = arith.cmpf ult, %376, %cst_3 : f32
          %378 = arith.select %377, %cst_3, %376 : f32
          %379 = arith.cmpf ugt, %378, %cst_4 : f32
          %380 = arith.select %379, %cst_4, %378 : f32
          %381 = arith.fptosi %380 : f32 to i8
          %382 = arith.extsi %381 : i8 to i32
          linalg.yield %382 : i32
        } -> tensor<16x128xi32>
        %expanded_97 = tensor.expand_shape %241 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %242 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%expanded_97, %214 : tensor<8x2x128xi32>, tensor<8x?x128x16xi32>) outs(%213 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x?x16xi32>
        %243 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%242, %expanded_75 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%209 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.sitofp %in : i32 to f32
          %369 = arith.mulf %368, %in_168 : f32
          %370 = arith.mulf %369, %19 : f32
          linalg.yield %370 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_98 = tensor.collapse_shape %243 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %244 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%66, %collapsed_98 : tensor<i64>, tensor<16x?xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_168: f32, %out: f32):
          %368 = linalg.index 1 : index
          %369 = arith.index_cast %368 : index to i64
          %370 = arith.cmpi sle, %369, %in : i64
          %371 = arith.select %370, %in_168, %cst_5 : f32
          %372 = arith.maximumf %371, %out : f32
          linalg.yield %372 : f32
        } -> tensor<16xf32>
        %245 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%66, %collapsed_98, %244 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%218 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_168: f32, %in_169: f32, %out: i8):
          %368 = linalg.index 1 : index
          %369 = arith.remsi %368, %c16 : index
          %370 = arith.divsi %368, %c16 : index
          %371 = arith.subf %in_168, %in_169 : f32
          %372 = math.exp %371 : f32
          %373 = arith.muli %370, %c16 overflow<nsw> : index
          %374 = arith.addi %369, %373 : index
          %375 = arith.index_cast %374 : index to i64
          %376 = arith.cmpi sle, %375, %in : i64
          %377 = arith.select %376, %372, %cst_7 : f32
          %378 = arith.mulf %377, %cst_4 : f32
          %379 = arith.cmpf une, %378, %378 : f32
          %380 = arith.select %379, %cst_7, %378 : f32
          %381 = arith.cmpf oeq, %380, %cst_0 : f32
          %382 = arith.select %381, %cst_1, %380 : f32
          %383 = arith.cmpf oeq, %382, %cst_5 : f32
          %384 = arith.select %383, %cst_2, %382 : f32
          %385 = math.roundeven %384 : f32
          %386 = arith.cmpf ult, %385, %cst_3 : f32
          %387 = arith.select %386, %cst_3, %385 : f32
          %388 = arith.cmpf ugt, %387, %cst_4 : f32
          %389 = arith.select %388, %cst_4, %387 : f32
          %390 = arith.fptosi %389 : f32 to i8
          linalg.yield %390 : i8
        } -> tensor<16x?xi8>
        %expanded_99 = tensor.expand_shape %245 [[0, 1], [2]] output_shape [8, 2, %220] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %246 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%245 : tensor<16x?xi8>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %368 = arith.sitofp %in : i8 to f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %expanded_100 = tensor.expand_shape %246 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %247 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_99 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %368 = arith.extsi %in : i8 to i32
          linalg.yield %368 : i32
        } -> tensor<8x2x?xi32>
        %248 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%247, %227 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%229 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x8x16xi32>
        %249 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%248, %expanded_100 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %368, %cst_4 : f32
          %370 = arith.sitofp %in : i32 to f32
          %371 = arith.mulf %370, %369 : f32
          %372 = arith.mulf %371, %20 : f32
          linalg.yield %372 : f32
        } -> tensor<8x2x8x16xf32>
        %250 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%77, %182 : tensor<16x128xf32>, tensor<16xf32>) outs(%207 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_168: f32, %out: i32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %in, %368 : f32
          %370 = arith.cmpf une, %369, %369 : f32
          %371 = arith.select %370, %cst_7, %369 : f32
          %372 = arith.cmpf oeq, %371, %cst_0 : f32
          %373 = arith.select %372, %cst_1, %371 : f32
          %374 = arith.cmpf oeq, %373, %cst_5 : f32
          %375 = arith.select %374, %cst_2, %373 : f32
          %376 = math.roundeven %375 : f32
          %377 = arith.cmpf ult, %376, %cst_3 : f32
          %378 = arith.select %377, %cst_3, %376 : f32
          %379 = arith.cmpf ugt, %378, %cst_4 : f32
          %380 = arith.select %379, %cst_4, %378 : f32
          %381 = arith.fptosi %380 : f32 to i8
          %382 = arith.extsi %381 : i8 to i32
          linalg.yield %382 : i32
        } -> tensor<16x128xi32>
        %expanded_101 = tensor.expand_shape %250 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %251 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%expanded_101, %214 : tensor<8x2x128xi32>, tensor<8x?x128x16xi32>) outs(%213 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x?x16xi32>
        %252 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%251, %expanded_76 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%209 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.sitofp %in : i32 to f32
          %369 = arith.mulf %368, %in_168 : f32
          %370 = arith.mulf %369, %19 : f32
          linalg.yield %370 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_102 = tensor.collapse_shape %252 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %253 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%74, %collapsed_102 : tensor<i64>, tensor<16x?xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_168: f32, %out: f32):
          %368 = linalg.index 1 : index
          %369 = arith.index_cast %368 : index to i64
          %370 = arith.cmpi sle, %369, %in : i64
          %371 = arith.select %370, %in_168, %cst_5 : f32
          %372 = arith.maximumf %371, %out : f32
          linalg.yield %372 : f32
        } -> tensor<16xf32>
        %254 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%74, %collapsed_102, %253 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%218 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_168: f32, %in_169: f32, %out: i8):
          %368 = linalg.index 1 : index
          %369 = arith.remsi %368, %c16 : index
          %370 = arith.divsi %368, %c16 : index
          %371 = arith.subf %in_168, %in_169 : f32
          %372 = math.exp %371 : f32
          %373 = arith.muli %370, %c16 overflow<nsw> : index
          %374 = arith.addi %369, %373 : index
          %375 = arith.index_cast %374 : index to i64
          %376 = arith.cmpi sle, %375, %in : i64
          %377 = arith.select %376, %372, %cst_7 : f32
          %378 = arith.mulf %377, %cst_4 : f32
          %379 = arith.cmpf une, %378, %378 : f32
          %380 = arith.select %379, %cst_7, %378 : f32
          %381 = arith.cmpf oeq, %380, %cst_0 : f32
          %382 = arith.select %381, %cst_1, %380 : f32
          %383 = arith.cmpf oeq, %382, %cst_5 : f32
          %384 = arith.select %383, %cst_2, %382 : f32
          %385 = math.roundeven %384 : f32
          %386 = arith.cmpf ult, %385, %cst_3 : f32
          %387 = arith.select %386, %cst_3, %385 : f32
          %388 = arith.cmpf ugt, %387, %cst_4 : f32
          %389 = arith.select %388, %cst_4, %387 : f32
          %390 = arith.fptosi %389 : f32 to i8
          linalg.yield %390 : i8
        } -> tensor<16x?xi8>
        %expanded_103 = tensor.expand_shape %254 [[0, 1], [2]] output_shape [8, 2, %220] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %255 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%254 : tensor<16x?xi8>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %368 = arith.sitofp %in : i8 to f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %expanded_104 = tensor.expand_shape %255 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %256 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_103 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %368 = arith.extsi %in : i8 to i32
          linalg.yield %368 : i32
        } -> tensor<8x2x?xi32>
        %257 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%256, %227 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%229 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x8x16xi32>
        %258 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%257, %expanded_104 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %368, %cst_4 : f32
          %370 = arith.sitofp %in : i32 to f32
          %371 = arith.mulf %370, %369 : f32
          %372 = arith.mulf %371, %20 : f32
          linalg.yield %372 : f32
        } -> tensor<8x2x8x16xf32>
        %259 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%85, %184 : tensor<16x128xf32>, tensor<16xf32>) outs(%207 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_168: f32, %out: i32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %in, %368 : f32
          %370 = arith.cmpf une, %369, %369 : f32
          %371 = arith.select %370, %cst_7, %369 : f32
          %372 = arith.cmpf oeq, %371, %cst_0 : f32
          %373 = arith.select %372, %cst_1, %371 : f32
          %374 = arith.cmpf oeq, %373, %cst_5 : f32
          %375 = arith.select %374, %cst_2, %373 : f32
          %376 = math.roundeven %375 : f32
          %377 = arith.cmpf ult, %376, %cst_3 : f32
          %378 = arith.select %377, %cst_3, %376 : f32
          %379 = arith.cmpf ugt, %378, %cst_4 : f32
          %380 = arith.select %379, %cst_4, %378 : f32
          %381 = arith.fptosi %380 : f32 to i8
          %382 = arith.extsi %381 : i8 to i32
          linalg.yield %382 : i32
        } -> tensor<16x128xi32>
        %expanded_105 = tensor.expand_shape %259 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %260 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%expanded_105, %214 : tensor<8x2x128xi32>, tensor<8x?x128x16xi32>) outs(%213 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x?x16xi32>
        %261 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%260, %expanded_77 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%209 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.sitofp %in : i32 to f32
          %369 = arith.mulf %368, %in_168 : f32
          %370 = arith.mulf %369, %19 : f32
          linalg.yield %370 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_106 = tensor.collapse_shape %261 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %262 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%82, %collapsed_106 : tensor<i64>, tensor<16x?xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_168: f32, %out: f32):
          %368 = linalg.index 1 : index
          %369 = arith.index_cast %368 : index to i64
          %370 = arith.cmpi sle, %369, %in : i64
          %371 = arith.select %370, %in_168, %cst_5 : f32
          %372 = arith.maximumf %371, %out : f32
          linalg.yield %372 : f32
        } -> tensor<16xf32>
        %263 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%82, %collapsed_106, %262 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%218 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_168: f32, %in_169: f32, %out: i8):
          %368 = linalg.index 1 : index
          %369 = arith.remsi %368, %c16 : index
          %370 = arith.divsi %368, %c16 : index
          %371 = arith.subf %in_168, %in_169 : f32
          %372 = math.exp %371 : f32
          %373 = arith.muli %370, %c16 overflow<nsw> : index
          %374 = arith.addi %369, %373 : index
          %375 = arith.index_cast %374 : index to i64
          %376 = arith.cmpi sle, %375, %in : i64
          %377 = arith.select %376, %372, %cst_7 : f32
          %378 = arith.mulf %377, %cst_4 : f32
          %379 = arith.cmpf une, %378, %378 : f32
          %380 = arith.select %379, %cst_7, %378 : f32
          %381 = arith.cmpf oeq, %380, %cst_0 : f32
          %382 = arith.select %381, %cst_1, %380 : f32
          %383 = arith.cmpf oeq, %382, %cst_5 : f32
          %384 = arith.select %383, %cst_2, %382 : f32
          %385 = math.roundeven %384 : f32
          %386 = arith.cmpf ult, %385, %cst_3 : f32
          %387 = arith.select %386, %cst_3, %385 : f32
          %388 = arith.cmpf ugt, %387, %cst_4 : f32
          %389 = arith.select %388, %cst_4, %387 : f32
          %390 = arith.fptosi %389 : f32 to i8
          linalg.yield %390 : i8
        } -> tensor<16x?xi8>
        %expanded_107 = tensor.expand_shape %263 [[0, 1], [2]] output_shape [8, 2, %220] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %264 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%263 : tensor<16x?xi8>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %368 = arith.sitofp %in : i8 to f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %expanded_108 = tensor.expand_shape %264 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %265 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_107 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %368 = arith.extsi %in : i8 to i32
          linalg.yield %368 : i32
        } -> tensor<8x2x?xi32>
        %266 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%265, %227 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%229 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x8x16xi32>
        %267 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%266, %expanded_108 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %368, %cst_4 : f32
          %370 = arith.sitofp %in : i32 to f32
          %371 = arith.mulf %370, %369 : f32
          %372 = arith.mulf %371, %20 : f32
          linalg.yield %372 : f32
        } -> tensor<8x2x8x16xf32>
        %268 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%93, %186 : tensor<16x128xf32>, tensor<16xf32>) outs(%207 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_168: f32, %out: i32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %in, %368 : f32
          %370 = arith.cmpf une, %369, %369 : f32
          %371 = arith.select %370, %cst_7, %369 : f32
          %372 = arith.cmpf oeq, %371, %cst_0 : f32
          %373 = arith.select %372, %cst_1, %371 : f32
          %374 = arith.cmpf oeq, %373, %cst_5 : f32
          %375 = arith.select %374, %cst_2, %373 : f32
          %376 = math.roundeven %375 : f32
          %377 = arith.cmpf ult, %376, %cst_3 : f32
          %378 = arith.select %377, %cst_3, %376 : f32
          %379 = arith.cmpf ugt, %378, %cst_4 : f32
          %380 = arith.select %379, %cst_4, %378 : f32
          %381 = arith.fptosi %380 : f32 to i8
          %382 = arith.extsi %381 : i8 to i32
          linalg.yield %382 : i32
        } -> tensor<16x128xi32>
        %expanded_109 = tensor.expand_shape %268 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %269 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%expanded_109, %214 : tensor<8x2x128xi32>, tensor<8x?x128x16xi32>) outs(%213 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x?x16xi32>
        %270 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%269, %expanded_78 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%209 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.sitofp %in : i32 to f32
          %369 = arith.mulf %368, %in_168 : f32
          %370 = arith.mulf %369, %19 : f32
          linalg.yield %370 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_110 = tensor.collapse_shape %270 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %271 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%90, %collapsed_110 : tensor<i64>, tensor<16x?xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_168: f32, %out: f32):
          %368 = linalg.index 1 : index
          %369 = arith.index_cast %368 : index to i64
          %370 = arith.cmpi sle, %369, %in : i64
          %371 = arith.select %370, %in_168, %cst_5 : f32
          %372 = arith.maximumf %371, %out : f32
          linalg.yield %372 : f32
        } -> tensor<16xf32>
        %272 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%90, %collapsed_110, %271 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%218 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_168: f32, %in_169: f32, %out: i8):
          %368 = linalg.index 1 : index
          %369 = arith.remsi %368, %c16 : index
          %370 = arith.divsi %368, %c16 : index
          %371 = arith.subf %in_168, %in_169 : f32
          %372 = math.exp %371 : f32
          %373 = arith.muli %370, %c16 overflow<nsw> : index
          %374 = arith.addi %369, %373 : index
          %375 = arith.index_cast %374 : index to i64
          %376 = arith.cmpi sle, %375, %in : i64
          %377 = arith.select %376, %372, %cst_7 : f32
          %378 = arith.mulf %377, %cst_4 : f32
          %379 = arith.cmpf une, %378, %378 : f32
          %380 = arith.select %379, %cst_7, %378 : f32
          %381 = arith.cmpf oeq, %380, %cst_0 : f32
          %382 = arith.select %381, %cst_1, %380 : f32
          %383 = arith.cmpf oeq, %382, %cst_5 : f32
          %384 = arith.select %383, %cst_2, %382 : f32
          %385 = math.roundeven %384 : f32
          %386 = arith.cmpf ult, %385, %cst_3 : f32
          %387 = arith.select %386, %cst_3, %385 : f32
          %388 = arith.cmpf ugt, %387, %cst_4 : f32
          %389 = arith.select %388, %cst_4, %387 : f32
          %390 = arith.fptosi %389 : f32 to i8
          linalg.yield %390 : i8
        } -> tensor<16x?xi8>
        %expanded_111 = tensor.expand_shape %272 [[0, 1], [2]] output_shape [8, 2, %220] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %273 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%272 : tensor<16x?xi8>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %368 = arith.sitofp %in : i8 to f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %expanded_112 = tensor.expand_shape %273 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %274 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_111 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %368 = arith.extsi %in : i8 to i32
          linalg.yield %368 : i32
        } -> tensor<8x2x?xi32>
        %275 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%274, %227 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%229 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x8x16xi32>
        %276 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%275, %expanded_112 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %368, %cst_4 : f32
          %370 = arith.sitofp %in : i32 to f32
          %371 = arith.mulf %370, %369 : f32
          %372 = arith.mulf %371, %20 : f32
          linalg.yield %372 : f32
        } -> tensor<8x2x8x16xf32>
        %277 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%101, %188 : tensor<16x128xf32>, tensor<16xf32>) outs(%207 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_168: f32, %out: i32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %in, %368 : f32
          %370 = arith.cmpf une, %369, %369 : f32
          %371 = arith.select %370, %cst_7, %369 : f32
          %372 = arith.cmpf oeq, %371, %cst_0 : f32
          %373 = arith.select %372, %cst_1, %371 : f32
          %374 = arith.cmpf oeq, %373, %cst_5 : f32
          %375 = arith.select %374, %cst_2, %373 : f32
          %376 = math.roundeven %375 : f32
          %377 = arith.cmpf ult, %376, %cst_3 : f32
          %378 = arith.select %377, %cst_3, %376 : f32
          %379 = arith.cmpf ugt, %378, %cst_4 : f32
          %380 = arith.select %379, %cst_4, %378 : f32
          %381 = arith.fptosi %380 : f32 to i8
          %382 = arith.extsi %381 : i8 to i32
          linalg.yield %382 : i32
        } -> tensor<16x128xi32>
        %expanded_113 = tensor.expand_shape %277 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %278 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%expanded_113, %214 : tensor<8x2x128xi32>, tensor<8x?x128x16xi32>) outs(%213 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x?x16xi32>
        %279 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%278, %expanded_79 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%209 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.sitofp %in : i32 to f32
          %369 = arith.mulf %368, %in_168 : f32
          %370 = arith.mulf %369, %19 : f32
          linalg.yield %370 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_114 = tensor.collapse_shape %279 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %280 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%98, %collapsed_114 : tensor<i64>, tensor<16x?xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_168: f32, %out: f32):
          %368 = linalg.index 1 : index
          %369 = arith.index_cast %368 : index to i64
          %370 = arith.cmpi sle, %369, %in : i64
          %371 = arith.select %370, %in_168, %cst_5 : f32
          %372 = arith.maximumf %371, %out : f32
          linalg.yield %372 : f32
        } -> tensor<16xf32>
        %281 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%98, %collapsed_114, %280 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%218 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_168: f32, %in_169: f32, %out: i8):
          %368 = linalg.index 1 : index
          %369 = arith.remsi %368, %c16 : index
          %370 = arith.divsi %368, %c16 : index
          %371 = arith.subf %in_168, %in_169 : f32
          %372 = math.exp %371 : f32
          %373 = arith.muli %370, %c16 overflow<nsw> : index
          %374 = arith.addi %369, %373 : index
          %375 = arith.index_cast %374 : index to i64
          %376 = arith.cmpi sle, %375, %in : i64
          %377 = arith.select %376, %372, %cst_7 : f32
          %378 = arith.mulf %377, %cst_4 : f32
          %379 = arith.cmpf une, %378, %378 : f32
          %380 = arith.select %379, %cst_7, %378 : f32
          %381 = arith.cmpf oeq, %380, %cst_0 : f32
          %382 = arith.select %381, %cst_1, %380 : f32
          %383 = arith.cmpf oeq, %382, %cst_5 : f32
          %384 = arith.select %383, %cst_2, %382 : f32
          %385 = math.roundeven %384 : f32
          %386 = arith.cmpf ult, %385, %cst_3 : f32
          %387 = arith.select %386, %cst_3, %385 : f32
          %388 = arith.cmpf ugt, %387, %cst_4 : f32
          %389 = arith.select %388, %cst_4, %387 : f32
          %390 = arith.fptosi %389 : f32 to i8
          linalg.yield %390 : i8
        } -> tensor<16x?xi8>
        %expanded_115 = tensor.expand_shape %281 [[0, 1], [2]] output_shape [8, 2, %220] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %282 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%281 : tensor<16x?xi8>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %368 = arith.sitofp %in : i8 to f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %expanded_116 = tensor.expand_shape %282 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %283 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_115 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %368 = arith.extsi %in : i8 to i32
          linalg.yield %368 : i32
        } -> tensor<8x2x?xi32>
        %284 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%283, %227 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%229 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x8x16xi32>
        %285 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%284, %expanded_116 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %368, %cst_4 : f32
          %370 = arith.sitofp %in : i32 to f32
          %371 = arith.mulf %370, %369 : f32
          %372 = arith.mulf %371, %20 : f32
          linalg.yield %372 : f32
        } -> tensor<8x2x8x16xf32>
        %286 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%109, %190 : tensor<16x128xf32>, tensor<16xf32>) outs(%207 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_168: f32, %out: i32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %in, %368 : f32
          %370 = arith.cmpf une, %369, %369 : f32
          %371 = arith.select %370, %cst_7, %369 : f32
          %372 = arith.cmpf oeq, %371, %cst_0 : f32
          %373 = arith.select %372, %cst_1, %371 : f32
          %374 = arith.cmpf oeq, %373, %cst_5 : f32
          %375 = arith.select %374, %cst_2, %373 : f32
          %376 = math.roundeven %375 : f32
          %377 = arith.cmpf ult, %376, %cst_3 : f32
          %378 = arith.select %377, %cst_3, %376 : f32
          %379 = arith.cmpf ugt, %378, %cst_4 : f32
          %380 = arith.select %379, %cst_4, %378 : f32
          %381 = arith.fptosi %380 : f32 to i8
          %382 = arith.extsi %381 : i8 to i32
          linalg.yield %382 : i32
        } -> tensor<16x128xi32>
        %expanded_117 = tensor.expand_shape %286 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %287 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%expanded_117, %214 : tensor<8x2x128xi32>, tensor<8x?x128x16xi32>) outs(%213 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x?x16xi32>
        %288 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%287, %expanded_80 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%209 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.sitofp %in : i32 to f32
          %369 = arith.mulf %368, %in_168 : f32
          %370 = arith.mulf %369, %19 : f32
          linalg.yield %370 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_118 = tensor.collapse_shape %288 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %289 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%106, %collapsed_118 : tensor<i64>, tensor<16x?xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_168: f32, %out: f32):
          %368 = linalg.index 1 : index
          %369 = arith.index_cast %368 : index to i64
          %370 = arith.cmpi sle, %369, %in : i64
          %371 = arith.select %370, %in_168, %cst_5 : f32
          %372 = arith.maximumf %371, %out : f32
          linalg.yield %372 : f32
        } -> tensor<16xf32>
        %290 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%106, %collapsed_118, %289 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%218 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_168: f32, %in_169: f32, %out: i8):
          %368 = linalg.index 1 : index
          %369 = arith.remsi %368, %c16 : index
          %370 = arith.divsi %368, %c16 : index
          %371 = arith.subf %in_168, %in_169 : f32
          %372 = math.exp %371 : f32
          %373 = arith.muli %370, %c16 overflow<nsw> : index
          %374 = arith.addi %369, %373 : index
          %375 = arith.index_cast %374 : index to i64
          %376 = arith.cmpi sle, %375, %in : i64
          %377 = arith.select %376, %372, %cst_7 : f32
          %378 = arith.mulf %377, %cst_4 : f32
          %379 = arith.cmpf une, %378, %378 : f32
          %380 = arith.select %379, %cst_7, %378 : f32
          %381 = arith.cmpf oeq, %380, %cst_0 : f32
          %382 = arith.select %381, %cst_1, %380 : f32
          %383 = arith.cmpf oeq, %382, %cst_5 : f32
          %384 = arith.select %383, %cst_2, %382 : f32
          %385 = math.roundeven %384 : f32
          %386 = arith.cmpf ult, %385, %cst_3 : f32
          %387 = arith.select %386, %cst_3, %385 : f32
          %388 = arith.cmpf ugt, %387, %cst_4 : f32
          %389 = arith.select %388, %cst_4, %387 : f32
          %390 = arith.fptosi %389 : f32 to i8
          linalg.yield %390 : i8
        } -> tensor<16x?xi8>
        %expanded_119 = tensor.expand_shape %290 [[0, 1], [2]] output_shape [8, 2, %220] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %291 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%290 : tensor<16x?xi8>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %368 = arith.sitofp %in : i8 to f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %expanded_120 = tensor.expand_shape %291 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %292 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_119 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %368 = arith.extsi %in : i8 to i32
          linalg.yield %368 : i32
        } -> tensor<8x2x?xi32>
        %293 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%292, %227 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%229 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x8x16xi32>
        %294 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%293, %expanded_120 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %368, %cst_4 : f32
          %370 = arith.sitofp %in : i32 to f32
          %371 = arith.mulf %370, %369 : f32
          %372 = arith.mulf %371, %20 : f32
          linalg.yield %372 : f32
        } -> tensor<8x2x8x16xf32>
        %295 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%117, %192 : tensor<16x128xf32>, tensor<16xf32>) outs(%207 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_168: f32, %out: i32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %in, %368 : f32
          %370 = arith.cmpf une, %369, %369 : f32
          %371 = arith.select %370, %cst_7, %369 : f32
          %372 = arith.cmpf oeq, %371, %cst_0 : f32
          %373 = arith.select %372, %cst_1, %371 : f32
          %374 = arith.cmpf oeq, %373, %cst_5 : f32
          %375 = arith.select %374, %cst_2, %373 : f32
          %376 = math.roundeven %375 : f32
          %377 = arith.cmpf ult, %376, %cst_3 : f32
          %378 = arith.select %377, %cst_3, %376 : f32
          %379 = arith.cmpf ugt, %378, %cst_4 : f32
          %380 = arith.select %379, %cst_4, %378 : f32
          %381 = arith.fptosi %380 : f32 to i8
          %382 = arith.extsi %381 : i8 to i32
          linalg.yield %382 : i32
        } -> tensor<16x128xi32>
        %expanded_121 = tensor.expand_shape %295 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %296 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%expanded_121, %214 : tensor<8x2x128xi32>, tensor<8x?x128x16xi32>) outs(%213 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x?x16xi32>
        %297 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%296, %expanded_81 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%209 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.sitofp %in : i32 to f32
          %369 = arith.mulf %368, %in_168 : f32
          %370 = arith.mulf %369, %19 : f32
          linalg.yield %370 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_122 = tensor.collapse_shape %297 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %298 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%114, %collapsed_122 : tensor<i64>, tensor<16x?xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_168: f32, %out: f32):
          %368 = linalg.index 1 : index
          %369 = arith.index_cast %368 : index to i64
          %370 = arith.cmpi sle, %369, %in : i64
          %371 = arith.select %370, %in_168, %cst_5 : f32
          %372 = arith.maximumf %371, %out : f32
          linalg.yield %372 : f32
        } -> tensor<16xf32>
        %299 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%114, %collapsed_122, %298 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%218 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_168: f32, %in_169: f32, %out: i8):
          %368 = linalg.index 1 : index
          %369 = arith.remsi %368, %c16 : index
          %370 = arith.divsi %368, %c16 : index
          %371 = arith.subf %in_168, %in_169 : f32
          %372 = math.exp %371 : f32
          %373 = arith.muli %370, %c16 overflow<nsw> : index
          %374 = arith.addi %369, %373 : index
          %375 = arith.index_cast %374 : index to i64
          %376 = arith.cmpi sle, %375, %in : i64
          %377 = arith.select %376, %372, %cst_7 : f32
          %378 = arith.mulf %377, %cst_4 : f32
          %379 = arith.cmpf une, %378, %378 : f32
          %380 = arith.select %379, %cst_7, %378 : f32
          %381 = arith.cmpf oeq, %380, %cst_0 : f32
          %382 = arith.select %381, %cst_1, %380 : f32
          %383 = arith.cmpf oeq, %382, %cst_5 : f32
          %384 = arith.select %383, %cst_2, %382 : f32
          %385 = math.roundeven %384 : f32
          %386 = arith.cmpf ult, %385, %cst_3 : f32
          %387 = arith.select %386, %cst_3, %385 : f32
          %388 = arith.cmpf ugt, %387, %cst_4 : f32
          %389 = arith.select %388, %cst_4, %387 : f32
          %390 = arith.fptosi %389 : f32 to i8
          linalg.yield %390 : i8
        } -> tensor<16x?xi8>
        %expanded_123 = tensor.expand_shape %299 [[0, 1], [2]] output_shape [8, 2, %220] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %300 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%299 : tensor<16x?xi8>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %368 = arith.sitofp %in : i8 to f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %expanded_124 = tensor.expand_shape %300 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %301 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_123 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %368 = arith.extsi %in : i8 to i32
          linalg.yield %368 : i32
        } -> tensor<8x2x?xi32>
        %302 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%301, %227 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%229 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x8x16xi32>
        %303 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%302, %expanded_124 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %368, %cst_4 : f32
          %370 = arith.sitofp %in : i32 to f32
          %371 = arith.mulf %370, %369 : f32
          %372 = arith.mulf %371, %20 : f32
          linalg.yield %372 : f32
        } -> tensor<8x2x8x16xf32>
        %304 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%125, %194 : tensor<16x128xf32>, tensor<16xf32>) outs(%207 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_168: f32, %out: i32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %in, %368 : f32
          %370 = arith.cmpf une, %369, %369 : f32
          %371 = arith.select %370, %cst_7, %369 : f32
          %372 = arith.cmpf oeq, %371, %cst_0 : f32
          %373 = arith.select %372, %cst_1, %371 : f32
          %374 = arith.cmpf oeq, %373, %cst_5 : f32
          %375 = arith.select %374, %cst_2, %373 : f32
          %376 = math.roundeven %375 : f32
          %377 = arith.cmpf ult, %376, %cst_3 : f32
          %378 = arith.select %377, %cst_3, %376 : f32
          %379 = arith.cmpf ugt, %378, %cst_4 : f32
          %380 = arith.select %379, %cst_4, %378 : f32
          %381 = arith.fptosi %380 : f32 to i8
          %382 = arith.extsi %381 : i8 to i32
          linalg.yield %382 : i32
        } -> tensor<16x128xi32>
        %expanded_125 = tensor.expand_shape %304 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %305 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%expanded_125, %214 : tensor<8x2x128xi32>, tensor<8x?x128x16xi32>) outs(%213 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x?x16xi32>
        %306 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%305, %expanded_82 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%209 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.sitofp %in : i32 to f32
          %369 = arith.mulf %368, %in_168 : f32
          %370 = arith.mulf %369, %19 : f32
          linalg.yield %370 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_126 = tensor.collapse_shape %306 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %307 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%122, %collapsed_126 : tensor<i64>, tensor<16x?xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_168: f32, %out: f32):
          %368 = linalg.index 1 : index
          %369 = arith.index_cast %368 : index to i64
          %370 = arith.cmpi sle, %369, %in : i64
          %371 = arith.select %370, %in_168, %cst_5 : f32
          %372 = arith.maximumf %371, %out : f32
          linalg.yield %372 : f32
        } -> tensor<16xf32>
        %308 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%122, %collapsed_126, %307 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%218 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_168: f32, %in_169: f32, %out: i8):
          %368 = linalg.index 1 : index
          %369 = arith.remsi %368, %c16 : index
          %370 = arith.divsi %368, %c16 : index
          %371 = arith.subf %in_168, %in_169 : f32
          %372 = math.exp %371 : f32
          %373 = arith.muli %370, %c16 overflow<nsw> : index
          %374 = arith.addi %369, %373 : index
          %375 = arith.index_cast %374 : index to i64
          %376 = arith.cmpi sle, %375, %in : i64
          %377 = arith.select %376, %372, %cst_7 : f32
          %378 = arith.mulf %377, %cst_4 : f32
          %379 = arith.cmpf une, %378, %378 : f32
          %380 = arith.select %379, %cst_7, %378 : f32
          %381 = arith.cmpf oeq, %380, %cst_0 : f32
          %382 = arith.select %381, %cst_1, %380 : f32
          %383 = arith.cmpf oeq, %382, %cst_5 : f32
          %384 = arith.select %383, %cst_2, %382 : f32
          %385 = math.roundeven %384 : f32
          %386 = arith.cmpf ult, %385, %cst_3 : f32
          %387 = arith.select %386, %cst_3, %385 : f32
          %388 = arith.cmpf ugt, %387, %cst_4 : f32
          %389 = arith.select %388, %cst_4, %387 : f32
          %390 = arith.fptosi %389 : f32 to i8
          linalg.yield %390 : i8
        } -> tensor<16x?xi8>
        %expanded_127 = tensor.expand_shape %308 [[0, 1], [2]] output_shape [8, 2, %220] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %309 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%308 : tensor<16x?xi8>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %368 = arith.sitofp %in : i8 to f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %expanded_128 = tensor.expand_shape %309 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %310 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_127 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %368 = arith.extsi %in : i8 to i32
          linalg.yield %368 : i32
        } -> tensor<8x2x?xi32>
        %311 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%310, %227 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%229 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x8x16xi32>
        %312 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%311, %expanded_128 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %368, %cst_4 : f32
          %370 = arith.sitofp %in : i32 to f32
          %371 = arith.mulf %370, %369 : f32
          %372 = arith.mulf %371, %20 : f32
          linalg.yield %372 : f32
        } -> tensor<8x2x8x16xf32>
        %313 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%133, %196 : tensor<16x128xf32>, tensor<16xf32>) outs(%207 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_168: f32, %out: i32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %in, %368 : f32
          %370 = arith.cmpf une, %369, %369 : f32
          %371 = arith.select %370, %cst_7, %369 : f32
          %372 = arith.cmpf oeq, %371, %cst_0 : f32
          %373 = arith.select %372, %cst_1, %371 : f32
          %374 = arith.cmpf oeq, %373, %cst_5 : f32
          %375 = arith.select %374, %cst_2, %373 : f32
          %376 = math.roundeven %375 : f32
          %377 = arith.cmpf ult, %376, %cst_3 : f32
          %378 = arith.select %377, %cst_3, %376 : f32
          %379 = arith.cmpf ugt, %378, %cst_4 : f32
          %380 = arith.select %379, %cst_4, %378 : f32
          %381 = arith.fptosi %380 : f32 to i8
          %382 = arith.extsi %381 : i8 to i32
          linalg.yield %382 : i32
        } -> tensor<16x128xi32>
        %expanded_129 = tensor.expand_shape %313 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %314 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%expanded_129, %214 : tensor<8x2x128xi32>, tensor<8x?x128x16xi32>) outs(%213 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x?x16xi32>
        %315 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%314, %expanded_83 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%209 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.sitofp %in : i32 to f32
          %369 = arith.mulf %368, %in_168 : f32
          %370 = arith.mulf %369, %19 : f32
          linalg.yield %370 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_130 = tensor.collapse_shape %315 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %316 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%130, %collapsed_130 : tensor<i64>, tensor<16x?xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_168: f32, %out: f32):
          %368 = linalg.index 1 : index
          %369 = arith.index_cast %368 : index to i64
          %370 = arith.cmpi sle, %369, %in : i64
          %371 = arith.select %370, %in_168, %cst_5 : f32
          %372 = arith.maximumf %371, %out : f32
          linalg.yield %372 : f32
        } -> tensor<16xf32>
        %317 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%130, %collapsed_130, %316 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%218 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_168: f32, %in_169: f32, %out: i8):
          %368 = linalg.index 1 : index
          %369 = arith.remsi %368, %c16 : index
          %370 = arith.divsi %368, %c16 : index
          %371 = arith.subf %in_168, %in_169 : f32
          %372 = math.exp %371 : f32
          %373 = arith.muli %370, %c16 overflow<nsw> : index
          %374 = arith.addi %369, %373 : index
          %375 = arith.index_cast %374 : index to i64
          %376 = arith.cmpi sle, %375, %in : i64
          %377 = arith.select %376, %372, %cst_7 : f32
          %378 = arith.mulf %377, %cst_4 : f32
          %379 = arith.cmpf une, %378, %378 : f32
          %380 = arith.select %379, %cst_7, %378 : f32
          %381 = arith.cmpf oeq, %380, %cst_0 : f32
          %382 = arith.select %381, %cst_1, %380 : f32
          %383 = arith.cmpf oeq, %382, %cst_5 : f32
          %384 = arith.select %383, %cst_2, %382 : f32
          %385 = math.roundeven %384 : f32
          %386 = arith.cmpf ult, %385, %cst_3 : f32
          %387 = arith.select %386, %cst_3, %385 : f32
          %388 = arith.cmpf ugt, %387, %cst_4 : f32
          %389 = arith.select %388, %cst_4, %387 : f32
          %390 = arith.fptosi %389 : f32 to i8
          linalg.yield %390 : i8
        } -> tensor<16x?xi8>
        %expanded_131 = tensor.expand_shape %317 [[0, 1], [2]] output_shape [8, 2, %220] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %318 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%317 : tensor<16x?xi8>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %368 = arith.sitofp %in : i8 to f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %expanded_132 = tensor.expand_shape %318 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %319 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_131 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %368 = arith.extsi %in : i8 to i32
          linalg.yield %368 : i32
        } -> tensor<8x2x?xi32>
        %320 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%319, %227 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%229 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x8x16xi32>
        %321 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%320, %expanded_132 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %368, %cst_4 : f32
          %370 = arith.sitofp %in : i32 to f32
          %371 = arith.mulf %370, %369 : f32
          %372 = arith.mulf %371, %20 : f32
          linalg.yield %372 : f32
        } -> tensor<8x2x8x16xf32>
        %322 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%141, %198 : tensor<16x128xf32>, tensor<16xf32>) outs(%207 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_168: f32, %out: i32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %in, %368 : f32
          %370 = arith.cmpf une, %369, %369 : f32
          %371 = arith.select %370, %cst_7, %369 : f32
          %372 = arith.cmpf oeq, %371, %cst_0 : f32
          %373 = arith.select %372, %cst_1, %371 : f32
          %374 = arith.cmpf oeq, %373, %cst_5 : f32
          %375 = arith.select %374, %cst_2, %373 : f32
          %376 = math.roundeven %375 : f32
          %377 = arith.cmpf ult, %376, %cst_3 : f32
          %378 = arith.select %377, %cst_3, %376 : f32
          %379 = arith.cmpf ugt, %378, %cst_4 : f32
          %380 = arith.select %379, %cst_4, %378 : f32
          %381 = arith.fptosi %380 : f32 to i8
          %382 = arith.extsi %381 : i8 to i32
          linalg.yield %382 : i32
        } -> tensor<16x128xi32>
        %expanded_133 = tensor.expand_shape %322 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %323 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%expanded_133, %214 : tensor<8x2x128xi32>, tensor<8x?x128x16xi32>) outs(%213 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x?x16xi32>
        %324 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%323, %expanded_84 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%209 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.sitofp %in : i32 to f32
          %369 = arith.mulf %368, %in_168 : f32
          %370 = arith.mulf %369, %19 : f32
          linalg.yield %370 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_134 = tensor.collapse_shape %324 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %325 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%138, %collapsed_134 : tensor<i64>, tensor<16x?xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_168: f32, %out: f32):
          %368 = linalg.index 1 : index
          %369 = arith.index_cast %368 : index to i64
          %370 = arith.cmpi sle, %369, %in : i64
          %371 = arith.select %370, %in_168, %cst_5 : f32
          %372 = arith.maximumf %371, %out : f32
          linalg.yield %372 : f32
        } -> tensor<16xf32>
        %326 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%138, %collapsed_134, %325 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%218 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_168: f32, %in_169: f32, %out: i8):
          %368 = linalg.index 1 : index
          %369 = arith.remsi %368, %c16 : index
          %370 = arith.divsi %368, %c16 : index
          %371 = arith.subf %in_168, %in_169 : f32
          %372 = math.exp %371 : f32
          %373 = arith.muli %370, %c16 overflow<nsw> : index
          %374 = arith.addi %369, %373 : index
          %375 = arith.index_cast %374 : index to i64
          %376 = arith.cmpi sle, %375, %in : i64
          %377 = arith.select %376, %372, %cst_7 : f32
          %378 = arith.mulf %377, %cst_4 : f32
          %379 = arith.cmpf une, %378, %378 : f32
          %380 = arith.select %379, %cst_7, %378 : f32
          %381 = arith.cmpf oeq, %380, %cst_0 : f32
          %382 = arith.select %381, %cst_1, %380 : f32
          %383 = arith.cmpf oeq, %382, %cst_5 : f32
          %384 = arith.select %383, %cst_2, %382 : f32
          %385 = math.roundeven %384 : f32
          %386 = arith.cmpf ult, %385, %cst_3 : f32
          %387 = arith.select %386, %cst_3, %385 : f32
          %388 = arith.cmpf ugt, %387, %cst_4 : f32
          %389 = arith.select %388, %cst_4, %387 : f32
          %390 = arith.fptosi %389 : f32 to i8
          linalg.yield %390 : i8
        } -> tensor<16x?xi8>
        %expanded_135 = tensor.expand_shape %326 [[0, 1], [2]] output_shape [8, 2, %220] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %327 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%326 : tensor<16x?xi8>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %368 = arith.sitofp %in : i8 to f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %expanded_136 = tensor.expand_shape %327 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %328 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_135 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %368 = arith.extsi %in : i8 to i32
          linalg.yield %368 : i32
        } -> tensor<8x2x?xi32>
        %329 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%328, %227 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%229 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x8x16xi32>
        %330 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%329, %expanded_136 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %368, %cst_4 : f32
          %370 = arith.sitofp %in : i32 to f32
          %371 = arith.mulf %370, %369 : f32
          %372 = arith.mulf %371, %20 : f32
          linalg.yield %372 : f32
        } -> tensor<8x2x8x16xf32>
        %331 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%149, %200 : tensor<16x128xf32>, tensor<16xf32>) outs(%207 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_168: f32, %out: i32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %in, %368 : f32
          %370 = arith.cmpf une, %369, %369 : f32
          %371 = arith.select %370, %cst_7, %369 : f32
          %372 = arith.cmpf oeq, %371, %cst_0 : f32
          %373 = arith.select %372, %cst_1, %371 : f32
          %374 = arith.cmpf oeq, %373, %cst_5 : f32
          %375 = arith.select %374, %cst_2, %373 : f32
          %376 = math.roundeven %375 : f32
          %377 = arith.cmpf ult, %376, %cst_3 : f32
          %378 = arith.select %377, %cst_3, %376 : f32
          %379 = arith.cmpf ugt, %378, %cst_4 : f32
          %380 = arith.select %379, %cst_4, %378 : f32
          %381 = arith.fptosi %380 : f32 to i8
          %382 = arith.extsi %381 : i8 to i32
          linalg.yield %382 : i32
        } -> tensor<16x128xi32>
        %expanded_137 = tensor.expand_shape %331 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %332 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%expanded_137, %214 : tensor<8x2x128xi32>, tensor<8x?x128x16xi32>) outs(%213 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x?x16xi32>
        %333 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%332, %expanded_85 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%209 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.sitofp %in : i32 to f32
          %369 = arith.mulf %368, %in_168 : f32
          %370 = arith.mulf %369, %19 : f32
          linalg.yield %370 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_138 = tensor.collapse_shape %333 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %334 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%146, %collapsed_138 : tensor<i64>, tensor<16x?xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_168: f32, %out: f32):
          %368 = linalg.index 1 : index
          %369 = arith.index_cast %368 : index to i64
          %370 = arith.cmpi sle, %369, %in : i64
          %371 = arith.select %370, %in_168, %cst_5 : f32
          %372 = arith.maximumf %371, %out : f32
          linalg.yield %372 : f32
        } -> tensor<16xf32>
        %335 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%146, %collapsed_138, %334 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%218 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_168: f32, %in_169: f32, %out: i8):
          %368 = linalg.index 1 : index
          %369 = arith.remsi %368, %c16 : index
          %370 = arith.divsi %368, %c16 : index
          %371 = arith.subf %in_168, %in_169 : f32
          %372 = math.exp %371 : f32
          %373 = arith.muli %370, %c16 overflow<nsw> : index
          %374 = arith.addi %369, %373 : index
          %375 = arith.index_cast %374 : index to i64
          %376 = arith.cmpi sle, %375, %in : i64
          %377 = arith.select %376, %372, %cst_7 : f32
          %378 = arith.mulf %377, %cst_4 : f32
          %379 = arith.cmpf une, %378, %378 : f32
          %380 = arith.select %379, %cst_7, %378 : f32
          %381 = arith.cmpf oeq, %380, %cst_0 : f32
          %382 = arith.select %381, %cst_1, %380 : f32
          %383 = arith.cmpf oeq, %382, %cst_5 : f32
          %384 = arith.select %383, %cst_2, %382 : f32
          %385 = math.roundeven %384 : f32
          %386 = arith.cmpf ult, %385, %cst_3 : f32
          %387 = arith.select %386, %cst_3, %385 : f32
          %388 = arith.cmpf ugt, %387, %cst_4 : f32
          %389 = arith.select %388, %cst_4, %387 : f32
          %390 = arith.fptosi %389 : f32 to i8
          linalg.yield %390 : i8
        } -> tensor<16x?xi8>
        %expanded_139 = tensor.expand_shape %335 [[0, 1], [2]] output_shape [8, 2, %220] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %336 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%335 : tensor<16x?xi8>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %368 = arith.sitofp %in : i8 to f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %expanded_140 = tensor.expand_shape %336 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %337 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_139 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %368 = arith.extsi %in : i8 to i32
          linalg.yield %368 : i32
        } -> tensor<8x2x?xi32>
        %338 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%337, %227 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%229 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x8x16xi32>
        %339 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%338, %expanded_140 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %368, %cst_4 : f32
          %370 = arith.sitofp %in : i32 to f32
          %371 = arith.mulf %370, %369 : f32
          %372 = arith.mulf %371, %20 : f32
          linalg.yield %372 : f32
        } -> tensor<8x2x8x16xf32>
        %340 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%157, %202 : tensor<16x128xf32>, tensor<16xf32>) outs(%207 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_168: f32, %out: i32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %in, %368 : f32
          %370 = arith.cmpf une, %369, %369 : f32
          %371 = arith.select %370, %cst_7, %369 : f32
          %372 = arith.cmpf oeq, %371, %cst_0 : f32
          %373 = arith.select %372, %cst_1, %371 : f32
          %374 = arith.cmpf oeq, %373, %cst_5 : f32
          %375 = arith.select %374, %cst_2, %373 : f32
          %376 = math.roundeven %375 : f32
          %377 = arith.cmpf ult, %376, %cst_3 : f32
          %378 = arith.select %377, %cst_3, %376 : f32
          %379 = arith.cmpf ugt, %378, %cst_4 : f32
          %380 = arith.select %379, %cst_4, %378 : f32
          %381 = arith.fptosi %380 : f32 to i8
          %382 = arith.extsi %381 : i8 to i32
          linalg.yield %382 : i32
        } -> tensor<16x128xi32>
        %expanded_141 = tensor.expand_shape %340 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %341 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%expanded_141, %214 : tensor<8x2x128xi32>, tensor<8x?x128x16xi32>) outs(%213 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x?x16xi32>
        %342 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%341, %expanded_86 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%209 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.sitofp %in : i32 to f32
          %369 = arith.mulf %368, %in_168 : f32
          %370 = arith.mulf %369, %19 : f32
          linalg.yield %370 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_142 = tensor.collapse_shape %342 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %343 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%154, %collapsed_142 : tensor<i64>, tensor<16x?xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_168: f32, %out: f32):
          %368 = linalg.index 1 : index
          %369 = arith.index_cast %368 : index to i64
          %370 = arith.cmpi sle, %369, %in : i64
          %371 = arith.select %370, %in_168, %cst_5 : f32
          %372 = arith.maximumf %371, %out : f32
          linalg.yield %372 : f32
        } -> tensor<16xf32>
        %344 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%154, %collapsed_142, %343 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%218 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_168: f32, %in_169: f32, %out: i8):
          %368 = linalg.index 1 : index
          %369 = arith.remsi %368, %c16 : index
          %370 = arith.divsi %368, %c16 : index
          %371 = arith.subf %in_168, %in_169 : f32
          %372 = math.exp %371 : f32
          %373 = arith.muli %370, %c16 overflow<nsw> : index
          %374 = arith.addi %369, %373 : index
          %375 = arith.index_cast %374 : index to i64
          %376 = arith.cmpi sle, %375, %in : i64
          %377 = arith.select %376, %372, %cst_7 : f32
          %378 = arith.mulf %377, %cst_4 : f32
          %379 = arith.cmpf une, %378, %378 : f32
          %380 = arith.select %379, %cst_7, %378 : f32
          %381 = arith.cmpf oeq, %380, %cst_0 : f32
          %382 = arith.select %381, %cst_1, %380 : f32
          %383 = arith.cmpf oeq, %382, %cst_5 : f32
          %384 = arith.select %383, %cst_2, %382 : f32
          %385 = math.roundeven %384 : f32
          %386 = arith.cmpf ult, %385, %cst_3 : f32
          %387 = arith.select %386, %cst_3, %385 : f32
          %388 = arith.cmpf ugt, %387, %cst_4 : f32
          %389 = arith.select %388, %cst_4, %387 : f32
          %390 = arith.fptosi %389 : f32 to i8
          linalg.yield %390 : i8
        } -> tensor<16x?xi8>
        %expanded_143 = tensor.expand_shape %344 [[0, 1], [2]] output_shape [8, 2, %220] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %345 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%344 : tensor<16x?xi8>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %368 = arith.sitofp %in : i8 to f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %expanded_144 = tensor.expand_shape %345 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %346 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_143 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %368 = arith.extsi %in : i8 to i32
          linalg.yield %368 : i32
        } -> tensor<8x2x?xi32>
        %347 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%346, %227 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%229 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x8x16xi32>
        %348 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%347, %expanded_144 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %368, %cst_4 : f32
          %370 = arith.sitofp %in : i32 to f32
          %371 = arith.mulf %370, %369 : f32
          %372 = arith.mulf %371, %20 : f32
          linalg.yield %372 : f32
        } -> tensor<8x2x8x16xf32>
        %349 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%165, %204 : tensor<16x128xf32>, tensor<16xf32>) outs(%207 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_168: f32, %out: i32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %in, %368 : f32
          %370 = arith.cmpf une, %369, %369 : f32
          %371 = arith.select %370, %cst_7, %369 : f32
          %372 = arith.cmpf oeq, %371, %cst_0 : f32
          %373 = arith.select %372, %cst_1, %371 : f32
          %374 = arith.cmpf oeq, %373, %cst_5 : f32
          %375 = arith.select %374, %cst_2, %373 : f32
          %376 = math.roundeven %375 : f32
          %377 = arith.cmpf ult, %376, %cst_3 : f32
          %378 = arith.select %377, %cst_3, %376 : f32
          %379 = arith.cmpf ugt, %378, %cst_4 : f32
          %380 = arith.select %379, %cst_4, %378 : f32
          %381 = arith.fptosi %380 : f32 to i8
          %382 = arith.extsi %381 : i8 to i32
          linalg.yield %382 : i32
        } -> tensor<16x128xi32>
        %expanded_145 = tensor.expand_shape %349 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %350 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%expanded_145, %214 : tensor<8x2x128xi32>, tensor<8x?x128x16xi32>) outs(%213 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x?x16xi32>
        %351 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%350, %expanded_87 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%209 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.sitofp %in : i32 to f32
          %369 = arith.mulf %368, %in_168 : f32
          %370 = arith.mulf %369, %19 : f32
          linalg.yield %370 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_146 = tensor.collapse_shape %351 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %352 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%162, %collapsed_146 : tensor<i64>, tensor<16x?xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_168: f32, %out: f32):
          %368 = linalg.index 1 : index
          %369 = arith.index_cast %368 : index to i64
          %370 = arith.cmpi sle, %369, %in : i64
          %371 = arith.select %370, %in_168, %cst_5 : f32
          %372 = arith.maximumf %371, %out : f32
          linalg.yield %372 : f32
        } -> tensor<16xf32>
        %353 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%162, %collapsed_146, %352 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%218 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_168: f32, %in_169: f32, %out: i8):
          %368 = linalg.index 1 : index
          %369 = arith.remsi %368, %c16 : index
          %370 = arith.divsi %368, %c16 : index
          %371 = arith.subf %in_168, %in_169 : f32
          %372 = math.exp %371 : f32
          %373 = arith.muli %370, %c16 overflow<nsw> : index
          %374 = arith.addi %369, %373 : index
          %375 = arith.index_cast %374 : index to i64
          %376 = arith.cmpi sle, %375, %in : i64
          %377 = arith.select %376, %372, %cst_7 : f32
          %378 = arith.mulf %377, %cst_4 : f32
          %379 = arith.cmpf une, %378, %378 : f32
          %380 = arith.select %379, %cst_7, %378 : f32
          %381 = arith.cmpf oeq, %380, %cst_0 : f32
          %382 = arith.select %381, %cst_1, %380 : f32
          %383 = arith.cmpf oeq, %382, %cst_5 : f32
          %384 = arith.select %383, %cst_2, %382 : f32
          %385 = math.roundeven %384 : f32
          %386 = arith.cmpf ult, %385, %cst_3 : f32
          %387 = arith.select %386, %cst_3, %385 : f32
          %388 = arith.cmpf ugt, %387, %cst_4 : f32
          %389 = arith.select %388, %cst_4, %387 : f32
          %390 = arith.fptosi %389 : f32 to i8
          linalg.yield %390 : i8
        } -> tensor<16x?xi8>
        %expanded_147 = tensor.expand_shape %353 [[0, 1], [2]] output_shape [8, 2, %220] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %354 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%353 : tensor<16x?xi8>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %368 = arith.sitofp %in : i8 to f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %expanded_148 = tensor.expand_shape %354 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %355 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_147 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %368 = arith.extsi %in : i8 to i32
          linalg.yield %368 : i32
        } -> tensor<8x2x?xi32>
        %356 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%355, %227 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%229 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x8x16xi32>
        %357 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%356, %expanded_148 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %368, %cst_4 : f32
          %370 = arith.sitofp %in : i32 to f32
          %371 = arith.mulf %370, %369 : f32
          %372 = arith.mulf %371, %20 : f32
          linalg.yield %372 : f32
        } -> tensor<8x2x8x16xf32>
        %358 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%173, %206 : tensor<16x128xf32>, tensor<16xf32>) outs(%207 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_168: f32, %out: i32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %in, %368 : f32
          %370 = arith.cmpf une, %369, %369 : f32
          %371 = arith.select %370, %cst_7, %369 : f32
          %372 = arith.cmpf oeq, %371, %cst_0 : f32
          %373 = arith.select %372, %cst_1, %371 : f32
          %374 = arith.cmpf oeq, %373, %cst_5 : f32
          %375 = arith.select %374, %cst_2, %373 : f32
          %376 = math.roundeven %375 : f32
          %377 = arith.cmpf ult, %376, %cst_3 : f32
          %378 = arith.select %377, %cst_3, %376 : f32
          %379 = arith.cmpf ugt, %378, %cst_4 : f32
          %380 = arith.select %379, %cst_4, %378 : f32
          %381 = arith.fptosi %380 : f32 to i8
          %382 = arith.extsi %381 : i8 to i32
          linalg.yield %382 : i32
        } -> tensor<16x128xi32>
        %expanded_149 = tensor.expand_shape %358 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %359 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%expanded_149, %214 : tensor<8x2x128xi32>, tensor<8x?x128x16xi32>) outs(%213 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x?x16xi32>
        %360 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%359, %expanded_88 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%209 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.sitofp %in : i32 to f32
          %369 = arith.mulf %368, %in_168 : f32
          %370 = arith.mulf %369, %19 : f32
          linalg.yield %370 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_150 = tensor.collapse_shape %360 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %361 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%170, %collapsed_150 : tensor<i64>, tensor<16x?xf32>) outs(%174 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_168: f32, %out: f32):
          %368 = linalg.index 1 : index
          %369 = arith.index_cast %368 : index to i64
          %370 = arith.cmpi sle, %369, %in : i64
          %371 = arith.select %370, %in_168, %cst_5 : f32
          %372 = arith.maximumf %371, %out : f32
          linalg.yield %372 : f32
        } -> tensor<16xf32>
        %362 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%170, %collapsed_150, %361 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%218 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_168: f32, %in_169: f32, %out: i8):
          %368 = linalg.index 1 : index
          %369 = arith.remsi %368, %c16 : index
          %370 = arith.divsi %368, %c16 : index
          %371 = arith.subf %in_168, %in_169 : f32
          %372 = math.exp %371 : f32
          %373 = arith.muli %370, %c16 overflow<nsw> : index
          %374 = arith.addi %369, %373 : index
          %375 = arith.index_cast %374 : index to i64
          %376 = arith.cmpi sle, %375, %in : i64
          %377 = arith.select %376, %372, %cst_7 : f32
          %378 = arith.mulf %377, %cst_4 : f32
          %379 = arith.cmpf une, %378, %378 : f32
          %380 = arith.select %379, %cst_7, %378 : f32
          %381 = arith.cmpf oeq, %380, %cst_0 : f32
          %382 = arith.select %381, %cst_1, %380 : f32
          %383 = arith.cmpf oeq, %382, %cst_5 : f32
          %384 = arith.select %383, %cst_2, %382 : f32
          %385 = math.roundeven %384 : f32
          %386 = arith.cmpf ult, %385, %cst_3 : f32
          %387 = arith.select %386, %cst_3, %385 : f32
          %388 = arith.cmpf ugt, %387, %cst_4 : f32
          %389 = arith.select %388, %cst_4, %387 : f32
          %390 = arith.fptosi %389 : f32 to i8
          linalg.yield %390 : i8
        } -> tensor<16x?xi8>
        %expanded_151 = tensor.expand_shape %362 [[0, 1], [2]] output_shape [8, 2, %220] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %363 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%362 : tensor<16x?xi8>) outs(%44 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %368 = arith.sitofp %in : i8 to f32
          %369 = arith.addf %368, %out : f32
          linalg.yield %369 : f32
        } -> tensor<16xf32>
        %expanded_152 = tensor.expand_shape %363 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %364 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_151 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %368 = arith.extsi %in : i8 to i32
          linalg.yield %368 : i32
        } -> tensor<8x2x?xi32>
        %365 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%364, %227 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%229 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_168: i32, %out: i32):
          %368 = arith.muli %in, %in_168 : i32
          %369 = arith.addi %368, %out : i32
          linalg.yield %369 : i32
        } -> tensor<8x2x8x16xi32>
        %366 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%365, %expanded_152 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_168: f32, %out: f32):
          %368 = arith.divf %cst, %in_168 : f32
          %369 = arith.mulf %368, %cst_4 : f32
          %370 = arith.sitofp %in : i32 to f32
          %371 = arith.mulf %370, %369 : f32
          %372 = arith.mulf %371, %20 : f32
          linalg.yield %372 : f32
        } -> tensor<8x2x8x16xf32>
        %367 = tensor.empty() : tensor<16x8x2x8x16xf32>
        %inserted_slice = tensor.insert_slice %231 into %367[0, 0, 0, 0, 0] [1, 8, 2, 8, 16] [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> into tensor<16x8x2x8x16xf32>
        %inserted_slice_153 = tensor.insert_slice %240 into %inserted_slice[1, 0, 0, 0, 0] [1, 8, 2, 8, 16] [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> into tensor<16x8x2x8x16xf32>
        %inserted_slice_154 = tensor.insert_slice %249 into %inserted_slice_153[2, 0, 0, 0, 0] [1, 8, 2, 8, 16] [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> into tensor<16x8x2x8x16xf32>
        %inserted_slice_155 = tensor.insert_slice %258 into %inserted_slice_154[3, 0, 0, 0, 0] [1, 8, 2, 8, 16] [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> into tensor<16x8x2x8x16xf32>
        %inserted_slice_156 = tensor.insert_slice %267 into %inserted_slice_155[4, 0, 0, 0, 0] [1, 8, 2, 8, 16] [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> into tensor<16x8x2x8x16xf32>
        %inserted_slice_157 = tensor.insert_slice %276 into %inserted_slice_156[5, 0, 0, 0, 0] [1, 8, 2, 8, 16] [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> into tensor<16x8x2x8x16xf32>
        %inserted_slice_158 = tensor.insert_slice %285 into %inserted_slice_157[6, 0, 0, 0, 0] [1, 8, 2, 8, 16] [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> into tensor<16x8x2x8x16xf32>
        %inserted_slice_159 = tensor.insert_slice %294 into %inserted_slice_158[7, 0, 0, 0, 0] [1, 8, 2, 8, 16] [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> into tensor<16x8x2x8x16xf32>
        %inserted_slice_160 = tensor.insert_slice %303 into %inserted_slice_159[8, 0, 0, 0, 0] [1, 8, 2, 8, 16] [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> into tensor<16x8x2x8x16xf32>
        %inserted_slice_161 = tensor.insert_slice %312 into %inserted_slice_160[9, 0, 0, 0, 0] [1, 8, 2, 8, 16] [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> into tensor<16x8x2x8x16xf32>
        %inserted_slice_162 = tensor.insert_slice %321 into %inserted_slice_161[10, 0, 0, 0, 0] [1, 8, 2, 8, 16] [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> into tensor<16x8x2x8x16xf32>
        %inserted_slice_163 = tensor.insert_slice %330 into %inserted_slice_162[11, 0, 0, 0, 0] [1, 8, 2, 8, 16] [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> into tensor<16x8x2x8x16xf32>
        %inserted_slice_164 = tensor.insert_slice %339 into %inserted_slice_163[12, 0, 0, 0, 0] [1, 8, 2, 8, 16] [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> into tensor<16x8x2x8x16xf32>
        %inserted_slice_165 = tensor.insert_slice %348 into %inserted_slice_164[13, 0, 0, 0, 0] [1, 8, 2, 8, 16] [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> into tensor<16x8x2x8x16xf32>
        %inserted_slice_166 = tensor.insert_slice %357 into %inserted_slice_165[14, 0, 0, 0, 0] [1, 8, 2, 8, 16] [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> into tensor<16x8x2x8x16xf32>
        %inserted_slice_167 = tensor.insert_slice %366 into %inserted_slice_166[15, 0, 0, 0, 0] [1, 8, 2, 8, 16] [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> into tensor<16x8x2x8x16xf32>
        iree_tensor_ext.dispatch.tensor.store %inserted_slice_167, %30, offsets = [0, 0, 0, 0, 0], sizes = [16, 8, 2, 8, 16], strides = [1, 1, 1, 1, 1] : tensor<16x8x2x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x8x16xf32>>
        return
      }
    }
  }
}
