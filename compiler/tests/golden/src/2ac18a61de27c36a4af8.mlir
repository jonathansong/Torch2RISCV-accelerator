hal.executable public @prefill$async_dispatch_106 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 64 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_106_matmul_like_8x2xDx16x64_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2, %arg3)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_106_matmul_like_8x2xDx16x64_i32() {
        %c16 = arith.constant 16 : index
        %cst = arith.constant 0.00787401571 : f32
        %cst_0 = arith.constant 1.000000e+00 : f32
        %cst_1 = arith.constant 0.000000e+00 : f32
        %cst_2 = arith.constant 0x7F800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0xFF800000 : f32
        %cst_5 = arith.constant -3.40282347E+38 : f32
        %cst_6 = arith.constant -1.270000e+02 : f32
        %cst_7 = arith.constant 1.270000e+02 : f32
        %c1 = arith.constant 1 : index
        %c0 = arith.constant 0 : index
        %c782592 = arith.constant 782592 : index
        %c766208 = arith.constant 766208 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
        %7 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
        %8 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(8) : i32
        %9 = arith.index_castui %0 : i32 to index
        %10 = arith.index_castui %0 : i32 to index
        %11 = arith.index_castui %1 : i32 to index
        %12 = arith.index_castui %2 : i32 to index
        %13 = arith.index_castui %3 : i32 to index
        %14 = arith.index_castui %4 : i32 to index
        %15 = arith.index_castui %5 : i32 to index
        %16 = arith.index_castui %6 : i32 to index
        %17 = arith.bitcast %7 : i32 to f32
        %18 = arith.bitcast %8 : i32 to f32
        %19:8 = util.assume.int 
            %9[<umin = 131072, umax = 131072, udiv = 131072>, <umin = 57920, umax = 57920, udiv = 57920>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 57920, umax = 57920, udiv = 57920>], 
            %10[<umin = 131072, umax = 131072, udiv = 131072>, <umin = 57920, umax = 57920, udiv = 57920>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 57920, umax = 57920, udiv = 57920>], 
            %11[<umin = 114688, umax = 114688, udiv = 114688>, <umin = 237568, umax = 237568, udiv = 237568>, <umin = 114688, umax = 114688, udiv = 114688>, <umin = 237568, umax = 237568, udiv = 237568>], 
            %12[<umin = 73728, umax = 73728, udiv = 73728>, <umin = 196608, umax = 196608, udiv = 196608>, <umin = 73728, umax = 73728, udiv = 73728>, <umin = 196608, umax = 196608, udiv = 196608>], 
            %13[<umin = 196608, umax = 196608, udiv = 196608>, <umin = 123456, umax = 123456, udiv = 123456>, <umin = 196608, umax = 196608, udiv = 196608>, <umin = 123456, umax = 123456, udiv = 123456>], 
            %14<umin = 0, umax = 9>, 
            %15<umin = 0, umax = 144, udiv = 16>, 
            %16<umin = 0, umax = 80>
          : index, index, index, index, index, index, index, index
        %20 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%19#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>>
        %21 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>>
        %22 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c782592) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>>
        %23 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c766208) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>>
        %24 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%19#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>>
        %25 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%19#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x10x64x16xi8>>
        %26 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%19#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x80x16xi8>>
        %27 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%19#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x4x16xf32>>
        %28 = iree_tensor_ext.dispatch.workload.ordinal %19#5, 0 : index
        %29 = iree_tensor_ext.dispatch.workload.ordinal %19#6, 1 : index
        %30 = iree_tensor_ext.dispatch.workload.ordinal %19#7, 2 : index
        %31 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>> -> tensor<64x64xf32>
        %32 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>> -> tensor<64x64xf32>
        %33 = util.assume.int %28<umin = 0, umax = 64> : index
        %34 = util.assume.int %29<umin = 0, umax = 64> : index
        %35 = util.assume.int %30<umin = 0, umax = 64> : index
        %36 = tensor.empty() : tensor<1x16x1x32x2x1xf32>
        %37 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 0, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %38 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%36 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %349 = linalg.index 1 : index
          %350 = linalg.index 3 : index
          %351 = linalg.index 4 : index
          %352 = arith.subi %c1, %351 : index
          %extracted = tensor.extract %37[%c0, %349, %c0, %350, %352, %c0] : tensor<1x16x1x32x2x1xf32>
          %353 = arith.negf %extracted : f32
          %354 = arith.cmpi eq, %352, %c1 : index
          %355 = arith.select %354, %353, %extracted : f32
          linalg.yield %355 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed = tensor.collapse_shape %38 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded = tensor.expand_shape %collapsed [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %39 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 1, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %40 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%36 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %349 = linalg.index 1 : index
          %350 = linalg.index 3 : index
          %351 = linalg.index 4 : index
          %352 = arith.subi %c1, %351 : index
          %extracted = tensor.extract %39[%c0, %349, %c0, %350, %352, %c0] : tensor<1x16x1x32x2x1xf32>
          %353 = arith.negf %extracted : f32
          %354 = arith.cmpi eq, %352, %c1 : index
          %355 = arith.select %354, %353, %extracted : f32
          linalg.yield %355 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_8 = tensor.collapse_shape %40 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_9 = tensor.expand_shape %collapsed_8 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %41 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 2, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %42 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%36 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %349 = linalg.index 1 : index
          %350 = linalg.index 3 : index
          %351 = linalg.index 4 : index
          %352 = arith.subi %c1, %351 : index
          %extracted = tensor.extract %41[%c0, %349, %c0, %350, %352, %c0] : tensor<1x16x1x32x2x1xf32>
          %353 = arith.negf %extracted : f32
          %354 = arith.cmpi eq, %352, %c1 : index
          %355 = arith.select %354, %353, %extracted : f32
          linalg.yield %355 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_10 = tensor.collapse_shape %42 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_11 = tensor.expand_shape %collapsed_10 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %43 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 3, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %44 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%36 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %349 = linalg.index 1 : index
          %350 = linalg.index 3 : index
          %351 = linalg.index 4 : index
          %352 = arith.subi %c1, %351 : index
          %extracted = tensor.extract %43[%c0, %349, %c0, %350, %352, %c0] : tensor<1x16x1x32x2x1xf32>
          %353 = arith.negf %extracted : f32
          %354 = arith.cmpi eq, %352, %c1 : index
          %355 = arith.select %354, %353, %extracted : f32
          linalg.yield %355 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_12 = tensor.collapse_shape %44 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_13 = tensor.expand_shape %collapsed_12 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %45 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 4, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %46 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%36 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %349 = linalg.index 1 : index
          %350 = linalg.index 3 : index
          %351 = linalg.index 4 : index
          %352 = arith.subi %c1, %351 : index
          %extracted = tensor.extract %45[%c0, %349, %c0, %350, %352, %c0] : tensor<1x16x1x32x2x1xf32>
          %353 = arith.negf %extracted : f32
          %354 = arith.cmpi eq, %352, %c1 : index
          %355 = arith.select %354, %353, %extracted : f32
          linalg.yield %355 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_14 = tensor.collapse_shape %46 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_15 = tensor.expand_shape %collapsed_14 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %47 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 5, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %48 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%36 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %349 = linalg.index 1 : index
          %350 = linalg.index 3 : index
          %351 = linalg.index 4 : index
          %352 = arith.subi %c1, %351 : index
          %extracted = tensor.extract %47[%c0, %349, %c0, %350, %352, %c0] : tensor<1x16x1x32x2x1xf32>
          %353 = arith.negf %extracted : f32
          %354 = arith.cmpi eq, %352, %c1 : index
          %355 = arith.select %354, %353, %extracted : f32
          linalg.yield %355 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_16 = tensor.collapse_shape %48 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_17 = tensor.expand_shape %collapsed_16 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %49 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 6, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %50 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%36 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %349 = linalg.index 1 : index
          %350 = linalg.index 3 : index
          %351 = linalg.index 4 : index
          %352 = arith.subi %c1, %351 : index
          %extracted = tensor.extract %49[%c0, %349, %c0, %350, %352, %c0] : tensor<1x16x1x32x2x1xf32>
          %353 = arith.negf %extracted : f32
          %354 = arith.cmpi eq, %352, %c1 : index
          %355 = arith.select %354, %353, %extracted : f32
          linalg.yield %355 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_18 = tensor.collapse_shape %50 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_19 = tensor.expand_shape %collapsed_18 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %51 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 7, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %52 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%36 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %349 = linalg.index 1 : index
          %350 = linalg.index 3 : index
          %351 = linalg.index 4 : index
          %352 = arith.subi %c1, %351 : index
          %extracted = tensor.extract %51[%c0, %349, %c0, %350, %352, %c0] : tensor<1x16x1x32x2x1xf32>
          %353 = arith.negf %extracted : f32
          %354 = arith.cmpi eq, %352, %c1 : index
          %355 = arith.select %354, %353, %extracted : f32
          linalg.yield %355 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_20 = tensor.collapse_shape %52 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_21 = tensor.expand_shape %collapsed_20 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %53 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 8, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %54 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%36 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %349 = linalg.index 1 : index
          %350 = linalg.index 3 : index
          %351 = linalg.index 4 : index
          %352 = arith.subi %c1, %351 : index
          %extracted = tensor.extract %53[%c0, %349, %c0, %350, %352, %c0] : tensor<1x16x1x32x2x1xf32>
          %353 = arith.negf %extracted : f32
          %354 = arith.cmpi eq, %352, %c1 : index
          %355 = arith.select %354, %353, %extracted : f32
          linalg.yield %355 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_22 = tensor.collapse_shape %54 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_23 = tensor.expand_shape %collapsed_22 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %55 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 9, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %56 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%36 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %349 = linalg.index 1 : index
          %350 = linalg.index 3 : index
          %351 = linalg.index 4 : index
          %352 = arith.subi %c1, %351 : index
          %extracted = tensor.extract %55[%c0, %349, %c0, %350, %352, %c0] : tensor<1x16x1x32x2x1xf32>
          %353 = arith.negf %extracted : f32
          %354 = arith.cmpi eq, %352, %c1 : index
          %355 = arith.select %354, %353, %extracted : f32
          linalg.yield %355 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_24 = tensor.collapse_shape %56 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_25 = tensor.expand_shape %collapsed_24 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %57 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 10, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %58 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%36 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %349 = linalg.index 1 : index
          %350 = linalg.index 3 : index
          %351 = linalg.index 4 : index
          %352 = arith.subi %c1, %351 : index
          %extracted = tensor.extract %57[%c0, %349, %c0, %350, %352, %c0] : tensor<1x16x1x32x2x1xf32>
          %353 = arith.negf %extracted : f32
          %354 = arith.cmpi eq, %352, %c1 : index
          %355 = arith.select %354, %353, %extracted : f32
          linalg.yield %355 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_26 = tensor.collapse_shape %58 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_27 = tensor.expand_shape %collapsed_26 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %59 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 11, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %60 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%36 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %349 = linalg.index 1 : index
          %350 = linalg.index 3 : index
          %351 = linalg.index 4 : index
          %352 = arith.subi %c1, %351 : index
          %extracted = tensor.extract %59[%c0, %349, %c0, %350, %352, %c0] : tensor<1x16x1x32x2x1xf32>
          %353 = arith.negf %extracted : f32
          %354 = arith.cmpi eq, %352, %c1 : index
          %355 = arith.select %354, %353, %extracted : f32
          linalg.yield %355 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_28 = tensor.collapse_shape %60 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_29 = tensor.expand_shape %collapsed_28 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %61 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 12, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %62 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%36 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %349 = linalg.index 1 : index
          %350 = linalg.index 3 : index
          %351 = linalg.index 4 : index
          %352 = arith.subi %c1, %351 : index
          %extracted = tensor.extract %61[%c0, %349, %c0, %350, %352, %c0] : tensor<1x16x1x32x2x1xf32>
          %353 = arith.negf %extracted : f32
          %354 = arith.cmpi eq, %352, %c1 : index
          %355 = arith.select %354, %353, %extracted : f32
          linalg.yield %355 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_30 = tensor.collapse_shape %62 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_31 = tensor.expand_shape %collapsed_30 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %63 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 13, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %64 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%36 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %349 = linalg.index 1 : index
          %350 = linalg.index 3 : index
          %351 = linalg.index 4 : index
          %352 = arith.subi %c1, %351 : index
          %extracted = tensor.extract %63[%c0, %349, %c0, %350, %352, %c0] : tensor<1x16x1x32x2x1xf32>
          %353 = arith.negf %extracted : f32
          %354 = arith.cmpi eq, %352, %c1 : index
          %355 = arith.select %354, %353, %extracted : f32
          linalg.yield %355 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_32 = tensor.collapse_shape %64 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_33 = tensor.expand_shape %collapsed_32 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %65 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 14, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %66 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%36 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %349 = linalg.index 1 : index
          %350 = linalg.index 3 : index
          %351 = linalg.index 4 : index
          %352 = arith.subi %c1, %351 : index
          %extracted = tensor.extract %65[%c0, %349, %c0, %350, %352, %c0] : tensor<1x16x1x32x2x1xf32>
          %353 = arith.negf %extracted : f32
          %354 = arith.cmpi eq, %352, %c1 : index
          %355 = arith.select %354, %353, %extracted : f32
          linalg.yield %355 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_34 = tensor.collapse_shape %66 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_35 = tensor.expand_shape %collapsed_34 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %67 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 15, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %68 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%36 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %349 = linalg.index 1 : index
          %350 = linalg.index 3 : index
          %351 = linalg.index 4 : index
          %352 = arith.subi %c1, %351 : index
          %extracted = tensor.extract %67[%c0, %349, %c0, %350, %352, %c0] : tensor<1x16x1x32x2x1xf32>
          %353 = arith.negf %extracted : f32
          %354 = arith.cmpi eq, %352, %c1 : index
          %355 = arith.select %354, %353, %extracted : f32
          linalg.yield %355 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_36 = tensor.collapse_shape %68 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_37 = tensor.expand_shape %collapsed_36 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %69 = tensor.empty() : tensor<64xf32>
        %70 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %71 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%70 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %31[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %72 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%70 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %32[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %73 = tensor.empty() : tensor<8x2x64xi32>
        %74 = tensor.empty() : tensor<8x2xf32>
        %75 = linalg.fill ins(%cst_4 : f32) outs(%74 : tensor<8x2xf32>) -> tensor<8x2xf32>
        %76 = tensor.empty() : tensor<8x2x64xf32>
        %77 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 0, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %78 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%77, %71, %expanded, %72 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%76 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %349 = arith.mulf %in_102, %in_103 : f32
          %350 = arith.mulf %in, %in_101 : f32
          %351 = arith.addf %350, %349 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x64xf32>
        %79 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%78 : tensor<8x2x64xf32>) outs(%75 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = math.absf %in : f32
          %350 = arith.maximumf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<8x2xf32>
        %80 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%79 : tensor<8x2xf32>) outs(%74 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = arith.mulf %in, %cst : f32
          linalg.yield %349 : f32
        } -> tensor<8x2xf32>
        %81 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%78, %80 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%73 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %in, %349 : f32
          %351 = arith.cmpf une, %350, %350 : f32
          %352 = arith.select %351, %cst_1, %350 : f32
          %353 = arith.cmpf oeq, %352, %cst_2 : f32
          %354 = arith.select %353, %cst_3, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_4 : f32
          %356 = arith.select %355, %cst_5, %354 : f32
          %357 = math.roundeven %356 : f32
          %358 = arith.cmpf ult, %357, %cst_6 : f32
          %359 = arith.select %358, %cst_6, %357 : f32
          %360 = arith.cmpf ugt, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.fptosi %361 : f32 to i8
          %363 = arith.extsi %362 : i8 to i32
          linalg.yield %363 : i32
        } -> tensor<8x2x64xi32>
        %82 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [1], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %83 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%82 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %31[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %84 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%82 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %32[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %85 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 1, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %86 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%85, %83, %expanded_9, %84 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%76 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %349 = arith.mulf %in_102, %in_103 : f32
          %350 = arith.mulf %in, %in_101 : f32
          %351 = arith.addf %350, %349 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x64xf32>
        %87 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%86 : tensor<8x2x64xf32>) outs(%75 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = math.absf %in : f32
          %350 = arith.maximumf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<8x2xf32>
        %88 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%87 : tensor<8x2xf32>) outs(%74 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = arith.mulf %in, %cst : f32
          linalg.yield %349 : f32
        } -> tensor<8x2xf32>
        %89 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%86, %88 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%73 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %in, %349 : f32
          %351 = arith.cmpf une, %350, %350 : f32
          %352 = arith.select %351, %cst_1, %350 : f32
          %353 = arith.cmpf oeq, %352, %cst_2 : f32
          %354 = arith.select %353, %cst_3, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_4 : f32
          %356 = arith.select %355, %cst_5, %354 : f32
          %357 = math.roundeven %356 : f32
          %358 = arith.cmpf ult, %357, %cst_6 : f32
          %359 = arith.select %358, %cst_6, %357 : f32
          %360 = arith.cmpf ugt, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.fptosi %361 : f32 to i8
          %363 = arith.extsi %362 : i8 to i32
          linalg.yield %363 : i32
        } -> tensor<8x2x64xi32>
        %90 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [2], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %91 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%90 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %31[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %92 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%90 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %32[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %93 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 2, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %94 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%93, %91, %expanded_11, %92 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%76 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %349 = arith.mulf %in_102, %in_103 : f32
          %350 = arith.mulf %in, %in_101 : f32
          %351 = arith.addf %350, %349 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x64xf32>
        %95 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%94 : tensor<8x2x64xf32>) outs(%75 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = math.absf %in : f32
          %350 = arith.maximumf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<8x2xf32>
        %96 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%95 : tensor<8x2xf32>) outs(%74 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = arith.mulf %in, %cst : f32
          linalg.yield %349 : f32
        } -> tensor<8x2xf32>
        %97 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%94, %96 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%73 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %in, %349 : f32
          %351 = arith.cmpf une, %350, %350 : f32
          %352 = arith.select %351, %cst_1, %350 : f32
          %353 = arith.cmpf oeq, %352, %cst_2 : f32
          %354 = arith.select %353, %cst_3, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_4 : f32
          %356 = arith.select %355, %cst_5, %354 : f32
          %357 = math.roundeven %356 : f32
          %358 = arith.cmpf ult, %357, %cst_6 : f32
          %359 = arith.select %358, %cst_6, %357 : f32
          %360 = arith.cmpf ugt, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.fptosi %361 : f32 to i8
          %363 = arith.extsi %362 : i8 to i32
          linalg.yield %363 : i32
        } -> tensor<8x2x64xi32>
        %98 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [3], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %99 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%98 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %31[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %100 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%98 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %32[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %101 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 3, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %102 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%101, %99, %expanded_13, %100 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%76 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %349 = arith.mulf %in_102, %in_103 : f32
          %350 = arith.mulf %in, %in_101 : f32
          %351 = arith.addf %350, %349 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x64xf32>
        %103 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%102 : tensor<8x2x64xf32>) outs(%75 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = math.absf %in : f32
          %350 = arith.maximumf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<8x2xf32>
        %104 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%103 : tensor<8x2xf32>) outs(%74 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = arith.mulf %in, %cst : f32
          linalg.yield %349 : f32
        } -> tensor<8x2xf32>
        %105 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%102, %104 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%73 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %in, %349 : f32
          %351 = arith.cmpf une, %350, %350 : f32
          %352 = arith.select %351, %cst_1, %350 : f32
          %353 = arith.cmpf oeq, %352, %cst_2 : f32
          %354 = arith.select %353, %cst_3, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_4 : f32
          %356 = arith.select %355, %cst_5, %354 : f32
          %357 = math.roundeven %356 : f32
          %358 = arith.cmpf ult, %357, %cst_6 : f32
          %359 = arith.select %358, %cst_6, %357 : f32
          %360 = arith.cmpf ugt, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.fptosi %361 : f32 to i8
          %363 = arith.extsi %362 : i8 to i32
          linalg.yield %363 : i32
        } -> tensor<8x2x64xi32>
        %106 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [4], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %107 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%106 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %31[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %108 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%106 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %32[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %109 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 4, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %110 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%109, %107, %expanded_15, %108 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%76 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %349 = arith.mulf %in_102, %in_103 : f32
          %350 = arith.mulf %in, %in_101 : f32
          %351 = arith.addf %350, %349 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x64xf32>
        %111 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%110 : tensor<8x2x64xf32>) outs(%75 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = math.absf %in : f32
          %350 = arith.maximumf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<8x2xf32>
        %112 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%111 : tensor<8x2xf32>) outs(%74 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = arith.mulf %in, %cst : f32
          linalg.yield %349 : f32
        } -> tensor<8x2xf32>
        %113 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%110, %112 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%73 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %in, %349 : f32
          %351 = arith.cmpf une, %350, %350 : f32
          %352 = arith.select %351, %cst_1, %350 : f32
          %353 = arith.cmpf oeq, %352, %cst_2 : f32
          %354 = arith.select %353, %cst_3, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_4 : f32
          %356 = arith.select %355, %cst_5, %354 : f32
          %357 = math.roundeven %356 : f32
          %358 = arith.cmpf ult, %357, %cst_6 : f32
          %359 = arith.select %358, %cst_6, %357 : f32
          %360 = arith.cmpf ugt, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.fptosi %361 : f32 to i8
          %363 = arith.extsi %362 : i8 to i32
          linalg.yield %363 : i32
        } -> tensor<8x2x64xi32>
        %114 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [5], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %115 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%114 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %31[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %116 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%114 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %32[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %117 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 5, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %118 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%117, %115, %expanded_17, %116 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%76 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %349 = arith.mulf %in_102, %in_103 : f32
          %350 = arith.mulf %in, %in_101 : f32
          %351 = arith.addf %350, %349 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x64xf32>
        %119 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%118 : tensor<8x2x64xf32>) outs(%75 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = math.absf %in : f32
          %350 = arith.maximumf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<8x2xf32>
        %120 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%119 : tensor<8x2xf32>) outs(%74 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = arith.mulf %in, %cst : f32
          linalg.yield %349 : f32
        } -> tensor<8x2xf32>
        %121 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%118, %120 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%73 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %in, %349 : f32
          %351 = arith.cmpf une, %350, %350 : f32
          %352 = arith.select %351, %cst_1, %350 : f32
          %353 = arith.cmpf oeq, %352, %cst_2 : f32
          %354 = arith.select %353, %cst_3, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_4 : f32
          %356 = arith.select %355, %cst_5, %354 : f32
          %357 = math.roundeven %356 : f32
          %358 = arith.cmpf ult, %357, %cst_6 : f32
          %359 = arith.select %358, %cst_6, %357 : f32
          %360 = arith.cmpf ugt, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.fptosi %361 : f32 to i8
          %363 = arith.extsi %362 : i8 to i32
          linalg.yield %363 : i32
        } -> tensor<8x2x64xi32>
        %122 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [6], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %123 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%122 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %31[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %124 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%122 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %32[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %125 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 6, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %126 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%125, %123, %expanded_19, %124 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%76 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %349 = arith.mulf %in_102, %in_103 : f32
          %350 = arith.mulf %in, %in_101 : f32
          %351 = arith.addf %350, %349 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x64xf32>
        %127 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%126 : tensor<8x2x64xf32>) outs(%75 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = math.absf %in : f32
          %350 = arith.maximumf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<8x2xf32>
        %128 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%127 : tensor<8x2xf32>) outs(%74 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = arith.mulf %in, %cst : f32
          linalg.yield %349 : f32
        } -> tensor<8x2xf32>
        %129 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%126, %128 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%73 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %in, %349 : f32
          %351 = arith.cmpf une, %350, %350 : f32
          %352 = arith.select %351, %cst_1, %350 : f32
          %353 = arith.cmpf oeq, %352, %cst_2 : f32
          %354 = arith.select %353, %cst_3, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_4 : f32
          %356 = arith.select %355, %cst_5, %354 : f32
          %357 = math.roundeven %356 : f32
          %358 = arith.cmpf ult, %357, %cst_6 : f32
          %359 = arith.select %358, %cst_6, %357 : f32
          %360 = arith.cmpf ugt, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.fptosi %361 : f32 to i8
          %363 = arith.extsi %362 : i8 to i32
          linalg.yield %363 : i32
        } -> tensor<8x2x64xi32>
        %130 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [7], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %131 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%130 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %31[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %132 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%130 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %32[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %133 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 7, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %134 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%133, %131, %expanded_21, %132 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%76 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %349 = arith.mulf %in_102, %in_103 : f32
          %350 = arith.mulf %in, %in_101 : f32
          %351 = arith.addf %350, %349 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x64xf32>
        %135 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%134 : tensor<8x2x64xf32>) outs(%75 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = math.absf %in : f32
          %350 = arith.maximumf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<8x2xf32>
        %136 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%135 : tensor<8x2xf32>) outs(%74 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = arith.mulf %in, %cst : f32
          linalg.yield %349 : f32
        } -> tensor<8x2xf32>
        %137 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%134, %136 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%73 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %in, %349 : f32
          %351 = arith.cmpf une, %350, %350 : f32
          %352 = arith.select %351, %cst_1, %350 : f32
          %353 = arith.cmpf oeq, %352, %cst_2 : f32
          %354 = arith.select %353, %cst_3, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_4 : f32
          %356 = arith.select %355, %cst_5, %354 : f32
          %357 = math.roundeven %356 : f32
          %358 = arith.cmpf ult, %357, %cst_6 : f32
          %359 = arith.select %358, %cst_6, %357 : f32
          %360 = arith.cmpf ugt, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.fptosi %361 : f32 to i8
          %363 = arith.extsi %362 : i8 to i32
          linalg.yield %363 : i32
        } -> tensor<8x2x64xi32>
        %138 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [8], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %139 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%138 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %31[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %140 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%138 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %32[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %141 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 8, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %142 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%141, %139, %expanded_23, %140 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%76 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %349 = arith.mulf %in_102, %in_103 : f32
          %350 = arith.mulf %in, %in_101 : f32
          %351 = arith.addf %350, %349 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x64xf32>
        %143 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%142 : tensor<8x2x64xf32>) outs(%75 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = math.absf %in : f32
          %350 = arith.maximumf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<8x2xf32>
        %144 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%143 : tensor<8x2xf32>) outs(%74 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = arith.mulf %in, %cst : f32
          linalg.yield %349 : f32
        } -> tensor<8x2xf32>
        %145 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%142, %144 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%73 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %in, %349 : f32
          %351 = arith.cmpf une, %350, %350 : f32
          %352 = arith.select %351, %cst_1, %350 : f32
          %353 = arith.cmpf oeq, %352, %cst_2 : f32
          %354 = arith.select %353, %cst_3, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_4 : f32
          %356 = arith.select %355, %cst_5, %354 : f32
          %357 = math.roundeven %356 : f32
          %358 = arith.cmpf ult, %357, %cst_6 : f32
          %359 = arith.select %358, %cst_6, %357 : f32
          %360 = arith.cmpf ugt, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.fptosi %361 : f32 to i8
          %363 = arith.extsi %362 : i8 to i32
          linalg.yield %363 : i32
        } -> tensor<8x2x64xi32>
        %146 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [9], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %147 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%146 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %31[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %148 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%146 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %32[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %149 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 9, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %150 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%149, %147, %expanded_25, %148 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%76 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %349 = arith.mulf %in_102, %in_103 : f32
          %350 = arith.mulf %in, %in_101 : f32
          %351 = arith.addf %350, %349 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x64xf32>
        %151 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%150 : tensor<8x2x64xf32>) outs(%75 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = math.absf %in : f32
          %350 = arith.maximumf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<8x2xf32>
        %152 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%151 : tensor<8x2xf32>) outs(%74 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = arith.mulf %in, %cst : f32
          linalg.yield %349 : f32
        } -> tensor<8x2xf32>
        %153 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%150, %152 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%73 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %in, %349 : f32
          %351 = arith.cmpf une, %350, %350 : f32
          %352 = arith.select %351, %cst_1, %350 : f32
          %353 = arith.cmpf oeq, %352, %cst_2 : f32
          %354 = arith.select %353, %cst_3, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_4 : f32
          %356 = arith.select %355, %cst_5, %354 : f32
          %357 = math.roundeven %356 : f32
          %358 = arith.cmpf ult, %357, %cst_6 : f32
          %359 = arith.select %358, %cst_6, %357 : f32
          %360 = arith.cmpf ugt, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.fptosi %361 : f32 to i8
          %363 = arith.extsi %362 : i8 to i32
          linalg.yield %363 : i32
        } -> tensor<8x2x64xi32>
        %154 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [10], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %155 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%154 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %31[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %156 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%154 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %32[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %157 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 10, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %158 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%157, %155, %expanded_27, %156 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%76 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %349 = arith.mulf %in_102, %in_103 : f32
          %350 = arith.mulf %in, %in_101 : f32
          %351 = arith.addf %350, %349 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x64xf32>
        %159 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%158 : tensor<8x2x64xf32>) outs(%75 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = math.absf %in : f32
          %350 = arith.maximumf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<8x2xf32>
        %160 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%159 : tensor<8x2xf32>) outs(%74 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = arith.mulf %in, %cst : f32
          linalg.yield %349 : f32
        } -> tensor<8x2xf32>
        %161 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%158, %160 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%73 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %in, %349 : f32
          %351 = arith.cmpf une, %350, %350 : f32
          %352 = arith.select %351, %cst_1, %350 : f32
          %353 = arith.cmpf oeq, %352, %cst_2 : f32
          %354 = arith.select %353, %cst_3, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_4 : f32
          %356 = arith.select %355, %cst_5, %354 : f32
          %357 = math.roundeven %356 : f32
          %358 = arith.cmpf ult, %357, %cst_6 : f32
          %359 = arith.select %358, %cst_6, %357 : f32
          %360 = arith.cmpf ugt, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.fptosi %361 : f32 to i8
          %363 = arith.extsi %362 : i8 to i32
          linalg.yield %363 : i32
        } -> tensor<8x2x64xi32>
        %162 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [11], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %163 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%162 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %31[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %164 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%162 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %32[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %165 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 11, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %166 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%165, %163, %expanded_29, %164 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%76 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %349 = arith.mulf %in_102, %in_103 : f32
          %350 = arith.mulf %in, %in_101 : f32
          %351 = arith.addf %350, %349 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x64xf32>
        %167 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%166 : tensor<8x2x64xf32>) outs(%75 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = math.absf %in : f32
          %350 = arith.maximumf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<8x2xf32>
        %168 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%167 : tensor<8x2xf32>) outs(%74 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = arith.mulf %in, %cst : f32
          linalg.yield %349 : f32
        } -> tensor<8x2xf32>
        %169 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%166, %168 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%73 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %in, %349 : f32
          %351 = arith.cmpf une, %350, %350 : f32
          %352 = arith.select %351, %cst_1, %350 : f32
          %353 = arith.cmpf oeq, %352, %cst_2 : f32
          %354 = arith.select %353, %cst_3, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_4 : f32
          %356 = arith.select %355, %cst_5, %354 : f32
          %357 = math.roundeven %356 : f32
          %358 = arith.cmpf ult, %357, %cst_6 : f32
          %359 = arith.select %358, %cst_6, %357 : f32
          %360 = arith.cmpf ugt, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.fptosi %361 : f32 to i8
          %363 = arith.extsi %362 : i8 to i32
          linalg.yield %363 : i32
        } -> tensor<8x2x64xi32>
        %170 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [12], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %171 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%170 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %31[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %172 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%170 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %32[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %173 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 12, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %174 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%173, %171, %expanded_31, %172 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%76 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %349 = arith.mulf %in_102, %in_103 : f32
          %350 = arith.mulf %in, %in_101 : f32
          %351 = arith.addf %350, %349 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x64xf32>
        %175 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%174 : tensor<8x2x64xf32>) outs(%75 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = math.absf %in : f32
          %350 = arith.maximumf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<8x2xf32>
        %176 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%175 : tensor<8x2xf32>) outs(%74 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = arith.mulf %in, %cst : f32
          linalg.yield %349 : f32
        } -> tensor<8x2xf32>
        %177 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%174, %176 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%73 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %in, %349 : f32
          %351 = arith.cmpf une, %350, %350 : f32
          %352 = arith.select %351, %cst_1, %350 : f32
          %353 = arith.cmpf oeq, %352, %cst_2 : f32
          %354 = arith.select %353, %cst_3, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_4 : f32
          %356 = arith.select %355, %cst_5, %354 : f32
          %357 = math.roundeven %356 : f32
          %358 = arith.cmpf ult, %357, %cst_6 : f32
          %359 = arith.select %358, %cst_6, %357 : f32
          %360 = arith.cmpf ugt, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.fptosi %361 : f32 to i8
          %363 = arith.extsi %362 : i8 to i32
          linalg.yield %363 : i32
        } -> tensor<8x2x64xi32>
        %178 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [13], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %179 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%178 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %31[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %180 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%178 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %32[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %181 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 13, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %182 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%181, %179, %expanded_33, %180 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%76 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %349 = arith.mulf %in_102, %in_103 : f32
          %350 = arith.mulf %in, %in_101 : f32
          %351 = arith.addf %350, %349 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x64xf32>
        %183 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%182 : tensor<8x2x64xf32>) outs(%75 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = math.absf %in : f32
          %350 = arith.maximumf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<8x2xf32>
        %184 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%183 : tensor<8x2xf32>) outs(%74 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = arith.mulf %in, %cst : f32
          linalg.yield %349 : f32
        } -> tensor<8x2xf32>
        %185 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%182, %184 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%73 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %in, %349 : f32
          %351 = arith.cmpf une, %350, %350 : f32
          %352 = arith.select %351, %cst_1, %350 : f32
          %353 = arith.cmpf oeq, %352, %cst_2 : f32
          %354 = arith.select %353, %cst_3, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_4 : f32
          %356 = arith.select %355, %cst_5, %354 : f32
          %357 = math.roundeven %356 : f32
          %358 = arith.cmpf ult, %357, %cst_6 : f32
          %359 = arith.select %358, %cst_6, %357 : f32
          %360 = arith.cmpf ugt, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.fptosi %361 : f32 to i8
          %363 = arith.extsi %362 : i8 to i32
          linalg.yield %363 : i32
        } -> tensor<8x2x64xi32>
        %186 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [14], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %187 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%186 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %31[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %188 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%186 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %32[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %189 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 14, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %190 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%189, %187, %expanded_35, %188 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%76 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %349 = arith.mulf %in_102, %in_103 : f32
          %350 = arith.mulf %in, %in_101 : f32
          %351 = arith.addf %350, %349 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x64xf32>
        %191 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%190 : tensor<8x2x64xf32>) outs(%75 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = math.absf %in : f32
          %350 = arith.maximumf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<8x2xf32>
        %192 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%191 : tensor<8x2xf32>) outs(%74 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = arith.mulf %in, %cst : f32
          linalg.yield %349 : f32
        } -> tensor<8x2xf32>
        %193 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%190, %192 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%73 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %in, %349 : f32
          %351 = arith.cmpf une, %350, %350 : f32
          %352 = arith.select %351, %cst_1, %350 : f32
          %353 = arith.cmpf oeq, %352, %cst_2 : f32
          %354 = arith.select %353, %cst_3, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_4 : f32
          %356 = arith.select %355, %cst_5, %354 : f32
          %357 = math.roundeven %356 : f32
          %358 = arith.cmpf ult, %357, %cst_6 : f32
          %359 = arith.select %358, %cst_6, %357 : f32
          %360 = arith.cmpf ugt, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.fptosi %361 : f32 to i8
          %363 = arith.extsi %362 : i8 to i32
          linalg.yield %363 : i32
        } -> tensor<8x2x64xi32>
        %194 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [15], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %195 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%194 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %31[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %196 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%194 : tensor<i64>) outs(%69 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %349 = arith.index_cast %in : i64 to index
          %350 = linalg.index 0 : index
          %extracted = tensor.extract %32[%349, %350] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %197 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 15, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %198 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%197, %195, %expanded_37, %196 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%76 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %349 = arith.mulf %in_102, %in_103 : f32
          %350 = arith.mulf %in, %in_101 : f32
          %351 = arith.addf %350, %349 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x64xf32>
        %199 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%198 : tensor<8x2x64xf32>) outs(%75 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = math.absf %in : f32
          %350 = arith.maximumf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<8x2xf32>
        %200 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%199 : tensor<8x2xf32>) outs(%74 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %349 = arith.mulf %in, %cst : f32
          linalg.yield %349 : f32
        } -> tensor<8x2xf32>
        %201 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%198, %200 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%73 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %in, %349 : f32
          %351 = arith.cmpf une, %350, %350 : f32
          %352 = arith.select %351, %cst_1, %350 : f32
          %353 = arith.cmpf oeq, %352, %cst_2 : f32
          %354 = arith.select %353, %cst_3, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_4 : f32
          %356 = arith.select %355, %cst_5, %354 : f32
          %357 = math.roundeven %356 : f32
          %358 = arith.cmpf ult, %357, %cst_6 : f32
          %359 = arith.select %358, %cst_6, %357 : f32
          %360 = arith.cmpf ugt, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.fptosi %361 : f32 to i8
          %363 = arith.extsi %362 : i8 to i32
          linalg.yield %363 : i32
        } -> tensor<8x2x64xi32>
        %202 = tensor.empty(%33) : tensor<8x2x?x16xf32>
        %203 = tensor.empty(%33) : tensor<8x2x?x16xi32>
        %204 = tensor.empty(%33) : tensor<8x?x64x16xi32>
        %205 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0, 1, 0, 0], sizes = [8, %33, 64, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x10x64x16xi8>> -> tensor<8x?x64x16xi8>
        %206 = linalg.fill ins(%c0_i32 : i32) outs(%203 : tensor<8x2x?x16xi32>) -> tensor<8x2x?x16xi32>
        %207 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%205 : tensor<8x?x64x16xi8>) outs(%204 : tensor<8x?x64x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %349 = arith.extsi %in : i8 to i32
          linalg.yield %349 : i32
        } -> tensor<8x?x64x16xi32>
        %208 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%81, %207 : tensor<8x2x64xi32>, tensor<8x?x64x16xi32>) outs(%206 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x?x16xi32>
        %209 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%208, %80 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%202 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.sitofp %in : i32 to f32
          %350 = arith.mulf %349, %in_101 : f32
          %351 = arith.mulf %350, %17 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_38 = tensor.collapse_shape %209 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %210 = tensor.empty() : tensor<16xf32>
        %211 = linalg.fill ins(%cst_4 : f32) outs(%210 : tensor<16xf32>) -> tensor<16xf32>
        %212 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%70, %collapsed_38 : tensor<i64>, tensor<16x?xf32>) outs(%211 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %349 = linalg.index 1 : index
          %350 = arith.index_cast %349 : index to i64
          %351 = arith.cmpi sle, %350, %in : i64
          %352 = arith.select %351, %in_101, %cst_4 : f32
          %353 = arith.maximumf %352, %out : f32
          linalg.yield %353 : f32
        } -> tensor<16xf32>
        %213 = tensor.empty(%34) : tensor<16x?xi8>
        %214 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%70, %collapsed_38, %212 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%213 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %349 = linalg.index 1 : index
          %350 = arith.remsi %349, %c16 : index
          %351 = arith.divsi %349, %c16 : index
          %352 = arith.subf %in_101, %in_102 : f32
          %353 = math.exp %352 : f32
          %354 = arith.muli %351, %c16 overflow<nsw> : index
          %355 = arith.addi %350, %354 : index
          %356 = arith.index_cast %355 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %353, %cst_1 : f32
          %359 = arith.mulf %358, %cst_7 : f32
          %360 = arith.cmpf une, %359, %359 : f32
          %361 = arith.select %360, %cst_1, %359 : f32
          %362 = arith.cmpf oeq, %361, %cst_2 : f32
          %363 = arith.select %362, %cst_3, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_4 : f32
          %365 = arith.select %364, %cst_5, %363 : f32
          %366 = math.roundeven %365 : f32
          %367 = arith.cmpf ult, %366, %cst_6 : f32
          %368 = arith.select %367, %cst_6, %366 : f32
          %369 = arith.cmpf ugt, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.fptosi %370 : f32 to i8
          linalg.yield %371 : i8
        } -> tensor<16x?xi8>
        %215 = arith.muli %33, %c16 overflow<nsw> : index
        %expanded_39 = tensor.expand_shape %214 [[0, 1], [2]] output_shape [8, 2, %215] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %216 = linalg.fill ins(%cst_1 : f32) outs(%210 : tensor<16xf32>) -> tensor<16xf32>
        %217 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%214 : tensor<16x?xi8>) outs(%216 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %349 = arith.sitofp %in : i8 to f32
          %350 = arith.addf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<16xf32>
        %expanded_40 = tensor.expand_shape %217 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %218 = tensor.empty() : tensor<8x2x4x16xf32>
        %219 = tensor.empty() : tensor<8x2x4x16xi32>
        %220 = tensor.empty(%35) : tensor<8x4x?x16xi32>
        %221 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [0, 0, 0, 0], sizes = [8, 4, %35, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x80x16xi8>> -> tensor<8x4x?x16xi8>
        %222 = tensor.empty(%34) : tensor<8x2x?xi32>
        %223 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%221 : tensor<8x4x?x16xi8>) outs(%220 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %349 = arith.extsi %in : i8 to i32
          linalg.yield %349 : i32
        } -> tensor<8x4x?x16xi32>
        %224 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_39 : tensor<8x2x?xi8>) outs(%222 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %349 = arith.extsi %in : i8 to i32
          linalg.yield %349 : i32
        } -> tensor<8x2x?xi32>
        %225 = linalg.fill ins(%c0_i32 : i32) outs(%219 : tensor<8x2x4x16xi32>) -> tensor<8x2x4x16xi32>
        %226 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%224, %223 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%225 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x4x16xi32>
        %227 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%226, %expanded_40 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%218 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %349, %cst_7 : f32
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %350 : f32
          %353 = arith.mulf %352, %18 : f32
          linalg.yield %353 : f32
        } -> tensor<8x2x4x16xf32>
        %228 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%89, %207 : tensor<8x2x64xi32>, tensor<8x?x64x16xi32>) outs(%206 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x?x16xi32>
        %229 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%228, %88 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%202 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.sitofp %in : i32 to f32
          %350 = arith.mulf %349, %in_101 : f32
          %351 = arith.mulf %350, %17 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_41 = tensor.collapse_shape %229 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %230 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%82, %collapsed_41 : tensor<i64>, tensor<16x?xf32>) outs(%211 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %349 = linalg.index 1 : index
          %350 = arith.index_cast %349 : index to i64
          %351 = arith.cmpi sle, %350, %in : i64
          %352 = arith.select %351, %in_101, %cst_4 : f32
          %353 = arith.maximumf %352, %out : f32
          linalg.yield %353 : f32
        } -> tensor<16xf32>
        %231 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%82, %collapsed_41, %230 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%213 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %349 = linalg.index 1 : index
          %350 = arith.remsi %349, %c16 : index
          %351 = arith.divsi %349, %c16 : index
          %352 = arith.subf %in_101, %in_102 : f32
          %353 = math.exp %352 : f32
          %354 = arith.muli %351, %c16 overflow<nsw> : index
          %355 = arith.addi %350, %354 : index
          %356 = arith.index_cast %355 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %353, %cst_1 : f32
          %359 = arith.mulf %358, %cst_7 : f32
          %360 = arith.cmpf une, %359, %359 : f32
          %361 = arith.select %360, %cst_1, %359 : f32
          %362 = arith.cmpf oeq, %361, %cst_2 : f32
          %363 = arith.select %362, %cst_3, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_4 : f32
          %365 = arith.select %364, %cst_5, %363 : f32
          %366 = math.roundeven %365 : f32
          %367 = arith.cmpf ult, %366, %cst_6 : f32
          %368 = arith.select %367, %cst_6, %366 : f32
          %369 = arith.cmpf ugt, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.fptosi %370 : f32 to i8
          linalg.yield %371 : i8
        } -> tensor<16x?xi8>
        %expanded_42 = tensor.expand_shape %231 [[0, 1], [2]] output_shape [8, 2, %215] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %232 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%231 : tensor<16x?xi8>) outs(%216 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %349 = arith.sitofp %in : i8 to f32
          %350 = arith.addf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<16xf32>
        %expanded_43 = tensor.expand_shape %232 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %233 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_42 : tensor<8x2x?xi8>) outs(%222 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %349 = arith.extsi %in : i8 to i32
          linalg.yield %349 : i32
        } -> tensor<8x2x?xi32>
        %234 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%233, %223 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%225 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x4x16xi32>
        %235 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%234, %expanded_43 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%218 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %349, %cst_7 : f32
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %350 : f32
          %353 = arith.mulf %352, %18 : f32
          linalg.yield %353 : f32
        } -> tensor<8x2x4x16xf32>
        %236 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%97, %207 : tensor<8x2x64xi32>, tensor<8x?x64x16xi32>) outs(%206 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x?x16xi32>
        %237 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%236, %96 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%202 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.sitofp %in : i32 to f32
          %350 = arith.mulf %349, %in_101 : f32
          %351 = arith.mulf %350, %17 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_44 = tensor.collapse_shape %237 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %238 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%90, %collapsed_44 : tensor<i64>, tensor<16x?xf32>) outs(%211 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %349 = linalg.index 1 : index
          %350 = arith.index_cast %349 : index to i64
          %351 = arith.cmpi sle, %350, %in : i64
          %352 = arith.select %351, %in_101, %cst_4 : f32
          %353 = arith.maximumf %352, %out : f32
          linalg.yield %353 : f32
        } -> tensor<16xf32>
        %239 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%90, %collapsed_44, %238 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%213 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %349 = linalg.index 1 : index
          %350 = arith.remsi %349, %c16 : index
          %351 = arith.divsi %349, %c16 : index
          %352 = arith.subf %in_101, %in_102 : f32
          %353 = math.exp %352 : f32
          %354 = arith.muli %351, %c16 overflow<nsw> : index
          %355 = arith.addi %350, %354 : index
          %356 = arith.index_cast %355 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %353, %cst_1 : f32
          %359 = arith.mulf %358, %cst_7 : f32
          %360 = arith.cmpf une, %359, %359 : f32
          %361 = arith.select %360, %cst_1, %359 : f32
          %362 = arith.cmpf oeq, %361, %cst_2 : f32
          %363 = arith.select %362, %cst_3, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_4 : f32
          %365 = arith.select %364, %cst_5, %363 : f32
          %366 = math.roundeven %365 : f32
          %367 = arith.cmpf ult, %366, %cst_6 : f32
          %368 = arith.select %367, %cst_6, %366 : f32
          %369 = arith.cmpf ugt, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.fptosi %370 : f32 to i8
          linalg.yield %371 : i8
        } -> tensor<16x?xi8>
        %expanded_45 = tensor.expand_shape %239 [[0, 1], [2]] output_shape [8, 2, %215] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %240 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%239 : tensor<16x?xi8>) outs(%216 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %349 = arith.sitofp %in : i8 to f32
          %350 = arith.addf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<16xf32>
        %expanded_46 = tensor.expand_shape %240 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %241 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_45 : tensor<8x2x?xi8>) outs(%222 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %349 = arith.extsi %in : i8 to i32
          linalg.yield %349 : i32
        } -> tensor<8x2x?xi32>
        %242 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%241, %223 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%225 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x4x16xi32>
        %243 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%242, %expanded_46 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%218 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %349, %cst_7 : f32
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %350 : f32
          %353 = arith.mulf %352, %18 : f32
          linalg.yield %353 : f32
        } -> tensor<8x2x4x16xf32>
        %244 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%105, %207 : tensor<8x2x64xi32>, tensor<8x?x64x16xi32>) outs(%206 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x?x16xi32>
        %245 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%244, %104 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%202 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.sitofp %in : i32 to f32
          %350 = arith.mulf %349, %in_101 : f32
          %351 = arith.mulf %350, %17 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_47 = tensor.collapse_shape %245 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %246 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%98, %collapsed_47 : tensor<i64>, tensor<16x?xf32>) outs(%211 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %349 = linalg.index 1 : index
          %350 = arith.index_cast %349 : index to i64
          %351 = arith.cmpi sle, %350, %in : i64
          %352 = arith.select %351, %in_101, %cst_4 : f32
          %353 = arith.maximumf %352, %out : f32
          linalg.yield %353 : f32
        } -> tensor<16xf32>
        %247 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%98, %collapsed_47, %246 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%213 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %349 = linalg.index 1 : index
          %350 = arith.remsi %349, %c16 : index
          %351 = arith.divsi %349, %c16 : index
          %352 = arith.subf %in_101, %in_102 : f32
          %353 = math.exp %352 : f32
          %354 = arith.muli %351, %c16 overflow<nsw> : index
          %355 = arith.addi %350, %354 : index
          %356 = arith.index_cast %355 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %353, %cst_1 : f32
          %359 = arith.mulf %358, %cst_7 : f32
          %360 = arith.cmpf une, %359, %359 : f32
          %361 = arith.select %360, %cst_1, %359 : f32
          %362 = arith.cmpf oeq, %361, %cst_2 : f32
          %363 = arith.select %362, %cst_3, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_4 : f32
          %365 = arith.select %364, %cst_5, %363 : f32
          %366 = math.roundeven %365 : f32
          %367 = arith.cmpf ult, %366, %cst_6 : f32
          %368 = arith.select %367, %cst_6, %366 : f32
          %369 = arith.cmpf ugt, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.fptosi %370 : f32 to i8
          linalg.yield %371 : i8
        } -> tensor<16x?xi8>
        %expanded_48 = tensor.expand_shape %247 [[0, 1], [2]] output_shape [8, 2, %215] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %248 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%247 : tensor<16x?xi8>) outs(%216 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %349 = arith.sitofp %in : i8 to f32
          %350 = arith.addf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<16xf32>
        %expanded_49 = tensor.expand_shape %248 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %249 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_48 : tensor<8x2x?xi8>) outs(%222 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %349 = arith.extsi %in : i8 to i32
          linalg.yield %349 : i32
        } -> tensor<8x2x?xi32>
        %250 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%249, %223 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%225 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x4x16xi32>
        %251 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%250, %expanded_49 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%218 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %349, %cst_7 : f32
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %350 : f32
          %353 = arith.mulf %352, %18 : f32
          linalg.yield %353 : f32
        } -> tensor<8x2x4x16xf32>
        %252 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%113, %207 : tensor<8x2x64xi32>, tensor<8x?x64x16xi32>) outs(%206 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x?x16xi32>
        %253 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%252, %112 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%202 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.sitofp %in : i32 to f32
          %350 = arith.mulf %349, %in_101 : f32
          %351 = arith.mulf %350, %17 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_50 = tensor.collapse_shape %253 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %254 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%106, %collapsed_50 : tensor<i64>, tensor<16x?xf32>) outs(%211 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %349 = linalg.index 1 : index
          %350 = arith.index_cast %349 : index to i64
          %351 = arith.cmpi sle, %350, %in : i64
          %352 = arith.select %351, %in_101, %cst_4 : f32
          %353 = arith.maximumf %352, %out : f32
          linalg.yield %353 : f32
        } -> tensor<16xf32>
        %255 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%106, %collapsed_50, %254 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%213 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %349 = linalg.index 1 : index
          %350 = arith.remsi %349, %c16 : index
          %351 = arith.divsi %349, %c16 : index
          %352 = arith.subf %in_101, %in_102 : f32
          %353 = math.exp %352 : f32
          %354 = arith.muli %351, %c16 overflow<nsw> : index
          %355 = arith.addi %350, %354 : index
          %356 = arith.index_cast %355 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %353, %cst_1 : f32
          %359 = arith.mulf %358, %cst_7 : f32
          %360 = arith.cmpf une, %359, %359 : f32
          %361 = arith.select %360, %cst_1, %359 : f32
          %362 = arith.cmpf oeq, %361, %cst_2 : f32
          %363 = arith.select %362, %cst_3, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_4 : f32
          %365 = arith.select %364, %cst_5, %363 : f32
          %366 = math.roundeven %365 : f32
          %367 = arith.cmpf ult, %366, %cst_6 : f32
          %368 = arith.select %367, %cst_6, %366 : f32
          %369 = arith.cmpf ugt, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.fptosi %370 : f32 to i8
          linalg.yield %371 : i8
        } -> tensor<16x?xi8>
        %expanded_51 = tensor.expand_shape %255 [[0, 1], [2]] output_shape [8, 2, %215] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %256 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%255 : tensor<16x?xi8>) outs(%216 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %349 = arith.sitofp %in : i8 to f32
          %350 = arith.addf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<16xf32>
        %expanded_52 = tensor.expand_shape %256 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %257 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_51 : tensor<8x2x?xi8>) outs(%222 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %349 = arith.extsi %in : i8 to i32
          linalg.yield %349 : i32
        } -> tensor<8x2x?xi32>
        %258 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%257, %223 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%225 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x4x16xi32>
        %259 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%258, %expanded_52 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%218 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %349, %cst_7 : f32
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %350 : f32
          %353 = arith.mulf %352, %18 : f32
          linalg.yield %353 : f32
        } -> tensor<8x2x4x16xf32>
        %260 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%121, %207 : tensor<8x2x64xi32>, tensor<8x?x64x16xi32>) outs(%206 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x?x16xi32>
        %261 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%260, %120 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%202 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.sitofp %in : i32 to f32
          %350 = arith.mulf %349, %in_101 : f32
          %351 = arith.mulf %350, %17 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_53 = tensor.collapse_shape %261 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %262 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%114, %collapsed_53 : tensor<i64>, tensor<16x?xf32>) outs(%211 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %349 = linalg.index 1 : index
          %350 = arith.index_cast %349 : index to i64
          %351 = arith.cmpi sle, %350, %in : i64
          %352 = arith.select %351, %in_101, %cst_4 : f32
          %353 = arith.maximumf %352, %out : f32
          linalg.yield %353 : f32
        } -> tensor<16xf32>
        %263 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%114, %collapsed_53, %262 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%213 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %349 = linalg.index 1 : index
          %350 = arith.remsi %349, %c16 : index
          %351 = arith.divsi %349, %c16 : index
          %352 = arith.subf %in_101, %in_102 : f32
          %353 = math.exp %352 : f32
          %354 = arith.muli %351, %c16 overflow<nsw> : index
          %355 = arith.addi %350, %354 : index
          %356 = arith.index_cast %355 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %353, %cst_1 : f32
          %359 = arith.mulf %358, %cst_7 : f32
          %360 = arith.cmpf une, %359, %359 : f32
          %361 = arith.select %360, %cst_1, %359 : f32
          %362 = arith.cmpf oeq, %361, %cst_2 : f32
          %363 = arith.select %362, %cst_3, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_4 : f32
          %365 = arith.select %364, %cst_5, %363 : f32
          %366 = math.roundeven %365 : f32
          %367 = arith.cmpf ult, %366, %cst_6 : f32
          %368 = arith.select %367, %cst_6, %366 : f32
          %369 = arith.cmpf ugt, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.fptosi %370 : f32 to i8
          linalg.yield %371 : i8
        } -> tensor<16x?xi8>
        %expanded_54 = tensor.expand_shape %263 [[0, 1], [2]] output_shape [8, 2, %215] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %264 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%263 : tensor<16x?xi8>) outs(%216 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %349 = arith.sitofp %in : i8 to f32
          %350 = arith.addf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<16xf32>
        %expanded_55 = tensor.expand_shape %264 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %265 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_54 : tensor<8x2x?xi8>) outs(%222 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %349 = arith.extsi %in : i8 to i32
          linalg.yield %349 : i32
        } -> tensor<8x2x?xi32>
        %266 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%265, %223 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%225 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x4x16xi32>
        %267 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%266, %expanded_55 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%218 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %349, %cst_7 : f32
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %350 : f32
          %353 = arith.mulf %352, %18 : f32
          linalg.yield %353 : f32
        } -> tensor<8x2x4x16xf32>
        %268 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%129, %207 : tensor<8x2x64xi32>, tensor<8x?x64x16xi32>) outs(%206 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x?x16xi32>
        %269 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%268, %128 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%202 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.sitofp %in : i32 to f32
          %350 = arith.mulf %349, %in_101 : f32
          %351 = arith.mulf %350, %17 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_56 = tensor.collapse_shape %269 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %270 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%122, %collapsed_56 : tensor<i64>, tensor<16x?xf32>) outs(%211 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %349 = linalg.index 1 : index
          %350 = arith.index_cast %349 : index to i64
          %351 = arith.cmpi sle, %350, %in : i64
          %352 = arith.select %351, %in_101, %cst_4 : f32
          %353 = arith.maximumf %352, %out : f32
          linalg.yield %353 : f32
        } -> tensor<16xf32>
        %271 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%122, %collapsed_56, %270 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%213 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %349 = linalg.index 1 : index
          %350 = arith.remsi %349, %c16 : index
          %351 = arith.divsi %349, %c16 : index
          %352 = arith.subf %in_101, %in_102 : f32
          %353 = math.exp %352 : f32
          %354 = arith.muli %351, %c16 overflow<nsw> : index
          %355 = arith.addi %350, %354 : index
          %356 = arith.index_cast %355 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %353, %cst_1 : f32
          %359 = arith.mulf %358, %cst_7 : f32
          %360 = arith.cmpf une, %359, %359 : f32
          %361 = arith.select %360, %cst_1, %359 : f32
          %362 = arith.cmpf oeq, %361, %cst_2 : f32
          %363 = arith.select %362, %cst_3, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_4 : f32
          %365 = arith.select %364, %cst_5, %363 : f32
          %366 = math.roundeven %365 : f32
          %367 = arith.cmpf ult, %366, %cst_6 : f32
          %368 = arith.select %367, %cst_6, %366 : f32
          %369 = arith.cmpf ugt, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.fptosi %370 : f32 to i8
          linalg.yield %371 : i8
        } -> tensor<16x?xi8>
        %expanded_57 = tensor.expand_shape %271 [[0, 1], [2]] output_shape [8, 2, %215] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %272 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%271 : tensor<16x?xi8>) outs(%216 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %349 = arith.sitofp %in : i8 to f32
          %350 = arith.addf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<16xf32>
        %expanded_58 = tensor.expand_shape %272 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %273 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_57 : tensor<8x2x?xi8>) outs(%222 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %349 = arith.extsi %in : i8 to i32
          linalg.yield %349 : i32
        } -> tensor<8x2x?xi32>
        %274 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%273, %223 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%225 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x4x16xi32>
        %275 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%274, %expanded_58 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%218 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %349, %cst_7 : f32
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %350 : f32
          %353 = arith.mulf %352, %18 : f32
          linalg.yield %353 : f32
        } -> tensor<8x2x4x16xf32>
        %276 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%137, %207 : tensor<8x2x64xi32>, tensor<8x?x64x16xi32>) outs(%206 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x?x16xi32>
        %277 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%276, %136 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%202 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.sitofp %in : i32 to f32
          %350 = arith.mulf %349, %in_101 : f32
          %351 = arith.mulf %350, %17 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_59 = tensor.collapse_shape %277 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %278 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%130, %collapsed_59 : tensor<i64>, tensor<16x?xf32>) outs(%211 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %349 = linalg.index 1 : index
          %350 = arith.index_cast %349 : index to i64
          %351 = arith.cmpi sle, %350, %in : i64
          %352 = arith.select %351, %in_101, %cst_4 : f32
          %353 = arith.maximumf %352, %out : f32
          linalg.yield %353 : f32
        } -> tensor<16xf32>
        %279 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%130, %collapsed_59, %278 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%213 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %349 = linalg.index 1 : index
          %350 = arith.remsi %349, %c16 : index
          %351 = arith.divsi %349, %c16 : index
          %352 = arith.subf %in_101, %in_102 : f32
          %353 = math.exp %352 : f32
          %354 = arith.muli %351, %c16 overflow<nsw> : index
          %355 = arith.addi %350, %354 : index
          %356 = arith.index_cast %355 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %353, %cst_1 : f32
          %359 = arith.mulf %358, %cst_7 : f32
          %360 = arith.cmpf une, %359, %359 : f32
          %361 = arith.select %360, %cst_1, %359 : f32
          %362 = arith.cmpf oeq, %361, %cst_2 : f32
          %363 = arith.select %362, %cst_3, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_4 : f32
          %365 = arith.select %364, %cst_5, %363 : f32
          %366 = math.roundeven %365 : f32
          %367 = arith.cmpf ult, %366, %cst_6 : f32
          %368 = arith.select %367, %cst_6, %366 : f32
          %369 = arith.cmpf ugt, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.fptosi %370 : f32 to i8
          linalg.yield %371 : i8
        } -> tensor<16x?xi8>
        %expanded_60 = tensor.expand_shape %279 [[0, 1], [2]] output_shape [8, 2, %215] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %280 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%279 : tensor<16x?xi8>) outs(%216 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %349 = arith.sitofp %in : i8 to f32
          %350 = arith.addf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<16xf32>
        %expanded_61 = tensor.expand_shape %280 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %281 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_60 : tensor<8x2x?xi8>) outs(%222 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %349 = arith.extsi %in : i8 to i32
          linalg.yield %349 : i32
        } -> tensor<8x2x?xi32>
        %282 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%281, %223 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%225 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x4x16xi32>
        %283 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%282, %expanded_61 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%218 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %349, %cst_7 : f32
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %350 : f32
          %353 = arith.mulf %352, %18 : f32
          linalg.yield %353 : f32
        } -> tensor<8x2x4x16xf32>
        %284 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%145, %207 : tensor<8x2x64xi32>, tensor<8x?x64x16xi32>) outs(%206 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x?x16xi32>
        %285 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%284, %144 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%202 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.sitofp %in : i32 to f32
          %350 = arith.mulf %349, %in_101 : f32
          %351 = arith.mulf %350, %17 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_62 = tensor.collapse_shape %285 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %286 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%138, %collapsed_62 : tensor<i64>, tensor<16x?xf32>) outs(%211 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %349 = linalg.index 1 : index
          %350 = arith.index_cast %349 : index to i64
          %351 = arith.cmpi sle, %350, %in : i64
          %352 = arith.select %351, %in_101, %cst_4 : f32
          %353 = arith.maximumf %352, %out : f32
          linalg.yield %353 : f32
        } -> tensor<16xf32>
        %287 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%138, %collapsed_62, %286 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%213 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %349 = linalg.index 1 : index
          %350 = arith.remsi %349, %c16 : index
          %351 = arith.divsi %349, %c16 : index
          %352 = arith.subf %in_101, %in_102 : f32
          %353 = math.exp %352 : f32
          %354 = arith.muli %351, %c16 overflow<nsw> : index
          %355 = arith.addi %350, %354 : index
          %356 = arith.index_cast %355 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %353, %cst_1 : f32
          %359 = arith.mulf %358, %cst_7 : f32
          %360 = arith.cmpf une, %359, %359 : f32
          %361 = arith.select %360, %cst_1, %359 : f32
          %362 = arith.cmpf oeq, %361, %cst_2 : f32
          %363 = arith.select %362, %cst_3, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_4 : f32
          %365 = arith.select %364, %cst_5, %363 : f32
          %366 = math.roundeven %365 : f32
          %367 = arith.cmpf ult, %366, %cst_6 : f32
          %368 = arith.select %367, %cst_6, %366 : f32
          %369 = arith.cmpf ugt, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.fptosi %370 : f32 to i8
          linalg.yield %371 : i8
        } -> tensor<16x?xi8>
        %expanded_63 = tensor.expand_shape %287 [[0, 1], [2]] output_shape [8, 2, %215] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %288 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%287 : tensor<16x?xi8>) outs(%216 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %349 = arith.sitofp %in : i8 to f32
          %350 = arith.addf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<16xf32>
        %expanded_64 = tensor.expand_shape %288 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %289 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_63 : tensor<8x2x?xi8>) outs(%222 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %349 = arith.extsi %in : i8 to i32
          linalg.yield %349 : i32
        } -> tensor<8x2x?xi32>
        %290 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%289, %223 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%225 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x4x16xi32>
        %291 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%290, %expanded_64 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%218 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %349, %cst_7 : f32
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %350 : f32
          %353 = arith.mulf %352, %18 : f32
          linalg.yield %353 : f32
        } -> tensor<8x2x4x16xf32>
        %292 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%153, %207 : tensor<8x2x64xi32>, tensor<8x?x64x16xi32>) outs(%206 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x?x16xi32>
        %293 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%292, %152 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%202 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.sitofp %in : i32 to f32
          %350 = arith.mulf %349, %in_101 : f32
          %351 = arith.mulf %350, %17 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_65 = tensor.collapse_shape %293 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %294 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%146, %collapsed_65 : tensor<i64>, tensor<16x?xf32>) outs(%211 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %349 = linalg.index 1 : index
          %350 = arith.index_cast %349 : index to i64
          %351 = arith.cmpi sle, %350, %in : i64
          %352 = arith.select %351, %in_101, %cst_4 : f32
          %353 = arith.maximumf %352, %out : f32
          linalg.yield %353 : f32
        } -> tensor<16xf32>
        %295 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%146, %collapsed_65, %294 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%213 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %349 = linalg.index 1 : index
          %350 = arith.remsi %349, %c16 : index
          %351 = arith.divsi %349, %c16 : index
          %352 = arith.subf %in_101, %in_102 : f32
          %353 = math.exp %352 : f32
          %354 = arith.muli %351, %c16 overflow<nsw> : index
          %355 = arith.addi %350, %354 : index
          %356 = arith.index_cast %355 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %353, %cst_1 : f32
          %359 = arith.mulf %358, %cst_7 : f32
          %360 = arith.cmpf une, %359, %359 : f32
          %361 = arith.select %360, %cst_1, %359 : f32
          %362 = arith.cmpf oeq, %361, %cst_2 : f32
          %363 = arith.select %362, %cst_3, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_4 : f32
          %365 = arith.select %364, %cst_5, %363 : f32
          %366 = math.roundeven %365 : f32
          %367 = arith.cmpf ult, %366, %cst_6 : f32
          %368 = arith.select %367, %cst_6, %366 : f32
          %369 = arith.cmpf ugt, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.fptosi %370 : f32 to i8
          linalg.yield %371 : i8
        } -> tensor<16x?xi8>
        %expanded_66 = tensor.expand_shape %295 [[0, 1], [2]] output_shape [8, 2, %215] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %296 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%295 : tensor<16x?xi8>) outs(%216 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %349 = arith.sitofp %in : i8 to f32
          %350 = arith.addf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<16xf32>
        %expanded_67 = tensor.expand_shape %296 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %297 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_66 : tensor<8x2x?xi8>) outs(%222 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %349 = arith.extsi %in : i8 to i32
          linalg.yield %349 : i32
        } -> tensor<8x2x?xi32>
        %298 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%297, %223 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%225 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x4x16xi32>
        %299 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%298, %expanded_67 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%218 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %349, %cst_7 : f32
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %350 : f32
          %353 = arith.mulf %352, %18 : f32
          linalg.yield %353 : f32
        } -> tensor<8x2x4x16xf32>
        %300 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%161, %207 : tensor<8x2x64xi32>, tensor<8x?x64x16xi32>) outs(%206 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x?x16xi32>
        %301 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%300, %160 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%202 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.sitofp %in : i32 to f32
          %350 = arith.mulf %349, %in_101 : f32
          %351 = arith.mulf %350, %17 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_68 = tensor.collapse_shape %301 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %302 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%154, %collapsed_68 : tensor<i64>, tensor<16x?xf32>) outs(%211 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %349 = linalg.index 1 : index
          %350 = arith.index_cast %349 : index to i64
          %351 = arith.cmpi sle, %350, %in : i64
          %352 = arith.select %351, %in_101, %cst_4 : f32
          %353 = arith.maximumf %352, %out : f32
          linalg.yield %353 : f32
        } -> tensor<16xf32>
        %303 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%154, %collapsed_68, %302 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%213 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %349 = linalg.index 1 : index
          %350 = arith.remsi %349, %c16 : index
          %351 = arith.divsi %349, %c16 : index
          %352 = arith.subf %in_101, %in_102 : f32
          %353 = math.exp %352 : f32
          %354 = arith.muli %351, %c16 overflow<nsw> : index
          %355 = arith.addi %350, %354 : index
          %356 = arith.index_cast %355 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %353, %cst_1 : f32
          %359 = arith.mulf %358, %cst_7 : f32
          %360 = arith.cmpf une, %359, %359 : f32
          %361 = arith.select %360, %cst_1, %359 : f32
          %362 = arith.cmpf oeq, %361, %cst_2 : f32
          %363 = arith.select %362, %cst_3, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_4 : f32
          %365 = arith.select %364, %cst_5, %363 : f32
          %366 = math.roundeven %365 : f32
          %367 = arith.cmpf ult, %366, %cst_6 : f32
          %368 = arith.select %367, %cst_6, %366 : f32
          %369 = arith.cmpf ugt, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.fptosi %370 : f32 to i8
          linalg.yield %371 : i8
        } -> tensor<16x?xi8>
        %expanded_69 = tensor.expand_shape %303 [[0, 1], [2]] output_shape [8, 2, %215] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %304 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%303 : tensor<16x?xi8>) outs(%216 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %349 = arith.sitofp %in : i8 to f32
          %350 = arith.addf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<16xf32>
        %expanded_70 = tensor.expand_shape %304 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %305 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_69 : tensor<8x2x?xi8>) outs(%222 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %349 = arith.extsi %in : i8 to i32
          linalg.yield %349 : i32
        } -> tensor<8x2x?xi32>
        %306 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%305, %223 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%225 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x4x16xi32>
        %307 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%306, %expanded_70 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%218 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %349, %cst_7 : f32
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %350 : f32
          %353 = arith.mulf %352, %18 : f32
          linalg.yield %353 : f32
        } -> tensor<8x2x4x16xf32>
        %308 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%169, %207 : tensor<8x2x64xi32>, tensor<8x?x64x16xi32>) outs(%206 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x?x16xi32>
        %309 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%308, %168 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%202 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.sitofp %in : i32 to f32
          %350 = arith.mulf %349, %in_101 : f32
          %351 = arith.mulf %350, %17 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_71 = tensor.collapse_shape %309 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %310 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%162, %collapsed_71 : tensor<i64>, tensor<16x?xf32>) outs(%211 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %349 = linalg.index 1 : index
          %350 = arith.index_cast %349 : index to i64
          %351 = arith.cmpi sle, %350, %in : i64
          %352 = arith.select %351, %in_101, %cst_4 : f32
          %353 = arith.maximumf %352, %out : f32
          linalg.yield %353 : f32
        } -> tensor<16xf32>
        %311 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%162, %collapsed_71, %310 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%213 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %349 = linalg.index 1 : index
          %350 = arith.remsi %349, %c16 : index
          %351 = arith.divsi %349, %c16 : index
          %352 = arith.subf %in_101, %in_102 : f32
          %353 = math.exp %352 : f32
          %354 = arith.muli %351, %c16 overflow<nsw> : index
          %355 = arith.addi %350, %354 : index
          %356 = arith.index_cast %355 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %353, %cst_1 : f32
          %359 = arith.mulf %358, %cst_7 : f32
          %360 = arith.cmpf une, %359, %359 : f32
          %361 = arith.select %360, %cst_1, %359 : f32
          %362 = arith.cmpf oeq, %361, %cst_2 : f32
          %363 = arith.select %362, %cst_3, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_4 : f32
          %365 = arith.select %364, %cst_5, %363 : f32
          %366 = math.roundeven %365 : f32
          %367 = arith.cmpf ult, %366, %cst_6 : f32
          %368 = arith.select %367, %cst_6, %366 : f32
          %369 = arith.cmpf ugt, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.fptosi %370 : f32 to i8
          linalg.yield %371 : i8
        } -> tensor<16x?xi8>
        %expanded_72 = tensor.expand_shape %311 [[0, 1], [2]] output_shape [8, 2, %215] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %312 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%311 : tensor<16x?xi8>) outs(%216 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %349 = arith.sitofp %in : i8 to f32
          %350 = arith.addf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<16xf32>
        %expanded_73 = tensor.expand_shape %312 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %313 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_72 : tensor<8x2x?xi8>) outs(%222 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %349 = arith.extsi %in : i8 to i32
          linalg.yield %349 : i32
        } -> tensor<8x2x?xi32>
        %314 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%313, %223 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%225 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x4x16xi32>
        %315 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%314, %expanded_73 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%218 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %349, %cst_7 : f32
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %350 : f32
          %353 = arith.mulf %352, %18 : f32
          linalg.yield %353 : f32
        } -> tensor<8x2x4x16xf32>
        %316 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%177, %207 : tensor<8x2x64xi32>, tensor<8x?x64x16xi32>) outs(%206 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x?x16xi32>
        %317 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%316, %176 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%202 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.sitofp %in : i32 to f32
          %350 = arith.mulf %349, %in_101 : f32
          %351 = arith.mulf %350, %17 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_74 = tensor.collapse_shape %317 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %318 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%170, %collapsed_74 : tensor<i64>, tensor<16x?xf32>) outs(%211 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %349 = linalg.index 1 : index
          %350 = arith.index_cast %349 : index to i64
          %351 = arith.cmpi sle, %350, %in : i64
          %352 = arith.select %351, %in_101, %cst_4 : f32
          %353 = arith.maximumf %352, %out : f32
          linalg.yield %353 : f32
        } -> tensor<16xf32>
        %319 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%170, %collapsed_74, %318 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%213 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %349 = linalg.index 1 : index
          %350 = arith.remsi %349, %c16 : index
          %351 = arith.divsi %349, %c16 : index
          %352 = arith.subf %in_101, %in_102 : f32
          %353 = math.exp %352 : f32
          %354 = arith.muli %351, %c16 overflow<nsw> : index
          %355 = arith.addi %350, %354 : index
          %356 = arith.index_cast %355 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %353, %cst_1 : f32
          %359 = arith.mulf %358, %cst_7 : f32
          %360 = arith.cmpf une, %359, %359 : f32
          %361 = arith.select %360, %cst_1, %359 : f32
          %362 = arith.cmpf oeq, %361, %cst_2 : f32
          %363 = arith.select %362, %cst_3, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_4 : f32
          %365 = arith.select %364, %cst_5, %363 : f32
          %366 = math.roundeven %365 : f32
          %367 = arith.cmpf ult, %366, %cst_6 : f32
          %368 = arith.select %367, %cst_6, %366 : f32
          %369 = arith.cmpf ugt, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.fptosi %370 : f32 to i8
          linalg.yield %371 : i8
        } -> tensor<16x?xi8>
        %expanded_75 = tensor.expand_shape %319 [[0, 1], [2]] output_shape [8, 2, %215] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %320 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%319 : tensor<16x?xi8>) outs(%216 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %349 = arith.sitofp %in : i8 to f32
          %350 = arith.addf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<16xf32>
        %expanded_76 = tensor.expand_shape %320 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %321 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_75 : tensor<8x2x?xi8>) outs(%222 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %349 = arith.extsi %in : i8 to i32
          linalg.yield %349 : i32
        } -> tensor<8x2x?xi32>
        %322 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%321, %223 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%225 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x4x16xi32>
        %323 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%322, %expanded_76 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%218 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %349, %cst_7 : f32
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %350 : f32
          %353 = arith.mulf %352, %18 : f32
          linalg.yield %353 : f32
        } -> tensor<8x2x4x16xf32>
        %324 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%185, %207 : tensor<8x2x64xi32>, tensor<8x?x64x16xi32>) outs(%206 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x?x16xi32>
        %325 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%324, %184 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%202 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.sitofp %in : i32 to f32
          %350 = arith.mulf %349, %in_101 : f32
          %351 = arith.mulf %350, %17 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_77 = tensor.collapse_shape %325 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %326 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%178, %collapsed_77 : tensor<i64>, tensor<16x?xf32>) outs(%211 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %349 = linalg.index 1 : index
          %350 = arith.index_cast %349 : index to i64
          %351 = arith.cmpi sle, %350, %in : i64
          %352 = arith.select %351, %in_101, %cst_4 : f32
          %353 = arith.maximumf %352, %out : f32
          linalg.yield %353 : f32
        } -> tensor<16xf32>
        %327 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%178, %collapsed_77, %326 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%213 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %349 = linalg.index 1 : index
          %350 = arith.remsi %349, %c16 : index
          %351 = arith.divsi %349, %c16 : index
          %352 = arith.subf %in_101, %in_102 : f32
          %353 = math.exp %352 : f32
          %354 = arith.muli %351, %c16 overflow<nsw> : index
          %355 = arith.addi %350, %354 : index
          %356 = arith.index_cast %355 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %353, %cst_1 : f32
          %359 = arith.mulf %358, %cst_7 : f32
          %360 = arith.cmpf une, %359, %359 : f32
          %361 = arith.select %360, %cst_1, %359 : f32
          %362 = arith.cmpf oeq, %361, %cst_2 : f32
          %363 = arith.select %362, %cst_3, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_4 : f32
          %365 = arith.select %364, %cst_5, %363 : f32
          %366 = math.roundeven %365 : f32
          %367 = arith.cmpf ult, %366, %cst_6 : f32
          %368 = arith.select %367, %cst_6, %366 : f32
          %369 = arith.cmpf ugt, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.fptosi %370 : f32 to i8
          linalg.yield %371 : i8
        } -> tensor<16x?xi8>
        %expanded_78 = tensor.expand_shape %327 [[0, 1], [2]] output_shape [8, 2, %215] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %328 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%327 : tensor<16x?xi8>) outs(%216 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %349 = arith.sitofp %in : i8 to f32
          %350 = arith.addf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<16xf32>
        %expanded_79 = tensor.expand_shape %328 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %329 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_78 : tensor<8x2x?xi8>) outs(%222 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %349 = arith.extsi %in : i8 to i32
          linalg.yield %349 : i32
        } -> tensor<8x2x?xi32>
        %330 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%329, %223 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%225 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x4x16xi32>
        %331 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%330, %expanded_79 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%218 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %349, %cst_7 : f32
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %350 : f32
          %353 = arith.mulf %352, %18 : f32
          linalg.yield %353 : f32
        } -> tensor<8x2x4x16xf32>
        %332 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%193, %207 : tensor<8x2x64xi32>, tensor<8x?x64x16xi32>) outs(%206 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x?x16xi32>
        %333 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%332, %192 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%202 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.sitofp %in : i32 to f32
          %350 = arith.mulf %349, %in_101 : f32
          %351 = arith.mulf %350, %17 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_80 = tensor.collapse_shape %333 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %334 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%186, %collapsed_80 : tensor<i64>, tensor<16x?xf32>) outs(%211 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %349 = linalg.index 1 : index
          %350 = arith.index_cast %349 : index to i64
          %351 = arith.cmpi sle, %350, %in : i64
          %352 = arith.select %351, %in_101, %cst_4 : f32
          %353 = arith.maximumf %352, %out : f32
          linalg.yield %353 : f32
        } -> tensor<16xf32>
        %335 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%186, %collapsed_80, %334 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%213 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %349 = linalg.index 1 : index
          %350 = arith.remsi %349, %c16 : index
          %351 = arith.divsi %349, %c16 : index
          %352 = arith.subf %in_101, %in_102 : f32
          %353 = math.exp %352 : f32
          %354 = arith.muli %351, %c16 overflow<nsw> : index
          %355 = arith.addi %350, %354 : index
          %356 = arith.index_cast %355 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %353, %cst_1 : f32
          %359 = arith.mulf %358, %cst_7 : f32
          %360 = arith.cmpf une, %359, %359 : f32
          %361 = arith.select %360, %cst_1, %359 : f32
          %362 = arith.cmpf oeq, %361, %cst_2 : f32
          %363 = arith.select %362, %cst_3, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_4 : f32
          %365 = arith.select %364, %cst_5, %363 : f32
          %366 = math.roundeven %365 : f32
          %367 = arith.cmpf ult, %366, %cst_6 : f32
          %368 = arith.select %367, %cst_6, %366 : f32
          %369 = arith.cmpf ugt, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.fptosi %370 : f32 to i8
          linalg.yield %371 : i8
        } -> tensor<16x?xi8>
        %expanded_81 = tensor.expand_shape %335 [[0, 1], [2]] output_shape [8, 2, %215] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %336 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%335 : tensor<16x?xi8>) outs(%216 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %349 = arith.sitofp %in : i8 to f32
          %350 = arith.addf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<16xf32>
        %expanded_82 = tensor.expand_shape %336 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %337 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_81 : tensor<8x2x?xi8>) outs(%222 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %349 = arith.extsi %in : i8 to i32
          linalg.yield %349 : i32
        } -> tensor<8x2x?xi32>
        %338 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%337, %223 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%225 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x4x16xi32>
        %339 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%338, %expanded_82 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%218 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %349, %cst_7 : f32
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %350 : f32
          %353 = arith.mulf %352, %18 : f32
          linalg.yield %353 : f32
        } -> tensor<8x2x4x16xf32>
        %340 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%201, %207 : tensor<8x2x64xi32>, tensor<8x?x64x16xi32>) outs(%206 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x?x16xi32>
        %341 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%340, %200 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%202 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.sitofp %in : i32 to f32
          %350 = arith.mulf %349, %in_101 : f32
          %351 = arith.mulf %350, %17 : f32
          linalg.yield %351 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_83 = tensor.collapse_shape %341 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %342 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%194, %collapsed_83 : tensor<i64>, tensor<16x?xf32>) outs(%211 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %349 = linalg.index 1 : index
          %350 = arith.index_cast %349 : index to i64
          %351 = arith.cmpi sle, %350, %in : i64
          %352 = arith.select %351, %in_101, %cst_4 : f32
          %353 = arith.maximumf %352, %out : f32
          linalg.yield %353 : f32
        } -> tensor<16xf32>
        %343 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%194, %collapsed_83, %342 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%213 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %349 = linalg.index 1 : index
          %350 = arith.remsi %349, %c16 : index
          %351 = arith.divsi %349, %c16 : index
          %352 = arith.subf %in_101, %in_102 : f32
          %353 = math.exp %352 : f32
          %354 = arith.muli %351, %c16 overflow<nsw> : index
          %355 = arith.addi %350, %354 : index
          %356 = arith.index_cast %355 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %353, %cst_1 : f32
          %359 = arith.mulf %358, %cst_7 : f32
          %360 = arith.cmpf une, %359, %359 : f32
          %361 = arith.select %360, %cst_1, %359 : f32
          %362 = arith.cmpf oeq, %361, %cst_2 : f32
          %363 = arith.select %362, %cst_3, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_4 : f32
          %365 = arith.select %364, %cst_5, %363 : f32
          %366 = math.roundeven %365 : f32
          %367 = arith.cmpf ult, %366, %cst_6 : f32
          %368 = arith.select %367, %cst_6, %366 : f32
          %369 = arith.cmpf ugt, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.fptosi %370 : f32 to i8
          linalg.yield %371 : i8
        } -> tensor<16x?xi8>
        %expanded_84 = tensor.expand_shape %343 [[0, 1], [2]] output_shape [8, 2, %215] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %344 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%343 : tensor<16x?xi8>) outs(%216 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %349 = arith.sitofp %in : i8 to f32
          %350 = arith.addf %349, %out : f32
          linalg.yield %350 : f32
        } -> tensor<16xf32>
        %expanded_85 = tensor.expand_shape %344 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %345 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_84 : tensor<8x2x?xi8>) outs(%222 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %349 = arith.extsi %in : i8 to i32
          linalg.yield %349 : i32
        } -> tensor<8x2x?xi32>
        %346 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%345, %223 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%225 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %349 = arith.muli %in, %in_101 : i32
          %350 = arith.addi %349, %out : i32
          linalg.yield %350 : i32
        } -> tensor<8x2x4x16xi32>
        %347 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%346, %expanded_85 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%218 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %349 = arith.divf %cst_0, %in_101 : f32
          %350 = arith.mulf %349, %cst_7 : f32
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %350 : f32
          %353 = arith.mulf %352, %18 : f32
          linalg.yield %353 : f32
        } -> tensor<8x2x4x16xf32>
        %348 = tensor.empty() : tensor<16x8x2x4x16xf32>
        %inserted_slice = tensor.insert_slice %227 into %348[0, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_86 = tensor.insert_slice %235 into %inserted_slice[1, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_87 = tensor.insert_slice %243 into %inserted_slice_86[2, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_88 = tensor.insert_slice %251 into %inserted_slice_87[3, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_89 = tensor.insert_slice %259 into %inserted_slice_88[4, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_90 = tensor.insert_slice %267 into %inserted_slice_89[5, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_91 = tensor.insert_slice %275 into %inserted_slice_90[6, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_92 = tensor.insert_slice %283 into %inserted_slice_91[7, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_93 = tensor.insert_slice %291 into %inserted_slice_92[8, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_94 = tensor.insert_slice %299 into %inserted_slice_93[9, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_95 = tensor.insert_slice %307 into %inserted_slice_94[10, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_96 = tensor.insert_slice %315 into %inserted_slice_95[11, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_97 = tensor.insert_slice %323 into %inserted_slice_96[12, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_98 = tensor.insert_slice %331 into %inserted_slice_97[13, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_99 = tensor.insert_slice %339 into %inserted_slice_98[14, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_100 = tensor.insert_slice %347 into %inserted_slice_99[15, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        iree_tensor_ext.dispatch.tensor.store %inserted_slice_100, %27, offsets = [0, 0, 0, 0, 0], sizes = [16, 8, 2, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<16x8x2x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x4x16xf32>>
        return
      }
    }
  }
}
