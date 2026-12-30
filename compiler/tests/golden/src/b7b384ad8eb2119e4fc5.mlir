hal.executable public @prefill$async_dispatch_104 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 64 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_104_matmul_like_8x2x4x16xD_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2, %arg3)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_104_matmul_like_8x2x4x16xD_i32() {
        %c32_i64 = arith.constant 32 : i64
        %c0_i64 = arith.constant 0 : i64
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
        %15 = arith.extui %4 : i32 to i64
        %16 = arith.extui %5 : i32 to i64
        %17 = arith.shli %16, %c32_i64 : i64
        %18 = arith.ori %15, %17 : i64
        %19 = arith.index_castui %18 : i64 to index
        %20 = arith.index_castui %6 : i32 to index
        %21 = arith.bitcast %7 : i32 to f32
        %22 = arith.bitcast %8 : i32 to f32
        %23 = arith.index_castui %9 : i32 to index
        %24:8 = util.assume.int 
            %10[<umin = 131072, umax = 131072, udiv = 131072>, <umin = 123456, umax = 123456, udiv = 123456>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 123456, umax = 123456, udiv = 123456>], 
            %11[<umin = 131072, umax = 131072, udiv = 131072>, <umin = 123456, umax = 123456, udiv = 123456>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 123456, umax = 123456, udiv = 123456>], 
            %12[<umin = 65536, umax = 65536, udiv = 65536>, <umin = 106496, umax = 106496, udiv = 106496>, <umin = 65536, umax = 65536, udiv = 65536>, <umin = 106496, umax = 106496, udiv = 106496>], 
            %13[<umin = 196608, umax = 196608, udiv = 196608>, <umin = 188992, umax = 188992, udiv = 188992>, <umin = 196608, umax = 196608, udiv = 196608>, <umin = 188992, umax = 188992, udiv = 188992>], 
            %14[<umin = 0, umax = 128>, <umin = 0, umax = 64>, <umin = 0, umax = 128>, <umin = 0, umax = 64>], 
            %19<umin = 0, umax = 9007199254740991>, 
            %20<umin = 0, umax = 80>, 
            %23[<umin = 0, umax = 0>, <umin = 64, umax = 64, udiv = 64>, <umin = 0, umax = 0>, <umin = 64, umax = 64, udiv = 64>]
          : index, index, index, index, index, index, index, index
        %25 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%24#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>>
        %26 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>>
        %27 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c782592) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>>
        %28 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c766208) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>>
        %29 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%24#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>>
        %30 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x8x64xi8>>
        %31 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%24#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x80x16xi8>>
        %32 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%24#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x4x16xf32>>
        %33 = iree_tensor_ext.dispatch.workload.ordinal %24#4, 0 : index
        %34 = iree_tensor_ext.dispatch.workload.ordinal %24#5, 1 : index
        %35 = iree_tensor_ext.dispatch.workload.ordinal %24#6, 2 : index
        %36 = iree_tensor_ext.dispatch.tensor.load %27, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>> -> tensor<64x64xf32>
        %37 = iree_tensor_ext.dispatch.tensor.load %28, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>> -> tensor<64x64xf32>
        %38 = util.assume.int %33<umin = 0, umax = 64> : index
        %39 = util.assume.int %34<umin = 0, umax = 64> : index
        %40 = util.assume.int %35<umin = 0, umax = 64> : index
        %41 = tensor.empty() : tensor<1x16x1x32x2x1xf32>
        %42 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0, 0, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %43 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%41 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %353 = linalg.index 1 : index
          %354 = linalg.index 3 : index
          %355 = linalg.index 4 : index
          %356 = arith.subi %c1, %355 : index
          %extracted = tensor.extract %42[%c0, %353, %c0, %354, %356, %c0] : tensor<1x16x1x32x2x1xf32>
          %357 = arith.negf %extracted : f32
          %358 = arith.cmpi eq, %356, %c1 : index
          %359 = arith.select %358, %357, %extracted : f32
          linalg.yield %359 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed = tensor.collapse_shape %43 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded = tensor.expand_shape %collapsed [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %44 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0, 1, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %45 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%41 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %353 = linalg.index 1 : index
          %354 = linalg.index 3 : index
          %355 = linalg.index 4 : index
          %356 = arith.subi %c1, %355 : index
          %extracted = tensor.extract %44[%c0, %353, %c0, %354, %356, %c0] : tensor<1x16x1x32x2x1xf32>
          %357 = arith.negf %extracted : f32
          %358 = arith.cmpi eq, %356, %c1 : index
          %359 = arith.select %358, %357, %extracted : f32
          linalg.yield %359 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_8 = tensor.collapse_shape %45 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_9 = tensor.expand_shape %collapsed_8 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %46 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0, 2, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %47 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%41 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %353 = linalg.index 1 : index
          %354 = linalg.index 3 : index
          %355 = linalg.index 4 : index
          %356 = arith.subi %c1, %355 : index
          %extracted = tensor.extract %46[%c0, %353, %c0, %354, %356, %c0] : tensor<1x16x1x32x2x1xf32>
          %357 = arith.negf %extracted : f32
          %358 = arith.cmpi eq, %356, %c1 : index
          %359 = arith.select %358, %357, %extracted : f32
          linalg.yield %359 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_10 = tensor.collapse_shape %47 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_11 = tensor.expand_shape %collapsed_10 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %48 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0, 3, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %49 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%41 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %353 = linalg.index 1 : index
          %354 = linalg.index 3 : index
          %355 = linalg.index 4 : index
          %356 = arith.subi %c1, %355 : index
          %extracted = tensor.extract %48[%c0, %353, %c0, %354, %356, %c0] : tensor<1x16x1x32x2x1xf32>
          %357 = arith.negf %extracted : f32
          %358 = arith.cmpi eq, %356, %c1 : index
          %359 = arith.select %358, %357, %extracted : f32
          linalg.yield %359 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_12 = tensor.collapse_shape %49 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_13 = tensor.expand_shape %collapsed_12 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %50 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0, 4, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %51 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%41 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %353 = linalg.index 1 : index
          %354 = linalg.index 3 : index
          %355 = linalg.index 4 : index
          %356 = arith.subi %c1, %355 : index
          %extracted = tensor.extract %50[%c0, %353, %c0, %354, %356, %c0] : tensor<1x16x1x32x2x1xf32>
          %357 = arith.negf %extracted : f32
          %358 = arith.cmpi eq, %356, %c1 : index
          %359 = arith.select %358, %357, %extracted : f32
          linalg.yield %359 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_14 = tensor.collapse_shape %51 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_15 = tensor.expand_shape %collapsed_14 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %52 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0, 5, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %53 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%41 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %353 = linalg.index 1 : index
          %354 = linalg.index 3 : index
          %355 = linalg.index 4 : index
          %356 = arith.subi %c1, %355 : index
          %extracted = tensor.extract %52[%c0, %353, %c0, %354, %356, %c0] : tensor<1x16x1x32x2x1xf32>
          %357 = arith.negf %extracted : f32
          %358 = arith.cmpi eq, %356, %c1 : index
          %359 = arith.select %358, %357, %extracted : f32
          linalg.yield %359 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_16 = tensor.collapse_shape %53 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_17 = tensor.expand_shape %collapsed_16 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %54 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0, 6, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %55 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%41 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %353 = linalg.index 1 : index
          %354 = linalg.index 3 : index
          %355 = linalg.index 4 : index
          %356 = arith.subi %c1, %355 : index
          %extracted = tensor.extract %54[%c0, %353, %c0, %354, %356, %c0] : tensor<1x16x1x32x2x1xf32>
          %357 = arith.negf %extracted : f32
          %358 = arith.cmpi eq, %356, %c1 : index
          %359 = arith.select %358, %357, %extracted : f32
          linalg.yield %359 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_18 = tensor.collapse_shape %55 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_19 = tensor.expand_shape %collapsed_18 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %56 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0, 7, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %57 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%41 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %353 = linalg.index 1 : index
          %354 = linalg.index 3 : index
          %355 = linalg.index 4 : index
          %356 = arith.subi %c1, %355 : index
          %extracted = tensor.extract %56[%c0, %353, %c0, %354, %356, %c0] : tensor<1x16x1x32x2x1xf32>
          %357 = arith.negf %extracted : f32
          %358 = arith.cmpi eq, %356, %c1 : index
          %359 = arith.select %358, %357, %extracted : f32
          linalg.yield %359 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_20 = tensor.collapse_shape %57 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_21 = tensor.expand_shape %collapsed_20 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %58 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0, 8, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %59 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%41 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %353 = linalg.index 1 : index
          %354 = linalg.index 3 : index
          %355 = linalg.index 4 : index
          %356 = arith.subi %c1, %355 : index
          %extracted = tensor.extract %58[%c0, %353, %c0, %354, %356, %c0] : tensor<1x16x1x32x2x1xf32>
          %357 = arith.negf %extracted : f32
          %358 = arith.cmpi eq, %356, %c1 : index
          %359 = arith.select %358, %357, %extracted : f32
          linalg.yield %359 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_22 = tensor.collapse_shape %59 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_23 = tensor.expand_shape %collapsed_22 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %60 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0, 9, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %61 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%41 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %353 = linalg.index 1 : index
          %354 = linalg.index 3 : index
          %355 = linalg.index 4 : index
          %356 = arith.subi %c1, %355 : index
          %extracted = tensor.extract %60[%c0, %353, %c0, %354, %356, %c0] : tensor<1x16x1x32x2x1xf32>
          %357 = arith.negf %extracted : f32
          %358 = arith.cmpi eq, %356, %c1 : index
          %359 = arith.select %358, %357, %extracted : f32
          linalg.yield %359 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_24 = tensor.collapse_shape %61 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_25 = tensor.expand_shape %collapsed_24 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %62 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0, 10, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %63 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%41 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %353 = linalg.index 1 : index
          %354 = linalg.index 3 : index
          %355 = linalg.index 4 : index
          %356 = arith.subi %c1, %355 : index
          %extracted = tensor.extract %62[%c0, %353, %c0, %354, %356, %c0] : tensor<1x16x1x32x2x1xf32>
          %357 = arith.negf %extracted : f32
          %358 = arith.cmpi eq, %356, %c1 : index
          %359 = arith.select %358, %357, %extracted : f32
          linalg.yield %359 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_26 = tensor.collapse_shape %63 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_27 = tensor.expand_shape %collapsed_26 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %64 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0, 11, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %65 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%41 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %353 = linalg.index 1 : index
          %354 = linalg.index 3 : index
          %355 = linalg.index 4 : index
          %356 = arith.subi %c1, %355 : index
          %extracted = tensor.extract %64[%c0, %353, %c0, %354, %356, %c0] : tensor<1x16x1x32x2x1xf32>
          %357 = arith.negf %extracted : f32
          %358 = arith.cmpi eq, %356, %c1 : index
          %359 = arith.select %358, %357, %extracted : f32
          linalg.yield %359 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_28 = tensor.collapse_shape %65 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_29 = tensor.expand_shape %collapsed_28 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %66 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0, 12, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %67 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%41 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %353 = linalg.index 1 : index
          %354 = linalg.index 3 : index
          %355 = linalg.index 4 : index
          %356 = arith.subi %c1, %355 : index
          %extracted = tensor.extract %66[%c0, %353, %c0, %354, %356, %c0] : tensor<1x16x1x32x2x1xf32>
          %357 = arith.negf %extracted : f32
          %358 = arith.cmpi eq, %356, %c1 : index
          %359 = arith.select %358, %357, %extracted : f32
          linalg.yield %359 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_30 = tensor.collapse_shape %67 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_31 = tensor.expand_shape %collapsed_30 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %68 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0, 13, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %69 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%41 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %353 = linalg.index 1 : index
          %354 = linalg.index 3 : index
          %355 = linalg.index 4 : index
          %356 = arith.subi %c1, %355 : index
          %extracted = tensor.extract %68[%c0, %353, %c0, %354, %356, %c0] : tensor<1x16x1x32x2x1xf32>
          %357 = arith.negf %extracted : f32
          %358 = arith.cmpi eq, %356, %c1 : index
          %359 = arith.select %358, %357, %extracted : f32
          linalg.yield %359 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_32 = tensor.collapse_shape %69 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_33 = tensor.expand_shape %collapsed_32 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %70 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0, 14, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %71 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%41 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %353 = linalg.index 1 : index
          %354 = linalg.index 3 : index
          %355 = linalg.index 4 : index
          %356 = arith.subi %c1, %355 : index
          %extracted = tensor.extract %70[%c0, %353, %c0, %354, %356, %c0] : tensor<1x16x1x32x2x1xf32>
          %357 = arith.negf %extracted : f32
          %358 = arith.cmpi eq, %356, %c1 : index
          %359 = arith.select %358, %357, %extracted : f32
          linalg.yield %359 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_34 = tensor.collapse_shape %71 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_35 = tensor.expand_shape %collapsed_34 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %72 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0, 15, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %73 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%41 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %353 = linalg.index 1 : index
          %354 = linalg.index 3 : index
          %355 = linalg.index 4 : index
          %356 = arith.subi %c1, %355 : index
          %extracted = tensor.extract %72[%c0, %353, %c0, %354, %356, %c0] : tensor<1x16x1x32x2x1xf32>
          %357 = arith.negf %extracted : f32
          %358 = arith.cmpi eq, %356, %c1 : index
          %359 = arith.select %358, %357, %extracted : f32
          linalg.yield %359 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed_36 = tensor.collapse_shape %73 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_37 = tensor.expand_shape %collapsed_36 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xf32> into tensor<8x2x64xf32>
        %74 = tensor.empty() : tensor<64xf32>
        %75 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [0], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %76 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%75 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %36[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %77 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%75 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %37[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %78 = tensor.empty() : tensor<8x2x64xi32>
        %79 = tensor.empty() : tensor<8x2xf32>
        %80 = linalg.fill ins(%cst_4 : f32) outs(%79 : tensor<8x2xf32>) -> tensor<8x2xf32>
        %81 = tensor.empty() : tensor<8x2x64xf32>
        %82 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [0, 0, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %83 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%82, %76, %expanded, %77 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%81 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %353 = arith.mulf %in_102, %in_103 : f32
          %354 = arith.mulf %in, %in_101 : f32
          %355 = arith.addf %354, %353 : f32
          linalg.yield %355 : f32
        } -> tensor<8x2x64xf32>
        %84 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%83 : tensor<8x2x64xf32>) outs(%80 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = math.absf %in : f32
          %354 = arith.maximumf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<8x2xf32>
        %85 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%84 : tensor<8x2xf32>) outs(%79 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = arith.mulf %in, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x2xf32>
        %86 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%83, %85 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%78 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %in, %353 : f32
          %355 = arith.cmpf une, %354, %354 : f32
          %356 = arith.select %355, %cst_1, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_2 : f32
          %358 = arith.select %357, %cst_3, %356 : f32
          %359 = arith.cmpf oeq, %358, %cst_4 : f32
          %360 = arith.select %359, %cst_5, %358 : f32
          %361 = math.roundeven %360 : f32
          %362 = arith.cmpf ult, %361, %cst_6 : f32
          %363 = arith.select %362, %cst_6, %361 : f32
          %364 = arith.cmpf ugt, %363, %cst_7 : f32
          %365 = arith.select %364, %cst_7, %363 : f32
          %366 = arith.fptosi %365 : f32 to i8
          %367 = arith.extsi %366 : i8 to i32
          linalg.yield %367 : i32
        } -> tensor<8x2x64xi32>
        %87 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [1], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %88 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%87 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %36[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %89 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%87 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %37[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %90 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [0, 1, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %91 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%90, %88, %expanded_9, %89 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%81 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %353 = arith.mulf %in_102, %in_103 : f32
          %354 = arith.mulf %in, %in_101 : f32
          %355 = arith.addf %354, %353 : f32
          linalg.yield %355 : f32
        } -> tensor<8x2x64xf32>
        %92 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%91 : tensor<8x2x64xf32>) outs(%80 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = math.absf %in : f32
          %354 = arith.maximumf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<8x2xf32>
        %93 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%92 : tensor<8x2xf32>) outs(%79 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = arith.mulf %in, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x2xf32>
        %94 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%91, %93 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%78 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %in, %353 : f32
          %355 = arith.cmpf une, %354, %354 : f32
          %356 = arith.select %355, %cst_1, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_2 : f32
          %358 = arith.select %357, %cst_3, %356 : f32
          %359 = arith.cmpf oeq, %358, %cst_4 : f32
          %360 = arith.select %359, %cst_5, %358 : f32
          %361 = math.roundeven %360 : f32
          %362 = arith.cmpf ult, %361, %cst_6 : f32
          %363 = arith.select %362, %cst_6, %361 : f32
          %364 = arith.cmpf ugt, %363, %cst_7 : f32
          %365 = arith.select %364, %cst_7, %363 : f32
          %366 = arith.fptosi %365 : f32 to i8
          %367 = arith.extsi %366 : i8 to i32
          linalg.yield %367 : i32
        } -> tensor<8x2x64xi32>
        %95 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [2], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %96 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%95 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %36[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %97 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%95 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %37[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %98 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [0, 2, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %99 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%98, %96, %expanded_11, %97 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%81 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %353 = arith.mulf %in_102, %in_103 : f32
          %354 = arith.mulf %in, %in_101 : f32
          %355 = arith.addf %354, %353 : f32
          linalg.yield %355 : f32
        } -> tensor<8x2x64xf32>
        %100 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%99 : tensor<8x2x64xf32>) outs(%80 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = math.absf %in : f32
          %354 = arith.maximumf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<8x2xf32>
        %101 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%100 : tensor<8x2xf32>) outs(%79 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = arith.mulf %in, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x2xf32>
        %102 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%99, %101 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%78 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %in, %353 : f32
          %355 = arith.cmpf une, %354, %354 : f32
          %356 = arith.select %355, %cst_1, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_2 : f32
          %358 = arith.select %357, %cst_3, %356 : f32
          %359 = arith.cmpf oeq, %358, %cst_4 : f32
          %360 = arith.select %359, %cst_5, %358 : f32
          %361 = math.roundeven %360 : f32
          %362 = arith.cmpf ult, %361, %cst_6 : f32
          %363 = arith.select %362, %cst_6, %361 : f32
          %364 = arith.cmpf ugt, %363, %cst_7 : f32
          %365 = arith.select %364, %cst_7, %363 : f32
          %366 = arith.fptosi %365 : f32 to i8
          %367 = arith.extsi %366 : i8 to i32
          linalg.yield %367 : i32
        } -> tensor<8x2x64xi32>
        %103 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [3], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %104 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%103 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %36[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %105 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%103 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %37[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %106 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [0, 3, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %107 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%106, %104, %expanded_13, %105 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%81 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %353 = arith.mulf %in_102, %in_103 : f32
          %354 = arith.mulf %in, %in_101 : f32
          %355 = arith.addf %354, %353 : f32
          linalg.yield %355 : f32
        } -> tensor<8x2x64xf32>
        %108 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%107 : tensor<8x2x64xf32>) outs(%80 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = math.absf %in : f32
          %354 = arith.maximumf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<8x2xf32>
        %109 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%108 : tensor<8x2xf32>) outs(%79 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = arith.mulf %in, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x2xf32>
        %110 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%107, %109 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%78 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %in, %353 : f32
          %355 = arith.cmpf une, %354, %354 : f32
          %356 = arith.select %355, %cst_1, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_2 : f32
          %358 = arith.select %357, %cst_3, %356 : f32
          %359 = arith.cmpf oeq, %358, %cst_4 : f32
          %360 = arith.select %359, %cst_5, %358 : f32
          %361 = math.roundeven %360 : f32
          %362 = arith.cmpf ult, %361, %cst_6 : f32
          %363 = arith.select %362, %cst_6, %361 : f32
          %364 = arith.cmpf ugt, %363, %cst_7 : f32
          %365 = arith.select %364, %cst_7, %363 : f32
          %366 = arith.fptosi %365 : f32 to i8
          %367 = arith.extsi %366 : i8 to i32
          linalg.yield %367 : i32
        } -> tensor<8x2x64xi32>
        %111 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [4], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %112 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%111 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %36[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %113 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%111 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %37[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %114 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [0, 4, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %115 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%114, %112, %expanded_15, %113 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%81 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %353 = arith.mulf %in_102, %in_103 : f32
          %354 = arith.mulf %in, %in_101 : f32
          %355 = arith.addf %354, %353 : f32
          linalg.yield %355 : f32
        } -> tensor<8x2x64xf32>
        %116 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%115 : tensor<8x2x64xf32>) outs(%80 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = math.absf %in : f32
          %354 = arith.maximumf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<8x2xf32>
        %117 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%116 : tensor<8x2xf32>) outs(%79 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = arith.mulf %in, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x2xf32>
        %118 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%115, %117 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%78 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %in, %353 : f32
          %355 = arith.cmpf une, %354, %354 : f32
          %356 = arith.select %355, %cst_1, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_2 : f32
          %358 = arith.select %357, %cst_3, %356 : f32
          %359 = arith.cmpf oeq, %358, %cst_4 : f32
          %360 = arith.select %359, %cst_5, %358 : f32
          %361 = math.roundeven %360 : f32
          %362 = arith.cmpf ult, %361, %cst_6 : f32
          %363 = arith.select %362, %cst_6, %361 : f32
          %364 = arith.cmpf ugt, %363, %cst_7 : f32
          %365 = arith.select %364, %cst_7, %363 : f32
          %366 = arith.fptosi %365 : f32 to i8
          %367 = arith.extsi %366 : i8 to i32
          linalg.yield %367 : i32
        } -> tensor<8x2x64xi32>
        %119 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [5], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %120 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%119 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %36[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %121 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%119 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %37[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %122 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [0, 5, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %123 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%122, %120, %expanded_17, %121 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%81 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %353 = arith.mulf %in_102, %in_103 : f32
          %354 = arith.mulf %in, %in_101 : f32
          %355 = arith.addf %354, %353 : f32
          linalg.yield %355 : f32
        } -> tensor<8x2x64xf32>
        %124 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%123 : tensor<8x2x64xf32>) outs(%80 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = math.absf %in : f32
          %354 = arith.maximumf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<8x2xf32>
        %125 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%124 : tensor<8x2xf32>) outs(%79 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = arith.mulf %in, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x2xf32>
        %126 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%123, %125 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%78 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %in, %353 : f32
          %355 = arith.cmpf une, %354, %354 : f32
          %356 = arith.select %355, %cst_1, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_2 : f32
          %358 = arith.select %357, %cst_3, %356 : f32
          %359 = arith.cmpf oeq, %358, %cst_4 : f32
          %360 = arith.select %359, %cst_5, %358 : f32
          %361 = math.roundeven %360 : f32
          %362 = arith.cmpf ult, %361, %cst_6 : f32
          %363 = arith.select %362, %cst_6, %361 : f32
          %364 = arith.cmpf ugt, %363, %cst_7 : f32
          %365 = arith.select %364, %cst_7, %363 : f32
          %366 = arith.fptosi %365 : f32 to i8
          %367 = arith.extsi %366 : i8 to i32
          linalg.yield %367 : i32
        } -> tensor<8x2x64xi32>
        %127 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [6], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %128 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%127 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %36[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %129 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%127 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %37[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %130 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [0, 6, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %131 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%130, %128, %expanded_19, %129 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%81 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %353 = arith.mulf %in_102, %in_103 : f32
          %354 = arith.mulf %in, %in_101 : f32
          %355 = arith.addf %354, %353 : f32
          linalg.yield %355 : f32
        } -> tensor<8x2x64xf32>
        %132 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%131 : tensor<8x2x64xf32>) outs(%80 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = math.absf %in : f32
          %354 = arith.maximumf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<8x2xf32>
        %133 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%132 : tensor<8x2xf32>) outs(%79 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = arith.mulf %in, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x2xf32>
        %134 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%131, %133 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%78 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %in, %353 : f32
          %355 = arith.cmpf une, %354, %354 : f32
          %356 = arith.select %355, %cst_1, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_2 : f32
          %358 = arith.select %357, %cst_3, %356 : f32
          %359 = arith.cmpf oeq, %358, %cst_4 : f32
          %360 = arith.select %359, %cst_5, %358 : f32
          %361 = math.roundeven %360 : f32
          %362 = arith.cmpf ult, %361, %cst_6 : f32
          %363 = arith.select %362, %cst_6, %361 : f32
          %364 = arith.cmpf ugt, %363, %cst_7 : f32
          %365 = arith.select %364, %cst_7, %363 : f32
          %366 = arith.fptosi %365 : f32 to i8
          %367 = arith.extsi %366 : i8 to i32
          linalg.yield %367 : i32
        } -> tensor<8x2x64xi32>
        %135 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [7], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %136 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%135 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %36[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %137 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%135 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %37[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %138 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [0, 7, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %139 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%138, %136, %expanded_21, %137 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%81 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %353 = arith.mulf %in_102, %in_103 : f32
          %354 = arith.mulf %in, %in_101 : f32
          %355 = arith.addf %354, %353 : f32
          linalg.yield %355 : f32
        } -> tensor<8x2x64xf32>
        %140 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%139 : tensor<8x2x64xf32>) outs(%80 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = math.absf %in : f32
          %354 = arith.maximumf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<8x2xf32>
        %141 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%140 : tensor<8x2xf32>) outs(%79 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = arith.mulf %in, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x2xf32>
        %142 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%139, %141 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%78 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %in, %353 : f32
          %355 = arith.cmpf une, %354, %354 : f32
          %356 = arith.select %355, %cst_1, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_2 : f32
          %358 = arith.select %357, %cst_3, %356 : f32
          %359 = arith.cmpf oeq, %358, %cst_4 : f32
          %360 = arith.select %359, %cst_5, %358 : f32
          %361 = math.roundeven %360 : f32
          %362 = arith.cmpf ult, %361, %cst_6 : f32
          %363 = arith.select %362, %cst_6, %361 : f32
          %364 = arith.cmpf ugt, %363, %cst_7 : f32
          %365 = arith.select %364, %cst_7, %363 : f32
          %366 = arith.fptosi %365 : f32 to i8
          %367 = arith.extsi %366 : i8 to i32
          linalg.yield %367 : i32
        } -> tensor<8x2x64xi32>
        %143 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [8], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %144 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%143 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %36[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %145 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%143 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %37[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %146 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [0, 8, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %147 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%146, %144, %expanded_23, %145 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%81 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %353 = arith.mulf %in_102, %in_103 : f32
          %354 = arith.mulf %in, %in_101 : f32
          %355 = arith.addf %354, %353 : f32
          linalg.yield %355 : f32
        } -> tensor<8x2x64xf32>
        %148 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%147 : tensor<8x2x64xf32>) outs(%80 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = math.absf %in : f32
          %354 = arith.maximumf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<8x2xf32>
        %149 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%148 : tensor<8x2xf32>) outs(%79 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = arith.mulf %in, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x2xf32>
        %150 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%147, %149 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%78 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %in, %353 : f32
          %355 = arith.cmpf une, %354, %354 : f32
          %356 = arith.select %355, %cst_1, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_2 : f32
          %358 = arith.select %357, %cst_3, %356 : f32
          %359 = arith.cmpf oeq, %358, %cst_4 : f32
          %360 = arith.select %359, %cst_5, %358 : f32
          %361 = math.roundeven %360 : f32
          %362 = arith.cmpf ult, %361, %cst_6 : f32
          %363 = arith.select %362, %cst_6, %361 : f32
          %364 = arith.cmpf ugt, %363, %cst_7 : f32
          %365 = arith.select %364, %cst_7, %363 : f32
          %366 = arith.fptosi %365 : f32 to i8
          %367 = arith.extsi %366 : i8 to i32
          linalg.yield %367 : i32
        } -> tensor<8x2x64xi32>
        %151 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [9], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %152 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%151 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %36[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %153 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%151 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %37[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %154 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [0, 9, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %155 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%154, %152, %expanded_25, %153 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%81 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %353 = arith.mulf %in_102, %in_103 : f32
          %354 = arith.mulf %in, %in_101 : f32
          %355 = arith.addf %354, %353 : f32
          linalg.yield %355 : f32
        } -> tensor<8x2x64xf32>
        %156 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%155 : tensor<8x2x64xf32>) outs(%80 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = math.absf %in : f32
          %354 = arith.maximumf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<8x2xf32>
        %157 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%156 : tensor<8x2xf32>) outs(%79 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = arith.mulf %in, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x2xf32>
        %158 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%155, %157 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%78 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %in, %353 : f32
          %355 = arith.cmpf une, %354, %354 : f32
          %356 = arith.select %355, %cst_1, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_2 : f32
          %358 = arith.select %357, %cst_3, %356 : f32
          %359 = arith.cmpf oeq, %358, %cst_4 : f32
          %360 = arith.select %359, %cst_5, %358 : f32
          %361 = math.roundeven %360 : f32
          %362 = arith.cmpf ult, %361, %cst_6 : f32
          %363 = arith.select %362, %cst_6, %361 : f32
          %364 = arith.cmpf ugt, %363, %cst_7 : f32
          %365 = arith.select %364, %cst_7, %363 : f32
          %366 = arith.fptosi %365 : f32 to i8
          %367 = arith.extsi %366 : i8 to i32
          linalg.yield %367 : i32
        } -> tensor<8x2x64xi32>
        %159 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [10], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %160 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%159 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %36[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %161 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%159 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %37[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %162 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [0, 10, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %163 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%162, %160, %expanded_27, %161 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%81 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %353 = arith.mulf %in_102, %in_103 : f32
          %354 = arith.mulf %in, %in_101 : f32
          %355 = arith.addf %354, %353 : f32
          linalg.yield %355 : f32
        } -> tensor<8x2x64xf32>
        %164 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%163 : tensor<8x2x64xf32>) outs(%80 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = math.absf %in : f32
          %354 = arith.maximumf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<8x2xf32>
        %165 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%164 : tensor<8x2xf32>) outs(%79 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = arith.mulf %in, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x2xf32>
        %166 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%163, %165 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%78 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %in, %353 : f32
          %355 = arith.cmpf une, %354, %354 : f32
          %356 = arith.select %355, %cst_1, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_2 : f32
          %358 = arith.select %357, %cst_3, %356 : f32
          %359 = arith.cmpf oeq, %358, %cst_4 : f32
          %360 = arith.select %359, %cst_5, %358 : f32
          %361 = math.roundeven %360 : f32
          %362 = arith.cmpf ult, %361, %cst_6 : f32
          %363 = arith.select %362, %cst_6, %361 : f32
          %364 = arith.cmpf ugt, %363, %cst_7 : f32
          %365 = arith.select %364, %cst_7, %363 : f32
          %366 = arith.fptosi %365 : f32 to i8
          %367 = arith.extsi %366 : i8 to i32
          linalg.yield %367 : i32
        } -> tensor<8x2x64xi32>
        %167 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [11], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %168 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%167 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %36[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %169 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%167 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %37[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %170 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [0, 11, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %171 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%170, %168, %expanded_29, %169 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%81 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %353 = arith.mulf %in_102, %in_103 : f32
          %354 = arith.mulf %in, %in_101 : f32
          %355 = arith.addf %354, %353 : f32
          linalg.yield %355 : f32
        } -> tensor<8x2x64xf32>
        %172 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%171 : tensor<8x2x64xf32>) outs(%80 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = math.absf %in : f32
          %354 = arith.maximumf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<8x2xf32>
        %173 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%172 : tensor<8x2xf32>) outs(%79 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = arith.mulf %in, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x2xf32>
        %174 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%171, %173 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%78 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %in, %353 : f32
          %355 = arith.cmpf une, %354, %354 : f32
          %356 = arith.select %355, %cst_1, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_2 : f32
          %358 = arith.select %357, %cst_3, %356 : f32
          %359 = arith.cmpf oeq, %358, %cst_4 : f32
          %360 = arith.select %359, %cst_5, %358 : f32
          %361 = math.roundeven %360 : f32
          %362 = arith.cmpf ult, %361, %cst_6 : f32
          %363 = arith.select %362, %cst_6, %361 : f32
          %364 = arith.cmpf ugt, %363, %cst_7 : f32
          %365 = arith.select %364, %cst_7, %363 : f32
          %366 = arith.fptosi %365 : f32 to i8
          %367 = arith.extsi %366 : i8 to i32
          linalg.yield %367 : i32
        } -> tensor<8x2x64xi32>
        %175 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [12], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %176 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%175 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %36[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %177 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%175 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %37[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %178 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [0, 12, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %179 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%178, %176, %expanded_31, %177 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%81 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %353 = arith.mulf %in_102, %in_103 : f32
          %354 = arith.mulf %in, %in_101 : f32
          %355 = arith.addf %354, %353 : f32
          linalg.yield %355 : f32
        } -> tensor<8x2x64xf32>
        %180 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%179 : tensor<8x2x64xf32>) outs(%80 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = math.absf %in : f32
          %354 = arith.maximumf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<8x2xf32>
        %181 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%180 : tensor<8x2xf32>) outs(%79 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = arith.mulf %in, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x2xf32>
        %182 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%179, %181 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%78 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %in, %353 : f32
          %355 = arith.cmpf une, %354, %354 : f32
          %356 = arith.select %355, %cst_1, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_2 : f32
          %358 = arith.select %357, %cst_3, %356 : f32
          %359 = arith.cmpf oeq, %358, %cst_4 : f32
          %360 = arith.select %359, %cst_5, %358 : f32
          %361 = math.roundeven %360 : f32
          %362 = arith.cmpf ult, %361, %cst_6 : f32
          %363 = arith.select %362, %cst_6, %361 : f32
          %364 = arith.cmpf ugt, %363, %cst_7 : f32
          %365 = arith.select %364, %cst_7, %363 : f32
          %366 = arith.fptosi %365 : f32 to i8
          %367 = arith.extsi %366 : i8 to i32
          linalg.yield %367 : i32
        } -> tensor<8x2x64xi32>
        %183 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [13], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %184 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%183 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %36[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %185 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%183 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %37[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %186 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [0, 13, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %187 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%186, %184, %expanded_33, %185 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%81 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %353 = arith.mulf %in_102, %in_103 : f32
          %354 = arith.mulf %in, %in_101 : f32
          %355 = arith.addf %354, %353 : f32
          linalg.yield %355 : f32
        } -> tensor<8x2x64xf32>
        %188 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%187 : tensor<8x2x64xf32>) outs(%80 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = math.absf %in : f32
          %354 = arith.maximumf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<8x2xf32>
        %189 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%188 : tensor<8x2xf32>) outs(%79 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = arith.mulf %in, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x2xf32>
        %190 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%187, %189 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%78 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %in, %353 : f32
          %355 = arith.cmpf une, %354, %354 : f32
          %356 = arith.select %355, %cst_1, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_2 : f32
          %358 = arith.select %357, %cst_3, %356 : f32
          %359 = arith.cmpf oeq, %358, %cst_4 : f32
          %360 = arith.select %359, %cst_5, %358 : f32
          %361 = math.roundeven %360 : f32
          %362 = arith.cmpf ult, %361, %cst_6 : f32
          %363 = arith.select %362, %cst_6, %361 : f32
          %364 = arith.cmpf ugt, %363, %cst_7 : f32
          %365 = arith.select %364, %cst_7, %363 : f32
          %366 = arith.fptosi %365 : f32 to i8
          %367 = arith.extsi %366 : i8 to i32
          linalg.yield %367 : i32
        } -> tensor<8x2x64xi32>
        %191 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [14], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %192 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%191 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %36[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %193 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%191 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %37[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %194 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [0, 14, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %195 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%194, %192, %expanded_35, %193 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%81 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %353 = arith.mulf %in_102, %in_103 : f32
          %354 = arith.mulf %in, %in_101 : f32
          %355 = arith.addf %354, %353 : f32
          linalg.yield %355 : f32
        } -> tensor<8x2x64xf32>
        %196 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%195 : tensor<8x2x64xf32>) outs(%80 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = math.absf %in : f32
          %354 = arith.maximumf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<8x2xf32>
        %197 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%196 : tensor<8x2xf32>) outs(%79 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = arith.mulf %in, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x2xf32>
        %198 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%195, %197 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%78 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %in, %353 : f32
          %355 = arith.cmpf une, %354, %354 : f32
          %356 = arith.select %355, %cst_1, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_2 : f32
          %358 = arith.select %357, %cst_3, %356 : f32
          %359 = arith.cmpf oeq, %358, %cst_4 : f32
          %360 = arith.select %359, %cst_5, %358 : f32
          %361 = math.roundeven %360 : f32
          %362 = arith.cmpf ult, %361, %cst_6 : f32
          %363 = arith.select %362, %cst_6, %361 : f32
          %364 = arith.cmpf ugt, %363, %cst_7 : f32
          %365 = arith.select %364, %cst_7, %363 : f32
          %366 = arith.fptosi %365 : f32 to i8
          %367 = arith.extsi %366 : i8 to i32
          linalg.yield %367 : i32
        } -> tensor<8x2x64xi32>
        %199 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [15], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %200 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%199 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %36[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %201 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%199 : tensor<i64>) outs(%74 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %353 = arith.index_cast %in : i64 to index
          %354 = linalg.index 0 : index
          %extracted = tensor.extract %37[%353, %354] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %202 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [0, 15, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %203 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%202, %200, %expanded_37, %201 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%81 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_101: f32, %in_102: f32, %in_103: f32, %out: f32):
          %353 = arith.mulf %in_102, %in_103 : f32
          %354 = arith.mulf %in, %in_101 : f32
          %355 = arith.addf %354, %353 : f32
          linalg.yield %355 : f32
        } -> tensor<8x2x64xf32>
        %204 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%203 : tensor<8x2x64xf32>) outs(%80 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = math.absf %in : f32
          %354 = arith.maximumf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<8x2xf32>
        %205 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%204 : tensor<8x2xf32>) outs(%79 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %353 = arith.mulf %in, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x2xf32>
        %206 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%203, %205 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%78 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_101: f32, %out: i32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %in, %353 : f32
          %355 = arith.cmpf une, %354, %354 : f32
          %356 = arith.select %355, %cst_1, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_2 : f32
          %358 = arith.select %357, %cst_3, %356 : f32
          %359 = arith.cmpf oeq, %358, %cst_4 : f32
          %360 = arith.select %359, %cst_5, %358 : f32
          %361 = math.roundeven %360 : f32
          %362 = arith.cmpf ult, %361, %cst_6 : f32
          %363 = arith.select %362, %cst_6, %361 : f32
          %364 = arith.cmpf ugt, %363, %cst_7 : f32
          %365 = arith.select %364, %cst_7, %363 : f32
          %366 = arith.fptosi %365 : f32 to i8
          %367 = arith.extsi %366 : i8 to i32
          linalg.yield %367 : i32
        } -> tensor<8x2x64xi32>
        %207 = tensor.empty(%38) : tensor<8x2x?xf32>
        %208 = tensor.empty(%38) : tensor<8x2x?xi64>
        %209 = tensor.empty(%38) : tensor<8x64x?xi32>
        %210 = iree_tensor_ext.dispatch.tensor.load %30, offsets = [%24#7, 0, 0], sizes = [%38, 8, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x8x64xi8>> -> tensor<?x8x64xi8>
        %211 = linalg.fill ins(%c0_i64 : i64) outs(%208 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %212 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%210 : tensor<?x8x64xi8>) outs(%209 : tensor<8x64x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %353 = arith.extsi %in : i8 to i32
          linalg.yield %353 : i32
        } -> tensor<8x64x?xi32>
        %213 = linalg.batch_matmul ins(%86, %212 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%211 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %214 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%213, %85 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%207 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = arith.trunci %in : i64 to i32
          %354 = arith.sitofp %353 : i32 to f32
          %355 = arith.mulf %354, %in_101 : f32
          %356 = arith.mulf %355, %21 : f32
          linalg.yield %356 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_38 = tensor.collapse_shape %214 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %215 = tensor.empty(%39) : tensor<16x?xi8>
        %216 = tensor.empty() : tensor<16xf32>
        %217 = linalg.fill ins(%cst_4 : f32) outs(%216 : tensor<16xf32>) -> tensor<16xf32>
        %218 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%75, %collapsed_38 : tensor<i64>, tensor<16x?xf32>) outs(%217 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = linalg.index 1 : index
          %354 = arith.index_cast %353 : index to i64
          %355 = arith.cmpi sle, %354, %in : i64
          %356 = arith.select %355, %in_101, %cst_4 : f32
          %357 = arith.maximumf %356, %out : f32
          linalg.yield %357 : f32
        } -> tensor<16xf32>
        %219 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%75, %collapsed_38, %218 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%215 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %353 = linalg.index 1 : index
          %354 = arith.subf %in_101, %in_102 : f32
          %355 = math.exp %354 : f32
          %356 = arith.index_cast %353 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %355, %cst_1 : f32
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
        %expanded_39 = tensor.expand_shape %219 [[0, 1], [2]] output_shape [8, 2, %38] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %220 = linalg.fill ins(%cst_1 : f32) outs(%216 : tensor<16xf32>) -> tensor<16xf32>
        %221 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%219 : tensor<16x?xi8>) outs(%220 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %353 = arith.sitofp %in : i8 to f32
          %354 = arith.addf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<16xf32>
        %expanded_40 = tensor.expand_shape %221 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %222 = tensor.empty() : tensor<8x2x4x16xf32>
        %223 = tensor.empty() : tensor<8x2x4x16xi32>
        %224 = tensor.empty(%40) : tensor<8x4x?x16xi32>
        %225 = iree_tensor_ext.dispatch.tensor.load %31, offsets = [0, 0, 0, 0], sizes = [8, 4, %40, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x80x16xi8>> -> tensor<8x4x?x16xi8>
        %226 = tensor.empty(%39) : tensor<8x2x?xi32>
        %227 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%225 : tensor<8x4x?x16xi8>) outs(%224 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %353 = arith.extsi %in : i8 to i32
          linalg.yield %353 : i32
        } -> tensor<8x4x?x16xi32>
        %228 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_39 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %353 = arith.extsi %in : i8 to i32
          linalg.yield %353 : i32
        } -> tensor<8x2x?xi32>
        %229 = linalg.fill ins(%c0_i32 : i32) outs(%223 : tensor<8x2x4x16xi32>) -> tensor<8x2x4x16xi32>
        %230 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%228, %227 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%229 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %353 = arith.muli %in, %in_101 : i32
          %354 = arith.addi %353, %out : i32
          linalg.yield %354 : i32
        } -> tensor<8x2x4x16xi32>
        %231 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%230, %expanded_40 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %353, %cst_7 : f32
          %355 = arith.sitofp %in : i32 to f32
          %356 = arith.mulf %355, %354 : f32
          %357 = arith.mulf %356, %22 : f32
          linalg.yield %357 : f32
        } -> tensor<8x2x4x16xf32>
        %232 = linalg.batch_matmul ins(%94, %212 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%211 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %233 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%232, %93 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%207 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = arith.trunci %in : i64 to i32
          %354 = arith.sitofp %353 : i32 to f32
          %355 = arith.mulf %354, %in_101 : f32
          %356 = arith.mulf %355, %21 : f32
          linalg.yield %356 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_41 = tensor.collapse_shape %233 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %234 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%87, %collapsed_41 : tensor<i64>, tensor<16x?xf32>) outs(%217 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = linalg.index 1 : index
          %354 = arith.index_cast %353 : index to i64
          %355 = arith.cmpi sle, %354, %in : i64
          %356 = arith.select %355, %in_101, %cst_4 : f32
          %357 = arith.maximumf %356, %out : f32
          linalg.yield %357 : f32
        } -> tensor<16xf32>
        %235 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%87, %collapsed_41, %234 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%215 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %353 = linalg.index 1 : index
          %354 = arith.subf %in_101, %in_102 : f32
          %355 = math.exp %354 : f32
          %356 = arith.index_cast %353 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %355, %cst_1 : f32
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
        %expanded_42 = tensor.expand_shape %235 [[0, 1], [2]] output_shape [8, 2, %38] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %236 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%235 : tensor<16x?xi8>) outs(%220 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %353 = arith.sitofp %in : i8 to f32
          %354 = arith.addf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<16xf32>
        %expanded_43 = tensor.expand_shape %236 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %237 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_42 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %353 = arith.extsi %in : i8 to i32
          linalg.yield %353 : i32
        } -> tensor<8x2x?xi32>
        %238 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%237, %227 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%229 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %353 = arith.muli %in, %in_101 : i32
          %354 = arith.addi %353, %out : i32
          linalg.yield %354 : i32
        } -> tensor<8x2x4x16xi32>
        %239 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%238, %expanded_43 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %353, %cst_7 : f32
          %355 = arith.sitofp %in : i32 to f32
          %356 = arith.mulf %355, %354 : f32
          %357 = arith.mulf %356, %22 : f32
          linalg.yield %357 : f32
        } -> tensor<8x2x4x16xf32>
        %240 = linalg.batch_matmul ins(%102, %212 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%211 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %241 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%240, %101 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%207 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = arith.trunci %in : i64 to i32
          %354 = arith.sitofp %353 : i32 to f32
          %355 = arith.mulf %354, %in_101 : f32
          %356 = arith.mulf %355, %21 : f32
          linalg.yield %356 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_44 = tensor.collapse_shape %241 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %242 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%95, %collapsed_44 : tensor<i64>, tensor<16x?xf32>) outs(%217 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = linalg.index 1 : index
          %354 = arith.index_cast %353 : index to i64
          %355 = arith.cmpi sle, %354, %in : i64
          %356 = arith.select %355, %in_101, %cst_4 : f32
          %357 = arith.maximumf %356, %out : f32
          linalg.yield %357 : f32
        } -> tensor<16xf32>
        %243 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%95, %collapsed_44, %242 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%215 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %353 = linalg.index 1 : index
          %354 = arith.subf %in_101, %in_102 : f32
          %355 = math.exp %354 : f32
          %356 = arith.index_cast %353 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %355, %cst_1 : f32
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
        %expanded_45 = tensor.expand_shape %243 [[0, 1], [2]] output_shape [8, 2, %38] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %244 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%243 : tensor<16x?xi8>) outs(%220 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %353 = arith.sitofp %in : i8 to f32
          %354 = arith.addf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<16xf32>
        %expanded_46 = tensor.expand_shape %244 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %245 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_45 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %353 = arith.extsi %in : i8 to i32
          linalg.yield %353 : i32
        } -> tensor<8x2x?xi32>
        %246 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%245, %227 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%229 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %353 = arith.muli %in, %in_101 : i32
          %354 = arith.addi %353, %out : i32
          linalg.yield %354 : i32
        } -> tensor<8x2x4x16xi32>
        %247 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%246, %expanded_46 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %353, %cst_7 : f32
          %355 = arith.sitofp %in : i32 to f32
          %356 = arith.mulf %355, %354 : f32
          %357 = arith.mulf %356, %22 : f32
          linalg.yield %357 : f32
        } -> tensor<8x2x4x16xf32>
        %248 = linalg.batch_matmul ins(%110, %212 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%211 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %249 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%248, %109 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%207 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = arith.trunci %in : i64 to i32
          %354 = arith.sitofp %353 : i32 to f32
          %355 = arith.mulf %354, %in_101 : f32
          %356 = arith.mulf %355, %21 : f32
          linalg.yield %356 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_47 = tensor.collapse_shape %249 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %250 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%103, %collapsed_47 : tensor<i64>, tensor<16x?xf32>) outs(%217 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = linalg.index 1 : index
          %354 = arith.index_cast %353 : index to i64
          %355 = arith.cmpi sle, %354, %in : i64
          %356 = arith.select %355, %in_101, %cst_4 : f32
          %357 = arith.maximumf %356, %out : f32
          linalg.yield %357 : f32
        } -> tensor<16xf32>
        %251 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%103, %collapsed_47, %250 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%215 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %353 = linalg.index 1 : index
          %354 = arith.subf %in_101, %in_102 : f32
          %355 = math.exp %354 : f32
          %356 = arith.index_cast %353 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %355, %cst_1 : f32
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
        %expanded_48 = tensor.expand_shape %251 [[0, 1], [2]] output_shape [8, 2, %38] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %252 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%251 : tensor<16x?xi8>) outs(%220 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %353 = arith.sitofp %in : i8 to f32
          %354 = arith.addf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<16xf32>
        %expanded_49 = tensor.expand_shape %252 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %253 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_48 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %353 = arith.extsi %in : i8 to i32
          linalg.yield %353 : i32
        } -> tensor<8x2x?xi32>
        %254 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%253, %227 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%229 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %353 = arith.muli %in, %in_101 : i32
          %354 = arith.addi %353, %out : i32
          linalg.yield %354 : i32
        } -> tensor<8x2x4x16xi32>
        %255 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%254, %expanded_49 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %353, %cst_7 : f32
          %355 = arith.sitofp %in : i32 to f32
          %356 = arith.mulf %355, %354 : f32
          %357 = arith.mulf %356, %22 : f32
          linalg.yield %357 : f32
        } -> tensor<8x2x4x16xf32>
        %256 = linalg.batch_matmul ins(%118, %212 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%211 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %257 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%256, %117 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%207 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = arith.trunci %in : i64 to i32
          %354 = arith.sitofp %353 : i32 to f32
          %355 = arith.mulf %354, %in_101 : f32
          %356 = arith.mulf %355, %21 : f32
          linalg.yield %356 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_50 = tensor.collapse_shape %257 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %258 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%111, %collapsed_50 : tensor<i64>, tensor<16x?xf32>) outs(%217 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = linalg.index 1 : index
          %354 = arith.index_cast %353 : index to i64
          %355 = arith.cmpi sle, %354, %in : i64
          %356 = arith.select %355, %in_101, %cst_4 : f32
          %357 = arith.maximumf %356, %out : f32
          linalg.yield %357 : f32
        } -> tensor<16xf32>
        %259 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%111, %collapsed_50, %258 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%215 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %353 = linalg.index 1 : index
          %354 = arith.subf %in_101, %in_102 : f32
          %355 = math.exp %354 : f32
          %356 = arith.index_cast %353 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %355, %cst_1 : f32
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
        %expanded_51 = tensor.expand_shape %259 [[0, 1], [2]] output_shape [8, 2, %38] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %260 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%259 : tensor<16x?xi8>) outs(%220 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %353 = arith.sitofp %in : i8 to f32
          %354 = arith.addf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<16xf32>
        %expanded_52 = tensor.expand_shape %260 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %261 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_51 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %353 = arith.extsi %in : i8 to i32
          linalg.yield %353 : i32
        } -> tensor<8x2x?xi32>
        %262 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%261, %227 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%229 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %353 = arith.muli %in, %in_101 : i32
          %354 = arith.addi %353, %out : i32
          linalg.yield %354 : i32
        } -> tensor<8x2x4x16xi32>
        %263 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%262, %expanded_52 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %353, %cst_7 : f32
          %355 = arith.sitofp %in : i32 to f32
          %356 = arith.mulf %355, %354 : f32
          %357 = arith.mulf %356, %22 : f32
          linalg.yield %357 : f32
        } -> tensor<8x2x4x16xf32>
        %264 = linalg.batch_matmul ins(%126, %212 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%211 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %265 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%264, %125 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%207 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = arith.trunci %in : i64 to i32
          %354 = arith.sitofp %353 : i32 to f32
          %355 = arith.mulf %354, %in_101 : f32
          %356 = arith.mulf %355, %21 : f32
          linalg.yield %356 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_53 = tensor.collapse_shape %265 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %266 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%119, %collapsed_53 : tensor<i64>, tensor<16x?xf32>) outs(%217 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = linalg.index 1 : index
          %354 = arith.index_cast %353 : index to i64
          %355 = arith.cmpi sle, %354, %in : i64
          %356 = arith.select %355, %in_101, %cst_4 : f32
          %357 = arith.maximumf %356, %out : f32
          linalg.yield %357 : f32
        } -> tensor<16xf32>
        %267 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%119, %collapsed_53, %266 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%215 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %353 = linalg.index 1 : index
          %354 = arith.subf %in_101, %in_102 : f32
          %355 = math.exp %354 : f32
          %356 = arith.index_cast %353 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %355, %cst_1 : f32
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
        %expanded_54 = tensor.expand_shape %267 [[0, 1], [2]] output_shape [8, 2, %38] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %268 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%267 : tensor<16x?xi8>) outs(%220 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %353 = arith.sitofp %in : i8 to f32
          %354 = arith.addf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<16xf32>
        %expanded_55 = tensor.expand_shape %268 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %269 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_54 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %353 = arith.extsi %in : i8 to i32
          linalg.yield %353 : i32
        } -> tensor<8x2x?xi32>
        %270 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%269, %227 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%229 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %353 = arith.muli %in, %in_101 : i32
          %354 = arith.addi %353, %out : i32
          linalg.yield %354 : i32
        } -> tensor<8x2x4x16xi32>
        %271 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%270, %expanded_55 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %353, %cst_7 : f32
          %355 = arith.sitofp %in : i32 to f32
          %356 = arith.mulf %355, %354 : f32
          %357 = arith.mulf %356, %22 : f32
          linalg.yield %357 : f32
        } -> tensor<8x2x4x16xf32>
        %272 = linalg.batch_matmul ins(%134, %212 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%211 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %273 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%272, %133 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%207 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = arith.trunci %in : i64 to i32
          %354 = arith.sitofp %353 : i32 to f32
          %355 = arith.mulf %354, %in_101 : f32
          %356 = arith.mulf %355, %21 : f32
          linalg.yield %356 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_56 = tensor.collapse_shape %273 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %274 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%127, %collapsed_56 : tensor<i64>, tensor<16x?xf32>) outs(%217 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = linalg.index 1 : index
          %354 = arith.index_cast %353 : index to i64
          %355 = arith.cmpi sle, %354, %in : i64
          %356 = arith.select %355, %in_101, %cst_4 : f32
          %357 = arith.maximumf %356, %out : f32
          linalg.yield %357 : f32
        } -> tensor<16xf32>
        %275 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%127, %collapsed_56, %274 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%215 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %353 = linalg.index 1 : index
          %354 = arith.subf %in_101, %in_102 : f32
          %355 = math.exp %354 : f32
          %356 = arith.index_cast %353 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %355, %cst_1 : f32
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
        %expanded_57 = tensor.expand_shape %275 [[0, 1], [2]] output_shape [8, 2, %38] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %276 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%275 : tensor<16x?xi8>) outs(%220 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %353 = arith.sitofp %in : i8 to f32
          %354 = arith.addf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<16xf32>
        %expanded_58 = tensor.expand_shape %276 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %277 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_57 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %353 = arith.extsi %in : i8 to i32
          linalg.yield %353 : i32
        } -> tensor<8x2x?xi32>
        %278 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%277, %227 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%229 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %353 = arith.muli %in, %in_101 : i32
          %354 = arith.addi %353, %out : i32
          linalg.yield %354 : i32
        } -> tensor<8x2x4x16xi32>
        %279 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%278, %expanded_58 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %353, %cst_7 : f32
          %355 = arith.sitofp %in : i32 to f32
          %356 = arith.mulf %355, %354 : f32
          %357 = arith.mulf %356, %22 : f32
          linalg.yield %357 : f32
        } -> tensor<8x2x4x16xf32>
        %280 = linalg.batch_matmul ins(%142, %212 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%211 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %281 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%280, %141 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%207 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = arith.trunci %in : i64 to i32
          %354 = arith.sitofp %353 : i32 to f32
          %355 = arith.mulf %354, %in_101 : f32
          %356 = arith.mulf %355, %21 : f32
          linalg.yield %356 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_59 = tensor.collapse_shape %281 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %282 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%135, %collapsed_59 : tensor<i64>, tensor<16x?xf32>) outs(%217 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = linalg.index 1 : index
          %354 = arith.index_cast %353 : index to i64
          %355 = arith.cmpi sle, %354, %in : i64
          %356 = arith.select %355, %in_101, %cst_4 : f32
          %357 = arith.maximumf %356, %out : f32
          linalg.yield %357 : f32
        } -> tensor<16xf32>
        %283 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%135, %collapsed_59, %282 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%215 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %353 = linalg.index 1 : index
          %354 = arith.subf %in_101, %in_102 : f32
          %355 = math.exp %354 : f32
          %356 = arith.index_cast %353 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %355, %cst_1 : f32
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
        %expanded_60 = tensor.expand_shape %283 [[0, 1], [2]] output_shape [8, 2, %38] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %284 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%283 : tensor<16x?xi8>) outs(%220 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %353 = arith.sitofp %in : i8 to f32
          %354 = arith.addf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<16xf32>
        %expanded_61 = tensor.expand_shape %284 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %285 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_60 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %353 = arith.extsi %in : i8 to i32
          linalg.yield %353 : i32
        } -> tensor<8x2x?xi32>
        %286 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%285, %227 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%229 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %353 = arith.muli %in, %in_101 : i32
          %354 = arith.addi %353, %out : i32
          linalg.yield %354 : i32
        } -> tensor<8x2x4x16xi32>
        %287 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%286, %expanded_61 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %353, %cst_7 : f32
          %355 = arith.sitofp %in : i32 to f32
          %356 = arith.mulf %355, %354 : f32
          %357 = arith.mulf %356, %22 : f32
          linalg.yield %357 : f32
        } -> tensor<8x2x4x16xf32>
        %288 = linalg.batch_matmul ins(%150, %212 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%211 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %289 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%288, %149 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%207 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = arith.trunci %in : i64 to i32
          %354 = arith.sitofp %353 : i32 to f32
          %355 = arith.mulf %354, %in_101 : f32
          %356 = arith.mulf %355, %21 : f32
          linalg.yield %356 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_62 = tensor.collapse_shape %289 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %290 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%143, %collapsed_62 : tensor<i64>, tensor<16x?xf32>) outs(%217 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = linalg.index 1 : index
          %354 = arith.index_cast %353 : index to i64
          %355 = arith.cmpi sle, %354, %in : i64
          %356 = arith.select %355, %in_101, %cst_4 : f32
          %357 = arith.maximumf %356, %out : f32
          linalg.yield %357 : f32
        } -> tensor<16xf32>
        %291 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%143, %collapsed_62, %290 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%215 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %353 = linalg.index 1 : index
          %354 = arith.subf %in_101, %in_102 : f32
          %355 = math.exp %354 : f32
          %356 = arith.index_cast %353 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %355, %cst_1 : f32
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
        %expanded_63 = tensor.expand_shape %291 [[0, 1], [2]] output_shape [8, 2, %38] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %292 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%291 : tensor<16x?xi8>) outs(%220 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %353 = arith.sitofp %in : i8 to f32
          %354 = arith.addf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<16xf32>
        %expanded_64 = tensor.expand_shape %292 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %293 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_63 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %353 = arith.extsi %in : i8 to i32
          linalg.yield %353 : i32
        } -> tensor<8x2x?xi32>
        %294 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%293, %227 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%229 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %353 = arith.muli %in, %in_101 : i32
          %354 = arith.addi %353, %out : i32
          linalg.yield %354 : i32
        } -> tensor<8x2x4x16xi32>
        %295 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%294, %expanded_64 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %353, %cst_7 : f32
          %355 = arith.sitofp %in : i32 to f32
          %356 = arith.mulf %355, %354 : f32
          %357 = arith.mulf %356, %22 : f32
          linalg.yield %357 : f32
        } -> tensor<8x2x4x16xf32>
        %296 = linalg.batch_matmul ins(%158, %212 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%211 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %297 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%296, %157 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%207 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = arith.trunci %in : i64 to i32
          %354 = arith.sitofp %353 : i32 to f32
          %355 = arith.mulf %354, %in_101 : f32
          %356 = arith.mulf %355, %21 : f32
          linalg.yield %356 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_65 = tensor.collapse_shape %297 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %298 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%151, %collapsed_65 : tensor<i64>, tensor<16x?xf32>) outs(%217 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = linalg.index 1 : index
          %354 = arith.index_cast %353 : index to i64
          %355 = arith.cmpi sle, %354, %in : i64
          %356 = arith.select %355, %in_101, %cst_4 : f32
          %357 = arith.maximumf %356, %out : f32
          linalg.yield %357 : f32
        } -> tensor<16xf32>
        %299 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%151, %collapsed_65, %298 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%215 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %353 = linalg.index 1 : index
          %354 = arith.subf %in_101, %in_102 : f32
          %355 = math.exp %354 : f32
          %356 = arith.index_cast %353 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %355, %cst_1 : f32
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
        %expanded_66 = tensor.expand_shape %299 [[0, 1], [2]] output_shape [8, 2, %38] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %300 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%299 : tensor<16x?xi8>) outs(%220 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %353 = arith.sitofp %in : i8 to f32
          %354 = arith.addf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<16xf32>
        %expanded_67 = tensor.expand_shape %300 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %301 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_66 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %353 = arith.extsi %in : i8 to i32
          linalg.yield %353 : i32
        } -> tensor<8x2x?xi32>
        %302 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%301, %227 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%229 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %353 = arith.muli %in, %in_101 : i32
          %354 = arith.addi %353, %out : i32
          linalg.yield %354 : i32
        } -> tensor<8x2x4x16xi32>
        %303 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%302, %expanded_67 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %353, %cst_7 : f32
          %355 = arith.sitofp %in : i32 to f32
          %356 = arith.mulf %355, %354 : f32
          %357 = arith.mulf %356, %22 : f32
          linalg.yield %357 : f32
        } -> tensor<8x2x4x16xf32>
        %304 = linalg.batch_matmul ins(%166, %212 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%211 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %305 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%304, %165 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%207 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = arith.trunci %in : i64 to i32
          %354 = arith.sitofp %353 : i32 to f32
          %355 = arith.mulf %354, %in_101 : f32
          %356 = arith.mulf %355, %21 : f32
          linalg.yield %356 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_68 = tensor.collapse_shape %305 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %306 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%159, %collapsed_68 : tensor<i64>, tensor<16x?xf32>) outs(%217 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = linalg.index 1 : index
          %354 = arith.index_cast %353 : index to i64
          %355 = arith.cmpi sle, %354, %in : i64
          %356 = arith.select %355, %in_101, %cst_4 : f32
          %357 = arith.maximumf %356, %out : f32
          linalg.yield %357 : f32
        } -> tensor<16xf32>
        %307 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%159, %collapsed_68, %306 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%215 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %353 = linalg.index 1 : index
          %354 = arith.subf %in_101, %in_102 : f32
          %355 = math.exp %354 : f32
          %356 = arith.index_cast %353 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %355, %cst_1 : f32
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
        %expanded_69 = tensor.expand_shape %307 [[0, 1], [2]] output_shape [8, 2, %38] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %308 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%307 : tensor<16x?xi8>) outs(%220 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %353 = arith.sitofp %in : i8 to f32
          %354 = arith.addf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<16xf32>
        %expanded_70 = tensor.expand_shape %308 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %309 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_69 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %353 = arith.extsi %in : i8 to i32
          linalg.yield %353 : i32
        } -> tensor<8x2x?xi32>
        %310 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%309, %227 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%229 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %353 = arith.muli %in, %in_101 : i32
          %354 = arith.addi %353, %out : i32
          linalg.yield %354 : i32
        } -> tensor<8x2x4x16xi32>
        %311 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%310, %expanded_70 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %353, %cst_7 : f32
          %355 = arith.sitofp %in : i32 to f32
          %356 = arith.mulf %355, %354 : f32
          %357 = arith.mulf %356, %22 : f32
          linalg.yield %357 : f32
        } -> tensor<8x2x4x16xf32>
        %312 = linalg.batch_matmul ins(%174, %212 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%211 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %313 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%312, %173 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%207 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = arith.trunci %in : i64 to i32
          %354 = arith.sitofp %353 : i32 to f32
          %355 = arith.mulf %354, %in_101 : f32
          %356 = arith.mulf %355, %21 : f32
          linalg.yield %356 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_71 = tensor.collapse_shape %313 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %314 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%167, %collapsed_71 : tensor<i64>, tensor<16x?xf32>) outs(%217 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = linalg.index 1 : index
          %354 = arith.index_cast %353 : index to i64
          %355 = arith.cmpi sle, %354, %in : i64
          %356 = arith.select %355, %in_101, %cst_4 : f32
          %357 = arith.maximumf %356, %out : f32
          linalg.yield %357 : f32
        } -> tensor<16xf32>
        %315 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%167, %collapsed_71, %314 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%215 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %353 = linalg.index 1 : index
          %354 = arith.subf %in_101, %in_102 : f32
          %355 = math.exp %354 : f32
          %356 = arith.index_cast %353 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %355, %cst_1 : f32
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
        %expanded_72 = tensor.expand_shape %315 [[0, 1], [2]] output_shape [8, 2, %38] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %316 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%315 : tensor<16x?xi8>) outs(%220 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %353 = arith.sitofp %in : i8 to f32
          %354 = arith.addf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<16xf32>
        %expanded_73 = tensor.expand_shape %316 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %317 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_72 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %353 = arith.extsi %in : i8 to i32
          linalg.yield %353 : i32
        } -> tensor<8x2x?xi32>
        %318 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%317, %227 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%229 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %353 = arith.muli %in, %in_101 : i32
          %354 = arith.addi %353, %out : i32
          linalg.yield %354 : i32
        } -> tensor<8x2x4x16xi32>
        %319 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%318, %expanded_73 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %353, %cst_7 : f32
          %355 = arith.sitofp %in : i32 to f32
          %356 = arith.mulf %355, %354 : f32
          %357 = arith.mulf %356, %22 : f32
          linalg.yield %357 : f32
        } -> tensor<8x2x4x16xf32>
        %320 = linalg.batch_matmul ins(%182, %212 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%211 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %321 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%320, %181 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%207 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = arith.trunci %in : i64 to i32
          %354 = arith.sitofp %353 : i32 to f32
          %355 = arith.mulf %354, %in_101 : f32
          %356 = arith.mulf %355, %21 : f32
          linalg.yield %356 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_74 = tensor.collapse_shape %321 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %322 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%175, %collapsed_74 : tensor<i64>, tensor<16x?xf32>) outs(%217 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = linalg.index 1 : index
          %354 = arith.index_cast %353 : index to i64
          %355 = arith.cmpi sle, %354, %in : i64
          %356 = arith.select %355, %in_101, %cst_4 : f32
          %357 = arith.maximumf %356, %out : f32
          linalg.yield %357 : f32
        } -> tensor<16xf32>
        %323 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%175, %collapsed_74, %322 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%215 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %353 = linalg.index 1 : index
          %354 = arith.subf %in_101, %in_102 : f32
          %355 = math.exp %354 : f32
          %356 = arith.index_cast %353 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %355, %cst_1 : f32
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
        %expanded_75 = tensor.expand_shape %323 [[0, 1], [2]] output_shape [8, 2, %38] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %324 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%323 : tensor<16x?xi8>) outs(%220 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %353 = arith.sitofp %in : i8 to f32
          %354 = arith.addf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<16xf32>
        %expanded_76 = tensor.expand_shape %324 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %325 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_75 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %353 = arith.extsi %in : i8 to i32
          linalg.yield %353 : i32
        } -> tensor<8x2x?xi32>
        %326 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%325, %227 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%229 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %353 = arith.muli %in, %in_101 : i32
          %354 = arith.addi %353, %out : i32
          linalg.yield %354 : i32
        } -> tensor<8x2x4x16xi32>
        %327 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%326, %expanded_76 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %353, %cst_7 : f32
          %355 = arith.sitofp %in : i32 to f32
          %356 = arith.mulf %355, %354 : f32
          %357 = arith.mulf %356, %22 : f32
          linalg.yield %357 : f32
        } -> tensor<8x2x4x16xf32>
        %328 = linalg.batch_matmul ins(%190, %212 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%211 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %329 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%328, %189 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%207 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = arith.trunci %in : i64 to i32
          %354 = arith.sitofp %353 : i32 to f32
          %355 = arith.mulf %354, %in_101 : f32
          %356 = arith.mulf %355, %21 : f32
          linalg.yield %356 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_77 = tensor.collapse_shape %329 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %330 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%183, %collapsed_77 : tensor<i64>, tensor<16x?xf32>) outs(%217 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = linalg.index 1 : index
          %354 = arith.index_cast %353 : index to i64
          %355 = arith.cmpi sle, %354, %in : i64
          %356 = arith.select %355, %in_101, %cst_4 : f32
          %357 = arith.maximumf %356, %out : f32
          linalg.yield %357 : f32
        } -> tensor<16xf32>
        %331 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%183, %collapsed_77, %330 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%215 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %353 = linalg.index 1 : index
          %354 = arith.subf %in_101, %in_102 : f32
          %355 = math.exp %354 : f32
          %356 = arith.index_cast %353 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %355, %cst_1 : f32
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
        %expanded_78 = tensor.expand_shape %331 [[0, 1], [2]] output_shape [8, 2, %38] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %332 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%331 : tensor<16x?xi8>) outs(%220 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %353 = arith.sitofp %in : i8 to f32
          %354 = arith.addf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<16xf32>
        %expanded_79 = tensor.expand_shape %332 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %333 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_78 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %353 = arith.extsi %in : i8 to i32
          linalg.yield %353 : i32
        } -> tensor<8x2x?xi32>
        %334 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%333, %227 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%229 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %353 = arith.muli %in, %in_101 : i32
          %354 = arith.addi %353, %out : i32
          linalg.yield %354 : i32
        } -> tensor<8x2x4x16xi32>
        %335 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%334, %expanded_79 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %353, %cst_7 : f32
          %355 = arith.sitofp %in : i32 to f32
          %356 = arith.mulf %355, %354 : f32
          %357 = arith.mulf %356, %22 : f32
          linalg.yield %357 : f32
        } -> tensor<8x2x4x16xf32>
        %336 = linalg.batch_matmul ins(%198, %212 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%211 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %337 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%336, %197 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%207 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = arith.trunci %in : i64 to i32
          %354 = arith.sitofp %353 : i32 to f32
          %355 = arith.mulf %354, %in_101 : f32
          %356 = arith.mulf %355, %21 : f32
          linalg.yield %356 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_80 = tensor.collapse_shape %337 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %338 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%191, %collapsed_80 : tensor<i64>, tensor<16x?xf32>) outs(%217 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = linalg.index 1 : index
          %354 = arith.index_cast %353 : index to i64
          %355 = arith.cmpi sle, %354, %in : i64
          %356 = arith.select %355, %in_101, %cst_4 : f32
          %357 = arith.maximumf %356, %out : f32
          linalg.yield %357 : f32
        } -> tensor<16xf32>
        %339 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%191, %collapsed_80, %338 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%215 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %353 = linalg.index 1 : index
          %354 = arith.subf %in_101, %in_102 : f32
          %355 = math.exp %354 : f32
          %356 = arith.index_cast %353 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %355, %cst_1 : f32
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
        %expanded_81 = tensor.expand_shape %339 [[0, 1], [2]] output_shape [8, 2, %38] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %340 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%339 : tensor<16x?xi8>) outs(%220 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %353 = arith.sitofp %in : i8 to f32
          %354 = arith.addf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<16xf32>
        %expanded_82 = tensor.expand_shape %340 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %341 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_81 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %353 = arith.extsi %in : i8 to i32
          linalg.yield %353 : i32
        } -> tensor<8x2x?xi32>
        %342 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%341, %227 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%229 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %353 = arith.muli %in, %in_101 : i32
          %354 = arith.addi %353, %out : i32
          linalg.yield %354 : i32
        } -> tensor<8x2x4x16xi32>
        %343 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%342, %expanded_82 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %353, %cst_7 : f32
          %355 = arith.sitofp %in : i32 to f32
          %356 = arith.mulf %355, %354 : f32
          %357 = arith.mulf %356, %22 : f32
          linalg.yield %357 : f32
        } -> tensor<8x2x4x16xf32>
        %344 = linalg.batch_matmul ins(%206, %212 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%211 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %345 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%344, %205 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%207 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = arith.trunci %in : i64 to i32
          %354 = arith.sitofp %353 : i32 to f32
          %355 = arith.mulf %354, %in_101 : f32
          %356 = arith.mulf %355, %21 : f32
          linalg.yield %356 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_83 = tensor.collapse_shape %345 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %346 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%199, %collapsed_83 : tensor<i64>, tensor<16x?xf32>) outs(%217 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_101: f32, %out: f32):
          %353 = linalg.index 1 : index
          %354 = arith.index_cast %353 : index to i64
          %355 = arith.cmpi sle, %354, %in : i64
          %356 = arith.select %355, %in_101, %cst_4 : f32
          %357 = arith.maximumf %356, %out : f32
          linalg.yield %357 : f32
        } -> tensor<16xf32>
        %347 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%199, %collapsed_83, %346 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%215 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_101: f32, %in_102: f32, %out: i8):
          %353 = linalg.index 1 : index
          %354 = arith.subf %in_101, %in_102 : f32
          %355 = math.exp %354 : f32
          %356 = arith.index_cast %353 : index to i64
          %357 = arith.cmpi sle, %356, %in : i64
          %358 = arith.select %357, %355, %cst_1 : f32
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
        %expanded_84 = tensor.expand_shape %347 [[0, 1], [2]] output_shape [8, 2, %38] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %348 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%347 : tensor<16x?xi8>) outs(%220 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %353 = arith.sitofp %in : i8 to f32
          %354 = arith.addf %353, %out : f32
          linalg.yield %354 : f32
        } -> tensor<16xf32>
        %expanded_85 = tensor.expand_shape %348 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %349 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_84 : tensor<8x2x?xi8>) outs(%226 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %353 = arith.extsi %in : i8 to i32
          linalg.yield %353 : i32
        } -> tensor<8x2x?xi32>
        %350 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%349, %227 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%229 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_101: i32, %out: i32):
          %353 = arith.muli %in, %in_101 : i32
          %354 = arith.addi %353, %out : i32
          linalg.yield %354 : i32
        } -> tensor<8x2x4x16xi32>
        %351 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%350, %expanded_85 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%222 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_101: f32, %out: f32):
          %353 = arith.divf %cst_0, %in_101 : f32
          %354 = arith.mulf %353, %cst_7 : f32
          %355 = arith.sitofp %in : i32 to f32
          %356 = arith.mulf %355, %354 : f32
          %357 = arith.mulf %356, %22 : f32
          linalg.yield %357 : f32
        } -> tensor<8x2x4x16xf32>
        %352 = tensor.empty() : tensor<16x8x2x4x16xf32>
        %inserted_slice = tensor.insert_slice %231 into %352[0, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_86 = tensor.insert_slice %239 into %inserted_slice[1, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_87 = tensor.insert_slice %247 into %inserted_slice_86[2, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_88 = tensor.insert_slice %255 into %inserted_slice_87[3, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_89 = tensor.insert_slice %263 into %inserted_slice_88[4, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_90 = tensor.insert_slice %271 into %inserted_slice_89[5, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_91 = tensor.insert_slice %279 into %inserted_slice_90[6, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_92 = tensor.insert_slice %287 into %inserted_slice_91[7, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_93 = tensor.insert_slice %295 into %inserted_slice_92[8, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_94 = tensor.insert_slice %303 into %inserted_slice_93[9, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_95 = tensor.insert_slice %311 into %inserted_slice_94[10, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_96 = tensor.insert_slice %319 into %inserted_slice_95[11, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_97 = tensor.insert_slice %327 into %inserted_slice_96[12, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_98 = tensor.insert_slice %335 into %inserted_slice_97[13, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_99 = tensor.insert_slice %343 into %inserted_slice_98[14, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        %inserted_slice_100 = tensor.insert_slice %351 into %inserted_slice_99[15, 0, 0, 0, 0] [1, 8, 2, 4, 16] [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> into tensor<16x8x2x4x16xf32>
        iree_tensor_ext.dispatch.tensor.store %inserted_slice_100, %32, offsets = [0, 0, 0, 0, 0], sizes = [16, 8, 2, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<16x8x2x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x4x16xf32>>
        return
      }
    }
  }
}
