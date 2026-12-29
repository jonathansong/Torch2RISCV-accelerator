hal.executable public @prefill$async_dispatch_90 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_90_matmul_like_4xDx16x256_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2, %arg3)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_90_matmul_like_4xDx16x256_i32() {
        %c16 = arith.constant 16 : index
        %cst = arith.constant 0.00787401571 : f32
        %cst_0 = arith.constant 1.000000e+00 : f32
        %c4 = arith.constant 4 : index
        %cst_1 = arith.constant 6.51847458 : f32
        %cst_2 = arith.constant 0x7F800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0xFF800000 : f32
        %cst_5 = arith.constant -3.40282347E+38 : f32
        %cst_6 = arith.constant -1.270000e+02 : f32
        %cst_7 = arith.constant 1.270000e+02 : f32
        %c2 = arith.constant 2 : index
        %c128 = arith.constant 128 : index
        %c1 = arith.constant 1 : index
        %cst_8 = arith.constant 0.000000e+00 : f32
        %cst_9 = arith.constant 3.906250e-03 : f32
        %cst_10 = arith.constant 9.99999997E-7 : f32
        %c0 = arith.constant 0 : index
        %c147456 = arith.constant 147456 : index
        %c21504 = arith.constant 21504 : index
        %c1131008 = arith.constant 1131008 : index
        %c1655296 = arith.constant 1655296 : index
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
        %11 = arith.index_castui %1 : i32 to index
        %12 = arith.index_castui %2 : i32 to index
        %13 = arith.index_castui %3 : i32 to index
        %14 = arith.index_castui %4 : i32 to index
        %15 = arith.index_castui %5 : i32 to index
        %16 = arith.index_castui %6 : i32 to index
        %17 = arith.index_castui %7 : i32 to index
        %18 = arith.bitcast %8 : i32 to f32
        %19 = arith.bitcast %9 : i32 to f32
        %20:8 = util.assume.int 
            %10[<umin = 81920, umax = 81920, udiv = 81920>, <umin = 40000, umax = 40000, udiv = 40000>, <umin = 81920, umax = 81920, udiv = 81920>, <umin = 40000, umax = 40000, udiv = 40000>], 
            %11[<umin = 1129984, umax = 1129984, udiv = 1129984>, <umin = 1112576, umax = 1112576, udiv = 1112576>, <umin = 1129984, umax = 1129984, udiv = 1129984>, <umin = 1112576, umax = 1112576, udiv = 1112576>], 
            %12[<umin = 401408, umax = 401408, udiv = 401408>, <umin = 675840, umax = 675840, udiv = 675840>, <umin = 401408, umax = 401408, udiv = 401408>, <umin = 675840, umax = 675840, udiv = 675840>], 
            %13[<umin = 266240, umax = 266240, udiv = 266240>, <umin = 540672, umax = 540672, udiv = 540672>, <umin = 266240, umax = 266240, udiv = 266240>, <umin = 540672, umax = 540672, udiv = 540672>], 
            %14[<umin = 175104, umax = 175104, udiv = 175104>, <umin = 257024, umax = 257024, udiv = 257024>, <umin = 175104, umax = 175104, udiv = 175104>, <umin = 257024, umax = 257024, udiv = 257024>], 
            %15<umin = 0, umax = 33>, 
            %16<umin = 0, umax = 528, udiv = 16>, 
            %17<umin = 0, umax = 528>
          : index, index, index, index, index, index, index, index
        %21 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%20#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>>
        %22 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%20#1) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %23 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c147456) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>>
        %24 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c21504) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %25 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>>
        %26 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c1131008) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x256xf32>>
        %27 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c1655296) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x256xf32>>
        %28 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%20#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x34x256x16xi8>>
        %29 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%20#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x528x16xi8>>
        %30 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%20#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x16x16xf32>>
        %31 = iree_tensor_ext.dispatch.workload.ordinal %20#5, 0 : index
        %32 = iree_tensor_ext.dispatch.workload.ordinal %20#6, 1 : index
        %33 = iree_tensor_ext.dispatch.workload.ordinal %20#7, 2 : index
        %34 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %35 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %36 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [0, 0], sizes = [512, 256], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x256xf32>> -> tensor<512x256xf32>
        %37 = iree_tensor_ext.dispatch.tensor.load %27, offsets = [0, 0], sizes = [512, 256], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x256xf32>> -> tensor<512x256xf32>
        %38 = util.assume.int %31<umin = 0, umax = 512> : index
        %39 = util.assume.int %32<umin = 0, umax = 512> : index
        %40 = util.assume.int %33<umin = 0, umax = 512> : index
        %41 = tensor.empty() : tensor<4x256xf32>
        %42 = tensor.empty() : tensor<4xf32>
        %43 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0, 0, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %44 = linalg.fill ins(%cst_8 : f32) outs(%42 : tensor<4xf32>) -> tensor<4xf32>
        %45 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%43 : tensor<4x256xf32>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %46 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%43, %45, %34 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<4x256xf32>
        %expanded = tensor.expand_shape %46 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %47 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0, 1, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %48 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%47 : tensor<4x256xf32>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %49 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%47, %48, %34 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<4x256xf32>
        %expanded_11 = tensor.expand_shape %49 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %50 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0, 2, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %51 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%50 : tensor<4x256xf32>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %52 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%50, %51, %34 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<4x256xf32>
        %expanded_12 = tensor.expand_shape %52 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %53 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0, 3, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %54 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%53 : tensor<4x256xf32>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %55 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%53, %54, %34 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<4x256xf32>
        %expanded_13 = tensor.expand_shape %55 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %56 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0, 4, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %57 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%56 : tensor<4x256xf32>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %58 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%56, %57, %34 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<4x256xf32>
        %expanded_14 = tensor.expand_shape %58 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %59 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0, 5, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %60 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%59 : tensor<4x256xf32>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %61 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%59, %60, %34 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<4x256xf32>
        %expanded_15 = tensor.expand_shape %61 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %62 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0, 6, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %63 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%62 : tensor<4x256xf32>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %64 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%62, %63, %34 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<4x256xf32>
        %expanded_16 = tensor.expand_shape %64 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %65 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0, 7, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %66 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%65 : tensor<4x256xf32>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %67 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%65, %66, %34 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<4x256xf32>
        %expanded_17 = tensor.expand_shape %67 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %68 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0, 8, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %69 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%68 : tensor<4x256xf32>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %70 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%68, %69, %34 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<4x256xf32>
        %expanded_18 = tensor.expand_shape %70 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %71 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0, 9, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %72 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%71 : tensor<4x256xf32>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %73 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%71, %72, %34 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<4x256xf32>
        %expanded_19 = tensor.expand_shape %73 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %74 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0, 10, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %75 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%74 : tensor<4x256xf32>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %76 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%74, %75, %34 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<4x256xf32>
        %expanded_20 = tensor.expand_shape %76 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %77 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0, 11, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %78 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%77 : tensor<4x256xf32>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %79 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%77, %78, %34 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<4x256xf32>
        %expanded_21 = tensor.expand_shape %79 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %80 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0, 12, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %81 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%80 : tensor<4x256xf32>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %82 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%80, %81, %34 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<4x256xf32>
        %expanded_22 = tensor.expand_shape %82 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %83 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0, 13, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %84 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%83 : tensor<4x256xf32>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %85 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%83, %84, %34 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<4x256xf32>
        %expanded_23 = tensor.expand_shape %85 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %86 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0, 14, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %87 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%86 : tensor<4x256xf32>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %88 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%86, %87, %34 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<4x256xf32>
        %expanded_24 = tensor.expand_shape %88 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %89 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0, 15, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %90 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%89 : tensor<4x256xf32>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %91 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%89, %90, %34 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<4x256xf32>
        %expanded_25 = tensor.expand_shape %91 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %92 = tensor.empty() : tensor<256xf32>
        %93 = tensor.empty() : tensor<f32>
        %94 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 0, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %95 = linalg.fill ins(%cst_8 : f32) outs(%93 : tensor<f32>) -> tensor<f32>
        %96 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%94 : tensor<256xf32>) outs(%95 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<f32>
        %97 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%94, %96, %35 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%92 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<256xf32>
        %expanded_26 = tensor.expand_shape %97 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %98 = tensor.empty() : tensor<256xi8>
        %99 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %100:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%97, %99 : tensor<256xf32>, tensor<i64>) outs(%92, %92, %98 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_72: i64, %out: f32, %out_73: f32, %out_74: i8):
          %385 = linalg.index 0 : index
          %386 = arith.index_cast %in_72 : i64 to index
          %extracted = tensor.extract %36[%386, %385] : tensor<512x256xf32>
          %extracted_75 = tensor.extract %37[%386, %385] : tensor<512x256xf32>
          %387 = arith.remsi %385, %c2 : index
          %388 = arith.divsi %385, %c2 : index
          %389 = arith.remsi %388, %c128 : index
          %390 = arith.subi %c1, %387 : index
          %extracted_76 = tensor.extract %expanded_26[%c0, %c0, %c0, %389, %390, %c0] : tensor<1x1x1x128x2x1xf32>
          %391 = arith.negf %extracted_76 : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted_76 : f32
          %394 = arith.mulf %393, %extracted : f32
          %395 = arith.mulf %in, %extracted_75 : f32
          %396 = arith.addf %395, %394 : f32
          %397 = arith.mulf %396, %cst_1 : f32
          %398 = arith.cmpf une, %397, %397 : f32
          %399 = arith.select %398, %cst_8, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_2 : f32
          %401 = arith.select %400, %cst_3, %399 : f32
          %402 = arith.cmpf oeq, %401, %cst_4 : f32
          %403 = arith.select %402, %cst_5, %401 : f32
          %404 = math.roundeven %403 : f32
          %405 = arith.cmpf ult, %404, %cst_6 : f32
          %406 = arith.select %405, %cst_6, %404 : f32
          %407 = arith.cmpf ugt, %406, %cst_7 : f32
          %408 = arith.select %407, %cst_7, %406 : f32
          %409 = arith.fptosi %408 : f32 to i8
          linalg.yield %extracted, %extracted_75, %409 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %101 = tensor.empty() : tensor<4x256xi32>
        %102 = linalg.fill ins(%cst_4 : f32) outs(%42 : tensor<4xf32>) -> tensor<4xf32>
        %103 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%46, %100#1, %100#0 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = linalg.index 0 : index
          %386 = arith.remsi %385, %c4 : index
          %387 = linalg.index 1 : index
          %388 = arith.remsi %387, %c2 : index
          %389 = arith.divsi %387, %c2 : index
          %390 = arith.subi %c1, %388 : index
          %extracted = tensor.extract %expanded[%c0, %386, %c0, %389, %390, %c0] : tensor<1x4x1x128x2x1xf32>
          %391 = arith.negf %extracted : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted : f32
          %394 = arith.mulf %393, %in_73 : f32
          %395 = arith.mulf %in, %in_72 : f32
          %396 = arith.addf %395, %394 : f32
          linalg.yield %396 : f32
        } -> tensor<4x256xf32>
        %104 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%103 : tensor<4x256xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = math.absf %in : f32
          %386 = arith.maximumf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %105 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%104 : tensor<4xf32>) outs(%42 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %cst : f32
          linalg.yield %385 : f32
        } -> tensor<4xf32>
        %106 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%103, %105 : tensor<4x256xf32>, tensor<4xf32>) outs(%101 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_72: f32, %out: i32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.cmpf une, %386, %386 : f32
          %388 = arith.select %387, %cst_8, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_2 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = arith.cmpf oeq, %390, %cst_4 : f32
          %392 = arith.select %391, %cst_5, %390 : f32
          %393 = math.roundeven %392 : f32
          %394 = arith.cmpf ult, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_6, %393 : f32
          %396 = arith.cmpf ugt, %395, %cst_7 : f32
          %397 = arith.select %396, %cst_7, %395 : f32
          %398 = arith.fptosi %397 : f32 to i8
          %399 = arith.extsi %398 : i8 to i32
          linalg.yield %399 : i32
        } -> tensor<4x256xi32>
        %107 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 1, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %108 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%107 : tensor<256xf32>) outs(%95 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<f32>
        %109 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%107, %108, %35 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%92 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<256xf32>
        %expanded_27 = tensor.expand_shape %109 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %110 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [1], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %111:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%109, %110 : tensor<256xf32>, tensor<i64>) outs(%92, %92, %98 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_72: i64, %out: f32, %out_73: f32, %out_74: i8):
          %385 = linalg.index 0 : index
          %386 = arith.index_cast %in_72 : i64 to index
          %extracted = tensor.extract %36[%386, %385] : tensor<512x256xf32>
          %extracted_75 = tensor.extract %37[%386, %385] : tensor<512x256xf32>
          %387 = arith.remsi %385, %c2 : index
          %388 = arith.divsi %385, %c2 : index
          %389 = arith.remsi %388, %c128 : index
          %390 = arith.subi %c1, %387 : index
          %extracted_76 = tensor.extract %expanded_27[%c0, %c0, %c0, %389, %390, %c0] : tensor<1x1x1x128x2x1xf32>
          %391 = arith.negf %extracted_76 : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted_76 : f32
          %394 = arith.mulf %393, %extracted : f32
          %395 = arith.mulf %in, %extracted_75 : f32
          %396 = arith.addf %395, %394 : f32
          %397 = arith.mulf %396, %cst_1 : f32
          %398 = arith.cmpf une, %397, %397 : f32
          %399 = arith.select %398, %cst_8, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_2 : f32
          %401 = arith.select %400, %cst_3, %399 : f32
          %402 = arith.cmpf oeq, %401, %cst_4 : f32
          %403 = arith.select %402, %cst_5, %401 : f32
          %404 = math.roundeven %403 : f32
          %405 = arith.cmpf ult, %404, %cst_6 : f32
          %406 = arith.select %405, %cst_6, %404 : f32
          %407 = arith.cmpf ugt, %406, %cst_7 : f32
          %408 = arith.select %407, %cst_7, %406 : f32
          %409 = arith.fptosi %408 : f32 to i8
          linalg.yield %extracted, %extracted_75, %409 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %112 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%49, %111#1, %111#0 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = linalg.index 0 : index
          %386 = arith.remsi %385, %c4 : index
          %387 = linalg.index 1 : index
          %388 = arith.remsi %387, %c2 : index
          %389 = arith.divsi %387, %c2 : index
          %390 = arith.subi %c1, %388 : index
          %extracted = tensor.extract %expanded_11[%c0, %386, %c0, %389, %390, %c0] : tensor<1x4x1x128x2x1xf32>
          %391 = arith.negf %extracted : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted : f32
          %394 = arith.mulf %393, %in_73 : f32
          %395 = arith.mulf %in, %in_72 : f32
          %396 = arith.addf %395, %394 : f32
          linalg.yield %396 : f32
        } -> tensor<4x256xf32>
        %113 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%112 : tensor<4x256xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = math.absf %in : f32
          %386 = arith.maximumf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %114 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%113 : tensor<4xf32>) outs(%42 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %cst : f32
          linalg.yield %385 : f32
        } -> tensor<4xf32>
        %115 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%112, %114 : tensor<4x256xf32>, tensor<4xf32>) outs(%101 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_72: f32, %out: i32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.cmpf une, %386, %386 : f32
          %388 = arith.select %387, %cst_8, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_2 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = arith.cmpf oeq, %390, %cst_4 : f32
          %392 = arith.select %391, %cst_5, %390 : f32
          %393 = math.roundeven %392 : f32
          %394 = arith.cmpf ult, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_6, %393 : f32
          %396 = arith.cmpf ugt, %395, %cst_7 : f32
          %397 = arith.select %396, %cst_7, %395 : f32
          %398 = arith.fptosi %397 : f32 to i8
          %399 = arith.extsi %398 : i8 to i32
          linalg.yield %399 : i32
        } -> tensor<4x256xi32>
        %116 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 2, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %117 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%116 : tensor<256xf32>) outs(%95 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<f32>
        %118 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%116, %117, %35 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%92 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<256xf32>
        %expanded_28 = tensor.expand_shape %118 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %119 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [2], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %120:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%118, %119 : tensor<256xf32>, tensor<i64>) outs(%92, %92, %98 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_72: i64, %out: f32, %out_73: f32, %out_74: i8):
          %385 = linalg.index 0 : index
          %386 = arith.index_cast %in_72 : i64 to index
          %extracted = tensor.extract %36[%386, %385] : tensor<512x256xf32>
          %extracted_75 = tensor.extract %37[%386, %385] : tensor<512x256xf32>
          %387 = arith.remsi %385, %c2 : index
          %388 = arith.divsi %385, %c2 : index
          %389 = arith.remsi %388, %c128 : index
          %390 = arith.subi %c1, %387 : index
          %extracted_76 = tensor.extract %expanded_28[%c0, %c0, %c0, %389, %390, %c0] : tensor<1x1x1x128x2x1xf32>
          %391 = arith.negf %extracted_76 : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted_76 : f32
          %394 = arith.mulf %393, %extracted : f32
          %395 = arith.mulf %in, %extracted_75 : f32
          %396 = arith.addf %395, %394 : f32
          %397 = arith.mulf %396, %cst_1 : f32
          %398 = arith.cmpf une, %397, %397 : f32
          %399 = arith.select %398, %cst_8, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_2 : f32
          %401 = arith.select %400, %cst_3, %399 : f32
          %402 = arith.cmpf oeq, %401, %cst_4 : f32
          %403 = arith.select %402, %cst_5, %401 : f32
          %404 = math.roundeven %403 : f32
          %405 = arith.cmpf ult, %404, %cst_6 : f32
          %406 = arith.select %405, %cst_6, %404 : f32
          %407 = arith.cmpf ugt, %406, %cst_7 : f32
          %408 = arith.select %407, %cst_7, %406 : f32
          %409 = arith.fptosi %408 : f32 to i8
          linalg.yield %extracted, %extracted_75, %409 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %121 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%52, %120#1, %120#0 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = linalg.index 0 : index
          %386 = arith.remsi %385, %c4 : index
          %387 = linalg.index 1 : index
          %388 = arith.remsi %387, %c2 : index
          %389 = arith.divsi %387, %c2 : index
          %390 = arith.subi %c1, %388 : index
          %extracted = tensor.extract %expanded_12[%c0, %386, %c0, %389, %390, %c0] : tensor<1x4x1x128x2x1xf32>
          %391 = arith.negf %extracted : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted : f32
          %394 = arith.mulf %393, %in_73 : f32
          %395 = arith.mulf %in, %in_72 : f32
          %396 = arith.addf %395, %394 : f32
          linalg.yield %396 : f32
        } -> tensor<4x256xf32>
        %122 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%121 : tensor<4x256xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = math.absf %in : f32
          %386 = arith.maximumf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %123 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%122 : tensor<4xf32>) outs(%42 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %cst : f32
          linalg.yield %385 : f32
        } -> tensor<4xf32>
        %124 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%121, %123 : tensor<4x256xf32>, tensor<4xf32>) outs(%101 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_72: f32, %out: i32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.cmpf une, %386, %386 : f32
          %388 = arith.select %387, %cst_8, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_2 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = arith.cmpf oeq, %390, %cst_4 : f32
          %392 = arith.select %391, %cst_5, %390 : f32
          %393 = math.roundeven %392 : f32
          %394 = arith.cmpf ult, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_6, %393 : f32
          %396 = arith.cmpf ugt, %395, %cst_7 : f32
          %397 = arith.select %396, %cst_7, %395 : f32
          %398 = arith.fptosi %397 : f32 to i8
          %399 = arith.extsi %398 : i8 to i32
          linalg.yield %399 : i32
        } -> tensor<4x256xi32>
        %125 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 3, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %126 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%125 : tensor<256xf32>) outs(%95 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<f32>
        %127 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%125, %126, %35 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%92 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<256xf32>
        %expanded_29 = tensor.expand_shape %127 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %128 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [3], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %129:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%127, %128 : tensor<256xf32>, tensor<i64>) outs(%92, %92, %98 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_72: i64, %out: f32, %out_73: f32, %out_74: i8):
          %385 = linalg.index 0 : index
          %386 = arith.index_cast %in_72 : i64 to index
          %extracted = tensor.extract %36[%386, %385] : tensor<512x256xf32>
          %extracted_75 = tensor.extract %37[%386, %385] : tensor<512x256xf32>
          %387 = arith.remsi %385, %c2 : index
          %388 = arith.divsi %385, %c2 : index
          %389 = arith.remsi %388, %c128 : index
          %390 = arith.subi %c1, %387 : index
          %extracted_76 = tensor.extract %expanded_29[%c0, %c0, %c0, %389, %390, %c0] : tensor<1x1x1x128x2x1xf32>
          %391 = arith.negf %extracted_76 : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted_76 : f32
          %394 = arith.mulf %393, %extracted : f32
          %395 = arith.mulf %in, %extracted_75 : f32
          %396 = arith.addf %395, %394 : f32
          %397 = arith.mulf %396, %cst_1 : f32
          %398 = arith.cmpf une, %397, %397 : f32
          %399 = arith.select %398, %cst_8, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_2 : f32
          %401 = arith.select %400, %cst_3, %399 : f32
          %402 = arith.cmpf oeq, %401, %cst_4 : f32
          %403 = arith.select %402, %cst_5, %401 : f32
          %404 = math.roundeven %403 : f32
          %405 = arith.cmpf ult, %404, %cst_6 : f32
          %406 = arith.select %405, %cst_6, %404 : f32
          %407 = arith.cmpf ugt, %406, %cst_7 : f32
          %408 = arith.select %407, %cst_7, %406 : f32
          %409 = arith.fptosi %408 : f32 to i8
          linalg.yield %extracted, %extracted_75, %409 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %130 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%55, %129#1, %129#0 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = linalg.index 0 : index
          %386 = arith.remsi %385, %c4 : index
          %387 = linalg.index 1 : index
          %388 = arith.remsi %387, %c2 : index
          %389 = arith.divsi %387, %c2 : index
          %390 = arith.subi %c1, %388 : index
          %extracted = tensor.extract %expanded_13[%c0, %386, %c0, %389, %390, %c0] : tensor<1x4x1x128x2x1xf32>
          %391 = arith.negf %extracted : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted : f32
          %394 = arith.mulf %393, %in_73 : f32
          %395 = arith.mulf %in, %in_72 : f32
          %396 = arith.addf %395, %394 : f32
          linalg.yield %396 : f32
        } -> tensor<4x256xf32>
        %131 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%130 : tensor<4x256xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = math.absf %in : f32
          %386 = arith.maximumf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %132 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%131 : tensor<4xf32>) outs(%42 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %cst : f32
          linalg.yield %385 : f32
        } -> tensor<4xf32>
        %133 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%130, %132 : tensor<4x256xf32>, tensor<4xf32>) outs(%101 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_72: f32, %out: i32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.cmpf une, %386, %386 : f32
          %388 = arith.select %387, %cst_8, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_2 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = arith.cmpf oeq, %390, %cst_4 : f32
          %392 = arith.select %391, %cst_5, %390 : f32
          %393 = math.roundeven %392 : f32
          %394 = arith.cmpf ult, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_6, %393 : f32
          %396 = arith.cmpf ugt, %395, %cst_7 : f32
          %397 = arith.select %396, %cst_7, %395 : f32
          %398 = arith.fptosi %397 : f32 to i8
          %399 = arith.extsi %398 : i8 to i32
          linalg.yield %399 : i32
        } -> tensor<4x256xi32>
        %134 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 4, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %135 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%134 : tensor<256xf32>) outs(%95 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<f32>
        %136 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%134, %135, %35 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%92 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<256xf32>
        %expanded_30 = tensor.expand_shape %136 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %137 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [4], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %138:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%136, %137 : tensor<256xf32>, tensor<i64>) outs(%92, %92, %98 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_72: i64, %out: f32, %out_73: f32, %out_74: i8):
          %385 = linalg.index 0 : index
          %386 = arith.index_cast %in_72 : i64 to index
          %extracted = tensor.extract %36[%386, %385] : tensor<512x256xf32>
          %extracted_75 = tensor.extract %37[%386, %385] : tensor<512x256xf32>
          %387 = arith.remsi %385, %c2 : index
          %388 = arith.divsi %385, %c2 : index
          %389 = arith.remsi %388, %c128 : index
          %390 = arith.subi %c1, %387 : index
          %extracted_76 = tensor.extract %expanded_30[%c0, %c0, %c0, %389, %390, %c0] : tensor<1x1x1x128x2x1xf32>
          %391 = arith.negf %extracted_76 : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted_76 : f32
          %394 = arith.mulf %393, %extracted : f32
          %395 = arith.mulf %in, %extracted_75 : f32
          %396 = arith.addf %395, %394 : f32
          %397 = arith.mulf %396, %cst_1 : f32
          %398 = arith.cmpf une, %397, %397 : f32
          %399 = arith.select %398, %cst_8, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_2 : f32
          %401 = arith.select %400, %cst_3, %399 : f32
          %402 = arith.cmpf oeq, %401, %cst_4 : f32
          %403 = arith.select %402, %cst_5, %401 : f32
          %404 = math.roundeven %403 : f32
          %405 = arith.cmpf ult, %404, %cst_6 : f32
          %406 = arith.select %405, %cst_6, %404 : f32
          %407 = arith.cmpf ugt, %406, %cst_7 : f32
          %408 = arith.select %407, %cst_7, %406 : f32
          %409 = arith.fptosi %408 : f32 to i8
          linalg.yield %extracted, %extracted_75, %409 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %139 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%58, %138#1, %138#0 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = linalg.index 0 : index
          %386 = arith.remsi %385, %c4 : index
          %387 = linalg.index 1 : index
          %388 = arith.remsi %387, %c2 : index
          %389 = arith.divsi %387, %c2 : index
          %390 = arith.subi %c1, %388 : index
          %extracted = tensor.extract %expanded_14[%c0, %386, %c0, %389, %390, %c0] : tensor<1x4x1x128x2x1xf32>
          %391 = arith.negf %extracted : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted : f32
          %394 = arith.mulf %393, %in_73 : f32
          %395 = arith.mulf %in, %in_72 : f32
          %396 = arith.addf %395, %394 : f32
          linalg.yield %396 : f32
        } -> tensor<4x256xf32>
        %140 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%139 : tensor<4x256xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = math.absf %in : f32
          %386 = arith.maximumf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %141 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%140 : tensor<4xf32>) outs(%42 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %cst : f32
          linalg.yield %385 : f32
        } -> tensor<4xf32>
        %142 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%139, %141 : tensor<4x256xf32>, tensor<4xf32>) outs(%101 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_72: f32, %out: i32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.cmpf une, %386, %386 : f32
          %388 = arith.select %387, %cst_8, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_2 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = arith.cmpf oeq, %390, %cst_4 : f32
          %392 = arith.select %391, %cst_5, %390 : f32
          %393 = math.roundeven %392 : f32
          %394 = arith.cmpf ult, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_6, %393 : f32
          %396 = arith.cmpf ugt, %395, %cst_7 : f32
          %397 = arith.select %396, %cst_7, %395 : f32
          %398 = arith.fptosi %397 : f32 to i8
          %399 = arith.extsi %398 : i8 to i32
          linalg.yield %399 : i32
        } -> tensor<4x256xi32>
        %143 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 5, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %144 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%143 : tensor<256xf32>) outs(%95 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<f32>
        %145 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%143, %144, %35 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%92 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<256xf32>
        %expanded_31 = tensor.expand_shape %145 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %146 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [5], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %147:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%145, %146 : tensor<256xf32>, tensor<i64>) outs(%92, %92, %98 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_72: i64, %out: f32, %out_73: f32, %out_74: i8):
          %385 = linalg.index 0 : index
          %386 = arith.index_cast %in_72 : i64 to index
          %extracted = tensor.extract %36[%386, %385] : tensor<512x256xf32>
          %extracted_75 = tensor.extract %37[%386, %385] : tensor<512x256xf32>
          %387 = arith.remsi %385, %c2 : index
          %388 = arith.divsi %385, %c2 : index
          %389 = arith.remsi %388, %c128 : index
          %390 = arith.subi %c1, %387 : index
          %extracted_76 = tensor.extract %expanded_31[%c0, %c0, %c0, %389, %390, %c0] : tensor<1x1x1x128x2x1xf32>
          %391 = arith.negf %extracted_76 : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted_76 : f32
          %394 = arith.mulf %393, %extracted : f32
          %395 = arith.mulf %in, %extracted_75 : f32
          %396 = arith.addf %395, %394 : f32
          %397 = arith.mulf %396, %cst_1 : f32
          %398 = arith.cmpf une, %397, %397 : f32
          %399 = arith.select %398, %cst_8, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_2 : f32
          %401 = arith.select %400, %cst_3, %399 : f32
          %402 = arith.cmpf oeq, %401, %cst_4 : f32
          %403 = arith.select %402, %cst_5, %401 : f32
          %404 = math.roundeven %403 : f32
          %405 = arith.cmpf ult, %404, %cst_6 : f32
          %406 = arith.select %405, %cst_6, %404 : f32
          %407 = arith.cmpf ugt, %406, %cst_7 : f32
          %408 = arith.select %407, %cst_7, %406 : f32
          %409 = arith.fptosi %408 : f32 to i8
          linalg.yield %extracted, %extracted_75, %409 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %148 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%61, %147#1, %147#0 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = linalg.index 0 : index
          %386 = arith.remsi %385, %c4 : index
          %387 = linalg.index 1 : index
          %388 = arith.remsi %387, %c2 : index
          %389 = arith.divsi %387, %c2 : index
          %390 = arith.subi %c1, %388 : index
          %extracted = tensor.extract %expanded_15[%c0, %386, %c0, %389, %390, %c0] : tensor<1x4x1x128x2x1xf32>
          %391 = arith.negf %extracted : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted : f32
          %394 = arith.mulf %393, %in_73 : f32
          %395 = arith.mulf %in, %in_72 : f32
          %396 = arith.addf %395, %394 : f32
          linalg.yield %396 : f32
        } -> tensor<4x256xf32>
        %149 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%148 : tensor<4x256xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = math.absf %in : f32
          %386 = arith.maximumf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %150 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%149 : tensor<4xf32>) outs(%42 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %cst : f32
          linalg.yield %385 : f32
        } -> tensor<4xf32>
        %151 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%148, %150 : tensor<4x256xf32>, tensor<4xf32>) outs(%101 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_72: f32, %out: i32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.cmpf une, %386, %386 : f32
          %388 = arith.select %387, %cst_8, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_2 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = arith.cmpf oeq, %390, %cst_4 : f32
          %392 = arith.select %391, %cst_5, %390 : f32
          %393 = math.roundeven %392 : f32
          %394 = arith.cmpf ult, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_6, %393 : f32
          %396 = arith.cmpf ugt, %395, %cst_7 : f32
          %397 = arith.select %396, %cst_7, %395 : f32
          %398 = arith.fptosi %397 : f32 to i8
          %399 = arith.extsi %398 : i8 to i32
          linalg.yield %399 : i32
        } -> tensor<4x256xi32>
        %152 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 6, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %153 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%152 : tensor<256xf32>) outs(%95 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<f32>
        %154 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%152, %153, %35 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%92 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<256xf32>
        %expanded_32 = tensor.expand_shape %154 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %155 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [6], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %156:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%154, %155 : tensor<256xf32>, tensor<i64>) outs(%92, %92, %98 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_72: i64, %out: f32, %out_73: f32, %out_74: i8):
          %385 = linalg.index 0 : index
          %386 = arith.index_cast %in_72 : i64 to index
          %extracted = tensor.extract %36[%386, %385] : tensor<512x256xf32>
          %extracted_75 = tensor.extract %37[%386, %385] : tensor<512x256xf32>
          %387 = arith.remsi %385, %c2 : index
          %388 = arith.divsi %385, %c2 : index
          %389 = arith.remsi %388, %c128 : index
          %390 = arith.subi %c1, %387 : index
          %extracted_76 = tensor.extract %expanded_32[%c0, %c0, %c0, %389, %390, %c0] : tensor<1x1x1x128x2x1xf32>
          %391 = arith.negf %extracted_76 : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted_76 : f32
          %394 = arith.mulf %393, %extracted : f32
          %395 = arith.mulf %in, %extracted_75 : f32
          %396 = arith.addf %395, %394 : f32
          %397 = arith.mulf %396, %cst_1 : f32
          %398 = arith.cmpf une, %397, %397 : f32
          %399 = arith.select %398, %cst_8, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_2 : f32
          %401 = arith.select %400, %cst_3, %399 : f32
          %402 = arith.cmpf oeq, %401, %cst_4 : f32
          %403 = arith.select %402, %cst_5, %401 : f32
          %404 = math.roundeven %403 : f32
          %405 = arith.cmpf ult, %404, %cst_6 : f32
          %406 = arith.select %405, %cst_6, %404 : f32
          %407 = arith.cmpf ugt, %406, %cst_7 : f32
          %408 = arith.select %407, %cst_7, %406 : f32
          %409 = arith.fptosi %408 : f32 to i8
          linalg.yield %extracted, %extracted_75, %409 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %157 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%64, %156#1, %156#0 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = linalg.index 0 : index
          %386 = arith.remsi %385, %c4 : index
          %387 = linalg.index 1 : index
          %388 = arith.remsi %387, %c2 : index
          %389 = arith.divsi %387, %c2 : index
          %390 = arith.subi %c1, %388 : index
          %extracted = tensor.extract %expanded_16[%c0, %386, %c0, %389, %390, %c0] : tensor<1x4x1x128x2x1xf32>
          %391 = arith.negf %extracted : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted : f32
          %394 = arith.mulf %393, %in_73 : f32
          %395 = arith.mulf %in, %in_72 : f32
          %396 = arith.addf %395, %394 : f32
          linalg.yield %396 : f32
        } -> tensor<4x256xf32>
        %158 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%157 : tensor<4x256xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = math.absf %in : f32
          %386 = arith.maximumf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %159 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%158 : tensor<4xf32>) outs(%42 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %cst : f32
          linalg.yield %385 : f32
        } -> tensor<4xf32>
        %160 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%157, %159 : tensor<4x256xf32>, tensor<4xf32>) outs(%101 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_72: f32, %out: i32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.cmpf une, %386, %386 : f32
          %388 = arith.select %387, %cst_8, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_2 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = arith.cmpf oeq, %390, %cst_4 : f32
          %392 = arith.select %391, %cst_5, %390 : f32
          %393 = math.roundeven %392 : f32
          %394 = arith.cmpf ult, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_6, %393 : f32
          %396 = arith.cmpf ugt, %395, %cst_7 : f32
          %397 = arith.select %396, %cst_7, %395 : f32
          %398 = arith.fptosi %397 : f32 to i8
          %399 = arith.extsi %398 : i8 to i32
          linalg.yield %399 : i32
        } -> tensor<4x256xi32>
        %161 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 7, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %162 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%161 : tensor<256xf32>) outs(%95 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<f32>
        %163 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%161, %162, %35 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%92 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<256xf32>
        %expanded_33 = tensor.expand_shape %163 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %164 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [7], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %165:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%163, %164 : tensor<256xf32>, tensor<i64>) outs(%92, %92, %98 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_72: i64, %out: f32, %out_73: f32, %out_74: i8):
          %385 = linalg.index 0 : index
          %386 = arith.index_cast %in_72 : i64 to index
          %extracted = tensor.extract %36[%386, %385] : tensor<512x256xf32>
          %extracted_75 = tensor.extract %37[%386, %385] : tensor<512x256xf32>
          %387 = arith.remsi %385, %c2 : index
          %388 = arith.divsi %385, %c2 : index
          %389 = arith.remsi %388, %c128 : index
          %390 = arith.subi %c1, %387 : index
          %extracted_76 = tensor.extract %expanded_33[%c0, %c0, %c0, %389, %390, %c0] : tensor<1x1x1x128x2x1xf32>
          %391 = arith.negf %extracted_76 : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted_76 : f32
          %394 = arith.mulf %393, %extracted : f32
          %395 = arith.mulf %in, %extracted_75 : f32
          %396 = arith.addf %395, %394 : f32
          %397 = arith.mulf %396, %cst_1 : f32
          %398 = arith.cmpf une, %397, %397 : f32
          %399 = arith.select %398, %cst_8, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_2 : f32
          %401 = arith.select %400, %cst_3, %399 : f32
          %402 = arith.cmpf oeq, %401, %cst_4 : f32
          %403 = arith.select %402, %cst_5, %401 : f32
          %404 = math.roundeven %403 : f32
          %405 = arith.cmpf ult, %404, %cst_6 : f32
          %406 = arith.select %405, %cst_6, %404 : f32
          %407 = arith.cmpf ugt, %406, %cst_7 : f32
          %408 = arith.select %407, %cst_7, %406 : f32
          %409 = arith.fptosi %408 : f32 to i8
          linalg.yield %extracted, %extracted_75, %409 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %166 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%67, %165#1, %165#0 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = linalg.index 0 : index
          %386 = arith.remsi %385, %c4 : index
          %387 = linalg.index 1 : index
          %388 = arith.remsi %387, %c2 : index
          %389 = arith.divsi %387, %c2 : index
          %390 = arith.subi %c1, %388 : index
          %extracted = tensor.extract %expanded_17[%c0, %386, %c0, %389, %390, %c0] : tensor<1x4x1x128x2x1xf32>
          %391 = arith.negf %extracted : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted : f32
          %394 = arith.mulf %393, %in_73 : f32
          %395 = arith.mulf %in, %in_72 : f32
          %396 = arith.addf %395, %394 : f32
          linalg.yield %396 : f32
        } -> tensor<4x256xf32>
        %167 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%166 : tensor<4x256xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = math.absf %in : f32
          %386 = arith.maximumf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %168 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%167 : tensor<4xf32>) outs(%42 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %cst : f32
          linalg.yield %385 : f32
        } -> tensor<4xf32>
        %169 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%166, %168 : tensor<4x256xf32>, tensor<4xf32>) outs(%101 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_72: f32, %out: i32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.cmpf une, %386, %386 : f32
          %388 = arith.select %387, %cst_8, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_2 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = arith.cmpf oeq, %390, %cst_4 : f32
          %392 = arith.select %391, %cst_5, %390 : f32
          %393 = math.roundeven %392 : f32
          %394 = arith.cmpf ult, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_6, %393 : f32
          %396 = arith.cmpf ugt, %395, %cst_7 : f32
          %397 = arith.select %396, %cst_7, %395 : f32
          %398 = arith.fptosi %397 : f32 to i8
          %399 = arith.extsi %398 : i8 to i32
          linalg.yield %399 : i32
        } -> tensor<4x256xi32>
        %170 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 8, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %171 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%170 : tensor<256xf32>) outs(%95 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<f32>
        %172 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%170, %171, %35 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%92 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<256xf32>
        %expanded_34 = tensor.expand_shape %172 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %173 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [8], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %174:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%172, %173 : tensor<256xf32>, tensor<i64>) outs(%92, %92, %98 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_72: i64, %out: f32, %out_73: f32, %out_74: i8):
          %385 = linalg.index 0 : index
          %386 = arith.index_cast %in_72 : i64 to index
          %extracted = tensor.extract %36[%386, %385] : tensor<512x256xf32>
          %extracted_75 = tensor.extract %37[%386, %385] : tensor<512x256xf32>
          %387 = arith.remsi %385, %c2 : index
          %388 = arith.divsi %385, %c2 : index
          %389 = arith.remsi %388, %c128 : index
          %390 = arith.subi %c1, %387 : index
          %extracted_76 = tensor.extract %expanded_34[%c0, %c0, %c0, %389, %390, %c0] : tensor<1x1x1x128x2x1xf32>
          %391 = arith.negf %extracted_76 : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted_76 : f32
          %394 = arith.mulf %393, %extracted : f32
          %395 = arith.mulf %in, %extracted_75 : f32
          %396 = arith.addf %395, %394 : f32
          %397 = arith.mulf %396, %cst_1 : f32
          %398 = arith.cmpf une, %397, %397 : f32
          %399 = arith.select %398, %cst_8, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_2 : f32
          %401 = arith.select %400, %cst_3, %399 : f32
          %402 = arith.cmpf oeq, %401, %cst_4 : f32
          %403 = arith.select %402, %cst_5, %401 : f32
          %404 = math.roundeven %403 : f32
          %405 = arith.cmpf ult, %404, %cst_6 : f32
          %406 = arith.select %405, %cst_6, %404 : f32
          %407 = arith.cmpf ugt, %406, %cst_7 : f32
          %408 = arith.select %407, %cst_7, %406 : f32
          %409 = arith.fptosi %408 : f32 to i8
          linalg.yield %extracted, %extracted_75, %409 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %175 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%70, %174#1, %174#0 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = linalg.index 0 : index
          %386 = arith.remsi %385, %c4 : index
          %387 = linalg.index 1 : index
          %388 = arith.remsi %387, %c2 : index
          %389 = arith.divsi %387, %c2 : index
          %390 = arith.subi %c1, %388 : index
          %extracted = tensor.extract %expanded_18[%c0, %386, %c0, %389, %390, %c0] : tensor<1x4x1x128x2x1xf32>
          %391 = arith.negf %extracted : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted : f32
          %394 = arith.mulf %393, %in_73 : f32
          %395 = arith.mulf %in, %in_72 : f32
          %396 = arith.addf %395, %394 : f32
          linalg.yield %396 : f32
        } -> tensor<4x256xf32>
        %176 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%175 : tensor<4x256xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = math.absf %in : f32
          %386 = arith.maximumf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %177 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%176 : tensor<4xf32>) outs(%42 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %cst : f32
          linalg.yield %385 : f32
        } -> tensor<4xf32>
        %178 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%175, %177 : tensor<4x256xf32>, tensor<4xf32>) outs(%101 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_72: f32, %out: i32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.cmpf une, %386, %386 : f32
          %388 = arith.select %387, %cst_8, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_2 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = arith.cmpf oeq, %390, %cst_4 : f32
          %392 = arith.select %391, %cst_5, %390 : f32
          %393 = math.roundeven %392 : f32
          %394 = arith.cmpf ult, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_6, %393 : f32
          %396 = arith.cmpf ugt, %395, %cst_7 : f32
          %397 = arith.select %396, %cst_7, %395 : f32
          %398 = arith.fptosi %397 : f32 to i8
          %399 = arith.extsi %398 : i8 to i32
          linalg.yield %399 : i32
        } -> tensor<4x256xi32>
        %179 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 9, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %180 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%179 : tensor<256xf32>) outs(%95 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<f32>
        %181 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%179, %180, %35 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%92 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<256xf32>
        %expanded_35 = tensor.expand_shape %181 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %182 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [9], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %183:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%181, %182 : tensor<256xf32>, tensor<i64>) outs(%92, %92, %98 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_72: i64, %out: f32, %out_73: f32, %out_74: i8):
          %385 = linalg.index 0 : index
          %386 = arith.index_cast %in_72 : i64 to index
          %extracted = tensor.extract %36[%386, %385] : tensor<512x256xf32>
          %extracted_75 = tensor.extract %37[%386, %385] : tensor<512x256xf32>
          %387 = arith.remsi %385, %c2 : index
          %388 = arith.divsi %385, %c2 : index
          %389 = arith.remsi %388, %c128 : index
          %390 = arith.subi %c1, %387 : index
          %extracted_76 = tensor.extract %expanded_35[%c0, %c0, %c0, %389, %390, %c0] : tensor<1x1x1x128x2x1xf32>
          %391 = arith.negf %extracted_76 : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted_76 : f32
          %394 = arith.mulf %393, %extracted : f32
          %395 = arith.mulf %in, %extracted_75 : f32
          %396 = arith.addf %395, %394 : f32
          %397 = arith.mulf %396, %cst_1 : f32
          %398 = arith.cmpf une, %397, %397 : f32
          %399 = arith.select %398, %cst_8, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_2 : f32
          %401 = arith.select %400, %cst_3, %399 : f32
          %402 = arith.cmpf oeq, %401, %cst_4 : f32
          %403 = arith.select %402, %cst_5, %401 : f32
          %404 = math.roundeven %403 : f32
          %405 = arith.cmpf ult, %404, %cst_6 : f32
          %406 = arith.select %405, %cst_6, %404 : f32
          %407 = arith.cmpf ugt, %406, %cst_7 : f32
          %408 = arith.select %407, %cst_7, %406 : f32
          %409 = arith.fptosi %408 : f32 to i8
          linalg.yield %extracted, %extracted_75, %409 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %184 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%73, %183#1, %183#0 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = linalg.index 0 : index
          %386 = arith.remsi %385, %c4 : index
          %387 = linalg.index 1 : index
          %388 = arith.remsi %387, %c2 : index
          %389 = arith.divsi %387, %c2 : index
          %390 = arith.subi %c1, %388 : index
          %extracted = tensor.extract %expanded_19[%c0, %386, %c0, %389, %390, %c0] : tensor<1x4x1x128x2x1xf32>
          %391 = arith.negf %extracted : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted : f32
          %394 = arith.mulf %393, %in_73 : f32
          %395 = arith.mulf %in, %in_72 : f32
          %396 = arith.addf %395, %394 : f32
          linalg.yield %396 : f32
        } -> tensor<4x256xf32>
        %185 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%184 : tensor<4x256xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = math.absf %in : f32
          %386 = arith.maximumf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %186 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%185 : tensor<4xf32>) outs(%42 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %cst : f32
          linalg.yield %385 : f32
        } -> tensor<4xf32>
        %187 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%184, %186 : tensor<4x256xf32>, tensor<4xf32>) outs(%101 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_72: f32, %out: i32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.cmpf une, %386, %386 : f32
          %388 = arith.select %387, %cst_8, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_2 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = arith.cmpf oeq, %390, %cst_4 : f32
          %392 = arith.select %391, %cst_5, %390 : f32
          %393 = math.roundeven %392 : f32
          %394 = arith.cmpf ult, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_6, %393 : f32
          %396 = arith.cmpf ugt, %395, %cst_7 : f32
          %397 = arith.select %396, %cst_7, %395 : f32
          %398 = arith.fptosi %397 : f32 to i8
          %399 = arith.extsi %398 : i8 to i32
          linalg.yield %399 : i32
        } -> tensor<4x256xi32>
        %188 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 10, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %189 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%188 : tensor<256xf32>) outs(%95 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<f32>
        %190 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%188, %189, %35 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%92 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<256xf32>
        %expanded_36 = tensor.expand_shape %190 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %191 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [10], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %192:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%190, %191 : tensor<256xf32>, tensor<i64>) outs(%92, %92, %98 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_72: i64, %out: f32, %out_73: f32, %out_74: i8):
          %385 = linalg.index 0 : index
          %386 = arith.index_cast %in_72 : i64 to index
          %extracted = tensor.extract %36[%386, %385] : tensor<512x256xf32>
          %extracted_75 = tensor.extract %37[%386, %385] : tensor<512x256xf32>
          %387 = arith.remsi %385, %c2 : index
          %388 = arith.divsi %385, %c2 : index
          %389 = arith.remsi %388, %c128 : index
          %390 = arith.subi %c1, %387 : index
          %extracted_76 = tensor.extract %expanded_36[%c0, %c0, %c0, %389, %390, %c0] : tensor<1x1x1x128x2x1xf32>
          %391 = arith.negf %extracted_76 : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted_76 : f32
          %394 = arith.mulf %393, %extracted : f32
          %395 = arith.mulf %in, %extracted_75 : f32
          %396 = arith.addf %395, %394 : f32
          %397 = arith.mulf %396, %cst_1 : f32
          %398 = arith.cmpf une, %397, %397 : f32
          %399 = arith.select %398, %cst_8, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_2 : f32
          %401 = arith.select %400, %cst_3, %399 : f32
          %402 = arith.cmpf oeq, %401, %cst_4 : f32
          %403 = arith.select %402, %cst_5, %401 : f32
          %404 = math.roundeven %403 : f32
          %405 = arith.cmpf ult, %404, %cst_6 : f32
          %406 = arith.select %405, %cst_6, %404 : f32
          %407 = arith.cmpf ugt, %406, %cst_7 : f32
          %408 = arith.select %407, %cst_7, %406 : f32
          %409 = arith.fptosi %408 : f32 to i8
          linalg.yield %extracted, %extracted_75, %409 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %193 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%76, %192#1, %192#0 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = linalg.index 0 : index
          %386 = arith.remsi %385, %c4 : index
          %387 = linalg.index 1 : index
          %388 = arith.remsi %387, %c2 : index
          %389 = arith.divsi %387, %c2 : index
          %390 = arith.subi %c1, %388 : index
          %extracted = tensor.extract %expanded_20[%c0, %386, %c0, %389, %390, %c0] : tensor<1x4x1x128x2x1xf32>
          %391 = arith.negf %extracted : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted : f32
          %394 = arith.mulf %393, %in_73 : f32
          %395 = arith.mulf %in, %in_72 : f32
          %396 = arith.addf %395, %394 : f32
          linalg.yield %396 : f32
        } -> tensor<4x256xf32>
        %194 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%193 : tensor<4x256xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = math.absf %in : f32
          %386 = arith.maximumf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %195 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%194 : tensor<4xf32>) outs(%42 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %cst : f32
          linalg.yield %385 : f32
        } -> tensor<4xf32>
        %196 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%193, %195 : tensor<4x256xf32>, tensor<4xf32>) outs(%101 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_72: f32, %out: i32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.cmpf une, %386, %386 : f32
          %388 = arith.select %387, %cst_8, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_2 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = arith.cmpf oeq, %390, %cst_4 : f32
          %392 = arith.select %391, %cst_5, %390 : f32
          %393 = math.roundeven %392 : f32
          %394 = arith.cmpf ult, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_6, %393 : f32
          %396 = arith.cmpf ugt, %395, %cst_7 : f32
          %397 = arith.select %396, %cst_7, %395 : f32
          %398 = arith.fptosi %397 : f32 to i8
          %399 = arith.extsi %398 : i8 to i32
          linalg.yield %399 : i32
        } -> tensor<4x256xi32>
        %197 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 11, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %198 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%197 : tensor<256xf32>) outs(%95 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<f32>
        %199 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%197, %198, %35 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%92 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<256xf32>
        %expanded_37 = tensor.expand_shape %199 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %200 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [11], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %201:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%199, %200 : tensor<256xf32>, tensor<i64>) outs(%92, %92, %98 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_72: i64, %out: f32, %out_73: f32, %out_74: i8):
          %385 = linalg.index 0 : index
          %386 = arith.index_cast %in_72 : i64 to index
          %extracted = tensor.extract %36[%386, %385] : tensor<512x256xf32>
          %extracted_75 = tensor.extract %37[%386, %385] : tensor<512x256xf32>
          %387 = arith.remsi %385, %c2 : index
          %388 = arith.divsi %385, %c2 : index
          %389 = arith.remsi %388, %c128 : index
          %390 = arith.subi %c1, %387 : index
          %extracted_76 = tensor.extract %expanded_37[%c0, %c0, %c0, %389, %390, %c0] : tensor<1x1x1x128x2x1xf32>
          %391 = arith.negf %extracted_76 : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted_76 : f32
          %394 = arith.mulf %393, %extracted : f32
          %395 = arith.mulf %in, %extracted_75 : f32
          %396 = arith.addf %395, %394 : f32
          %397 = arith.mulf %396, %cst_1 : f32
          %398 = arith.cmpf une, %397, %397 : f32
          %399 = arith.select %398, %cst_8, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_2 : f32
          %401 = arith.select %400, %cst_3, %399 : f32
          %402 = arith.cmpf oeq, %401, %cst_4 : f32
          %403 = arith.select %402, %cst_5, %401 : f32
          %404 = math.roundeven %403 : f32
          %405 = arith.cmpf ult, %404, %cst_6 : f32
          %406 = arith.select %405, %cst_6, %404 : f32
          %407 = arith.cmpf ugt, %406, %cst_7 : f32
          %408 = arith.select %407, %cst_7, %406 : f32
          %409 = arith.fptosi %408 : f32 to i8
          linalg.yield %extracted, %extracted_75, %409 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %202 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%79, %201#1, %201#0 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = linalg.index 0 : index
          %386 = arith.remsi %385, %c4 : index
          %387 = linalg.index 1 : index
          %388 = arith.remsi %387, %c2 : index
          %389 = arith.divsi %387, %c2 : index
          %390 = arith.subi %c1, %388 : index
          %extracted = tensor.extract %expanded_21[%c0, %386, %c0, %389, %390, %c0] : tensor<1x4x1x128x2x1xf32>
          %391 = arith.negf %extracted : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted : f32
          %394 = arith.mulf %393, %in_73 : f32
          %395 = arith.mulf %in, %in_72 : f32
          %396 = arith.addf %395, %394 : f32
          linalg.yield %396 : f32
        } -> tensor<4x256xf32>
        %203 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%202 : tensor<4x256xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = math.absf %in : f32
          %386 = arith.maximumf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %204 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%203 : tensor<4xf32>) outs(%42 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %cst : f32
          linalg.yield %385 : f32
        } -> tensor<4xf32>
        %205 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%202, %204 : tensor<4x256xf32>, tensor<4xf32>) outs(%101 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_72: f32, %out: i32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.cmpf une, %386, %386 : f32
          %388 = arith.select %387, %cst_8, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_2 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = arith.cmpf oeq, %390, %cst_4 : f32
          %392 = arith.select %391, %cst_5, %390 : f32
          %393 = math.roundeven %392 : f32
          %394 = arith.cmpf ult, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_6, %393 : f32
          %396 = arith.cmpf ugt, %395, %cst_7 : f32
          %397 = arith.select %396, %cst_7, %395 : f32
          %398 = arith.fptosi %397 : f32 to i8
          %399 = arith.extsi %398 : i8 to i32
          linalg.yield %399 : i32
        } -> tensor<4x256xi32>
        %206 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 12, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %207 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%206 : tensor<256xf32>) outs(%95 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<f32>
        %208 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%206, %207, %35 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%92 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<256xf32>
        %expanded_38 = tensor.expand_shape %208 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %209 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [12], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %210:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%208, %209 : tensor<256xf32>, tensor<i64>) outs(%92, %92, %98 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_72: i64, %out: f32, %out_73: f32, %out_74: i8):
          %385 = linalg.index 0 : index
          %386 = arith.index_cast %in_72 : i64 to index
          %extracted = tensor.extract %36[%386, %385] : tensor<512x256xf32>
          %extracted_75 = tensor.extract %37[%386, %385] : tensor<512x256xf32>
          %387 = arith.remsi %385, %c2 : index
          %388 = arith.divsi %385, %c2 : index
          %389 = arith.remsi %388, %c128 : index
          %390 = arith.subi %c1, %387 : index
          %extracted_76 = tensor.extract %expanded_38[%c0, %c0, %c0, %389, %390, %c0] : tensor<1x1x1x128x2x1xf32>
          %391 = arith.negf %extracted_76 : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted_76 : f32
          %394 = arith.mulf %393, %extracted : f32
          %395 = arith.mulf %in, %extracted_75 : f32
          %396 = arith.addf %395, %394 : f32
          %397 = arith.mulf %396, %cst_1 : f32
          %398 = arith.cmpf une, %397, %397 : f32
          %399 = arith.select %398, %cst_8, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_2 : f32
          %401 = arith.select %400, %cst_3, %399 : f32
          %402 = arith.cmpf oeq, %401, %cst_4 : f32
          %403 = arith.select %402, %cst_5, %401 : f32
          %404 = math.roundeven %403 : f32
          %405 = arith.cmpf ult, %404, %cst_6 : f32
          %406 = arith.select %405, %cst_6, %404 : f32
          %407 = arith.cmpf ugt, %406, %cst_7 : f32
          %408 = arith.select %407, %cst_7, %406 : f32
          %409 = arith.fptosi %408 : f32 to i8
          linalg.yield %extracted, %extracted_75, %409 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %211 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%82, %210#1, %210#0 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = linalg.index 0 : index
          %386 = arith.remsi %385, %c4 : index
          %387 = linalg.index 1 : index
          %388 = arith.remsi %387, %c2 : index
          %389 = arith.divsi %387, %c2 : index
          %390 = arith.subi %c1, %388 : index
          %extracted = tensor.extract %expanded_22[%c0, %386, %c0, %389, %390, %c0] : tensor<1x4x1x128x2x1xf32>
          %391 = arith.negf %extracted : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted : f32
          %394 = arith.mulf %393, %in_73 : f32
          %395 = arith.mulf %in, %in_72 : f32
          %396 = arith.addf %395, %394 : f32
          linalg.yield %396 : f32
        } -> tensor<4x256xf32>
        %212 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%211 : tensor<4x256xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = math.absf %in : f32
          %386 = arith.maximumf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %213 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%212 : tensor<4xf32>) outs(%42 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %cst : f32
          linalg.yield %385 : f32
        } -> tensor<4xf32>
        %214 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%211, %213 : tensor<4x256xf32>, tensor<4xf32>) outs(%101 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_72: f32, %out: i32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.cmpf une, %386, %386 : f32
          %388 = arith.select %387, %cst_8, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_2 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = arith.cmpf oeq, %390, %cst_4 : f32
          %392 = arith.select %391, %cst_5, %390 : f32
          %393 = math.roundeven %392 : f32
          %394 = arith.cmpf ult, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_6, %393 : f32
          %396 = arith.cmpf ugt, %395, %cst_7 : f32
          %397 = arith.select %396, %cst_7, %395 : f32
          %398 = arith.fptosi %397 : f32 to i8
          %399 = arith.extsi %398 : i8 to i32
          linalg.yield %399 : i32
        } -> tensor<4x256xi32>
        %215 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 13, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %216 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%215 : tensor<256xf32>) outs(%95 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<f32>
        %217 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%215, %216, %35 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%92 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<256xf32>
        %expanded_39 = tensor.expand_shape %217 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %218 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [13], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %219:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%217, %218 : tensor<256xf32>, tensor<i64>) outs(%92, %92, %98 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_72: i64, %out: f32, %out_73: f32, %out_74: i8):
          %385 = linalg.index 0 : index
          %386 = arith.index_cast %in_72 : i64 to index
          %extracted = tensor.extract %36[%386, %385] : tensor<512x256xf32>
          %extracted_75 = tensor.extract %37[%386, %385] : tensor<512x256xf32>
          %387 = arith.remsi %385, %c2 : index
          %388 = arith.divsi %385, %c2 : index
          %389 = arith.remsi %388, %c128 : index
          %390 = arith.subi %c1, %387 : index
          %extracted_76 = tensor.extract %expanded_39[%c0, %c0, %c0, %389, %390, %c0] : tensor<1x1x1x128x2x1xf32>
          %391 = arith.negf %extracted_76 : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted_76 : f32
          %394 = arith.mulf %393, %extracted : f32
          %395 = arith.mulf %in, %extracted_75 : f32
          %396 = arith.addf %395, %394 : f32
          %397 = arith.mulf %396, %cst_1 : f32
          %398 = arith.cmpf une, %397, %397 : f32
          %399 = arith.select %398, %cst_8, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_2 : f32
          %401 = arith.select %400, %cst_3, %399 : f32
          %402 = arith.cmpf oeq, %401, %cst_4 : f32
          %403 = arith.select %402, %cst_5, %401 : f32
          %404 = math.roundeven %403 : f32
          %405 = arith.cmpf ult, %404, %cst_6 : f32
          %406 = arith.select %405, %cst_6, %404 : f32
          %407 = arith.cmpf ugt, %406, %cst_7 : f32
          %408 = arith.select %407, %cst_7, %406 : f32
          %409 = arith.fptosi %408 : f32 to i8
          linalg.yield %extracted, %extracted_75, %409 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %220 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%85, %219#1, %219#0 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = linalg.index 0 : index
          %386 = arith.remsi %385, %c4 : index
          %387 = linalg.index 1 : index
          %388 = arith.remsi %387, %c2 : index
          %389 = arith.divsi %387, %c2 : index
          %390 = arith.subi %c1, %388 : index
          %extracted = tensor.extract %expanded_23[%c0, %386, %c0, %389, %390, %c0] : tensor<1x4x1x128x2x1xf32>
          %391 = arith.negf %extracted : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted : f32
          %394 = arith.mulf %393, %in_73 : f32
          %395 = arith.mulf %in, %in_72 : f32
          %396 = arith.addf %395, %394 : f32
          linalg.yield %396 : f32
        } -> tensor<4x256xf32>
        %221 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%220 : tensor<4x256xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = math.absf %in : f32
          %386 = arith.maximumf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %222 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%221 : tensor<4xf32>) outs(%42 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %cst : f32
          linalg.yield %385 : f32
        } -> tensor<4xf32>
        %223 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%220, %222 : tensor<4x256xf32>, tensor<4xf32>) outs(%101 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_72: f32, %out: i32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.cmpf une, %386, %386 : f32
          %388 = arith.select %387, %cst_8, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_2 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = arith.cmpf oeq, %390, %cst_4 : f32
          %392 = arith.select %391, %cst_5, %390 : f32
          %393 = math.roundeven %392 : f32
          %394 = arith.cmpf ult, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_6, %393 : f32
          %396 = arith.cmpf ugt, %395, %cst_7 : f32
          %397 = arith.select %396, %cst_7, %395 : f32
          %398 = arith.fptosi %397 : f32 to i8
          %399 = arith.extsi %398 : i8 to i32
          linalg.yield %399 : i32
        } -> tensor<4x256xi32>
        %224 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 14, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %225 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%224 : tensor<256xf32>) outs(%95 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<f32>
        %226 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%224, %225, %35 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%92 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<256xf32>
        %expanded_40 = tensor.expand_shape %226 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %227 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [14], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %228:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%226, %227 : tensor<256xf32>, tensor<i64>) outs(%92, %92, %98 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_72: i64, %out: f32, %out_73: f32, %out_74: i8):
          %385 = linalg.index 0 : index
          %386 = arith.index_cast %in_72 : i64 to index
          %extracted = tensor.extract %36[%386, %385] : tensor<512x256xf32>
          %extracted_75 = tensor.extract %37[%386, %385] : tensor<512x256xf32>
          %387 = arith.remsi %385, %c2 : index
          %388 = arith.divsi %385, %c2 : index
          %389 = arith.remsi %388, %c128 : index
          %390 = arith.subi %c1, %387 : index
          %extracted_76 = tensor.extract %expanded_40[%c0, %c0, %c0, %389, %390, %c0] : tensor<1x1x1x128x2x1xf32>
          %391 = arith.negf %extracted_76 : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted_76 : f32
          %394 = arith.mulf %393, %extracted : f32
          %395 = arith.mulf %in, %extracted_75 : f32
          %396 = arith.addf %395, %394 : f32
          %397 = arith.mulf %396, %cst_1 : f32
          %398 = arith.cmpf une, %397, %397 : f32
          %399 = arith.select %398, %cst_8, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_2 : f32
          %401 = arith.select %400, %cst_3, %399 : f32
          %402 = arith.cmpf oeq, %401, %cst_4 : f32
          %403 = arith.select %402, %cst_5, %401 : f32
          %404 = math.roundeven %403 : f32
          %405 = arith.cmpf ult, %404, %cst_6 : f32
          %406 = arith.select %405, %cst_6, %404 : f32
          %407 = arith.cmpf ugt, %406, %cst_7 : f32
          %408 = arith.select %407, %cst_7, %406 : f32
          %409 = arith.fptosi %408 : f32 to i8
          linalg.yield %extracted, %extracted_75, %409 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %229 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%88, %228#1, %228#0 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = linalg.index 0 : index
          %386 = arith.remsi %385, %c4 : index
          %387 = linalg.index 1 : index
          %388 = arith.remsi %387, %c2 : index
          %389 = arith.divsi %387, %c2 : index
          %390 = arith.subi %c1, %388 : index
          %extracted = tensor.extract %expanded_24[%c0, %386, %c0, %389, %390, %c0] : tensor<1x4x1x128x2x1xf32>
          %391 = arith.negf %extracted : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted : f32
          %394 = arith.mulf %393, %in_73 : f32
          %395 = arith.mulf %in, %in_72 : f32
          %396 = arith.addf %395, %394 : f32
          linalg.yield %396 : f32
        } -> tensor<4x256xf32>
        %230 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%229 : tensor<4x256xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = math.absf %in : f32
          %386 = arith.maximumf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %231 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%230 : tensor<4xf32>) outs(%42 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %cst : f32
          linalg.yield %385 : f32
        } -> tensor<4xf32>
        %232 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%229, %231 : tensor<4x256xf32>, tensor<4xf32>) outs(%101 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_72: f32, %out: i32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.cmpf une, %386, %386 : f32
          %388 = arith.select %387, %cst_8, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_2 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = arith.cmpf oeq, %390, %cst_4 : f32
          %392 = arith.select %391, %cst_5, %390 : f32
          %393 = math.roundeven %392 : f32
          %394 = arith.cmpf ult, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_6, %393 : f32
          %396 = arith.cmpf ugt, %395, %cst_7 : f32
          %397 = arith.select %396, %cst_7, %395 : f32
          %398 = arith.fptosi %397 : f32 to i8
          %399 = arith.extsi %398 : i8 to i32
          linalg.yield %399 : i32
        } -> tensor<4x256xi32>
        %233 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 15, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %234 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%233 : tensor<256xf32>) outs(%95 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %in : f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<f32>
        %235 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%233, %234, %35 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%92 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = arith.mulf %in_72, %cst_9 : f32
          %386 = arith.addf %385, %cst_10 : f32
          %387 = math.rsqrt %386 : f32
          %388 = arith.mulf %in, %387 : f32
          %389 = arith.mulf %388, %in_73 : f32
          linalg.yield %389 : f32
        } -> tensor<256xf32>
        %expanded_41 = tensor.expand_shape %235 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %236 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [15], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %237:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%235, %236 : tensor<256xf32>, tensor<i64>) outs(%92, %92, %98 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_72: i64, %out: f32, %out_73: f32, %out_74: i8):
          %385 = linalg.index 0 : index
          %386 = arith.index_cast %in_72 : i64 to index
          %extracted = tensor.extract %36[%386, %385] : tensor<512x256xf32>
          %extracted_75 = tensor.extract %37[%386, %385] : tensor<512x256xf32>
          %387 = arith.remsi %385, %c2 : index
          %388 = arith.divsi %385, %c2 : index
          %389 = arith.remsi %388, %c128 : index
          %390 = arith.subi %c1, %387 : index
          %extracted_76 = tensor.extract %expanded_41[%c0, %c0, %c0, %389, %390, %c0] : tensor<1x1x1x128x2x1xf32>
          %391 = arith.negf %extracted_76 : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted_76 : f32
          %394 = arith.mulf %393, %extracted : f32
          %395 = arith.mulf %in, %extracted_75 : f32
          %396 = arith.addf %395, %394 : f32
          %397 = arith.mulf %396, %cst_1 : f32
          %398 = arith.cmpf une, %397, %397 : f32
          %399 = arith.select %398, %cst_8, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_2 : f32
          %401 = arith.select %400, %cst_3, %399 : f32
          %402 = arith.cmpf oeq, %401, %cst_4 : f32
          %403 = arith.select %402, %cst_5, %401 : f32
          %404 = math.roundeven %403 : f32
          %405 = arith.cmpf ult, %404, %cst_6 : f32
          %406 = arith.select %405, %cst_6, %404 : f32
          %407 = arith.cmpf ugt, %406, %cst_7 : f32
          %408 = arith.select %407, %cst_7, %406 : f32
          %409 = arith.fptosi %408 : f32 to i8
          linalg.yield %extracted, %extracted_75, %409 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %238 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%91, %237#1, %237#0 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>) outs(%41 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_72: f32, %in_73: f32, %out: f32):
          %385 = linalg.index 0 : index
          %386 = arith.remsi %385, %c4 : index
          %387 = linalg.index 1 : index
          %388 = arith.remsi %387, %c2 : index
          %389 = arith.divsi %387, %c2 : index
          %390 = arith.subi %c1, %388 : index
          %extracted = tensor.extract %expanded_25[%c0, %386, %c0, %389, %390, %c0] : tensor<1x4x1x128x2x1xf32>
          %391 = arith.negf %extracted : f32
          %392 = arith.cmpi eq, %390, %c1 : index
          %393 = arith.select %392, %391, %extracted : f32
          %394 = arith.mulf %393, %in_73 : f32
          %395 = arith.mulf %in, %in_72 : f32
          %396 = arith.addf %395, %394 : f32
          linalg.yield %396 : f32
        } -> tensor<4x256xf32>
        %239 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%238 : tensor<4x256xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = math.absf %in : f32
          %386 = arith.maximumf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %240 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%239 : tensor<4xf32>) outs(%42 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %385 = arith.mulf %in, %cst : f32
          linalg.yield %385 : f32
        } -> tensor<4xf32>
        %241 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%238, %240 : tensor<4x256xf32>, tensor<4xf32>) outs(%101 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_72: f32, %out: i32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.cmpf une, %386, %386 : f32
          %388 = arith.select %387, %cst_8, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_2 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = arith.cmpf oeq, %390, %cst_4 : f32
          %392 = arith.select %391, %cst_5, %390 : f32
          %393 = math.roundeven %392 : f32
          %394 = arith.cmpf ult, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_6, %393 : f32
          %396 = arith.cmpf ugt, %395, %cst_7 : f32
          %397 = arith.select %396, %cst_7, %395 : f32
          %398 = arith.fptosi %397 : f32 to i8
          %399 = arith.extsi %398 : i8 to i32
          linalg.yield %399 : i32
        } -> tensor<4x256xi32>
        %242 = tensor.empty(%38) : tensor<4x?x16xf32>
        %243 = tensor.empty(%38) : tensor<4x?x16xi32>
        %244 = tensor.empty(%38) : tensor<?x256x16xi32>
        %245 = iree_tensor_ext.dispatch.tensor.load %28, offsets = [0, 1, 0, 0], sizes = [1, %38, 256, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x34x256x16xi8>> -> tensor<?x256x16xi8>
        %246 = linalg.fill ins(%c0_i32 : i32) outs(%243 : tensor<4x?x16xi32>) -> tensor<4x?x16xi32>
        %247 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%245 : tensor<?x256x16xi8>) outs(%244 : tensor<?x256x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %385 = arith.extsi %in : i8 to i32
          linalg.yield %385 : i32
        } -> tensor<?x256x16xi32>
        %248 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%106, %247 : tensor<4x256xi32>, tensor<?x256x16xi32>) outs(%246 : tensor<4x?x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x?x16xi32>
        %249 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%248, %105 : tensor<4x?x16xi32>, tensor<4xf32>) outs(%242 : tensor<4x?x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %in_72 : f32
          %387 = arith.mulf %386, %18 : f32
          linalg.yield %387 : f32
        } -> tensor<4x?x16xf32>
        %collapsed = tensor.collapse_shape %249 [[0], [1, 2]] : tensor<4x?x16xf32> into tensor<4x?xf32>
        %250 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%99, %collapsed : tensor<i64>, tensor<4x?xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_72: f32, %out: f32):
          %385 = linalg.index 1 : index
          %386 = arith.index_cast %385 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %in_72, %cst_4 : f32
          %389 = arith.maximumf %388, %out : f32
          linalg.yield %389 : f32
        } -> tensor<4xf32>
        %251 = tensor.empty(%39) : tensor<4x?xi8>
        %252 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%99, %collapsed, %250 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%251 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_72: f32, %in_73: f32, %out: i8):
          %385 = linalg.index 1 : index
          %386 = arith.remsi %385, %c16 : index
          %387 = arith.divsi %385, %c16 : index
          %388 = arith.subf %in_72, %in_73 : f32
          %389 = math.exp %388 : f32
          %390 = arith.muli %387, %c16 overflow<nsw> : index
          %391 = arith.addi %386, %390 : index
          %392 = arith.index_cast %391 : index to i64
          %393 = arith.cmpi sle, %392, %in : i64
          %394 = arith.select %393, %389, %cst_8 : f32
          %395 = arith.mulf %394, %cst_7 : f32
          %396 = arith.cmpf une, %395, %395 : f32
          %397 = arith.select %396, %cst_8, %395 : f32
          %398 = arith.cmpf oeq, %397, %cst_2 : f32
          %399 = arith.select %398, %cst_3, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_4 : f32
          %401 = arith.select %400, %cst_5, %399 : f32
          %402 = math.roundeven %401 : f32
          %403 = arith.cmpf ult, %402, %cst_6 : f32
          %404 = arith.select %403, %cst_6, %402 : f32
          %405 = arith.cmpf ugt, %404, %cst_7 : f32
          %406 = arith.select %405, %cst_7, %404 : f32
          %407 = arith.fptosi %406 : f32 to i8
          linalg.yield %407 : i8
        } -> tensor<4x?xi8>
        %253 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%252 : tensor<4x?xi8>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %385 = arith.sitofp %in : i8 to f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %254 = tensor.empty() : tensor<4x16x16xf32>
        %255 = tensor.empty() : tensor<4x16x16xi32>
        %256 = tensor.empty(%40) : tensor<16x?x16xi32>
        %257 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [0, 0, 0], sizes = [16, %40, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x528x16xi8>> -> tensor<16x?x16xi8>
        %258 = tensor.empty(%39) : tensor<4x?xi32>
        %259 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%257 : tensor<16x?x16xi8>) outs(%256 : tensor<16x?x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %385 = arith.extsi %in : i8 to i32
          linalg.yield %385 : i32
        } -> tensor<16x?x16xi32>
        %260 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%252 : tensor<4x?xi8>) outs(%258 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %385 = arith.extsi %in : i8 to i32
          linalg.yield %385 : i32
        } -> tensor<4x?xi32>
        %261 = linalg.fill ins(%c0_i32 : i32) outs(%255 : tensor<4x16x16xi32>) -> tensor<4x16x16xi32>
        %262 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%260, %259 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%261 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x16x16xi32>
        %263 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%262, %253 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%254 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %385, %cst_7 : f32
          %387 = arith.sitofp %in : i32 to f32
          %388 = arith.mulf %387, %386 : f32
          %389 = arith.mulf %388, %19 : f32
          linalg.yield %389 : f32
        } -> tensor<4x16x16xf32>
        %264 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%115, %247 : tensor<4x256xi32>, tensor<?x256x16xi32>) outs(%246 : tensor<4x?x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x?x16xi32>
        %265 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%264, %114 : tensor<4x?x16xi32>, tensor<4xf32>) outs(%242 : tensor<4x?x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %in_72 : f32
          %387 = arith.mulf %386, %18 : f32
          linalg.yield %387 : f32
        } -> tensor<4x?x16xf32>
        %collapsed_42 = tensor.collapse_shape %265 [[0], [1, 2]] : tensor<4x?x16xf32> into tensor<4x?xf32>
        %266 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%110, %collapsed_42 : tensor<i64>, tensor<4x?xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_72: f32, %out: f32):
          %385 = linalg.index 1 : index
          %386 = arith.index_cast %385 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %in_72, %cst_4 : f32
          %389 = arith.maximumf %388, %out : f32
          linalg.yield %389 : f32
        } -> tensor<4xf32>
        %267 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%110, %collapsed_42, %266 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%251 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_72: f32, %in_73: f32, %out: i8):
          %385 = linalg.index 1 : index
          %386 = arith.remsi %385, %c16 : index
          %387 = arith.divsi %385, %c16 : index
          %388 = arith.subf %in_72, %in_73 : f32
          %389 = math.exp %388 : f32
          %390 = arith.muli %387, %c16 overflow<nsw> : index
          %391 = arith.addi %386, %390 : index
          %392 = arith.index_cast %391 : index to i64
          %393 = arith.cmpi sle, %392, %in : i64
          %394 = arith.select %393, %389, %cst_8 : f32
          %395 = arith.mulf %394, %cst_7 : f32
          %396 = arith.cmpf une, %395, %395 : f32
          %397 = arith.select %396, %cst_8, %395 : f32
          %398 = arith.cmpf oeq, %397, %cst_2 : f32
          %399 = arith.select %398, %cst_3, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_4 : f32
          %401 = arith.select %400, %cst_5, %399 : f32
          %402 = math.roundeven %401 : f32
          %403 = arith.cmpf ult, %402, %cst_6 : f32
          %404 = arith.select %403, %cst_6, %402 : f32
          %405 = arith.cmpf ugt, %404, %cst_7 : f32
          %406 = arith.select %405, %cst_7, %404 : f32
          %407 = arith.fptosi %406 : f32 to i8
          linalg.yield %407 : i8
        } -> tensor<4x?xi8>
        %268 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%267 : tensor<4x?xi8>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %385 = arith.sitofp %in : i8 to f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %269 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%267 : tensor<4x?xi8>) outs(%258 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %385 = arith.extsi %in : i8 to i32
          linalg.yield %385 : i32
        } -> tensor<4x?xi32>
        %270 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%269, %259 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%261 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x16x16xi32>
        %271 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%270, %268 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%254 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %385, %cst_7 : f32
          %387 = arith.sitofp %in : i32 to f32
          %388 = arith.mulf %387, %386 : f32
          %389 = arith.mulf %388, %19 : f32
          linalg.yield %389 : f32
        } -> tensor<4x16x16xf32>
        %272 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%124, %247 : tensor<4x256xi32>, tensor<?x256x16xi32>) outs(%246 : tensor<4x?x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x?x16xi32>
        %273 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%272, %123 : tensor<4x?x16xi32>, tensor<4xf32>) outs(%242 : tensor<4x?x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %in_72 : f32
          %387 = arith.mulf %386, %18 : f32
          linalg.yield %387 : f32
        } -> tensor<4x?x16xf32>
        %collapsed_43 = tensor.collapse_shape %273 [[0], [1, 2]] : tensor<4x?x16xf32> into tensor<4x?xf32>
        %274 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%119, %collapsed_43 : tensor<i64>, tensor<4x?xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_72: f32, %out: f32):
          %385 = linalg.index 1 : index
          %386 = arith.index_cast %385 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %in_72, %cst_4 : f32
          %389 = arith.maximumf %388, %out : f32
          linalg.yield %389 : f32
        } -> tensor<4xf32>
        %275 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%119, %collapsed_43, %274 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%251 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_72: f32, %in_73: f32, %out: i8):
          %385 = linalg.index 1 : index
          %386 = arith.remsi %385, %c16 : index
          %387 = arith.divsi %385, %c16 : index
          %388 = arith.subf %in_72, %in_73 : f32
          %389 = math.exp %388 : f32
          %390 = arith.muli %387, %c16 overflow<nsw> : index
          %391 = arith.addi %386, %390 : index
          %392 = arith.index_cast %391 : index to i64
          %393 = arith.cmpi sle, %392, %in : i64
          %394 = arith.select %393, %389, %cst_8 : f32
          %395 = arith.mulf %394, %cst_7 : f32
          %396 = arith.cmpf une, %395, %395 : f32
          %397 = arith.select %396, %cst_8, %395 : f32
          %398 = arith.cmpf oeq, %397, %cst_2 : f32
          %399 = arith.select %398, %cst_3, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_4 : f32
          %401 = arith.select %400, %cst_5, %399 : f32
          %402 = math.roundeven %401 : f32
          %403 = arith.cmpf ult, %402, %cst_6 : f32
          %404 = arith.select %403, %cst_6, %402 : f32
          %405 = arith.cmpf ugt, %404, %cst_7 : f32
          %406 = arith.select %405, %cst_7, %404 : f32
          %407 = arith.fptosi %406 : f32 to i8
          linalg.yield %407 : i8
        } -> tensor<4x?xi8>
        %276 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%275 : tensor<4x?xi8>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %385 = arith.sitofp %in : i8 to f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %277 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%275 : tensor<4x?xi8>) outs(%258 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %385 = arith.extsi %in : i8 to i32
          linalg.yield %385 : i32
        } -> tensor<4x?xi32>
        %278 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%277, %259 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%261 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x16x16xi32>
        %279 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%278, %276 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%254 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %385, %cst_7 : f32
          %387 = arith.sitofp %in : i32 to f32
          %388 = arith.mulf %387, %386 : f32
          %389 = arith.mulf %388, %19 : f32
          linalg.yield %389 : f32
        } -> tensor<4x16x16xf32>
        %280 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%133, %247 : tensor<4x256xi32>, tensor<?x256x16xi32>) outs(%246 : tensor<4x?x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x?x16xi32>
        %281 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%280, %132 : tensor<4x?x16xi32>, tensor<4xf32>) outs(%242 : tensor<4x?x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %in_72 : f32
          %387 = arith.mulf %386, %18 : f32
          linalg.yield %387 : f32
        } -> tensor<4x?x16xf32>
        %collapsed_44 = tensor.collapse_shape %281 [[0], [1, 2]] : tensor<4x?x16xf32> into tensor<4x?xf32>
        %282 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%128, %collapsed_44 : tensor<i64>, tensor<4x?xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_72: f32, %out: f32):
          %385 = linalg.index 1 : index
          %386 = arith.index_cast %385 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %in_72, %cst_4 : f32
          %389 = arith.maximumf %388, %out : f32
          linalg.yield %389 : f32
        } -> tensor<4xf32>
        %283 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%128, %collapsed_44, %282 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%251 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_72: f32, %in_73: f32, %out: i8):
          %385 = linalg.index 1 : index
          %386 = arith.remsi %385, %c16 : index
          %387 = arith.divsi %385, %c16 : index
          %388 = arith.subf %in_72, %in_73 : f32
          %389 = math.exp %388 : f32
          %390 = arith.muli %387, %c16 overflow<nsw> : index
          %391 = arith.addi %386, %390 : index
          %392 = arith.index_cast %391 : index to i64
          %393 = arith.cmpi sle, %392, %in : i64
          %394 = arith.select %393, %389, %cst_8 : f32
          %395 = arith.mulf %394, %cst_7 : f32
          %396 = arith.cmpf une, %395, %395 : f32
          %397 = arith.select %396, %cst_8, %395 : f32
          %398 = arith.cmpf oeq, %397, %cst_2 : f32
          %399 = arith.select %398, %cst_3, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_4 : f32
          %401 = arith.select %400, %cst_5, %399 : f32
          %402 = math.roundeven %401 : f32
          %403 = arith.cmpf ult, %402, %cst_6 : f32
          %404 = arith.select %403, %cst_6, %402 : f32
          %405 = arith.cmpf ugt, %404, %cst_7 : f32
          %406 = arith.select %405, %cst_7, %404 : f32
          %407 = arith.fptosi %406 : f32 to i8
          linalg.yield %407 : i8
        } -> tensor<4x?xi8>
        %284 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%283 : tensor<4x?xi8>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %385 = arith.sitofp %in : i8 to f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %285 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%283 : tensor<4x?xi8>) outs(%258 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %385 = arith.extsi %in : i8 to i32
          linalg.yield %385 : i32
        } -> tensor<4x?xi32>
        %286 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%285, %259 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%261 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x16x16xi32>
        %287 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%286, %284 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%254 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %385, %cst_7 : f32
          %387 = arith.sitofp %in : i32 to f32
          %388 = arith.mulf %387, %386 : f32
          %389 = arith.mulf %388, %19 : f32
          linalg.yield %389 : f32
        } -> tensor<4x16x16xf32>
        %288 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%142, %247 : tensor<4x256xi32>, tensor<?x256x16xi32>) outs(%246 : tensor<4x?x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x?x16xi32>
        %289 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%288, %141 : tensor<4x?x16xi32>, tensor<4xf32>) outs(%242 : tensor<4x?x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %in_72 : f32
          %387 = arith.mulf %386, %18 : f32
          linalg.yield %387 : f32
        } -> tensor<4x?x16xf32>
        %collapsed_45 = tensor.collapse_shape %289 [[0], [1, 2]] : tensor<4x?x16xf32> into tensor<4x?xf32>
        %290 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%137, %collapsed_45 : tensor<i64>, tensor<4x?xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_72: f32, %out: f32):
          %385 = linalg.index 1 : index
          %386 = arith.index_cast %385 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %in_72, %cst_4 : f32
          %389 = arith.maximumf %388, %out : f32
          linalg.yield %389 : f32
        } -> tensor<4xf32>
        %291 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%137, %collapsed_45, %290 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%251 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_72: f32, %in_73: f32, %out: i8):
          %385 = linalg.index 1 : index
          %386 = arith.remsi %385, %c16 : index
          %387 = arith.divsi %385, %c16 : index
          %388 = arith.subf %in_72, %in_73 : f32
          %389 = math.exp %388 : f32
          %390 = arith.muli %387, %c16 overflow<nsw> : index
          %391 = arith.addi %386, %390 : index
          %392 = arith.index_cast %391 : index to i64
          %393 = arith.cmpi sle, %392, %in : i64
          %394 = arith.select %393, %389, %cst_8 : f32
          %395 = arith.mulf %394, %cst_7 : f32
          %396 = arith.cmpf une, %395, %395 : f32
          %397 = arith.select %396, %cst_8, %395 : f32
          %398 = arith.cmpf oeq, %397, %cst_2 : f32
          %399 = arith.select %398, %cst_3, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_4 : f32
          %401 = arith.select %400, %cst_5, %399 : f32
          %402 = math.roundeven %401 : f32
          %403 = arith.cmpf ult, %402, %cst_6 : f32
          %404 = arith.select %403, %cst_6, %402 : f32
          %405 = arith.cmpf ugt, %404, %cst_7 : f32
          %406 = arith.select %405, %cst_7, %404 : f32
          %407 = arith.fptosi %406 : f32 to i8
          linalg.yield %407 : i8
        } -> tensor<4x?xi8>
        %292 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%291 : tensor<4x?xi8>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %385 = arith.sitofp %in : i8 to f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %293 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%291 : tensor<4x?xi8>) outs(%258 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %385 = arith.extsi %in : i8 to i32
          linalg.yield %385 : i32
        } -> tensor<4x?xi32>
        %294 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%293, %259 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%261 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x16x16xi32>
        %295 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%294, %292 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%254 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %385, %cst_7 : f32
          %387 = arith.sitofp %in : i32 to f32
          %388 = arith.mulf %387, %386 : f32
          %389 = arith.mulf %388, %19 : f32
          linalg.yield %389 : f32
        } -> tensor<4x16x16xf32>
        %296 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%151, %247 : tensor<4x256xi32>, tensor<?x256x16xi32>) outs(%246 : tensor<4x?x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x?x16xi32>
        %297 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%296, %150 : tensor<4x?x16xi32>, tensor<4xf32>) outs(%242 : tensor<4x?x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %in_72 : f32
          %387 = arith.mulf %386, %18 : f32
          linalg.yield %387 : f32
        } -> tensor<4x?x16xf32>
        %collapsed_46 = tensor.collapse_shape %297 [[0], [1, 2]] : tensor<4x?x16xf32> into tensor<4x?xf32>
        %298 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%146, %collapsed_46 : tensor<i64>, tensor<4x?xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_72: f32, %out: f32):
          %385 = linalg.index 1 : index
          %386 = arith.index_cast %385 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %in_72, %cst_4 : f32
          %389 = arith.maximumf %388, %out : f32
          linalg.yield %389 : f32
        } -> tensor<4xf32>
        %299 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%146, %collapsed_46, %298 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%251 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_72: f32, %in_73: f32, %out: i8):
          %385 = linalg.index 1 : index
          %386 = arith.remsi %385, %c16 : index
          %387 = arith.divsi %385, %c16 : index
          %388 = arith.subf %in_72, %in_73 : f32
          %389 = math.exp %388 : f32
          %390 = arith.muli %387, %c16 overflow<nsw> : index
          %391 = arith.addi %386, %390 : index
          %392 = arith.index_cast %391 : index to i64
          %393 = arith.cmpi sle, %392, %in : i64
          %394 = arith.select %393, %389, %cst_8 : f32
          %395 = arith.mulf %394, %cst_7 : f32
          %396 = arith.cmpf une, %395, %395 : f32
          %397 = arith.select %396, %cst_8, %395 : f32
          %398 = arith.cmpf oeq, %397, %cst_2 : f32
          %399 = arith.select %398, %cst_3, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_4 : f32
          %401 = arith.select %400, %cst_5, %399 : f32
          %402 = math.roundeven %401 : f32
          %403 = arith.cmpf ult, %402, %cst_6 : f32
          %404 = arith.select %403, %cst_6, %402 : f32
          %405 = arith.cmpf ugt, %404, %cst_7 : f32
          %406 = arith.select %405, %cst_7, %404 : f32
          %407 = arith.fptosi %406 : f32 to i8
          linalg.yield %407 : i8
        } -> tensor<4x?xi8>
        %300 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%299 : tensor<4x?xi8>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %385 = arith.sitofp %in : i8 to f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %301 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%299 : tensor<4x?xi8>) outs(%258 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %385 = arith.extsi %in : i8 to i32
          linalg.yield %385 : i32
        } -> tensor<4x?xi32>
        %302 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%301, %259 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%261 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x16x16xi32>
        %303 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%302, %300 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%254 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %385, %cst_7 : f32
          %387 = arith.sitofp %in : i32 to f32
          %388 = arith.mulf %387, %386 : f32
          %389 = arith.mulf %388, %19 : f32
          linalg.yield %389 : f32
        } -> tensor<4x16x16xf32>
        %304 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%160, %247 : tensor<4x256xi32>, tensor<?x256x16xi32>) outs(%246 : tensor<4x?x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x?x16xi32>
        %305 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%304, %159 : tensor<4x?x16xi32>, tensor<4xf32>) outs(%242 : tensor<4x?x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %in_72 : f32
          %387 = arith.mulf %386, %18 : f32
          linalg.yield %387 : f32
        } -> tensor<4x?x16xf32>
        %collapsed_47 = tensor.collapse_shape %305 [[0], [1, 2]] : tensor<4x?x16xf32> into tensor<4x?xf32>
        %306 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%155, %collapsed_47 : tensor<i64>, tensor<4x?xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_72: f32, %out: f32):
          %385 = linalg.index 1 : index
          %386 = arith.index_cast %385 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %in_72, %cst_4 : f32
          %389 = arith.maximumf %388, %out : f32
          linalg.yield %389 : f32
        } -> tensor<4xf32>
        %307 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%155, %collapsed_47, %306 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%251 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_72: f32, %in_73: f32, %out: i8):
          %385 = linalg.index 1 : index
          %386 = arith.remsi %385, %c16 : index
          %387 = arith.divsi %385, %c16 : index
          %388 = arith.subf %in_72, %in_73 : f32
          %389 = math.exp %388 : f32
          %390 = arith.muli %387, %c16 overflow<nsw> : index
          %391 = arith.addi %386, %390 : index
          %392 = arith.index_cast %391 : index to i64
          %393 = arith.cmpi sle, %392, %in : i64
          %394 = arith.select %393, %389, %cst_8 : f32
          %395 = arith.mulf %394, %cst_7 : f32
          %396 = arith.cmpf une, %395, %395 : f32
          %397 = arith.select %396, %cst_8, %395 : f32
          %398 = arith.cmpf oeq, %397, %cst_2 : f32
          %399 = arith.select %398, %cst_3, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_4 : f32
          %401 = arith.select %400, %cst_5, %399 : f32
          %402 = math.roundeven %401 : f32
          %403 = arith.cmpf ult, %402, %cst_6 : f32
          %404 = arith.select %403, %cst_6, %402 : f32
          %405 = arith.cmpf ugt, %404, %cst_7 : f32
          %406 = arith.select %405, %cst_7, %404 : f32
          %407 = arith.fptosi %406 : f32 to i8
          linalg.yield %407 : i8
        } -> tensor<4x?xi8>
        %308 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%307 : tensor<4x?xi8>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %385 = arith.sitofp %in : i8 to f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %309 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%307 : tensor<4x?xi8>) outs(%258 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %385 = arith.extsi %in : i8 to i32
          linalg.yield %385 : i32
        } -> tensor<4x?xi32>
        %310 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%309, %259 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%261 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x16x16xi32>
        %311 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%310, %308 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%254 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %385, %cst_7 : f32
          %387 = arith.sitofp %in : i32 to f32
          %388 = arith.mulf %387, %386 : f32
          %389 = arith.mulf %388, %19 : f32
          linalg.yield %389 : f32
        } -> tensor<4x16x16xf32>
        %312 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%169, %247 : tensor<4x256xi32>, tensor<?x256x16xi32>) outs(%246 : tensor<4x?x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x?x16xi32>
        %313 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%312, %168 : tensor<4x?x16xi32>, tensor<4xf32>) outs(%242 : tensor<4x?x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %in_72 : f32
          %387 = arith.mulf %386, %18 : f32
          linalg.yield %387 : f32
        } -> tensor<4x?x16xf32>
        %collapsed_48 = tensor.collapse_shape %313 [[0], [1, 2]] : tensor<4x?x16xf32> into tensor<4x?xf32>
        %314 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%164, %collapsed_48 : tensor<i64>, tensor<4x?xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_72: f32, %out: f32):
          %385 = linalg.index 1 : index
          %386 = arith.index_cast %385 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %in_72, %cst_4 : f32
          %389 = arith.maximumf %388, %out : f32
          linalg.yield %389 : f32
        } -> tensor<4xf32>
        %315 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%164, %collapsed_48, %314 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%251 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_72: f32, %in_73: f32, %out: i8):
          %385 = linalg.index 1 : index
          %386 = arith.remsi %385, %c16 : index
          %387 = arith.divsi %385, %c16 : index
          %388 = arith.subf %in_72, %in_73 : f32
          %389 = math.exp %388 : f32
          %390 = arith.muli %387, %c16 overflow<nsw> : index
          %391 = arith.addi %386, %390 : index
          %392 = arith.index_cast %391 : index to i64
          %393 = arith.cmpi sle, %392, %in : i64
          %394 = arith.select %393, %389, %cst_8 : f32
          %395 = arith.mulf %394, %cst_7 : f32
          %396 = arith.cmpf une, %395, %395 : f32
          %397 = arith.select %396, %cst_8, %395 : f32
          %398 = arith.cmpf oeq, %397, %cst_2 : f32
          %399 = arith.select %398, %cst_3, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_4 : f32
          %401 = arith.select %400, %cst_5, %399 : f32
          %402 = math.roundeven %401 : f32
          %403 = arith.cmpf ult, %402, %cst_6 : f32
          %404 = arith.select %403, %cst_6, %402 : f32
          %405 = arith.cmpf ugt, %404, %cst_7 : f32
          %406 = arith.select %405, %cst_7, %404 : f32
          %407 = arith.fptosi %406 : f32 to i8
          linalg.yield %407 : i8
        } -> tensor<4x?xi8>
        %316 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%315 : tensor<4x?xi8>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %385 = arith.sitofp %in : i8 to f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %317 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%315 : tensor<4x?xi8>) outs(%258 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %385 = arith.extsi %in : i8 to i32
          linalg.yield %385 : i32
        } -> tensor<4x?xi32>
        %318 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%317, %259 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%261 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x16x16xi32>
        %319 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%318, %316 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%254 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %385, %cst_7 : f32
          %387 = arith.sitofp %in : i32 to f32
          %388 = arith.mulf %387, %386 : f32
          %389 = arith.mulf %388, %19 : f32
          linalg.yield %389 : f32
        } -> tensor<4x16x16xf32>
        %320 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%178, %247 : tensor<4x256xi32>, tensor<?x256x16xi32>) outs(%246 : tensor<4x?x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x?x16xi32>
        %321 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%320, %177 : tensor<4x?x16xi32>, tensor<4xf32>) outs(%242 : tensor<4x?x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %in_72 : f32
          %387 = arith.mulf %386, %18 : f32
          linalg.yield %387 : f32
        } -> tensor<4x?x16xf32>
        %collapsed_49 = tensor.collapse_shape %321 [[0], [1, 2]] : tensor<4x?x16xf32> into tensor<4x?xf32>
        %322 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%173, %collapsed_49 : tensor<i64>, tensor<4x?xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_72: f32, %out: f32):
          %385 = linalg.index 1 : index
          %386 = arith.index_cast %385 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %in_72, %cst_4 : f32
          %389 = arith.maximumf %388, %out : f32
          linalg.yield %389 : f32
        } -> tensor<4xf32>
        %323 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%173, %collapsed_49, %322 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%251 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_72: f32, %in_73: f32, %out: i8):
          %385 = linalg.index 1 : index
          %386 = arith.remsi %385, %c16 : index
          %387 = arith.divsi %385, %c16 : index
          %388 = arith.subf %in_72, %in_73 : f32
          %389 = math.exp %388 : f32
          %390 = arith.muli %387, %c16 overflow<nsw> : index
          %391 = arith.addi %386, %390 : index
          %392 = arith.index_cast %391 : index to i64
          %393 = arith.cmpi sle, %392, %in : i64
          %394 = arith.select %393, %389, %cst_8 : f32
          %395 = arith.mulf %394, %cst_7 : f32
          %396 = arith.cmpf une, %395, %395 : f32
          %397 = arith.select %396, %cst_8, %395 : f32
          %398 = arith.cmpf oeq, %397, %cst_2 : f32
          %399 = arith.select %398, %cst_3, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_4 : f32
          %401 = arith.select %400, %cst_5, %399 : f32
          %402 = math.roundeven %401 : f32
          %403 = arith.cmpf ult, %402, %cst_6 : f32
          %404 = arith.select %403, %cst_6, %402 : f32
          %405 = arith.cmpf ugt, %404, %cst_7 : f32
          %406 = arith.select %405, %cst_7, %404 : f32
          %407 = arith.fptosi %406 : f32 to i8
          linalg.yield %407 : i8
        } -> tensor<4x?xi8>
        %324 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%323 : tensor<4x?xi8>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %385 = arith.sitofp %in : i8 to f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %325 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%323 : tensor<4x?xi8>) outs(%258 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %385 = arith.extsi %in : i8 to i32
          linalg.yield %385 : i32
        } -> tensor<4x?xi32>
        %326 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%325, %259 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%261 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x16x16xi32>
        %327 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%326, %324 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%254 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %385, %cst_7 : f32
          %387 = arith.sitofp %in : i32 to f32
          %388 = arith.mulf %387, %386 : f32
          %389 = arith.mulf %388, %19 : f32
          linalg.yield %389 : f32
        } -> tensor<4x16x16xf32>
        %328 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%187, %247 : tensor<4x256xi32>, tensor<?x256x16xi32>) outs(%246 : tensor<4x?x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x?x16xi32>
        %329 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%328, %186 : tensor<4x?x16xi32>, tensor<4xf32>) outs(%242 : tensor<4x?x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %in_72 : f32
          %387 = arith.mulf %386, %18 : f32
          linalg.yield %387 : f32
        } -> tensor<4x?x16xf32>
        %collapsed_50 = tensor.collapse_shape %329 [[0], [1, 2]] : tensor<4x?x16xf32> into tensor<4x?xf32>
        %330 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%182, %collapsed_50 : tensor<i64>, tensor<4x?xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_72: f32, %out: f32):
          %385 = linalg.index 1 : index
          %386 = arith.index_cast %385 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %in_72, %cst_4 : f32
          %389 = arith.maximumf %388, %out : f32
          linalg.yield %389 : f32
        } -> tensor<4xf32>
        %331 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%182, %collapsed_50, %330 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%251 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_72: f32, %in_73: f32, %out: i8):
          %385 = linalg.index 1 : index
          %386 = arith.remsi %385, %c16 : index
          %387 = arith.divsi %385, %c16 : index
          %388 = arith.subf %in_72, %in_73 : f32
          %389 = math.exp %388 : f32
          %390 = arith.muli %387, %c16 overflow<nsw> : index
          %391 = arith.addi %386, %390 : index
          %392 = arith.index_cast %391 : index to i64
          %393 = arith.cmpi sle, %392, %in : i64
          %394 = arith.select %393, %389, %cst_8 : f32
          %395 = arith.mulf %394, %cst_7 : f32
          %396 = arith.cmpf une, %395, %395 : f32
          %397 = arith.select %396, %cst_8, %395 : f32
          %398 = arith.cmpf oeq, %397, %cst_2 : f32
          %399 = arith.select %398, %cst_3, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_4 : f32
          %401 = arith.select %400, %cst_5, %399 : f32
          %402 = math.roundeven %401 : f32
          %403 = arith.cmpf ult, %402, %cst_6 : f32
          %404 = arith.select %403, %cst_6, %402 : f32
          %405 = arith.cmpf ugt, %404, %cst_7 : f32
          %406 = arith.select %405, %cst_7, %404 : f32
          %407 = arith.fptosi %406 : f32 to i8
          linalg.yield %407 : i8
        } -> tensor<4x?xi8>
        %332 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%331 : tensor<4x?xi8>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %385 = arith.sitofp %in : i8 to f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %333 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%331 : tensor<4x?xi8>) outs(%258 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %385 = arith.extsi %in : i8 to i32
          linalg.yield %385 : i32
        } -> tensor<4x?xi32>
        %334 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%333, %259 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%261 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x16x16xi32>
        %335 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%334, %332 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%254 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %385, %cst_7 : f32
          %387 = arith.sitofp %in : i32 to f32
          %388 = arith.mulf %387, %386 : f32
          %389 = arith.mulf %388, %19 : f32
          linalg.yield %389 : f32
        } -> tensor<4x16x16xf32>
        %336 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%196, %247 : tensor<4x256xi32>, tensor<?x256x16xi32>) outs(%246 : tensor<4x?x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x?x16xi32>
        %337 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%336, %195 : tensor<4x?x16xi32>, tensor<4xf32>) outs(%242 : tensor<4x?x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %in_72 : f32
          %387 = arith.mulf %386, %18 : f32
          linalg.yield %387 : f32
        } -> tensor<4x?x16xf32>
        %collapsed_51 = tensor.collapse_shape %337 [[0], [1, 2]] : tensor<4x?x16xf32> into tensor<4x?xf32>
        %338 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%191, %collapsed_51 : tensor<i64>, tensor<4x?xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_72: f32, %out: f32):
          %385 = linalg.index 1 : index
          %386 = arith.index_cast %385 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %in_72, %cst_4 : f32
          %389 = arith.maximumf %388, %out : f32
          linalg.yield %389 : f32
        } -> tensor<4xf32>
        %339 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%191, %collapsed_51, %338 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%251 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_72: f32, %in_73: f32, %out: i8):
          %385 = linalg.index 1 : index
          %386 = arith.remsi %385, %c16 : index
          %387 = arith.divsi %385, %c16 : index
          %388 = arith.subf %in_72, %in_73 : f32
          %389 = math.exp %388 : f32
          %390 = arith.muli %387, %c16 overflow<nsw> : index
          %391 = arith.addi %386, %390 : index
          %392 = arith.index_cast %391 : index to i64
          %393 = arith.cmpi sle, %392, %in : i64
          %394 = arith.select %393, %389, %cst_8 : f32
          %395 = arith.mulf %394, %cst_7 : f32
          %396 = arith.cmpf une, %395, %395 : f32
          %397 = arith.select %396, %cst_8, %395 : f32
          %398 = arith.cmpf oeq, %397, %cst_2 : f32
          %399 = arith.select %398, %cst_3, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_4 : f32
          %401 = arith.select %400, %cst_5, %399 : f32
          %402 = math.roundeven %401 : f32
          %403 = arith.cmpf ult, %402, %cst_6 : f32
          %404 = arith.select %403, %cst_6, %402 : f32
          %405 = arith.cmpf ugt, %404, %cst_7 : f32
          %406 = arith.select %405, %cst_7, %404 : f32
          %407 = arith.fptosi %406 : f32 to i8
          linalg.yield %407 : i8
        } -> tensor<4x?xi8>
        %340 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%339 : tensor<4x?xi8>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %385 = arith.sitofp %in : i8 to f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %341 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%339 : tensor<4x?xi8>) outs(%258 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %385 = arith.extsi %in : i8 to i32
          linalg.yield %385 : i32
        } -> tensor<4x?xi32>
        %342 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%341, %259 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%261 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x16x16xi32>
        %343 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%342, %340 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%254 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %385, %cst_7 : f32
          %387 = arith.sitofp %in : i32 to f32
          %388 = arith.mulf %387, %386 : f32
          %389 = arith.mulf %388, %19 : f32
          linalg.yield %389 : f32
        } -> tensor<4x16x16xf32>
        %344 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%205, %247 : tensor<4x256xi32>, tensor<?x256x16xi32>) outs(%246 : tensor<4x?x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x?x16xi32>
        %345 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%344, %204 : tensor<4x?x16xi32>, tensor<4xf32>) outs(%242 : tensor<4x?x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %in_72 : f32
          %387 = arith.mulf %386, %18 : f32
          linalg.yield %387 : f32
        } -> tensor<4x?x16xf32>
        %collapsed_52 = tensor.collapse_shape %345 [[0], [1, 2]] : tensor<4x?x16xf32> into tensor<4x?xf32>
        %346 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%200, %collapsed_52 : tensor<i64>, tensor<4x?xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_72: f32, %out: f32):
          %385 = linalg.index 1 : index
          %386 = arith.index_cast %385 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %in_72, %cst_4 : f32
          %389 = arith.maximumf %388, %out : f32
          linalg.yield %389 : f32
        } -> tensor<4xf32>
        %347 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%200, %collapsed_52, %346 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%251 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_72: f32, %in_73: f32, %out: i8):
          %385 = linalg.index 1 : index
          %386 = arith.remsi %385, %c16 : index
          %387 = arith.divsi %385, %c16 : index
          %388 = arith.subf %in_72, %in_73 : f32
          %389 = math.exp %388 : f32
          %390 = arith.muli %387, %c16 overflow<nsw> : index
          %391 = arith.addi %386, %390 : index
          %392 = arith.index_cast %391 : index to i64
          %393 = arith.cmpi sle, %392, %in : i64
          %394 = arith.select %393, %389, %cst_8 : f32
          %395 = arith.mulf %394, %cst_7 : f32
          %396 = arith.cmpf une, %395, %395 : f32
          %397 = arith.select %396, %cst_8, %395 : f32
          %398 = arith.cmpf oeq, %397, %cst_2 : f32
          %399 = arith.select %398, %cst_3, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_4 : f32
          %401 = arith.select %400, %cst_5, %399 : f32
          %402 = math.roundeven %401 : f32
          %403 = arith.cmpf ult, %402, %cst_6 : f32
          %404 = arith.select %403, %cst_6, %402 : f32
          %405 = arith.cmpf ugt, %404, %cst_7 : f32
          %406 = arith.select %405, %cst_7, %404 : f32
          %407 = arith.fptosi %406 : f32 to i8
          linalg.yield %407 : i8
        } -> tensor<4x?xi8>
        %348 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%347 : tensor<4x?xi8>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %385 = arith.sitofp %in : i8 to f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %349 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%347 : tensor<4x?xi8>) outs(%258 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %385 = arith.extsi %in : i8 to i32
          linalg.yield %385 : i32
        } -> tensor<4x?xi32>
        %350 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%349, %259 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%261 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x16x16xi32>
        %351 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%350, %348 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%254 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %385, %cst_7 : f32
          %387 = arith.sitofp %in : i32 to f32
          %388 = arith.mulf %387, %386 : f32
          %389 = arith.mulf %388, %19 : f32
          linalg.yield %389 : f32
        } -> tensor<4x16x16xf32>
        %352 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%214, %247 : tensor<4x256xi32>, tensor<?x256x16xi32>) outs(%246 : tensor<4x?x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x?x16xi32>
        %353 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%352, %213 : tensor<4x?x16xi32>, tensor<4xf32>) outs(%242 : tensor<4x?x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %in_72 : f32
          %387 = arith.mulf %386, %18 : f32
          linalg.yield %387 : f32
        } -> tensor<4x?x16xf32>
        %collapsed_53 = tensor.collapse_shape %353 [[0], [1, 2]] : tensor<4x?x16xf32> into tensor<4x?xf32>
        %354 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%209, %collapsed_53 : tensor<i64>, tensor<4x?xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_72: f32, %out: f32):
          %385 = linalg.index 1 : index
          %386 = arith.index_cast %385 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %in_72, %cst_4 : f32
          %389 = arith.maximumf %388, %out : f32
          linalg.yield %389 : f32
        } -> tensor<4xf32>
        %355 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%209, %collapsed_53, %354 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%251 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_72: f32, %in_73: f32, %out: i8):
          %385 = linalg.index 1 : index
          %386 = arith.remsi %385, %c16 : index
          %387 = arith.divsi %385, %c16 : index
          %388 = arith.subf %in_72, %in_73 : f32
          %389 = math.exp %388 : f32
          %390 = arith.muli %387, %c16 overflow<nsw> : index
          %391 = arith.addi %386, %390 : index
          %392 = arith.index_cast %391 : index to i64
          %393 = arith.cmpi sle, %392, %in : i64
          %394 = arith.select %393, %389, %cst_8 : f32
          %395 = arith.mulf %394, %cst_7 : f32
          %396 = arith.cmpf une, %395, %395 : f32
          %397 = arith.select %396, %cst_8, %395 : f32
          %398 = arith.cmpf oeq, %397, %cst_2 : f32
          %399 = arith.select %398, %cst_3, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_4 : f32
          %401 = arith.select %400, %cst_5, %399 : f32
          %402 = math.roundeven %401 : f32
          %403 = arith.cmpf ult, %402, %cst_6 : f32
          %404 = arith.select %403, %cst_6, %402 : f32
          %405 = arith.cmpf ugt, %404, %cst_7 : f32
          %406 = arith.select %405, %cst_7, %404 : f32
          %407 = arith.fptosi %406 : f32 to i8
          linalg.yield %407 : i8
        } -> tensor<4x?xi8>
        %356 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%355 : tensor<4x?xi8>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %385 = arith.sitofp %in : i8 to f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %357 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%355 : tensor<4x?xi8>) outs(%258 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %385 = arith.extsi %in : i8 to i32
          linalg.yield %385 : i32
        } -> tensor<4x?xi32>
        %358 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%357, %259 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%261 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x16x16xi32>
        %359 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%358, %356 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%254 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %385, %cst_7 : f32
          %387 = arith.sitofp %in : i32 to f32
          %388 = arith.mulf %387, %386 : f32
          %389 = arith.mulf %388, %19 : f32
          linalg.yield %389 : f32
        } -> tensor<4x16x16xf32>
        %360 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%223, %247 : tensor<4x256xi32>, tensor<?x256x16xi32>) outs(%246 : tensor<4x?x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x?x16xi32>
        %361 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%360, %222 : tensor<4x?x16xi32>, tensor<4xf32>) outs(%242 : tensor<4x?x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %in_72 : f32
          %387 = arith.mulf %386, %18 : f32
          linalg.yield %387 : f32
        } -> tensor<4x?x16xf32>
        %collapsed_54 = tensor.collapse_shape %361 [[0], [1, 2]] : tensor<4x?x16xf32> into tensor<4x?xf32>
        %362 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%218, %collapsed_54 : tensor<i64>, tensor<4x?xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_72: f32, %out: f32):
          %385 = linalg.index 1 : index
          %386 = arith.index_cast %385 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %in_72, %cst_4 : f32
          %389 = arith.maximumf %388, %out : f32
          linalg.yield %389 : f32
        } -> tensor<4xf32>
        %363 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%218, %collapsed_54, %362 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%251 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_72: f32, %in_73: f32, %out: i8):
          %385 = linalg.index 1 : index
          %386 = arith.remsi %385, %c16 : index
          %387 = arith.divsi %385, %c16 : index
          %388 = arith.subf %in_72, %in_73 : f32
          %389 = math.exp %388 : f32
          %390 = arith.muli %387, %c16 overflow<nsw> : index
          %391 = arith.addi %386, %390 : index
          %392 = arith.index_cast %391 : index to i64
          %393 = arith.cmpi sle, %392, %in : i64
          %394 = arith.select %393, %389, %cst_8 : f32
          %395 = arith.mulf %394, %cst_7 : f32
          %396 = arith.cmpf une, %395, %395 : f32
          %397 = arith.select %396, %cst_8, %395 : f32
          %398 = arith.cmpf oeq, %397, %cst_2 : f32
          %399 = arith.select %398, %cst_3, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_4 : f32
          %401 = arith.select %400, %cst_5, %399 : f32
          %402 = math.roundeven %401 : f32
          %403 = arith.cmpf ult, %402, %cst_6 : f32
          %404 = arith.select %403, %cst_6, %402 : f32
          %405 = arith.cmpf ugt, %404, %cst_7 : f32
          %406 = arith.select %405, %cst_7, %404 : f32
          %407 = arith.fptosi %406 : f32 to i8
          linalg.yield %407 : i8
        } -> tensor<4x?xi8>
        %364 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%363 : tensor<4x?xi8>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %385 = arith.sitofp %in : i8 to f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %365 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%363 : tensor<4x?xi8>) outs(%258 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %385 = arith.extsi %in : i8 to i32
          linalg.yield %385 : i32
        } -> tensor<4x?xi32>
        %366 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%365, %259 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%261 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x16x16xi32>
        %367 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%366, %364 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%254 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %385, %cst_7 : f32
          %387 = arith.sitofp %in : i32 to f32
          %388 = arith.mulf %387, %386 : f32
          %389 = arith.mulf %388, %19 : f32
          linalg.yield %389 : f32
        } -> tensor<4x16x16xf32>
        %368 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%232, %247 : tensor<4x256xi32>, tensor<?x256x16xi32>) outs(%246 : tensor<4x?x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x?x16xi32>
        %369 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%368, %231 : tensor<4x?x16xi32>, tensor<4xf32>) outs(%242 : tensor<4x?x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %in_72 : f32
          %387 = arith.mulf %386, %18 : f32
          linalg.yield %387 : f32
        } -> tensor<4x?x16xf32>
        %collapsed_55 = tensor.collapse_shape %369 [[0], [1, 2]] : tensor<4x?x16xf32> into tensor<4x?xf32>
        %370 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%227, %collapsed_55 : tensor<i64>, tensor<4x?xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_72: f32, %out: f32):
          %385 = linalg.index 1 : index
          %386 = arith.index_cast %385 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %in_72, %cst_4 : f32
          %389 = arith.maximumf %388, %out : f32
          linalg.yield %389 : f32
        } -> tensor<4xf32>
        %371 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%227, %collapsed_55, %370 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%251 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_72: f32, %in_73: f32, %out: i8):
          %385 = linalg.index 1 : index
          %386 = arith.remsi %385, %c16 : index
          %387 = arith.divsi %385, %c16 : index
          %388 = arith.subf %in_72, %in_73 : f32
          %389 = math.exp %388 : f32
          %390 = arith.muli %387, %c16 overflow<nsw> : index
          %391 = arith.addi %386, %390 : index
          %392 = arith.index_cast %391 : index to i64
          %393 = arith.cmpi sle, %392, %in : i64
          %394 = arith.select %393, %389, %cst_8 : f32
          %395 = arith.mulf %394, %cst_7 : f32
          %396 = arith.cmpf une, %395, %395 : f32
          %397 = arith.select %396, %cst_8, %395 : f32
          %398 = arith.cmpf oeq, %397, %cst_2 : f32
          %399 = arith.select %398, %cst_3, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_4 : f32
          %401 = arith.select %400, %cst_5, %399 : f32
          %402 = math.roundeven %401 : f32
          %403 = arith.cmpf ult, %402, %cst_6 : f32
          %404 = arith.select %403, %cst_6, %402 : f32
          %405 = arith.cmpf ugt, %404, %cst_7 : f32
          %406 = arith.select %405, %cst_7, %404 : f32
          %407 = arith.fptosi %406 : f32 to i8
          linalg.yield %407 : i8
        } -> tensor<4x?xi8>
        %372 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%371 : tensor<4x?xi8>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %385 = arith.sitofp %in : i8 to f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %373 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%371 : tensor<4x?xi8>) outs(%258 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %385 = arith.extsi %in : i8 to i32
          linalg.yield %385 : i32
        } -> tensor<4x?xi32>
        %374 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%373, %259 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%261 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x16x16xi32>
        %375 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%374, %372 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%254 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %385, %cst_7 : f32
          %387 = arith.sitofp %in : i32 to f32
          %388 = arith.mulf %387, %386 : f32
          %389 = arith.mulf %388, %19 : f32
          linalg.yield %389 : f32
        } -> tensor<4x16x16xf32>
        %376 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%241, %247 : tensor<4x256xi32>, tensor<?x256x16xi32>) outs(%246 : tensor<4x?x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x?x16xi32>
        %377 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%376, %240 : tensor<4x?x16xi32>, tensor<4xf32>) outs(%242 : tensor<4x?x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %in_72 : f32
          %387 = arith.mulf %386, %18 : f32
          linalg.yield %387 : f32
        } -> tensor<4x?x16xf32>
        %collapsed_56 = tensor.collapse_shape %377 [[0], [1, 2]] : tensor<4x?x16xf32> into tensor<4x?xf32>
        %378 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%236, %collapsed_56 : tensor<i64>, tensor<4x?xf32>) outs(%102 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_72: f32, %out: f32):
          %385 = linalg.index 1 : index
          %386 = arith.index_cast %385 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %in_72, %cst_4 : f32
          %389 = arith.maximumf %388, %out : f32
          linalg.yield %389 : f32
        } -> tensor<4xf32>
        %379 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%236, %collapsed_56, %378 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%251 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_72: f32, %in_73: f32, %out: i8):
          %385 = linalg.index 1 : index
          %386 = arith.remsi %385, %c16 : index
          %387 = arith.divsi %385, %c16 : index
          %388 = arith.subf %in_72, %in_73 : f32
          %389 = math.exp %388 : f32
          %390 = arith.muli %387, %c16 overflow<nsw> : index
          %391 = arith.addi %386, %390 : index
          %392 = arith.index_cast %391 : index to i64
          %393 = arith.cmpi sle, %392, %in : i64
          %394 = arith.select %393, %389, %cst_8 : f32
          %395 = arith.mulf %394, %cst_7 : f32
          %396 = arith.cmpf une, %395, %395 : f32
          %397 = arith.select %396, %cst_8, %395 : f32
          %398 = arith.cmpf oeq, %397, %cst_2 : f32
          %399 = arith.select %398, %cst_3, %397 : f32
          %400 = arith.cmpf oeq, %399, %cst_4 : f32
          %401 = arith.select %400, %cst_5, %399 : f32
          %402 = math.roundeven %401 : f32
          %403 = arith.cmpf ult, %402, %cst_6 : f32
          %404 = arith.select %403, %cst_6, %402 : f32
          %405 = arith.cmpf ugt, %404, %cst_7 : f32
          %406 = arith.select %405, %cst_7, %404 : f32
          %407 = arith.fptosi %406 : f32 to i8
          linalg.yield %407 : i8
        } -> tensor<4x?xi8>
        %380 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%379 : tensor<4x?xi8>) outs(%44 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %385 = arith.sitofp %in : i8 to f32
          %386 = arith.addf %385, %out : f32
          linalg.yield %386 : f32
        } -> tensor<4xf32>
        %381 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%379 : tensor<4x?xi8>) outs(%258 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %385 = arith.extsi %in : i8 to i32
          linalg.yield %385 : i32
        } -> tensor<4x?xi32>
        %382 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%381, %259 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%261 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_72: i32, %out: i32):
          %385 = arith.muli %in, %in_72 : i32
          %386 = arith.addi %385, %out : i32
          linalg.yield %386 : i32
        } -> tensor<4x16x16xi32>
        %383 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%382, %380 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%254 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_72: f32, %out: f32):
          %385 = arith.divf %cst_0, %in_72 : f32
          %386 = arith.mulf %385, %cst_7 : f32
          %387 = arith.sitofp %in : i32 to f32
          %388 = arith.mulf %387, %386 : f32
          %389 = arith.mulf %388, %19 : f32
          linalg.yield %389 : f32
        } -> tensor<4x16x16xf32>
        %384 = tensor.empty() : tensor<16x4x16x16xf32>
        %inserted_slice = tensor.insert_slice %263 into %384[0, 0, 0, 0] [1, 4, 16, 16] [1, 1, 1, 1] : tensor<4x16x16xf32> into tensor<16x4x16x16xf32>
        %inserted_slice_57 = tensor.insert_slice %271 into %inserted_slice[1, 0, 0, 0] [1, 4, 16, 16] [1, 1, 1, 1] : tensor<4x16x16xf32> into tensor<16x4x16x16xf32>
        %inserted_slice_58 = tensor.insert_slice %279 into %inserted_slice_57[2, 0, 0, 0] [1, 4, 16, 16] [1, 1, 1, 1] : tensor<4x16x16xf32> into tensor<16x4x16x16xf32>
        %inserted_slice_59 = tensor.insert_slice %287 into %inserted_slice_58[3, 0, 0, 0] [1, 4, 16, 16] [1, 1, 1, 1] : tensor<4x16x16xf32> into tensor<16x4x16x16xf32>
        %inserted_slice_60 = tensor.insert_slice %295 into %inserted_slice_59[4, 0, 0, 0] [1, 4, 16, 16] [1, 1, 1, 1] : tensor<4x16x16xf32> into tensor<16x4x16x16xf32>
        %inserted_slice_61 = tensor.insert_slice %303 into %inserted_slice_60[5, 0, 0, 0] [1, 4, 16, 16] [1, 1, 1, 1] : tensor<4x16x16xf32> into tensor<16x4x16x16xf32>
        %inserted_slice_62 = tensor.insert_slice %311 into %inserted_slice_61[6, 0, 0, 0] [1, 4, 16, 16] [1, 1, 1, 1] : tensor<4x16x16xf32> into tensor<16x4x16x16xf32>
        %inserted_slice_63 = tensor.insert_slice %319 into %inserted_slice_62[7, 0, 0, 0] [1, 4, 16, 16] [1, 1, 1, 1] : tensor<4x16x16xf32> into tensor<16x4x16x16xf32>
        %inserted_slice_64 = tensor.insert_slice %327 into %inserted_slice_63[8, 0, 0, 0] [1, 4, 16, 16] [1, 1, 1, 1] : tensor<4x16x16xf32> into tensor<16x4x16x16xf32>
        %inserted_slice_65 = tensor.insert_slice %335 into %inserted_slice_64[9, 0, 0, 0] [1, 4, 16, 16] [1, 1, 1, 1] : tensor<4x16x16xf32> into tensor<16x4x16x16xf32>
        %inserted_slice_66 = tensor.insert_slice %343 into %inserted_slice_65[10, 0, 0, 0] [1, 4, 16, 16] [1, 1, 1, 1] : tensor<4x16x16xf32> into tensor<16x4x16x16xf32>
        %inserted_slice_67 = tensor.insert_slice %351 into %inserted_slice_66[11, 0, 0, 0] [1, 4, 16, 16] [1, 1, 1, 1] : tensor<4x16x16xf32> into tensor<16x4x16x16xf32>
        %inserted_slice_68 = tensor.insert_slice %359 into %inserted_slice_67[12, 0, 0, 0] [1, 4, 16, 16] [1, 1, 1, 1] : tensor<4x16x16xf32> into tensor<16x4x16x16xf32>
        %inserted_slice_69 = tensor.insert_slice %367 into %inserted_slice_68[13, 0, 0, 0] [1, 4, 16, 16] [1, 1, 1, 1] : tensor<4x16x16xf32> into tensor<16x4x16x16xf32>
        %inserted_slice_70 = tensor.insert_slice %375 into %inserted_slice_69[14, 0, 0, 0] [1, 4, 16, 16] [1, 1, 1, 1] : tensor<4x16x16xf32> into tensor<16x4x16x16xf32>
        %inserted_slice_71 = tensor.insert_slice %383 into %inserted_slice_70[15, 0, 0, 0] [1, 4, 16, 16] [1, 1, 1, 1] : tensor<4x16x16xf32> into tensor<16x4x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %inserted_slice_71, %30, offsets = [0, 0, 0, 0], sizes = [16, 4, 16, 16], strides = [1, 1, 1, 1] : tensor<16x4x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x16x16xf32>>
        return
      }
    }
  }
}
