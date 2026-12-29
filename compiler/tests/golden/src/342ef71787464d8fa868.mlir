hal.executable public @main$async_dispatch_15 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_15_matmul_like_8x2xDx16x128_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2, %arg3)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_15_matmul_like_8x2xDx16x128_i32() {
        %c16 = arith.constant 16 : index
        %cst = arith.constant 1.000000e+00 : f32
        %cst_0 = arith.constant 0x7F800000 : f32
        %cst_1 = arith.constant 3.40282347E+38 : f32
        %cst_2 = arith.constant -3.40282347E+38 : f32
        %cst_3 = arith.constant -1.270000e+02 : f32
        %cst_4 = arith.constant 1.270000e+02 : f32
        %cst_5 = arith.constant 0xFF800000 : f32
        %c1 = arith.constant 1 : index
        %cst_6 = arith.constant 0.000000e+00 : f32
        %cst_7 = arith.constant 7.812500e-03 : f32
        %cst_8 = arith.constant 9.99999997E-7 : f32
        %cst_9 = arith.constant 0.00787401571 : f32
        %c0 = arith.constant 0 : index
        %c4096 = arith.constant 4096 : index
        %c4608 = arith.constant 4608 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
        %7 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
        %8 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(8) : i32
        %9 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(9) : i32
        %10 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(10) : i32
        %11 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(11) : i32
        %12 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(12) : i32
        %13 = arith.index_castui %0 : i32 to index
        %14 = arith.index_castui %1 : i32 to index
        %15 = arith.index_castui %2 : i32 to index
        %16 = arith.index_castui %3 : i32 to index
        %17 = arith.index_castui %4 : i32 to index
        %18 = arith.index_castui %5 : i32 to index
        %19 = arith.index_castui %6 : i32 to index
        %20 = arith.index_castui %7 : i32 to index
        %21 = arith.index_castui %8 : i32 to index
        %22 = arith.index_castui %9 : i32 to index
        %23 = arith.index_castui %10 : i32 to index
        %24 = arith.bitcast %11 : i32 to f32
        %25 = arith.bitcast %12 : i32 to f32
        %26:11 = util.assume.int 
            %13[<umin = 10304, umax = 10304, udiv = 10304>, <umin = 15488, umax = 15488, udiv = 15488>], 
            %14[<umin = 5120, umax = 5120, udiv = 5120>, <umin = 9216, umax = 9216, udiv = 9216>], 
            %15[<umin = 24576, umax = 24576, udiv = 24576>, <umin = 8192, umax = 8192, udiv = 8192>], 
            %16[<umin = 728064, umax = 728064, udiv = 728064>, <umin = 702464, umax = 702464, udiv = 702464>], 
            %17[<umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 10567680, umax = 10567680, udiv = 10567680>], 
            %18[<umin = 4210688, umax = 4210688, udiv = 4210688>, <umin = 8454144, umax = 8454144, udiv = 8454144>], 
            %19[<umin = 5184, umax = 5184, udiv = 5184>, <umin = 9280, umax = 9280, udiv = 9280>], 
            %20[<umin = 5248, umax = 5248, udiv = 5248>, <umin = 9344, umax = 9344, udiv = 9344>], 
            %21<umin = 0, umax = 129>, 
            %22<umin = 0, umax = 2064, udiv = 16>, 
            %23<umin = 0, umax = 2064>
          : index, index, index, index, index, index, index, index, index, index, index
        %27 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%26#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xi32>>
        %28 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%26#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xf32>>
        %29 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%26#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %30 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%26#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>>
        %31 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4096) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>>
        %32 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4608) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>>
        %33 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%26#4) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x130x128x16xi8>>
        %34 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>>
        %35 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%26#5) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x8x2064x16xi8>>
        %36 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%26#6) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %37 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%26#7) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048xi8>>
        %38 = iree_tensor_ext.dispatch.workload.ordinal %26#8, 0 : index
        %39 = iree_tensor_ext.dispatch.workload.ordinal %26#9, 1 : index
        %40 = iree_tensor_ext.dispatch.workload.ordinal %26#10, 2 : index
        %41 = iree_tensor_ext.dispatch.tensor.load %27, offsets = [0], sizes = [2048], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xi32>> -> tensor<2048xi32>
        %42 = iree_tensor_ext.dispatch.tensor.load %28, offsets = [0], sizes = [2048], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xf32>> -> tensor<2048xf32>
        %43 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %44 = iree_tensor_ext.dispatch.tensor.load %30, offsets = [0], sizes = [128], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>> -> tensor<128xf32>
        %45 = iree_tensor_ext.dispatch.tensor.load %31, offsets = [0], sizes = [128], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>> -> tensor<128xf32>
        %46 = iree_tensor_ext.dispatch.tensor.load %32, offsets = [0], sizes = [128], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>> -> tensor<128xf32>
        %47 = iree_tensor_ext.dispatch.tensor.load %34, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>> -> tensor<i64>
        %48 = util.assume.int %38<umin = 0, umax = 2048> : index
        %49 = util.assume.int %39<umin = 0, umax = 2048> : index
        %50 = util.assume.int %40<umin = 0, umax = 2048> : index
        %51 = tensor.empty() : tensor<2048xf32>
        %52 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%41, %42, %43 : tensor<2048xi32>, tensor<2048xf32>, tensor<f32>) outs(%51 : tensor<2048xf32>) {
        ^bb0(%in: i32, %in_17: f32, %in_18: f32, %out: f32):
          %94 = arith.sitofp %in : i32 to f32
          %95 = arith.mulf %94, %in_17 : f32
          %96 = arith.mulf %in_18, %cst_9 : f32
          %97 = arith.mulf %95, %96 : f32
          linalg.yield %97 : f32
        } -> tensor<2048xf32>
        %expanded = tensor.expand_shape %52 [[0, 1]] output_shape [16, 128] : tensor<2048xf32> into tensor<16x128xf32>
        %53 = tensor.empty() : tensor<16x128xf32>
        %54 = tensor.empty() : tensor<16xf32>
        %55 = linalg.fill ins(%cst_6 : f32) outs(%54 : tensor<16xf32>) -> tensor<16xf32>
        %56 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%expanded : tensor<16x128xf32>) outs(%55 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %94 = arith.mulf %in, %in : f32
          %95 = arith.addf %94, %out : f32
          linalg.yield %95 : f32
        } -> tensor<16xf32>
        %57 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%expanded, %56, %44 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%53 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_17: f32, %in_18: f32, %out: f32):
          %94 = arith.mulf %in_17, %cst_7 : f32
          %95 = arith.addf %94, %cst_8 : f32
          %96 = math.rsqrt %95 : f32
          %97 = arith.mulf %in, %96 : f32
          %98 = arith.mulf %97, %in_18 : f32
          linalg.yield %98 : f32
        } -> tensor<16x128xf32>
        %expanded_10 = tensor.expand_shape %57 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %58 = tensor.empty() : tensor<1x16x1x64x2x1xf32>
        %59 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%58 : tensor<1x16x1x64x2x1xf32>) {
        ^bb0(%out: f32):
          %94 = linalg.index 1 : index
          %95 = linalg.index 3 : index
          %96 = linalg.index 4 : index
          %97 = arith.subi %c1, %96 : index
          %extracted = tensor.extract %expanded_10[%c0, %94, %c0, %95, %97, %c0] : tensor<1x16x1x64x2x1xf32>
          %98 = arith.negf %extracted : f32
          %99 = arith.cmpi eq, %97, %c1 : index
          %100 = arith.select %99, %98, %extracted : f32
          linalg.yield %100 : f32
        } -> tensor<1x16x1x64x2x1xf32>
        %collapsed = tensor.collapse_shape %59 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x64x2x1xf32> into tensor<16x128xf32>
        %60 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%57, %45, %collapsed, %46 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>) outs(%53 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_17: f32, %in_18: f32, %in_19: f32, %out: f32):
          %94 = arith.mulf %in_18, %in_19 : f32
          %95 = arith.mulf %in, %in_17 : f32
          %96 = arith.addf %95, %94 : f32
          linalg.yield %96 : f32
        } -> tensor<16x128xf32>
        %61 = linalg.fill ins(%cst_5 : f32) outs(%54 : tensor<16xf32>) -> tensor<16xf32>
        %62 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%60 : tensor<16x128xf32>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %94 = math.absf %in : f32
          %95 = arith.maximumf %94, %out : f32
          linalg.yield %95 : f32
        } -> tensor<16xf32>
        %63 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%62 : tensor<16xf32>) outs(%54 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %94 = arith.mulf %in, %cst_9 : f32
          linalg.yield %94 : f32
        } -> tensor<16xf32>
        %expanded_11 = tensor.expand_shape %63 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %64 = tensor.empty() : tensor<16x128xi32>
        %65 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%60, %63 : tensor<16x128xf32>, tensor<16xf32>) outs(%64 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_17: f32, %out: i32):
          %94 = arith.divf %cst, %in_17 : f32
          %95 = arith.mulf %in, %94 : f32
          %96 = arith.cmpf une, %95, %95 : f32
          %97 = arith.select %96, %cst_6, %95 : f32
          %98 = arith.cmpf oeq, %97, %cst_0 : f32
          %99 = arith.select %98, %cst_1, %97 : f32
          %100 = arith.cmpf oeq, %99, %cst_5 : f32
          %101 = arith.select %100, %cst_2, %99 : f32
          %102 = math.roundeven %101 : f32
          %103 = arith.cmpf ult, %102, %cst_3 : f32
          %104 = arith.select %103, %cst_3, %102 : f32
          %105 = arith.cmpf ugt, %104, %cst_4 : f32
          %106 = arith.select %105, %cst_4, %104 : f32
          %107 = arith.fptosi %106 : f32 to i8
          %108 = arith.extsi %107 : i8 to i32
          linalg.yield %108 : i32
        } -> tensor<16x128xi32>
        %expanded_12 = tensor.expand_shape %65 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %66 = tensor.empty(%48) : tensor<8x2x?x16xf32>
        %67 = tensor.empty(%48) : tensor<8x2x?x16xi32>
        %68 = tensor.empty(%48) : tensor<8x?x128x16xi32>
        %69 = iree_tensor_ext.dispatch.tensor.load %33, offsets = [0, 1, 0, 0], sizes = [8, %48, 128, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x130x128x16xi8>> -> tensor<8x?x128x16xi8>
        %70 = linalg.fill ins(%c0_i32 : i32) outs(%67 : tensor<8x2x?x16xi32>) -> tensor<8x2x?x16xi32>
        %71 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%69 : tensor<8x?x128x16xi8>) outs(%68 : tensor<8x?x128x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %94 = arith.extsi %in : i8 to i32
          linalg.yield %94 : i32
        } -> tensor<8x?x128x16xi32>
        %72 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%expanded_12, %71 : tensor<8x2x128xi32>, tensor<8x?x128x16xi32>) outs(%70 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_17: i32, %out: i32):
          %94 = arith.muli %in, %in_17 : i32
          %95 = arith.addi %94, %out : i32
          linalg.yield %95 : i32
        } -> tensor<8x2x?x16xi32>
        %73 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%72, %expanded_11 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%66 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_17: f32, %out: f32):
          %94 = arith.sitofp %in : i32 to f32
          %95 = arith.mulf %94, %in_17 : f32
          %96 = arith.mulf %95, %24 : f32
          linalg.yield %96 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_13 = tensor.collapse_shape %73 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %74 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%47, %collapsed_13 : tensor<i64>, tensor<16x?xf32>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_17: f32, %out: f32):
          %94 = linalg.index 1 : index
          %95 = arith.index_cast %94 : index to i64
          %96 = arith.cmpi sle, %95, %in : i64
          %97 = arith.select %96, %in_17, %cst_5 : f32
          %98 = arith.maximumf %97, %out : f32
          linalg.yield %98 : f32
        } -> tensor<16xf32>
        %75 = tensor.empty(%49) : tensor<16x?xi8>
        %76 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%47, %collapsed_13, %74 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%75 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_17: f32, %in_18: f32, %out: i8):
          %94 = linalg.index 1 : index
          %95 = arith.remsi %94, %c16 : index
          %96 = arith.divsi %94, %c16 : index
          %97 = arith.subf %in_17, %in_18 : f32
          %98 = math.exp %97 : f32
          %99 = arith.muli %96, %c16 overflow<nsw> : index
          %100 = arith.addi %95, %99 : index
          %101 = arith.index_cast %100 : index to i64
          %102 = arith.cmpi sle, %101, %in : i64
          %103 = arith.select %102, %98, %cst_6 : f32
          %104 = arith.mulf %103, %cst_4 : f32
          %105 = arith.cmpf une, %104, %104 : f32
          %106 = arith.select %105, %cst_6, %104 : f32
          %107 = arith.cmpf oeq, %106, %cst_0 : f32
          %108 = arith.select %107, %cst_1, %106 : f32
          %109 = arith.cmpf oeq, %108, %cst_5 : f32
          %110 = arith.select %109, %cst_2, %108 : f32
          %111 = math.roundeven %110 : f32
          %112 = arith.cmpf ult, %111, %cst_3 : f32
          %113 = arith.select %112, %cst_3, %111 : f32
          %114 = arith.cmpf ugt, %113, %cst_4 : f32
          %115 = arith.select %114, %cst_4, %113 : f32
          %116 = arith.fptosi %115 : f32 to i8
          linalg.yield %116 : i8
        } -> tensor<16x?xi8>
        %77 = arith.muli %48, %c16 overflow<nsw> : index
        %expanded_14 = tensor.expand_shape %76 [[0, 1], [2]] output_shape [8, 2, %77] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %78 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%76 : tensor<16x?xi8>) outs(%55 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %94 = arith.sitofp %in : i8 to f32
          %95 = arith.addf %94, %out : f32
          linalg.yield %95 : f32
        } -> tensor<16xf32>
        %expanded_15 = tensor.expand_shape %78 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %79 = tensor.empty() : tensor<8x2x8x16xf32>
        %80 = tensor.empty() : tensor<8x2x8x16xi32>
        %81 = tensor.empty(%50) : tensor<8x8x?x16xi32>
        %82 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 0, 0, 0], sizes = [8, 8, %50, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x8x2064x16xi8>> -> tensor<8x8x?x16xi8>
        %83 = tensor.empty(%49) : tensor<8x2x?xi32>
        %84 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%82 : tensor<8x8x?x16xi8>) outs(%81 : tensor<8x8x?x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %94 = arith.extsi %in : i8 to i32
          linalg.yield %94 : i32
        } -> tensor<8x8x?x16xi32>
        %85 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_14 : tensor<8x2x?xi8>) outs(%83 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %94 = arith.extsi %in : i8 to i32
          linalg.yield %94 : i32
        } -> tensor<8x2x?xi32>
        %86 = linalg.fill ins(%c0_i32 : i32) outs(%80 : tensor<8x2x8x16xi32>) -> tensor<8x2x8x16xi32>
        %87 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%85, %84 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%86 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_17: i32, %out: i32):
          %94 = arith.muli %in, %in_17 : i32
          %95 = arith.addi %94, %out : i32
          linalg.yield %95 : i32
        } -> tensor<8x2x8x16xi32>
        %88 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%87, %expanded_15 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%79 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_17: f32, %out: f32):
          %94 = arith.divf %cst, %in_17 : f32
          %95 = arith.mulf %94, %cst_4 : f32
          %96 = arith.sitofp %in : i32 to f32
          %97 = arith.mulf %96, %95 : f32
          %98 = arith.mulf %97, %25 : f32
          linalg.yield %98 : f32
        } -> tensor<8x2x8x16xf32>
        %collapsed_16 = tensor.collapse_shape %88 [[0, 1, 2, 3]] : tensor<8x2x8x16xf32> into tensor<2048xf32>
        %89 = tensor.empty() : tensor<f32>
        %90 = linalg.fill ins(%cst_5 : f32) outs(%89 : tensor<f32>) -> tensor<f32>
        %91 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%collapsed_16 : tensor<2048xf32>) outs(%90 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %94 = math.absf %in : f32
          %95 = arith.maximumf %94, %out : f32
          linalg.yield %95 : f32
        } -> tensor<f32>
        %92 = tensor.empty() : tensor<2048xi8>
        %93 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed_16, %91 : tensor<2048xf32>, tensor<f32>) outs(%92 : tensor<2048xi8>) {
        ^bb0(%in: f32, %in_17: f32, %out: i8):
          %94 = arith.mulf %in_17, %cst_9 : f32
          %95 = arith.divf %cst, %94 : f32
          %96 = arith.mulf %in, %95 : f32
          %97 = arith.cmpf une, %96, %96 : f32
          %98 = arith.select %97, %cst_6, %96 : f32
          %99 = arith.cmpf oeq, %98, %cst_0 : f32
          %100 = arith.select %99, %cst_1, %98 : f32
          %101 = arith.cmpf oeq, %100, %cst_5 : f32
          %102 = arith.select %101, %cst_2, %100 : f32
          %103 = math.roundeven %102 : f32
          %104 = arith.cmpf ult, %103, %cst_3 : f32
          %105 = arith.select %104, %cst_3, %103 : f32
          %106 = arith.cmpf ugt, %105, %cst_4 : f32
          %107 = arith.select %106, %cst_4, %105 : f32
          %108 = arith.fptosi %107 : f32 to i8
          linalg.yield %108 : i8
        } -> tensor<2048xi8>
        iree_tensor_ext.dispatch.tensor.store %91, %36, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        iree_tensor_ext.dispatch.tensor.store %93, %37, offsets = [0], sizes = [2048], strides = [1] : tensor<2048xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048xi8>>
        return
      }
    }
  }
}
