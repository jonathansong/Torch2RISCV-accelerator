hal.executable public @decode2$async_dispatch_27 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @decode2$async_dispatch_27_matmul_like_2x96x16x576_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @decode2$async_dispatch_27_matmul_like_2x96x16x576_i8xi8xi32() {
        %cst = arith.constant 1.270000e+02 : f32
        %cst_0 = arith.constant -1.270000e+02 : f32
        %cst_1 = arith.constant -3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 0.000000e+00 : f32
        %cst_6 = arith.constant 0.00787401571 : f32
        %cst_7 = arith.constant 1.000000e+00 : f32
        %c0 = arith.constant 0 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = arith.index_castui %0 : i32 to index
        %7 = arith.index_castui %1 : i32 to index
        %8 = arith.index_castui %2 : i32 to index
        %9 = arith.index_castui %3 : i32 to index
        %10 = arith.index_castui %4 : i32 to index
        %11 = arith.index_castui %5 : i32 to index
        %12:6 = util.assume.int 
            %6[<umin = 9792, umax = 9792, udiv = 9792>, <umin = 64, umax = 64, udiv = 64>], 
            %7[<umin = 9728, umax = 9728, udiv = 9728>, <umin = 0, umax = 0>], 
            %8[<umin = 243456, umax = 243456, udiv = 243456>, <umin = 231168, umax = 231168, udiv = 231168>], 
            %9[<umin = 237312, umax = 237312, udiv = 237312>, <umin = 225024, umax = 225024, udiv = 225024>], 
            %10[<umin = 4608, umax = 4608, udiv = 4608>, <umin = 5824, umax = 5824, udiv = 5824>], 
            %11[<umin = 7680, umax = 7680, udiv = 7680>, <umin = 8896, umax = 8896, udiv = 8896>]
          : index, index, index, index, index, index
        %13 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x576xi8>>
        %14 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<96x576x16xi8>>
        %15 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<96x576x16xi8>>
        %16 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%12#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1536xf32>>
        %17 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2xf32>>
        %18 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%12#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1536xf32>>
        %19 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%12#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2x1536xi8>>
        %20 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%12#5) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2xf32>>
        %21 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0, 0], sizes = [2, 576], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x576xi8>> -> tensor<2x576xi8>
        %22 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0, 0, 0], sizes = [96, 576, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<96x576x16xi8>> -> tensor<96x576x16xi8>
        %23 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [0, 0, 0], sizes = [96, 576, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<96x576x16xi8>> -> tensor<96x576x16xi8>
        %24 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [0], sizes = [1536], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1536xf32>> -> tensor<1536xf32>
        %25 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [0], sizes = [2], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2xf32>> -> tensor<2xf32>
        %26 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [0], sizes = [1536], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1536xf32>> -> tensor<1536xf32>
        %27 = tensor.empty() : tensor<2x1536xi8>
        %28 = tensor.empty() : tensor<2xf32>
        %29 = linalg.fill ins(%cst_2 : f32) outs(%28 : tensor<2xf32>) -> tensor<2xf32>
        %30 = tensor.empty() : tensor<2x1536xf32>
        %31 = tensor.empty() : tensor<2x96x16xi32>
        %32 = linalg.fill ins(%c0_i32 : i32) outs(%31 : tensor<2x96x16xi32>) -> tensor<2x96x16xi32>
        %33 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%21, %22 : tensor<2x576xi8>, tensor<96x576x16xi8>) outs(%32 : tensor<2x96x16xi32>) {
        ^bb0(%in: i8, %in_9: i8, %out: i32):
          %39 = arith.extsi %in : i8 to i32
          %40 = arith.extsi %in_9 : i8 to i32
          %41 = arith.muli %39, %40 : i32
          %42 = arith.addi %out, %41 : i32
          linalg.yield %42 : i32
        } -> tensor<2x96x16xi32>
        %collapsed = tensor.collapse_shape %33 [[0], [1, 2]] : tensor<2x96x16xi32> into tensor<2x1536xi32>
        %34 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%21, %23 : tensor<2x576xi8>, tensor<96x576x16xi8>) outs(%32 : tensor<2x96x16xi32>) {
        ^bb0(%in: i8, %in_9: i8, %out: i32):
          %39 = arith.extsi %in : i8 to i32
          %40 = arith.extsi %in_9 : i8 to i32
          %41 = arith.muli %39, %40 : i32
          %42 = arith.addi %out, %41 : i32
          linalg.yield %42 : i32
        } -> tensor<2x96x16xi32>
        %collapsed_8 = tensor.collapse_shape %34 [[0], [1, 2]] : tensor<2x96x16xi32> into tensor<2x1536xi32>
        %35 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed, %24, %25, %collapsed_8, %26 : tensor<2x1536xi32>, tensor<1536xf32>, tensor<2xf32>, tensor<2x1536xi32>, tensor<1536xf32>) outs(%30 : tensor<2x1536xf32>) {
        ^bb0(%in: i32, %in_9: f32, %in_10: f32, %in_11: i32, %in_12: f32, %out: f32):
          %39 = arith.sitofp %in : i32 to f32
          %40 = arith.mulf %39, %in_9 : f32
          %41 = arith.mulf %40, %in_10 : f32
          %42 = arith.negf %41 : f32
          %43 = math.exp %42 : f32
          %44 = arith.addf %43, %cst_7 : f32
          %45 = arith.divf %cst_7, %44 : f32
          %46 = arith.sitofp %in_11 : i32 to f32
          %47 = arith.mulf %46, %in_12 : f32
          %48 = arith.mulf %47, %in_10 : f32
          %49 = arith.mulf %45, %41 : f32
          %50 = arith.mulf %49, %48 : f32
          linalg.yield %50 : f32
        } -> tensor<2x1536xf32>
        %36 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%35 : tensor<2x1536xf32>) outs(%29 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %39 = math.absf %in : f32
          %40 = arith.maximumf %39, %out : f32
          linalg.yield %40 : f32
        } -> tensor<2xf32>
        %37 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%36 : tensor<2xf32>) outs(%28 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %39 = arith.mulf %in, %cst_6 : f32
          linalg.yield %39 : f32
        } -> tensor<2xf32>
        %38 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%35, %37 : tensor<2x1536xf32>, tensor<2xf32>) outs(%27 : tensor<2x1536xi8>) {
        ^bb0(%in: f32, %in_9: f32, %out: i8):
          %39 = arith.divf %cst_7, %in_9 : f32
          %40 = arith.mulf %in, %39 : f32
          %41 = arith.cmpf une, %40, %40 : f32
          %42 = arith.select %41, %cst_5, %40 : f32
          %43 = arith.cmpf oeq, %42, %cst_4 : f32
          %44 = arith.select %43, %cst_3, %42 : f32
          %45 = arith.cmpf oeq, %44, %cst_2 : f32
          %46 = arith.select %45, %cst_1, %44 : f32
          %47 = math.roundeven %46 : f32
          %48 = arith.cmpf ult, %47, %cst_0 : f32
          %49 = arith.select %48, %cst_0, %47 : f32
          %50 = arith.cmpf ugt, %49, %cst : f32
          %51 = arith.select %50, %cst, %49 : f32
          %52 = arith.fptosi %51 : f32 to i8
          linalg.yield %52 : i8
        } -> tensor<2x1536xi8>
        iree_tensor_ext.dispatch.tensor.store %38, %19, offsets = [0, 0], sizes = [2, 1536], strides = [1, 1] : tensor<2x1536xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2x1536xi8>>
        iree_tensor_ext.dispatch.tensor.store %37, %20, offsets = [0], sizes = [2], strides = [1] : tensor<2xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2xf32>>
        return
      }
    }
  }
}
