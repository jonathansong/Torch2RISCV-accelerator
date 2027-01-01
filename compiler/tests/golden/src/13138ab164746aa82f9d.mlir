hal.executable public @main$async_dispatch_14 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 64 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_14_matmul_like_8x2xDx16x64_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2, %arg3)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_14_matmul_like_8x2xDx16x64_i32() {
        %c16 = arith.constant 16 : index
        %cst = arith.constant 1.000000e+00 : f32
        %cst_0 = arith.constant 0.000000e+00 : f32
        %cst_1 = arith.constant 0x7F800000 : f32
        %cst_2 = arith.constant 3.40282347E+38 : f32
        %cst_3 = arith.constant 0xFF800000 : f32
        %cst_4 = arith.constant -3.40282347E+38 : f32
        %cst_5 = arith.constant -1.270000e+02 : f32
        %cst_6 = arith.constant 1.270000e+02 : f32
        %c1 = arith.constant 1 : index
        %cst_7 = arith.constant 0.00787401571 : f32
        %c0 = arith.constant 0 : index
        %c4096 = arith.constant 4096 : index
        %c4352 = arith.constant 4352 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
        %7 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
        %8 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(8) : i32
        %9 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(9) : i32
        %10 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(10) : i32
        %11 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(11) : i32
        %12 = arith.index_castui %0 : i32 to index
        %13 = arith.index_castui %1 : i32 to index
        %14 = arith.index_castui %2 : i32 to index
        %15 = arith.index_castui %3 : i32 to index
        %16 = arith.index_castui %4 : i32 to index
        %17 = arith.index_castui %5 : i32 to index
        %18 = arith.index_castui %6 : i32 to index
        %19 = arith.index_castui %7 : i32 to index
        %20 = arith.index_castui %8 : i32 to index
        %21 = arith.index_castui %9 : i32 to index
        %22 = arith.bitcast %10 : i32 to f32
        %23 = arith.bitcast %11 : i32 to f32
        %24:10 = util.assume.int 
            %12[<umin = 4672, umax = 4672, udiv = 4672>, <umin = 4608, umax = 4608, udiv = 4608>], 
            %13[<umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>], 
            %14[<umin = 12544, umax = 12544, udiv = 12544>, <umin = 4224, umax = 4224, udiv = 4224>], 
            %15[<umin = 114688, umax = 114688, udiv = 114688>, <umin = 237568, umax = 237568, udiv = 237568>], 
            %16[<umin = 73728, umax = 73728, udiv = 73728>, <umin = 196608, umax = 196608, udiv = 196608>], 
            %17[<umin = 8768, umax = 8768, udiv = 8768>, <umin = 64, umax = 64, udiv = 64>], 
            %18[<umin = 8832, umax = 8832, udiv = 8832>, <umin = 128, umax = 128, udiv = 128>], 
            %19<umin = 0, umax = 9>, 
            %20<umin = 0, umax = 144, udiv = 16>, 
            %21<umin = 0, umax = 80>
          : index, index, index, index, index, index, index, index, index, index
        %25 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%24#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi32>>
        %26 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%24#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>>
        %27 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%24#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %28 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4096) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %29 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4352) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %30 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%24#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x10x64x16xi8>>
        %31 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>>
        %32 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%24#4) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x80x16xi8>>
        %33 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%24#5) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %34 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%24#6) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xi8>>
        %35 = iree_tensor_ext.dispatch.workload.ordinal %24#7, 0 : index
        %36 = iree_tensor_ext.dispatch.workload.ordinal %24#8, 1 : index
        %37 = iree_tensor_ext.dispatch.workload.ordinal %24#9, 2 : index
        %38 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi32>> -> tensor<1024xi32>
        %39 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>> -> tensor<1024xf32>
        %40 = iree_tensor_ext.dispatch.tensor.load %27, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %41 = iree_tensor_ext.dispatch.tensor.load %28, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %42 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %43 = iree_tensor_ext.dispatch.tensor.load %31, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>> -> tensor<i64>
        %44 = util.assume.int %35<umin = 0, umax = 64> : index
        %45 = util.assume.int %36<umin = 0, umax = 64> : index
        %46 = util.assume.int %37<umin = 0, umax = 64> : index
        %47 = tensor.empty() : tensor<1024xf32>
        %48 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%38, %39, %40 : tensor<1024xi32>, tensor<1024xf32>, tensor<f32>) outs(%47 : tensor<1024xf32>) {
        ^bb0(%in: i32, %in_15: f32, %in_16: f32, %out: f32):
          %88 = arith.sitofp %in : i32 to f32
          %89 = arith.mulf %88, %in_15 : f32
          %90 = arith.mulf %in_16, %cst_7 : f32
          %91 = arith.mulf %89, %90 : f32
          linalg.yield %91 : f32
        } -> tensor<1024xf32>
        %expanded = tensor.expand_shape %48 [[0, 1, 2, 3, 4, 5]] output_shape [1, 16, 1, 32, 2, 1] : tensor<1024xf32> into tensor<1x16x1x32x2x1xf32>
        %49 = tensor.empty() : tensor<1x16x1x32x2x1xf32>
        %50 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%49 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %88 = linalg.index 1 : index
          %89 = linalg.index 3 : index
          %90 = linalg.index 4 : index
          %91 = arith.subi %c1, %90 : index
          %extracted = tensor.extract %expanded[%c0, %88, %c0, %89, %91, %c0] : tensor<1x16x1x32x2x1xf32>
          %92 = arith.negf %extracted : f32
          %93 = arith.cmpi eq, %91, %c1 : index
          %94 = arith.select %93, %92, %extracted : f32
          linalg.yield %94 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed = tensor.collapse_shape %50 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_8 = tensor.expand_shape %48 [[0, 1]] output_shape [16, 64] : tensor<1024xf32> into tensor<16x64xf32>
        %51 = tensor.empty() : tensor<16xf32>
        %52 = linalg.fill ins(%cst_3 : f32) outs(%51 : tensor<16xf32>) -> tensor<16xf32>
        %53 = tensor.empty() : tensor<16x64xf32>
        %54 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%expanded_8, %41, %collapsed, %42 : tensor<16x64xf32>, tensor<64xf32>, tensor<16x64xf32>, tensor<64xf32>) outs(%53 : tensor<16x64xf32>) {
        ^bb0(%in: f32, %in_15: f32, %in_16: f32, %in_17: f32, %out: f32):
          %88 = arith.mulf %in_16, %in_17 : f32
          %89 = arith.mulf %in, %in_15 : f32
          %90 = arith.addf %89, %88 : f32
          linalg.yield %90 : f32
        } -> tensor<16x64xf32>
        %55 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%54 : tensor<16x64xf32>) outs(%52 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %88 = math.absf %in : f32
          %89 = arith.maximumf %88, %out : f32
          linalg.yield %89 : f32
        } -> tensor<16xf32>
        %56 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%55 : tensor<16xf32>) outs(%51 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %88 = arith.mulf %in, %cst_7 : f32
          linalg.yield %88 : f32
        } -> tensor<16xf32>
        %57 = tensor.empty() : tensor<16x64xi32>
        %58 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%54, %56 : tensor<16x64xf32>, tensor<16xf32>) outs(%57 : tensor<16x64xi32>) {
        ^bb0(%in: f32, %in_15: f32, %out: i32):
          %88 = arith.divf %cst, %in_15 : f32
          %89 = arith.mulf %in, %88 : f32
          %90 = arith.cmpf une, %89, %89 : f32
          %91 = arith.select %90, %cst_0, %89 : f32
          %92 = arith.cmpf oeq, %91, %cst_1 : f32
          %93 = arith.select %92, %cst_2, %91 : f32
          %94 = arith.cmpf oeq, %93, %cst_3 : f32
          %95 = arith.select %94, %cst_4, %93 : f32
          %96 = math.roundeven %95 : f32
          %97 = arith.cmpf ult, %96, %cst_5 : f32
          %98 = arith.select %97, %cst_5, %96 : f32
          %99 = arith.cmpf ugt, %98, %cst_6 : f32
          %100 = arith.select %99, %cst_6, %98 : f32
          %101 = arith.fptosi %100 : f32 to i8
          %102 = arith.extsi %101 : i8 to i32
          linalg.yield %102 : i32
        } -> tensor<16x64xi32>
        %expanded_9 = tensor.expand_shape %56 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %expanded_10 = tensor.expand_shape %58 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xi32> into tensor<8x2x64xi32>
        %59 = tensor.empty(%44) : tensor<8x2x?x16xf32>
        %60 = tensor.empty(%44) : tensor<8x2x?x16xi32>
        %61 = tensor.empty(%44) : tensor<8x?x64x16xi32>
        %62 = iree_tensor_ext.dispatch.tensor.load %30, offsets = [0, 1, 0, 0], sizes = [8, %44, 64, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x10x64x16xi8>> -> tensor<8x?x64x16xi8>
        %63 = linalg.fill ins(%c0_i32 : i32) outs(%60 : tensor<8x2x?x16xi32>) -> tensor<8x2x?x16xi32>
        %64 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%62 : tensor<8x?x64x16xi8>) outs(%61 : tensor<8x?x64x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %88 = arith.extsi %in : i8 to i32
          linalg.yield %88 : i32
        } -> tensor<8x?x64x16xi32>
        %65 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%expanded_10, %64 : tensor<8x2x64xi32>, tensor<8x?x64x16xi32>) outs(%63 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i32, %in_15: i32, %out: i32):
          %88 = arith.muli %in, %in_15 : i32
          %89 = arith.addi %88, %out : i32
          linalg.yield %89 : i32
        } -> tensor<8x2x?x16xi32>
        %66 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%65, %expanded_9 : tensor<8x2x?x16xi32>, tensor<8x2xf32>) outs(%59 : tensor<8x2x?x16xf32>) {
        ^bb0(%in: i32, %in_15: f32, %out: f32):
          %88 = arith.sitofp %in : i32 to f32
          %89 = arith.mulf %88, %in_15 : f32
          %90 = arith.mulf %89, %22 : f32
          linalg.yield %90 : f32
        } -> tensor<8x2x?x16xf32>
        %collapsed_11 = tensor.collapse_shape %66 [[0, 1], [2, 3]] : tensor<8x2x?x16xf32> into tensor<16x?xf32>
        %67 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%43, %collapsed_11 : tensor<i64>, tensor<16x?xf32>) outs(%52 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_15: f32, %out: f32):
          %88 = linalg.index 1 : index
          %89 = arith.index_cast %88 : index to i64
          %90 = arith.cmpi sle, %89, %in : i64
          %91 = arith.select %90, %in_15, %cst_3 : f32
          %92 = arith.maximumf %91, %out : f32
          linalg.yield %92 : f32
        } -> tensor<16xf32>
        %68 = tensor.empty(%45) : tensor<16x?xi8>
        %69 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%43, %collapsed_11, %67 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%68 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_15: f32, %in_16: f32, %out: i8):
          %88 = linalg.index 1 : index
          %89 = arith.remsi %88, %c16 : index
          %90 = arith.divsi %88, %c16 : index
          %91 = arith.subf %in_15, %in_16 : f32
          %92 = math.exp %91 : f32
          %93 = arith.muli %90, %c16 overflow<nsw> : index
          %94 = arith.addi %89, %93 : index
          %95 = arith.index_cast %94 : index to i64
          %96 = arith.cmpi sle, %95, %in : i64
          %97 = arith.select %96, %92, %cst_0 : f32
          %98 = arith.mulf %97, %cst_6 : f32
          %99 = arith.cmpf une, %98, %98 : f32
          %100 = arith.select %99, %cst_0, %98 : f32
          %101 = arith.cmpf oeq, %100, %cst_1 : f32
          %102 = arith.select %101, %cst_2, %100 : f32
          %103 = arith.cmpf oeq, %102, %cst_3 : f32
          %104 = arith.select %103, %cst_4, %102 : f32
          %105 = math.roundeven %104 : f32
          %106 = arith.cmpf ult, %105, %cst_5 : f32
          %107 = arith.select %106, %cst_5, %105 : f32
          %108 = arith.cmpf ugt, %107, %cst_6 : f32
          %109 = arith.select %108, %cst_6, %107 : f32
          %110 = arith.fptosi %109 : f32 to i8
          linalg.yield %110 : i8
        } -> tensor<16x?xi8>
        %70 = arith.muli %44, %c16 overflow<nsw> : index
        %expanded_12 = tensor.expand_shape %69 [[0, 1], [2]] output_shape [8, 2, %70] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %71 = linalg.fill ins(%cst_0 : f32) outs(%51 : tensor<16xf32>) -> tensor<16xf32>
        %72 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%69 : tensor<16x?xi8>) outs(%71 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %88 = arith.sitofp %in : i8 to f32
          %89 = arith.addf %88, %out : f32
          linalg.yield %89 : f32
        } -> tensor<16xf32>
        %expanded_13 = tensor.expand_shape %72 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %73 = tensor.empty() : tensor<8x2x4x16xf32>
        %74 = tensor.empty() : tensor<8x2x4x16xi32>
        %75 = tensor.empty(%46) : tensor<8x4x?x16xi32>
        %76 = iree_tensor_ext.dispatch.tensor.load %32, offsets = [0, 0, 0, 0], sizes = [8, 4, %46, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x80x16xi8>> -> tensor<8x4x?x16xi8>
        %77 = tensor.empty(%45) : tensor<8x2x?xi32>
        %78 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%76 : tensor<8x4x?x16xi8>) outs(%75 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %88 = arith.extsi %in : i8 to i32
          linalg.yield %88 : i32
        } -> tensor<8x4x?x16xi32>
        %79 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_12 : tensor<8x2x?xi8>) outs(%77 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %88 = arith.extsi %in : i8 to i32
          linalg.yield %88 : i32
        } -> tensor<8x2x?xi32>
        %80 = linalg.fill ins(%c0_i32 : i32) outs(%74 : tensor<8x2x4x16xi32>) -> tensor<8x2x4x16xi32>
        %81 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%79, %78 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%80 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_15: i32, %out: i32):
          %88 = arith.muli %in, %in_15 : i32
          %89 = arith.addi %88, %out : i32
          linalg.yield %89 : i32
        } -> tensor<8x2x4x16xi32>
        %82 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%81, %expanded_13 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%73 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_15: f32, %out: f32):
          %88 = arith.divf %cst, %in_15 : f32
          %89 = arith.mulf %88, %cst_6 : f32
          %90 = arith.sitofp %in : i32 to f32
          %91 = arith.mulf %90, %89 : f32
          %92 = arith.mulf %91, %23 : f32
          linalg.yield %92 : f32
        } -> tensor<8x2x4x16xf32>
        %collapsed_14 = tensor.collapse_shape %82 [[0, 1, 2, 3]] : tensor<8x2x4x16xf32> into tensor<1024xf32>
        %83 = tensor.empty() : tensor<f32>
        %84 = linalg.fill ins(%cst_3 : f32) outs(%83 : tensor<f32>) -> tensor<f32>
        %85 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%collapsed_14 : tensor<1024xf32>) outs(%84 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %88 = math.absf %in : f32
          %89 = arith.maximumf %88, %out : f32
          linalg.yield %89 : f32
        } -> tensor<f32>
        %86 = tensor.empty() : tensor<1024xi8>
        %87 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed_14, %85 : tensor<1024xf32>, tensor<f32>) outs(%86 : tensor<1024xi8>) {
        ^bb0(%in: f32, %in_15: f32, %out: i8):
          %88 = arith.mulf %in_15, %cst_7 : f32
          %89 = arith.divf %cst, %88 : f32
          %90 = arith.mulf %in, %89 : f32
          %91 = arith.cmpf une, %90, %90 : f32
          %92 = arith.select %91, %cst_0, %90 : f32
          %93 = arith.cmpf oeq, %92, %cst_1 : f32
          %94 = arith.select %93, %cst_2, %92 : f32
          %95 = arith.cmpf oeq, %94, %cst_3 : f32
          %96 = arith.select %95, %cst_4, %94 : f32
          %97 = math.roundeven %96 : f32
          %98 = arith.cmpf ult, %97, %cst_5 : f32
          %99 = arith.select %98, %cst_5, %97 : f32
          %100 = arith.cmpf ugt, %99, %cst_6 : f32
          %101 = arith.select %100, %cst_6, %99 : f32
          %102 = arith.fptosi %101 : f32 to i8
          linalg.yield %102 : i8
        } -> tensor<1024xi8>
        iree_tensor_ext.dispatch.tensor.store %85, %33, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        iree_tensor_ext.dispatch.tensor.store %87, %34, offsets = [0], sizes = [1024], strides = [1] : tensor<1024xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xi8>>
        return
      }
    }
  }
}
