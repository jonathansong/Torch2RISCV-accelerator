hal.executable public @main$async_dispatch_13 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 64 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_13_matmul_like_8x2x4x16xD_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2, %arg3)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_13_matmul_like_8x2x4x16xD_i32() {
        %c32_i64 = arith.constant 32 : i64
        %c0_i64 = arith.constant 0 : i64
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
        %20 = arith.extui %7 : i32 to i64
        %21 = arith.extui %8 : i32 to i64
        %22 = arith.shli %21, %c32_i64 : i64
        %23 = arith.ori %20, %22 : i64
        %24 = arith.index_castui %23 : i64 to index
        %25 = arith.index_castui %9 : i32 to index
        %26 = arith.bitcast %10 : i32 to f32
        %27 = arith.bitcast %11 : i32 to f32
        %28 = arith.index_castui %12 : i32 to index
        %29:10 = util.assume.int 
            %13[<umin = 4672, umax = 4672, udiv = 4672>, <umin = 4608, umax = 4608, udiv = 4608>], 
            %14[<umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>], 
            %15[<umin = 12544, umax = 12544, udiv = 12544>, <umin = 4224, umax = 4224, udiv = 4224>], 
            %16[<umin = 65536, umax = 65536, udiv = 65536>, <umin = 106496, umax = 106496, udiv = 106496>], 
            %17[<umin = 8768, umax = 8768, udiv = 8768>, <umin = 64, umax = 64, udiv = 64>], 
            %18[<umin = 8832, umax = 8832, udiv = 8832>, <umin = 128, umax = 128, udiv = 128>], 
            %19[<umin = 0, umax = 128>, <umin = 0, umax = 64>], 
            %24<umin = 0, umax = 9007199254740991>, 
            %25<umin = 0, umax = 80>, 
            %28[<umin = 0, umax = 0>, <umin = 64, umax = 64, udiv = 64>]
          : index, index, index, index, index, index, index, index, index, index
        %30 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%29#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi32>>
        %31 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%29#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>>
        %32 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%29#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %33 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4096) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %34 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4352) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %35 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x8x64xi8>>
        %36 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>>
        %37 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%29#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x80x16xi8>>
        %38 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%29#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %39 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%29#5) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xi8>>
        %40 = iree_tensor_ext.dispatch.workload.ordinal %29#6, 0 : index
        %41 = iree_tensor_ext.dispatch.workload.ordinal %29#7, 1 : index
        %42 = iree_tensor_ext.dispatch.workload.ordinal %29#8, 2 : index
        %43 = iree_tensor_ext.dispatch.tensor.load %30, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi32>> -> tensor<1024xi32>
        %44 = iree_tensor_ext.dispatch.tensor.load %31, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>> -> tensor<1024xf32>
        %45 = iree_tensor_ext.dispatch.tensor.load %32, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %46 = iree_tensor_ext.dispatch.tensor.load %33, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %47 = iree_tensor_ext.dispatch.tensor.load %34, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %48 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>> -> tensor<i64>
        %49 = util.assume.int %40<umin = 0, umax = 64> : index
        %50 = util.assume.int %41<umin = 0, umax = 64> : index
        %51 = util.assume.int %42<umin = 0, umax = 64> : index
        %52 = tensor.empty() : tensor<1024xf32>
        %53 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%43, %44, %45 : tensor<1024xi32>, tensor<1024xf32>, tensor<f32>) outs(%52 : tensor<1024xf32>) {
        ^bb0(%in: i32, %in_15: f32, %in_16: f32, %out: f32):
          %92 = arith.sitofp %in : i32 to f32
          %93 = arith.mulf %92, %in_15 : f32
          %94 = arith.mulf %in_16, %cst_7 : f32
          %95 = arith.mulf %93, %94 : f32
          linalg.yield %95 : f32
        } -> tensor<1024xf32>
        %expanded = tensor.expand_shape %53 [[0, 1, 2, 3, 4, 5]] output_shape [1, 16, 1, 32, 2, 1] : tensor<1024xf32> into tensor<1x16x1x32x2x1xf32>
        %54 = tensor.empty() : tensor<1x16x1x32x2x1xf32>
        %55 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%54 : tensor<1x16x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %92 = linalg.index 1 : index
          %93 = linalg.index 3 : index
          %94 = linalg.index 4 : index
          %95 = arith.subi %c1, %94 : index
          %extracted = tensor.extract %expanded[%c0, %92, %c0, %93, %95, %c0] : tensor<1x16x1x32x2x1xf32>
          %96 = arith.negf %extracted : f32
          %97 = arith.cmpi eq, %95, %c1 : index
          %98 = arith.select %97, %96, %extracted : f32
          linalg.yield %98 : f32
        } -> tensor<1x16x1x32x2x1xf32>
        %collapsed = tensor.collapse_shape %55 [[0, 1, 2], [3, 4, 5]] : tensor<1x16x1x32x2x1xf32> into tensor<16x64xf32>
        %expanded_8 = tensor.expand_shape %53 [[0, 1]] output_shape [16, 64] : tensor<1024xf32> into tensor<16x64xf32>
        %56 = tensor.empty() : tensor<16xf32>
        %57 = linalg.fill ins(%cst_3 : f32) outs(%56 : tensor<16xf32>) -> tensor<16xf32>
        %58 = tensor.empty() : tensor<16x64xf32>
        %59 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%expanded_8, %46, %collapsed, %47 : tensor<16x64xf32>, tensor<64xf32>, tensor<16x64xf32>, tensor<64xf32>) outs(%58 : tensor<16x64xf32>) {
        ^bb0(%in: f32, %in_15: f32, %in_16: f32, %in_17: f32, %out: f32):
          %92 = arith.mulf %in_16, %in_17 : f32
          %93 = arith.mulf %in, %in_15 : f32
          %94 = arith.addf %93, %92 : f32
          linalg.yield %94 : f32
        } -> tensor<16x64xf32>
        %60 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%59 : tensor<16x64xf32>) outs(%57 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %92 = math.absf %in : f32
          %93 = arith.maximumf %92, %out : f32
          linalg.yield %93 : f32
        } -> tensor<16xf32>
        %61 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%60 : tensor<16xf32>) outs(%56 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %92 = arith.mulf %in, %cst_7 : f32
          linalg.yield %92 : f32
        } -> tensor<16xf32>
        %62 = tensor.empty() : tensor<16x64xi32>
        %63 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%59, %61 : tensor<16x64xf32>, tensor<16xf32>) outs(%62 : tensor<16x64xi32>) {
        ^bb0(%in: f32, %in_15: f32, %out: i32):
          %92 = arith.divf %cst, %in_15 : f32
          %93 = arith.mulf %in, %92 : f32
          %94 = arith.cmpf une, %93, %93 : f32
          %95 = arith.select %94, %cst_0, %93 : f32
          %96 = arith.cmpf oeq, %95, %cst_1 : f32
          %97 = arith.select %96, %cst_2, %95 : f32
          %98 = arith.cmpf oeq, %97, %cst_3 : f32
          %99 = arith.select %98, %cst_4, %97 : f32
          %100 = math.roundeven %99 : f32
          %101 = arith.cmpf ult, %100, %cst_5 : f32
          %102 = arith.select %101, %cst_5, %100 : f32
          %103 = arith.cmpf ugt, %102, %cst_6 : f32
          %104 = arith.select %103, %cst_6, %102 : f32
          %105 = arith.fptosi %104 : f32 to i8
          %106 = arith.extsi %105 : i8 to i32
          linalg.yield %106 : i32
        } -> tensor<16x64xi32>
        %expanded_9 = tensor.expand_shape %61 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %expanded_10 = tensor.expand_shape %63 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xi32> into tensor<8x2x64xi32>
        %64 = tensor.empty(%49) : tensor<8x2x?xf32>
        %65 = tensor.empty(%49) : tensor<8x2x?xi64>
        %66 = tensor.empty(%49) : tensor<8x64x?xi32>
        %67 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [%29#9, 0, 0], sizes = [%49, 8, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x8x64xi8>> -> tensor<?x8x64xi8>
        %68 = linalg.fill ins(%c0_i64 : i64) outs(%65 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %69 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%67 : tensor<?x8x64xi8>) outs(%66 : tensor<8x64x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %92 = arith.extsi %in : i8 to i32
          linalg.yield %92 : i32
        } -> tensor<8x64x?xi32>
        %70 = linalg.batch_matmul ins(%expanded_10, %69 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%68 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %71 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%70, %expanded_9 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%64 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_15: f32, %out: f32):
          %92 = arith.trunci %in : i64 to i32
          %93 = arith.sitofp %92 : i32 to f32
          %94 = arith.mulf %93, %in_15 : f32
          %95 = arith.mulf %94, %26 : f32
          linalg.yield %95 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_11 = tensor.collapse_shape %71 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %72 = tensor.empty(%50) : tensor<16x?xi8>
        %73 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%48, %collapsed_11 : tensor<i64>, tensor<16x?xf32>) outs(%57 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_15: f32, %out: f32):
          %92 = linalg.index 1 : index
          %93 = arith.index_cast %92 : index to i64
          %94 = arith.cmpi sle, %93, %in : i64
          %95 = arith.select %94, %in_15, %cst_3 : f32
          %96 = arith.maximumf %95, %out : f32
          linalg.yield %96 : f32
        } -> tensor<16xf32>
        %74 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%48, %collapsed_11, %73 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%72 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_15: f32, %in_16: f32, %out: i8):
          %92 = linalg.index 1 : index
          %93 = arith.subf %in_15, %in_16 : f32
          %94 = math.exp %93 : f32
          %95 = arith.index_cast %92 : index to i64
          %96 = arith.cmpi sle, %95, %in : i64
          %97 = arith.select %96, %94, %cst_0 : f32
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
        %expanded_12 = tensor.expand_shape %74 [[0, 1], [2]] output_shape [8, 2, %49] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %75 = linalg.fill ins(%cst_0 : f32) outs(%56 : tensor<16xf32>) -> tensor<16xf32>
        %76 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%74 : tensor<16x?xi8>) outs(%75 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %92 = arith.sitofp %in : i8 to f32
          %93 = arith.addf %92, %out : f32
          linalg.yield %93 : f32
        } -> tensor<16xf32>
        %expanded_13 = tensor.expand_shape %76 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %77 = tensor.empty() : tensor<8x2x4x16xf32>
        %78 = tensor.empty() : tensor<8x2x4x16xi32>
        %79 = tensor.empty(%51) : tensor<8x4x?x16xi32>
        %80 = iree_tensor_ext.dispatch.tensor.load %37, offsets = [0, 0, 0, 0], sizes = [8, 4, %51, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x80x16xi8>> -> tensor<8x4x?x16xi8>
        %81 = tensor.empty(%50) : tensor<8x2x?xi32>
        %82 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%80 : tensor<8x4x?x16xi8>) outs(%79 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %92 = arith.extsi %in : i8 to i32
          linalg.yield %92 : i32
        } -> tensor<8x4x?x16xi32>
        %83 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_12 : tensor<8x2x?xi8>) outs(%81 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %92 = arith.extsi %in : i8 to i32
          linalg.yield %92 : i32
        } -> tensor<8x2x?xi32>
        %84 = linalg.fill ins(%c0_i32 : i32) outs(%78 : tensor<8x2x4x16xi32>) -> tensor<8x2x4x16xi32>
        %85 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%83, %82 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%84 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_15: i32, %out: i32):
          %92 = arith.muli %in, %in_15 : i32
          %93 = arith.addi %92, %out : i32
          linalg.yield %93 : i32
        } -> tensor<8x2x4x16xi32>
        %86 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%85, %expanded_13 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%77 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_15: f32, %out: f32):
          %92 = arith.divf %cst, %in_15 : f32
          %93 = arith.mulf %92, %cst_6 : f32
          %94 = arith.sitofp %in : i32 to f32
          %95 = arith.mulf %94, %93 : f32
          %96 = arith.mulf %95, %27 : f32
          linalg.yield %96 : f32
        } -> tensor<8x2x4x16xf32>
        %collapsed_14 = tensor.collapse_shape %86 [[0, 1, 2, 3]] : tensor<8x2x4x16xf32> into tensor<1024xf32>
        %87 = tensor.empty() : tensor<f32>
        %88 = linalg.fill ins(%cst_3 : f32) outs(%87 : tensor<f32>) -> tensor<f32>
        %89 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%collapsed_14 : tensor<1024xf32>) outs(%88 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %92 = math.absf %in : f32
          %93 = arith.maximumf %92, %out : f32
          linalg.yield %93 : f32
        } -> tensor<f32>
        %90 = tensor.empty() : tensor<1024xi8>
        %91 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed_14, %89 : tensor<1024xf32>, tensor<f32>) outs(%90 : tensor<1024xi8>) {
        ^bb0(%in: f32, %in_15: f32, %out: i8):
          %92 = arith.mulf %in_15, %cst_7 : f32
          %93 = arith.divf %cst, %92 : f32
          %94 = arith.mulf %in, %93 : f32
          %95 = arith.cmpf une, %94, %94 : f32
          %96 = arith.select %95, %cst_0, %94 : f32
          %97 = arith.cmpf oeq, %96, %cst_1 : f32
          %98 = arith.select %97, %cst_2, %96 : f32
          %99 = arith.cmpf oeq, %98, %cst_3 : f32
          %100 = arith.select %99, %cst_4, %98 : f32
          %101 = math.roundeven %100 : f32
          %102 = arith.cmpf ult, %101, %cst_5 : f32
          %103 = arith.select %102, %cst_5, %101 : f32
          %104 = arith.cmpf ugt, %103, %cst_6 : f32
          %105 = arith.select %104, %cst_6, %103 : f32
          %106 = arith.fptosi %105 : f32 to i8
          linalg.yield %106 : i8
        } -> tensor<1024xi8>
        iree_tensor_ext.dispatch.tensor.store %89, %38, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        iree_tensor_ext.dispatch.tensor.store %91, %39, offsets = [0], sizes = [1024], strides = [1] : tensor<1024xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xi8>>
        return
      }
    }
  }
}
