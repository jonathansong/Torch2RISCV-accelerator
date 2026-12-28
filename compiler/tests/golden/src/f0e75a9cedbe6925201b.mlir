hal.executable public @main$async_dispatch_13 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 64 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_13_matmul_like_8x4x2x16xD_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2, %arg3)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_13_matmul_like_8x4x2x16xD_i32() {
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
        %c32 = arith.constant 32 : index
        %c16 = arith.constant 16 : index
        %c2 = arith.constant 2 : index
        %c1 = arith.constant 1 : index
        %cst_7 = arith.constant 0.00787401571 : f32
        %c0 = arith.constant 0 : index
        %c4096 = arith.constant 4096 : index
        %c4224 = arith.constant 4224 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
        %7 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
        %8 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(8) : i32
        %9 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(9) : i32
        %10 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(10) : i32
        %11 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(11) : i32
        %12 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(12) : i32
        %13 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(13) : i32
        %14 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(14) : i32
        %15 = arith.index_castui %0 : i32 to index
        %16 = arith.index_castui %1 : i32 to index
        %17 = arith.index_castui %2 : i32 to index
        %18 = arith.index_castui %3 : i32 to index
        %19 = arith.index_castui %4 : i32 to index
        %20 = arith.index_castui %5 : i32 to index
        %21 = arith.extui %6 : i32 to i64
        %22 = arith.extui %7 : i32 to i64
        %23 = arith.shli %22, %c32_i64 : i64
        %24 = arith.ori %21, %23 : i64
        %25 = arith.index_castui %24 : i64 to index
        %26 = arith.extui %8 : i32 to i64
        %27 = arith.extui %9 : i32 to i64
        %28 = arith.shli %27, %c32_i64 : i64
        %29 = arith.ori %26, %28 : i64
        %30 = arith.index_castui %29 : i64 to index
        %31 = arith.extui %10 : i32 to i64
        %32 = arith.extui %11 : i32 to i64
        %33 = arith.shli %32, %c32_i64 : i64
        %34 = arith.ori %31, %33 : i64
        %35 = arith.index_castui %34 : i64 to index
        %36 = arith.bitcast %12 : i32 to f32
        %37 = arith.bitcast %13 : i32 to f32
        %38 = arith.index_castui %14 : i32 to index
        %39:10 = util.assume.int 
            %15[<umin = 4416, umax = 4416, udiv = 4416>, <umin = 4352, umax = 4352, udiv = 4352>], 
            %16[<umin = 4352, umax = 4352, udiv = 4352>, <umin = 0, umax = 0>], 
            %17[<umin = 4096, umax = 4096, udiv = 4096>, <umin = 0, umax = 0>], 
            %18[<umin = 32768, umax = 32768, udiv = 32768>, <umin = 53248, umax = 53248, udiv = 53248>], 
            %19[<umin = 8512, umax = 8512, udiv = 8512>, <umin = 64, umax = 64, udiv = 64>], 
            %20[<umin = 8576, umax = 8576, udiv = 8576>, <umin = 128, umax = 128, udiv = 128>], 
            %25<umin = 0, umax = 9007199254740991>, 
            %30<umin = 0, umax = 9007199254740991>, 
            %35<umin = 0, umax = 9007199254740991>, 
            %38[<umin = 0, umax = 0>, <umin = 64, umax = 64, udiv = 64>]
          : index, index, index, index, index, index, index, index, index, index
        %40 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%39#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi32>>
        %41 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%39#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>>
        %42 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%39#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %43 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4096) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32xf32>>
        %44 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4224) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32xf32>>
        %45 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x8x32xi8>>
        %46 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>>
        %47 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%39#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x2x80x16xi8>>
        %48 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%39#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %49 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%39#5) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xi8>>
        %50 = iree_tensor_ext.dispatch.workload.ordinal %39#6, 0 : index
        %51 = iree_tensor_ext.dispatch.workload.ordinal %39#7, 1 : index
        %52 = iree_tensor_ext.dispatch.workload.ordinal %39#8, 2 : index
        %53 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi32>> -> tensor<1024xi32>
        %54 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>> -> tensor<1024xf32>
        %55 = iree_tensor_ext.dispatch.tensor.load %42, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %56 = iree_tensor_ext.dispatch.tensor.load %43, offsets = [0], sizes = [32], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32xf32>> -> tensor<32xf32>
        %57 = iree_tensor_ext.dispatch.tensor.load %44, offsets = [0], sizes = [32], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32xf32>> -> tensor<32xf32>
        %58 = iree_tensor_ext.dispatch.tensor.load %46, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>> -> tensor<i64>
        %59 = util.assume.int %50<umin = 0, umax = 64> : index
        %60 = util.assume.int %51<umin = 0, umax = 64> : index
        %61 = util.assume.int %52<umin = 0, umax = 64> : index
        %62 = tensor.empty() : tensor<1024xf32>
        %63 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%53, %54, %55 : tensor<1024xi32>, tensor<1024xf32>, tensor<f32>) outs(%62 : tensor<1024xf32>) {
        ^bb0(%in: i32, %in_15: f32, %in_16: f32, %out: f32):
          %101 = arith.sitofp %in : i32 to f32
          %102 = arith.mulf %101, %in_15 : f32
          %103 = arith.mulf %in_16, %cst_7 : f32
          %104 = arith.mulf %102, %103 : f32
          linalg.yield %104 : f32
        } -> tensor<1024xf32>
        %expanded = tensor.expand_shape %63 [[0, 1, 2, 3, 4, 5]] output_shape [1, 32, 1, 16, 2, 1] : tensor<1024xf32> into tensor<1x32x1x16x2x1xf32>
        %64 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%62 : tensor<1024xf32>) {
        ^bb0(%out: f32):
          %101 = linalg.index 0 : index
          %102 = arith.remsi %101, %c2 : index
          %103 = arith.divsi %101, %c2 : index
          %104 = arith.remsi %103, %c16 : index
          %105 = arith.divsi %103, %c16 : index
          %106 = arith.remsi %105, %c32 : index
          %107 = arith.subi %c1, %102 : index
          %extracted = tensor.extract %expanded[%c0, %106, %c0, %104, %107, %c0] : tensor<1x32x1x16x2x1xf32>
          %108 = arith.negf %extracted : f32
          %109 = arith.cmpi eq, %107, %c1 : index
          %110 = arith.select %109, %108, %extracted : f32
          linalg.yield %110 : f32
        } -> tensor<1024xf32>
        %expanded_8 = tensor.expand_shape %64 [[0, 1]] output_shape [32, 32] : tensor<1024xf32> into tensor<32x32xf32>
        %expanded_9 = tensor.expand_shape %63 [[0, 1]] output_shape [32, 32] : tensor<1024xf32> into tensor<32x32xf32>
        %65 = tensor.empty() : tensor<32xf32>
        %66 = linalg.fill ins(%cst_3 : f32) outs(%65 : tensor<32xf32>) -> tensor<32xf32>
        %67 = tensor.empty() : tensor<32x32xf32>
        %68 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%expanded_9, %56, %expanded_8, %57 : tensor<32x32xf32>, tensor<32xf32>, tensor<32x32xf32>, tensor<32xf32>) outs(%67 : tensor<32x32xf32>) {
        ^bb0(%in: f32, %in_15: f32, %in_16: f32, %in_17: f32, %out: f32):
          %101 = arith.mulf %in_16, %in_17 : f32
          %102 = arith.mulf %in, %in_15 : f32
          %103 = arith.addf %102, %101 : f32
          linalg.yield %103 : f32
        } -> tensor<32x32xf32>
        %69 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%68 : tensor<32x32xf32>) outs(%66 : tensor<32xf32>) {
        ^bb0(%in: f32, %out: f32):
          %101 = math.absf %in : f32
          %102 = arith.maximumf %101, %out : f32
          linalg.yield %102 : f32
        } -> tensor<32xf32>
        %70 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%69 : tensor<32xf32>) outs(%65 : tensor<32xf32>) {
        ^bb0(%in: f32, %out: f32):
          %101 = arith.mulf %in, %cst_7 : f32
          linalg.yield %101 : f32
        } -> tensor<32xf32>
        %71 = tensor.empty() : tensor<32x32xi32>
        %72 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%68, %70 : tensor<32x32xf32>, tensor<32xf32>) outs(%71 : tensor<32x32xi32>) {
        ^bb0(%in: f32, %in_15: f32, %out: i32):
          %101 = arith.divf %cst, %in_15 : f32
          %102 = arith.mulf %in, %101 : f32
          %103 = arith.cmpf une, %102, %102 : f32
          %104 = arith.select %103, %cst_0, %102 : f32
          %105 = arith.cmpf oeq, %104, %cst_1 : f32
          %106 = arith.select %105, %cst_2, %104 : f32
          %107 = arith.cmpf oeq, %106, %cst_3 : f32
          %108 = arith.select %107, %cst_4, %106 : f32
          %109 = math.roundeven %108 : f32
          %110 = arith.cmpf ult, %109, %cst_5 : f32
          %111 = arith.select %110, %cst_5, %109 : f32
          %112 = arith.cmpf ugt, %111, %cst_6 : f32
          %113 = arith.select %112, %cst_6, %111 : f32
          %114 = arith.fptosi %113 : f32 to i8
          %115 = arith.extsi %114 : i8 to i32
          linalg.yield %115 : i32
        } -> tensor<32x32xi32>
        %expanded_10 = tensor.expand_shape %70 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %expanded_11 = tensor.expand_shape %72 [[0, 1], [2]] output_shape [8, 4, 32] : tensor<32x32xi32> into tensor<8x4x32xi32>
        %73 = tensor.empty(%59) : tensor<8x4x?xf32>
        %74 = tensor.empty(%59) : tensor<8x4x?xi64>
        %75 = tensor.empty(%59) : tensor<8x32x?xi32>
        %76 = iree_tensor_ext.dispatch.tensor.load %45, offsets = [%39#9, 0, 0], sizes = [%59, 8, 32], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x8x32xi8>> -> tensor<?x8x32xi8>
        %77 = linalg.fill ins(%c0_i64 : i64) outs(%74 : tensor<8x4x?xi64>) -> tensor<8x4x?xi64>
        %78 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%76 : tensor<?x8x32xi8>) outs(%75 : tensor<8x32x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %101 = arith.extsi %in : i8 to i32
          linalg.yield %101 : i32
        } -> tensor<8x32x?xi32>
        %79 = linalg.batch_matmul ins(%expanded_11, %78 : tensor<8x4x32xi32>, tensor<8x32x?xi32>) outs(%77 : tensor<8x4x?xi64>) -> tensor<8x4x?xi64>
        %80 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%79, %expanded_10 : tensor<8x4x?xi64>, tensor<8x4xf32>) outs(%73 : tensor<8x4x?xf32>) {
        ^bb0(%in: i64, %in_15: f32, %out: f32):
          %101 = arith.trunci %in : i64 to i32
          %102 = arith.sitofp %101 : i32 to f32
          %103 = arith.mulf %102, %in_15 : f32
          %104 = arith.mulf %103, %36 : f32
          linalg.yield %104 : f32
        } -> tensor<8x4x?xf32>
        %collapsed = tensor.collapse_shape %80 [[0, 1], [2]] : tensor<8x4x?xf32> into tensor<32x?xf32>
        %81 = tensor.empty(%60) : tensor<32x?xi8>
        %82 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%58, %collapsed : tensor<i64>, tensor<32x?xf32>) outs(%66 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_15: f32, %out: f32):
          %101 = linalg.index 1 : index
          %102 = arith.index_cast %101 : index to i64
          %103 = arith.cmpi sle, %102, %in : i64
          %104 = arith.select %103, %in_15, %cst_3 : f32
          %105 = arith.maximumf %104, %out : f32
          linalg.yield %105 : f32
        } -> tensor<32xf32>
        %83 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%58, %collapsed, %82 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%81 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_15: f32, %in_16: f32, %out: i8):
          %101 = linalg.index 1 : index
          %102 = arith.subf %in_15, %in_16 : f32
          %103 = math.exp %102 : f32
          %104 = arith.index_cast %101 : index to i64
          %105 = arith.cmpi sle, %104, %in : i64
          %106 = arith.select %105, %103, %cst_0 : f32
          %107 = arith.mulf %106, %cst_6 : f32
          %108 = arith.cmpf une, %107, %107 : f32
          %109 = arith.select %108, %cst_0, %107 : f32
          %110 = arith.cmpf oeq, %109, %cst_1 : f32
          %111 = arith.select %110, %cst_2, %109 : f32
          %112 = arith.cmpf oeq, %111, %cst_3 : f32
          %113 = arith.select %112, %cst_4, %111 : f32
          %114 = math.roundeven %113 : f32
          %115 = arith.cmpf ult, %114, %cst_5 : f32
          %116 = arith.select %115, %cst_5, %114 : f32
          %117 = arith.cmpf ugt, %116, %cst_6 : f32
          %118 = arith.select %117, %cst_6, %116 : f32
          %119 = arith.fptosi %118 : f32 to i8
          linalg.yield %119 : i8
        } -> tensor<32x?xi8>
        %expanded_12 = tensor.expand_shape %83 [[0, 1], [2]] output_shape [8, 4, %59] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %84 = linalg.fill ins(%cst_0 : f32) outs(%65 : tensor<32xf32>) -> tensor<32xf32>
        %85 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%83 : tensor<32x?xi8>) outs(%84 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %101 = arith.sitofp %in : i8 to f32
          %102 = arith.addf %101, %out : f32
          linalg.yield %102 : f32
        } -> tensor<32xf32>
        %expanded_13 = tensor.expand_shape %85 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %86 = tensor.empty() : tensor<8x4x2x16xf32>
        %87 = tensor.empty() : tensor<8x4x2x16xi32>
        %88 = tensor.empty(%61) : tensor<8x2x?x16xi32>
        %89 = iree_tensor_ext.dispatch.tensor.load %47, offsets = [0, 0, 0, 0], sizes = [8, 2, %61, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x2x80x16xi8>> -> tensor<8x2x?x16xi8>
        %90 = tensor.empty(%60) : tensor<8x4x?xi32>
        %91 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%89 : tensor<8x2x?x16xi8>) outs(%88 : tensor<8x2x?x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %101 = arith.extsi %in : i8 to i32
          linalg.yield %101 : i32
        } -> tensor<8x2x?x16xi32>
        %92 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_12 : tensor<8x4x?xi8>) outs(%90 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %101 = arith.extsi %in : i8 to i32
          linalg.yield %101 : i32
        } -> tensor<8x4x?xi32>
        %93 = linalg.fill ins(%c0_i32 : i32) outs(%87 : tensor<8x4x2x16xi32>) -> tensor<8x4x2x16xi32>
        %94 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%92, %91 : tensor<8x4x?xi32>, tensor<8x2x?x16xi32>) outs(%93 : tensor<8x4x2x16xi32>) {
        ^bb0(%in: i32, %in_15: i32, %out: i32):
          %101 = arith.muli %in, %in_15 : i32
          %102 = arith.addi %101, %out : i32
          linalg.yield %102 : i32
        } -> tensor<8x4x2x16xi32>
        %95 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%94, %expanded_13 : tensor<8x4x2x16xi32>, tensor<8x4xf32>) outs(%86 : tensor<8x4x2x16xf32>) {
        ^bb0(%in: i32, %in_15: f32, %out: f32):
          %101 = arith.divf %cst, %in_15 : f32
          %102 = arith.mulf %101, %cst_6 : f32
          %103 = arith.sitofp %in : i32 to f32
          %104 = arith.mulf %103, %102 : f32
          %105 = arith.mulf %104, %37 : f32
          linalg.yield %105 : f32
        } -> tensor<8x4x2x16xf32>
        %collapsed_14 = tensor.collapse_shape %95 [[0, 1, 2, 3]] : tensor<8x4x2x16xf32> into tensor<1024xf32>
        %96 = tensor.empty() : tensor<f32>
        %97 = linalg.fill ins(%cst_3 : f32) outs(%96 : tensor<f32>) -> tensor<f32>
        %98 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%collapsed_14 : tensor<1024xf32>) outs(%97 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %101 = math.absf %in : f32
          %102 = arith.maximumf %101, %out : f32
          linalg.yield %102 : f32
        } -> tensor<f32>
        %99 = tensor.empty() : tensor<1024xi8>
        %100 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed_14, %98 : tensor<1024xf32>, tensor<f32>) outs(%99 : tensor<1024xi8>) {
        ^bb0(%in: f32, %in_15: f32, %out: i8):
          %101 = arith.mulf %in_15, %cst_7 : f32
          %102 = arith.divf %cst, %101 : f32
          %103 = arith.mulf %in, %102 : f32
          %104 = arith.cmpf une, %103, %103 : f32
          %105 = arith.select %104, %cst_0, %103 : f32
          %106 = arith.cmpf oeq, %105, %cst_1 : f32
          %107 = arith.select %106, %cst_2, %105 : f32
          %108 = arith.cmpf oeq, %107, %cst_3 : f32
          %109 = arith.select %108, %cst_4, %107 : f32
          %110 = math.roundeven %109 : f32
          %111 = arith.cmpf ult, %110, %cst_5 : f32
          %112 = arith.select %111, %cst_5, %110 : f32
          %113 = arith.cmpf ugt, %112, %cst_6 : f32
          %114 = arith.select %113, %cst_6, %112 : f32
          %115 = arith.fptosi %114 : f32 to i8
          linalg.yield %115 : i8
        } -> tensor<1024xi8>
        iree_tensor_ext.dispatch.tensor.store %98, %48, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        iree_tensor_ext.dispatch.tensor.store %100, %49, offsets = [0], sizes = [1024], strides = [1] : tensor<1024xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xi8>>
        return
      }
    }
  }
}
