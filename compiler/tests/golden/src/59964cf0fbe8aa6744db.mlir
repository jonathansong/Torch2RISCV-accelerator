hal.executable public @main$async_dispatch_14 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_14_matmul_like_4xDx16x256_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2, %arg3)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_14_matmul_like_4xDx16x256_i32() {
        %c16 = arith.constant 16 : index
        %cst = arith.constant 1.000000e+00 : f32
        %cst_0 = arith.constant 0x7F800000 : f32
        %cst_1 = arith.constant 3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant -3.40282347E+38 : f32
        %cst_4 = arith.constant -1.270000e+02 : f32
        %cst_5 = arith.constant 1.270000e+02 : f32
        %c4 = arith.constant 4 : index
        %c2 = arith.constant 2 : index
        %c1 = arith.constant 1 : index
        %cst_6 = arith.constant 0.00787401571 : f32
        %cst_7 = arith.constant 0.000000e+00 : f32
        %cst_8 = arith.constant 3.906250e-03 : f32
        %cst_9 = arith.constant 9.99999997E-7 : f32
        %c0 = arith.constant 0 : index
        %c2560 = arith.constant 2560 : index
        %c9920 = arith.constant 9920 : index
        %c2624 = arith.constant 2624 : index
        %c3648 = arith.constant 3648 : index
        %c3712 = arith.constant 3712 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
        %7 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
        %8 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(8) : i32
        %9 = hal.interface.constant.load layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(9) : i32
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
            %10[<umin = 5824, umax = 5824, udiv = 5824>, <umin = 10944, umax = 10944, udiv = 10944>], 
            %11[<umin = 1092096, umax = 1092096, udiv = 1092096>, <umin = 1080832, umax = 1080832, udiv = 1080832>], 
            %12[<umin = 1129984, umax = 1129984, udiv = 1129984>, <umin = 1112576, umax = 1112576, udiv = 1112576>], 
            %13[<umin = 401408, umax = 401408, udiv = 401408>, <umin = 675840, umax = 675840, udiv = 675840>], 
            %14[<umin = 266240, umax = 266240, udiv = 266240>, <umin = 540672, umax = 540672, udiv = 540672>], 
            %15<umin = 0, umax = 33>, 
            %16<umin = 0, umax = 528, udiv = 16>, 
            %17<umin = 0, umax = 528>
          : index, index, index, index, index, index, index, index
        %21 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%20#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x256xi32>>
        %22 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%20#1) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x256xf32>>
        %23 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2560) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %24 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%20#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %25 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c9920) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %26 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2624) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %27 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%20#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x34x256x16xi8>>
        %28 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>>
        %29 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%20#4) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x528x16xi8>>
        %30 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%c3648) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %31 = hal.interface.binding.subspan layout(<constants = 10, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%c3712) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xi8>>
        %32 = iree_tensor_ext.dispatch.workload.ordinal %20#5, 0 : index
        %33 = iree_tensor_ext.dispatch.workload.ordinal %20#6, 1 : index
        %34 = iree_tensor_ext.dispatch.workload.ordinal %20#7, 2 : index
        %35 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0, 0], sizes = [4, 256], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x256xi32>> -> tensor<4x256xi32>
        %36 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [0, 0], sizes = [4, 256], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x256xf32>> -> tensor<4x256xf32>
        %37 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %38 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %39 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %40 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %41 = iree_tensor_ext.dispatch.tensor.load %28, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>> -> tensor<i64>
        %42 = util.assume.int %32<umin = 0, umax = 512> : index
        %43 = util.assume.int %33<umin = 0, umax = 512> : index
        %44 = util.assume.int %34<umin = 0, umax = 512> : index
        %45 = tensor.empty() : tensor<4xf32>
        %46 = tensor.empty() : tensor<4x256xf32>
        %47 = linalg.fill ins(%cst_7 : f32) outs(%45 : tensor<4xf32>) -> tensor<4xf32>
        %48 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%35, %36, %37 : tensor<4x256xi32>, tensor<4x256xf32>, tensor<f32>) outs(%46 : tensor<4x256xf32>) {
        ^bb0(%in: i32, %in_11: f32, %in_12: f32, %out: f32):
          %84 = arith.sitofp %in : i32 to f32
          %85 = arith.mulf %84, %in_11 : f32
          %86 = arith.mulf %in_12, %cst_6 : f32
          %87 = arith.mulf %85, %86 : f32
          linalg.yield %87 : f32
        } -> tensor<4x256xf32>
        %49 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%48 : tensor<4x256xf32>) outs(%47 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %84 = arith.mulf %in, %in : f32
          %85 = arith.addf %84, %out : f32
          linalg.yield %85 : f32
        } -> tensor<4xf32>
        %50 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%48, %49, %38 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%46 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_11: f32, %in_12: f32, %out: f32):
          %84 = arith.mulf %in_11, %cst_8 : f32
          %85 = arith.addf %84, %cst_9 : f32
          %86 = math.rsqrt %85 : f32
          %87 = arith.mulf %in, %86 : f32
          %88 = arith.mulf %87, %in_12 : f32
          linalg.yield %88 : f32
        } -> tensor<4x256xf32>
        %expanded = tensor.expand_shape %50 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %51 = tensor.empty() : tensor<4x256xi32>
        %52 = linalg.fill ins(%cst_2 : f32) outs(%45 : tensor<4xf32>) -> tensor<4xf32>
        %53 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%50, %39, %40 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>) outs(%46 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_11: f32, %in_12: f32, %out: f32):
          %84 = linalg.index 0 : index
          %85 = arith.remsi %84, %c4 : index
          %86 = linalg.index 1 : index
          %87 = arith.remsi %86, %c2 : index
          %88 = arith.divsi %86, %c2 : index
          %89 = arith.subi %c1, %87 : index
          %extracted = tensor.extract %expanded[%c0, %85, %c0, %88, %89, %c0] : tensor<1x4x1x128x2x1xf32>
          %90 = arith.negf %extracted : f32
          %91 = arith.cmpi eq, %89, %c1 : index
          %92 = arith.select %91, %90, %extracted : f32
          %93 = arith.mulf %92, %in_12 : f32
          %94 = arith.mulf %in, %in_11 : f32
          %95 = arith.addf %94, %93 : f32
          linalg.yield %95 : f32
        } -> tensor<4x256xf32>
        %54 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%53 : tensor<4x256xf32>) outs(%52 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %84 = math.absf %in : f32
          %85 = arith.maximumf %84, %out : f32
          linalg.yield %85 : f32
        } -> tensor<4xf32>
        %55 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%54 : tensor<4xf32>) outs(%45 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %84 = arith.mulf %in, %cst_6 : f32
          linalg.yield %84 : f32
        } -> tensor<4xf32>
        %56 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%53, %55 : tensor<4x256xf32>, tensor<4xf32>) outs(%51 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_11: f32, %out: i32):
          %84 = arith.divf %cst, %in_11 : f32
          %85 = arith.mulf %in, %84 : f32
          %86 = arith.cmpf une, %85, %85 : f32
          %87 = arith.select %86, %cst_7, %85 : f32
          %88 = arith.cmpf oeq, %87, %cst_0 : f32
          %89 = arith.select %88, %cst_1, %87 : f32
          %90 = arith.cmpf oeq, %89, %cst_2 : f32
          %91 = arith.select %90, %cst_3, %89 : f32
          %92 = math.roundeven %91 : f32
          %93 = arith.cmpf ult, %92, %cst_4 : f32
          %94 = arith.select %93, %cst_4, %92 : f32
          %95 = arith.cmpf ugt, %94, %cst_5 : f32
          %96 = arith.select %95, %cst_5, %94 : f32
          %97 = arith.fptosi %96 : f32 to i8
          %98 = arith.extsi %97 : i8 to i32
          linalg.yield %98 : i32
        } -> tensor<4x256xi32>
        %57 = tensor.empty(%42) : tensor<4x?x16xf32>
        %58 = tensor.empty(%42) : tensor<4x?x16xi32>
        %59 = tensor.empty(%42) : tensor<?x256x16xi32>
        %60 = iree_tensor_ext.dispatch.tensor.load %27, offsets = [0, 1, 0, 0], sizes = [1, %42, 256, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x34x256x16xi8>> -> tensor<?x256x16xi8>
        %61 = linalg.fill ins(%c0_i32 : i32) outs(%58 : tensor<4x?x16xi32>) -> tensor<4x?x16xi32>
        %62 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%60 : tensor<?x256x16xi8>) outs(%59 : tensor<?x256x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %84 = arith.extsi %in : i8 to i32
          linalg.yield %84 : i32
        } -> tensor<?x256x16xi32>
        %63 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%56, %62 : tensor<4x256xi32>, tensor<?x256x16xi32>) outs(%61 : tensor<4x?x16xi32>) {
        ^bb0(%in: i32, %in_11: i32, %out: i32):
          %84 = arith.muli %in, %in_11 : i32
          %85 = arith.addi %84, %out : i32
          linalg.yield %85 : i32
        } -> tensor<4x?x16xi32>
        %64 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%63, %55 : tensor<4x?x16xi32>, tensor<4xf32>) outs(%57 : tensor<4x?x16xf32>) {
        ^bb0(%in: i32, %in_11: f32, %out: f32):
          %84 = arith.sitofp %in : i32 to f32
          %85 = arith.mulf %84, %in_11 : f32
          %86 = arith.mulf %85, %18 : f32
          linalg.yield %86 : f32
        } -> tensor<4x?x16xf32>
        %collapsed = tensor.collapse_shape %64 [[0], [1, 2]] : tensor<4x?x16xf32> into tensor<4x?xf32>
        %65 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%41, %collapsed : tensor<i64>, tensor<4x?xf32>) outs(%52 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_11: f32, %out: f32):
          %84 = linalg.index 1 : index
          %85 = arith.index_cast %84 : index to i64
          %86 = arith.cmpi sle, %85, %in : i64
          %87 = arith.select %86, %in_11, %cst_2 : f32
          %88 = arith.maximumf %87, %out : f32
          linalg.yield %88 : f32
        } -> tensor<4xf32>
        %66 = tensor.empty(%43) : tensor<4x?xi8>
        %67 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%41, %collapsed, %65 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%66 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_11: f32, %in_12: f32, %out: i8):
          %84 = linalg.index 1 : index
          %85 = arith.remsi %84, %c16 : index
          %86 = arith.divsi %84, %c16 : index
          %87 = arith.subf %in_11, %in_12 : f32
          %88 = math.exp %87 : f32
          %89 = arith.muli %86, %c16 overflow<nsw> : index
          %90 = arith.addi %85, %89 : index
          %91 = arith.index_cast %90 : index to i64
          %92 = arith.cmpi sle, %91, %in : i64
          %93 = arith.select %92, %88, %cst_7 : f32
          %94 = arith.mulf %93, %cst_5 : f32
          %95 = arith.cmpf une, %94, %94 : f32
          %96 = arith.select %95, %cst_7, %94 : f32
          %97 = arith.cmpf oeq, %96, %cst_0 : f32
          %98 = arith.select %97, %cst_1, %96 : f32
          %99 = arith.cmpf oeq, %98, %cst_2 : f32
          %100 = arith.select %99, %cst_3, %98 : f32
          %101 = math.roundeven %100 : f32
          %102 = arith.cmpf ult, %101, %cst_4 : f32
          %103 = arith.select %102, %cst_4, %101 : f32
          %104 = arith.cmpf ugt, %103, %cst_5 : f32
          %105 = arith.select %104, %cst_5, %103 : f32
          %106 = arith.fptosi %105 : f32 to i8
          linalg.yield %106 : i8
        } -> tensor<4x?xi8>
        %68 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%67 : tensor<4x?xi8>) outs(%47 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %84 = arith.sitofp %in : i8 to f32
          %85 = arith.addf %84, %out : f32
          linalg.yield %85 : f32
        } -> tensor<4xf32>
        %69 = tensor.empty() : tensor<4x16x16xf32>
        %70 = tensor.empty() : tensor<4x16x16xi32>
        %71 = tensor.empty(%44) : tensor<16x?x16xi32>
        %72 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [0, 0, 0], sizes = [16, %44, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x528x16xi8>> -> tensor<16x?x16xi8>
        %73 = tensor.empty(%43) : tensor<4x?xi32>
        %74 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%72 : tensor<16x?x16xi8>) outs(%71 : tensor<16x?x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %84 = arith.extsi %in : i8 to i32
          linalg.yield %84 : i32
        } -> tensor<16x?x16xi32>
        %75 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%67 : tensor<4x?xi8>) outs(%73 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %84 = arith.extsi %in : i8 to i32
          linalg.yield %84 : i32
        } -> tensor<4x?xi32>
        %76 = linalg.fill ins(%c0_i32 : i32) outs(%70 : tensor<4x16x16xi32>) -> tensor<4x16x16xi32>
        %77 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%75, %74 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%76 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_11: i32, %out: i32):
          %84 = arith.muli %in, %in_11 : i32
          %85 = arith.addi %84, %out : i32
          linalg.yield %85 : i32
        } -> tensor<4x16x16xi32>
        %78 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%77, %68 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%69 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_11: f32, %out: f32):
          %84 = arith.divf %cst, %in_11 : f32
          %85 = arith.mulf %84, %cst_5 : f32
          %86 = arith.sitofp %in : i32 to f32
          %87 = arith.mulf %86, %85 : f32
          %88 = arith.mulf %87, %19 : f32
          linalg.yield %88 : f32
        } -> tensor<4x16x16xf32>
        %collapsed_10 = tensor.collapse_shape %78 [[0, 1, 2]] : tensor<4x16x16xf32> into tensor<1024xf32>
        %79 = tensor.empty() : tensor<f32>
        %80 = linalg.fill ins(%cst_2 : f32) outs(%79 : tensor<f32>) -> tensor<f32>
        %81 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%collapsed_10 : tensor<1024xf32>) outs(%80 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %84 = math.absf %in : f32
          %85 = arith.maximumf %84, %out : f32
          linalg.yield %85 : f32
        } -> tensor<f32>
        %82 = tensor.empty() : tensor<1024xi8>
        %83 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed_10, %81 : tensor<1024xf32>, tensor<f32>) outs(%82 : tensor<1024xi8>) {
        ^bb0(%in: f32, %in_11: f32, %out: i8):
          %84 = arith.mulf %in_11, %cst_6 : f32
          %85 = arith.divf %cst, %84 : f32
          %86 = arith.mulf %in, %85 : f32
          %87 = arith.cmpf une, %86, %86 : f32
          %88 = arith.select %87, %cst_7, %86 : f32
          %89 = arith.cmpf oeq, %88, %cst_0 : f32
          %90 = arith.select %89, %cst_1, %88 : f32
          %91 = arith.cmpf oeq, %90, %cst_2 : f32
          %92 = arith.select %91, %cst_3, %90 : f32
          %93 = math.roundeven %92 : f32
          %94 = arith.cmpf ult, %93, %cst_4 : f32
          %95 = arith.select %94, %cst_4, %93 : f32
          %96 = arith.cmpf ugt, %95, %cst_5 : f32
          %97 = arith.select %96, %cst_5, %95 : f32
          %98 = arith.fptosi %97 : f32 to i8
          linalg.yield %98 : i8
        } -> tensor<1024xi8>
        iree_tensor_ext.dispatch.tensor.store %81, %30, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        iree_tensor_ext.dispatch.tensor.store %83, %31, offsets = [0], sizes = [1024], strides = [1] : tensor<1024xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xi8>>
        return
      }
    }
  }
}
