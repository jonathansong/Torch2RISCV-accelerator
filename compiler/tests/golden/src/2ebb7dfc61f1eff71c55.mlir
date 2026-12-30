hal.executable public @decode2$async_dispatch_18 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @decode2$async_dispatch_18_matmul_like_3x3xDx16x64_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2, %arg3)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @decode2$async_dispatch_18_matmul_like_3x3xDx16x64_i32() {
        %cst = arith.constant 3.35792793E-5 : f32
        %c16 = arith.constant 16 : index
        %cst_0 = arith.constant 1.250000e-01 : f32
        %cst_1 = arith.constant 0.00787401571 : f32
        %cst_2 = arith.constant 1.000000e+00 : f32
        %cst_3 = arith.constant 0.000000e+00 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 3.40282347E+38 : f32
        %cst_6 = arith.constant 0xFF800000 : f32
        %cst_7 = arith.constant -3.40282347E+38 : f32
        %cst_8 = arith.constant -1.270000e+02 : f32
        %cst_9 = arith.constant 1.270000e+02 : f32
        %c1 = arith.constant 1 : index
        %c0 = arith.constant 0 : index
        %c4608 = arith.constant 4608 : index
        %c13504 = arith.constant 13504 : index
        %c13760 = arith.constant 13760 : index
        %c580352 = arith.constant 580352 : index
        %c251904 = arith.constant 251904 : index
        %c199680 = arith.constant 199680 : index
        %c14016 = arith.constant 14016 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = arith.index_castui %0 : i32 to index
        %4 = arith.index_castui %1 : i32 to index
        %5 = arith.index_castui %2 : i32 to index
        %6:3 = util.assume.int 
            %3<umin = 0, umax = 17>, 
            %4<umin = 0, umax = 272, udiv = 16>, 
            %5<umin = 0, umax = 272>
          : index, index, index
        %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4608) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x2x1x9x1x32x2x1xf32>>
        %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4608) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x2x3x3x64xf32>>
        %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c13504) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %10 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c13760) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %11 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c580352) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x64xf32>>
        %12 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c251904) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x18x64x16xi8>>
        %13 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2xi64>>
        %14 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c199680) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x4x272x16xi8>>
        %15 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%c14016) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x3x4x16xf32>>
        %16 = iree_tensor_ext.dispatch.workload.ordinal %6#0, 0 : index
        %17 = iree_tensor_ext.dispatch.workload.ordinal %6#1, 1 : index
        %18 = iree_tensor_ext.dispatch.workload.ordinal %6#2, 2 : index
        %19 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %20 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %21 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0, 0], sizes = [3, 3, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x64xf32>> -> tensor<3x3x64xf32>
        %22 = util.assume.int %16<umin = 0, umax = 256> : index
        %23 = util.assume.int %17<umin = 0, umax = 256> : index
        %24 = util.assume.int %18<umin = 0, umax = 256> : index
        %25 = tensor.empty() : tensor<1x9x1x32x2x1xf32>
        %26 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 9, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x2x1x9x1x32x2x1xf32>> -> tensor<1x9x1x32x2x1xf32>
        %27 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%25 : tensor<1x9x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %64 = linalg.index 1 : index
          %65 = linalg.index 3 : index
          %66 = linalg.index 4 : index
          %67 = arith.subi %c1, %66 : index
          %extracted = tensor.extract %26[%c0, %64, %c0, %65, %67, %c0] : tensor<1x9x1x32x2x1xf32>
          %68 = arith.negf %extracted : f32
          %69 = arith.cmpi eq, %67, %c1 : index
          %70 = arith.select %69, %68, %extracted : f32
          linalg.yield %70 : f32
        } -> tensor<1x9x1x32x2x1xf32>
        %collapsed = tensor.collapse_shape %27 [[0, 1, 2], [3, 4, 5]] : tensor<1x9x1x32x2x1xf32> into tensor<9x64xf32>
        %expanded = tensor.expand_shape %collapsed [[0, 1], [2]] output_shape [3, 3, 64] : tensor<9x64xf32> into tensor<3x3x64xf32>
        %28 = tensor.empty() : tensor<3x3x64xi32>
        %29 = tensor.empty() : tensor<3x3xf32>
        %30 = linalg.fill ins(%cst_6 : f32) outs(%29 : tensor<3x3xf32>) -> tensor<3x3xf32>
        %31 = tensor.empty() : tensor<3x3x64xf32>
        %32 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0, 0, 0], sizes = [1, 1, 3, 3, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x2x3x3x64xf32>> -> tensor<3x3x64xf32>
        %33 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%32, %19, %expanded, %20, %21 : tensor<3x3x64xf32>, tensor<64xf32>, tensor<3x3x64xf32>, tensor<64xf32>, tensor<3x3x64xf32>) outs(%31 : tensor<3x3x64xf32>) {
        ^bb0(%in: f32, %in_13: f32, %in_14: f32, %in_15: f32, %in_16: f32, %out: f32):
          %64 = arith.mulf %in_14, %in_15 : f32
          %65 = arith.mulf %in, %in_13 : f32
          %66 = arith.addf %65, %64 : f32
          %67 = arith.mulf %66, %in_16 : f32
          linalg.yield %67 : f32
        } -> tensor<3x3x64xf32>
        %34 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%33 : tensor<3x3x64xf32>) outs(%30 : tensor<3x3xf32>) {
        ^bb0(%in: f32, %out: f32):
          %64 = math.absf %in : f32
          %65 = arith.maximumf %64, %out : f32
          linalg.yield %65 : f32
        } -> tensor<3x3xf32>
        %35 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%34 : tensor<3x3xf32>) outs(%29 : tensor<3x3xf32>) {
        ^bb0(%in: f32, %out: f32):
          %64 = arith.mulf %in, %cst_1 : f32
          linalg.yield %64 : f32
        } -> tensor<3x3xf32>
        %36 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%33, %35 : tensor<3x3x64xf32>, tensor<3x3xf32>) outs(%28 : tensor<3x3x64xi32>) {
        ^bb0(%in: f32, %in_13: f32, %out: i32):
          %64 = arith.divf %cst_2, %in_13 : f32
          %65 = arith.mulf %in, %64 : f32
          %66 = arith.cmpf une, %65, %65 : f32
          %67 = arith.select %66, %cst_3, %65 : f32
          %68 = arith.cmpf oeq, %67, %cst_4 : f32
          %69 = arith.select %68, %cst_5, %67 : f32
          %70 = arith.cmpf oeq, %69, %cst_6 : f32
          %71 = arith.select %70, %cst_7, %69 : f32
          %72 = math.roundeven %71 : f32
          %73 = arith.cmpf ult, %72, %cst_8 : f32
          %74 = arith.select %73, %cst_8, %72 : f32
          %75 = arith.cmpf ugt, %74, %cst_9 : f32
          %76 = arith.select %75, %cst_9, %74 : f32
          %77 = arith.fptosi %76 : f32 to i8
          %78 = arith.extsi %77 : i8 to i32
          linalg.yield %78 : i32
        } -> tensor<3x3x64xi32>
        %37 = tensor.empty(%22) : tensor<3x3x?x16xf32>
        %38 = tensor.empty(%22) : tensor<3x3x?x16xi32>
        %39 = tensor.empty(%22) : tensor<3x?x64x16xi32>
        %40 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 1, 0, 0], sizes = [3, %22, 64, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x18x64x16xi8>> -> tensor<3x?x64x16xi8>
        %41 = linalg.fill ins(%c0_i32 : i32) outs(%38 : tensor<3x3x?x16xi32>) -> tensor<3x3x?x16xi32>
        %42 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%40 : tensor<3x?x64x16xi8>) outs(%39 : tensor<3x?x64x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %64 = arith.extsi %in : i8 to i32
          linalg.yield %64 : i32
        } -> tensor<3x?x64x16xi32>
        %43 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%36, %42 : tensor<3x3x64xi32>, tensor<3x?x64x16xi32>) outs(%41 : tensor<3x3x?x16xi32>) {
        ^bb0(%in: i32, %in_13: i32, %out: i32):
          %64 = arith.muli %in, %in_13 : i32
          %65 = arith.addi %64, %out : i32
          linalg.yield %65 : i32
        } -> tensor<3x3x?x16xi32>
        %44 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%43, %35 : tensor<3x3x?x16xi32>, tensor<3x3xf32>) outs(%37 : tensor<3x3x?x16xf32>) {
        ^bb0(%in: i32, %in_13: f32, %out: f32):
          %64 = arith.sitofp %in : i32 to f32
          %65 = arith.mulf %64, %in_13 : f32
          %66 = arith.mulf %65, %cst_0 : f32
          linalg.yield %66 : f32
        } -> tensor<3x3x?x16xf32>
        %collapsed_10 = tensor.collapse_shape %44 [[0, 1], [2, 3]] : tensor<3x3x?x16xf32> into tensor<9x?xf32>
        %45 = tensor.empty() : tensor<9xf32>
        %46 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2xi64>> -> tensor<i64>
        %47 = linalg.fill ins(%cst_6 : f32) outs(%45 : tensor<9xf32>) -> tensor<9xf32>
        %48 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%46, %collapsed_10 : tensor<i64>, tensor<9x?xf32>) outs(%47 : tensor<9xf32>) {
        ^bb0(%in: i64, %in_13: f32, %out: f32):
          %64 = linalg.index 1 : index
          %65 = arith.index_cast %64 : index to i64
          %66 = arith.cmpi sle, %65, %in : i64
          %67 = arith.select %66, %in_13, %cst_6 : f32
          %68 = arith.maximumf %67, %out : f32
          linalg.yield %68 : f32
        } -> tensor<9xf32>
        %49 = tensor.empty(%23) : tensor<9x?xi8>
        %50 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%46, %collapsed_10, %48 : tensor<i64>, tensor<9x?xf32>, tensor<9xf32>) outs(%49 : tensor<9x?xi8>) {
        ^bb0(%in: i64, %in_13: f32, %in_14: f32, %out: i8):
          %64 = linalg.index 1 : index
          %65 = arith.remsi %64, %c16 : index
          %66 = arith.divsi %64, %c16 : index
          %67 = arith.subf %in_13, %in_14 : f32
          %68 = math.exp %67 : f32
          %69 = arith.muli %66, %c16 overflow<nsw> : index
          %70 = arith.addi %65, %69 : index
          %71 = arith.index_cast %70 : index to i64
          %72 = arith.cmpi sle, %71, %in : i64
          %73 = arith.select %72, %68, %cst_3 : f32
          %74 = arith.mulf %73, %cst_9 : f32
          %75 = arith.cmpf une, %74, %74 : f32
          %76 = arith.select %75, %cst_3, %74 : f32
          %77 = arith.cmpf oeq, %76, %cst_4 : f32
          %78 = arith.select %77, %cst_5, %76 : f32
          %79 = arith.cmpf oeq, %78, %cst_6 : f32
          %80 = arith.select %79, %cst_7, %78 : f32
          %81 = math.roundeven %80 : f32
          %82 = arith.cmpf ult, %81, %cst_8 : f32
          %83 = arith.select %82, %cst_8, %81 : f32
          %84 = arith.cmpf ugt, %83, %cst_9 : f32
          %85 = arith.select %84, %cst_9, %83 : f32
          %86 = arith.fptosi %85 : f32 to i8
          linalg.yield %86 : i8
        } -> tensor<9x?xi8>
        %51 = arith.muli %22, %c16 overflow<nsw> : index
        %expanded_11 = tensor.expand_shape %50 [[0, 1], [2]] output_shape [3, 3, %51] : tensor<9x?xi8> into tensor<3x3x?xi8>
        %52 = linalg.fill ins(%cst_3 : f32) outs(%45 : tensor<9xf32>) -> tensor<9xf32>
        %53 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%50 : tensor<9x?xi8>) outs(%52 : tensor<9xf32>) {
        ^bb0(%in: i8, %out: f32):
          %64 = arith.sitofp %in : i8 to f32
          %65 = arith.addf %64, %out : f32
          linalg.yield %65 : f32
        } -> tensor<9xf32>
        %expanded_12 = tensor.expand_shape %53 [[0, 1]] output_shape [3, 3] : tensor<9xf32> into tensor<3x3xf32>
        %54 = tensor.empty() : tensor<3x3x4x16xf32>
        %55 = tensor.empty() : tensor<3x3x4x16xi32>
        %56 = tensor.empty(%24) : tensor<3x4x?x16xi32>
        %57 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0, 0, 0, 0], sizes = [3, 4, %24, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x4x272x16xi8>> -> tensor<3x4x?x16xi8>
        %58 = tensor.empty(%23) : tensor<3x3x?xi32>
        %59 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%57 : tensor<3x4x?x16xi8>) outs(%56 : tensor<3x4x?x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %64 = arith.extsi %in : i8 to i32
          linalg.yield %64 : i32
        } -> tensor<3x4x?x16xi32>
        %60 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_11 : tensor<3x3x?xi8>) outs(%58 : tensor<3x3x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %64 = arith.extsi %in : i8 to i32
          linalg.yield %64 : i32
        } -> tensor<3x3x?xi32>
        %61 = linalg.fill ins(%c0_i32 : i32) outs(%55 : tensor<3x3x4x16xi32>) -> tensor<3x3x4x16xi32>
        %62 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%60, %59 : tensor<3x3x?xi32>, tensor<3x4x?x16xi32>) outs(%61 : tensor<3x3x4x16xi32>) {
        ^bb0(%in: i32, %in_13: i32, %out: i32):
          %64 = arith.muli %in, %in_13 : i32
          %65 = arith.addi %64, %out : i32
          linalg.yield %65 : i32
        } -> tensor<3x3x4x16xi32>
        %63 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%62, %expanded_12 : tensor<3x3x4x16xi32>, tensor<3x3xf32>) outs(%54 : tensor<3x3x4x16xf32>) {
        ^bb0(%in: i32, %in_13: f32, %out: f32):
          %64 = arith.divf %cst_2, %in_13 : f32
          %65 = arith.mulf %64, %cst_9 : f32
          %66 = arith.sitofp %in : i32 to f32
          %67 = arith.mulf %66, %65 : f32
          %68 = arith.mulf %67, %cst : f32
          linalg.yield %68 : f32
        } -> tensor<3x3x4x16xf32>
        iree_tensor_ext.dispatch.tensor.store %63, %15, offsets = [0, 0, 0, 0], sizes = [3, 3, 4, 16], strides = [1, 1, 1, 1] : tensor<3x3x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x3x4x16xf32>>
        return
      }
    }
  }
}
