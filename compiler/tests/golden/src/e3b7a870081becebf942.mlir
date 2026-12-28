hal.executable public @main$async_dispatch_32 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_32_matvec_like_32x16x1024_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_32_matvec_like_32x16x1024_i8xi8xi32() {
        %cst = arith.constant 1.270000e+02 : f32
        %cst_0 = arith.constant -1.270000e+02 : f32
        %cst_1 = arith.constant -3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 0.000000e+00 : f32
        %cst_6 = arith.constant 1.000000e+00 : f32
        %cst_7 = arith.constant 0.00787401571 : f32
        %c1152 = arith.constant 1152 : index
        %c64 = arith.constant 64 : index
        %c0 = arith.constant 0 : index
        %c1280 = arith.constant 1280 : index
        %c1792 = arith.constant 1792 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int 
            %2[<umin = 6855680, umax = 6855680, udiv = 6855680>, <umin = 6724608, umax = 6724608, udiv = 6724608>, <umin = 6593536, umax = 6593536, udiv = 6593536>, <umin = 6462464, umax = 6462464, udiv = 6462464>, <umin = 6331392, umax = 6331392, udiv = 6331392>, <umin = 6200320, umax = 6200320, udiv = 6200320>, <umin = 6069248, umax = 6069248, udiv = 6069248>, <umin = 5938176, umax = 5938176, udiv = 5938176>, <umin = 5807104, umax = 5807104, udiv = 5807104>, <umin = 5676032, umax = 5676032, udiv = 5676032>, <umin = 5544960, umax = 5544960, udiv = 5544960>, <umin = 5413888, umax = 5413888, udiv = 5413888>, <umin = 5282816, umax = 5282816, udiv = 5282816>, <umin = 5151744, umax = 5151744, udiv = 5151744>, <umin = 5020672, umax = 5020672, udiv = 5020672>, <umin = 4889600, umax = 4889600, udiv = 4889600>, <umin = 4758528, umax = 4758528, udiv = 4758528>, <umin = 4627456, umax = 4627456, udiv = 4627456>, <umin = 4496384, umax = 4496384, udiv = 4496384>, <umin = 4365312, umax = 4365312, udiv = 4365312>, <umin = 4234240, umax = 4234240, udiv = 4234240>, <umin = 4103168, umax = 4103168, udiv = 4103168>, <umin = 3972096, umax = 3972096, udiv = 3972096>, <umin = 3841024, umax = 3841024, udiv = 3841024>], 
            %3[<umin = 6921216, umax = 6921216, udiv = 6921216>, <umin = 6790144, umax = 6790144, udiv = 6790144>, <umin = 6659072, umax = 6659072, udiv = 6659072>, <umin = 6528000, umax = 6528000, udiv = 6528000>, <umin = 6396928, umax = 6396928, udiv = 6396928>, <umin = 6265856, umax = 6265856, udiv = 6265856>, <umin = 6134784, umax = 6134784, udiv = 6134784>, <umin = 6003712, umax = 6003712, udiv = 6003712>, <umin = 5872640, umax = 5872640, udiv = 5872640>, <umin = 5741568, umax = 5741568, udiv = 5741568>, <umin = 5610496, umax = 5610496, udiv = 5610496>, <umin = 5479424, umax = 5479424, udiv = 5479424>, <umin = 5348352, umax = 5348352, udiv = 5348352>, <umin = 5217280, umax = 5217280, udiv = 5217280>, <umin = 5086208, umax = 5086208, udiv = 5086208>, <umin = 4955136, umax = 4955136, udiv = 4955136>, <umin = 4824064, umax = 4824064, udiv = 4824064>, <umin = 4692992, umax = 4692992, udiv = 4692992>, <umin = 4561920, umax = 4561920, udiv = 4561920>, <umin = 4430848, umax = 4430848, udiv = 4430848>, <umin = 4299776, umax = 4299776, udiv = 4299776>, <umin = 4168704, umax = 4168704, udiv = 4168704>, <umin = 4037632, umax = 4037632, udiv = 4037632>, <umin = 3906560, umax = 3906560, udiv = 3906560>]
          : index, index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c1152) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8xi32>>
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>>
        %7 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%4#0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>>
        %8 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>>
        %9 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%4#1) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>>
        %10 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c64) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>>
        %11 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %12 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%c1280) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512xi8>>
        %13 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%c1792) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %14 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>> -> tensor<1024xi8>
        %15 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %16 = tensor.empty() : tensor<512xi8>
        %17 = tensor.empty() : tensor<f32>
        %18 = tensor.empty() : tensor<512xf32>
        %19 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [4], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8xi32>> -> tensor<i32>
        %20 = tensor.empty() : tensor<32x16xi32>
        %21 = linalg.fill ins(%c0_i32 : i32) outs(%20 : tensor<32x16xi32>) -> tensor<32x16xi32>
        %extracted = tensor.extract %19[] : tensor<i32>
        %22 = linalg.fill ins(%cst_2 : f32) outs(%17 : tensor<f32>) -> tensor<f32>
        %23 = arith.index_cast %extracted : i32 to index
        %24 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [%23, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %25 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [%23, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %26 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [%23, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %27 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [%23, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %28 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%14, %24 : tensor<1024xi8>, tensor<32x1024x16xi8>) outs(%21 : tensor<32x16xi32>) {
        ^bb0(%in: i8, %in_9: i8, %out: i32):
          %33 = arith.extsi %in : i8 to i32
          %34 = arith.extsi %in_9 : i8 to i32
          %35 = arith.muli %33, %34 : i32
          %36 = arith.addi %out, %35 : i32
          linalg.yield %36 : i32
        } -> tensor<32x16xi32>
        %collapsed = tensor.collapse_shape %28 [[0, 1]] : tensor<32x16xi32> into tensor<512xi32>
        %29 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%14, %26 : tensor<1024xi8>, tensor<32x1024x16xi8>) outs(%21 : tensor<32x16xi32>) {
        ^bb0(%in: i8, %in_9: i8, %out: i32):
          %33 = arith.extsi %in : i8 to i32
          %34 = arith.extsi %in_9 : i8 to i32
          %35 = arith.muli %33, %34 : i32
          %36 = arith.addi %out, %35 : i32
          linalg.yield %36 : i32
        } -> tensor<32x16xi32>
        %collapsed_8 = tensor.collapse_shape %29 [[0, 1]] : tensor<32x16xi32> into tensor<512xi32>
        %30 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed, %27, %15, %collapsed_8, %25 : tensor<512xi32>, tensor<512xf32>, tensor<f32>, tensor<512xi32>, tensor<512xf32>) outs(%18 : tensor<512xf32>) {
        ^bb0(%in: i32, %in_9: f32, %in_10: f32, %in_11: i32, %in_12: f32, %out: f32):
          %33 = arith.sitofp %in : i32 to f32
          %34 = arith.mulf %33, %in_9 : f32
          %35 = arith.mulf %in_10, %cst_7 : f32
          %36 = arith.mulf %34, %35 : f32
          %37 = arith.sitofp %in_11 : i32 to f32
          %38 = arith.mulf %37, %in_12 : f32
          %39 = arith.negf %36 : f32
          %40 = math.exp %39 : f32
          %41 = arith.addf %40, %cst_6 : f32
          %42 = arith.divf %cst_6, %41 : f32
          %43 = arith.mulf %38, %35 : f32
          %44 = arith.mulf %42, %36 : f32
          %45 = arith.mulf %44, %43 : f32
          linalg.yield %45 : f32
        } -> tensor<512xf32>
        %31 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%30 : tensor<512xf32>) outs(%22 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %33 = math.absf %in : f32
          %34 = arith.maximumf %33, %out : f32
          linalg.yield %34 : f32
        } -> tensor<f32>
        %32 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%30, %31 : tensor<512xf32>, tensor<f32>) outs(%16 : tensor<512xi8>) {
        ^bb0(%in: f32, %in_9: f32, %out: i8):
          %33 = arith.mulf %in_9, %cst_7 : f32
          %34 = arith.divf %cst_6, %33 : f32
          %35 = arith.mulf %in, %34 : f32
          %36 = arith.cmpf une, %35, %35 : f32
          %37 = arith.select %36, %cst_5, %35 : f32
          %38 = arith.cmpf oeq, %37, %cst_4 : f32
          %39 = arith.select %38, %cst_3, %37 : f32
          %40 = arith.cmpf oeq, %39, %cst_2 : f32
          %41 = arith.select %40, %cst_1, %39 : f32
          %42 = math.roundeven %41 : f32
          %43 = arith.cmpf ult, %42, %cst_0 : f32
          %44 = arith.select %43, %cst_0, %42 : f32
          %45 = arith.cmpf ugt, %44, %cst : f32
          %46 = arith.select %45, %cst, %44 : f32
          %47 = arith.fptosi %46 : f32 to i8
          linalg.yield %47 : i8
        } -> tensor<512xi8>
        iree_tensor_ext.dispatch.tensor.store %32, %12, offsets = [0], sizes = [512], strides = [1] : tensor<512xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512xi8>>
        iree_tensor_ext.dispatch.tensor.store %31, %13, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        return
      }
    }
  }
}
