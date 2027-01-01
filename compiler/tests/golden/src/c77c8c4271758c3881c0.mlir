hal.executable public @main$async_dispatch_23 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 64 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_23_matvec_like_64x16x512_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_23_matvec_like_64x16x512_i8xi8xi32() {
        %cst = arith.constant 2.200000e-01 : f32
        %cst_0 = arith.constant 1.270000e+02 : f32
        %cst_1 = arith.constant -1.270000e+02 : f32
        %cst_2 = arith.constant -3.40282347E+38 : f32
        %cst_3 = arith.constant 0xFF800000 : f32
        %cst_4 = arith.constant 3.40282347E+38 : f32
        %cst_5 = arith.constant 0x7F800000 : f32
        %cst_6 = arith.constant 0.000000e+00 : f32
        %cst_7 = arith.constant 0.00787401571 : f32
        %cst_8 = arith.constant 1.000000e+00 : f32
        %c1088 = arith.constant 1088 : index
        %c64 = arith.constant 64 : index
        %c0 = arith.constant 0 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = arith.index_castui %0 : i32 to index
        %7 = arith.index_castui %1 : i32 to index
        %8 = arith.index_castui %2 : i32 to index
        %9 = arith.index_castui %3 : i32 to index
        %10 = arith.index_castui %4 : i32 to index
        %11 = arith.index_castui %5 : i32 to index
        %12:6 = util.assume.int 
            %6[<umin = 1152, umax = 1152, udiv = 1152>, <umin = 5248, umax = 5248, udiv = 5248>], 
            %7[<umin = 4608, umax = 4608, udiv = 4608>, <umin = 1152, umax = 1152, udiv = 1152>], 
            %8[<umin = 700672, umax = 700672, udiv = 700672>, <umin = 434432, umax = 434432, udiv = 434432>], 
            %9[<umin = 635136, umax = 635136, udiv = 635136>, <umin = 368896, umax = 368896, udiv = 368896>], 
            %10[<umin = 504064, umax = 504064, udiv = 504064>, <umin = 237824, umax = 237824, udiv = 237824>], 
            %11[<umin = 8704, umax = 8704, udiv = 8704>, <umin = 5312, umax = 5312, udiv = 5312>]
          : index, index, index, index, index, index
        %13 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c1088) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x8xf32>>
        %14 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c1088) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8xf32>>
        %15 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8xi32>>
        %16 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>>
        %17 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%12#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>>
        %18 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>>
        %19 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%12#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>>
        %20 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>>
        %21 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%12#4) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>>
        %22 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c64) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>>
        %23 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %24 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>>
        %25 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%12#5) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xf32>>
        %26 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0], sizes = [8], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8xf32>> -> tensor<8xf32>
        %27 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>> -> tensor<1024xi8>
        %28 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %29 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>> -> tensor<1024xf32>
        %30 = tensor.empty() : tensor<1024xf32>
        %31 = tensor.empty() : tensor<64x16xi32>
        %32 = tensor.empty() : tensor<512xi8>
        %33 = tensor.empty() : tensor<f32>
        %34 = tensor.empty() : tensor<512xf32>
        %35 = tensor.empty() : tensor<32x16xi32>
        %36 = linalg.fill ins(%cst_6 : f32) outs(%33 : tensor<f32>) -> tensor<f32>
        %37 = tensor.empty() : tensor<8xf32>
        %38 = linalg.fill ins(%c0_i32 : i32) outs(%31 : tensor<64x16xi32>) -> tensor<64x16xi32>
        %39 = linalg.fill ins(%c0_i32 : i32) outs(%35 : tensor<32x16xi32>) -> tensor<32x16xi32>
        %40 = linalg.fill ins(%cst_3 : f32) outs(%33 : tensor<f32>) -> tensor<f32>
        %41 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0, 0], sizes = [1, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x8xf32>> -> tensor<f32>
        %42 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%26, %41 : tensor<8xf32>, tensor<f32>) outs(%37 : tensor<8xf32>) {
        ^bb0(%in: f32, %in_46: f32, %out: f32):
          %158 = arith.subf %in, %in_46 : f32
          %159 = math.exp %158 : f32
          linalg.yield %159 : f32
        } -> tensor<8xf32>
        %43 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%42 : tensor<8xf32>) outs(%36 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %158 = arith.addf %in, %out : f32
          linalg.yield %158 : f32
        } -> tensor<f32>
        %44 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%42, %43 : tensor<8xf32>, tensor<f32>) outs(%37 : tensor<8xf32>) {
        ^bb0(%in: f32, %in_46: f32, %out: f32):
          %158 = arith.divf %cst_8, %in_46 : f32
          %159 = arith.mulf %in, %158 : f32
          linalg.yield %159 : f32
        } -> tensor<8xf32>
        %expanded = tensor.expand_shape %44 [[0, 1]] output_shape [1, 8] : tensor<8xf32> into tensor<1x8xf32>
        %45 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [0], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8xi32>> -> tensor<i32>
        %extracted = tensor.extract %45[] : tensor<i32>
        %46 = arith.index_cast %extracted : i32 to index
        %47 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [%46, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %48 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [%46, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %49 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%46, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %50 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%46, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %51 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%46, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %52 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%46, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %53 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%27, %47 : tensor<1024xi8>, tensor<32x1024x16xi8>) outs(%39 : tensor<32x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<32x16xi32>
        %collapsed = tensor.collapse_shape %53 [[0, 1]] : tensor<32x16xi32> into tensor<512xi32>
        %54 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%27, %49 : tensor<1024xi8>, tensor<32x1024x16xi8>) outs(%39 : tensor<32x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<32x16xi32>
        %collapsed_9 = tensor.collapse_shape %54 [[0, 1]] : tensor<32x16xi32> into tensor<512xi32>
        %55 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed, %48, %28, %collapsed_9, %50 : tensor<512xi32>, tensor<512xf32>, tensor<f32>, tensor<512xi32>, tensor<512xf32>) outs(%34 : tensor<512xf32>) {
        ^bb0(%in: i32, %in_46: f32, %in_47: f32, %in_48: i32, %in_49: f32, %out: f32):
          %158 = arith.sitofp %in : i32 to f32
          %159 = arith.mulf %158, %in_46 : f32
          %160 = arith.mulf %in_47, %cst_7 : f32
          %161 = arith.mulf %159, %160 : f32
          %162 = arith.sitofp %in_48 : i32 to f32
          %163 = arith.mulf %162, %in_49 : f32
          %164 = arith.negf %161 : f32
          %165 = math.exp %164 : f32
          %166 = arith.addf %165, %cst_8 : f32
          %167 = arith.divf %cst_8, %166 : f32
          %168 = arith.mulf %163, %160 : f32
          %169 = arith.mulf %167, %161 : f32
          %170 = arith.mulf %169, %168 : f32
          linalg.yield %170 : f32
        } -> tensor<512xf32>
        %56 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%55 : tensor<512xf32>) outs(%40 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %158 = math.absf %in : f32
          %159 = arith.maximumf %158, %out : f32
          linalg.yield %159 : f32
        } -> tensor<f32>
        %57 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%55, %56 : tensor<512xf32>, tensor<f32>) outs(%32 : tensor<512xi8>) {
        ^bb0(%in: f32, %in_46: f32, %out: i8):
          %158 = arith.mulf %in_46, %cst_7 : f32
          %159 = arith.divf %cst_8, %158 : f32
          %160 = arith.mulf %in, %159 : f32
          %161 = arith.cmpf une, %160, %160 : f32
          %162 = arith.select %161, %cst_6, %160 : f32
          %163 = arith.cmpf oeq, %162, %cst_5 : f32
          %164 = arith.select %163, %cst_4, %162 : f32
          %165 = arith.cmpf oeq, %164, %cst_3 : f32
          %166 = arith.select %165, %cst_2, %164 : f32
          %167 = math.roundeven %166 : f32
          %168 = arith.cmpf ult, %167, %cst_1 : f32
          %169 = arith.select %168, %cst_1, %167 : f32
          %170 = arith.cmpf ugt, %169, %cst_0 : f32
          %171 = arith.select %170, %cst_0, %169 : f32
          %172 = arith.fptosi %171 : f32 to i8
          linalg.yield %172 : i8
        } -> tensor<512xi8>
        %58 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%57, %51 : tensor<512xi8>, tensor<64x512x16xi8>) outs(%38 : tensor<64x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<64x16xi32>
        %collapsed_10 = tensor.collapse_shape %58 [[0, 1]] : tensor<64x16xi32> into tensor<1024xi32>
        %extracted_slice = tensor.extract_slice %expanded[0, 0] [1, 1] [1, 1] : tensor<1x8xf32> to tensor<f32>
        %59 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [1], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8xi32>> -> tensor<i32>
        %extracted_11 = tensor.extract %59[] : tensor<i32>
        %60 = arith.index_cast %extracted_11 : i32 to index
        %61 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [%60, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %62 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [%60, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %63 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%60, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %64 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%60, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %65 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%60, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %66 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%60, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %67 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%27, %61 : tensor<1024xi8>, tensor<32x1024x16xi8>) outs(%39 : tensor<32x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<32x16xi32>
        %collapsed_12 = tensor.collapse_shape %67 [[0, 1]] : tensor<32x16xi32> into tensor<512xi32>
        %68 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%27, %63 : tensor<1024xi8>, tensor<32x1024x16xi8>) outs(%39 : tensor<32x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<32x16xi32>
        %collapsed_13 = tensor.collapse_shape %68 [[0, 1]] : tensor<32x16xi32> into tensor<512xi32>
        %69 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed_12, %62, %28, %collapsed_13, %64 : tensor<512xi32>, tensor<512xf32>, tensor<f32>, tensor<512xi32>, tensor<512xf32>) outs(%34 : tensor<512xf32>) {
        ^bb0(%in: i32, %in_46: f32, %in_47: f32, %in_48: i32, %in_49: f32, %out: f32):
          %158 = arith.sitofp %in : i32 to f32
          %159 = arith.mulf %158, %in_46 : f32
          %160 = arith.mulf %in_47, %cst_7 : f32
          %161 = arith.mulf %159, %160 : f32
          %162 = arith.sitofp %in_48 : i32 to f32
          %163 = arith.mulf %162, %in_49 : f32
          %164 = arith.negf %161 : f32
          %165 = math.exp %164 : f32
          %166 = arith.addf %165, %cst_8 : f32
          %167 = arith.divf %cst_8, %166 : f32
          %168 = arith.mulf %163, %160 : f32
          %169 = arith.mulf %167, %161 : f32
          %170 = arith.mulf %169, %168 : f32
          linalg.yield %170 : f32
        } -> tensor<512xf32>
        %70 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%69 : tensor<512xf32>) outs(%40 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %158 = math.absf %in : f32
          %159 = arith.maximumf %158, %out : f32
          linalg.yield %159 : f32
        } -> tensor<f32>
        %71 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%69, %70 : tensor<512xf32>, tensor<f32>) outs(%32 : tensor<512xi8>) {
        ^bb0(%in: f32, %in_46: f32, %out: i8):
          %158 = arith.mulf %in_46, %cst_7 : f32
          %159 = arith.divf %cst_8, %158 : f32
          %160 = arith.mulf %in, %159 : f32
          %161 = arith.cmpf une, %160, %160 : f32
          %162 = arith.select %161, %cst_6, %160 : f32
          %163 = arith.cmpf oeq, %162, %cst_5 : f32
          %164 = arith.select %163, %cst_4, %162 : f32
          %165 = arith.cmpf oeq, %164, %cst_3 : f32
          %166 = arith.select %165, %cst_2, %164 : f32
          %167 = math.roundeven %166 : f32
          %168 = arith.cmpf ult, %167, %cst_1 : f32
          %169 = arith.select %168, %cst_1, %167 : f32
          %170 = arith.cmpf ugt, %169, %cst_0 : f32
          %171 = arith.select %170, %cst_0, %169 : f32
          %172 = arith.fptosi %171 : f32 to i8
          linalg.yield %172 : i8
        } -> tensor<512xi8>
        %72 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%71, %65 : tensor<512xi8>, tensor<64x512x16xi8>) outs(%38 : tensor<64x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<64x16xi32>
        %collapsed_14 = tensor.collapse_shape %72 [[0, 1]] : tensor<64x16xi32> into tensor<1024xi32>
        %extracted_slice_15 = tensor.extract_slice %expanded[0, 1] [1, 1] [1, 1] : tensor<1x8xf32> to tensor<f32>
        %73 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [2], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8xi32>> -> tensor<i32>
        %extracted_16 = tensor.extract %73[] : tensor<i32>
        %74 = arith.index_cast %extracted_16 : i32 to index
        %75 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [%74, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %76 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [%74, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %77 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%74, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %78 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%74, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %79 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%74, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %80 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%74, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %81 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%27, %75 : tensor<1024xi8>, tensor<32x1024x16xi8>) outs(%39 : tensor<32x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<32x16xi32>
        %collapsed_17 = tensor.collapse_shape %81 [[0, 1]] : tensor<32x16xi32> into tensor<512xi32>
        %82 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%27, %77 : tensor<1024xi8>, tensor<32x1024x16xi8>) outs(%39 : tensor<32x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<32x16xi32>
        %collapsed_18 = tensor.collapse_shape %82 [[0, 1]] : tensor<32x16xi32> into tensor<512xi32>
        %83 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed_17, %76, %28, %collapsed_18, %78 : tensor<512xi32>, tensor<512xf32>, tensor<f32>, tensor<512xi32>, tensor<512xf32>) outs(%34 : tensor<512xf32>) {
        ^bb0(%in: i32, %in_46: f32, %in_47: f32, %in_48: i32, %in_49: f32, %out: f32):
          %158 = arith.sitofp %in : i32 to f32
          %159 = arith.mulf %158, %in_46 : f32
          %160 = arith.mulf %in_47, %cst_7 : f32
          %161 = arith.mulf %159, %160 : f32
          %162 = arith.sitofp %in_48 : i32 to f32
          %163 = arith.mulf %162, %in_49 : f32
          %164 = arith.negf %161 : f32
          %165 = math.exp %164 : f32
          %166 = arith.addf %165, %cst_8 : f32
          %167 = arith.divf %cst_8, %166 : f32
          %168 = arith.mulf %163, %160 : f32
          %169 = arith.mulf %167, %161 : f32
          %170 = arith.mulf %169, %168 : f32
          linalg.yield %170 : f32
        } -> tensor<512xf32>
        %84 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%83 : tensor<512xf32>) outs(%40 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %158 = math.absf %in : f32
          %159 = arith.maximumf %158, %out : f32
          linalg.yield %159 : f32
        } -> tensor<f32>
        %85 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%83, %84 : tensor<512xf32>, tensor<f32>) outs(%32 : tensor<512xi8>) {
        ^bb0(%in: f32, %in_46: f32, %out: i8):
          %158 = arith.mulf %in_46, %cst_7 : f32
          %159 = arith.divf %cst_8, %158 : f32
          %160 = arith.mulf %in, %159 : f32
          %161 = arith.cmpf une, %160, %160 : f32
          %162 = arith.select %161, %cst_6, %160 : f32
          %163 = arith.cmpf oeq, %162, %cst_5 : f32
          %164 = arith.select %163, %cst_4, %162 : f32
          %165 = arith.cmpf oeq, %164, %cst_3 : f32
          %166 = arith.select %165, %cst_2, %164 : f32
          %167 = math.roundeven %166 : f32
          %168 = arith.cmpf ult, %167, %cst_1 : f32
          %169 = arith.select %168, %cst_1, %167 : f32
          %170 = arith.cmpf ugt, %169, %cst_0 : f32
          %171 = arith.select %170, %cst_0, %169 : f32
          %172 = arith.fptosi %171 : f32 to i8
          linalg.yield %172 : i8
        } -> tensor<512xi8>
        %86 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%85, %79 : tensor<512xi8>, tensor<64x512x16xi8>) outs(%38 : tensor<64x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<64x16xi32>
        %collapsed_19 = tensor.collapse_shape %86 [[0, 1]] : tensor<64x16xi32> into tensor<1024xi32>
        %extracted_slice_20 = tensor.extract_slice %expanded[0, 2] [1, 1] [1, 1] : tensor<1x8xf32> to tensor<f32>
        %87 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [3], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8xi32>> -> tensor<i32>
        %extracted_21 = tensor.extract %87[] : tensor<i32>
        %88 = arith.index_cast %extracted_21 : i32 to index
        %89 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [%88, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %90 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [%88, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %91 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%88, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %92 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%88, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %93 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%88, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %94 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%88, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %95 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%27, %89 : tensor<1024xi8>, tensor<32x1024x16xi8>) outs(%39 : tensor<32x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<32x16xi32>
        %collapsed_22 = tensor.collapse_shape %95 [[0, 1]] : tensor<32x16xi32> into tensor<512xi32>
        %96 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%27, %91 : tensor<1024xi8>, tensor<32x1024x16xi8>) outs(%39 : tensor<32x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<32x16xi32>
        %collapsed_23 = tensor.collapse_shape %96 [[0, 1]] : tensor<32x16xi32> into tensor<512xi32>
        %97 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed_22, %90, %28, %collapsed_23, %92 : tensor<512xi32>, tensor<512xf32>, tensor<f32>, tensor<512xi32>, tensor<512xf32>) outs(%34 : tensor<512xf32>) {
        ^bb0(%in: i32, %in_46: f32, %in_47: f32, %in_48: i32, %in_49: f32, %out: f32):
          %158 = arith.sitofp %in : i32 to f32
          %159 = arith.mulf %158, %in_46 : f32
          %160 = arith.mulf %in_47, %cst_7 : f32
          %161 = arith.mulf %159, %160 : f32
          %162 = arith.sitofp %in_48 : i32 to f32
          %163 = arith.mulf %162, %in_49 : f32
          %164 = arith.negf %161 : f32
          %165 = math.exp %164 : f32
          %166 = arith.addf %165, %cst_8 : f32
          %167 = arith.divf %cst_8, %166 : f32
          %168 = arith.mulf %163, %160 : f32
          %169 = arith.mulf %167, %161 : f32
          %170 = arith.mulf %169, %168 : f32
          linalg.yield %170 : f32
        } -> tensor<512xf32>
        %98 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%97 : tensor<512xf32>) outs(%40 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %158 = math.absf %in : f32
          %159 = arith.maximumf %158, %out : f32
          linalg.yield %159 : f32
        } -> tensor<f32>
        %99 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%97, %98 : tensor<512xf32>, tensor<f32>) outs(%32 : tensor<512xi8>) {
        ^bb0(%in: f32, %in_46: f32, %out: i8):
          %158 = arith.mulf %in_46, %cst_7 : f32
          %159 = arith.divf %cst_8, %158 : f32
          %160 = arith.mulf %in, %159 : f32
          %161 = arith.cmpf une, %160, %160 : f32
          %162 = arith.select %161, %cst_6, %160 : f32
          %163 = arith.cmpf oeq, %162, %cst_5 : f32
          %164 = arith.select %163, %cst_4, %162 : f32
          %165 = arith.cmpf oeq, %164, %cst_3 : f32
          %166 = arith.select %165, %cst_2, %164 : f32
          %167 = math.roundeven %166 : f32
          %168 = arith.cmpf ult, %167, %cst_1 : f32
          %169 = arith.select %168, %cst_1, %167 : f32
          %170 = arith.cmpf ugt, %169, %cst_0 : f32
          %171 = arith.select %170, %cst_0, %169 : f32
          %172 = arith.fptosi %171 : f32 to i8
          linalg.yield %172 : i8
        } -> tensor<512xi8>
        %100 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%99, %93 : tensor<512xi8>, tensor<64x512x16xi8>) outs(%38 : tensor<64x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<64x16xi32>
        %collapsed_24 = tensor.collapse_shape %100 [[0, 1]] : tensor<64x16xi32> into tensor<1024xi32>
        %extracted_slice_25 = tensor.extract_slice %expanded[0, 3] [1, 1] [1, 1] : tensor<1x8xf32> to tensor<f32>
        %101 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [4], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8xi32>> -> tensor<i32>
        %extracted_26 = tensor.extract %101[] : tensor<i32>
        %102 = arith.index_cast %extracted_26 : i32 to index
        %103 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [%102, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %104 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [%102, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %105 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%102, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %106 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%102, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %107 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%102, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %108 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%102, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %109 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%27, %103 : tensor<1024xi8>, tensor<32x1024x16xi8>) outs(%39 : tensor<32x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<32x16xi32>
        %collapsed_27 = tensor.collapse_shape %109 [[0, 1]] : tensor<32x16xi32> into tensor<512xi32>
        %110 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%27, %105 : tensor<1024xi8>, tensor<32x1024x16xi8>) outs(%39 : tensor<32x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<32x16xi32>
        %collapsed_28 = tensor.collapse_shape %110 [[0, 1]] : tensor<32x16xi32> into tensor<512xi32>
        %111 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed_27, %104, %28, %collapsed_28, %106 : tensor<512xi32>, tensor<512xf32>, tensor<f32>, tensor<512xi32>, tensor<512xf32>) outs(%34 : tensor<512xf32>) {
        ^bb0(%in: i32, %in_46: f32, %in_47: f32, %in_48: i32, %in_49: f32, %out: f32):
          %158 = arith.sitofp %in : i32 to f32
          %159 = arith.mulf %158, %in_46 : f32
          %160 = arith.mulf %in_47, %cst_7 : f32
          %161 = arith.mulf %159, %160 : f32
          %162 = arith.sitofp %in_48 : i32 to f32
          %163 = arith.mulf %162, %in_49 : f32
          %164 = arith.negf %161 : f32
          %165 = math.exp %164 : f32
          %166 = arith.addf %165, %cst_8 : f32
          %167 = arith.divf %cst_8, %166 : f32
          %168 = arith.mulf %163, %160 : f32
          %169 = arith.mulf %167, %161 : f32
          %170 = arith.mulf %169, %168 : f32
          linalg.yield %170 : f32
        } -> tensor<512xf32>
        %112 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%111 : tensor<512xf32>) outs(%40 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %158 = math.absf %in : f32
          %159 = arith.maximumf %158, %out : f32
          linalg.yield %159 : f32
        } -> tensor<f32>
        %113 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%111, %112 : tensor<512xf32>, tensor<f32>) outs(%32 : tensor<512xi8>) {
        ^bb0(%in: f32, %in_46: f32, %out: i8):
          %158 = arith.mulf %in_46, %cst_7 : f32
          %159 = arith.divf %cst_8, %158 : f32
          %160 = arith.mulf %in, %159 : f32
          %161 = arith.cmpf une, %160, %160 : f32
          %162 = arith.select %161, %cst_6, %160 : f32
          %163 = arith.cmpf oeq, %162, %cst_5 : f32
          %164 = arith.select %163, %cst_4, %162 : f32
          %165 = arith.cmpf oeq, %164, %cst_3 : f32
          %166 = arith.select %165, %cst_2, %164 : f32
          %167 = math.roundeven %166 : f32
          %168 = arith.cmpf ult, %167, %cst_1 : f32
          %169 = arith.select %168, %cst_1, %167 : f32
          %170 = arith.cmpf ugt, %169, %cst_0 : f32
          %171 = arith.select %170, %cst_0, %169 : f32
          %172 = arith.fptosi %171 : f32 to i8
          linalg.yield %172 : i8
        } -> tensor<512xi8>
        %114 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%113, %107 : tensor<512xi8>, tensor<64x512x16xi8>) outs(%38 : tensor<64x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<64x16xi32>
        %collapsed_29 = tensor.collapse_shape %114 [[0, 1]] : tensor<64x16xi32> into tensor<1024xi32>
        %extracted_slice_30 = tensor.extract_slice %expanded[0, 4] [1, 1] [1, 1] : tensor<1x8xf32> to tensor<f32>
        %115 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [5], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8xi32>> -> tensor<i32>
        %extracted_31 = tensor.extract %115[] : tensor<i32>
        %116 = arith.index_cast %extracted_31 : i32 to index
        %117 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [%116, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %118 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [%116, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %119 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%116, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %120 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%116, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %121 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%116, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %122 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%116, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %123 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%27, %117 : tensor<1024xi8>, tensor<32x1024x16xi8>) outs(%39 : tensor<32x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<32x16xi32>
        %collapsed_32 = tensor.collapse_shape %123 [[0, 1]] : tensor<32x16xi32> into tensor<512xi32>
        %124 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%27, %119 : tensor<1024xi8>, tensor<32x1024x16xi8>) outs(%39 : tensor<32x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<32x16xi32>
        %collapsed_33 = tensor.collapse_shape %124 [[0, 1]] : tensor<32x16xi32> into tensor<512xi32>
        %125 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed_32, %118, %28, %collapsed_33, %120 : tensor<512xi32>, tensor<512xf32>, tensor<f32>, tensor<512xi32>, tensor<512xf32>) outs(%34 : tensor<512xf32>) {
        ^bb0(%in: i32, %in_46: f32, %in_47: f32, %in_48: i32, %in_49: f32, %out: f32):
          %158 = arith.sitofp %in : i32 to f32
          %159 = arith.mulf %158, %in_46 : f32
          %160 = arith.mulf %in_47, %cst_7 : f32
          %161 = arith.mulf %159, %160 : f32
          %162 = arith.sitofp %in_48 : i32 to f32
          %163 = arith.mulf %162, %in_49 : f32
          %164 = arith.negf %161 : f32
          %165 = math.exp %164 : f32
          %166 = arith.addf %165, %cst_8 : f32
          %167 = arith.divf %cst_8, %166 : f32
          %168 = arith.mulf %163, %160 : f32
          %169 = arith.mulf %167, %161 : f32
          %170 = arith.mulf %169, %168 : f32
          linalg.yield %170 : f32
        } -> tensor<512xf32>
        %126 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%125 : tensor<512xf32>) outs(%40 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %158 = math.absf %in : f32
          %159 = arith.maximumf %158, %out : f32
          linalg.yield %159 : f32
        } -> tensor<f32>
        %127 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%125, %126 : tensor<512xf32>, tensor<f32>) outs(%32 : tensor<512xi8>) {
        ^bb0(%in: f32, %in_46: f32, %out: i8):
          %158 = arith.mulf %in_46, %cst_7 : f32
          %159 = arith.divf %cst_8, %158 : f32
          %160 = arith.mulf %in, %159 : f32
          %161 = arith.cmpf une, %160, %160 : f32
          %162 = arith.select %161, %cst_6, %160 : f32
          %163 = arith.cmpf oeq, %162, %cst_5 : f32
          %164 = arith.select %163, %cst_4, %162 : f32
          %165 = arith.cmpf oeq, %164, %cst_3 : f32
          %166 = arith.select %165, %cst_2, %164 : f32
          %167 = math.roundeven %166 : f32
          %168 = arith.cmpf ult, %167, %cst_1 : f32
          %169 = arith.select %168, %cst_1, %167 : f32
          %170 = arith.cmpf ugt, %169, %cst_0 : f32
          %171 = arith.select %170, %cst_0, %169 : f32
          %172 = arith.fptosi %171 : f32 to i8
          linalg.yield %172 : i8
        } -> tensor<512xi8>
        %128 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%127, %121 : tensor<512xi8>, tensor<64x512x16xi8>) outs(%38 : tensor<64x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<64x16xi32>
        %collapsed_34 = tensor.collapse_shape %128 [[0, 1]] : tensor<64x16xi32> into tensor<1024xi32>
        %extracted_slice_35 = tensor.extract_slice %expanded[0, 5] [1, 1] [1, 1] : tensor<1x8xf32> to tensor<f32>
        %129 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [6], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8xi32>> -> tensor<i32>
        %extracted_36 = tensor.extract %129[] : tensor<i32>
        %130 = arith.index_cast %extracted_36 : i32 to index
        %131 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [%130, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %132 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [%130, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %133 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%130, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %134 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%130, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %135 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%130, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %136 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%130, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %137 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%27, %131 : tensor<1024xi8>, tensor<32x1024x16xi8>) outs(%39 : tensor<32x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<32x16xi32>
        %collapsed_37 = tensor.collapse_shape %137 [[0, 1]] : tensor<32x16xi32> into tensor<512xi32>
        %138 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%27, %133 : tensor<1024xi8>, tensor<32x1024x16xi8>) outs(%39 : tensor<32x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<32x16xi32>
        %collapsed_38 = tensor.collapse_shape %138 [[0, 1]] : tensor<32x16xi32> into tensor<512xi32>
        %139 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed_37, %132, %28, %collapsed_38, %134 : tensor<512xi32>, tensor<512xf32>, tensor<f32>, tensor<512xi32>, tensor<512xf32>) outs(%34 : tensor<512xf32>) {
        ^bb0(%in: i32, %in_46: f32, %in_47: f32, %in_48: i32, %in_49: f32, %out: f32):
          %158 = arith.sitofp %in : i32 to f32
          %159 = arith.mulf %158, %in_46 : f32
          %160 = arith.mulf %in_47, %cst_7 : f32
          %161 = arith.mulf %159, %160 : f32
          %162 = arith.sitofp %in_48 : i32 to f32
          %163 = arith.mulf %162, %in_49 : f32
          %164 = arith.negf %161 : f32
          %165 = math.exp %164 : f32
          %166 = arith.addf %165, %cst_8 : f32
          %167 = arith.divf %cst_8, %166 : f32
          %168 = arith.mulf %163, %160 : f32
          %169 = arith.mulf %167, %161 : f32
          %170 = arith.mulf %169, %168 : f32
          linalg.yield %170 : f32
        } -> tensor<512xf32>
        %140 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%139 : tensor<512xf32>) outs(%40 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %158 = math.absf %in : f32
          %159 = arith.maximumf %158, %out : f32
          linalg.yield %159 : f32
        } -> tensor<f32>
        %141 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%139, %140 : tensor<512xf32>, tensor<f32>) outs(%32 : tensor<512xi8>) {
        ^bb0(%in: f32, %in_46: f32, %out: i8):
          %158 = arith.mulf %in_46, %cst_7 : f32
          %159 = arith.divf %cst_8, %158 : f32
          %160 = arith.mulf %in, %159 : f32
          %161 = arith.cmpf une, %160, %160 : f32
          %162 = arith.select %161, %cst_6, %160 : f32
          %163 = arith.cmpf oeq, %162, %cst_5 : f32
          %164 = arith.select %163, %cst_4, %162 : f32
          %165 = arith.cmpf oeq, %164, %cst_3 : f32
          %166 = arith.select %165, %cst_2, %164 : f32
          %167 = math.roundeven %166 : f32
          %168 = arith.cmpf ult, %167, %cst_1 : f32
          %169 = arith.select %168, %cst_1, %167 : f32
          %170 = arith.cmpf ugt, %169, %cst_0 : f32
          %171 = arith.select %170, %cst_0, %169 : f32
          %172 = arith.fptosi %171 : f32 to i8
          linalg.yield %172 : i8
        } -> tensor<512xi8>
        %142 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%141, %135 : tensor<512xi8>, tensor<64x512x16xi8>) outs(%38 : tensor<64x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<64x16xi32>
        %collapsed_39 = tensor.collapse_shape %142 [[0, 1]] : tensor<64x16xi32> into tensor<1024xi32>
        %extracted_slice_40 = tensor.extract_slice %expanded[0, 6] [1, 1] [1, 1] : tensor<1x8xf32> to tensor<f32>
        %143 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [7], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8xi32>> -> tensor<i32>
        %extracted_41 = tensor.extract %143[] : tensor<i32>
        %144 = arith.index_cast %extracted_41 : i32 to index
        %145 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [%144, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %146 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [%144, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %147 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%144, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %148 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%144, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %149 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%144, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %150 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%144, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %151 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%27, %145 : tensor<1024xi8>, tensor<32x1024x16xi8>) outs(%39 : tensor<32x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<32x16xi32>
        %collapsed_42 = tensor.collapse_shape %151 [[0, 1]] : tensor<32x16xi32> into tensor<512xi32>
        %152 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%27, %147 : tensor<1024xi8>, tensor<32x1024x16xi8>) outs(%39 : tensor<32x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<32x16xi32>
        %collapsed_43 = tensor.collapse_shape %152 [[0, 1]] : tensor<32x16xi32> into tensor<512xi32>
        %153 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed_42, %146, %28, %collapsed_43, %148 : tensor<512xi32>, tensor<512xf32>, tensor<f32>, tensor<512xi32>, tensor<512xf32>) outs(%34 : tensor<512xf32>) {
        ^bb0(%in: i32, %in_46: f32, %in_47: f32, %in_48: i32, %in_49: f32, %out: f32):
          %158 = arith.sitofp %in : i32 to f32
          %159 = arith.mulf %158, %in_46 : f32
          %160 = arith.mulf %in_47, %cst_7 : f32
          %161 = arith.mulf %159, %160 : f32
          %162 = arith.sitofp %in_48 : i32 to f32
          %163 = arith.mulf %162, %in_49 : f32
          %164 = arith.negf %161 : f32
          %165 = math.exp %164 : f32
          %166 = arith.addf %165, %cst_8 : f32
          %167 = arith.divf %cst_8, %166 : f32
          %168 = arith.mulf %163, %160 : f32
          %169 = arith.mulf %167, %161 : f32
          %170 = arith.mulf %169, %168 : f32
          linalg.yield %170 : f32
        } -> tensor<512xf32>
        %154 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%153 : tensor<512xf32>) outs(%40 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %158 = math.absf %in : f32
          %159 = arith.maximumf %158, %out : f32
          linalg.yield %159 : f32
        } -> tensor<f32>
        %155 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%153, %154 : tensor<512xf32>, tensor<f32>) outs(%32 : tensor<512xi8>) {
        ^bb0(%in: f32, %in_46: f32, %out: i8):
          %158 = arith.mulf %in_46, %cst_7 : f32
          %159 = arith.divf %cst_8, %158 : f32
          %160 = arith.mulf %in, %159 : f32
          %161 = arith.cmpf une, %160, %160 : f32
          %162 = arith.select %161, %cst_6, %160 : f32
          %163 = arith.cmpf oeq, %162, %cst_5 : f32
          %164 = arith.select %163, %cst_4, %162 : f32
          %165 = arith.cmpf oeq, %164, %cst_3 : f32
          %166 = arith.select %165, %cst_2, %164 : f32
          %167 = math.roundeven %166 : f32
          %168 = arith.cmpf ult, %167, %cst_1 : f32
          %169 = arith.select %168, %cst_1, %167 : f32
          %170 = arith.cmpf ugt, %169, %cst_0 : f32
          %171 = arith.select %170, %cst_0, %169 : f32
          %172 = arith.fptosi %171 : f32 to i8
          linalg.yield %172 : i8
        } -> tensor<512xi8>
        %156 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%155, %149 : tensor<512xi8>, tensor<64x512x16xi8>) outs(%38 : tensor<64x16xi32>) {
        ^bb0(%in: i8, %in_46: i8, %out: i32):
          %158 = arith.extsi %in : i8 to i32
          %159 = arith.extsi %in_46 : i8 to i32
          %160 = arith.muli %158, %159 : i32
          %161 = arith.addi %out, %160 : i32
          linalg.yield %161 : i32
        } -> tensor<64x16xi32>
        %collapsed_44 = tensor.collapse_shape %156 [[0, 1]] : tensor<64x16xi32> into tensor<1024xi32>
        %extracted_slice_45 = tensor.extract_slice %expanded[0, 7] [1, 1] [1, 1] : tensor<1x8xf32> to tensor<f32>
        %157 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%29, %extracted_slice, %collapsed_10, %52, %56, %extracted_slice_15, %collapsed_14, %66, %70, %extracted_slice_20, %collapsed_19, %80, %84, %extracted_slice_25, %collapsed_24, %94, %98, %extracted_slice_30, %collapsed_29, %108, %112, %extracted_slice_35, %collapsed_34, %122, %126, %extracted_slice_40, %collapsed_39, %136, %140, %extracted_slice_45, %collapsed_44, %150, %154 : tensor<1024xf32>, tensor<f32>, tensor<1024xi32>, tensor<1024xf32>, tensor<f32>, tensor<f32>, tensor<1024xi32>, tensor<1024xf32>, tensor<f32>, tensor<f32>, tensor<1024xi32>, tensor<1024xf32>, tensor<f32>, tensor<f32>, tensor<1024xi32>, tensor<1024xf32>, tensor<f32>, tensor<f32>, tensor<1024xi32>, tensor<1024xf32>, tensor<f32>, tensor<f32>, tensor<1024xi32>, tensor<1024xf32>, tensor<f32>, tensor<f32>, tensor<1024xi32>, tensor<1024xf32>, tensor<f32>, tensor<f32>, tensor<1024xi32>, tensor<1024xf32>, tensor<f32>) outs(%30 : tensor<1024xf32>) {
        ^bb0(%in: f32, %in_46: f32, %in_47: i32, %in_48: f32, %in_49: f32, %in_50: f32, %in_51: i32, %in_52: f32, %in_53: f32, %in_54: f32, %in_55: i32, %in_56: f32, %in_57: f32, %in_58: f32, %in_59: i32, %in_60: f32, %in_61: f32, %in_62: f32, %in_63: i32, %in_64: f32, %in_65: f32, %in_66: f32, %in_67: i32, %in_68: f32, %in_69: f32, %in_70: f32, %in_71: i32, %in_72: f32, %in_73: f32, %in_74: f32, %in_75: i32, %in_76: f32, %in_77: f32, %out: f32):
          %158 = arith.sitofp %in_67 : i32 to f32
          %159 = arith.mulf %158, %in_68 : f32
          %160 = arith.sitofp %in_63 : i32 to f32
          %161 = arith.mulf %160, %in_64 : f32
          %162 = arith.mulf %in_65, %cst_7 : f32
          %163 = arith.mulf %161, %162 : f32
          %164 = arith.mulf %in_62, %163 : f32
          %165 = arith.sitofp %in_47 : i32 to f32
          %166 = arith.mulf %165, %in_48 : f32
          %167 = arith.mulf %in_49, %cst_7 : f32
          %168 = arith.mulf %166, %167 : f32
          %169 = arith.mulf %in_46, %168 : f32
          %170 = arith.sitofp %in_51 : i32 to f32
          %171 = arith.mulf %170, %in_52 : f32
          %172 = arith.mulf %in_53, %cst_7 : f32
          %173 = arith.mulf %171, %172 : f32
          %174 = arith.mulf %in_50, %173 : f32
          %175 = arith.addf %169, %cst_6 : f32
          %176 = arith.sitofp %in_55 : i32 to f32
          %177 = arith.mulf %176, %in_56 : f32
          %178 = arith.mulf %in_57, %cst_7 : f32
          %179 = arith.mulf %177, %178 : f32
          %180 = arith.mulf %in_54, %179 : f32
          %181 = arith.addf %175, %174 : f32
          %182 = arith.sitofp %in_59 : i32 to f32
          %183 = arith.mulf %182, %in_60 : f32
          %184 = arith.mulf %in_61, %cst_7 : f32
          %185 = arith.mulf %183, %184 : f32
          %186 = arith.mulf %in_58, %185 : f32
          %187 = arith.addf %181, %180 : f32
          %188 = arith.addf %187, %186 : f32
          %189 = arith.mulf %in_69, %cst_7 : f32
          %190 = arith.mulf %159, %189 : f32
          %191 = arith.mulf %in_66, %190 : f32
          %192 = arith.addf %188, %164 : f32
          %193 = arith.sitofp %in_71 : i32 to f32
          %194 = arith.mulf %193, %in_72 : f32
          %195 = arith.mulf %in_73, %cst_7 : f32
          %196 = arith.mulf %194, %195 : f32
          %197 = arith.mulf %in_70, %196 : f32
          %198 = arith.addf %192, %191 : f32
          %199 = arith.sitofp %in_75 : i32 to f32
          %200 = arith.mulf %199, %in_76 : f32
          %201 = arith.mulf %in_77, %cst_7 : f32
          %202 = arith.mulf %200, %201 : f32
          %203 = arith.mulf %in_74, %202 : f32
          %204 = arith.addf %198, %197 : f32
          %205 = arith.addf %204, %203 : f32
          %206 = arith.mulf %205, %cst : f32
          %207 = arith.addf %in, %206 : f32
          linalg.yield %207 : f32
        } -> tensor<1024xf32>
        iree_tensor_ext.dispatch.tensor.store %157, %25, offsets = [0], sizes = [1024], strides = [1] : tensor<1024xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xf32>>
        return
      }
    }
  }
}
