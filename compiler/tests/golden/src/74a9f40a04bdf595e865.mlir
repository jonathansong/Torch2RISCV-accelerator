hal.executable public @main$async_dispatch_26 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 64 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_26_matvec_like_64x16x3584_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_26_matvec_like_64x16x3584_i8xi8xi32() {
        %cst = arith.constant 0.000000e+00 : f32
        %cst_0 = arith.constant 0.00787401571 : f32
        %c0 = arith.constant 0 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
        %7 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
        %8 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(8) : i32
        %9 = arith.index_castui %0 : i32 to index
        %10 = arith.index_castui %1 : i32 to index
        %11 = arith.index_castui %2 : i32 to index
        %12 = arith.index_castui %3 : i32 to index
        %13 = arith.index_castui %4 : i32 to index
        %14 = arith.index_castui %5 : i32 to index
        %15 = arith.index_castui %6 : i32 to index
        %16 = arith.index_castui %7 : i32 to index
        %17 = arith.index_castui %8 : i32 to index
        %18:9 = util.assume.int 
            %9[<umin = 1216, umax = 1216, udiv = 1216>, <umin = 5312, umax = 5312, udiv = 5312>], 
            %10[<umin = 1152, umax = 1152, udiv = 1152>, <umin = 5248, umax = 5248, udiv = 5248>], 
            %11[<umin = 8448, umax = 8448, udiv = 8448>, <umin = 5440, umax = 5440, udiv = 5440>], 
            %12[<umin = 4352, umax = 4352, udiv = 4352>, <umin = 1152, umax = 1152, udiv = 1152>], 
            %13[<umin = 1344, umax = 1344, udiv = 1344>, <umin = 9024, umax = 9024, udiv = 9024>], 
            %14[<umin = 15616, umax = 15616, udiv = 15616>, <umin = 12736, umax = 12736, udiv = 12736>], 
            %15[<umin = 1408, umax = 1408, udiv = 1408>, <umin = 12672, umax = 12672, udiv = 12672>], 
            %16[<umin = 175296, umax = 175296, udiv = 175296>, <umin = 136384, umax = 136384, udiv = 136384>], 
            %17[<umin = 19712, umax = 19712, udiv = 19712>, <umin = 16832, umax = 16832, udiv = 16832>]
          : index, index, index, index, index, index, index, index, index
        %19 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%18#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2xi32>>
        %20 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%18#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x2xf32>>
        %21 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%18#7) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x64x16xf32>>
        %22 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x64x3584x16xi8>>
        %23 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%18#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3584xi8>>
        %24 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%18#3) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16xf32>>
        %25 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%18#4) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %26 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%18#5) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16xi32>>
        %27 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%18#6) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %28 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%18#8) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x16xf32>>
        %29 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0], sizes = [3584], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3584xi8>> -> tensor<3584xi8>
        %30 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 0], sizes = [64, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16xf32>> -> tensor<64x16xf32>
        %31 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %32 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [0, 0], sizes = [64, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16xi32>> -> tensor<64x16xi32>
        %33 = iree_tensor_ext.dispatch.tensor.load %27, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %34 = tensor.empty() : tensor<64x16xf32>
        %35 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [1], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2xi32>> -> tensor<i32>
        %36 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 1], sizes = [1, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x2xf32>> -> tensor<f32>
        %37 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [0], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2xi32>> -> tensor<i32>
        %38 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 0], sizes = [1, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x2xf32>> -> tensor<f32>
        %39 = tensor.empty() : tensor<64x16xi32>
        %extracted = tensor.extract %35[] : tensor<i32>
        %40 = arith.index_cast %extracted : i32 to index
        %41 = linalg.fill ins(%c0_i32 : i32) outs(%39 : tensor<64x16xi32>) -> tensor<64x16xi32>
        %extracted_1 = tensor.extract %37[] : tensor<i32>
        %42 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%40, 0, 0], sizes = [1, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x64x16xf32>> -> tensor<64x16xf32>
        %43 = arith.index_cast %extracted_1 : i32 to index
        %44 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%43, 0, 0], sizes = [1, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x64x16xf32>> -> tensor<64x16xf32>
        %45 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%43, 0, 0, 0], sizes = [1, 64, 3584, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x64x3584x16xi8>> -> tensor<64x3584x16xi8>
        %46 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%29, %45 : tensor<3584xi8>, tensor<64x3584x16xi8>) outs(%41 : tensor<64x16xi32>) {
        ^bb0(%in: i8, %in_2: i8, %out: i32):
          %48 = arith.extsi %in : i8 to i32
          %49 = arith.extsi %in_2 : i8 to i32
          %50 = arith.muli %48, %49 : i32
          %51 = arith.addi %out, %50 : i32
          linalg.yield %51 : i32
        } -> tensor<64x16xi32>
        %47 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%30, %38, %46, %44, %31, %36, %32, %42, %33 : tensor<64x16xf32>, tensor<f32>, tensor<64x16xi32>, tensor<64x16xf32>, tensor<f32>, tensor<f32>, tensor<64x16xi32>, tensor<64x16xf32>, tensor<f32>) outs(%34 : tensor<64x16xf32>) {
        ^bb0(%in: f32, %in_2: f32, %in_3: i32, %in_4: f32, %in_5: f32, %in_6: f32, %in_7: i32, %in_8: f32, %in_9: f32, %out: f32):
          %48 = arith.sitofp %in_3 : i32 to f32
          %49 = arith.mulf %48, %in_4 : f32
          %50 = arith.mulf %in_5, %cst_0 : f32
          %51 = arith.mulf %49, %50 : f32
          %52 = arith.mulf %in_2, %51 : f32
          %53 = arith.sitofp %in_7 : i32 to f32
          %54 = arith.mulf %53, %in_8 : f32
          %55 = arith.mulf %in_9, %cst_0 : f32
          %56 = arith.mulf %54, %55 : f32
          %57 = arith.mulf %in_6, %56 : f32
          %58 = arith.addf %52, %cst : f32
          %59 = arith.addf %58, %57 : f32
          %60 = arith.addf %in, %59 : f32
          linalg.yield %60 : f32
        } -> tensor<64x16xf32>
        iree_tensor_ext.dispatch.tensor.store %47, %28, offsets = [0, 0], sizes = [64, 16], strides = [1, 1] : tensor<64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x16xf32>>
        return
      }
    }
  }
}
