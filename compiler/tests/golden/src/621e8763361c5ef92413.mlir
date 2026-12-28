hal.executable public @main$async_dispatch_29 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_29_matvec_like_128x16x640_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_29_matvec_like_128x16x640_i8xi8xi32() {
        %cst = arith.constant 1.000000e+00 : f32
        %cst_0 = arith.constant -1.59576917 : f32
        %cst_1 = arith.constant -0.0713548139 : f32
        %cst_2 = arith.constant 0.00787401571 : f32
        %c0 = arith.constant 0 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = arith.index_castui %0 : i32 to index
        %7 = arith.index_castui %1 : i32 to index
        %8 = arith.index_castui %2 : i32 to index
        %9 = arith.index_castui %3 : i32 to index
        %10 = arith.index_castui %4 : i32 to index
        %11 = arith.index_castui %5 : i32 to index
        %12:6 = util.assume.int 
            %6[<umin = 3648, umax = 3648, udiv = 3648>, <umin = 2624, umax = 2624, udiv = 2624>], 
            %7[<umin = 3584, umax = 3584, udiv = 3584>, <umin = 0, umax = 0>], 
            %8[<umin = 11136, umax = 11136, udiv = 11136>, <umin = 7744, umax = 7744, udiv = 7744>], 
            %9[<umin = 1112064, umax = 1112064, udiv = 1112064>, <umin = 1084416, umax = 1084416, udiv = 1084416>], 
            %10[<umin = 1103872, umax = 1103872, udiv = 1103872>, <umin = 1076224, umax = 1076224, udiv = 1076224>], 
            %11[<umin = 19328, umax = 19328, udiv = 19328>, <umin = 15936, umax = 15936, udiv = 15936>]
          : index, index, index, index, index, index
        %13 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<640xi8>>
        %14 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x640x16xi8>>
        %15 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%12#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16xf32>>
        %16 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %17 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16xi32>>
        %18 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%12#4) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16xf32>>
        %19 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%12#5) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x16xf32>>
        %20 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0], sizes = [640], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<640xi8>> -> tensor<640xi8>
        %21 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0, 0, 0], sizes = [128, 640, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x640x16xi8>> -> tensor<128x640x16xi8>
        %22 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [0, 0], sizes = [128, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16xf32>> -> tensor<128x16xf32>
        %23 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %24 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [0, 0], sizes = [128, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16xi32>> -> tensor<128x16xi32>
        %25 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [0, 0], sizes = [128, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16xf32>> -> tensor<128x16xf32>
        %26 = tensor.empty() : tensor<128x16xf32>
        %27 = tensor.empty() : tensor<128x16xi32>
        %28 = linalg.fill ins(%c0_i32 : i32) outs(%27 : tensor<128x16xi32>) -> tensor<128x16xi32>
        %29 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%20, %21 : tensor<640xi8>, tensor<128x640x16xi8>) outs(%28 : tensor<128x16xi32>) {
        ^bb0(%in: i8, %in_3: i8, %out: i32):
          %31 = arith.extsi %in : i8 to i32
          %32 = arith.extsi %in_3 : i8 to i32
          %33 = arith.muli %31, %32 : i32
          %34 = arith.addi %out, %33 : i32
          linalg.yield %34 : i32
        } -> tensor<128x16xi32>
        %30 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%29, %22, %23, %24, %25 : tensor<128x16xi32>, tensor<128x16xf32>, tensor<f32>, tensor<128x16xi32>, tensor<128x16xf32>) outs(%26 : tensor<128x16xf32>) {
        ^bb0(%in: i32, %in_3: f32, %in_4: f32, %in_5: i32, %in_6: f32, %out: f32):
          %31 = arith.sitofp %in : i32 to f32
          %32 = arith.mulf %31, %in_3 : f32
          %33 = arith.mulf %in_4, %cst_2 : f32
          %34 = arith.mulf %32, %33 : f32
          %35 = arith.mulf %34, %34 : f32
          %36 = arith.mulf %35, %cst_1 : f32
          %37 = arith.addf %36, %cst_0 : f32
          %38 = arith.mulf %34, %37 : f32
          %39 = math.exp %38 : f32
          %40 = arith.addf %39, %cst : f32
          %41 = arith.divf %cst, %40 : f32
          %42 = arith.sitofp %in_5 : i32 to f32
          %43 = arith.mulf %42, %in_6 : f32
          %44 = arith.mulf %43, %33 : f32
          %45 = arith.mulf %34, %41 : f32
          %46 = arith.mulf %45, %44 : f32
          linalg.yield %46 : f32
        } -> tensor<128x16xf32>
        iree_tensor_ext.dispatch.tensor.store %30, %19, offsets = [0, 0], sizes = [128, 16], strides = [1, 1] : tensor<128x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x16xf32>>
        return
      }
    }
  }
}
