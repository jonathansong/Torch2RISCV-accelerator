hal.executable public @prefill$async_dispatch_210 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_210_matmul_like_16x128x16x640_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_210_matmul_like_16x128x16x640_i8xi8xi32() {
        %cst = arith.constant 1.000000e+00 : f32
        %cst_0 = arith.constant -1.59576917 : f32
        %cst_1 = arith.constant -0.0713548139 : f32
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
            %6[<umin = 6144, umax = 6144, udiv = 6144>, <umin = 41024, umax = 41024, udiv = 41024>, <umin = 6144, umax = 6144, udiv = 6144>, <umin = 41024, umax = 41024, udiv = 41024>], 
            %7[<umin = 30784, umax = 30784, udiv = 30784>, <umin = 0, umax = 0>, <umin = 30784, umax = 30784, udiv = 30784>, <umin = 0, umax = 0>], 
            %8[<umin = 241664, umax = 241664, udiv = 241664>, <umin = 165888, umax = 165888, udiv = 165888>, <umin = 241664, umax = 241664, udiv = 241664>, <umin = 165888, umax = 165888, udiv = 165888>], 
            %9[<umin = 1112064, umax = 1112064, udiv = 1112064>, <umin = 1084416, umax = 1084416, udiv = 1084416>, <umin = 1112064, umax = 1112064, udiv = 1112064>, <umin = 1084416, umax = 1084416, udiv = 1084416>], 
            %10[<umin = 1103872, umax = 1103872, udiv = 1103872>, <umin = 1076224, umax = 1076224, udiv = 1076224>, <umin = 1103872, umax = 1103872, udiv = 1103872>, <umin = 1076224, umax = 1076224, udiv = 1076224>], 
            %11[<umin = 372736, umax = 372736, udiv = 372736>, <umin = 296960, umax = 296960, udiv = 296960>, <umin = 372736, umax = 372736, udiv = 372736>, <umin = 296960, umax = 296960, udiv = 296960>]
          : index, index, index, index, index, index
        %13 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x640xi8>>
        %14 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x640x16xi8>>
        %15 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%12#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16xf32>>
        %16 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>
        %17 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x128x16xi32>>
        %18 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%12#4) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16xf32>>
        %19 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%12#5) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x128x16xf32>>
        %20 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0, 0], sizes = [16, 640], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x640xi8>> -> tensor<16x640xi8>
        %21 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0, 0, 0], sizes = [128, 640, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x640x16xi8>> -> tensor<128x640x16xi8>
        %22 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [0, 0], sizes = [128, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16xf32>> -> tensor<128x16xf32>
        %23 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>> -> tensor<16xf32>
        %24 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [0, 0, 0], sizes = [16, 128, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x128x16xi32>> -> tensor<16x128x16xi32>
        %25 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [0, 0], sizes = [128, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16xf32>> -> tensor<128x16xf32>
        %26 = tensor.empty() : tensor<16x128x16xf32>
        %27 = tensor.empty() : tensor<16x128x16xi32>
        %28 = linalg.fill ins(%c0_i32 : i32) outs(%27 : tensor<16x128x16xi32>) -> tensor<16x128x16xi32>
        %29 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%20, %21 : tensor<16x640xi8>, tensor<128x640x16xi8>) outs(%28 : tensor<16x128x16xi32>) {
        ^bb0(%in: i8, %in_2: i8, %out: i32):
          %31 = arith.extsi %in : i8 to i32
          %32 = arith.extsi %in_2 : i8 to i32
          %33 = arith.muli %31, %32 : i32
          %34 = arith.addi %out, %33 : i32
          linalg.yield %34 : i32
        } -> tensor<16x128x16xi32>
        %30 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%29, %22, %23, %24, %25 : tensor<16x128x16xi32>, tensor<128x16xf32>, tensor<16xf32>, tensor<16x128x16xi32>, tensor<128x16xf32>) outs(%26 : tensor<16x128x16xf32>) {
        ^bb0(%in: i32, %in_2: f32, %in_3: f32, %in_4: i32, %in_5: f32, %out: f32):
          %31 = arith.sitofp %in : i32 to f32
          %32 = arith.mulf %31, %in_2 : f32
          %33 = arith.mulf %32, %in_3 : f32
          %34 = arith.mulf %33, %33 : f32
          %35 = arith.mulf %34, %cst_1 : f32
          %36 = arith.addf %35, %cst_0 : f32
          %37 = arith.mulf %33, %36 : f32
          %38 = math.exp %37 : f32
          %39 = arith.addf %38, %cst : f32
          %40 = arith.divf %cst, %39 : f32
          %41 = arith.sitofp %in_4 : i32 to f32
          %42 = arith.mulf %41, %in_5 : f32
          %43 = arith.mulf %42, %in_3 : f32
          %44 = arith.mulf %33, %40 : f32
          %45 = arith.mulf %44, %43 : f32
          linalg.yield %45 : f32
        } -> tensor<16x128x16xf32>
        iree_tensor_ext.dispatch.tensor.store %30, %19, offsets = [0, 0, 0], sizes = [16, 128, 16], strides = [1, 1, 1] : tensor<16x128x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x128x16xf32>>
        return
      }
    }
  }
}
