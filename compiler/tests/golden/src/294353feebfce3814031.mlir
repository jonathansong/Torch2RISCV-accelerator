hal.executable public @prefill$async_dispatch_105 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_105_matmul_like_16x36x16x576_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_105_matmul_like_16x36x16x576_i8xi8xi32() {
        %c36864 = arith.constant 36864 : index
        %c0 = arith.constant 0 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = arith.index_castui %0 : i32 to index
        %5 = arith.index_castui %1 : i32 to index
        %6 = arith.index_castui %2 : i32 to index
        %7 = arith.index_castui %3 : i32 to index
        %8:4 = util.assume.int 
            %4[<umin = 81664, umax = 81664, udiv = 81664>, <umin = 64, umax = 64, udiv = 64>, <umin = 81664, umax = 81664, udiv = 81664>, <umin = 64, umax = 64, udiv = 64>, <umin = 81664, umax = 81664, udiv = 81664>, <umin = 64, umax = 64, udiv = 64>, <umin = 81664, umax = 81664, udiv = 81664>, <umin = 64, umax = 64, udiv = 64>], 
            %5[<umin = 81600, umax = 81600, udiv = 81600>, <umin = 0, umax = 0>, <umin = 81600, umax = 81600, udiv = 81600>, <umin = 0, umax = 0>, <umin = 81600, umax = 81600, udiv = 81600>, <umin = 0, umax = 0>, <umin = 81600, umax = 81600, udiv = 81600>, <umin = 0, umax = 0>], 
            %6[<umin = 221184, umax = 221184, udiv = 221184>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 221184, umax = 221184, udiv = 221184>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 221184, umax = 221184, udiv = 221184>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 221184, umax = 221184, udiv = 221184>, <umin = 215040, umax = 215040, udiv = 215040>], 
            %7[<umin = 0, umax = 0>, <umin = 73728, umax = 73728, udiv = 73728>, <umin = 0, umax = 0>, <umin = 73728, umax = 73728, udiv = 73728>, <umin = 0, umax = 0>, <umin = 73728, umax = 73728, udiv = 73728>, <umin = 0, umax = 0>, <umin = 73728, umax = 73728, udiv = 73728>]
          : index, index, index, index
        %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x576xi8>>
        %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<36x576x16xi8>>
        %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c36864) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x36x16xf32>>
        %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%8#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<36x16xf32>>
        %13 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>
        %14 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x36x16xf32>>
        %15 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [16, 576], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x576xi8>> -> tensor<16x576xi8>
        %16 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0, 0], sizes = [36, 576, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<36x576x16xi8>> -> tensor<36x576x16xi8>
        %17 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0, 0], sizes = [16, 36, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x36x16xf32>> -> tensor<16x36x16xf32>
        %18 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0], sizes = [36, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<36x16xf32>> -> tensor<36x16xf32>
        %19 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>> -> tensor<16xf32>
        %20 = tensor.empty() : tensor<16x36x16xf32>
        %21 = tensor.empty() : tensor<16x36x16xi32>
        %22 = linalg.fill ins(%c0_i32 : i32) outs(%21 : tensor<16x36x16xi32>) -> tensor<16x36x16xi32>
        %23 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%15, %16 : tensor<16x576xi8>, tensor<36x576x16xi8>) outs(%22 : tensor<16x36x16xi32>) {
        ^bb0(%in: i8, %in_0: i8, %out: i32):
          %25 = arith.extsi %in : i8 to i32
          %26 = arith.extsi %in_0 : i8 to i32
          %27 = arith.muli %25, %26 : i32
          %28 = arith.addi %out, %27 : i32
          linalg.yield %28 : i32
        } -> tensor<16x36x16xi32>
        %24 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%17, %23, %18, %19 : tensor<16x36x16xf32>, tensor<16x36x16xi32>, tensor<36x16xf32>, tensor<16xf32>) outs(%20 : tensor<16x36x16xf32>) {
        ^bb0(%in: f32, %in_0: i32, %in_1: f32, %in_2: f32, %out: f32):
          %25 = arith.sitofp %in_0 : i32 to f32
          %26 = arith.mulf %25, %in_1 : f32
          %27 = arith.mulf %26, %in_2 : f32
          %28 = arith.addf %in, %27 : f32
          linalg.yield %28 : f32
        } -> tensor<16x36x16xf32>
        iree_tensor_ext.dispatch.tensor.store %24, %14, offsets = [0, 0, 0], sizes = [16, 36, 16], strides = [1, 1, 1] : tensor<16x36x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x36x16xf32>>
        return
      }
    }
  }
}
