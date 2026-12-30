hal.executable public @prefill$async_dispatch_114 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_114_matmul_like_16x36x16x1536_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_114_matmul_like_16x36x16x1536_i8xi8xi32() {
        %c0 = arith.constant 0 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = arith.index_castui %0 : i32 to index
        %6 = arith.index_castui %1 : i32 to index
        %7 = arith.index_castui %2 : i32 to index
        %8 = arith.index_castui %3 : i32 to index
        %9 = arith.index_castui %4 : i32 to index
        %10:5 = util.assume.int 
            %5[<umin = 81664, umax = 81664, udiv = 81664>, <umin = 64, umax = 64, udiv = 64>, <umin = 81664, umax = 81664, udiv = 81664>, <umin = 64, umax = 64, udiv = 64>, <umin = 81664, umax = 81664, udiv = 81664>, <umin = 64, umax = 64, udiv = 64>, <umin = 81664, umax = 81664, udiv = 81664>, <umin = 64, umax = 64, udiv = 64>], 
            %6[<umin = 0, umax = 0>, <umin = 73728, umax = 73728, udiv = 73728>, <umin = 0, umax = 0>, <umin = 73728, umax = 73728, udiv = 73728>, <umin = 0, umax = 0>, <umin = 73728, umax = 73728, udiv = 73728>, <umin = 0, umax = 0>, <umin = 73728, umax = 73728, udiv = 73728>], 
            %7[<umin = 81600, umax = 81600, udiv = 81600>, <umin = 0, umax = 0>, <umin = 81600, umax = 81600, udiv = 81600>, <umin = 0, umax = 0>, <umin = 81600, umax = 81600, udiv = 81600>, <umin = 0, umax = 0>, <umin = 81600, umax = 81600, udiv = 81600>, <umin = 0, umax = 0>], 
            %8[<umin = 218880, umax = 218880, udiv = 218880>, <umin = 212736, umax = 212736, udiv = 212736>, <umin = 218880, umax = 218880, udiv = 218880>, <umin = 212736, umax = 212736, udiv = 212736>, <umin = 218880, umax = 218880, udiv = 218880>, <umin = 212736, umax = 212736, udiv = 212736>, <umin = 218880, umax = 218880, udiv = 218880>, <umin = 212736, umax = 212736, udiv = 212736>], 
            %9[<umin = 36864, umax = 36864, udiv = 36864>, <umin = 24640, umax = 24640, udiv = 24640>, <umin = 36864, umax = 36864, udiv = 36864>, <umin = 24640, umax = 24640, udiv = 24640>, <umin = 36864, umax = 36864, udiv = 36864>, <umin = 24640, umax = 24640, udiv = 24640>, <umin = 36864, umax = 36864, udiv = 36864>, <umin = 24640, umax = 24640, udiv = 24640>]
          : index, index, index, index, index
        %11 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x1536xi8>>
        %12 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<36x1536x16xi8>>
        %13 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x36x16xf32>>
        %14 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%10#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<36x16xf32>>
        %15 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>
        %16 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%10#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x36x16xf32>>
        %17 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [16, 1536], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x1536xi8>> -> tensor<16x1536xi8>
        %18 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0, 0], sizes = [36, 1536, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<36x1536x16xi8>> -> tensor<36x1536x16xi8>
        %19 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0, 0, 0], sizes = [16, 36, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x36x16xf32>> -> tensor<16x36x16xf32>
        %20 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0, 0], sizes = [36, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<36x16xf32>> -> tensor<36x16xf32>
        %21 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>> -> tensor<16xf32>
        %22 = tensor.empty() : tensor<16x36x16xf32>
        %23 = tensor.empty() : tensor<16x36x16xi32>
        %24 = linalg.fill ins(%c0_i32 : i32) outs(%23 : tensor<16x36x16xi32>) -> tensor<16x36x16xi32>
        %25 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%17, %18 : tensor<16x1536xi8>, tensor<36x1536x16xi8>) outs(%24 : tensor<16x36x16xi32>) {
        ^bb0(%in: i8, %in_0: i8, %out: i32):
          %27 = arith.extsi %in : i8 to i32
          %28 = arith.extsi %in_0 : i8 to i32
          %29 = arith.muli %27, %28 : i32
          %30 = arith.addi %out, %29 : i32
          linalg.yield %30 : i32
        } -> tensor<16x36x16xi32>
        %26 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%19, %25, %20, %21 : tensor<16x36x16xf32>, tensor<16x36x16xi32>, tensor<36x16xf32>, tensor<16xf32>) outs(%22 : tensor<16x36x16xf32>) {
        ^bb0(%in: f32, %in_0: i32, %in_1: f32, %in_2: f32, %out: f32):
          %27 = arith.sitofp %in_0 : i32 to f32
          %28 = arith.mulf %27, %in_1 : f32
          %29 = arith.mulf %28, %in_2 : f32
          %30 = arith.addf %in, %29 : f32
          linalg.yield %30 : f32
        } -> tensor<16x36x16xf32>
        iree_tensor_ext.dispatch.tensor.store %26, %16, offsets = [0, 0, 0], sizes = [16, 36, 16], strides = [1, 1, 1] : tensor<16x36x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x36x16xf32>>
        return
      }
    }
  }
}
