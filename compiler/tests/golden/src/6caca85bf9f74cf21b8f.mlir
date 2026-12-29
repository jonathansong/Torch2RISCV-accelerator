hal.executable public @prefill$async_dispatch_135 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_135_matmul_like_16x64x16x2048_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_135_matmul_like_16x64x16x2048_i8xi8xi32() {
        %c146432 = arith.constant 146432 : index
        %c0 = arith.constant 0 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = arith.index_castui %0 : i32 to index
        %4 = arith.index_castui %1 : i32 to index
        %5 = arith.index_castui %2 : i32 to index
        %6:3 = util.assume.int 
            %3[<umin = 65600, umax = 65600, udiv = 65600>, <umin = 211968, umax = 211968, udiv = 211968>, <umin = 65600, umax = 65600, udiv = 65600>, <umin = 211968, umax = 211968, udiv = 211968>], 
            %4[<umin = 65536, umax = 65536, udiv = 65536>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 65536, umax = 65536, udiv = 65536>, <umin = 131072, umax = 131072, udiv = 131072>], 
            %5[<umin = 665088, umax = 665088, udiv = 665088>, <umin = 648704, umax = 648704, udiv = 648704>, <umin = 665088, umax = 665088, udiv = 665088>, <umin = 648704, umax = 648704, udiv = 648704>]
          : index, index, index
        %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x2048xi8>>
        %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x2048x16xi8>>
        %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c146432) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64x16xf32>>
        %10 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%6#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16xf32>>
        %11 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>
        %12 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64x16xf32>>
        %13 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [16, 2048], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x2048xi8>> -> tensor<16x2048xi8>
        %14 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [64, 2048, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x2048x16xi8>> -> tensor<64x2048x16xi8>
        %15 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0, 0], sizes = [16, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64x16xf32>> -> tensor<16x64x16xf32>
        %16 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0], sizes = [64, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16xf32>> -> tensor<64x16xf32>
        %17 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>> -> tensor<16xf32>
        %18 = tensor.empty() : tensor<16x64x16xf32>
        %19 = tensor.empty() : tensor<16x64x16xi32>
        %20 = linalg.fill ins(%c0_i32 : i32) outs(%19 : tensor<16x64x16xi32>) -> tensor<16x64x16xi32>
        %21 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%13, %14 : tensor<16x2048xi8>, tensor<64x2048x16xi8>) outs(%20 : tensor<16x64x16xi32>) {
        ^bb0(%in: i8, %in_0: i8, %out: i32):
          %23 = arith.extsi %in : i8 to i32
          %24 = arith.extsi %in_0 : i8 to i32
          %25 = arith.muli %23, %24 : i32
          %26 = arith.addi %out, %25 : i32
          linalg.yield %26 : i32
        } -> tensor<16x64x16xi32>
        %22 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%15, %21, %16, %17 : tensor<16x64x16xf32>, tensor<16x64x16xi32>, tensor<64x16xf32>, tensor<16xf32>) outs(%18 : tensor<16x64x16xf32>) {
        ^bb0(%in: f32, %in_0: i32, %in_1: f32, %in_2: f32, %out: f32):
          %23 = arith.sitofp %in_0 : i32 to f32
          %24 = arith.mulf %23, %in_1 : f32
          %25 = arith.mulf %24, %in_2 : f32
          %26 = arith.addf %in, %25 : f32
          linalg.yield %26 : f32
        } -> tensor<16x64x16xf32>
        iree_tensor_ext.dispatch.tensor.store %22, %12, offsets = [0, 0, 0], sizes = [16, 64, 16], strides = [1, 1, 1] : tensor<16x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64x16xf32>>
        return
      }
    }
  }
}
