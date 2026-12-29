hal.executable public @prefill$async_dispatch_18 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_18_matmul_like_16x12x16x576_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_18_matmul_like_16x12x16x576_i8xi8xi32() {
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
            %4[<umin = 73792, umax = 73792, udiv = 73792>, <umin = 73792, umax = 73792, udiv = 73792>, <umin = 81472, umax = 81472, udiv = 81472>, <umin = 81472, umax = 81472, udiv = 81472>, <umin = 73792, umax = 73792, udiv = 73792>, <umin = 73792, umax = 73792, udiv = 73792>, <umin = 81472, umax = 81472, udiv = 81472>, <umin = 81472, umax = 81472, udiv = 81472>], 
            %5[<umin = 73728, umax = 73728, udiv = 73728>, <umin = 73728, umax = 73728, udiv = 73728>, <umin = 81408, umax = 81408, udiv = 81408>, <umin = 81408, umax = 81408, udiv = 81408>, <umin = 73728, umax = 73728, udiv = 73728>, <umin = 73728, umax = 73728, udiv = 73728>, <umin = 81408, umax = 81408, udiv = 81408>, <umin = 81408, umax = 81408, udiv = 81408>], 
            %6[<umin = 224256, umax = 224256, udiv = 224256>, <umin = 223488, umax = 223488, udiv = 223488>, <umin = 218112, umax = 218112, udiv = 218112>, <umin = 217344, umax = 217344, udiv = 217344>, <umin = 224256, umax = 224256, udiv = 224256>, <umin = 223488, umax = 223488, udiv = 223488>, <umin = 218112, umax = 218112, udiv = 218112>, <umin = 217344, umax = 217344, udiv = 217344>], 
            %7[<umin = 83008, umax = 83008, udiv = 83008>, <umin = 95296, umax = 95296, udiv = 95296>, <umin = 90688, umax = 90688, udiv = 90688>, <umin = 108096, umax = 108096, udiv = 108096>, <umin = 83008, umax = 83008, udiv = 83008>, <umin = 95296, umax = 95296, udiv = 95296>, <umin = 90688, umax = 90688, udiv = 90688>, <umin = 108096, umax = 108096, udiv = 108096>]
          : index, index, index, index
        %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x576xi8>>
        %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12x576x16xi8>>
        %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%8#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12x16xf32>>
        %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>
        %13 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x12x16xf32>>
        %14 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [16, 576], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x576xi8>> -> tensor<16x576xi8>
        %15 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0, 0], sizes = [12, 576, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12x576x16xi8>> -> tensor<12x576x16xi8>
        %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [12, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12x16xf32>> -> tensor<12x16xf32>
        %17 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>> -> tensor<16xf32>
        %18 = tensor.empty() : tensor<16x12x16xf32>
        %19 = tensor.empty() : tensor<16x12x16xi32>
        %20 = linalg.fill ins(%c0_i32 : i32) outs(%19 : tensor<16x12x16xi32>) -> tensor<16x12x16xi32>
        %21 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%14, %15 : tensor<16x576xi8>, tensor<12x576x16xi8>) outs(%20 : tensor<16x12x16xi32>) {
        ^bb0(%in: i8, %in_0: i8, %out: i32):
          %23 = arith.extsi %in : i8 to i32
          %24 = arith.extsi %in_0 : i8 to i32
          %25 = arith.muli %23, %24 : i32
          %26 = arith.addi %out, %25 : i32
          linalg.yield %26 : i32
        } -> tensor<16x12x16xi32>
        %22 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%21, %16, %17 : tensor<16x12x16xi32>, tensor<12x16xf32>, tensor<16xf32>) outs(%18 : tensor<16x12x16xf32>) {
        ^bb0(%in: i32, %in_0: f32, %in_1: f32, %out: f32):
          %23 = arith.sitofp %in : i32 to f32
          %24 = arith.mulf %23, %in_0 : f32
          %25 = arith.mulf %24, %in_1 : f32
          linalg.yield %25 : f32
        } -> tensor<16x12x16xf32>
        iree_tensor_ext.dispatch.tensor.store %22, %13, offsets = [0, 0, 0], sizes = [16, 12, 16], strides = [1, 1, 1] : tensor<16x12x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x12x16xf32>>
        return
      }
    }
  }
}
