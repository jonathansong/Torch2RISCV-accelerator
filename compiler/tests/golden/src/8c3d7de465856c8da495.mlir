hal.executable public @prefill$async_dispatch_18 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_18_matmul_like_16x12x16x576_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_18_matmul_like_16x12x16x576_i8xi8xi32() {
        %c73728 = arith.constant 73728 : index
        %c0 = arith.constant 0 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = arith.index_castui %0 : i32 to index
        %4 = arith.index_castui %1 : i32 to index
        %5 = arith.index_castui %2 : i32 to index
        %6:3 = util.assume.int 
            %3[<umin = 73792, umax = 73792, udiv = 73792>, <umin = 73792, umax = 73792, udiv = 73792>, <umin = 81600, umax = 81600, udiv = 81600>, <umin = 81600, umax = 81600, udiv = 81600>, <umin = 73792, umax = 73792, udiv = 73792>, <umin = 73792, umax = 73792, udiv = 73792>, <umin = 81600, umax = 81600, udiv = 81600>, <umin = 81600, umax = 81600, udiv = 81600>, <umin = 73792, umax = 73792, udiv = 73792>, <umin = 73792, umax = 73792, udiv = 73792>, <umin = 81600, umax = 81600, udiv = 81600>, <umin = 81600, umax = 81600, udiv = 81600>, <umin = 73792, umax = 73792, udiv = 73792>, <umin = 73792, umax = 73792, udiv = 73792>, <umin = 81600, umax = 81600, udiv = 81600>, <umin = 81600, umax = 81600, udiv = 81600>], 
            %4[<umin = 224256, umax = 224256, udiv = 224256>, <umin = 223488, umax = 223488, udiv = 223488>, <umin = 218112, umax = 218112, udiv = 218112>, <umin = 217344, umax = 217344, udiv = 217344>, <umin = 224256, umax = 224256, udiv = 224256>, <umin = 223488, umax = 223488, udiv = 223488>, <umin = 218112, umax = 218112, udiv = 218112>, <umin = 217344, umax = 217344, udiv = 217344>, <umin = 224256, umax = 224256, udiv = 224256>, <umin = 223488, umax = 223488, udiv = 223488>, <umin = 218112, umax = 218112, udiv = 218112>, <umin = 217344, umax = 217344, udiv = 217344>, <umin = 224256, umax = 224256, udiv = 224256>, <umin = 223488, umax = 223488, udiv = 223488>, <umin = 218112, umax = 218112, udiv = 218112>, <umin = 217344, umax = 217344, udiv = 217344>], 
            %5[<umin = 83008, umax = 83008, udiv = 83008>, <umin = 95296, umax = 95296, udiv = 95296>, <umin = 90816, umax = 90816, udiv = 90816>, <umin = 108096, umax = 108096, udiv = 108096>, <umin = 83008, umax = 83008, udiv = 83008>, <umin = 95296, umax = 95296, udiv = 95296>, <umin = 90816, umax = 90816, udiv = 90816>, <umin = 108096, umax = 108096, udiv = 108096>, <umin = 83008, umax = 83008, udiv = 83008>, <umin = 95296, umax = 95296, udiv = 95296>, <umin = 90816, umax = 90816, udiv = 90816>, <umin = 108096, umax = 108096, udiv = 108096>, <umin = 83008, umax = 83008, udiv = 83008>, <umin = 95296, umax = 95296, udiv = 95296>, <umin = 90816, umax = 90816, udiv = 90816>, <umin = 108096, umax = 108096, udiv = 108096>]
          : index, index, index
        %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x576xi8>>
        %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12x576x16xi8>>
        %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%6#1) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12x16xf32>>
        %10 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c73728) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>
        %11 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x12x16xf32>>
        %12 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [16, 576], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x576xi8>> -> tensor<16x576xi8>
        %13 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [12, 576, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12x576x16xi8>> -> tensor<12x576x16xi8>
        %14 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [12, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12x16xf32>> -> tensor<12x16xf32>
        %15 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>> -> tensor<16xf32>
        %16 = tensor.empty() : tensor<16x12x16xf32>
        %17 = tensor.empty() : tensor<16x12x16xi32>
        %18 = linalg.fill ins(%c0_i32 : i32) outs(%17 : tensor<16x12x16xi32>) -> tensor<16x12x16xi32>
        %19 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%12, %13 : tensor<16x576xi8>, tensor<12x576x16xi8>) outs(%18 : tensor<16x12x16xi32>) {
        ^bb0(%in: i8, %in_0: i8, %out: i32):
          %21 = arith.extsi %in : i8 to i32
          %22 = arith.extsi %in_0 : i8 to i32
          %23 = arith.muli %21, %22 : i32
          %24 = arith.addi %out, %23 : i32
          linalg.yield %24 : i32
        } -> tensor<16x12x16xi32>
        %20 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%19, %14, %15 : tensor<16x12x16xi32>, tensor<12x16xf32>, tensor<16xf32>) outs(%16 : tensor<16x12x16xf32>) {
        ^bb0(%in: i32, %in_0: f32, %in_1: f32, %out: f32):
          %21 = arith.sitofp %in : i32 to f32
          %22 = arith.mulf %21, %in_0 : f32
          %23 = arith.mulf %22, %in_1 : f32
          linalg.yield %23 : f32
        } -> tensor<16x12x16xf32>
        iree_tensor_ext.dispatch.tensor.store %20, %11, offsets = [0, 0, 0], sizes = [16, 12, 16], strides = [1, 1, 1] : tensor<16x12x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x12x16xf32>>
        return
      }
    }
  }
}
