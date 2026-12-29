hal.executable public @prefill$async_dispatch_23 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_23_elementwise_16x256_i32xf32xf32xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_23_elementwise_16x256_i32xf32xf32xf32() {
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = arith.index_castui %0 : i32 to index
        %4 = arith.index_castui %1 : i32 to index
        %5 = arith.index_castui %2 : i32 to index
        %6:3 = util.assume.int 
            %3[<umin = 10304, umax = 10304, udiv = 10304>, <umin = 175104, umax = 175104, udiv = 175104>, <umin = 10304, umax = 10304, udiv = 10304>, <umin = 175104, umax = 175104, udiv = 175104>], 
            %4[<umin = 3270144, umax = 3270144, udiv = 3270144>, <umin = 3269120, umax = 3269120, udiv = 3269120>, <umin = 3270144, umax = 3270144, udiv = 3270144>, <umin = 3269120, umax = 3269120, udiv = 3269120>], 
            %5[<umin = 147456, umax = 147456, udiv = 147456>, <umin = 191488, umax = 191488, udiv = 191488>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 191488, umax = 191488, udiv = 191488>]
          : index, index, index
        %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x256xi32>>
        %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#1) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>
        %10 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x256xf32>>
        %11 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [16, 256], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x256xi32>> -> tensor<16x256xi32>
        %12 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %13 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>> -> tensor<16xf32>
        %14 = tensor.empty() : tensor<16x256xf32>
        %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%11, %12, %13 : tensor<16x256xi32>, tensor<256xf32>, tensor<16xf32>) outs(%14 : tensor<16x256xf32>) {
        ^bb0(%in: i32, %in_0: f32, %in_1: f32, %out: f32):
          %16 = arith.sitofp %in : i32 to f32
          %17 = arith.mulf %16, %in_0 : f32
          %18 = arith.mulf %17, %in_1 : f32
          linalg.yield %18 : f32
        } -> tensor<16x256xf32>
        iree_tensor_ext.dispatch.tensor.store %15, %10, offsets = [0, 0], sizes = [16, 256], strides = [1, 1] : tensor<16x256xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x256xf32>>
        return
      }
    }
  }
}
