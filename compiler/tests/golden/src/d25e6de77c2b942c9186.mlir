hal.executable public @prefill$async_dispatch_105 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 64 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_105_elementwise_16x1024_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_105_elementwise_16x1024_f32() {
        %cst = arith.constant 9.99999974E-6 : f32
        %cst_0 = arith.constant 9.765625E-4 : f32
        %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = arith.index_castui %0 : i32 to index
        %4 = arith.index_castui %1 : i32 to index
        %5 = arith.index_castui %2 : i32 to index
        %6:3 = util.assume.int 
            %3[<umin = 0, umax = 0>, <umin = 65536, umax = 65536, udiv = 65536>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 0, umax = 0>, <umin = 65536, umax = 65536, udiv = 65536>, <umin = 131072, umax = 131072, udiv = 131072>], 
            %4[<umin = 135168, umax = 135168, udiv = 135168>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 0, umax = 0>, <umin = 135168, umax = 135168, udiv = 135168>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 0, umax = 0>], 
            %5[<umin = 65536, umax = 65536, udiv = 65536>, <umin = 0, umax = 0>, <umin = 64, umax = 64, udiv = 64>, <umin = 65536, umax = 65536, udiv = 65536>, <umin = 0, umax = 0>, <umin = 64, umax = 64, udiv = 64>]
          : index, index, index
        %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x1024xf32>>
        %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>
        %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x1024xf32>>
        %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [16, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x1024xf32>> -> tensor<16x1024xf32>
        %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>> -> tensor<16xf32>
        %12 = tensor.empty() : tensor<16x1024xf32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%10, %11 : tensor<16x1024xf32>, tensor<16xf32>) outs(%12 : tensor<16x1024xf32>) {
        ^bb0(%in: f32, %in_1: f32, %out: f32):
          %14 = arith.mulf %in_1, %cst_0 : f32
          %15 = arith.addf %14, %cst : f32
          %16 = math.rsqrt %15 : f32
          %17 = arith.mulf %in, %16 : f32
          linalg.yield %17 : f32
        } -> tensor<16x1024xf32>
        iree_tensor_ext.dispatch.tensor.store %13, %9, offsets = [0, 0], sizes = [16, 1024], strides = [1, 1] : tensor<16x1024xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x1024xf32>>
        return
      }
    }
  }
}
