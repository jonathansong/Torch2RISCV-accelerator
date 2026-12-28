hal.executable public @prefill$async_dispatch_204 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_204_elementwise_16x640_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_204_elementwise_16x640_f32() {
        %cst = arith.constant 9.99999997E-7 : f32
        %cst_0 = arith.constant 1.562500e-03 : f32
        %0 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = arith.index_castui %0 : i32 to index
        %6 = arith.index_castui %1 : i32 to index
        %7 = arith.index_castui %2 : i32 to index
        %8 = arith.index_castui %3 : i32 to index
        %9 = arith.index_castui %4 : i32 to index
        %10:5 = util.assume.int 
            %5[<umin = 40960, umax = 40960, udiv = 40960>, <umin = 124928, umax = 124928, udiv = 124928>, <umin = 83968, umax = 83968, udiv = 83968>, <umin = 124928, umax = 124928, udiv = 124928>, <umin = 40960, umax = 40960, udiv = 40960>, <umin = 124928, umax = 124928, udiv = 124928>, <umin = 83968, umax = 83968, udiv = 83968>, <umin = 124928, umax = 124928, udiv = 124928>], 
            %6[<umin = 83968, umax = 83968, udiv = 83968>, <umin = 40064, umax = 40064, udiv = 40064>, <umin = 16448, umax = 16448, udiv = 16448>, <umin = 32832, umax = 32832, udiv = 32832>, <umin = 83968, umax = 83968, udiv = 83968>, <umin = 40064, umax = 40064, udiv = 40064>, <umin = 16448, umax = 16448, udiv = 16448>, <umin = 32832, umax = 32832, udiv = 32832>], 
            %7[<umin = 30784, umax = 30784, udiv = 30784>, <umin = 30784, umax = 30784, udiv = 30784>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 30784, umax = 30784, udiv = 30784>, <umin = 30784, umax = 30784, udiv = 30784>, <umin = 0, umax = 0>, <umin = 0, umax = 0>], 
            %8[<umin = 18944, umax = 18944, udiv = 18944>, <umin = 13824, umax = 13824, udiv = 13824>, <umin = 7680, umax = 7680, udiv = 7680>, <umin = 2560, umax = 2560, udiv = 2560>, <umin = 18944, umax = 18944, udiv = 18944>, <umin = 13824, umax = 13824, udiv = 13824>, <umin = 7680, umax = 7680, udiv = 7680>, <umin = 2560, umax = 2560, udiv = 2560>], 
            %9[<umin = 124928, umax = 124928, udiv = 124928>, <umin = 83968, umax = 83968, udiv = 83968>, <umin = 124928, umax = 124928, udiv = 124928>, <umin = 73792, umax = 73792, udiv = 73792>, <umin = 124928, umax = 124928, udiv = 124928>, <umin = 83968, umax = 83968, udiv = 83968>, <umin = 124928, umax = 124928, udiv = 124928>, <umin = 73792, umax = 73792, udiv = 73792>]
          : index, index, index, index, index
        %11 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x640xf32>>
        %12 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x640xf32>>
        %13 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>
        %14 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%10#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<640xf32>>
        %15 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%10#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x640xf32>>
        %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [16, 640], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x640xf32>> -> tensor<16x640xf32>
        %17 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0], sizes = [16, 640], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x640xf32>> -> tensor<16x640xf32>
        %18 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>> -> tensor<16xf32>
        %19 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0], sizes = [640], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<640xf32>> -> tensor<640xf32>
        %20 = tensor.empty() : tensor<16x640xf32>
        %21 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%16, %17, %18, %19 : tensor<16x640xf32>, tensor<16x640xf32>, tensor<16xf32>, tensor<640xf32>) outs(%20 : tensor<16x640xf32>) {
        ^bb0(%in: f32, %in_1: f32, %in_2: f32, %in_3: f32, %out: f32):
          %22 = arith.mulf %in_2, %cst_0 : f32
          %23 = arith.addf %22, %cst : f32
          %24 = math.rsqrt %23 : f32
          %25 = arith.mulf %in_1, %24 : f32
          %26 = arith.mulf %25, %in_3 : f32
          %27 = arith.addf %in, %26 : f32
          linalg.yield %27 : f32
        } -> tensor<16x640xf32>
        iree_tensor_ext.dispatch.tensor.store %21, %15, offsets = [0, 0], sizes = [16, 640], strides = [1, 1] : tensor<16x640xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x640xf32>>
        return
      }
    }
  }
}
