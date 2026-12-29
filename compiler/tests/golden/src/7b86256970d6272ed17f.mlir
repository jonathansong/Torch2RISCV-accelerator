hal.executable public @prefill$async_dispatch_95 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_95_elementwise_16x640_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_95_elementwise_16x640_f32() {
        %cst = arith.constant 9.99999997E-7 : f32
        %cst_0 = arith.constant 1.562500e-03 : f32
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = arith.index_castui %0 : i32 to index
        %5 = arith.index_castui %1 : i32 to index
        %6 = arith.index_castui %2 : i32 to index
        %7 = arith.index_castui %3 : i32 to index
        %8:4 = util.assume.int 
            %4[<umin = 40960, umax = 40960, udiv = 40960>, <umin = 175104, umax = 175104, udiv = 175104>, <umin = 216064, umax = 216064, udiv = 216064>, <umin = 57408, umax = 57408, udiv = 57408>, <umin = 40960, umax = 40960, udiv = 40960>, <umin = 175104, umax = 175104, udiv = 175104>, <umin = 216064, umax = 216064, udiv = 216064>, <umin = 57408, umax = 57408, udiv = 57408>], 
            %5[<umin = 81920, umax = 81920, udiv = 81920>, <umin = 72768, umax = 72768, udiv = 72768>, <umin = 16448, umax = 16448, udiv = 16448>, <umin = 98368, umax = 98368, udiv = 98368>, <umin = 81920, umax = 81920, udiv = 81920>, <umin = 72768, umax = 72768, udiv = 72768>, <umin = 16448, umax = 16448, udiv = 16448>, <umin = 98368, umax = 98368, udiv = 98368>], 
            %6[<umin = 18944, umax = 18944, udiv = 18944>, <umin = 13824, umax = 13824, udiv = 13824>, <umin = 7680, umax = 7680, udiv = 7680>, <umin = 2560, umax = 2560, udiv = 2560>, <umin = 18944, umax = 18944, udiv = 18944>, <umin = 13824, umax = 13824, udiv = 13824>, <umin = 7680, umax = 7680, udiv = 7680>, <umin = 2560, umax = 2560, udiv = 2560>], 
            %7[<umin = 175104, umax = 175104, udiv = 175104>, <umin = 216064, umax = 216064, udiv = 216064>, <umin = 57408, umax = 57408, udiv = 57408>, <umin = 64, umax = 64, udiv = 64>, <umin = 175104, umax = 175104, udiv = 175104>, <umin = 216064, umax = 216064, udiv = 216064>, <umin = 57408, umax = 57408, udiv = 57408>, <umin = 64, umax = 64, udiv = 64>]
          : index, index, index, index
        %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x640xf32>>
        %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x640xf32>>
        %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>
        %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%8#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<640xf32>>
        %13 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x640xf32>>
        %14 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [16, 640], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x640xf32>> -> tensor<16x640xf32>
        %15 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0], sizes = [16, 640], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x640xf32>> -> tensor<16x640xf32>
        %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>> -> tensor<16xf32>
        %17 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0], sizes = [640], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<640xf32>> -> tensor<640xf32>
        %18 = tensor.empty() : tensor<16x640xf32>
        %19 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%14, %15, %16, %17 : tensor<16x640xf32>, tensor<16x640xf32>, tensor<16xf32>, tensor<640xf32>) outs(%18 : tensor<16x640xf32>) {
        ^bb0(%in: f32, %in_1: f32, %in_2: f32, %in_3: f32, %out: f32):
          %20 = arith.mulf %in_2, %cst_0 : f32
          %21 = arith.addf %20, %cst : f32
          %22 = math.rsqrt %21 : f32
          %23 = arith.mulf %in_1, %22 : f32
          %24 = arith.mulf %23, %in_3 : f32
          %25 = arith.addf %in, %24 : f32
          linalg.yield %25 : f32
        } -> tensor<16x640xf32>
        iree_tensor_ext.dispatch.tensor.store %19, %13, offsets = [0, 0], sizes = [16, 640], strides = [1, 1] : tensor<16x640xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x640xf32>>
        return
      }
    }
  }
}
