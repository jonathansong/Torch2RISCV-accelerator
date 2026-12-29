hal.executable public @prefill$async_dispatch_18 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_18_elementwise_16x640_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_18_elementwise_16x640_f32() {
        %cst = arith.constant 9.99999997E-7 : f32
        %cst_0 = arith.constant 1.562500e-03 : f32
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = arith.index_castui %0 : i32 to index
        %4 = arith.index_castui %1 : i32 to index
        %5 = arith.index_castui %2 : i32 to index
        %6:3 = util.assume.int 
            %3[<umin = 40960, umax = 40960, udiv = 40960>, <umin = 175104, umax = 175104, udiv = 175104>, <umin = 216064, umax = 216064, udiv = 216064>, <umin = 57408, umax = 57408, udiv = 57408>, <umin = 40960, umax = 40960, udiv = 40960>, <umin = 175104, umax = 175104, udiv = 175104>, <umin = 216064, umax = 216064, udiv = 216064>, <umin = 57408, umax = 57408, udiv = 57408>], 
            %4[<umin = 22528, umax = 22528, udiv = 22528>, <umin = 16384, umax = 16384, udiv = 16384>, <umin = 11264, umax = 11264, udiv = 11264>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 22528, umax = 22528, udiv = 22528>, <umin = 16384, umax = 16384, udiv = 16384>, <umin = 11264, umax = 11264, udiv = 11264>, <umin = 5120, umax = 5120, udiv = 5120>], 
            %5[<umin = 81920, umax = 81920, udiv = 81920>, <umin = 40000, umax = 40000, udiv = 40000>, <umin = 175104, umax = 175104, udiv = 175104>, <umin = 64, umax = 64, udiv = 64>, <umin = 81920, umax = 81920, udiv = 81920>, <umin = 40000, umax = 40000, udiv = 40000>, <umin = 175104, umax = 175104, udiv = 175104>, <umin = 64, umax = 64, udiv = 64>]
          : index, index, index
        %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x640xf32>>
        %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>
        %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#1) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<640xf32>>
        %10 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x640xf32>>
        %11 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [16, 640], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x640xf32>> -> tensor<16x640xf32>
        %12 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>> -> tensor<16xf32>
        %13 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0], sizes = [640], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<640xf32>> -> tensor<640xf32>
        %14 = tensor.empty() : tensor<16x640xf32>
        %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%11, %12, %13 : tensor<16x640xf32>, tensor<16xf32>, tensor<640xf32>) outs(%14 : tensor<16x640xf32>) {
        ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f32):
          %16 = arith.mulf %in_1, %cst_0 : f32
          %17 = arith.addf %16, %cst : f32
          %18 = math.rsqrt %17 : f32
          %19 = arith.mulf %in, %18 : f32
          %20 = arith.mulf %19, %in_2 : f32
          linalg.yield %20 : f32
        } -> tensor<16x640xf32>
        iree_tensor_ext.dispatch.tensor.store %15, %10, offsets = [0, 0], sizes = [16, 640], strides = [1, 1] : tensor<16x640xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x640xf32>>
        return
      }
    }
  }
}
