hal.executable public @prefill$async_dispatch_17 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_17_reduction_16x640_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_17_reduction_16x640_f32() {
        %cst = arith.constant 0.000000e+00 : f32
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = arith.index_castui %0 : i32 to index
        %2 = util.assume.int %1[<umin = 40960, umax = 40960, udiv = 40960>, <umin = 81920, umax = 81920, udiv = 81920>, <umin = 175104, umax = 175104, udiv = 175104>, <umin = 72768, umax = 72768, udiv = 72768>, <umin = 216064, umax = 216064, udiv = 216064>, <umin = 16448, umax = 16448, udiv = 16448>, <umin = 57408, umax = 57408, udiv = 57408>, <umin = 98368, umax = 98368, udiv = 98368>, <umin = 64, umax = 64, udiv = 64>, <umin = 40960, umax = 40960, udiv = 40960>, <umin = 81920, umax = 81920, udiv = 81920>, <umin = 175104, umax = 175104, udiv = 175104>, <umin = 72768, umax = 72768, udiv = 72768>, <umin = 216064, umax = 216064, udiv = 216064>, <umin = 16448, umax = 16448, udiv = 16448>, <umin = 57408, umax = 57408, udiv = 57408>, <umin = 98368, umax = 98368, udiv = 98368>, <umin = 64, umax = 64, udiv = 64>] : index
        %3 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x640xf32>>
        %4 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [16, 640], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x640xf32>> -> tensor<16x640xf32>
        %6 = tensor.empty() : tensor<16xf32>
        %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<16xf32>) -> tensor<16xf32>
        %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%5 : tensor<16x640xf32>) outs(%7 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %9 = arith.mulf %in, %in : f32
          %10 = arith.addf %9, %out : f32
          linalg.yield %10 : f32
        } -> tensor<16xf32>
        iree_tensor_ext.dispatch.tensor.store %8, %4, offsets = [0], sizes = [16], strides = [1] : tensor<16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>
        return
      }
    }
  }
}
