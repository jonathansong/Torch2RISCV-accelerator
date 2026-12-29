hal.executable public @main$async_dispatch_14 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_14_transpose_16x1024_i8 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_14_transpose_16x1024_i8() {
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int 
            %2[<umin = 18496, umax = 18496, udiv = 18496>, <umin = 23680, umax = 23680, udiv = 23680>, <umin = 65536, umax = 65536, udiv = 65536>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 65536, umax = 65536, udiv = 65536>, <umin = 131072, umax = 131072, udiv = 131072>], 
            %3[<umin = 0, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 0, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 0, umax = 4112>, <umin = 2048, umax = 4112>]
          : index, index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4112x1024xi8>>
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x16xi8>>
        %7 = iree_tensor_ext.dispatch.workload.ordinal %4#1, 0 : index
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [%7, 0], sizes = [16, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4112x1024xi8>> -> tensor<16x1024xi8>
        %9 = tensor.empty() : tensor<1024x16xi8>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%8 : tensor<16x1024xi8>) outs(%9 : tensor<1024x16xi8>) {
        ^bb0(%in: i8, %out: i8):
          linalg.yield %in : i8
        } -> tensor<1024x16xi8>
        iree_tensor_ext.dispatch.tensor.store %10, %6, offsets = [0, 0], sizes = [1024, 16], strides = [1, 1] : tensor<1024x16xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x16xi8>>
        return
      }
    }
  }
}
