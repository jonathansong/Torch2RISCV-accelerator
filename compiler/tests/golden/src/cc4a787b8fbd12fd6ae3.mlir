hal.executable public @main$async_dispatch_5 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_5_reduction_1024_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_5_reduction_1024_f32() {
        %cst = arith.constant 0xFF800000 : f32
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int 
            %2[<umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 8192, umax = 8192, udiv = 8192>, <umin = 4160, umax = 4160, udiv = 4160>], 
            %3[<umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 0, umax = 0>]
          : index, index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>>
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>> -> tensor<1024xf32>
        %8 = tensor.empty() : tensor<f32>
        %9 = linalg.fill ins(%cst : f32) outs(%8 : tensor<f32>) -> tensor<f32>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%7 : tensor<1024xf32>) outs(%9 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %11 = math.absf %in : f32
          %12 = arith.maximumf %11, %out : f32
          linalg.yield %12 : f32
        } -> tensor<f32>
        iree_tensor_ext.dispatch.tensor.store %10, %6, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        return
      }
    }
  }
}
