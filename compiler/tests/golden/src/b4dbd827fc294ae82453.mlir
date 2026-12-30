hal.executable public @decode2$async_dispatch_20 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @decode2$async_dispatch_20_reduction_2x576_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @decode2$async_dispatch_20_reduction_2x576_f32() {
        %cst = arith.constant 0.00787401571 : f32
        %cst_0 = arith.constant 0xFF800000 : f32
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int 
            %2[<umin = 14016, umax = 14016, udiv = 14016>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 0, umax = 0>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 5824, umax = 5824, udiv = 5824>, <umin = 64, umax = 64, udiv = 64>], 
            %3[<umin = 9728, umax = 9728, udiv = 9728>, <umin = 9728, umax = 9728, udiv = 9728>, <umin = 9728, umax = 9728, udiv = 9728>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>]
          : index, index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x576xf32>>
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2xf32>>
        %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [2, 576], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x576xf32>> -> tensor<2x576xf32>
        %8 = tensor.empty() : tensor<2xf32>
        %9 = linalg.fill ins(%cst_0 : f32) outs(%8 : tensor<2xf32>) -> tensor<2xf32>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%7 : tensor<2x576xf32>) outs(%9 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %12 = math.absf %in : f32
          %13 = arith.maximumf %12, %out : f32
          linalg.yield %13 : f32
        } -> tensor<2xf32>
        %11 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%10 : tensor<2xf32>) outs(%8 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %12 = arith.mulf %in, %cst : f32
          linalg.yield %12 : f32
        } -> tensor<2xf32>
        iree_tensor_ext.dispatch.tensor.store %11, %6, offsets = [0], sizes = [2], strides = [1] : tensor<2xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2xf32>>
        return
      }
    }
  }
}
