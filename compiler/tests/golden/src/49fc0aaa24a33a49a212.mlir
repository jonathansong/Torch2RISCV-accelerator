hal.executable public @prefill$async_dispatch_110 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_110_reduction_16x8192_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_110_reduction_16x8192_f32() {
        %cst = arith.constant 0.00787401571 : f32
        %cst_0 = arith.constant 0xFF800000 : f32
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int 
            %2[<umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 819264, umax = 819264, udiv = 819264>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 885312, umax = 885312, udiv = 885312>, <umin = 819264, umax = 819264, udiv = 819264>], 
            %3[<umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 131072, umax = 131072, udiv = 131072>]
          : index, index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8192xf32>>
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>
        %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [16, 8192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8192xf32>> -> tensor<16x8192xf32>
        %8 = tensor.empty() : tensor<16xf32>
        %9 = linalg.fill ins(%cst_0 : f32) outs(%8 : tensor<16xf32>) -> tensor<16xf32>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%7 : tensor<16x8192xf32>) outs(%9 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %12 = math.absf %in : f32
          %13 = arith.maximumf %12, %out : f32
          linalg.yield %13 : f32
        } -> tensor<16xf32>
        %11 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%10 : tensor<16xf32>) outs(%8 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %12 = arith.mulf %in, %cst : f32
          linalg.yield %12 : f32
        } -> tensor<16xf32>
        iree_tensor_ext.dispatch.tensor.store %11, %6, offsets = [0], sizes = [16], strides = [1] : tensor<16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>
        return
      }
    }
  }
}
