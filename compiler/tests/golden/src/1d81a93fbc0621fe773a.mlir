hal.executable public @prefill$async_dispatch_128 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 64 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_128_reduction_8_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_128_reduction_8_f32() {
        %cst = arith.constant 1.000000e+00 : f32
        %cst_0 = arith.constant 0.000000e+00 : f32
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %0 : i32 to index
        %4 = arith.index_castui %1 : i32 to index
        %5:3 = util.assume.int 
            %2[<umin = 49728, umax = 49728, udiv = 49728>, <umin = 3136, umax = 3136, udiv = 3136>, <umin = 49728, umax = 49728, udiv = 49728>, <umin = 3136, umax = 3136, udiv = 3136>], 
            %3[<umin = 49728, umax = 49728, udiv = 49728>, <umin = 3136, umax = 3136, udiv = 3136>, <umin = 49728, umax = 49728, udiv = 49728>, <umin = 3136, umax = 3136, udiv = 3136>], 
            %4[<umin = 124864, umax = 124864, udiv = 124864>, <umin = 1472, umax = 1472, udiv = 1472>, <umin = 124864, umax = 124864, udiv = 124864>, <umin = 1472, umax = 1472, udiv = 1472>]
          : index, index, index
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%5#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x1x8xf32>>
        %7 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%5#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8xf32>>
        %8 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%5#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8xf32>>
        %9 = tensor.empty() : tensor<f32>
        %10 = tensor.empty() : tensor<8xf32>
        %11 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [12, 0, 0], sizes = [1, 1, 1], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x1x8xf32>> -> tensor<f32>
        %12 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [12, 0], sizes = [1, 8], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8xf32>> -> tensor<8xf32>
        %13 = linalg.fill ins(%cst_0 : f32) outs(%9 : tensor<f32>) -> tensor<f32>
        %14 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%12, %11 : tensor<8xf32>, tensor<f32>) outs(%10 : tensor<8xf32>) {
        ^bb0(%in: f32, %in_1: f32, %out: f32):
          %17 = arith.subf %in, %in_1 : f32
          %18 = math.exp %17 : f32
          linalg.yield %18 : f32
        } -> tensor<8xf32>
        %15 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%14 : tensor<8xf32>) outs(%13 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %17 = arith.addf %in, %out : f32
          linalg.yield %17 : f32
        } -> tensor<f32>
        %16 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%14, %15 : tensor<8xf32>, tensor<f32>) outs(%10 : tensor<8xf32>) {
        ^bb0(%in: f32, %in_1: f32, %out: f32):
          %17 = arith.divf %cst, %in_1 : f32
          %18 = arith.mulf %in, %17 : f32
          linalg.yield %18 : f32
        } -> tensor<8xf32>
        iree_tensor_ext.dispatch.tensor.store %16, %8, offsets = [0], sizes = [8], strides = [1] : tensor<8xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8xf32>>
        return
      }
    }
  }
}
