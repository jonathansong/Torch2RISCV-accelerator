hal.executable public @prefill$async_dispatch_172 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_172_reduction_16x128_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_172_reduction_16x128_f32() {
        %cst = arith.constant 9.99999997E-7 : f32
        %cst_0 = arith.constant 7.812500e-03 : f32
        %cst_1 = arith.constant 0.000000e+00 : f32
        %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = arith.index_castui %0 : i32 to index
        %5 = arith.index_castui %1 : i32 to index
        %6 = arith.index_castui %2 : i32 to index
        %7 = arith.index_castui %3 : i32 to index
        %8:4 = util.assume.int 
            %4[<umin = 147520, umax = 147520, udiv = 147520>, <umin = 212032, umax = 212032, udiv = 212032>, <umin = 147520, umax = 147520, udiv = 147520>, <umin = 212032, umax = 212032, udiv = 212032>], 
            %5[<umin = 229440, umax = 229440, udiv = 229440>, <umin = 293952, umax = 293952, udiv = 293952>, <umin = 229440, umax = 229440, udiv = 229440>, <umin = 293952, umax = 293952, udiv = 293952>], 
            %6[<umin = 728064, umax = 728064, udiv = 728064>, <umin = 727040, umax = 727040, udiv = 727040>, <umin = 728064, umax = 728064, udiv = 728064>, <umin = 727040, umax = 727040, udiv = 727040>], 
            %7[<umin = 476224, umax = 476224, udiv = 476224>, <umin = 65600, umax = 65600, udiv = 65600>, <umin = 476224, umax = 476224, udiv = 476224>, <umin = 65600, umax = 65600, udiv = 65600>]
          : index, index, index, index
        %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>>
        %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x128xf32>>
        %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%8#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>>
        %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x128xf32>>
        %13 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0], sizes = [16, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x128xf32>> -> tensor<16x128xf32>
        %14 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0], sizes = [128], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>> -> tensor<128xf32>
        %15 = tensor.empty() : tensor<16x128xf32>
        %16 = tensor.empty() : tensor<16xf32>
        %17 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 10, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %18 = linalg.fill ins(%cst_1 : f32) outs(%16 : tensor<16xf32>) -> tensor<16xf32>
        %19 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%17 : tensor<16x128xf32>) outs(%18 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %21 = arith.mulf %in, %in : f32
          %22 = arith.addf %21, %out : f32
          linalg.yield %22 : f32
        } -> tensor<16xf32>
        %20 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%13, %19, %14 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%15 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_2: f32, %in_3: f32, %out: f32):
          %21 = arith.mulf %in_2, %cst_0 : f32
          %22 = arith.addf %21, %cst : f32
          %23 = math.rsqrt %22 : f32
          %24 = arith.mulf %in, %23 : f32
          %25 = arith.mulf %24, %in_3 : f32
          linalg.yield %25 : f32
        } -> tensor<16x128xf32>
        iree_tensor_ext.dispatch.tensor.store %20, %12, offsets = [0, 0], sizes = [16, 128], strides = [1, 1] : tensor<16x128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x128xf32>>
        return
      }
    }
  }
}
