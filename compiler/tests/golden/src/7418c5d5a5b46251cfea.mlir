hal.executable public @prefill$async_dispatch_15 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_15_elementwise_broadcast_2048_i64xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_15_elementwise_broadcast_2048_i64xf32() {
        %c16 = arith.constant 16 : index
        %c0 = arith.constant 0 : index
        %c3339264 = arith.constant 3339264 : index
        %c122880 = arith.constant 122880 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>>
        %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c3339264) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128256xf32>>
        %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8016x2048x16xi8>>
        %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c122880) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048xf32>>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [128256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128256xf32>> -> tensor<128256xf32>
        %5 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0, 0], sizes = [8016, 2048, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8016x2048x16xi8>> -> tensor<8016x2048x16xi8>
        %6 = tensor.empty() : tensor<2048xf32>
        %7 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [15], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %8 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%7 : tensor<i64>) outs(%6 : tensor<2048xf32>) {
        ^bb0(%in: i64, %out: f32):
          %9 = arith.index_cast %in : i64 to index
          %extracted = tensor.extract %4[%9] : tensor<128256xf32>
          %10 = linalg.index 0 : index
          %11 = arith.divsi %9, %c16 : index
          %12 = arith.remsi %9, %c16 : index
          %extracted_0 = tensor.extract %5[%11, %10, %12] : tensor<8016x2048x16xi8>
          %13 = arith.sitofp %extracted_0 : i8 to f32
          %14 = arith.mulf %13, %extracted : f32
          linalg.yield %14 : f32
        } -> tensor<2048xf32>
        iree_tensor_ext.dispatch.tensor.store %8, %3, offsets = [0], sizes = [2048], strides = [1] : tensor<2048xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048xf32>>
        return
      }
    }
  }
}
