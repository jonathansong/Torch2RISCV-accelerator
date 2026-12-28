hal.executable public @prefill$async_dispatch_11 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 64 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_11_elementwise_broadcast_1024_i64xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_11_elementwise_broadcast_1024_i64xf32() {
        %c0 = arith.constant 0 : index
        %c689344 = arith.constant 689344 : index
        %c817344 = arith.constant 817344 : index
        %c45056 = arith.constant 45056 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>>
        %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c689344) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32000xf32>>
        %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c817344) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32000x1024xi8>>
        %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c45056) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xf32>>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [32000], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32000xf32>> -> tensor<32000xf32>
        %5 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [32000, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32000x1024xi8>> -> tensor<32000x1024xi8>
        %6 = tensor.empty() : tensor<1024xf32>
        %7 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [11], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %8 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%7 : tensor<i64>) outs(%6 : tensor<1024xf32>) {
        ^bb0(%in: i64, %out: f32):
          %9 = arith.index_cast %in : i64 to index
          %extracted = tensor.extract %4[%9] : tensor<32000xf32>
          %10 = linalg.index 0 : index
          %extracted_0 = tensor.extract %5[%9, %10] : tensor<32000x1024xi8>
          %11 = arith.sitofp %extracted_0 : i8 to f32
          %12 = arith.mulf %11, %extracted : f32
          linalg.yield %12 : f32
        } -> tensor<1024xf32>
        iree_tensor_ext.dispatch.tensor.store %8, %3, offsets = [0], sizes = [1024], strides = [1] : tensor<1024xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xf32>>
        return
      }
    }
  }
}
