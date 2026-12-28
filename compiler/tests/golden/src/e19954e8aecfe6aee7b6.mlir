hal.executable public @main$async_dispatch_0 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 8 : i64, dyn_fields = 2 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_0_elementwise_broadcast_576_i64xi8 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_0_elementwise_broadcast_576_i64xi8() {
        %c0_i64 = arith.constant 0 : i64
        %c49152_i64 = arith.constant 49152 : i64
        %c957056 = arith.constant 957056 : index
        %c0 = arith.constant 0 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c957056) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<49152x576xi8>>
        %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>>
        %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<576xi8>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [49152, 576], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<49152x576xi8>> -> tensor<49152x576xi8>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>> -> tensor<i64>
        %5 = tensor.empty() : tensor<576xi8>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%4 : tensor<i64>) outs(%5 : tensor<576xi8>) {
        ^bb0(%in: i64, %out: i8):
          %7 = arith.cmpi slt, %in, %c0_i64 : i64
          %8 = arith.addi %in, %c49152_i64 : i64
          %9 = arith.select %7, %8, %in : i64
          %10 = arith.index_cast %9 : i64 to index
          %11 = linalg.index 0 : index
          %extracted = tensor.extract %3[%10, %11] : tensor<49152x576xi8>
          linalg.yield %extracted : i8
        } -> tensor<576xi8>
        iree_tensor_ext.dispatch.tensor.store %6, %2, offsets = [0], sizes = [576], strides = [1] : tensor<576xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<576xi8>>
        return
      }
    }
  }
}
