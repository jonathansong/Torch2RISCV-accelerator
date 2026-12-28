hal.executable public @prefill$async_dispatch_2130 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_2130_slow_memcpy ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_2130_slow_memcpy() {
        %c57344_i64 = arith.constant 57344 : i64
        %c0_i64 = arith.constant 0 : i64
        %c49152_i64 = arith.constant 49152 : i64
        %c106496_i64 = arith.constant 106496 : i64
        %c0 = arith.constant 0 : index
        %c131072 = arith.constant 131072 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>>
        %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(1) alignment(64) offset(%c131072) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>>
        %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags("None") : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<57344x1024xi8>>
        %3 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>> -> tensor<1024xi8>
        %4 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [57344, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<57344x1024xi8>> -> tensor<57344x1024xi8>
        %5 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [15], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %extracted = tensor.extract %5[] : tensor<i64>
        %6 = arith.addi %extracted, %c49152_i64 : i64
        %7 = arith.cmpi sge, %6, %c0_i64 : i64
        %8 = arith.addi %extracted, %c106496_i64 : i64
        %9 = arith.select %7, %6, %8 : i64
        %10 = arith.cmpi slt, %9, %c0_i64 : i64
        %11 = arith.select %10, %c0_i64, %9 : i64
        %12 = arith.cmpi sgt, %11, %c57344_i64 : i64
        %13 = arith.select %12, %c57344_i64, %11 : i64
        %14 = arith.index_cast %13 : i64 to index
        iree_tensor_ext.dispatch.tensor.store %4, %2, offsets = [0, 0], sizes = [57344, 1024], strides = [1, 1] : tensor<57344x1024xi8> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<57344x1024xi8>>
        iree_tensor_ext.dispatch.tensor.store %3, %2, offsets = [%14, 0], sizes = [1, 1024], strides = [1, 1] : tensor<1024xi8> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<57344x1024xi8>>
        return
      }
    }
  }
}
