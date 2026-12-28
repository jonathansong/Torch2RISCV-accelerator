hal.executable public @prefill$async_dispatch_206 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 1024 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_206_slow_memcpy ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_206_slow_memcpy() {
        %c0_i64 = arith.constant 0 : i64
        %c2048_i64 = arith.constant 2048 : i64
        %c0 = arith.constant 0 : index
        %c492608 = arith.constant 492608 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>>
        %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(1) alignment(64) offset(%c492608) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>>
        %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags("None") : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<2048x1024xi8>>
        %3 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>> -> tensor<1024xi8>
        %4 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [12], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %extracted = tensor.extract %4[] : tensor<i64>
        %5 = arith.cmpi sge, %extracted, %c0_i64 : i64
        %6 = arith.addi %extracted, %c2048_i64 : i64
        %7 = arith.select %5, %extracted, %6 : i64
        %8 = arith.cmpi slt, %7, %c0_i64 : i64
        %9 = arith.select %8, %c0_i64, %7 : i64
        %10 = arith.cmpi sgt, %9, %c2048_i64 : i64
        %11 = arith.select %10, %c2048_i64, %9 : i64
        %12 = arith.index_cast %11 : i64 to index
        iree_tensor_ext.dispatch.tensor.store %3, %2, offsets = [%12, 0], sizes = [1, 1024], strides = [1, 1] : tensor<1024xi8> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<2048x1024xi8>>
        return
      }
    }
  }
}
