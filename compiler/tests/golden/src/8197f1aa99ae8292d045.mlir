hal.executable public @main$async_dispatch_18 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 8 : i64, dyn_fields = 2 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_18_elementwise_broadcast_192_i64 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_18_elementwise_broadcast_192_i64() {
        %c64 = arith.constant 64 : index
        %c16192 = arith.constant 16192 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c16192) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<192xi64>>
        %1 = tensor.empty() : tensor<192xi64>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%1 : tensor<192xi64>) {
        ^bb0(%out: i64):
          %3 = linalg.index 0 : index
          %4 = arith.divsi %3, %c64 : index
          %5 = arith.index_cast %4 : index to i64
          linalg.yield %5 : i64
        } -> tensor<192xi64>
        iree_tensor_ext.dispatch.tensor.store %2, %0, offsets = [0], sizes = [192], strides = [1] : tensor<192xi64> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<192xi64>>
        return
      }
    }
  }
}
