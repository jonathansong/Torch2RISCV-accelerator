hal.executable public @main$async_dispatch_27 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 8 : i64, dyn_fields = 2 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_27_elementwise_broadcast_2304_i1 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_27_elementwise_broadcast_2304_i1() {
        %c256 = arith.constant 256 : index
        %c0_i64 = arith.constant 0 : i64
        %c14656 = arith.constant 14656 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c14656) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2304xi8>>
        %1 = tensor.empty() : tensor<2304xi1>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%1 : tensor<2304xi1>) {
        ^bb0(%out: i1):
          %4 = linalg.index 0 : index
          %5 = arith.remsi %4, %c256 : index
          %6 = arith.index_cast %5 : index to i64
          %7 = arith.cmpi sle, %6, %c0_i64 : i64
          linalg.yield %7 : i1
        } -> tensor<2304xi1>
        %3 = arith.extui %2 : tensor<2304xi1> to tensor<2304xi8>
        iree_tensor_ext.dispatch.tensor.store %3, %0, offsets = [0], sizes = [2304], strides = [1] : tensor<2304xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2304xi8>>
        return
      }
    }
  }
}
