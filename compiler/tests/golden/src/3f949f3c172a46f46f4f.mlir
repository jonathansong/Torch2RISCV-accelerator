hal.executable public @main$async_dispatch_12 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_12_scatter_66048x16xi8_dispatch_tensor_store ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_12_scatter_66048x16xi8_dispatch_tensor_store() {
        %c2064_i64 = arith.constant 2064 : i64
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int 
            %2[<umin = 21056, umax = 21056, udiv = 21056>, <umin = 4160, umax = 4160, udiv = 4160>, <umin = 4160, umax = 4160, udiv = 4160>, <umin = 4160, umax = 4160, udiv = 4160>, <umin = 4160, umax = 4160, udiv = 4160>, <umin = 4160, umax = 4160, udiv = 4160>, <umin = 4160, umax = 4160, udiv = 4160>, <umin = 4160, umax = 4160, udiv = 4160>, <umin = 4160, umax = 4160, udiv = 4160>, <umin = 4160, umax = 4160, udiv = 4160>, <umin = 4160, umax = 4160, udiv = 4160>, <umin = 4160, umax = 4160, udiv = 4160>, <umin = 4160, umax = 4160, udiv = 4160>, <umin = 4160, umax = 4160, udiv = 4160>, <umin = 4160, umax = 4160, udiv = 4160>, <umin = 4160, umax = 4160, udiv = 4160>], 
            %3[<umin = 16777216, umax = 16777216, udiv = 16777216>, <umin = 17833984, umax = 17833984, udiv = 17833984>, <umin = 18890752, umax = 18890752, udiv = 18890752>, <umin = 19947520, umax = 19947520, udiv = 19947520>, <umin = 21004288, umax = 21004288, udiv = 21004288>, <umin = 22061056, umax = 22061056, udiv = 22061056>, <umin = 23117824, umax = 23117824, udiv = 23117824>, <umin = 24174592, umax = 24174592, udiv = 24174592>, <umin = 25231360, umax = 25231360, udiv = 25231360>, <umin = 26288128, umax = 26288128, udiv = 26288128>, <umin = 27344896, umax = 27344896, udiv = 27344896>, <umin = 28401664, umax = 28401664, udiv = 28401664>, <umin = 29458432, umax = 29458432, udiv = 29458432>, <umin = 30515200, umax = 30515200, udiv = 30515200>, <umin = 31571968, umax = 31571968, udiv = 31571968>, <umin = 32628736, umax = 32628736, udiv = 32628736>]
          : index, index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>>
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(1) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x16xi8>>
        %7 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(2) alignment(64) offset(%4#1) flags("None") : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<66048x16xi8>>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>> -> tensor<i64>
        %9 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0, 0], sizes = [32, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x16xi8>> -> tensor<32x16xi8>
        %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [66048, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<66048x16xi8>> -> tensor<66048x16xi8>
        %11 = tensor.empty() : tensor<32xi64>
        %12 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%8 : tensor<i64>) outs(%11 : tensor<32xi64>) {
        ^bb0(%in: i64, %out: i64):
          %14 = linalg.index 0 : index
          %15 = arith.index_cast %14 : index to i64
          %16 = arith.muli %15, %c2064_i64 : i64
          %17 = arith.addi %16, %in : i64
          linalg.yield %17 : i64
        } -> tensor<32xi64>
        %13 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true) ins(%9, %12 : tensor<32x16xi8>, tensor<32xi64>) outs(%10 : tensor<66048x16xi8>) {
        ^bb0(%arg0: i8, %arg1: i8):
          iree_linalg_ext.yield %arg0 : i8
        } -> tensor<66048x16xi8>
        iree_tensor_ext.dispatch.tensor.store %13, %7, offsets = [0, 0], sizes = [66048, 16], strides = [1, 1] : tensor<66048x16xi8> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<66048x16xi8>>
        return
      }
    }
  }
}
