hal.executable public @main$async_dispatch_12 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_12_scatter_66048x16xi8_dispatch_tensor_store ordinal(0) layout(#hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_12_scatter_66048x16xi8_dispatch_tensor_store() {
        %c2064_i64 = arith.constant 2064 : i64
        %c0 = arith.constant 0 : index
        %c11840 = arith.constant 11840 : index
        %0 = hal.interface.constant.load layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(0) : i32
        %1 = arith.index_castui %0 : i32 to index
        %2 = util.assume.int %1[<umin = 25165824, umax = 25165824, udiv = 25165824>, <umin = 26222592, umax = 26222592, udiv = 26222592>, <umin = 27279360, umax = 27279360, udiv = 27279360>, <umin = 28336128, umax = 28336128, udiv = 28336128>, <umin = 29392896, umax = 29392896, udiv = 29392896>, <umin = 30449664, umax = 30449664, udiv = 30449664>, <umin = 31506432, umax = 31506432, udiv = 31506432>, <umin = 32563200, umax = 32563200, udiv = 32563200>, <umin = 33619968, umax = 33619968, udiv = 33619968>, <umin = 34676736, umax = 34676736, udiv = 34676736>, <umin = 35733504, umax = 35733504, udiv = 35733504>, <umin = 36790272, umax = 36790272, udiv = 36790272>, <umin = 37847040, umax = 37847040, udiv = 37847040>, <umin = 38903808, umax = 38903808, udiv = 38903808>, <umin = 39960576, umax = 39960576, udiv = 39960576>, <umin = 41017344, umax = 41017344, udiv = 41017344>, <umin = 42074112, umax = 42074112, udiv = 42074112>, <umin = 43130880, umax = 43130880, udiv = 43130880>, <umin = 44187648, umax = 44187648, udiv = 44187648>, <umin = 45244416, umax = 45244416, udiv = 45244416>, <umin = 46301184, umax = 46301184, udiv = 46301184>, <umin = 47357952, umax = 47357952, udiv = 47357952>, <umin = 48414720, umax = 48414720, udiv = 48414720>, <umin = 49471488, umax = 49471488, udiv = 49471488>] : index
        %3 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>>
        %4 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(1) alignment(64) offset(%c11840) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x16xi8>>
        %5 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(2) alignment(64) offset(%2) flags("None") : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<66048x16xi8>>
        %6 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>> -> tensor<i64>
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0], sizes = [32, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x16xi8>> -> tensor<32x16xi8>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [66048, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<66048x16xi8>> -> tensor<66048x16xi8>
        %9 = tensor.empty() : tensor<32xi64>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%6 : tensor<i64>) outs(%9 : tensor<32xi64>) {
        ^bb0(%in: i64, %out: i64):
          %12 = linalg.index 0 : index
          %13 = arith.index_cast %12 : index to i64
          %14 = arith.muli %13, %c2064_i64 : i64
          %15 = arith.addi %14, %in : i64
          linalg.yield %15 : i64
        } -> tensor<32xi64>
        %11 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true) ins(%7, %10 : tensor<32x16xi8>, tensor<32xi64>) outs(%8 : tensor<66048x16xi8>) {
        ^bb0(%arg0: i8, %arg1: i8):
          iree_linalg_ext.yield %arg0 : i8
        } -> tensor<66048x16xi8>
        iree_tensor_ext.dispatch.tensor.store %11, %5, offsets = [0, 0], sizes = [66048, 16], strides = [1, 1] : tensor<66048x16xi8> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<66048x16xi8>>
        return
      }
    }
  }
}
