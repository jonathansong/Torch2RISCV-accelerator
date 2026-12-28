hal.executable public @main$async_dispatch_12 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_12_scatter_24768x16xi8_dispatch_tensor_store ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_12_scatter_24768x16xi8_dispatch_tensor_store() {
        %c2064_i64 = arith.constant 2064 : i64
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int 
            %2[<umin = 6528, umax = 6528, udiv = 6528>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>], 
            %3[<umin = 11796480, umax = 11796480, udiv = 11796480>, <umin = 12192768, umax = 12192768, udiv = 12192768>, <umin = 12589056, umax = 12589056, udiv = 12589056>, <umin = 12985344, umax = 12985344, udiv = 12985344>, <umin = 13381632, umax = 13381632, udiv = 13381632>, <umin = 13777920, umax = 13777920, udiv = 13777920>, <umin = 14174208, umax = 14174208, udiv = 14174208>, <umin = 14570496, umax = 14570496, udiv = 14570496>, <umin = 14966784, umax = 14966784, udiv = 14966784>, <umin = 15363072, umax = 15363072, udiv = 15363072>, <umin = 15759360, umax = 15759360, udiv = 15759360>, <umin = 16155648, umax = 16155648, udiv = 16155648>, <umin = 16551936, umax = 16551936, udiv = 16551936>, <umin = 16948224, umax = 16948224, udiv = 16948224>, <umin = 17344512, umax = 17344512, udiv = 17344512>, <umin = 17740800, umax = 17740800, udiv = 17740800>, <umin = 18137088, umax = 18137088, udiv = 18137088>, <umin = 18533376, umax = 18533376, udiv = 18533376>, <umin = 18929664, umax = 18929664, udiv = 18929664>, <umin = 19325952, umax = 19325952, udiv = 19325952>, <umin = 19722240, umax = 19722240, udiv = 19722240>, <umin = 20118528, umax = 20118528, udiv = 20118528>, <umin = 20514816, umax = 20514816, udiv = 20514816>, <umin = 20911104, umax = 20911104, udiv = 20911104>, <umin = 21307392, umax = 21307392, udiv = 21307392>, <umin = 21703680, umax = 21703680, udiv = 21703680>, <umin = 22099968, umax = 22099968, udiv = 22099968>, <umin = 22496256, umax = 22496256, udiv = 22496256>, <umin = 22892544, umax = 22892544, udiv = 22892544>, <umin = 23288832, umax = 23288832, udiv = 23288832>]
          : index, index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>>
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(1) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12x16xi8>>
        %7 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(2) alignment(64) offset(%4#1) flags("None") : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<24768x16xi8>>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>> -> tensor<i64>
        %9 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0, 0], sizes = [12, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12x16xi8>> -> tensor<12x16xi8>
        %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [24768, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<24768x16xi8>> -> tensor<24768x16xi8>
        %11 = tensor.empty() : tensor<12xi64>
        %12 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%8 : tensor<i64>) outs(%11 : tensor<12xi64>) {
        ^bb0(%in: i64, %out: i64):
          %14 = linalg.index 0 : index
          %15 = arith.index_cast %14 : index to i64
          %16 = arith.muli %15, %c2064_i64 : i64
          %17 = arith.addi %16, %in : i64
          linalg.yield %17 : i64
        } -> tensor<12xi64>
        %13 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true) ins(%9, %12 : tensor<12x16xi8>, tensor<12xi64>) outs(%10 : tensor<24768x16xi8>) {
        ^bb0(%arg0: i8, %arg1: i8):
          iree_linalg_ext.yield %arg0 : i8
        } -> tensor<24768x16xi8>
        iree_tensor_ext.dispatch.tensor.store %13, %7, offsets = [0, 0], sizes = [24768, 16], strides = [1, 1] : tensor<24768x16xi8> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<24768x16xi8>>
        return
      }
    }
  }
}
