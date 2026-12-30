hal.executable public @main$async_dispatch_12 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_12_scatter_3264x16xi8_dispatch_tensor_store ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_12_scatter_3264x16xi8_dispatch_tensor_store() {
        %c272_i64 = arith.constant 272 : i64
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int 
            %2[<umin = 6528, umax = 6528, udiv = 6528>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 6528, umax = 6528, udiv = 6528>, <umin = 1408, umax = 1408, udiv = 1408>], 
            %3[<umin = 199680, umax = 199680, udiv = 199680>, <umin = 307200, umax = 307200, udiv = 307200>, <umin = 414720, umax = 414720, udiv = 414720>, <umin = 522240, umax = 522240, udiv = 522240>]
          : index, index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>>
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(1) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12x16xi8>>
        %7 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(2) alignment(64) offset(%4#1) flags("None") : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<3264x16xi8>>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>> -> tensor<i64>
        %9 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0, 0], sizes = [12, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12x16xi8>> -> tensor<12x16xi8>
        %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [3264, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<3264x16xi8>> -> tensor<3264x16xi8>
        %11 = tensor.empty() : tensor<12xi64>
        %12 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%8 : tensor<i64>) outs(%11 : tensor<12xi64>) {
        ^bb0(%in: i64, %out: i64):
          %14 = linalg.index 0 : index
          %15 = arith.index_cast %14 : index to i64
          %16 = arith.muli %15, %c272_i64 : i64
          %17 = arith.addi %16, %in : i64
          linalg.yield %17 : i64
        } -> tensor<12xi64>
        %13 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true) ins(%9, %12 : tensor<12x16xi8>, tensor<12xi64>) outs(%10 : tensor<3264x16xi8>) {
        ^bb0(%arg0: i8, %arg1: i8):
          iree_linalg_ext.yield %arg0 : i8
        } -> tensor<3264x16xi8>
        iree_tensor_ext.dispatch.tensor.store %13, %7, offsets = [0, 0], sizes = [3264, 16], strides = [1, 1] : tensor<3264x16xi8> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<3264x16xi8>>
        return
      }
    }
  }
}
