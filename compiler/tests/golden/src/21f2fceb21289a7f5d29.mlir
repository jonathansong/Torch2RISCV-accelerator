hal.executable public @main$async_dispatch_13 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_13_scatter_132096x16xi8_dispatch_tensor_store ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_13_scatter_132096x16xi8_dispatch_tensor_store() {
        %c2064_i64 = arith.constant 2064 : i64
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int 
            %2[<umin = 5184, umax = 5184, udiv = 5184>, <umin = 10304, umax = 10304, udiv = 10304>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>], 
            %3[<umin = 58720256, umax = 58720256, udiv = 58720256>, <umin = 60833792, umax = 60833792, udiv = 60833792>, <umin = 62947328, umax = 62947328, udiv = 62947328>, <umin = 65060864, umax = 65060864, udiv = 65060864>, <umin = 67174400, umax = 67174400, udiv = 67174400>, <umin = 69287936, umax = 69287936, udiv = 69287936>, <umin = 71401472, umax = 71401472, udiv = 71401472>, <umin = 73515008, umax = 73515008, udiv = 73515008>, <umin = 75628544, umax = 75628544, udiv = 75628544>, <umin = 77742080, umax = 77742080, udiv = 77742080>, <umin = 79855616, umax = 79855616, udiv = 79855616>, <umin = 81969152, umax = 81969152, udiv = 81969152>, <umin = 84082688, umax = 84082688, udiv = 84082688>, <umin = 86196224, umax = 86196224, udiv = 86196224>, <umin = 88309760, umax = 88309760, udiv = 88309760>, <umin = 90423296, umax = 90423296, udiv = 90423296>, <umin = 92536832, umax = 92536832, udiv = 92536832>, <umin = 94650368, umax = 94650368, udiv = 94650368>, <umin = 96763904, umax = 96763904, udiv = 96763904>, <umin = 98877440, umax = 98877440, udiv = 98877440>, <umin = 100990976, umax = 100990976, udiv = 100990976>, <umin = 103104512, umax = 103104512, udiv = 103104512>, <umin = 105218048, umax = 105218048, udiv = 105218048>, <umin = 107331584, umax = 107331584, udiv = 107331584>, <umin = 109445120, umax = 109445120, udiv = 109445120>, <umin = 111558656, umax = 111558656, udiv = 111558656>, <umin = 113672192, umax = 113672192, udiv = 113672192>, <umin = 115785728, umax = 115785728, udiv = 115785728>]
          : index, index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>>
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(1) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16xi8>>
        %7 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(2) alignment(64) offset(%4#1) flags("None") : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<132096x16xi8>>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>> -> tensor<i64>
        %9 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0, 0], sizes = [64, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16xi8>> -> tensor<64x16xi8>
        %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [132096, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<132096x16xi8>> -> tensor<132096x16xi8>
        %11 = tensor.empty() : tensor<64xi64>
        %12 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%8 : tensor<i64>) outs(%11 : tensor<64xi64>) {
        ^bb0(%in: i64, %out: i64):
          %14 = linalg.index 0 : index
          %15 = arith.index_cast %14 : index to i64
          %16 = arith.muli %15, %c2064_i64 : i64
          %17 = arith.addi %16, %in : i64
          linalg.yield %17 : i64
        } -> tensor<64xi64>
        %13 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true) ins(%9, %12 : tensor<64x16xi8>, tensor<64xi64>) outs(%10 : tensor<132096x16xi8>) {
        ^bb0(%arg0: i8, %arg1: i8):
          iree_linalg_ext.yield %arg0 : i8
        } -> tensor<132096x16xi8>
        iree_tensor_ext.dispatch.tensor.store %13, %7, offsets = [0, 0], sizes = [132096, 16], strides = [1, 1] : tensor<132096x16xi8> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<132096x16xi8>>
        return
      }
    }
  }
}
