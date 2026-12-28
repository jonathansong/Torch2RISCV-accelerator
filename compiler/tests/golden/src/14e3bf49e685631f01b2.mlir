hal.executable public @prefill$async_dispatch_108 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_108_matmul_like_16x512x16x2048_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_108_matmul_like_16x512x16x2048_i8xi8xi32() {
        %c0 = arith.constant 0 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int 
            %2[<umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 262208, umax = 262208, udiv = 262208>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 262208, umax = 262208, udiv = 262208>], 
            %3[<umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 294976, umax = 294976, udiv = 294976>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 294976, umax = 294976, udiv = 294976>]
          : index, index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x2048xi8>>
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x2048x16xi8>>
        %7 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x512x16xi32>>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [16, 2048], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x2048xi8>> -> tensor<16x2048xi8>
        %9 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0, 0, 0], sizes = [512, 2048, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x2048x16xi8>> -> tensor<512x2048x16xi8>
        %10 = tensor.empty() : tensor<16x512x16xi32>
        %11 = linalg.fill ins(%c0_i32 : i32) outs(%10 : tensor<16x512x16xi32>) -> tensor<16x512x16xi32>
        %12 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%8, %9 : tensor<16x2048xi8>, tensor<512x2048x16xi8>) outs(%11 : tensor<16x512x16xi32>) {
        ^bb0(%in: i8, %in_0: i8, %out: i32):
          %13 = arith.extsi %in : i8 to i32
          %14 = arith.extsi %in_0 : i8 to i32
          %15 = arith.muli %13, %14 : i32
          %16 = arith.addi %out, %15 : i32
          linalg.yield %16 : i32
        } -> tensor<16x512x16xi32>
        iree_tensor_ext.dispatch.tensor.store %12, %7, offsets = [0, 0, 0], sizes = [16, 512, 16], strides = [1, 1, 1] : tensor<16x512x16xi32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x512x16xi32>>
        return
      }
    }
  }
}
