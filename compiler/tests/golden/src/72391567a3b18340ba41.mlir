hal.executable public @main$async_dispatch_20 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_20_elementwise_32_i32xf32xf32xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_20_elementwise_32_i32xf32xf32xf32() {
        %cst = arith.constant 0.000000e+00 : f32
        %cst_0 = arith.constant 0.00787401571 : f32
        %c1088 = arith.constant 1088 : index
        %c0 = arith.constant 0 : index
        %c1216 = arith.constant 1216 : index
        %0 = hal.interface.constant.load layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = arith.index_castui %0 : i32 to index
        %2 = util.assume.int %1[<umin = 289664, umax = 289664, udiv = 289664>, <umin = 277248, umax = 277248, udiv = 277248>, <umin = 264832, umax = 264832, udiv = 264832>, <umin = 252416, umax = 252416, udiv = 252416>, <umin = 240000, umax = 240000, udiv = 240000>, <umin = 227584, umax = 227584, udiv = 227584>, <umin = 215168, umax = 215168, udiv = 215168>, <umin = 202752, umax = 202752, udiv = 202752>, <umin = 190336, umax = 190336, udiv = 190336>, <umin = 177920, umax = 177920, udiv = 177920>, <umin = 165504, umax = 165504, udiv = 165504>, <umin = 153088, umax = 153088, udiv = 153088>, <umin = 140672, umax = 140672, udiv = 140672>, <umin = 128256, umax = 128256, udiv = 128256>, <umin = 115840, umax = 115840, udiv = 115840>, <umin = 103424, umax = 103424, udiv = 103424>, <umin = 91008, umax = 91008, udiv = 91008>, <umin = 78592, umax = 78592, udiv = 78592>, <umin = 66176, umax = 66176, udiv = 66176>, <umin = 53760, umax = 53760, udiv = 53760>, <umin = 41344, umax = 41344, udiv = 41344>, <umin = 28928, umax = 28928, udiv = 28928>, <umin = 16512, umax = 16512, udiv = 16512>, <umin = 4096, umax = 4096, udiv = 4096>] : index
        %3 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c1088) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32xi32>>
        %4 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32xf32>>
        %5 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %6 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c1216) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32xf32>>
        %7 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0], sizes = [32], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32xi32>> -> tensor<32xi32>
        %8 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0], sizes = [32], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32xf32>> -> tensor<32xf32>
        %9 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %10 = tensor.empty() : tensor<32xf32>
        %11 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%7, %8, %9 : tensor<32xi32>, tensor<32xf32>, tensor<f32>) outs(%10 : tensor<32xf32>) {
        ^bb0(%in: i32, %in_1: f32, %in_2: f32, %out: f32):
          %12 = arith.sitofp %in : i32 to f32
          %13 = arith.mulf %12, %in_1 : f32
          %14 = arith.mulf %in_2, %cst_0 : f32
          %15 = arith.mulf %13, %14 : f32
          %16 = arith.addf %15, %cst : f32
          linalg.yield %16 : f32
        } -> tensor<32xf32>
        iree_tensor_ext.dispatch.tensor.store %11, %6, offsets = [0], sizes = [32], strides = [1] : tensor<32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32xf32>>
        return
      }
    }
  }
}
