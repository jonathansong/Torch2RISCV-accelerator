hal.executable public @main$async_dispatch_20 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_20_matvec_like_128x16x8192_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_20_matvec_like_128x16x8192_i8xi8xi32() {
        %cst = arith.constant 0.00787401571 : f32
        %c2112 = arith.constant 2112 : index
        %c0 = arith.constant 0 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = arith.index_castui %0 : i32 to index
        %5 = arith.index_castui %1 : i32 to index
        %6 = arith.index_castui %2 : i32 to index
        %7 = arith.index_castui %3 : i32 to index
        %8:4 = util.assume.int 
            %4[<umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 10368, umax = 10368, udiv = 10368>], 
            %5[<umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 2176, umax = 2176, udiv = 2176>], 
            %6[<umin = 1221632, umax = 1221632, udiv = 1221632>, <umin = 1201152, umax = 1201152, udiv = 1201152>, <umin = 1180672, umax = 1180672, udiv = 1180672>, <umin = 1160192, umax = 1160192, udiv = 1160192>, <umin = 1139712, umax = 1139712, udiv = 1139712>, <umin = 1119232, umax = 1119232, udiv = 1119232>, <umin = 1098752, umax = 1098752, udiv = 1098752>, <umin = 1078272, umax = 1078272, udiv = 1078272>, <umin = 1057792, umax = 1057792, udiv = 1057792>, <umin = 1037312, umax = 1037312, udiv = 1037312>, <umin = 1016832, umax = 1016832, udiv = 1016832>, <umin = 996352, umax = 996352, udiv = 996352>, <umin = 975872, umax = 975872, udiv = 975872>, <umin = 955392, umax = 955392, udiv = 955392>, <umin = 934912, umax = 934912, udiv = 934912>, <umin = 914432, umax = 914432, udiv = 914432>], 
            %7[<umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 18560, umax = 18560, udiv = 18560>]
          : index, index, index, index
        %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xi8>>
        %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x8192x16xi8>>
        %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16xf32>>
        %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%8#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16xf32>>
        %13 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2112) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %14 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x16xf32>>
        %15 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0], sizes = [8192], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xi8>> -> tensor<8192xi8>
        %16 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0, 0], sizes = [128, 8192, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x8192x16xi8>> -> tensor<128x8192x16xi8>
        %17 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [128, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16xf32>> -> tensor<128x16xf32>
        %18 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0], sizes = [128, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16xf32>> -> tensor<128x16xf32>
        %19 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %20 = tensor.empty() : tensor<128x16xf32>
        %21 = tensor.empty() : tensor<128x16xi32>
        %22 = linalg.fill ins(%c0_i32 : i32) outs(%21 : tensor<128x16xi32>) -> tensor<128x16xi32>
        %23 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%15, %16 : tensor<8192xi8>, tensor<128x8192x16xi8>) outs(%22 : tensor<128x16xi32>) {
        ^bb0(%in: i8, %in_0: i8, %out: i32):
          %25 = arith.extsi %in : i8 to i32
          %26 = arith.extsi %in_0 : i8 to i32
          %27 = arith.muli %25, %26 : i32
          %28 = arith.addi %out, %27 : i32
          linalg.yield %28 : i32
        } -> tensor<128x16xi32>
        %24 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%17, %23, %18, %19 : tensor<128x16xf32>, tensor<128x16xi32>, tensor<128x16xf32>, tensor<f32>) outs(%20 : tensor<128x16xf32>) {
        ^bb0(%in: f32, %in_0: i32, %in_1: f32, %in_2: f32, %out: f32):
          %25 = arith.sitofp %in_0 : i32 to f32
          %26 = arith.mulf %25, %in_1 : f32
          %27 = arith.mulf %in_2, %cst : f32
          %28 = arith.mulf %26, %27 : f32
          %29 = arith.addf %in, %28 : f32
          linalg.yield %29 : f32
        } -> tensor<128x16xf32>
        iree_tensor_ext.dispatch.tensor.store %24, %14, offsets = [0, 0], sizes = [128, 16], strides = [1, 1] : tensor<128x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x16xf32>>
        return
      }
    }
  }
}
