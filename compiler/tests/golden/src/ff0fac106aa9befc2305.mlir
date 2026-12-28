hal.executable public @main$async_dispatch_22 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_22_matvec_like_40x16x2048_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_22_matvec_like_40x16x2048_i8xi8xi32() {
        %cst = arith.constant 0.00787401571 : f32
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
            %4[<umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 64, umax = 64, udiv = 64>], 
            %5[<umin = 9856, umax = 9856, udiv = 9856>, <umin = 9856, umax = 9856, udiv = 9856>, <umin = 9856, umax = 9856, udiv = 9856>, <umin = 9856, umax = 9856, udiv = 9856>, <umin = 9856, umax = 9856, udiv = 9856>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 9088, umax = 9088, udiv = 9088>, <umin = 2112, umax = 2112, udiv = 2112>], 
            %6[<umin = 1445376, umax = 1445376, udiv = 1445376>, <umin = 1434112, umax = 1434112, udiv = 1434112>, <umin = 1422848, umax = 1422848, udiv = 1422848>, <umin = 1411584, umax = 1411584, udiv = 1411584>, <umin = 1400320, umax = 1400320, udiv = 1400320>, <umin = 1389056, umax = 1389056, udiv = 1389056>, <umin = 1377792, umax = 1377792, udiv = 1377792>, <umin = 1366528, umax = 1366528, udiv = 1366528>, <umin = 1355264, umax = 1355264, udiv = 1355264>, <umin = 1344000, umax = 1344000, udiv = 1344000>, <umin = 1332736, umax = 1332736, udiv = 1332736>, <umin = 1321472, umax = 1321472, udiv = 1321472>, <umin = 1310208, umax = 1310208, udiv = 1310208>, <umin = 1298944, umax = 1298944, udiv = 1298944>, <umin = 1287680, umax = 1287680, udiv = 1287680>, <umin = 1276416, umax = 1276416, udiv = 1276416>, <umin = 1265152, umax = 1265152, udiv = 1265152>, <umin = 1253888, umax = 1253888, udiv = 1253888>], 
            %7[<umin = 3648, umax = 3648, udiv = 3648>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 0, umax = 0>, <umin = 5184, umax = 5184, udiv = 5184>]
          : index, index, index, index
        %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xi8>>
        %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<40x2048x16xi8>>
        %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%8#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<40x16xf32>>
        %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %13 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<40x16xf32>>
        %14 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0], sizes = [2048], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xi8>> -> tensor<2048xi8>
        %15 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0, 0], sizes = [40, 2048, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<40x2048x16xi8>> -> tensor<40x2048x16xi8>
        %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [40, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<40x16xf32>> -> tensor<40x16xf32>
        %17 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %18 = tensor.empty() : tensor<40x16xf32>
        %19 = tensor.empty() : tensor<40x16xi32>
        %20 = linalg.fill ins(%c0_i32 : i32) outs(%19 : tensor<40x16xi32>) -> tensor<40x16xi32>
        %21 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%14, %15 : tensor<2048xi8>, tensor<40x2048x16xi8>) outs(%20 : tensor<40x16xi32>) {
        ^bb0(%in: i8, %in_0: i8, %out: i32):
          %23 = arith.extsi %in : i8 to i32
          %24 = arith.extsi %in_0 : i8 to i32
          %25 = arith.muli %23, %24 : i32
          %26 = arith.addi %out, %25 : i32
          linalg.yield %26 : i32
        } -> tensor<40x16xi32>
        %22 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%21, %16, %17 : tensor<40x16xi32>, tensor<40x16xf32>, tensor<f32>) outs(%18 : tensor<40x16xf32>) {
        ^bb0(%in: i32, %in_0: f32, %in_1: f32, %out: f32):
          %23 = arith.sitofp %in : i32 to f32
          %24 = arith.mulf %23, %in_0 : f32
          %25 = arith.mulf %in_1, %cst : f32
          %26 = arith.mulf %24, %25 : f32
          linalg.yield %26 : f32
        } -> tensor<40x16xf32>
        iree_tensor_ext.dispatch.tensor.store %22, %13, offsets = [0, 0], sizes = [40, 16], strides = [1, 1] : tensor<40x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<40x16xf32>>
        return
      }
    }
  }
}
