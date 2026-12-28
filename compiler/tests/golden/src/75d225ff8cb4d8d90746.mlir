hal.executable public @main$async_dispatch_14 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_14_matvec_like_40x16x1024_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_14_matvec_like_40x16x1024_i8xi8xi32() {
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
            %4[<umin = 3712, umax = 3712, udiv = 3712>, <umin = 3712, umax = 3712, udiv = 3712>, <umin = 3712, umax = 3712, udiv = 3712>, <umin = 3712, umax = 3712, udiv = 3712>, <umin = 3712, umax = 3712, udiv = 3712>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4672, umax = 4672, udiv = 4672>], 
            %5[<umin = 3648, umax = 3648, udiv = 3648>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 2624, umax = 2624, udiv = 2624>], 
            %6[<umin = 1447936, umax = 1447936, udiv = 1447936>, <umin = 1436672, umax = 1436672, udiv = 1436672>, <umin = 1425408, umax = 1425408, udiv = 1425408>, <umin = 1414144, umax = 1414144, udiv = 1414144>, <umin = 1402880, umax = 1402880, udiv = 1402880>, <umin = 1391616, umax = 1391616, udiv = 1391616>, <umin = 1380352, umax = 1380352, udiv = 1380352>, <umin = 1369088, umax = 1369088, udiv = 1369088>, <umin = 1357824, umax = 1357824, udiv = 1357824>, <umin = 1346560, umax = 1346560, udiv = 1346560>, <umin = 1335296, umax = 1335296, udiv = 1335296>, <umin = 1324032, umax = 1324032, udiv = 1324032>, <umin = 1312768, umax = 1312768, udiv = 1312768>, <umin = 1301504, umax = 1301504, udiv = 1301504>, <umin = 1290240, umax = 1290240, udiv = 1290240>, <umin = 1278976, umax = 1278976, udiv = 1278976>, <umin = 1267712, umax = 1267712, udiv = 1267712>, <umin = 1256448, umax = 1256448, udiv = 1256448>], 
            %7[<umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 0, umax = 0>]
          : index, index, index, index
        %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>>
        %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<40x1024x16xi8>>
        %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%8#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<40x16xf32>>
        %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %13 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<40x16xf32>>
        %14 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>> -> tensor<1024xi8>
        %15 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0, 0], sizes = [40, 1024, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<40x1024x16xi8>> -> tensor<40x1024x16xi8>
        %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [40, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<40x16xf32>> -> tensor<40x16xf32>
        %17 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %18 = tensor.empty() : tensor<40x16xf32>
        %19 = tensor.empty() : tensor<40x16xi32>
        %20 = linalg.fill ins(%c0_i32 : i32) outs(%19 : tensor<40x16xi32>) -> tensor<40x16xi32>
        %21 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%14, %15 : tensor<1024xi8>, tensor<40x1024x16xi8>) outs(%20 : tensor<40x16xi32>) {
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
