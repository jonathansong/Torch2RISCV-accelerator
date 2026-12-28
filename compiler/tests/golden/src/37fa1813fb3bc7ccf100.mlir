hal.executable public @main$async_dispatch_6 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_6_matvec_like_16x16x640_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_6_matvec_like_16x16x640_i8xi8xi32() {
        %cst = arith.constant 0.00787401571 : f32
        %c2560 = arith.constant 2560 : index
        %c0 = arith.constant 0 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = arith.index_castui %0 : i32 to index
        %4 = arith.index_castui %1 : i32 to index
        %5 = arith.index_castui %2 : i32 to index
        %6:3 = util.assume.int 
            %3[<umin = 5184, umax = 5184, udiv = 5184>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 2624, umax = 2624, udiv = 2624>], 
            %4[<umin = 1451520, umax = 1451520, udiv = 1451520>, <umin = 1440256, umax = 1440256, udiv = 1440256>, <umin = 1428992, umax = 1428992, udiv = 1428992>, <umin = 1417728, umax = 1417728, udiv = 1417728>, <umin = 1406464, umax = 1406464, udiv = 1406464>, <umin = 1395200, umax = 1395200, udiv = 1395200>, <umin = 1383936, umax = 1383936, udiv = 1383936>, <umin = 1372672, umax = 1372672, udiv = 1372672>, <umin = 1361408, umax = 1361408, udiv = 1361408>, <umin = 1350144, umax = 1350144, udiv = 1350144>, <umin = 1338880, umax = 1338880, udiv = 1338880>, <umin = 1327616, umax = 1327616, udiv = 1327616>, <umin = 1316352, umax = 1316352, udiv = 1316352>, <umin = 1305088, umax = 1305088, udiv = 1305088>, <umin = 1293824, umax = 1293824, udiv = 1293824>, <umin = 1282560, umax = 1282560, udiv = 1282560>, <umin = 1271296, umax = 1271296, udiv = 1271296>, <umin = 1260032, umax = 1260032, udiv = 1260032>], 
            %5[<umin = 2624, umax = 2624, udiv = 2624>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 4672, umax = 4672, udiv = 4672>]
          : index, index, index
        %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<640xi8>>
        %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x640x16xi8>>
        %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%6#1) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16xf32>>
        %10 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2560) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %11 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16xf32>>
        %12 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0], sizes = [640], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<640xi8>> -> tensor<640xi8>
        %13 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [16, 640, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x640x16xi8>> -> tensor<16x640x16xi8>
        %14 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [16, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16xf32>> -> tensor<16x16xf32>
        %15 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %16 = tensor.empty() : tensor<16x16xf32>
        %17 = tensor.empty() : tensor<16x16xi32>
        %18 = linalg.fill ins(%c0_i32 : i32) outs(%17 : tensor<16x16xi32>) -> tensor<16x16xi32>
        %19 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%12, %13 : tensor<640xi8>, tensor<16x640x16xi8>) outs(%18 : tensor<16x16xi32>) {
        ^bb0(%in: i8, %in_0: i8, %out: i32):
          %21 = arith.extsi %in : i8 to i32
          %22 = arith.extsi %in_0 : i8 to i32
          %23 = arith.muli %21, %22 : i32
          %24 = arith.addi %out, %23 : i32
          linalg.yield %24 : i32
        } -> tensor<16x16xi32>
        %20 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%19, %14, %15 : tensor<16x16xi32>, tensor<16x16xf32>, tensor<f32>) outs(%16 : tensor<16x16xf32>) {
        ^bb0(%in: i32, %in_0: f32, %in_1: f32, %out: f32):
          %21 = arith.sitofp %in : i32 to f32
          %22 = arith.mulf %21, %in_0 : f32
          %23 = arith.mulf %in_1, %cst : f32
          %24 = arith.mulf %22, %23 : f32
          linalg.yield %24 : f32
        } -> tensor<16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %20, %11, offsets = [0, 0], sizes = [16, 16], strides = [1, 1] : tensor<16x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16xf32>>
        return
      }
    }
  }
}
