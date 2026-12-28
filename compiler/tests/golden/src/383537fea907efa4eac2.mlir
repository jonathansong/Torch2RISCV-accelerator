hal.executable public @main$async_dispatch_9 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_9_reduction_8x128_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_9_reduction_8x128_f32() {
        %cst = arith.constant 9.99999997E-7 : f32
        %cst_0 = arith.constant 7.812500e-03 : f32
        %cst_1 = arith.constant 0.000000e+00 : f32
        %cst_2 = arith.constant 0.00787401571 : f32
        %0 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = arith.index_castui %0 : i32 to index
        %6 = arith.index_castui %1 : i32 to index
        %7 = arith.index_castui %2 : i32 to index
        %8 = arith.index_castui %3 : i32 to index
        %9 = arith.index_castui %4 : i32 to index
        %10:5 = util.assume.int 
            %5[<umin = 5184, umax = 5184, udiv = 5184>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>], 
            %6[<umin = 5120, umax = 5120, udiv = 5120>, <umin = 9216, umax = 9216, udiv = 9216>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>], 
            %7[<umin = 1525248, umax = 1525248, udiv = 1525248>, <umin = 1508864, umax = 1508864, udiv = 1508864>, <umin = 1492480, umax = 1492480, udiv = 1492480>, <umin = 1476096, umax = 1476096, udiv = 1476096>, <umin = 1459712, umax = 1459712, udiv = 1459712>, <umin = 1443328, umax = 1443328, udiv = 1443328>, <umin = 1426944, umax = 1426944, udiv = 1426944>, <umin = 1410560, umax = 1410560, udiv = 1410560>, <umin = 1394176, umax = 1394176, udiv = 1394176>, <umin = 1377792, umax = 1377792, udiv = 1377792>, <umin = 1361408, umax = 1361408, udiv = 1361408>, <umin = 1345024, umax = 1345024, udiv = 1345024>, <umin = 1328640, umax = 1328640, udiv = 1328640>, <umin = 1312256, umax = 1312256, udiv = 1312256>, <umin = 1295872, umax = 1295872, udiv = 1295872>, <umin = 1279488, umax = 1279488, udiv = 1279488>, <umin = 1263104, umax = 1263104, udiv = 1263104>, <umin = 1246720, umax = 1246720, udiv = 1246720>, <umin = 1230336, umax = 1230336, udiv = 1230336>, <umin = 1213952, umax = 1213952, udiv = 1213952>, <umin = 1197568, umax = 1197568, udiv = 1197568>, <umin = 1181184, umax = 1181184, udiv = 1181184>, <umin = 1164800, umax = 1164800, udiv = 1164800>, <umin = 1148416, umax = 1148416, udiv = 1148416>, <umin = 1132032, umax = 1132032, udiv = 1132032>, <umin = 1115648, umax = 1115648, udiv = 1115648>, <umin = 1099264, umax = 1099264, udiv = 1099264>, <umin = 1082880, umax = 1082880, udiv = 1082880>], 
            %8[<umin = 2245120, umax = 2245120, udiv = 2245120>, <umin = 2219520, umax = 2219520, udiv = 2219520>, <umin = 2193920, umax = 2193920, udiv = 2193920>, <umin = 2168320, umax = 2168320, udiv = 2168320>, <umin = 2142720, umax = 2142720, udiv = 2142720>, <umin = 2117120, umax = 2117120, udiv = 2117120>, <umin = 2091520, umax = 2091520, udiv = 2091520>, <umin = 2065920, umax = 2065920, udiv = 2065920>, <umin = 2040320, umax = 2040320, udiv = 2040320>, <umin = 2014720, umax = 2014720, udiv = 2014720>, <umin = 1989120, umax = 1989120, udiv = 1989120>, <umin = 1963520, umax = 1963520, udiv = 1963520>, <umin = 1937920, umax = 1937920, udiv = 1937920>, <umin = 1912320, umax = 1912320, udiv = 1912320>, <umin = 1886720, umax = 1886720, udiv = 1886720>, <umin = 1861120, umax = 1861120, udiv = 1861120>, <umin = 1835520, umax = 1835520, udiv = 1835520>, <umin = 1809920, umax = 1809920, udiv = 1809920>, <umin = 1784320, umax = 1784320, udiv = 1784320>, <umin = 1758720, umax = 1758720, udiv = 1758720>, <umin = 1733120, umax = 1733120, udiv = 1733120>, <umin = 1707520, umax = 1707520, udiv = 1707520>, <umin = 1681920, umax = 1681920, udiv = 1681920>, <umin = 1656320, umax = 1656320, udiv = 1656320>, <umin = 1630720, umax = 1630720, udiv = 1630720>, <umin = 1605120, umax = 1605120, udiv = 1605120>, <umin = 1579520, umax = 1579520, udiv = 1579520>, <umin = 1553920, umax = 1553920, udiv = 1553920>], 
            %9[<umin = 18496, umax = 18496, udiv = 18496>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>, <umin = 20608, umax = 20608, udiv = 20608>]
          : index, index, index, index, index
        %11 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x128xi32>>
        %12 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%10#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x128xf32>>
        %13 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %14 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%10#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>>
        %15 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%10#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8x128xf32>>
        %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [8, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x128xi32>> -> tensor<8x128xi32>
        %17 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0], sizes = [8, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x128xf32>> -> tensor<8x128xf32>
        %18 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %19 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0], sizes = [128], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>> -> tensor<128xf32>
        %20 = tensor.empty() : tensor<8xf32>
        %21 = tensor.empty() : tensor<8x128xf32>
        %22 = linalg.fill ins(%cst_1 : f32) outs(%20 : tensor<8xf32>) -> tensor<8xf32>
        %23 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%16, %17, %18 : tensor<8x128xi32>, tensor<8x128xf32>, tensor<f32>) outs(%21 : tensor<8x128xf32>) {
        ^bb0(%in: i32, %in_3: f32, %in_4: f32, %out: f32):
          %26 = arith.sitofp %in : i32 to f32
          %27 = arith.mulf %26, %in_3 : f32
          %28 = arith.mulf %in_4, %cst_2 : f32
          %29 = arith.mulf %27, %28 : f32
          linalg.yield %29 : f32
        } -> tensor<8x128xf32>
        %24 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%23 : tensor<8x128xf32>) outs(%22 : tensor<8xf32>) {
        ^bb0(%in: f32, %out: f32):
          %26 = arith.mulf %in, %in : f32
          %27 = arith.addf %26, %out : f32
          linalg.yield %27 : f32
        } -> tensor<8xf32>
        %25 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%23, %24, %19 : tensor<8x128xf32>, tensor<8xf32>, tensor<128xf32>) outs(%21 : tensor<8x128xf32>) {
        ^bb0(%in: f32, %in_3: f32, %in_4: f32, %out: f32):
          %26 = arith.mulf %in_3, %cst_0 : f32
          %27 = arith.addf %26, %cst : f32
          %28 = math.rsqrt %27 : f32
          %29 = arith.mulf %in, %28 : f32
          %30 = arith.mulf %29, %in_4 : f32
          linalg.yield %30 : f32
        } -> tensor<8x128xf32>
        iree_tensor_ext.dispatch.tensor.store %25, %15, offsets = [0, 0], sizes = [8, 128], strides = [1, 1] : tensor<8x128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8x128xf32>>
        return
      }
    }
  }
}
