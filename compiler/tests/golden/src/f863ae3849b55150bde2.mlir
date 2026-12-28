hal.executable public @main$async_dispatch_19 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_19_matvec_like_512x16x2048_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_19_matvec_like_512x16x2048_i8xi8xi32() {
        %cst = arith.constant 1.270000e+02 : f32
        %cst_0 = arith.constant -1.270000e+02 : f32
        %cst_1 = arith.constant -3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 0.000000e+00 : f32
        %cst_6 = arith.constant 1.000000e+00 : f32
        %cst_7 = arith.constant 0.00787401571 : f32
        %c64 = arith.constant 64 : index
        %c0 = arith.constant 0 : index
        %c2112 = arith.constant 2112 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = arith.index_castui %0 : i32 to index
        %4 = arith.index_castui %1 : i32 to index
        %5 = arith.index_castui %2 : i32 to index
        %6:3 = util.assume.int 
            %3[<umin = 2257920, umax = 2257920, udiv = 2257920>, <umin = 2192384, umax = 2192384, udiv = 2192384>, <umin = 2126848, umax = 2126848, udiv = 2126848>, <umin = 2061312, umax = 2061312, udiv = 2061312>, <umin = 1995776, umax = 1995776, udiv = 1995776>, <umin = 1930240, umax = 1930240, udiv = 1930240>, <umin = 1864704, umax = 1864704, udiv = 1864704>, <umin = 1799168, umax = 1799168, udiv = 1799168>, <umin = 1733632, umax = 1733632, udiv = 1733632>, <umin = 1668096, umax = 1668096, udiv = 1668096>, <umin = 1602560, umax = 1602560, udiv = 1602560>, <umin = 1537024, umax = 1537024, udiv = 1537024>, <umin = 1471488, umax = 1471488, udiv = 1471488>, <umin = 1405952, umax = 1405952, udiv = 1405952>, <umin = 1340416, umax = 1340416, udiv = 1340416>, <umin = 1274880, umax = 1274880, udiv = 1274880>], 
            %4[<umin = 2225152, umax = 2225152, udiv = 2225152>, <umin = 2159616, umax = 2159616, udiv = 2159616>, <umin = 2094080, umax = 2094080, udiv = 2094080>, <umin = 2028544, umax = 2028544, udiv = 2028544>, <umin = 1963008, umax = 1963008, udiv = 1963008>, <umin = 1897472, umax = 1897472, udiv = 1897472>, <umin = 1831936, umax = 1831936, udiv = 1831936>, <umin = 1766400, umax = 1766400, udiv = 1766400>, <umin = 1700864, umax = 1700864, udiv = 1700864>, <umin = 1635328, umax = 1635328, udiv = 1635328>, <umin = 1569792, umax = 1569792, udiv = 1569792>, <umin = 1504256, umax = 1504256, udiv = 1504256>, <umin = 1438720, umax = 1438720, udiv = 1438720>, <umin = 1373184, umax = 1373184, udiv = 1373184>, <umin = 1307648, umax = 1307648, udiv = 1307648>, <umin = 1242112, umax = 1242112, udiv = 1242112>], 
            %5[<umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 16896, umax = 16896, udiv = 16896>, <umin = 10368, umax = 10368, udiv = 10368>]
          : index, index, index
        %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c64) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xi8>>
        %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x2048x16xi8>>
        %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x2048x16xi8>>
        %10 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%6#0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>>
        %11 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %12 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%6#1) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>>
        %13 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192xi8>>
        %14 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%c2112) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %15 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0], sizes = [2048], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xi8>> -> tensor<2048xi8>
        %16 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [512, 2048, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x2048x16xi8>> -> tensor<512x2048x16xi8>
        %17 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0, 0], sizes = [512, 2048, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x2048x16xi8>> -> tensor<512x2048x16xi8>
        %18 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0], sizes = [8192], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>> -> tensor<8192xf32>
        %19 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %20 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0], sizes = [8192], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>> -> tensor<8192xf32>
        %21 = tensor.empty() : tensor<8192xi8>
        %22 = tensor.empty() : tensor<f32>
        %23 = tensor.empty() : tensor<8192xf32>
        %24 = tensor.empty() : tensor<512x16xi32>
        %25 = linalg.fill ins(%cst_2 : f32) outs(%22 : tensor<f32>) -> tensor<f32>
        %26 = linalg.fill ins(%c0_i32 : i32) outs(%24 : tensor<512x16xi32>) -> tensor<512x16xi32>
        %27 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%15, %16 : tensor<2048xi8>, tensor<512x2048x16xi8>) outs(%26 : tensor<512x16xi32>) {
        ^bb0(%in: i8, %in_9: i8, %out: i32):
          %32 = arith.extsi %in : i8 to i32
          %33 = arith.extsi %in_9 : i8 to i32
          %34 = arith.muli %32, %33 : i32
          %35 = arith.addi %out, %34 : i32
          linalg.yield %35 : i32
        } -> tensor<512x16xi32>
        %collapsed = tensor.collapse_shape %27 [[0, 1]] : tensor<512x16xi32> into tensor<8192xi32>
        %28 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%15, %17 : tensor<2048xi8>, tensor<512x2048x16xi8>) outs(%26 : tensor<512x16xi32>) {
        ^bb0(%in: i8, %in_9: i8, %out: i32):
          %32 = arith.extsi %in : i8 to i32
          %33 = arith.extsi %in_9 : i8 to i32
          %34 = arith.muli %32, %33 : i32
          %35 = arith.addi %out, %34 : i32
          linalg.yield %35 : i32
        } -> tensor<512x16xi32>
        %collapsed_8 = tensor.collapse_shape %28 [[0, 1]] : tensor<512x16xi32> into tensor<8192xi32>
        %29 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed, %18, %19, %collapsed_8, %20 : tensor<8192xi32>, tensor<8192xf32>, tensor<f32>, tensor<8192xi32>, tensor<8192xf32>) outs(%23 : tensor<8192xf32>) {
        ^bb0(%in: i32, %in_9: f32, %in_10: f32, %in_11: i32, %in_12: f32, %out: f32):
          %32 = arith.sitofp %in : i32 to f32
          %33 = arith.mulf %32, %in_9 : f32
          %34 = arith.mulf %in_10, %cst_7 : f32
          %35 = arith.mulf %33, %34 : f32
          %36 = arith.negf %35 : f32
          %37 = math.exp %36 : f32
          %38 = arith.addf %37, %cst_6 : f32
          %39 = arith.divf %cst_6, %38 : f32
          %40 = arith.sitofp %in_11 : i32 to f32
          %41 = arith.mulf %40, %in_12 : f32
          %42 = arith.mulf %41, %34 : f32
          %43 = arith.mulf %39, %35 : f32
          %44 = arith.mulf %43, %42 : f32
          linalg.yield %44 : f32
        } -> tensor<8192xf32>
        %30 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%29 : tensor<8192xf32>) outs(%25 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %32 = math.absf %in : f32
          %33 = arith.maximumf %32, %out : f32
          linalg.yield %33 : f32
        } -> tensor<f32>
        %31 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%29, %30 : tensor<8192xf32>, tensor<f32>) outs(%21 : tensor<8192xi8>) {
        ^bb0(%in: f32, %in_9: f32, %out: i8):
          %32 = arith.mulf %in_9, %cst_7 : f32
          %33 = arith.divf %cst_6, %32 : f32
          %34 = arith.mulf %in, %33 : f32
          %35 = arith.cmpf une, %34, %34 : f32
          %36 = arith.select %35, %cst_5, %34 : f32
          %37 = arith.cmpf oeq, %36, %cst_4 : f32
          %38 = arith.select %37, %cst_3, %36 : f32
          %39 = arith.cmpf oeq, %38, %cst_2 : f32
          %40 = arith.select %39, %cst_1, %38 : f32
          %41 = math.roundeven %40 : f32
          %42 = arith.cmpf ult, %41, %cst_0 : f32
          %43 = arith.select %42, %cst_0, %41 : f32
          %44 = arith.cmpf ugt, %43, %cst : f32
          %45 = arith.select %44, %cst, %43 : f32
          %46 = arith.fptosi %45 : f32 to i8
          linalg.yield %46 : i8
        } -> tensor<8192xi8>
        iree_tensor_ext.dispatch.tensor.store %31, %13, offsets = [0], sizes = [8192], strides = [1] : tensor<8192xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192xi8>>
        iree_tensor_ext.dispatch.tensor.store %30, %14, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        return
      }
    }
  }
}
