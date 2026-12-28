hal.executable public @main$async_dispatch_20 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_20_matvec_like_192x16x1024_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_20_matvec_like_192x16x1024_i8xi8xi32() {
        %cst = arith.constant 1.270000e+02 : f32
        %cst_0 = arith.constant -1.270000e+02 : f32
        %cst_1 = arith.constant -3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 0.000000e+00 : f32
        %cst_6 = arith.constant 1.000000e+00 : f32
        %cst_7 = arith.constant 0.00787401571 : f32
        %c0 = arith.constant 0 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = arith.index_castui %0 : i32 to index
        %7 = arith.index_castui %1 : i32 to index
        %8 = arith.index_castui %2 : i32 to index
        %9 = arith.index_castui %3 : i32 to index
        %10 = arith.index_castui %4 : i32 to index
        %11 = arith.index_castui %5 : i32 to index
        %12:6 = util.assume.int 
            %6[<umin = 5184, umax = 5184, udiv = 5184>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 8256, umax = 8256, udiv = 8256>], 
            %7[<umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 4096, umax = 4096, udiv = 4096>], 
            %8[<umin = 2232832, umax = 2232832, udiv = 2232832>, <umin = 2207232, umax = 2207232, udiv = 2207232>, <umin = 2181632, umax = 2181632, udiv = 2181632>, <umin = 2156032, umax = 2156032, udiv = 2156032>, <umin = 2130432, umax = 2130432, udiv = 2130432>, <umin = 2104832, umax = 2104832, udiv = 2104832>, <umin = 2079232, umax = 2079232, udiv = 2079232>, <umin = 2053632, umax = 2053632, udiv = 2053632>, <umin = 2028032, umax = 2028032, udiv = 2028032>, <umin = 2002432, umax = 2002432, udiv = 2002432>, <umin = 1976832, umax = 1976832, udiv = 1976832>, <umin = 1951232, umax = 1951232, udiv = 1951232>, <umin = 1925632, umax = 1925632, udiv = 1925632>, <umin = 1900032, umax = 1900032, udiv = 1900032>, <umin = 1874432, umax = 1874432, udiv = 1874432>, <umin = 1848832, umax = 1848832, udiv = 1848832>, <umin = 1823232, umax = 1823232, udiv = 1823232>, <umin = 1797632, umax = 1797632, udiv = 1797632>, <umin = 1772032, umax = 1772032, udiv = 1772032>, <umin = 1746432, umax = 1746432, udiv = 1746432>, <umin = 1720832, umax = 1720832, udiv = 1720832>, <umin = 1695232, umax = 1695232, udiv = 1695232>, <umin = 1669632, umax = 1669632, udiv = 1669632>, <umin = 1644032, umax = 1644032, udiv = 1644032>, <umin = 1618432, umax = 1618432, udiv = 1618432>, <umin = 1592832, umax = 1592832, udiv = 1592832>, <umin = 1567232, umax = 1567232, udiv = 1567232>, <umin = 1541632, umax = 1541632, udiv = 1541632>], 
            %9[<umin = 2220544, umax = 2220544, udiv = 2220544>, <umin = 2194944, umax = 2194944, udiv = 2194944>, <umin = 2169344, umax = 2169344, udiv = 2169344>, <umin = 2143744, umax = 2143744, udiv = 2143744>, <umin = 2118144, umax = 2118144, udiv = 2118144>, <umin = 2092544, umax = 2092544, udiv = 2092544>, <umin = 2066944, umax = 2066944, udiv = 2066944>, <umin = 2041344, umax = 2041344, udiv = 2041344>, <umin = 2015744, umax = 2015744, udiv = 2015744>, <umin = 1990144, umax = 1990144, udiv = 1990144>, <umin = 1964544, umax = 1964544, udiv = 1964544>, <umin = 1938944, umax = 1938944, udiv = 1938944>, <umin = 1913344, umax = 1913344, udiv = 1913344>, <umin = 1887744, umax = 1887744, udiv = 1887744>, <umin = 1862144, umax = 1862144, udiv = 1862144>, <umin = 1836544, umax = 1836544, udiv = 1836544>, <umin = 1810944, umax = 1810944, udiv = 1810944>, <umin = 1785344, umax = 1785344, udiv = 1785344>, <umin = 1759744, umax = 1759744, udiv = 1759744>, <umin = 1734144, umax = 1734144, udiv = 1734144>, <umin = 1708544, umax = 1708544, udiv = 1708544>, <umin = 1682944, umax = 1682944, udiv = 1682944>, <umin = 1657344, umax = 1657344, udiv = 1657344>, <umin = 1631744, umax = 1631744, udiv = 1631744>, <umin = 1606144, umax = 1606144, udiv = 1606144>, <umin = 1580544, umax = 1580544, udiv = 1580544>, <umin = 1554944, umax = 1554944, udiv = 1554944>, <umin = 1529344, umax = 1529344, udiv = 1529344>], 
            %10[<umin = 0, umax = 0>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 4160, umax = 4160, udiv = 4160>], 
            %11[<umin = 3072, umax = 3072, udiv = 3072>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 8256, umax = 8256, udiv = 8256>, <umin = 7232, umax = 7232, udiv = 7232>]
          : index, index, index, index, index, index
        %13 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>>
        %14 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x1024x16xi8>>
        %15 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x1024x16xi8>>
        %16 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%12#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3072xf32>>
        %17 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %18 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%12#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3072xf32>>
        %19 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%12#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3072xi8>>
        %20 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%12#5) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %21 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>> -> tensor<1024xi8>
        %22 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0, 0, 0], sizes = [192, 1024, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x1024x16xi8>> -> tensor<192x1024x16xi8>
        %23 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [0, 0, 0], sizes = [192, 1024, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x1024x16xi8>> -> tensor<192x1024x16xi8>
        %24 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [0], sizes = [3072], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3072xf32>> -> tensor<3072xf32>
        %25 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %26 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [0], sizes = [3072], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3072xf32>> -> tensor<3072xf32>
        %27 = tensor.empty() : tensor<3072xi8>
        %28 = tensor.empty() : tensor<f32>
        %29 = tensor.empty() : tensor<3072xf32>
        %30 = tensor.empty() : tensor<192x16xi32>
        %31 = linalg.fill ins(%cst_2 : f32) outs(%28 : tensor<f32>) -> tensor<f32>
        %32 = linalg.fill ins(%c0_i32 : i32) outs(%30 : tensor<192x16xi32>) -> tensor<192x16xi32>
        %33 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%21, %22 : tensor<1024xi8>, tensor<192x1024x16xi8>) outs(%32 : tensor<192x16xi32>) {
        ^bb0(%in: i8, %in_9: i8, %out: i32):
          %38 = arith.extsi %in : i8 to i32
          %39 = arith.extsi %in_9 : i8 to i32
          %40 = arith.muli %38, %39 : i32
          %41 = arith.addi %out, %40 : i32
          linalg.yield %41 : i32
        } -> tensor<192x16xi32>
        %collapsed = tensor.collapse_shape %33 [[0, 1]] : tensor<192x16xi32> into tensor<3072xi32>
        %34 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%21, %23 : tensor<1024xi8>, tensor<192x1024x16xi8>) outs(%32 : tensor<192x16xi32>) {
        ^bb0(%in: i8, %in_9: i8, %out: i32):
          %38 = arith.extsi %in : i8 to i32
          %39 = arith.extsi %in_9 : i8 to i32
          %40 = arith.muli %38, %39 : i32
          %41 = arith.addi %out, %40 : i32
          linalg.yield %41 : i32
        } -> tensor<192x16xi32>
        %collapsed_8 = tensor.collapse_shape %34 [[0, 1]] : tensor<192x16xi32> into tensor<3072xi32>
        %35 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed, %24, %25, %collapsed_8, %26 : tensor<3072xi32>, tensor<3072xf32>, tensor<f32>, tensor<3072xi32>, tensor<3072xf32>) outs(%29 : tensor<3072xf32>) {
        ^bb0(%in: i32, %in_9: f32, %in_10: f32, %in_11: i32, %in_12: f32, %out: f32):
          %38 = arith.sitofp %in : i32 to f32
          %39 = arith.mulf %38, %in_9 : f32
          %40 = arith.mulf %in_10, %cst_7 : f32
          %41 = arith.mulf %39, %40 : f32
          %42 = arith.negf %41 : f32
          %43 = math.exp %42 : f32
          %44 = arith.addf %43, %cst_6 : f32
          %45 = arith.divf %cst_6, %44 : f32
          %46 = arith.sitofp %in_11 : i32 to f32
          %47 = arith.mulf %46, %in_12 : f32
          %48 = arith.mulf %47, %40 : f32
          %49 = arith.mulf %45, %41 : f32
          %50 = arith.mulf %49, %48 : f32
          linalg.yield %50 : f32
        } -> tensor<3072xf32>
        %36 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%35 : tensor<3072xf32>) outs(%31 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %38 = math.absf %in : f32
          %39 = arith.maximumf %38, %out : f32
          linalg.yield %39 : f32
        } -> tensor<f32>
        %37 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%35, %36 : tensor<3072xf32>, tensor<f32>) outs(%27 : tensor<3072xi8>) {
        ^bb0(%in: f32, %in_9: f32, %out: i8):
          %38 = arith.mulf %in_9, %cst_7 : f32
          %39 = arith.divf %cst_6, %38 : f32
          %40 = arith.mulf %in, %39 : f32
          %41 = arith.cmpf une, %40, %40 : f32
          %42 = arith.select %41, %cst_5, %40 : f32
          %43 = arith.cmpf oeq, %42, %cst_4 : f32
          %44 = arith.select %43, %cst_3, %42 : f32
          %45 = arith.cmpf oeq, %44, %cst_2 : f32
          %46 = arith.select %45, %cst_1, %44 : f32
          %47 = math.roundeven %46 : f32
          %48 = arith.cmpf ult, %47, %cst_0 : f32
          %49 = arith.select %48, %cst_0, %47 : f32
          %50 = arith.cmpf ugt, %49, %cst : f32
          %51 = arith.select %50, %cst, %49 : f32
          %52 = arith.fptosi %51 : f32 to i8
          linalg.yield %52 : i8
        } -> tensor<3072xi8>
        iree_tensor_ext.dispatch.tensor.store %37, %19, offsets = [0], sizes = [3072], strides = [1] : tensor<3072xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3072xi8>>
        iree_tensor_ext.dispatch.tensor.store %36, %20, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        return
      }
    }
  }
}
