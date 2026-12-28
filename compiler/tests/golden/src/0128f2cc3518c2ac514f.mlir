hal.executable public @main$async_dispatch_13 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 64 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_13_matmul_like_8x2x4x16xD_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2, %arg3)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_13_matmul_like_8x2x4x16xD_i32() {
        %c32_i64 = arith.constant 32 : i64
        %c0_i64 = arith.constant 0 : i64
        %cst = arith.constant 1.000000e+00 : f32
        %cst_0 = arith.constant 0.000000e+00 : f32
        %cst_1 = arith.constant 0x7F800000 : f32
        %cst_2 = arith.constant 3.40282347E+38 : f32
        %cst_3 = arith.constant 0xFF800000 : f32
        %cst_4 = arith.constant -3.40282347E+38 : f32
        %cst_5 = arith.constant -1.270000e+02 : f32
        %cst_6 = arith.constant 1.270000e+02 : f32
        %c16 = arith.constant 16 : index
        %c32 = arith.constant 32 : index
        %c2 = arith.constant 2 : index
        %c1 = arith.constant 1 : index
        %cst_7 = arith.constant 0.00787401571 : f32
        %c0 = arith.constant 0 : index
        %c4672 = arith.constant 4672 : index
        %c4608 = arith.constant 4608 : index
        %c4096 = arith.constant 4096 : index
        %c4352 = arith.constant 4352 : index
        %c8768 = arith.constant 8768 : index
        %c8832 = arith.constant 8832 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = hal.interface.constant.load layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
        %7 = hal.interface.constant.load layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
        %8 = hal.interface.constant.load layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(8) : i32
        %9 = hal.interface.constant.load layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(9) : i32
        %10 = hal.interface.constant.load layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(10) : i32
        %11 = arith.index_castui %0 : i32 to index
        %12 = arith.index_castui %1 : i32 to index
        %13 = arith.extui %2 : i32 to i64
        %14 = arith.extui %3 : i32 to i64
        %15 = arith.shli %14, %c32_i64 : i64
        %16 = arith.ori %13, %15 : i64
        %17 = arith.index_castui %16 : i64 to index
        %18 = arith.extui %4 : i32 to i64
        %19 = arith.extui %5 : i32 to i64
        %20 = arith.shli %19, %c32_i64 : i64
        %21 = arith.ori %18, %20 : i64
        %22 = arith.index_castui %21 : i64 to index
        %23 = arith.extui %6 : i32 to i64
        %24 = arith.extui %7 : i32 to i64
        %25 = arith.shli %24, %c32_i64 : i64
        %26 = arith.ori %23, %25 : i64
        %27 = arith.index_castui %26 : i64 to index
        %28 = arith.bitcast %8 : i32 to f32
        %29 = arith.bitcast %9 : i32 to f32
        %30 = arith.index_castui %10 : i32 to index
        %31:6 = util.assume.int 
            %11[<umin = 293888, umax = 293888, udiv = 293888>, <umin = 281472, umax = 281472, udiv = 281472>, <umin = 269056, umax = 269056, udiv = 269056>, <umin = 256640, umax = 256640, udiv = 256640>, <umin = 244224, umax = 244224, udiv = 244224>, <umin = 231808, umax = 231808, udiv = 231808>, <umin = 219392, umax = 219392, udiv = 219392>, <umin = 206976, umax = 206976, udiv = 206976>, <umin = 194560, umax = 194560, udiv = 194560>, <umin = 182144, umax = 182144, udiv = 182144>, <umin = 169728, umax = 169728, udiv = 169728>, <umin = 157312, umax = 157312, udiv = 157312>, <umin = 144896, umax = 144896, udiv = 144896>, <umin = 132480, umax = 132480, udiv = 132480>, <umin = 120064, umax = 120064, udiv = 120064>, <umin = 107648, umax = 107648, udiv = 107648>, <umin = 95232, umax = 95232, udiv = 95232>, <umin = 82816, umax = 82816, udiv = 82816>, <umin = 70400, umax = 70400, udiv = 70400>, <umin = 57984, umax = 57984, udiv = 57984>, <umin = 45568, umax = 45568, udiv = 45568>, <umin = 33152, umax = 33152, udiv = 33152>, <umin = 20736, umax = 20736, udiv = 20736>, <umin = 8320, umax = 8320, udiv = 8320>], 
            %12[<umin = 786432, umax = 786432, udiv = 786432>, <umin = 827392, umax = 827392, udiv = 827392>, <umin = 868352, umax = 868352, udiv = 868352>, <umin = 909312, umax = 909312, udiv = 909312>, <umin = 950272, umax = 950272, udiv = 950272>, <umin = 991232, umax = 991232, udiv = 991232>, <umin = 1032192, umax = 1032192, udiv = 1032192>, <umin = 1073152, umax = 1073152, udiv = 1073152>, <umin = 1114112, umax = 1114112, udiv = 1114112>, <umin = 1155072, umax = 1155072, udiv = 1155072>, <umin = 1196032, umax = 1196032, udiv = 1196032>, <umin = 1236992, umax = 1236992, udiv = 1236992>, <umin = 1277952, umax = 1277952, udiv = 1277952>, <umin = 1318912, umax = 1318912, udiv = 1318912>, <umin = 1359872, umax = 1359872, udiv = 1359872>, <umin = 1400832, umax = 1400832, udiv = 1400832>, <umin = 1441792, umax = 1441792, udiv = 1441792>, <umin = 1482752, umax = 1482752, udiv = 1482752>, <umin = 1523712, umax = 1523712, udiv = 1523712>, <umin = 1564672, umax = 1564672, udiv = 1564672>, <umin = 1605632, umax = 1605632, udiv = 1605632>, <umin = 1646592, umax = 1646592, udiv = 1646592>, <umin = 1687552, umax = 1687552, udiv = 1687552>, <umin = 1728512, umax = 1728512, udiv = 1728512>], 
            %17<umin = 0, umax = 9007199254740991>, 
            %22<umin = 0, umax = 9007199254740991>, 
            %27<umin = 0, umax = 9007199254740991>, 
            %30[<umin = 0, umax = 0>, <umin = 64, umax = 64, udiv = 64>, <umin = 128, umax = 128, udiv = 128>, <umin = 192, umax = 192, udiv = 192>, <umin = 256, umax = 256, udiv = 256>, <umin = 320, umax = 320, udiv = 320>, <umin = 384, umax = 384, udiv = 384>, <umin = 448, umax = 448, udiv = 448>, <umin = 512, umax = 512, udiv = 512>, <umin = 576, umax = 576, udiv = 576>, <umin = 640, umax = 640, udiv = 640>, <umin = 704, umax = 704, udiv = 704>, <umin = 768, umax = 768, udiv = 768>, <umin = 832, umax = 832, udiv = 832>, <umin = 896, umax = 896, udiv = 896>, <umin = 960, umax = 960, udiv = 960>, <umin = 1024, umax = 1024, udiv = 1024>, <umin = 1088, umax = 1088, udiv = 1088>, <umin = 1152, umax = 1152, udiv = 1152>, <umin = 1216, umax = 1216, udiv = 1216>, <umin = 1280, umax = 1280, udiv = 1280>, <umin = 1344, umax = 1344, udiv = 1344>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1472, umax = 1472, udiv = 1472>]
          : index, index, index, index, index, index
        %32 = hal.interface.binding.subspan layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4672) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi32>>
        %33 = hal.interface.binding.subspan layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%31#0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>>
        %34 = hal.interface.binding.subspan layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4608) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %35 = hal.interface.binding.subspan layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4096) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %36 = hal.interface.binding.subspan layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4352) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %37 = hal.interface.binding.subspan layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1536x8x64xi8>>
        %38 = hal.interface.binding.subspan layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>>
        %39 = hal.interface.binding.subspan layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%31#1) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x80x16xi8>>
        %40 = hal.interface.binding.subspan layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%c8768) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %41 = hal.interface.binding.subspan layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%c8832) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xi8>>
        %42 = iree_tensor_ext.dispatch.workload.ordinal %31#2, 0 : index
        %43 = iree_tensor_ext.dispatch.workload.ordinal %31#3, 1 : index
        %44 = iree_tensor_ext.dispatch.workload.ordinal %31#4, 2 : index
        %45 = iree_tensor_ext.dispatch.tensor.load %32, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi32>> -> tensor<1024xi32>
        %46 = iree_tensor_ext.dispatch.tensor.load %33, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>> -> tensor<1024xf32>
        %47 = iree_tensor_ext.dispatch.tensor.load %34, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %48 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %49 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %50 = iree_tensor_ext.dispatch.tensor.load %38, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>> -> tensor<i64>
        %51 = util.assume.int %42<umin = 0, umax = 64> : index
        %52 = util.assume.int %43<umin = 0, umax = 64> : index
        %53 = util.assume.int %44<umin = 0, umax = 64> : index
        %54 = tensor.empty() : tensor<1024xf32>
        %55 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%45, %46, %47 : tensor<1024xi32>, tensor<1024xf32>, tensor<f32>) outs(%54 : tensor<1024xf32>) {
        ^bb0(%in: i32, %in_15: f32, %in_16: f32, %out: f32):
          %93 = arith.sitofp %in : i32 to f32
          %94 = arith.mulf %93, %in_15 : f32
          %95 = arith.mulf %in_16, %cst_7 : f32
          %96 = arith.mulf %94, %95 : f32
          linalg.yield %96 : f32
        } -> tensor<1024xf32>
        %expanded = tensor.expand_shape %55 [[0, 1, 2, 3, 4, 5]] output_shape [1, 16, 1, 32, 2, 1] : tensor<1024xf32> into tensor<1x16x1x32x2x1xf32>
        %56 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%54 : tensor<1024xf32>) {
        ^bb0(%out: f32):
          %93 = linalg.index 0 : index
          %94 = arith.remsi %93, %c2 : index
          %95 = arith.divsi %93, %c2 : index
          %96 = arith.remsi %95, %c32 : index
          %97 = arith.divsi %95, %c32 : index
          %98 = arith.remsi %97, %c16 : index
          %99 = arith.subi %c1, %94 : index
          %extracted = tensor.extract %expanded[%c0, %98, %c0, %96, %99, %c0] : tensor<1x16x1x32x2x1xf32>
          %100 = arith.negf %extracted : f32
          %101 = arith.cmpi eq, %99, %c1 : index
          %102 = arith.select %101, %100, %extracted : f32
          linalg.yield %102 : f32
        } -> tensor<1024xf32>
        %expanded_8 = tensor.expand_shape %56 [[0, 1]] output_shape [16, 64] : tensor<1024xf32> into tensor<16x64xf32>
        %expanded_9 = tensor.expand_shape %55 [[0, 1]] output_shape [16, 64] : tensor<1024xf32> into tensor<16x64xf32>
        %57 = tensor.empty() : tensor<16xf32>
        %58 = linalg.fill ins(%cst_3 : f32) outs(%57 : tensor<16xf32>) -> tensor<16xf32>
        %59 = tensor.empty() : tensor<16x64xf32>
        %60 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%expanded_9, %48, %expanded_8, %49 : tensor<16x64xf32>, tensor<64xf32>, tensor<16x64xf32>, tensor<64xf32>) outs(%59 : tensor<16x64xf32>) {
        ^bb0(%in: f32, %in_15: f32, %in_16: f32, %in_17: f32, %out: f32):
          %93 = arith.mulf %in_16, %in_17 : f32
          %94 = arith.mulf %in, %in_15 : f32
          %95 = arith.addf %94, %93 : f32
          linalg.yield %95 : f32
        } -> tensor<16x64xf32>
        %61 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%60 : tensor<16x64xf32>) outs(%58 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %93 = math.absf %in : f32
          %94 = arith.maximumf %93, %out : f32
          linalg.yield %94 : f32
        } -> tensor<16xf32>
        %62 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%61 : tensor<16xf32>) outs(%57 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %93 = arith.mulf %in, %cst_7 : f32
          linalg.yield %93 : f32
        } -> tensor<16xf32>
        %63 = tensor.empty() : tensor<16x64xi32>
        %64 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%60, %62 : tensor<16x64xf32>, tensor<16xf32>) outs(%63 : tensor<16x64xi32>) {
        ^bb0(%in: f32, %in_15: f32, %out: i32):
          %93 = arith.divf %cst, %in_15 : f32
          %94 = arith.mulf %in, %93 : f32
          %95 = arith.cmpf une, %94, %94 : f32
          %96 = arith.select %95, %cst_0, %94 : f32
          %97 = arith.cmpf oeq, %96, %cst_1 : f32
          %98 = arith.select %97, %cst_2, %96 : f32
          %99 = arith.cmpf oeq, %98, %cst_3 : f32
          %100 = arith.select %99, %cst_4, %98 : f32
          %101 = math.roundeven %100 : f32
          %102 = arith.cmpf ult, %101, %cst_5 : f32
          %103 = arith.select %102, %cst_5, %101 : f32
          %104 = arith.cmpf ugt, %103, %cst_6 : f32
          %105 = arith.select %104, %cst_6, %103 : f32
          %106 = arith.fptosi %105 : f32 to i8
          %107 = arith.extsi %106 : i8 to i32
          linalg.yield %107 : i32
        } -> tensor<16x64xi32>
        %expanded_10 = tensor.expand_shape %62 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %expanded_11 = tensor.expand_shape %64 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xi32> into tensor<8x2x64xi32>
        %65 = tensor.empty(%51) : tensor<8x2x?xf32>
        %66 = tensor.empty(%51) : tensor<8x2x?xi64>
        %67 = tensor.empty(%51) : tensor<8x64x?xi32>
        %68 = iree_tensor_ext.dispatch.tensor.load %37, offsets = [%31#5, 0, 0], sizes = [%51, 8, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1536x8x64xi8>> -> tensor<?x8x64xi8>
        %69 = linalg.fill ins(%c0_i64 : i64) outs(%66 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %70 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%68 : tensor<?x8x64xi8>) outs(%67 : tensor<8x64x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %93 = arith.extsi %in : i8 to i32
          linalg.yield %93 : i32
        } -> tensor<8x64x?xi32>
        %71 = linalg.batch_matmul ins(%expanded_11, %70 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%69 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %72 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%71, %expanded_10 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%65 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_15: f32, %out: f32):
          %93 = arith.trunci %in : i64 to i32
          %94 = arith.sitofp %93 : i32 to f32
          %95 = arith.mulf %94, %in_15 : f32
          %96 = arith.mulf %95, %28 : f32
          linalg.yield %96 : f32
        } -> tensor<8x2x?xf32>
        %collapsed = tensor.collapse_shape %72 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %73 = tensor.empty(%52) : tensor<16x?xi8>
        %74 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%50, %collapsed : tensor<i64>, tensor<16x?xf32>) outs(%58 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_15: f32, %out: f32):
          %93 = linalg.index 1 : index
          %94 = arith.index_cast %93 : index to i64
          %95 = arith.cmpi sle, %94, %in : i64
          %96 = arith.select %95, %in_15, %cst_3 : f32
          %97 = arith.maximumf %96, %out : f32
          linalg.yield %97 : f32
        } -> tensor<16xf32>
        %75 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%50, %collapsed, %74 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%73 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_15: f32, %in_16: f32, %out: i8):
          %93 = linalg.index 1 : index
          %94 = arith.subf %in_15, %in_16 : f32
          %95 = math.exp %94 : f32
          %96 = arith.index_cast %93 : index to i64
          %97 = arith.cmpi sle, %96, %in : i64
          %98 = arith.select %97, %95, %cst_0 : f32
          %99 = arith.mulf %98, %cst_6 : f32
          %100 = arith.cmpf une, %99, %99 : f32
          %101 = arith.select %100, %cst_0, %99 : f32
          %102 = arith.cmpf oeq, %101, %cst_1 : f32
          %103 = arith.select %102, %cst_2, %101 : f32
          %104 = arith.cmpf oeq, %103, %cst_3 : f32
          %105 = arith.select %104, %cst_4, %103 : f32
          %106 = math.roundeven %105 : f32
          %107 = arith.cmpf ult, %106, %cst_5 : f32
          %108 = arith.select %107, %cst_5, %106 : f32
          %109 = arith.cmpf ugt, %108, %cst_6 : f32
          %110 = arith.select %109, %cst_6, %108 : f32
          %111 = arith.fptosi %110 : f32 to i8
          linalg.yield %111 : i8
        } -> tensor<16x?xi8>
        %expanded_12 = tensor.expand_shape %75 [[0, 1], [2]] output_shape [8, 2, %51] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %76 = linalg.fill ins(%cst_0 : f32) outs(%57 : tensor<16xf32>) -> tensor<16xf32>
        %77 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%75 : tensor<16x?xi8>) outs(%76 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %93 = arith.sitofp %in : i8 to f32
          %94 = arith.addf %93, %out : f32
          linalg.yield %94 : f32
        } -> tensor<16xf32>
        %expanded_13 = tensor.expand_shape %77 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %78 = tensor.empty() : tensor<8x2x4x16xf32>
        %79 = tensor.empty() : tensor<8x2x4x16xi32>
        %80 = tensor.empty(%53) : tensor<8x4x?x16xi32>
        %81 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 0, 0, 0], sizes = [8, 4, %53, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x80x16xi8>> -> tensor<8x4x?x16xi8>
        %82 = tensor.empty(%52) : tensor<8x2x?xi32>
        %83 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%81 : tensor<8x4x?x16xi8>) outs(%80 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %93 = arith.extsi %in : i8 to i32
          linalg.yield %93 : i32
        } -> tensor<8x4x?x16xi32>
        %84 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_12 : tensor<8x2x?xi8>) outs(%82 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %93 = arith.extsi %in : i8 to i32
          linalg.yield %93 : i32
        } -> tensor<8x2x?xi32>
        %85 = linalg.fill ins(%c0_i32 : i32) outs(%79 : tensor<8x2x4x16xi32>) -> tensor<8x2x4x16xi32>
        %86 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%84, %83 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%85 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_15: i32, %out: i32):
          %93 = arith.muli %in, %in_15 : i32
          %94 = arith.addi %93, %out : i32
          linalg.yield %94 : i32
        } -> tensor<8x2x4x16xi32>
        %87 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%86, %expanded_13 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%78 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_15: f32, %out: f32):
          %93 = arith.divf %cst, %in_15 : f32
          %94 = arith.mulf %93, %cst_6 : f32
          %95 = arith.sitofp %in : i32 to f32
          %96 = arith.mulf %95, %94 : f32
          %97 = arith.mulf %96, %29 : f32
          linalg.yield %97 : f32
        } -> tensor<8x2x4x16xf32>
        %collapsed_14 = tensor.collapse_shape %87 [[0, 1, 2, 3]] : tensor<8x2x4x16xf32> into tensor<1024xf32>
        %88 = tensor.empty() : tensor<f32>
        %89 = linalg.fill ins(%cst_3 : f32) outs(%88 : tensor<f32>) -> tensor<f32>
        %90 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%collapsed_14 : tensor<1024xf32>) outs(%89 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %93 = math.absf %in : f32
          %94 = arith.maximumf %93, %out : f32
          linalg.yield %94 : f32
        } -> tensor<f32>
        %91 = tensor.empty() : tensor<1024xi8>
        %92 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed_14, %90 : tensor<1024xf32>, tensor<f32>) outs(%91 : tensor<1024xi8>) {
        ^bb0(%in: f32, %in_15: f32, %out: i8):
          %93 = arith.mulf %in_15, %cst_7 : f32
          %94 = arith.divf %cst, %93 : f32
          %95 = arith.mulf %in, %94 : f32
          %96 = arith.cmpf une, %95, %95 : f32
          %97 = arith.select %96, %cst_0, %95 : f32
          %98 = arith.cmpf oeq, %97, %cst_1 : f32
          %99 = arith.select %98, %cst_2, %97 : f32
          %100 = arith.cmpf oeq, %99, %cst_3 : f32
          %101 = arith.select %100, %cst_4, %99 : f32
          %102 = math.roundeven %101 : f32
          %103 = arith.cmpf ult, %102, %cst_5 : f32
          %104 = arith.select %103, %cst_5, %102 : f32
          %105 = arith.cmpf ugt, %104, %cst_6 : f32
          %106 = arith.select %105, %cst_6, %104 : f32
          %107 = arith.fptosi %106 : f32 to i8
          linalg.yield %107 : i8
        } -> tensor<1024xi8>
        iree_tensor_ext.dispatch.tensor.store %90, %40, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        iree_tensor_ext.dispatch.tensor.store %92, %41, offsets = [0], sizes = [1024], strides = [1] : tensor<1024xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xi8>>
        return
      }
    }
  }
}
