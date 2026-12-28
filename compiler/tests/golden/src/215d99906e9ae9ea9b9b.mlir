hal.executable public @prefill$async_dispatch_104 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 64 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_104_matmul_like_8x2x4x16xD_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2, %arg3)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_104_matmul_like_8x2x4x16xD_i32() {
        %c32_i64 = arith.constant 32 : i64
        %c0_i64 = arith.constant 0 : i64
        %cst = arith.constant 0.00787401571 : f32
        %cst_0 = arith.constant 1.000000e+00 : f32
        %cst_1 = arith.constant 0.000000e+00 : f32
        %cst_2 = arith.constant 0x7F800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0xFF800000 : f32
        %cst_5 = arith.constant -3.40282347E+38 : f32
        %cst_6 = arith.constant -1.270000e+02 : f32
        %cst_7 = arith.constant 1.270000e+02 : f32
        %c16 = arith.constant 16 : index
        %c32 = arith.constant 32 : index
        %c2 = arith.constant 2 : index
        %c1 = arith.constant 1 : index
        %c0 = arith.constant 0 : index
        %c782592 = arith.constant 782592 : index
        %c766208 = arith.constant 766208 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
        %7 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
        %8 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(8) : i32
        %9 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(9) : i32
        %10 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(10) : i32
        %11 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(11) : i32
        %12 = arith.index_castui %0 : i32 to index
        %13 = arith.index_castui %0 : i32 to index
        %14 = arith.index_castui %1 : i32 to index
        %15 = arith.index_castui %2 : i32 to index
        %16 = arith.extui %3 : i32 to i64
        %17 = arith.extui %4 : i32 to i64
        %18 = arith.shli %17, %c32_i64 : i64
        %19 = arith.ori %16, %18 : i64
        %20 = arith.index_castui %19 : i64 to index
        %21 = arith.extui %5 : i32 to i64
        %22 = arith.extui %6 : i32 to i64
        %23 = arith.shli %22, %c32_i64 : i64
        %24 = arith.ori %21, %23 : i64
        %25 = arith.index_castui %24 : i64 to index
        %26 = arith.extui %7 : i32 to i64
        %27 = arith.extui %8 : i32 to i64
        %28 = arith.shli %27, %c32_i64 : i64
        %29 = arith.ori %26, %28 : i64
        %30 = arith.index_castui %29 : i64 to index
        %31 = arith.bitcast %9 : i32 to f32
        %32 = arith.bitcast %10 : i32 to f32
        %33 = arith.index_castui %11 : i32 to index
        %34:8 = util.assume.int 
            %12[<umin = 131072, umax = 131072, udiv = 131072>, <umin = 123456, umax = 123456, udiv = 123456>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 123456, umax = 123456, udiv = 123456>], 
            %13[<umin = 131072, umax = 131072, udiv = 131072>, <umin = 123456, umax = 123456, udiv = 123456>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 123456, umax = 123456, udiv = 123456>], 
            %14[<umin = 65536, umax = 65536, udiv = 65536>, <umin = 106496, umax = 106496, udiv = 106496>, <umin = 65536, umax = 65536, udiv = 65536>, <umin = 106496, umax = 106496, udiv = 106496>], 
            %15[<umin = 196608, umax = 196608, udiv = 196608>, <umin = 188992, umax = 188992, udiv = 188992>, <umin = 196608, umax = 196608, udiv = 196608>, <umin = 188992, umax = 188992, udiv = 188992>], 
            %20<umin = 0, umax = 9007199254740991>, 
            %25<umin = 0, umax = 9007199254740991>, 
            %30<umin = 0, umax = 9007199254740991>, 
            %33[<umin = 0, umax = 0>, <umin = 64, umax = 64, udiv = 64>, <umin = 0, umax = 0>, <umin = 64, umax = 64, udiv = 64>]
          : index, index, index, index, index, index, index, index
        %35 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%34#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>>
        %36 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>>
        %37 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c782592) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>>
        %38 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c766208) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>>
        %39 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%34#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>>
        %40 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x8x64xi8>>
        %41 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%34#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x80x16xi8>>
        %42 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%34#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x4x16xf32>>
        %43 = iree_tensor_ext.dispatch.workload.ordinal %34#4, 0 : index
        %44 = iree_tensor_ext.dispatch.workload.ordinal %34#5, 1 : index
        %45 = iree_tensor_ext.dispatch.workload.ordinal %34#6, 2 : index
        %46 = iree_tensor_ext.dispatch.tensor.load %37, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>> -> tensor<64x64xf32>
        %47 = iree_tensor_ext.dispatch.tensor.load %38, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>> -> tensor<64x64xf32>
        %48 = util.assume.int %43<umin = 0, umax = 64> : index
        %49 = util.assume.int %44<umin = 0, umax = 64> : index
        %50 = util.assume.int %45<umin = 0, umax = 64> : index
        %51 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 0, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %52 = tensor.empty() : tensor<1024xf32>
        %53 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%52 : tensor<1024xf32>) {
        ^bb0(%out: f32):
          %362 = linalg.index 0 : index
          %363 = arith.remsi %362, %c2 : index
          %364 = arith.divsi %362, %c2 : index
          %365 = arith.remsi %364, %c32 : index
          %366 = arith.divsi %364, %c32 : index
          %367 = arith.remsi %366, %c16 : index
          %368 = arith.subi %c1, %363 : index
          %extracted = tensor.extract %51[%c0, %367, %c0, %365, %368, %c0] : tensor<1x16x1x32x2x1xf32>
          %369 = arith.negf %extracted : f32
          %370 = arith.cmpi eq, %368, %c1 : index
          %371 = arith.select %370, %369, %extracted : f32
          linalg.yield %371 : f32
        } -> tensor<1024xf32>
        %expanded = tensor.expand_shape %53 [[0, 1, 2]] output_shape [8, 2, 64] : tensor<1024xf32> into tensor<8x2x64xf32>
        %54 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 1, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %55 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%52 : tensor<1024xf32>) {
        ^bb0(%out: f32):
          %362 = linalg.index 0 : index
          %363 = arith.remsi %362, %c2 : index
          %364 = arith.divsi %362, %c2 : index
          %365 = arith.remsi %364, %c32 : index
          %366 = arith.divsi %364, %c32 : index
          %367 = arith.remsi %366, %c16 : index
          %368 = arith.subi %c1, %363 : index
          %extracted = tensor.extract %54[%c0, %367, %c0, %365, %368, %c0] : tensor<1x16x1x32x2x1xf32>
          %369 = arith.negf %extracted : f32
          %370 = arith.cmpi eq, %368, %c1 : index
          %371 = arith.select %370, %369, %extracted : f32
          linalg.yield %371 : f32
        } -> tensor<1024xf32>
        %expanded_8 = tensor.expand_shape %55 [[0, 1, 2]] output_shape [8, 2, 64] : tensor<1024xf32> into tensor<8x2x64xf32>
        %56 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 2, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %57 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%52 : tensor<1024xf32>) {
        ^bb0(%out: f32):
          %362 = linalg.index 0 : index
          %363 = arith.remsi %362, %c2 : index
          %364 = arith.divsi %362, %c2 : index
          %365 = arith.remsi %364, %c32 : index
          %366 = arith.divsi %364, %c32 : index
          %367 = arith.remsi %366, %c16 : index
          %368 = arith.subi %c1, %363 : index
          %extracted = tensor.extract %56[%c0, %367, %c0, %365, %368, %c0] : tensor<1x16x1x32x2x1xf32>
          %369 = arith.negf %extracted : f32
          %370 = arith.cmpi eq, %368, %c1 : index
          %371 = arith.select %370, %369, %extracted : f32
          linalg.yield %371 : f32
        } -> tensor<1024xf32>
        %expanded_9 = tensor.expand_shape %57 [[0, 1, 2]] output_shape [8, 2, 64] : tensor<1024xf32> into tensor<8x2x64xf32>
        %58 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 3, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %59 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%52 : tensor<1024xf32>) {
        ^bb0(%out: f32):
          %362 = linalg.index 0 : index
          %363 = arith.remsi %362, %c2 : index
          %364 = arith.divsi %362, %c2 : index
          %365 = arith.remsi %364, %c32 : index
          %366 = arith.divsi %364, %c32 : index
          %367 = arith.remsi %366, %c16 : index
          %368 = arith.subi %c1, %363 : index
          %extracted = tensor.extract %58[%c0, %367, %c0, %365, %368, %c0] : tensor<1x16x1x32x2x1xf32>
          %369 = arith.negf %extracted : f32
          %370 = arith.cmpi eq, %368, %c1 : index
          %371 = arith.select %370, %369, %extracted : f32
          linalg.yield %371 : f32
        } -> tensor<1024xf32>
        %expanded_10 = tensor.expand_shape %59 [[0, 1, 2]] output_shape [8, 2, 64] : tensor<1024xf32> into tensor<8x2x64xf32>
        %60 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 4, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %61 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%52 : tensor<1024xf32>) {
        ^bb0(%out: f32):
          %362 = linalg.index 0 : index
          %363 = arith.remsi %362, %c2 : index
          %364 = arith.divsi %362, %c2 : index
          %365 = arith.remsi %364, %c32 : index
          %366 = arith.divsi %364, %c32 : index
          %367 = arith.remsi %366, %c16 : index
          %368 = arith.subi %c1, %363 : index
          %extracted = tensor.extract %60[%c0, %367, %c0, %365, %368, %c0] : tensor<1x16x1x32x2x1xf32>
          %369 = arith.negf %extracted : f32
          %370 = arith.cmpi eq, %368, %c1 : index
          %371 = arith.select %370, %369, %extracted : f32
          linalg.yield %371 : f32
        } -> tensor<1024xf32>
        %expanded_11 = tensor.expand_shape %61 [[0, 1, 2]] output_shape [8, 2, 64] : tensor<1024xf32> into tensor<8x2x64xf32>
        %62 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 5, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %63 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%52 : tensor<1024xf32>) {
        ^bb0(%out: f32):
          %362 = linalg.index 0 : index
          %363 = arith.remsi %362, %c2 : index
          %364 = arith.divsi %362, %c2 : index
          %365 = arith.remsi %364, %c32 : index
          %366 = arith.divsi %364, %c32 : index
          %367 = arith.remsi %366, %c16 : index
          %368 = arith.subi %c1, %363 : index
          %extracted = tensor.extract %62[%c0, %367, %c0, %365, %368, %c0] : tensor<1x16x1x32x2x1xf32>
          %369 = arith.negf %extracted : f32
          %370 = arith.cmpi eq, %368, %c1 : index
          %371 = arith.select %370, %369, %extracted : f32
          linalg.yield %371 : f32
        } -> tensor<1024xf32>
        %expanded_12 = tensor.expand_shape %63 [[0, 1, 2]] output_shape [8, 2, 64] : tensor<1024xf32> into tensor<8x2x64xf32>
        %64 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 6, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %65 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%52 : tensor<1024xf32>) {
        ^bb0(%out: f32):
          %362 = linalg.index 0 : index
          %363 = arith.remsi %362, %c2 : index
          %364 = arith.divsi %362, %c2 : index
          %365 = arith.remsi %364, %c32 : index
          %366 = arith.divsi %364, %c32 : index
          %367 = arith.remsi %366, %c16 : index
          %368 = arith.subi %c1, %363 : index
          %extracted = tensor.extract %64[%c0, %367, %c0, %365, %368, %c0] : tensor<1x16x1x32x2x1xf32>
          %369 = arith.negf %extracted : f32
          %370 = arith.cmpi eq, %368, %c1 : index
          %371 = arith.select %370, %369, %extracted : f32
          linalg.yield %371 : f32
        } -> tensor<1024xf32>
        %expanded_13 = tensor.expand_shape %65 [[0, 1, 2]] output_shape [8, 2, 64] : tensor<1024xf32> into tensor<8x2x64xf32>
        %66 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 7, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %67 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%52 : tensor<1024xf32>) {
        ^bb0(%out: f32):
          %362 = linalg.index 0 : index
          %363 = arith.remsi %362, %c2 : index
          %364 = arith.divsi %362, %c2 : index
          %365 = arith.remsi %364, %c32 : index
          %366 = arith.divsi %364, %c32 : index
          %367 = arith.remsi %366, %c16 : index
          %368 = arith.subi %c1, %363 : index
          %extracted = tensor.extract %66[%c0, %367, %c0, %365, %368, %c0] : tensor<1x16x1x32x2x1xf32>
          %369 = arith.negf %extracted : f32
          %370 = arith.cmpi eq, %368, %c1 : index
          %371 = arith.select %370, %369, %extracted : f32
          linalg.yield %371 : f32
        } -> tensor<1024xf32>
        %expanded_14 = tensor.expand_shape %67 [[0, 1, 2]] output_shape [8, 2, 64] : tensor<1024xf32> into tensor<8x2x64xf32>
        %68 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 8, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %69 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%52 : tensor<1024xf32>) {
        ^bb0(%out: f32):
          %362 = linalg.index 0 : index
          %363 = arith.remsi %362, %c2 : index
          %364 = arith.divsi %362, %c2 : index
          %365 = arith.remsi %364, %c32 : index
          %366 = arith.divsi %364, %c32 : index
          %367 = arith.remsi %366, %c16 : index
          %368 = arith.subi %c1, %363 : index
          %extracted = tensor.extract %68[%c0, %367, %c0, %365, %368, %c0] : tensor<1x16x1x32x2x1xf32>
          %369 = arith.negf %extracted : f32
          %370 = arith.cmpi eq, %368, %c1 : index
          %371 = arith.select %370, %369, %extracted : f32
          linalg.yield %371 : f32
        } -> tensor<1024xf32>
        %expanded_15 = tensor.expand_shape %69 [[0, 1, 2]] output_shape [8, 2, 64] : tensor<1024xf32> into tensor<8x2x64xf32>
        %70 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 9, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %71 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%52 : tensor<1024xf32>) {
        ^bb0(%out: f32):
          %362 = linalg.index 0 : index
          %363 = arith.remsi %362, %c2 : index
          %364 = arith.divsi %362, %c2 : index
          %365 = arith.remsi %364, %c32 : index
          %366 = arith.divsi %364, %c32 : index
          %367 = arith.remsi %366, %c16 : index
          %368 = arith.subi %c1, %363 : index
          %extracted = tensor.extract %70[%c0, %367, %c0, %365, %368, %c0] : tensor<1x16x1x32x2x1xf32>
          %369 = arith.negf %extracted : f32
          %370 = arith.cmpi eq, %368, %c1 : index
          %371 = arith.select %370, %369, %extracted : f32
          linalg.yield %371 : f32
        } -> tensor<1024xf32>
        %expanded_16 = tensor.expand_shape %71 [[0, 1, 2]] output_shape [8, 2, 64] : tensor<1024xf32> into tensor<8x2x64xf32>
        %72 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 10, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %73 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%52 : tensor<1024xf32>) {
        ^bb0(%out: f32):
          %362 = linalg.index 0 : index
          %363 = arith.remsi %362, %c2 : index
          %364 = arith.divsi %362, %c2 : index
          %365 = arith.remsi %364, %c32 : index
          %366 = arith.divsi %364, %c32 : index
          %367 = arith.remsi %366, %c16 : index
          %368 = arith.subi %c1, %363 : index
          %extracted = tensor.extract %72[%c0, %367, %c0, %365, %368, %c0] : tensor<1x16x1x32x2x1xf32>
          %369 = arith.negf %extracted : f32
          %370 = arith.cmpi eq, %368, %c1 : index
          %371 = arith.select %370, %369, %extracted : f32
          linalg.yield %371 : f32
        } -> tensor<1024xf32>
        %expanded_17 = tensor.expand_shape %73 [[0, 1, 2]] output_shape [8, 2, 64] : tensor<1024xf32> into tensor<8x2x64xf32>
        %74 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 11, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %75 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%52 : tensor<1024xf32>) {
        ^bb0(%out: f32):
          %362 = linalg.index 0 : index
          %363 = arith.remsi %362, %c2 : index
          %364 = arith.divsi %362, %c2 : index
          %365 = arith.remsi %364, %c32 : index
          %366 = arith.divsi %364, %c32 : index
          %367 = arith.remsi %366, %c16 : index
          %368 = arith.subi %c1, %363 : index
          %extracted = tensor.extract %74[%c0, %367, %c0, %365, %368, %c0] : tensor<1x16x1x32x2x1xf32>
          %369 = arith.negf %extracted : f32
          %370 = arith.cmpi eq, %368, %c1 : index
          %371 = arith.select %370, %369, %extracted : f32
          linalg.yield %371 : f32
        } -> tensor<1024xf32>
        %expanded_18 = tensor.expand_shape %75 [[0, 1, 2]] output_shape [8, 2, 64] : tensor<1024xf32> into tensor<8x2x64xf32>
        %76 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 12, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %77 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%52 : tensor<1024xf32>) {
        ^bb0(%out: f32):
          %362 = linalg.index 0 : index
          %363 = arith.remsi %362, %c2 : index
          %364 = arith.divsi %362, %c2 : index
          %365 = arith.remsi %364, %c32 : index
          %366 = arith.divsi %364, %c32 : index
          %367 = arith.remsi %366, %c16 : index
          %368 = arith.subi %c1, %363 : index
          %extracted = tensor.extract %76[%c0, %367, %c0, %365, %368, %c0] : tensor<1x16x1x32x2x1xf32>
          %369 = arith.negf %extracted : f32
          %370 = arith.cmpi eq, %368, %c1 : index
          %371 = arith.select %370, %369, %extracted : f32
          linalg.yield %371 : f32
        } -> tensor<1024xf32>
        %expanded_19 = tensor.expand_shape %77 [[0, 1, 2]] output_shape [8, 2, 64] : tensor<1024xf32> into tensor<8x2x64xf32>
        %78 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 13, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %79 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%52 : tensor<1024xf32>) {
        ^bb0(%out: f32):
          %362 = linalg.index 0 : index
          %363 = arith.remsi %362, %c2 : index
          %364 = arith.divsi %362, %c2 : index
          %365 = arith.remsi %364, %c32 : index
          %366 = arith.divsi %364, %c32 : index
          %367 = arith.remsi %366, %c16 : index
          %368 = arith.subi %c1, %363 : index
          %extracted = tensor.extract %78[%c0, %367, %c0, %365, %368, %c0] : tensor<1x16x1x32x2x1xf32>
          %369 = arith.negf %extracted : f32
          %370 = arith.cmpi eq, %368, %c1 : index
          %371 = arith.select %370, %369, %extracted : f32
          linalg.yield %371 : f32
        } -> tensor<1024xf32>
        %expanded_20 = tensor.expand_shape %79 [[0, 1, 2]] output_shape [8, 2, 64] : tensor<1024xf32> into tensor<8x2x64xf32>
        %80 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 14, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %81 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%52 : tensor<1024xf32>) {
        ^bb0(%out: f32):
          %362 = linalg.index 0 : index
          %363 = arith.remsi %362, %c2 : index
          %364 = arith.divsi %362, %c2 : index
          %365 = arith.remsi %364, %c32 : index
          %366 = arith.divsi %364, %c32 : index
          %367 = arith.remsi %366, %c16 : index
          %368 = arith.subi %c1, %363 : index
          %extracted = tensor.extract %80[%c0, %367, %c0, %365, %368, %c0] : tensor<1x16x1x32x2x1xf32>
          %369 = arith.negf %extracted : f32
          %370 = arith.cmpi eq, %368, %c1 : index
          %371 = arith.select %370, %369, %extracted : f32
          linalg.yield %371 : f32
        } -> tensor<1024xf32>
        %expanded_21 = tensor.expand_shape %81 [[0, 1, 2]] output_shape [8, 2, 64] : tensor<1024xf32> into tensor<8x2x64xf32>
        %82 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 15, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 16, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x16x1x32x2x1xf32>> -> tensor<1x16x1x32x2x1xf32>
        %83 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%52 : tensor<1024xf32>) {
        ^bb0(%out: f32):
          %362 = linalg.index 0 : index
          %363 = arith.remsi %362, %c2 : index
          %364 = arith.divsi %362, %c2 : index
          %365 = arith.remsi %364, %c32 : index
          %366 = arith.divsi %364, %c32 : index
          %367 = arith.remsi %366, %c16 : index
          %368 = arith.subi %c1, %363 : index
          %extracted = tensor.extract %82[%c0, %367, %c0, %365, %368, %c0] : tensor<1x16x1x32x2x1xf32>
          %369 = arith.negf %extracted : f32
          %370 = arith.cmpi eq, %368, %c1 : index
          %371 = arith.select %370, %369, %extracted : f32
          linalg.yield %371 : f32
        } -> tensor<1024xf32>
        %expanded_22 = tensor.expand_shape %83 [[0, 1, 2]] output_shape [8, 2, 64] : tensor<1024xf32> into tensor<8x2x64xf32>
        %84 = tensor.empty() : tensor<64xf32>
        %85 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [0], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %86 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%85 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %46[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %87 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%85 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %47[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %88 = tensor.empty() : tensor<8x2x64xi32>
        %89 = tensor.empty() : tensor<8x2xf32>
        %90 = linalg.fill ins(%cst_4 : f32) outs(%89 : tensor<8x2xf32>) -> tensor<8x2xf32>
        %91 = tensor.empty() : tensor<8x2x64xf32>
        %92 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 0, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %93 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%92, %86, %expanded, %87 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%91 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_70: f32, %in_71: f32, %in_72: f32, %out: f32):
          %362 = arith.mulf %in_71, %in_72 : f32
          %363 = arith.mulf %in, %in_70 : f32
          %364 = arith.addf %363, %362 : f32
          linalg.yield %364 : f32
        } -> tensor<8x2x64xf32>
        %94 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%93 : tensor<8x2x64xf32>) outs(%90 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = math.absf %in : f32
          %363 = arith.maximumf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<8x2xf32>
        %95 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%94 : tensor<8x2xf32>) outs(%89 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = arith.mulf %in, %cst : f32
          linalg.yield %362 : f32
        } -> tensor<8x2xf32>
        %96 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%93, %95 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%88 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_70: f32, %out: i32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %in, %362 : f32
          %364 = arith.cmpf une, %363, %363 : f32
          %365 = arith.select %364, %cst_1, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_2 : f32
          %367 = arith.select %366, %cst_3, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_4 : f32
          %369 = arith.select %368, %cst_5, %367 : f32
          %370 = math.roundeven %369 : f32
          %371 = arith.cmpf ult, %370, %cst_6 : f32
          %372 = arith.select %371, %cst_6, %370 : f32
          %373 = arith.cmpf ugt, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.fptosi %374 : f32 to i8
          %376 = arith.extsi %375 : i8 to i32
          linalg.yield %376 : i32
        } -> tensor<8x2x64xi32>
        %97 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [1], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %98 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%97 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %46[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %99 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%97 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %47[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %100 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 1, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %101 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%100, %98, %expanded_8, %99 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%91 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_70: f32, %in_71: f32, %in_72: f32, %out: f32):
          %362 = arith.mulf %in_71, %in_72 : f32
          %363 = arith.mulf %in, %in_70 : f32
          %364 = arith.addf %363, %362 : f32
          linalg.yield %364 : f32
        } -> tensor<8x2x64xf32>
        %102 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%101 : tensor<8x2x64xf32>) outs(%90 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = math.absf %in : f32
          %363 = arith.maximumf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<8x2xf32>
        %103 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%102 : tensor<8x2xf32>) outs(%89 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = arith.mulf %in, %cst : f32
          linalg.yield %362 : f32
        } -> tensor<8x2xf32>
        %104 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%101, %103 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%88 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_70: f32, %out: i32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %in, %362 : f32
          %364 = arith.cmpf une, %363, %363 : f32
          %365 = arith.select %364, %cst_1, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_2 : f32
          %367 = arith.select %366, %cst_3, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_4 : f32
          %369 = arith.select %368, %cst_5, %367 : f32
          %370 = math.roundeven %369 : f32
          %371 = arith.cmpf ult, %370, %cst_6 : f32
          %372 = arith.select %371, %cst_6, %370 : f32
          %373 = arith.cmpf ugt, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.fptosi %374 : f32 to i8
          %376 = arith.extsi %375 : i8 to i32
          linalg.yield %376 : i32
        } -> tensor<8x2x64xi32>
        %105 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [2], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %106 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%105 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %46[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %107 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%105 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %47[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %108 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 2, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %109 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%108, %106, %expanded_9, %107 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%91 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_70: f32, %in_71: f32, %in_72: f32, %out: f32):
          %362 = arith.mulf %in_71, %in_72 : f32
          %363 = arith.mulf %in, %in_70 : f32
          %364 = arith.addf %363, %362 : f32
          linalg.yield %364 : f32
        } -> tensor<8x2x64xf32>
        %110 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%109 : tensor<8x2x64xf32>) outs(%90 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = math.absf %in : f32
          %363 = arith.maximumf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<8x2xf32>
        %111 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%110 : tensor<8x2xf32>) outs(%89 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = arith.mulf %in, %cst : f32
          linalg.yield %362 : f32
        } -> tensor<8x2xf32>
        %112 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%109, %111 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%88 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_70: f32, %out: i32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %in, %362 : f32
          %364 = arith.cmpf une, %363, %363 : f32
          %365 = arith.select %364, %cst_1, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_2 : f32
          %367 = arith.select %366, %cst_3, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_4 : f32
          %369 = arith.select %368, %cst_5, %367 : f32
          %370 = math.roundeven %369 : f32
          %371 = arith.cmpf ult, %370, %cst_6 : f32
          %372 = arith.select %371, %cst_6, %370 : f32
          %373 = arith.cmpf ugt, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.fptosi %374 : f32 to i8
          %376 = arith.extsi %375 : i8 to i32
          linalg.yield %376 : i32
        } -> tensor<8x2x64xi32>
        %113 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [3], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %114 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%113 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %46[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %115 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%113 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %47[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %116 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 3, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %117 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%116, %114, %expanded_10, %115 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%91 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_70: f32, %in_71: f32, %in_72: f32, %out: f32):
          %362 = arith.mulf %in_71, %in_72 : f32
          %363 = arith.mulf %in, %in_70 : f32
          %364 = arith.addf %363, %362 : f32
          linalg.yield %364 : f32
        } -> tensor<8x2x64xf32>
        %118 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%117 : tensor<8x2x64xf32>) outs(%90 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = math.absf %in : f32
          %363 = arith.maximumf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<8x2xf32>
        %119 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%118 : tensor<8x2xf32>) outs(%89 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = arith.mulf %in, %cst : f32
          linalg.yield %362 : f32
        } -> tensor<8x2xf32>
        %120 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%117, %119 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%88 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_70: f32, %out: i32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %in, %362 : f32
          %364 = arith.cmpf une, %363, %363 : f32
          %365 = arith.select %364, %cst_1, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_2 : f32
          %367 = arith.select %366, %cst_3, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_4 : f32
          %369 = arith.select %368, %cst_5, %367 : f32
          %370 = math.roundeven %369 : f32
          %371 = arith.cmpf ult, %370, %cst_6 : f32
          %372 = arith.select %371, %cst_6, %370 : f32
          %373 = arith.cmpf ugt, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.fptosi %374 : f32 to i8
          %376 = arith.extsi %375 : i8 to i32
          linalg.yield %376 : i32
        } -> tensor<8x2x64xi32>
        %121 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [4], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %122 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%121 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %46[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %123 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%121 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %47[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %124 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 4, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %125 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%124, %122, %expanded_11, %123 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%91 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_70: f32, %in_71: f32, %in_72: f32, %out: f32):
          %362 = arith.mulf %in_71, %in_72 : f32
          %363 = arith.mulf %in, %in_70 : f32
          %364 = arith.addf %363, %362 : f32
          linalg.yield %364 : f32
        } -> tensor<8x2x64xf32>
        %126 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%125 : tensor<8x2x64xf32>) outs(%90 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = math.absf %in : f32
          %363 = arith.maximumf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<8x2xf32>
        %127 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%126 : tensor<8x2xf32>) outs(%89 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = arith.mulf %in, %cst : f32
          linalg.yield %362 : f32
        } -> tensor<8x2xf32>
        %128 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%125, %127 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%88 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_70: f32, %out: i32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %in, %362 : f32
          %364 = arith.cmpf une, %363, %363 : f32
          %365 = arith.select %364, %cst_1, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_2 : f32
          %367 = arith.select %366, %cst_3, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_4 : f32
          %369 = arith.select %368, %cst_5, %367 : f32
          %370 = math.roundeven %369 : f32
          %371 = arith.cmpf ult, %370, %cst_6 : f32
          %372 = arith.select %371, %cst_6, %370 : f32
          %373 = arith.cmpf ugt, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.fptosi %374 : f32 to i8
          %376 = arith.extsi %375 : i8 to i32
          linalg.yield %376 : i32
        } -> tensor<8x2x64xi32>
        %129 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [5], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %130 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%129 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %46[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %131 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%129 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %47[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %132 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 5, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %133 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%132, %130, %expanded_12, %131 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%91 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_70: f32, %in_71: f32, %in_72: f32, %out: f32):
          %362 = arith.mulf %in_71, %in_72 : f32
          %363 = arith.mulf %in, %in_70 : f32
          %364 = arith.addf %363, %362 : f32
          linalg.yield %364 : f32
        } -> tensor<8x2x64xf32>
        %134 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%133 : tensor<8x2x64xf32>) outs(%90 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = math.absf %in : f32
          %363 = arith.maximumf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<8x2xf32>
        %135 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%134 : tensor<8x2xf32>) outs(%89 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = arith.mulf %in, %cst : f32
          linalg.yield %362 : f32
        } -> tensor<8x2xf32>
        %136 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%133, %135 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%88 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_70: f32, %out: i32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %in, %362 : f32
          %364 = arith.cmpf une, %363, %363 : f32
          %365 = arith.select %364, %cst_1, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_2 : f32
          %367 = arith.select %366, %cst_3, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_4 : f32
          %369 = arith.select %368, %cst_5, %367 : f32
          %370 = math.roundeven %369 : f32
          %371 = arith.cmpf ult, %370, %cst_6 : f32
          %372 = arith.select %371, %cst_6, %370 : f32
          %373 = arith.cmpf ugt, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.fptosi %374 : f32 to i8
          %376 = arith.extsi %375 : i8 to i32
          linalg.yield %376 : i32
        } -> tensor<8x2x64xi32>
        %137 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [6], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %138 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%137 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %46[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %139 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%137 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %47[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %140 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 6, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %141 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%140, %138, %expanded_13, %139 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%91 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_70: f32, %in_71: f32, %in_72: f32, %out: f32):
          %362 = arith.mulf %in_71, %in_72 : f32
          %363 = arith.mulf %in, %in_70 : f32
          %364 = arith.addf %363, %362 : f32
          linalg.yield %364 : f32
        } -> tensor<8x2x64xf32>
        %142 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%141 : tensor<8x2x64xf32>) outs(%90 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = math.absf %in : f32
          %363 = arith.maximumf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<8x2xf32>
        %143 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%142 : tensor<8x2xf32>) outs(%89 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = arith.mulf %in, %cst : f32
          linalg.yield %362 : f32
        } -> tensor<8x2xf32>
        %144 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%141, %143 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%88 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_70: f32, %out: i32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %in, %362 : f32
          %364 = arith.cmpf une, %363, %363 : f32
          %365 = arith.select %364, %cst_1, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_2 : f32
          %367 = arith.select %366, %cst_3, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_4 : f32
          %369 = arith.select %368, %cst_5, %367 : f32
          %370 = math.roundeven %369 : f32
          %371 = arith.cmpf ult, %370, %cst_6 : f32
          %372 = arith.select %371, %cst_6, %370 : f32
          %373 = arith.cmpf ugt, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.fptosi %374 : f32 to i8
          %376 = arith.extsi %375 : i8 to i32
          linalg.yield %376 : i32
        } -> tensor<8x2x64xi32>
        %145 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [7], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %146 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%145 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %46[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %147 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%145 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %47[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %148 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 7, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %149 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%148, %146, %expanded_14, %147 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%91 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_70: f32, %in_71: f32, %in_72: f32, %out: f32):
          %362 = arith.mulf %in_71, %in_72 : f32
          %363 = arith.mulf %in, %in_70 : f32
          %364 = arith.addf %363, %362 : f32
          linalg.yield %364 : f32
        } -> tensor<8x2x64xf32>
        %150 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%149 : tensor<8x2x64xf32>) outs(%90 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = math.absf %in : f32
          %363 = arith.maximumf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<8x2xf32>
        %151 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%150 : tensor<8x2xf32>) outs(%89 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = arith.mulf %in, %cst : f32
          linalg.yield %362 : f32
        } -> tensor<8x2xf32>
        %152 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%149, %151 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%88 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_70: f32, %out: i32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %in, %362 : f32
          %364 = arith.cmpf une, %363, %363 : f32
          %365 = arith.select %364, %cst_1, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_2 : f32
          %367 = arith.select %366, %cst_3, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_4 : f32
          %369 = arith.select %368, %cst_5, %367 : f32
          %370 = math.roundeven %369 : f32
          %371 = arith.cmpf ult, %370, %cst_6 : f32
          %372 = arith.select %371, %cst_6, %370 : f32
          %373 = arith.cmpf ugt, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.fptosi %374 : f32 to i8
          %376 = arith.extsi %375 : i8 to i32
          linalg.yield %376 : i32
        } -> tensor<8x2x64xi32>
        %153 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [8], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %154 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%153 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %46[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %155 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%153 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %47[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %156 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 8, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %157 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%156, %154, %expanded_15, %155 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%91 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_70: f32, %in_71: f32, %in_72: f32, %out: f32):
          %362 = arith.mulf %in_71, %in_72 : f32
          %363 = arith.mulf %in, %in_70 : f32
          %364 = arith.addf %363, %362 : f32
          linalg.yield %364 : f32
        } -> tensor<8x2x64xf32>
        %158 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%157 : tensor<8x2x64xf32>) outs(%90 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = math.absf %in : f32
          %363 = arith.maximumf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<8x2xf32>
        %159 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%158 : tensor<8x2xf32>) outs(%89 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = arith.mulf %in, %cst : f32
          linalg.yield %362 : f32
        } -> tensor<8x2xf32>
        %160 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%157, %159 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%88 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_70: f32, %out: i32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %in, %362 : f32
          %364 = arith.cmpf une, %363, %363 : f32
          %365 = arith.select %364, %cst_1, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_2 : f32
          %367 = arith.select %366, %cst_3, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_4 : f32
          %369 = arith.select %368, %cst_5, %367 : f32
          %370 = math.roundeven %369 : f32
          %371 = arith.cmpf ult, %370, %cst_6 : f32
          %372 = arith.select %371, %cst_6, %370 : f32
          %373 = arith.cmpf ugt, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.fptosi %374 : f32 to i8
          %376 = arith.extsi %375 : i8 to i32
          linalg.yield %376 : i32
        } -> tensor<8x2x64xi32>
        %161 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [9], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %162 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%161 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %46[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %163 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%161 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %47[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %164 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 9, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %165 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%164, %162, %expanded_16, %163 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%91 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_70: f32, %in_71: f32, %in_72: f32, %out: f32):
          %362 = arith.mulf %in_71, %in_72 : f32
          %363 = arith.mulf %in, %in_70 : f32
          %364 = arith.addf %363, %362 : f32
          linalg.yield %364 : f32
        } -> tensor<8x2x64xf32>
        %166 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%165 : tensor<8x2x64xf32>) outs(%90 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = math.absf %in : f32
          %363 = arith.maximumf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<8x2xf32>
        %167 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%166 : tensor<8x2xf32>) outs(%89 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = arith.mulf %in, %cst : f32
          linalg.yield %362 : f32
        } -> tensor<8x2xf32>
        %168 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%165, %167 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%88 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_70: f32, %out: i32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %in, %362 : f32
          %364 = arith.cmpf une, %363, %363 : f32
          %365 = arith.select %364, %cst_1, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_2 : f32
          %367 = arith.select %366, %cst_3, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_4 : f32
          %369 = arith.select %368, %cst_5, %367 : f32
          %370 = math.roundeven %369 : f32
          %371 = arith.cmpf ult, %370, %cst_6 : f32
          %372 = arith.select %371, %cst_6, %370 : f32
          %373 = arith.cmpf ugt, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.fptosi %374 : f32 to i8
          %376 = arith.extsi %375 : i8 to i32
          linalg.yield %376 : i32
        } -> tensor<8x2x64xi32>
        %169 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [10], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %170 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%169 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %46[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %171 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%169 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %47[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %172 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 10, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %173 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%172, %170, %expanded_17, %171 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%91 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_70: f32, %in_71: f32, %in_72: f32, %out: f32):
          %362 = arith.mulf %in_71, %in_72 : f32
          %363 = arith.mulf %in, %in_70 : f32
          %364 = arith.addf %363, %362 : f32
          linalg.yield %364 : f32
        } -> tensor<8x2x64xf32>
        %174 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%173 : tensor<8x2x64xf32>) outs(%90 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = math.absf %in : f32
          %363 = arith.maximumf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<8x2xf32>
        %175 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%174 : tensor<8x2xf32>) outs(%89 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = arith.mulf %in, %cst : f32
          linalg.yield %362 : f32
        } -> tensor<8x2xf32>
        %176 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%173, %175 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%88 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_70: f32, %out: i32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %in, %362 : f32
          %364 = arith.cmpf une, %363, %363 : f32
          %365 = arith.select %364, %cst_1, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_2 : f32
          %367 = arith.select %366, %cst_3, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_4 : f32
          %369 = arith.select %368, %cst_5, %367 : f32
          %370 = math.roundeven %369 : f32
          %371 = arith.cmpf ult, %370, %cst_6 : f32
          %372 = arith.select %371, %cst_6, %370 : f32
          %373 = arith.cmpf ugt, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.fptosi %374 : f32 to i8
          %376 = arith.extsi %375 : i8 to i32
          linalg.yield %376 : i32
        } -> tensor<8x2x64xi32>
        %177 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [11], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %178 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%177 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %46[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %179 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%177 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %47[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %180 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 11, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %181 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%180, %178, %expanded_18, %179 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%91 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_70: f32, %in_71: f32, %in_72: f32, %out: f32):
          %362 = arith.mulf %in_71, %in_72 : f32
          %363 = arith.mulf %in, %in_70 : f32
          %364 = arith.addf %363, %362 : f32
          linalg.yield %364 : f32
        } -> tensor<8x2x64xf32>
        %182 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%181 : tensor<8x2x64xf32>) outs(%90 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = math.absf %in : f32
          %363 = arith.maximumf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<8x2xf32>
        %183 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%182 : tensor<8x2xf32>) outs(%89 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = arith.mulf %in, %cst : f32
          linalg.yield %362 : f32
        } -> tensor<8x2xf32>
        %184 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%181, %183 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%88 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_70: f32, %out: i32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %in, %362 : f32
          %364 = arith.cmpf une, %363, %363 : f32
          %365 = arith.select %364, %cst_1, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_2 : f32
          %367 = arith.select %366, %cst_3, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_4 : f32
          %369 = arith.select %368, %cst_5, %367 : f32
          %370 = math.roundeven %369 : f32
          %371 = arith.cmpf ult, %370, %cst_6 : f32
          %372 = arith.select %371, %cst_6, %370 : f32
          %373 = arith.cmpf ugt, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.fptosi %374 : f32 to i8
          %376 = arith.extsi %375 : i8 to i32
          linalg.yield %376 : i32
        } -> tensor<8x2x64xi32>
        %185 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [12], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %186 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%185 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %46[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %187 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%185 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %47[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %188 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 12, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %189 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%188, %186, %expanded_19, %187 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%91 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_70: f32, %in_71: f32, %in_72: f32, %out: f32):
          %362 = arith.mulf %in_71, %in_72 : f32
          %363 = arith.mulf %in, %in_70 : f32
          %364 = arith.addf %363, %362 : f32
          linalg.yield %364 : f32
        } -> tensor<8x2x64xf32>
        %190 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%189 : tensor<8x2x64xf32>) outs(%90 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = math.absf %in : f32
          %363 = arith.maximumf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<8x2xf32>
        %191 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%190 : tensor<8x2xf32>) outs(%89 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = arith.mulf %in, %cst : f32
          linalg.yield %362 : f32
        } -> tensor<8x2xf32>
        %192 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%189, %191 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%88 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_70: f32, %out: i32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %in, %362 : f32
          %364 = arith.cmpf une, %363, %363 : f32
          %365 = arith.select %364, %cst_1, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_2 : f32
          %367 = arith.select %366, %cst_3, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_4 : f32
          %369 = arith.select %368, %cst_5, %367 : f32
          %370 = math.roundeven %369 : f32
          %371 = arith.cmpf ult, %370, %cst_6 : f32
          %372 = arith.select %371, %cst_6, %370 : f32
          %373 = arith.cmpf ugt, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.fptosi %374 : f32 to i8
          %376 = arith.extsi %375 : i8 to i32
          linalg.yield %376 : i32
        } -> tensor<8x2x64xi32>
        %193 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [13], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %194 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%193 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %46[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %195 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%193 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %47[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %196 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 13, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %197 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%196, %194, %expanded_20, %195 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%91 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_70: f32, %in_71: f32, %in_72: f32, %out: f32):
          %362 = arith.mulf %in_71, %in_72 : f32
          %363 = arith.mulf %in, %in_70 : f32
          %364 = arith.addf %363, %362 : f32
          linalg.yield %364 : f32
        } -> tensor<8x2x64xf32>
        %198 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%197 : tensor<8x2x64xf32>) outs(%90 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = math.absf %in : f32
          %363 = arith.maximumf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<8x2xf32>
        %199 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%198 : tensor<8x2xf32>) outs(%89 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = arith.mulf %in, %cst : f32
          linalg.yield %362 : f32
        } -> tensor<8x2xf32>
        %200 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%197, %199 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%88 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_70: f32, %out: i32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %in, %362 : f32
          %364 = arith.cmpf une, %363, %363 : f32
          %365 = arith.select %364, %cst_1, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_2 : f32
          %367 = arith.select %366, %cst_3, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_4 : f32
          %369 = arith.select %368, %cst_5, %367 : f32
          %370 = math.roundeven %369 : f32
          %371 = arith.cmpf ult, %370, %cst_6 : f32
          %372 = arith.select %371, %cst_6, %370 : f32
          %373 = arith.cmpf ugt, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.fptosi %374 : f32 to i8
          %376 = arith.extsi %375 : i8 to i32
          linalg.yield %376 : i32
        } -> tensor<8x2x64xi32>
        %201 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [14], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %202 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%201 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %46[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %203 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%201 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %47[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %204 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 14, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %205 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%204, %202, %expanded_21, %203 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%91 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_70: f32, %in_71: f32, %in_72: f32, %out: f32):
          %362 = arith.mulf %in_71, %in_72 : f32
          %363 = arith.mulf %in, %in_70 : f32
          %364 = arith.addf %363, %362 : f32
          linalg.yield %364 : f32
        } -> tensor<8x2x64xf32>
        %206 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%205 : tensor<8x2x64xf32>) outs(%90 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = math.absf %in : f32
          %363 = arith.maximumf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<8x2xf32>
        %207 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%206 : tensor<8x2xf32>) outs(%89 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = arith.mulf %in, %cst : f32
          linalg.yield %362 : f32
        } -> tensor<8x2xf32>
        %208 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%205, %207 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%88 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_70: f32, %out: i32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %in, %362 : f32
          %364 = arith.cmpf une, %363, %363 : f32
          %365 = arith.select %364, %cst_1, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_2 : f32
          %367 = arith.select %366, %cst_3, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_4 : f32
          %369 = arith.select %368, %cst_5, %367 : f32
          %370 = math.roundeven %369 : f32
          %371 = arith.cmpf ult, %370, %cst_6 : f32
          %372 = arith.select %371, %cst_6, %370 : f32
          %373 = arith.cmpf ugt, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.fptosi %374 : f32 to i8
          %376 = arith.extsi %375 : i8 to i32
          linalg.yield %376 : i32
        } -> tensor<8x2x64xi32>
        %209 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [15], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %210 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%209 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %46[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %211 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%209 : tensor<i64>) outs(%84 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %362 = arith.index_cast %in : i64 to index
          %363 = linalg.index 0 : index
          %extracted = tensor.extract %47[%362, %363] : tensor<64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %212 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 15, 0, 0, 0], sizes = [1, 1, 8, 2, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x2x64xf32>> -> tensor<8x2x64xf32>
        %213 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%212, %210, %expanded_22, %211 : tensor<8x2x64xf32>, tensor<64xf32>, tensor<8x2x64xf32>, tensor<64xf32>) outs(%91 : tensor<8x2x64xf32>) {
        ^bb0(%in: f32, %in_70: f32, %in_71: f32, %in_72: f32, %out: f32):
          %362 = arith.mulf %in_71, %in_72 : f32
          %363 = arith.mulf %in, %in_70 : f32
          %364 = arith.addf %363, %362 : f32
          linalg.yield %364 : f32
        } -> tensor<8x2x64xf32>
        %214 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%213 : tensor<8x2x64xf32>) outs(%90 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = math.absf %in : f32
          %363 = arith.maximumf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<8x2xf32>
        %215 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%214 : tensor<8x2xf32>) outs(%89 : tensor<8x2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %362 = arith.mulf %in, %cst : f32
          linalg.yield %362 : f32
        } -> tensor<8x2xf32>
        %216 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%213, %215 : tensor<8x2x64xf32>, tensor<8x2xf32>) outs(%88 : tensor<8x2x64xi32>) {
        ^bb0(%in: f32, %in_70: f32, %out: i32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %in, %362 : f32
          %364 = arith.cmpf une, %363, %363 : f32
          %365 = arith.select %364, %cst_1, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_2 : f32
          %367 = arith.select %366, %cst_3, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_4 : f32
          %369 = arith.select %368, %cst_5, %367 : f32
          %370 = math.roundeven %369 : f32
          %371 = arith.cmpf ult, %370, %cst_6 : f32
          %372 = arith.select %371, %cst_6, %370 : f32
          %373 = arith.cmpf ugt, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.fptosi %374 : f32 to i8
          %376 = arith.extsi %375 : i8 to i32
          linalg.yield %376 : i32
        } -> tensor<8x2x64xi32>
        %217 = tensor.empty(%48) : tensor<8x2x?xf32>
        %218 = tensor.empty(%48) : tensor<8x2x?xi64>
        %219 = tensor.empty(%48) : tensor<8x64x?xi32>
        %220 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [%34#7, 0, 0], sizes = [%48, 8, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x8x64xi8>> -> tensor<?x8x64xi8>
        %221 = linalg.fill ins(%c0_i64 : i64) outs(%218 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %222 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%220 : tensor<?x8x64xi8>) outs(%219 : tensor<8x64x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %362 = arith.extsi %in : i8 to i32
          linalg.yield %362 : i32
        } -> tensor<8x64x?xi32>
        %223 = linalg.batch_matmul ins(%96, %222 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%221 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %224 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%223, %95 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%217 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = arith.trunci %in : i64 to i32
          %363 = arith.sitofp %362 : i32 to f32
          %364 = arith.mulf %363, %in_70 : f32
          %365 = arith.mulf %364, %31 : f32
          linalg.yield %365 : f32
        } -> tensor<8x2x?xf32>
        %collapsed = tensor.collapse_shape %224 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %225 = tensor.empty(%49) : tensor<16x?xi8>
        %226 = tensor.empty() : tensor<16xf32>
        %227 = linalg.fill ins(%cst_4 : f32) outs(%226 : tensor<16xf32>) -> tensor<16xf32>
        %228 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%85, %collapsed : tensor<i64>, tensor<16x?xf32>) outs(%227 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = linalg.index 1 : index
          %363 = arith.index_cast %362 : index to i64
          %364 = arith.cmpi sle, %363, %in : i64
          %365 = arith.select %364, %in_70, %cst_4 : f32
          %366 = arith.maximumf %365, %out : f32
          linalg.yield %366 : f32
        } -> tensor<16xf32>
        %229 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%85, %collapsed, %228 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%225 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_70: f32, %in_71: f32, %out: i8):
          %362 = linalg.index 1 : index
          %363 = arith.subf %in_70, %in_71 : f32
          %364 = math.exp %363 : f32
          %365 = arith.index_cast %362 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %364, %cst_1 : f32
          %368 = arith.mulf %367, %cst_7 : f32
          %369 = arith.cmpf une, %368, %368 : f32
          %370 = arith.select %369, %cst_1, %368 : f32
          %371 = arith.cmpf oeq, %370, %cst_2 : f32
          %372 = arith.select %371, %cst_3, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_4 : f32
          %374 = arith.select %373, %cst_5, %372 : f32
          %375 = math.roundeven %374 : f32
          %376 = arith.cmpf ult, %375, %cst_6 : f32
          %377 = arith.select %376, %cst_6, %375 : f32
          %378 = arith.cmpf ugt, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.fptosi %379 : f32 to i8
          linalg.yield %380 : i8
        } -> tensor<16x?xi8>
        %expanded_23 = tensor.expand_shape %229 [[0, 1], [2]] output_shape [8, 2, %48] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %230 = linalg.fill ins(%cst_1 : f32) outs(%226 : tensor<16xf32>) -> tensor<16xf32>
        %231 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%229 : tensor<16x?xi8>) outs(%230 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %362 = arith.sitofp %in : i8 to f32
          %363 = arith.addf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<16xf32>
        %expanded_24 = tensor.expand_shape %231 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %232 = tensor.empty() : tensor<8x2x4x16xf32>
        %233 = tensor.empty() : tensor<8x2x4x16xi32>
        %234 = tensor.empty(%50) : tensor<8x4x?x16xi32>
        %235 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [0, 0, 0, 0], sizes = [8, 4, %50, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x80x16xi8>> -> tensor<8x4x?x16xi8>
        %236 = tensor.empty(%49) : tensor<8x2x?xi32>
        %237 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%235 : tensor<8x4x?x16xi8>) outs(%234 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %362 = arith.extsi %in : i8 to i32
          linalg.yield %362 : i32
        } -> tensor<8x4x?x16xi32>
        %238 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_23 : tensor<8x2x?xi8>) outs(%236 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %362 = arith.extsi %in : i8 to i32
          linalg.yield %362 : i32
        } -> tensor<8x2x?xi32>
        %239 = linalg.fill ins(%c0_i32 : i32) outs(%233 : tensor<8x2x4x16xi32>) -> tensor<8x2x4x16xi32>
        %240 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%238, %237 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%239 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_70: i32, %out: i32):
          %362 = arith.muli %in, %in_70 : i32
          %363 = arith.addi %362, %out : i32
          linalg.yield %363 : i32
        } -> tensor<8x2x4x16xi32>
        %241 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%240, %expanded_24 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%232 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_70: f32, %out: f32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %362, %cst_7 : f32
          %364 = arith.sitofp %in : i32 to f32
          %365 = arith.mulf %364, %363 : f32
          %366 = arith.mulf %365, %32 : f32
          linalg.yield %366 : f32
        } -> tensor<8x2x4x16xf32>
        %242 = linalg.batch_matmul ins(%104, %222 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%221 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %243 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%242, %103 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%217 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = arith.trunci %in : i64 to i32
          %363 = arith.sitofp %362 : i32 to f32
          %364 = arith.mulf %363, %in_70 : f32
          %365 = arith.mulf %364, %31 : f32
          linalg.yield %365 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_25 = tensor.collapse_shape %243 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %244 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%97, %collapsed_25 : tensor<i64>, tensor<16x?xf32>) outs(%227 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = linalg.index 1 : index
          %363 = arith.index_cast %362 : index to i64
          %364 = arith.cmpi sle, %363, %in : i64
          %365 = arith.select %364, %in_70, %cst_4 : f32
          %366 = arith.maximumf %365, %out : f32
          linalg.yield %366 : f32
        } -> tensor<16xf32>
        %245 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%97, %collapsed_25, %244 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%225 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_70: f32, %in_71: f32, %out: i8):
          %362 = linalg.index 1 : index
          %363 = arith.subf %in_70, %in_71 : f32
          %364 = math.exp %363 : f32
          %365 = arith.index_cast %362 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %364, %cst_1 : f32
          %368 = arith.mulf %367, %cst_7 : f32
          %369 = arith.cmpf une, %368, %368 : f32
          %370 = arith.select %369, %cst_1, %368 : f32
          %371 = arith.cmpf oeq, %370, %cst_2 : f32
          %372 = arith.select %371, %cst_3, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_4 : f32
          %374 = arith.select %373, %cst_5, %372 : f32
          %375 = math.roundeven %374 : f32
          %376 = arith.cmpf ult, %375, %cst_6 : f32
          %377 = arith.select %376, %cst_6, %375 : f32
          %378 = arith.cmpf ugt, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.fptosi %379 : f32 to i8
          linalg.yield %380 : i8
        } -> tensor<16x?xi8>
        %expanded_26 = tensor.expand_shape %245 [[0, 1], [2]] output_shape [8, 2, %48] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %246 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%245 : tensor<16x?xi8>) outs(%230 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %362 = arith.sitofp %in : i8 to f32
          %363 = arith.addf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<16xf32>
        %expanded_27 = tensor.expand_shape %246 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %247 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_26 : tensor<8x2x?xi8>) outs(%236 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %362 = arith.extsi %in : i8 to i32
          linalg.yield %362 : i32
        } -> tensor<8x2x?xi32>
        %248 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%247, %237 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%239 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_70: i32, %out: i32):
          %362 = arith.muli %in, %in_70 : i32
          %363 = arith.addi %362, %out : i32
          linalg.yield %363 : i32
        } -> tensor<8x2x4x16xi32>
        %249 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%248, %expanded_27 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%232 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_70: f32, %out: f32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %362, %cst_7 : f32
          %364 = arith.sitofp %in : i32 to f32
          %365 = arith.mulf %364, %363 : f32
          %366 = arith.mulf %365, %32 : f32
          linalg.yield %366 : f32
        } -> tensor<8x2x4x16xf32>
        %250 = linalg.batch_matmul ins(%112, %222 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%221 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %251 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%250, %111 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%217 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = arith.trunci %in : i64 to i32
          %363 = arith.sitofp %362 : i32 to f32
          %364 = arith.mulf %363, %in_70 : f32
          %365 = arith.mulf %364, %31 : f32
          linalg.yield %365 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_28 = tensor.collapse_shape %251 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %252 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%105, %collapsed_28 : tensor<i64>, tensor<16x?xf32>) outs(%227 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = linalg.index 1 : index
          %363 = arith.index_cast %362 : index to i64
          %364 = arith.cmpi sle, %363, %in : i64
          %365 = arith.select %364, %in_70, %cst_4 : f32
          %366 = arith.maximumf %365, %out : f32
          linalg.yield %366 : f32
        } -> tensor<16xf32>
        %253 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%105, %collapsed_28, %252 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%225 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_70: f32, %in_71: f32, %out: i8):
          %362 = linalg.index 1 : index
          %363 = arith.subf %in_70, %in_71 : f32
          %364 = math.exp %363 : f32
          %365 = arith.index_cast %362 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %364, %cst_1 : f32
          %368 = arith.mulf %367, %cst_7 : f32
          %369 = arith.cmpf une, %368, %368 : f32
          %370 = arith.select %369, %cst_1, %368 : f32
          %371 = arith.cmpf oeq, %370, %cst_2 : f32
          %372 = arith.select %371, %cst_3, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_4 : f32
          %374 = arith.select %373, %cst_5, %372 : f32
          %375 = math.roundeven %374 : f32
          %376 = arith.cmpf ult, %375, %cst_6 : f32
          %377 = arith.select %376, %cst_6, %375 : f32
          %378 = arith.cmpf ugt, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.fptosi %379 : f32 to i8
          linalg.yield %380 : i8
        } -> tensor<16x?xi8>
        %expanded_29 = tensor.expand_shape %253 [[0, 1], [2]] output_shape [8, 2, %48] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %254 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%253 : tensor<16x?xi8>) outs(%230 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %362 = arith.sitofp %in : i8 to f32
          %363 = arith.addf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<16xf32>
        %expanded_30 = tensor.expand_shape %254 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %255 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_29 : tensor<8x2x?xi8>) outs(%236 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %362 = arith.extsi %in : i8 to i32
          linalg.yield %362 : i32
        } -> tensor<8x2x?xi32>
        %256 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%255, %237 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%239 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_70: i32, %out: i32):
          %362 = arith.muli %in, %in_70 : i32
          %363 = arith.addi %362, %out : i32
          linalg.yield %363 : i32
        } -> tensor<8x2x4x16xi32>
        %257 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%256, %expanded_30 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%232 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_70: f32, %out: f32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %362, %cst_7 : f32
          %364 = arith.sitofp %in : i32 to f32
          %365 = arith.mulf %364, %363 : f32
          %366 = arith.mulf %365, %32 : f32
          linalg.yield %366 : f32
        } -> tensor<8x2x4x16xf32>
        %258 = linalg.batch_matmul ins(%120, %222 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%221 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %259 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%258, %119 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%217 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = arith.trunci %in : i64 to i32
          %363 = arith.sitofp %362 : i32 to f32
          %364 = arith.mulf %363, %in_70 : f32
          %365 = arith.mulf %364, %31 : f32
          linalg.yield %365 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_31 = tensor.collapse_shape %259 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %260 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%113, %collapsed_31 : tensor<i64>, tensor<16x?xf32>) outs(%227 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = linalg.index 1 : index
          %363 = arith.index_cast %362 : index to i64
          %364 = arith.cmpi sle, %363, %in : i64
          %365 = arith.select %364, %in_70, %cst_4 : f32
          %366 = arith.maximumf %365, %out : f32
          linalg.yield %366 : f32
        } -> tensor<16xf32>
        %261 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%113, %collapsed_31, %260 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%225 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_70: f32, %in_71: f32, %out: i8):
          %362 = linalg.index 1 : index
          %363 = arith.subf %in_70, %in_71 : f32
          %364 = math.exp %363 : f32
          %365 = arith.index_cast %362 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %364, %cst_1 : f32
          %368 = arith.mulf %367, %cst_7 : f32
          %369 = arith.cmpf une, %368, %368 : f32
          %370 = arith.select %369, %cst_1, %368 : f32
          %371 = arith.cmpf oeq, %370, %cst_2 : f32
          %372 = arith.select %371, %cst_3, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_4 : f32
          %374 = arith.select %373, %cst_5, %372 : f32
          %375 = math.roundeven %374 : f32
          %376 = arith.cmpf ult, %375, %cst_6 : f32
          %377 = arith.select %376, %cst_6, %375 : f32
          %378 = arith.cmpf ugt, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.fptosi %379 : f32 to i8
          linalg.yield %380 : i8
        } -> tensor<16x?xi8>
        %expanded_32 = tensor.expand_shape %261 [[0, 1], [2]] output_shape [8, 2, %48] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %262 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%261 : tensor<16x?xi8>) outs(%230 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %362 = arith.sitofp %in : i8 to f32
          %363 = arith.addf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<16xf32>
        %expanded_33 = tensor.expand_shape %262 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %263 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_32 : tensor<8x2x?xi8>) outs(%236 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %362 = arith.extsi %in : i8 to i32
          linalg.yield %362 : i32
        } -> tensor<8x2x?xi32>
        %264 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%263, %237 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%239 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_70: i32, %out: i32):
          %362 = arith.muli %in, %in_70 : i32
          %363 = arith.addi %362, %out : i32
          linalg.yield %363 : i32
        } -> tensor<8x2x4x16xi32>
        %265 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%264, %expanded_33 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%232 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_70: f32, %out: f32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %362, %cst_7 : f32
          %364 = arith.sitofp %in : i32 to f32
          %365 = arith.mulf %364, %363 : f32
          %366 = arith.mulf %365, %32 : f32
          linalg.yield %366 : f32
        } -> tensor<8x2x4x16xf32>
        %266 = linalg.batch_matmul ins(%128, %222 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%221 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %267 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%266, %127 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%217 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = arith.trunci %in : i64 to i32
          %363 = arith.sitofp %362 : i32 to f32
          %364 = arith.mulf %363, %in_70 : f32
          %365 = arith.mulf %364, %31 : f32
          linalg.yield %365 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_34 = tensor.collapse_shape %267 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %268 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%121, %collapsed_34 : tensor<i64>, tensor<16x?xf32>) outs(%227 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = linalg.index 1 : index
          %363 = arith.index_cast %362 : index to i64
          %364 = arith.cmpi sle, %363, %in : i64
          %365 = arith.select %364, %in_70, %cst_4 : f32
          %366 = arith.maximumf %365, %out : f32
          linalg.yield %366 : f32
        } -> tensor<16xf32>
        %269 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%121, %collapsed_34, %268 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%225 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_70: f32, %in_71: f32, %out: i8):
          %362 = linalg.index 1 : index
          %363 = arith.subf %in_70, %in_71 : f32
          %364 = math.exp %363 : f32
          %365 = arith.index_cast %362 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %364, %cst_1 : f32
          %368 = arith.mulf %367, %cst_7 : f32
          %369 = arith.cmpf une, %368, %368 : f32
          %370 = arith.select %369, %cst_1, %368 : f32
          %371 = arith.cmpf oeq, %370, %cst_2 : f32
          %372 = arith.select %371, %cst_3, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_4 : f32
          %374 = arith.select %373, %cst_5, %372 : f32
          %375 = math.roundeven %374 : f32
          %376 = arith.cmpf ult, %375, %cst_6 : f32
          %377 = arith.select %376, %cst_6, %375 : f32
          %378 = arith.cmpf ugt, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.fptosi %379 : f32 to i8
          linalg.yield %380 : i8
        } -> tensor<16x?xi8>
        %expanded_35 = tensor.expand_shape %269 [[0, 1], [2]] output_shape [8, 2, %48] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %270 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%269 : tensor<16x?xi8>) outs(%230 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %362 = arith.sitofp %in : i8 to f32
          %363 = arith.addf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<16xf32>
        %expanded_36 = tensor.expand_shape %270 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %271 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_35 : tensor<8x2x?xi8>) outs(%236 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %362 = arith.extsi %in : i8 to i32
          linalg.yield %362 : i32
        } -> tensor<8x2x?xi32>
        %272 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%271, %237 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%239 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_70: i32, %out: i32):
          %362 = arith.muli %in, %in_70 : i32
          %363 = arith.addi %362, %out : i32
          linalg.yield %363 : i32
        } -> tensor<8x2x4x16xi32>
        %273 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%272, %expanded_36 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%232 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_70: f32, %out: f32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %362, %cst_7 : f32
          %364 = arith.sitofp %in : i32 to f32
          %365 = arith.mulf %364, %363 : f32
          %366 = arith.mulf %365, %32 : f32
          linalg.yield %366 : f32
        } -> tensor<8x2x4x16xf32>
        %274 = linalg.batch_matmul ins(%136, %222 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%221 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %275 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%274, %135 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%217 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = arith.trunci %in : i64 to i32
          %363 = arith.sitofp %362 : i32 to f32
          %364 = arith.mulf %363, %in_70 : f32
          %365 = arith.mulf %364, %31 : f32
          linalg.yield %365 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_37 = tensor.collapse_shape %275 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %276 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%129, %collapsed_37 : tensor<i64>, tensor<16x?xf32>) outs(%227 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = linalg.index 1 : index
          %363 = arith.index_cast %362 : index to i64
          %364 = arith.cmpi sle, %363, %in : i64
          %365 = arith.select %364, %in_70, %cst_4 : f32
          %366 = arith.maximumf %365, %out : f32
          linalg.yield %366 : f32
        } -> tensor<16xf32>
        %277 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%129, %collapsed_37, %276 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%225 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_70: f32, %in_71: f32, %out: i8):
          %362 = linalg.index 1 : index
          %363 = arith.subf %in_70, %in_71 : f32
          %364 = math.exp %363 : f32
          %365 = arith.index_cast %362 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %364, %cst_1 : f32
          %368 = arith.mulf %367, %cst_7 : f32
          %369 = arith.cmpf une, %368, %368 : f32
          %370 = arith.select %369, %cst_1, %368 : f32
          %371 = arith.cmpf oeq, %370, %cst_2 : f32
          %372 = arith.select %371, %cst_3, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_4 : f32
          %374 = arith.select %373, %cst_5, %372 : f32
          %375 = math.roundeven %374 : f32
          %376 = arith.cmpf ult, %375, %cst_6 : f32
          %377 = arith.select %376, %cst_6, %375 : f32
          %378 = arith.cmpf ugt, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.fptosi %379 : f32 to i8
          linalg.yield %380 : i8
        } -> tensor<16x?xi8>
        %expanded_38 = tensor.expand_shape %277 [[0, 1], [2]] output_shape [8, 2, %48] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %278 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%277 : tensor<16x?xi8>) outs(%230 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %362 = arith.sitofp %in : i8 to f32
          %363 = arith.addf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<16xf32>
        %expanded_39 = tensor.expand_shape %278 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %279 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_38 : tensor<8x2x?xi8>) outs(%236 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %362 = arith.extsi %in : i8 to i32
          linalg.yield %362 : i32
        } -> tensor<8x2x?xi32>
        %280 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%279, %237 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%239 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_70: i32, %out: i32):
          %362 = arith.muli %in, %in_70 : i32
          %363 = arith.addi %362, %out : i32
          linalg.yield %363 : i32
        } -> tensor<8x2x4x16xi32>
        %281 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%280, %expanded_39 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%232 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_70: f32, %out: f32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %362, %cst_7 : f32
          %364 = arith.sitofp %in : i32 to f32
          %365 = arith.mulf %364, %363 : f32
          %366 = arith.mulf %365, %32 : f32
          linalg.yield %366 : f32
        } -> tensor<8x2x4x16xf32>
        %282 = linalg.batch_matmul ins(%144, %222 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%221 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %283 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%282, %143 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%217 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = arith.trunci %in : i64 to i32
          %363 = arith.sitofp %362 : i32 to f32
          %364 = arith.mulf %363, %in_70 : f32
          %365 = arith.mulf %364, %31 : f32
          linalg.yield %365 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_40 = tensor.collapse_shape %283 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %284 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%137, %collapsed_40 : tensor<i64>, tensor<16x?xf32>) outs(%227 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = linalg.index 1 : index
          %363 = arith.index_cast %362 : index to i64
          %364 = arith.cmpi sle, %363, %in : i64
          %365 = arith.select %364, %in_70, %cst_4 : f32
          %366 = arith.maximumf %365, %out : f32
          linalg.yield %366 : f32
        } -> tensor<16xf32>
        %285 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%137, %collapsed_40, %284 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%225 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_70: f32, %in_71: f32, %out: i8):
          %362 = linalg.index 1 : index
          %363 = arith.subf %in_70, %in_71 : f32
          %364 = math.exp %363 : f32
          %365 = arith.index_cast %362 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %364, %cst_1 : f32
          %368 = arith.mulf %367, %cst_7 : f32
          %369 = arith.cmpf une, %368, %368 : f32
          %370 = arith.select %369, %cst_1, %368 : f32
          %371 = arith.cmpf oeq, %370, %cst_2 : f32
          %372 = arith.select %371, %cst_3, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_4 : f32
          %374 = arith.select %373, %cst_5, %372 : f32
          %375 = math.roundeven %374 : f32
          %376 = arith.cmpf ult, %375, %cst_6 : f32
          %377 = arith.select %376, %cst_6, %375 : f32
          %378 = arith.cmpf ugt, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.fptosi %379 : f32 to i8
          linalg.yield %380 : i8
        } -> tensor<16x?xi8>
        %expanded_41 = tensor.expand_shape %285 [[0, 1], [2]] output_shape [8, 2, %48] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %286 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%285 : tensor<16x?xi8>) outs(%230 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %362 = arith.sitofp %in : i8 to f32
          %363 = arith.addf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<16xf32>
        %expanded_42 = tensor.expand_shape %286 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %287 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_41 : tensor<8x2x?xi8>) outs(%236 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %362 = arith.extsi %in : i8 to i32
          linalg.yield %362 : i32
        } -> tensor<8x2x?xi32>
        %288 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%287, %237 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%239 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_70: i32, %out: i32):
          %362 = arith.muli %in, %in_70 : i32
          %363 = arith.addi %362, %out : i32
          linalg.yield %363 : i32
        } -> tensor<8x2x4x16xi32>
        %289 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%288, %expanded_42 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%232 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_70: f32, %out: f32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %362, %cst_7 : f32
          %364 = arith.sitofp %in : i32 to f32
          %365 = arith.mulf %364, %363 : f32
          %366 = arith.mulf %365, %32 : f32
          linalg.yield %366 : f32
        } -> tensor<8x2x4x16xf32>
        %290 = linalg.batch_matmul ins(%152, %222 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%221 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %291 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%290, %151 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%217 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = arith.trunci %in : i64 to i32
          %363 = arith.sitofp %362 : i32 to f32
          %364 = arith.mulf %363, %in_70 : f32
          %365 = arith.mulf %364, %31 : f32
          linalg.yield %365 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_43 = tensor.collapse_shape %291 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %292 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%145, %collapsed_43 : tensor<i64>, tensor<16x?xf32>) outs(%227 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = linalg.index 1 : index
          %363 = arith.index_cast %362 : index to i64
          %364 = arith.cmpi sle, %363, %in : i64
          %365 = arith.select %364, %in_70, %cst_4 : f32
          %366 = arith.maximumf %365, %out : f32
          linalg.yield %366 : f32
        } -> tensor<16xf32>
        %293 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%145, %collapsed_43, %292 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%225 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_70: f32, %in_71: f32, %out: i8):
          %362 = linalg.index 1 : index
          %363 = arith.subf %in_70, %in_71 : f32
          %364 = math.exp %363 : f32
          %365 = arith.index_cast %362 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %364, %cst_1 : f32
          %368 = arith.mulf %367, %cst_7 : f32
          %369 = arith.cmpf une, %368, %368 : f32
          %370 = arith.select %369, %cst_1, %368 : f32
          %371 = arith.cmpf oeq, %370, %cst_2 : f32
          %372 = arith.select %371, %cst_3, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_4 : f32
          %374 = arith.select %373, %cst_5, %372 : f32
          %375 = math.roundeven %374 : f32
          %376 = arith.cmpf ult, %375, %cst_6 : f32
          %377 = arith.select %376, %cst_6, %375 : f32
          %378 = arith.cmpf ugt, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.fptosi %379 : f32 to i8
          linalg.yield %380 : i8
        } -> tensor<16x?xi8>
        %expanded_44 = tensor.expand_shape %293 [[0, 1], [2]] output_shape [8, 2, %48] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %294 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%293 : tensor<16x?xi8>) outs(%230 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %362 = arith.sitofp %in : i8 to f32
          %363 = arith.addf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<16xf32>
        %expanded_45 = tensor.expand_shape %294 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %295 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_44 : tensor<8x2x?xi8>) outs(%236 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %362 = arith.extsi %in : i8 to i32
          linalg.yield %362 : i32
        } -> tensor<8x2x?xi32>
        %296 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%295, %237 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%239 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_70: i32, %out: i32):
          %362 = arith.muli %in, %in_70 : i32
          %363 = arith.addi %362, %out : i32
          linalg.yield %363 : i32
        } -> tensor<8x2x4x16xi32>
        %297 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%296, %expanded_45 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%232 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_70: f32, %out: f32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %362, %cst_7 : f32
          %364 = arith.sitofp %in : i32 to f32
          %365 = arith.mulf %364, %363 : f32
          %366 = arith.mulf %365, %32 : f32
          linalg.yield %366 : f32
        } -> tensor<8x2x4x16xf32>
        %298 = linalg.batch_matmul ins(%160, %222 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%221 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %299 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%298, %159 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%217 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = arith.trunci %in : i64 to i32
          %363 = arith.sitofp %362 : i32 to f32
          %364 = arith.mulf %363, %in_70 : f32
          %365 = arith.mulf %364, %31 : f32
          linalg.yield %365 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_46 = tensor.collapse_shape %299 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %300 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%153, %collapsed_46 : tensor<i64>, tensor<16x?xf32>) outs(%227 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = linalg.index 1 : index
          %363 = arith.index_cast %362 : index to i64
          %364 = arith.cmpi sle, %363, %in : i64
          %365 = arith.select %364, %in_70, %cst_4 : f32
          %366 = arith.maximumf %365, %out : f32
          linalg.yield %366 : f32
        } -> tensor<16xf32>
        %301 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%153, %collapsed_46, %300 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%225 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_70: f32, %in_71: f32, %out: i8):
          %362 = linalg.index 1 : index
          %363 = arith.subf %in_70, %in_71 : f32
          %364 = math.exp %363 : f32
          %365 = arith.index_cast %362 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %364, %cst_1 : f32
          %368 = arith.mulf %367, %cst_7 : f32
          %369 = arith.cmpf une, %368, %368 : f32
          %370 = arith.select %369, %cst_1, %368 : f32
          %371 = arith.cmpf oeq, %370, %cst_2 : f32
          %372 = arith.select %371, %cst_3, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_4 : f32
          %374 = arith.select %373, %cst_5, %372 : f32
          %375 = math.roundeven %374 : f32
          %376 = arith.cmpf ult, %375, %cst_6 : f32
          %377 = arith.select %376, %cst_6, %375 : f32
          %378 = arith.cmpf ugt, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.fptosi %379 : f32 to i8
          linalg.yield %380 : i8
        } -> tensor<16x?xi8>
        %expanded_47 = tensor.expand_shape %301 [[0, 1], [2]] output_shape [8, 2, %48] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %302 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%301 : tensor<16x?xi8>) outs(%230 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %362 = arith.sitofp %in : i8 to f32
          %363 = arith.addf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<16xf32>
        %expanded_48 = tensor.expand_shape %302 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %303 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_47 : tensor<8x2x?xi8>) outs(%236 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %362 = arith.extsi %in : i8 to i32
          linalg.yield %362 : i32
        } -> tensor<8x2x?xi32>
        %304 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%303, %237 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%239 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_70: i32, %out: i32):
          %362 = arith.muli %in, %in_70 : i32
          %363 = arith.addi %362, %out : i32
          linalg.yield %363 : i32
        } -> tensor<8x2x4x16xi32>
        %305 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%304, %expanded_48 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%232 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_70: f32, %out: f32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %362, %cst_7 : f32
          %364 = arith.sitofp %in : i32 to f32
          %365 = arith.mulf %364, %363 : f32
          %366 = arith.mulf %365, %32 : f32
          linalg.yield %366 : f32
        } -> tensor<8x2x4x16xf32>
        %306 = linalg.batch_matmul ins(%168, %222 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%221 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %307 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%306, %167 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%217 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = arith.trunci %in : i64 to i32
          %363 = arith.sitofp %362 : i32 to f32
          %364 = arith.mulf %363, %in_70 : f32
          %365 = arith.mulf %364, %31 : f32
          linalg.yield %365 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_49 = tensor.collapse_shape %307 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %308 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%161, %collapsed_49 : tensor<i64>, tensor<16x?xf32>) outs(%227 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = linalg.index 1 : index
          %363 = arith.index_cast %362 : index to i64
          %364 = arith.cmpi sle, %363, %in : i64
          %365 = arith.select %364, %in_70, %cst_4 : f32
          %366 = arith.maximumf %365, %out : f32
          linalg.yield %366 : f32
        } -> tensor<16xf32>
        %309 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%161, %collapsed_49, %308 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%225 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_70: f32, %in_71: f32, %out: i8):
          %362 = linalg.index 1 : index
          %363 = arith.subf %in_70, %in_71 : f32
          %364 = math.exp %363 : f32
          %365 = arith.index_cast %362 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %364, %cst_1 : f32
          %368 = arith.mulf %367, %cst_7 : f32
          %369 = arith.cmpf une, %368, %368 : f32
          %370 = arith.select %369, %cst_1, %368 : f32
          %371 = arith.cmpf oeq, %370, %cst_2 : f32
          %372 = arith.select %371, %cst_3, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_4 : f32
          %374 = arith.select %373, %cst_5, %372 : f32
          %375 = math.roundeven %374 : f32
          %376 = arith.cmpf ult, %375, %cst_6 : f32
          %377 = arith.select %376, %cst_6, %375 : f32
          %378 = arith.cmpf ugt, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.fptosi %379 : f32 to i8
          linalg.yield %380 : i8
        } -> tensor<16x?xi8>
        %expanded_50 = tensor.expand_shape %309 [[0, 1], [2]] output_shape [8, 2, %48] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %310 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%309 : tensor<16x?xi8>) outs(%230 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %362 = arith.sitofp %in : i8 to f32
          %363 = arith.addf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<16xf32>
        %expanded_51 = tensor.expand_shape %310 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %311 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_50 : tensor<8x2x?xi8>) outs(%236 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %362 = arith.extsi %in : i8 to i32
          linalg.yield %362 : i32
        } -> tensor<8x2x?xi32>
        %312 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%311, %237 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%239 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_70: i32, %out: i32):
          %362 = arith.muli %in, %in_70 : i32
          %363 = arith.addi %362, %out : i32
          linalg.yield %363 : i32
        } -> tensor<8x2x4x16xi32>
        %313 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%312, %expanded_51 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%232 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_70: f32, %out: f32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %362, %cst_7 : f32
          %364 = arith.sitofp %in : i32 to f32
          %365 = arith.mulf %364, %363 : f32
          %366 = arith.mulf %365, %32 : f32
          linalg.yield %366 : f32
        } -> tensor<8x2x4x16xf32>
        %314 = linalg.batch_matmul ins(%176, %222 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%221 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %315 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%314, %175 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%217 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = arith.trunci %in : i64 to i32
          %363 = arith.sitofp %362 : i32 to f32
          %364 = arith.mulf %363, %in_70 : f32
          %365 = arith.mulf %364, %31 : f32
          linalg.yield %365 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_52 = tensor.collapse_shape %315 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %316 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%169, %collapsed_52 : tensor<i64>, tensor<16x?xf32>) outs(%227 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = linalg.index 1 : index
          %363 = arith.index_cast %362 : index to i64
          %364 = arith.cmpi sle, %363, %in : i64
          %365 = arith.select %364, %in_70, %cst_4 : f32
          %366 = arith.maximumf %365, %out : f32
          linalg.yield %366 : f32
        } -> tensor<16xf32>
        %317 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%169, %collapsed_52, %316 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%225 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_70: f32, %in_71: f32, %out: i8):
          %362 = linalg.index 1 : index
          %363 = arith.subf %in_70, %in_71 : f32
          %364 = math.exp %363 : f32
          %365 = arith.index_cast %362 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %364, %cst_1 : f32
          %368 = arith.mulf %367, %cst_7 : f32
          %369 = arith.cmpf une, %368, %368 : f32
          %370 = arith.select %369, %cst_1, %368 : f32
          %371 = arith.cmpf oeq, %370, %cst_2 : f32
          %372 = arith.select %371, %cst_3, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_4 : f32
          %374 = arith.select %373, %cst_5, %372 : f32
          %375 = math.roundeven %374 : f32
          %376 = arith.cmpf ult, %375, %cst_6 : f32
          %377 = arith.select %376, %cst_6, %375 : f32
          %378 = arith.cmpf ugt, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.fptosi %379 : f32 to i8
          linalg.yield %380 : i8
        } -> tensor<16x?xi8>
        %expanded_53 = tensor.expand_shape %317 [[0, 1], [2]] output_shape [8, 2, %48] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %318 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%317 : tensor<16x?xi8>) outs(%230 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %362 = arith.sitofp %in : i8 to f32
          %363 = arith.addf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<16xf32>
        %expanded_54 = tensor.expand_shape %318 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %319 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_53 : tensor<8x2x?xi8>) outs(%236 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %362 = arith.extsi %in : i8 to i32
          linalg.yield %362 : i32
        } -> tensor<8x2x?xi32>
        %320 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%319, %237 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%239 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_70: i32, %out: i32):
          %362 = arith.muli %in, %in_70 : i32
          %363 = arith.addi %362, %out : i32
          linalg.yield %363 : i32
        } -> tensor<8x2x4x16xi32>
        %321 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%320, %expanded_54 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%232 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_70: f32, %out: f32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %362, %cst_7 : f32
          %364 = arith.sitofp %in : i32 to f32
          %365 = arith.mulf %364, %363 : f32
          %366 = arith.mulf %365, %32 : f32
          linalg.yield %366 : f32
        } -> tensor<8x2x4x16xf32>
        %322 = linalg.batch_matmul ins(%184, %222 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%221 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %323 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%322, %183 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%217 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = arith.trunci %in : i64 to i32
          %363 = arith.sitofp %362 : i32 to f32
          %364 = arith.mulf %363, %in_70 : f32
          %365 = arith.mulf %364, %31 : f32
          linalg.yield %365 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_55 = tensor.collapse_shape %323 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %324 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%177, %collapsed_55 : tensor<i64>, tensor<16x?xf32>) outs(%227 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = linalg.index 1 : index
          %363 = arith.index_cast %362 : index to i64
          %364 = arith.cmpi sle, %363, %in : i64
          %365 = arith.select %364, %in_70, %cst_4 : f32
          %366 = arith.maximumf %365, %out : f32
          linalg.yield %366 : f32
        } -> tensor<16xf32>
        %325 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%177, %collapsed_55, %324 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%225 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_70: f32, %in_71: f32, %out: i8):
          %362 = linalg.index 1 : index
          %363 = arith.subf %in_70, %in_71 : f32
          %364 = math.exp %363 : f32
          %365 = arith.index_cast %362 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %364, %cst_1 : f32
          %368 = arith.mulf %367, %cst_7 : f32
          %369 = arith.cmpf une, %368, %368 : f32
          %370 = arith.select %369, %cst_1, %368 : f32
          %371 = arith.cmpf oeq, %370, %cst_2 : f32
          %372 = arith.select %371, %cst_3, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_4 : f32
          %374 = arith.select %373, %cst_5, %372 : f32
          %375 = math.roundeven %374 : f32
          %376 = arith.cmpf ult, %375, %cst_6 : f32
          %377 = arith.select %376, %cst_6, %375 : f32
          %378 = arith.cmpf ugt, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.fptosi %379 : f32 to i8
          linalg.yield %380 : i8
        } -> tensor<16x?xi8>
        %expanded_56 = tensor.expand_shape %325 [[0, 1], [2]] output_shape [8, 2, %48] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %326 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%325 : tensor<16x?xi8>) outs(%230 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %362 = arith.sitofp %in : i8 to f32
          %363 = arith.addf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<16xf32>
        %expanded_57 = tensor.expand_shape %326 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %327 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_56 : tensor<8x2x?xi8>) outs(%236 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %362 = arith.extsi %in : i8 to i32
          linalg.yield %362 : i32
        } -> tensor<8x2x?xi32>
        %328 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%327, %237 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%239 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_70: i32, %out: i32):
          %362 = arith.muli %in, %in_70 : i32
          %363 = arith.addi %362, %out : i32
          linalg.yield %363 : i32
        } -> tensor<8x2x4x16xi32>
        %329 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%328, %expanded_57 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%232 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_70: f32, %out: f32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %362, %cst_7 : f32
          %364 = arith.sitofp %in : i32 to f32
          %365 = arith.mulf %364, %363 : f32
          %366 = arith.mulf %365, %32 : f32
          linalg.yield %366 : f32
        } -> tensor<8x2x4x16xf32>
        %330 = linalg.batch_matmul ins(%192, %222 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%221 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %331 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%330, %191 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%217 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = arith.trunci %in : i64 to i32
          %363 = arith.sitofp %362 : i32 to f32
          %364 = arith.mulf %363, %in_70 : f32
          %365 = arith.mulf %364, %31 : f32
          linalg.yield %365 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_58 = tensor.collapse_shape %331 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %332 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%185, %collapsed_58 : tensor<i64>, tensor<16x?xf32>) outs(%227 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = linalg.index 1 : index
          %363 = arith.index_cast %362 : index to i64
          %364 = arith.cmpi sle, %363, %in : i64
          %365 = arith.select %364, %in_70, %cst_4 : f32
          %366 = arith.maximumf %365, %out : f32
          linalg.yield %366 : f32
        } -> tensor<16xf32>
        %333 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%185, %collapsed_58, %332 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%225 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_70: f32, %in_71: f32, %out: i8):
          %362 = linalg.index 1 : index
          %363 = arith.subf %in_70, %in_71 : f32
          %364 = math.exp %363 : f32
          %365 = arith.index_cast %362 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %364, %cst_1 : f32
          %368 = arith.mulf %367, %cst_7 : f32
          %369 = arith.cmpf une, %368, %368 : f32
          %370 = arith.select %369, %cst_1, %368 : f32
          %371 = arith.cmpf oeq, %370, %cst_2 : f32
          %372 = arith.select %371, %cst_3, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_4 : f32
          %374 = arith.select %373, %cst_5, %372 : f32
          %375 = math.roundeven %374 : f32
          %376 = arith.cmpf ult, %375, %cst_6 : f32
          %377 = arith.select %376, %cst_6, %375 : f32
          %378 = arith.cmpf ugt, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.fptosi %379 : f32 to i8
          linalg.yield %380 : i8
        } -> tensor<16x?xi8>
        %expanded_59 = tensor.expand_shape %333 [[0, 1], [2]] output_shape [8, 2, %48] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %334 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%333 : tensor<16x?xi8>) outs(%230 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %362 = arith.sitofp %in : i8 to f32
          %363 = arith.addf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<16xf32>
        %expanded_60 = tensor.expand_shape %334 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %335 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_59 : tensor<8x2x?xi8>) outs(%236 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %362 = arith.extsi %in : i8 to i32
          linalg.yield %362 : i32
        } -> tensor<8x2x?xi32>
        %336 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%335, %237 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%239 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_70: i32, %out: i32):
          %362 = arith.muli %in, %in_70 : i32
          %363 = arith.addi %362, %out : i32
          linalg.yield %363 : i32
        } -> tensor<8x2x4x16xi32>
        %337 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%336, %expanded_60 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%232 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_70: f32, %out: f32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %362, %cst_7 : f32
          %364 = arith.sitofp %in : i32 to f32
          %365 = arith.mulf %364, %363 : f32
          %366 = arith.mulf %365, %32 : f32
          linalg.yield %366 : f32
        } -> tensor<8x2x4x16xf32>
        %338 = linalg.batch_matmul ins(%200, %222 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%221 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %339 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%338, %199 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%217 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = arith.trunci %in : i64 to i32
          %363 = arith.sitofp %362 : i32 to f32
          %364 = arith.mulf %363, %in_70 : f32
          %365 = arith.mulf %364, %31 : f32
          linalg.yield %365 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_61 = tensor.collapse_shape %339 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %340 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%193, %collapsed_61 : tensor<i64>, tensor<16x?xf32>) outs(%227 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = linalg.index 1 : index
          %363 = arith.index_cast %362 : index to i64
          %364 = arith.cmpi sle, %363, %in : i64
          %365 = arith.select %364, %in_70, %cst_4 : f32
          %366 = arith.maximumf %365, %out : f32
          linalg.yield %366 : f32
        } -> tensor<16xf32>
        %341 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%193, %collapsed_61, %340 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%225 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_70: f32, %in_71: f32, %out: i8):
          %362 = linalg.index 1 : index
          %363 = arith.subf %in_70, %in_71 : f32
          %364 = math.exp %363 : f32
          %365 = arith.index_cast %362 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %364, %cst_1 : f32
          %368 = arith.mulf %367, %cst_7 : f32
          %369 = arith.cmpf une, %368, %368 : f32
          %370 = arith.select %369, %cst_1, %368 : f32
          %371 = arith.cmpf oeq, %370, %cst_2 : f32
          %372 = arith.select %371, %cst_3, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_4 : f32
          %374 = arith.select %373, %cst_5, %372 : f32
          %375 = math.roundeven %374 : f32
          %376 = arith.cmpf ult, %375, %cst_6 : f32
          %377 = arith.select %376, %cst_6, %375 : f32
          %378 = arith.cmpf ugt, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.fptosi %379 : f32 to i8
          linalg.yield %380 : i8
        } -> tensor<16x?xi8>
        %expanded_62 = tensor.expand_shape %341 [[0, 1], [2]] output_shape [8, 2, %48] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %342 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%341 : tensor<16x?xi8>) outs(%230 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %362 = arith.sitofp %in : i8 to f32
          %363 = arith.addf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<16xf32>
        %expanded_63 = tensor.expand_shape %342 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %343 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_62 : tensor<8x2x?xi8>) outs(%236 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %362 = arith.extsi %in : i8 to i32
          linalg.yield %362 : i32
        } -> tensor<8x2x?xi32>
        %344 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%343, %237 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%239 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_70: i32, %out: i32):
          %362 = arith.muli %in, %in_70 : i32
          %363 = arith.addi %362, %out : i32
          linalg.yield %363 : i32
        } -> tensor<8x2x4x16xi32>
        %345 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%344, %expanded_63 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%232 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_70: f32, %out: f32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %362, %cst_7 : f32
          %364 = arith.sitofp %in : i32 to f32
          %365 = arith.mulf %364, %363 : f32
          %366 = arith.mulf %365, %32 : f32
          linalg.yield %366 : f32
        } -> tensor<8x2x4x16xf32>
        %346 = linalg.batch_matmul ins(%208, %222 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%221 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %347 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%346, %207 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%217 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = arith.trunci %in : i64 to i32
          %363 = arith.sitofp %362 : i32 to f32
          %364 = arith.mulf %363, %in_70 : f32
          %365 = arith.mulf %364, %31 : f32
          linalg.yield %365 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_64 = tensor.collapse_shape %347 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %348 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%201, %collapsed_64 : tensor<i64>, tensor<16x?xf32>) outs(%227 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = linalg.index 1 : index
          %363 = arith.index_cast %362 : index to i64
          %364 = arith.cmpi sle, %363, %in : i64
          %365 = arith.select %364, %in_70, %cst_4 : f32
          %366 = arith.maximumf %365, %out : f32
          linalg.yield %366 : f32
        } -> tensor<16xf32>
        %349 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%201, %collapsed_64, %348 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%225 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_70: f32, %in_71: f32, %out: i8):
          %362 = linalg.index 1 : index
          %363 = arith.subf %in_70, %in_71 : f32
          %364 = math.exp %363 : f32
          %365 = arith.index_cast %362 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %364, %cst_1 : f32
          %368 = arith.mulf %367, %cst_7 : f32
          %369 = arith.cmpf une, %368, %368 : f32
          %370 = arith.select %369, %cst_1, %368 : f32
          %371 = arith.cmpf oeq, %370, %cst_2 : f32
          %372 = arith.select %371, %cst_3, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_4 : f32
          %374 = arith.select %373, %cst_5, %372 : f32
          %375 = math.roundeven %374 : f32
          %376 = arith.cmpf ult, %375, %cst_6 : f32
          %377 = arith.select %376, %cst_6, %375 : f32
          %378 = arith.cmpf ugt, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.fptosi %379 : f32 to i8
          linalg.yield %380 : i8
        } -> tensor<16x?xi8>
        %expanded_65 = tensor.expand_shape %349 [[0, 1], [2]] output_shape [8, 2, %48] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %350 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%349 : tensor<16x?xi8>) outs(%230 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %362 = arith.sitofp %in : i8 to f32
          %363 = arith.addf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<16xf32>
        %expanded_66 = tensor.expand_shape %350 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %351 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_65 : tensor<8x2x?xi8>) outs(%236 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %362 = arith.extsi %in : i8 to i32
          linalg.yield %362 : i32
        } -> tensor<8x2x?xi32>
        %352 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%351, %237 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%239 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_70: i32, %out: i32):
          %362 = arith.muli %in, %in_70 : i32
          %363 = arith.addi %362, %out : i32
          linalg.yield %363 : i32
        } -> tensor<8x2x4x16xi32>
        %353 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%352, %expanded_66 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%232 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_70: f32, %out: f32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %362, %cst_7 : f32
          %364 = arith.sitofp %in : i32 to f32
          %365 = arith.mulf %364, %363 : f32
          %366 = arith.mulf %365, %32 : f32
          linalg.yield %366 : f32
        } -> tensor<8x2x4x16xf32>
        %354 = linalg.batch_matmul ins(%216, %222 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%221 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %355 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%354, %215 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%217 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = arith.trunci %in : i64 to i32
          %363 = arith.sitofp %362 : i32 to f32
          %364 = arith.mulf %363, %in_70 : f32
          %365 = arith.mulf %364, %31 : f32
          linalg.yield %365 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_67 = tensor.collapse_shape %355 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %356 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%209, %collapsed_67 : tensor<i64>, tensor<16x?xf32>) outs(%227 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_70: f32, %out: f32):
          %362 = linalg.index 1 : index
          %363 = arith.index_cast %362 : index to i64
          %364 = arith.cmpi sle, %363, %in : i64
          %365 = arith.select %364, %in_70, %cst_4 : f32
          %366 = arith.maximumf %365, %out : f32
          linalg.yield %366 : f32
        } -> tensor<16xf32>
        %357 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%209, %collapsed_67, %356 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%225 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_70: f32, %in_71: f32, %out: i8):
          %362 = linalg.index 1 : index
          %363 = arith.subf %in_70, %in_71 : f32
          %364 = math.exp %363 : f32
          %365 = arith.index_cast %362 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %364, %cst_1 : f32
          %368 = arith.mulf %367, %cst_7 : f32
          %369 = arith.cmpf une, %368, %368 : f32
          %370 = arith.select %369, %cst_1, %368 : f32
          %371 = arith.cmpf oeq, %370, %cst_2 : f32
          %372 = arith.select %371, %cst_3, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_4 : f32
          %374 = arith.select %373, %cst_5, %372 : f32
          %375 = math.roundeven %374 : f32
          %376 = arith.cmpf ult, %375, %cst_6 : f32
          %377 = arith.select %376, %cst_6, %375 : f32
          %378 = arith.cmpf ugt, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.fptosi %379 : f32 to i8
          linalg.yield %380 : i8
        } -> tensor<16x?xi8>
        %expanded_68 = tensor.expand_shape %357 [[0, 1], [2]] output_shape [8, 2, %48] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %358 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%357 : tensor<16x?xi8>) outs(%230 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %362 = arith.sitofp %in : i8 to f32
          %363 = arith.addf %362, %out : f32
          linalg.yield %363 : f32
        } -> tensor<16xf32>
        %expanded_69 = tensor.expand_shape %358 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %359 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_68 : tensor<8x2x?xi8>) outs(%236 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %362 = arith.extsi %in : i8 to i32
          linalg.yield %362 : i32
        } -> tensor<8x2x?xi32>
        %360 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%359, %237 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%239 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_70: i32, %out: i32):
          %362 = arith.muli %in, %in_70 : i32
          %363 = arith.addi %362, %out : i32
          linalg.yield %363 : i32
        } -> tensor<8x2x4x16xi32>
        %361 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%360, %expanded_69 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%232 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_70: f32, %out: f32):
          %362 = arith.divf %cst_0, %in_70 : f32
          %363 = arith.mulf %362, %cst_7 : f32
          %364 = arith.sitofp %in : i32 to f32
          %365 = arith.mulf %364, %363 : f32
          %366 = arith.mulf %365, %32 : f32
          linalg.yield %366 : f32
        } -> tensor<8x2x4x16xf32>
        iree_tensor_ext.dispatch.tensor.store %241, %42, offsets = [0, 0, 0, 0, 0], sizes = [1, 8, 2, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %249, %42, offsets = [1, 0, 0, 0, 0], sizes = [1, 8, 2, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %257, %42, offsets = [2, 0, 0, 0, 0], sizes = [1, 8, 2, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %265, %42, offsets = [3, 0, 0, 0, 0], sizes = [1, 8, 2, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %273, %42, offsets = [4, 0, 0, 0, 0], sizes = [1, 8, 2, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %281, %42, offsets = [5, 0, 0, 0, 0], sizes = [1, 8, 2, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %289, %42, offsets = [6, 0, 0, 0, 0], sizes = [1, 8, 2, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %297, %42, offsets = [7, 0, 0, 0, 0], sizes = [1, 8, 2, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %305, %42, offsets = [8, 0, 0, 0, 0], sizes = [1, 8, 2, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %313, %42, offsets = [9, 0, 0, 0, 0], sizes = [1, 8, 2, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %321, %42, offsets = [10, 0, 0, 0, 0], sizes = [1, 8, 2, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %329, %42, offsets = [11, 0, 0, 0, 0], sizes = [1, 8, 2, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %337, %42, offsets = [12, 0, 0, 0, 0], sizes = [1, 8, 2, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %345, %42, offsets = [13, 0, 0, 0, 0], sizes = [1, 8, 2, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %353, %42, offsets = [14, 0, 0, 0, 0], sizes = [1, 8, 2, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %361, %42, offsets = [15, 0, 0, 0, 0], sizes = [1, 8, 2, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x4x16xf32>>
        return
      }
    }
  }
}
