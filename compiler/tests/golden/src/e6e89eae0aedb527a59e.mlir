hal.executable public @prefill$async_dispatch_22 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_22_elementwise_3x64_f32xf32xf32xf32xi8 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_22_elementwise_3x64_f32xf32xf32xf32xi8() {
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %cst = arith.constant 1.270000e+02 : f32
        %cst_0 = arith.constant -1.270000e+02 : f32
        %cst_1 = arith.constant -3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 0.000000e+00 : f32
        %c3 = arith.constant 3 : index
        %c0 = arith.constant 0 : index
        %c107584 = arith.constant 107584 : index
        %c107840 = arith.constant 107840 : index
        %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = arith.index_castui %0 : i32 to index
        %4 = arith.index_castui %0 : i32 to index
        %5 = arith.index_castui %1 : i32 to index
        %6 = arith.index_castui %2 : i32 to index
        %7:4 = util.assume.int 
            %3[<umin = 83008, umax = 83008, udiv = 83008>, <umin = 90816, umax = 90816, udiv = 90816>, <umin = 83008, umax = 83008, udiv = 83008>, <umin = 90816, umax = 90816, udiv = 90816>, <umin = 83008, umax = 83008, udiv = 83008>, <umin = 90816, umax = 90816, udiv = 90816>, <umin = 83008, umax = 83008, udiv = 83008>, <umin = 90816, umax = 90816, udiv = 90816>], 
            %4[<umin = 83008, umax = 83008, udiv = 83008>, <umin = 90816, umax = 90816, udiv = 90816>, <umin = 83008, umax = 83008, udiv = 83008>, <umin = 90816, umax = 90816, udiv = 90816>, <umin = 83008, umax = 83008, udiv = 83008>, <umin = 90816, umax = 90816, udiv = 90816>, <umin = 83008, umax = 83008, udiv = 83008>, <umin = 90816, umax = 90816, udiv = 90816>], 
            %5[<umin = 582656, umax = 582656, udiv = 582656>, <umin = 579584, umax = 579584, udiv = 579584>, <umin = 582656, umax = 582656, udiv = 582656>, <umin = 579584, umax = 579584, udiv = 579584>, <umin = 582656, umax = 582656, udiv = 582656>, <umin = 579584, umax = 579584, udiv = 579584>, <umin = 582656, umax = 582656, udiv = 582656>, <umin = 579584, umax = 579584, udiv = 579584>], 
            %6[<umin = 73728, umax = 73728, udiv = 73728>, <umin = 103104, umax = 103104, udiv = 103104>, <umin = 73728, umax = 73728, udiv = 73728>, <umin = 103104, umax = 103104, udiv = 103104>, <umin = 73728, umax = 73728, udiv = 73728>, <umin = 103104, umax = 103104, udiv = 103104>, <umin = 73728, umax = 73728, udiv = 73728>, <umin = 103104, umax = 103104, udiv = 103104>]
          : index, index, index, index
        %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%7#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x3x1x32x2x1xf32>>
        %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%7#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64xf32>>
        %10 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c107584) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %11 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c107840) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %12 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%7#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64xf32>>
        %13 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%7#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x64xi8>>
        %14 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [3, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64xf32>> -> tensor<3x64xf32>
        %15 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %17 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0], sizes = [3, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64xf32>> -> tensor<3x64xf32>
        %18 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 3, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x3x1x32x2x1xf32>> -> tensor<1x3x1x32x2x1xf32>
        %19 = tensor.empty() : tensor<3x64xi8>
        %20 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%14, %15, %16, %17 : tensor<3x64xf32>, tensor<64xf32>, tensor<64xf32>, tensor<3x64xf32>) outs(%19 : tensor<3x64xi8>) {
        ^bb0(%in: f32, %in_6: f32, %in_7: f32, %in_8: f32, %out: i8):
          %21 = linalg.index 0 : index
          %22 = arith.remsi %21, %c3 : index
          %23 = linalg.index 1 : index
          %24 = arith.remsi %23, %c2 : index
          %25 = arith.divsi %23, %c2 : index
          %26 = arith.subi %c1, %24 : index
          %extracted = tensor.extract %18[%c0, %22, %c0, %25, %26, %c0] : tensor<1x3x1x32x2x1xf32>
          %27 = arith.negf %extracted : f32
          %28 = arith.cmpi eq, %26, %c1 : index
          %29 = arith.select %28, %27, %extracted : f32
          %30 = arith.mulf %29, %in_7 : f32
          %31 = arith.mulf %in, %in_6 : f32
          %32 = arith.addf %31, %30 : f32
          %33 = arith.mulf %32, %in_8 : f32
          %34 = arith.cmpf une, %33, %33 : f32
          %35 = arith.select %34, %cst_5, %33 : f32
          %36 = arith.cmpf oeq, %35, %cst_4 : f32
          %37 = arith.select %36, %cst_3, %35 : f32
          %38 = arith.cmpf oeq, %37, %cst_2 : f32
          %39 = arith.select %38, %cst_1, %37 : f32
          %40 = math.roundeven %39 : f32
          %41 = arith.cmpf ult, %40, %cst_0 : f32
          %42 = arith.select %41, %cst_0, %40 : f32
          %43 = arith.cmpf ugt, %42, %cst : f32
          %44 = arith.select %43, %cst, %42 : f32
          %45 = arith.fptosi %44 : f32 to i8
          linalg.yield %45 : i8
        } -> tensor<3x64xi8>
        iree_tensor_ext.dispatch.tensor.store %20, %13, offsets = [0, 0], sizes = [3, 64], strides = [1, 1] : tensor<3x64xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x64xi8>>
        return
      }
    }
  }
}
