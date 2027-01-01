hal.executable public @main$async_dispatch_10 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 64 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_10_elementwise_8x64_f32xf32xf32xi8 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_10_elementwise_8x64_f32xf32xf32xi8() {
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %cst = arith.constant 1.270000e+02 : f32
        %cst_0 = arith.constant -1.270000e+02 : f32
        %cst_1 = arith.constant -3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 0.000000e+00 : f32
        %c8 = arith.constant 8 : index
        %c0 = arith.constant 0 : index
        %c4096 = arith.constant 4096 : index
        %c4352 = arith.constant 4352 : index
        %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = arith.index_castui %0 : i32 to index
        %4 = arith.index_castui %0 : i32 to index
        %5 = arith.index_castui %1 : i32 to index
        %6 = arith.bitcast %2 : i32 to f32
        %7:3 = util.assume.int 
            %3[<umin = 9792, umax = 9792, udiv = 9792>, <umin = 1088, umax = 1088, udiv = 1088>], 
            %4[<umin = 9792, umax = 9792, udiv = 9792>, <umin = 1088, umax = 1088, udiv = 1088>], 
            %5[<umin = 12352, umax = 12352, udiv = 12352>, <umin = 12800, umax = 12800, udiv = 12800>]
          : index, index, index
        %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%7#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x8x1x32x2x1xf32>>
        %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%7#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x64xf32>>
        %10 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4096) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %11 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4352) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %12 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%7#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8x64xi8>>
        %13 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0, 0, 0, 0], sizes = [1, 8, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x8x1x32x2x1xf32>> -> tensor<1x8x1x32x2x1xf32>
        %14 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [8, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x64xf32>> -> tensor<8x64xf32>
        %15 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %17 = tensor.empty() : tensor<8x64xi8>
        %18 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%14, %15, %16 : tensor<8x64xf32>, tensor<64xf32>, tensor<64xf32>) outs(%17 : tensor<8x64xi8>) {
        ^bb0(%in: f32, %in_6: f32, %in_7: f32, %out: i8):
          %19 = linalg.index 0 : index
          %20 = arith.remsi %19, %c8 : index
          %21 = linalg.index 1 : index
          %22 = arith.remsi %21, %c2 : index
          %23 = arith.divsi %21, %c2 : index
          %24 = arith.subi %c1, %22 : index
          %extracted = tensor.extract %13[%c0, %20, %c0, %23, %24, %c0] : tensor<1x8x1x32x2x1xf32>
          %25 = arith.negf %extracted : f32
          %26 = arith.cmpi eq, %24, %c1 : index
          %27 = arith.select %26, %25, %extracted : f32
          %28 = arith.mulf %27, %in_7 : f32
          %29 = arith.mulf %in, %in_6 : f32
          %30 = arith.addf %29, %28 : f32
          %31 = arith.mulf %30, %6 : f32
          %32 = arith.cmpf une, %31, %31 : f32
          %33 = arith.select %32, %cst_5, %31 : f32
          %34 = arith.cmpf oeq, %33, %cst_4 : f32
          %35 = arith.select %34, %cst_3, %33 : f32
          %36 = arith.cmpf oeq, %35, %cst_2 : f32
          %37 = arith.select %36, %cst_1, %35 : f32
          %38 = math.roundeven %37 : f32
          %39 = arith.cmpf ult, %38, %cst_0 : f32
          %40 = arith.select %39, %cst_0, %38 : f32
          %41 = arith.cmpf ugt, %40, %cst : f32
          %42 = arith.select %41, %cst, %40 : f32
          %43 = arith.fptosi %42 : f32 to i8
          linalg.yield %43 : i8
        } -> tensor<8x64xi8>
        iree_tensor_ext.dispatch.tensor.store %18, %12, offsets = [0, 0], sizes = [8, 64], strides = [1, 1] : tensor<8x64xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8x64xi8>>
        return
      }
    }
  }
}
