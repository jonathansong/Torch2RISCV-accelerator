hal.executable public @main$async_dispatch_10 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 64 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_10_elementwise_8x64_f32xf32xf32xi8 ordinal(0) layout(#hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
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
        %c9792 = arith.constant 9792 : index
        %c4096 = arith.constant 4096 : index
        %c4352 = arith.constant 4352 : index
        %c12352 = arith.constant 12352 : index
        %0 = hal.interface.constant.load layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = arith.bitcast %0 : i32 to f32
        %2 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c9792) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x8x1x32x2x1xf32>>
        %3 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c9792) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x64xf32>>
        %4 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4096) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %5 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4352) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %6 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c12352) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8x64xi8>>
        %7 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0, 0, 0, 0, 0], sizes = [1, 8, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x8x1x32x2x1xf32>> -> tensor<1x8x1x32x2x1xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [8, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x64xf32>> -> tensor<8x64xf32>
        %9 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %10 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %11 = tensor.empty() : tensor<8x64xi8>
        %12 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%8, %9, %10 : tensor<8x64xf32>, tensor<64xf32>, tensor<64xf32>) outs(%11 : tensor<8x64xi8>) {
        ^bb0(%in: f32, %in_6: f32, %in_7: f32, %out: i8):
          %13 = linalg.index 0 : index
          %14 = arith.remsi %13, %c8 : index
          %15 = linalg.index 1 : index
          %16 = arith.remsi %15, %c2 : index
          %17 = arith.divsi %15, %c2 : index
          %18 = arith.subi %c1, %16 : index
          %extracted = tensor.extract %7[%c0, %14, %c0, %17, %18, %c0] : tensor<1x8x1x32x2x1xf32>
          %19 = arith.negf %extracted : f32
          %20 = arith.cmpi eq, %18, %c1 : index
          %21 = arith.select %20, %19, %extracted : f32
          %22 = arith.mulf %21, %in_7 : f32
          %23 = arith.mulf %in, %in_6 : f32
          %24 = arith.addf %23, %22 : f32
          %25 = arith.mulf %24, %1 : f32
          %26 = arith.cmpf une, %25, %25 : f32
          %27 = arith.select %26, %cst_5, %25 : f32
          %28 = arith.cmpf oeq, %27, %cst_4 : f32
          %29 = arith.select %28, %cst_3, %27 : f32
          %30 = arith.cmpf oeq, %29, %cst_2 : f32
          %31 = arith.select %30, %cst_1, %29 : f32
          %32 = math.roundeven %31 : f32
          %33 = arith.cmpf ult, %32, %cst_0 : f32
          %34 = arith.select %33, %cst_0, %32 : f32
          %35 = arith.cmpf ugt, %34, %cst : f32
          %36 = arith.select %35, %cst, %34 : f32
          %37 = arith.fptosi %36 : f32 to i8
          linalg.yield %37 : i8
        } -> tensor<8x64xi8>
        iree_tensor_ext.dispatch.tensor.store %12, %6, offsets = [0, 0], sizes = [8, 64], strides = [1, 1] : tensor<8x64xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8x64xi8>>
        return
      }
    }
  }
}
