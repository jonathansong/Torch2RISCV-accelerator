hal.executable public @prefill$async_dispatch_158 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_158_elementwise_3x64_f32xf32xf32xi8 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_158_elementwise_3x64_f32xf32xf32xi8() {
        %c0 = arith.constant 0 : index
        %c3 = arith.constant 3 : index
        %cst = arith.constant 8.48332309 : f32
        %cst_0 = arith.constant 0.000000e+00 : f32
        %cst_1 = arith.constant 0x7F800000 : f32
        %cst_2 = arith.constant 3.40282347E+38 : f32
        %cst_3 = arith.constant 0xFF800000 : f32
        %cst_4 = arith.constant -3.40282347E+38 : f32
        %cst_5 = arith.constant -1.270000e+02 : f32
        %cst_6 = arith.constant 1.270000e+02 : f32
        %c2 = arith.constant 2 : index
        %c1 = arith.constant 1 : index
        %c90816 = arith.constant 90816 : index
        %c100032 = arith.constant 100032 : index
        %c79552 = arith.constant 79552 : index
        %c79808 = arith.constant 79808 : index
        %c103104 = arith.constant 103104 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c90816) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x3x1x32x2x1xf32>>
        %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c100032) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64xf32>>
        %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c79552) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c79808) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %4 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c103104) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x64xi8>>
        %5 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [3, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64xf32>> -> tensor<3x64xf32>
        %6 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %7 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 12, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 3, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x3x1x32x2x1xf32>> -> tensor<1x3x1x32x2x1xf32>
        %9 = tensor.empty() : tensor<3x64xi8>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%5, %6, %7 : tensor<3x64xf32>, tensor<64xf32>, tensor<64xf32>) outs(%9 : tensor<3x64xi8>) {
        ^bb0(%in: f32, %in_7: f32, %in_8: f32, %out: i8):
          %11 = linalg.index 0 : index
          %12 = arith.remsi %11, %c3 : index
          %13 = linalg.index 1 : index
          %14 = arith.remsi %13, %c2 : index
          %15 = arith.divsi %13, %c2 : index
          %16 = arith.subi %c1, %14 : index
          %extracted = tensor.extract %8[%c0, %12, %c0, %15, %16, %c0] : tensor<1x3x1x32x2x1xf32>
          %17 = arith.negf %extracted : f32
          %18 = arith.cmpi eq, %16, %c1 : index
          %19 = arith.select %18, %17, %extracted : f32
          %20 = arith.mulf %19, %in_8 : f32
          %21 = arith.mulf %in, %in_7 : f32
          %22 = arith.addf %21, %20 : f32
          %23 = arith.mulf %22, %cst : f32
          %24 = arith.cmpf une, %23, %23 : f32
          %25 = arith.select %24, %cst_0, %23 : f32
          %26 = arith.cmpf oeq, %25, %cst_1 : f32
          %27 = arith.select %26, %cst_2, %25 : f32
          %28 = arith.cmpf oeq, %27, %cst_3 : f32
          %29 = arith.select %28, %cst_4, %27 : f32
          %30 = math.roundeven %29 : f32
          %31 = arith.cmpf ult, %30, %cst_5 : f32
          %32 = arith.select %31, %cst_5, %30 : f32
          %33 = arith.cmpf ugt, %32, %cst_6 : f32
          %34 = arith.select %33, %cst_6, %32 : f32
          %35 = arith.fptosi %34 : f32 to i8
          linalg.yield %35 : i8
        } -> tensor<3x64xi8>
        iree_tensor_ext.dispatch.tensor.store %10, %4, offsets = [0, 0], sizes = [3, 64], strides = [1, 1] : tensor<3x64xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x64xi8>>
        return
      }
    }
  }
}
