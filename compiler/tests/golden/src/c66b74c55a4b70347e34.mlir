hal.executable public @prefill$async_dispatch_16 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_16_reduction_16x1024_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_16_reduction_16x1024_f32() {
        %cst = arith.constant 9.765625E-4 : f32
        %cst_0 = arith.constant 9.99999997E-7 : f32
        %cst_1 = arith.constant 0.00787401571 : f32
        %cst_2 = arith.constant 1.000000e+00 : f32
        %cst_3 = arith.constant 0.000000e+00 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 3.40282347E+38 : f32
        %cst_6 = arith.constant 0xFF800000 : f32
        %cst_7 = arith.constant -3.40282347E+38 : f32
        %cst_8 = arith.constant -1.270000e+02 : f32
        %cst_9 = arith.constant 1.270000e+02 : f32
        %c65536 = arith.constant 65536 : index
        %c32768 = arith.constant 32768 : index
        %c131072 = arith.constant 131072 : index
        %c131136 = arith.constant 131136 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c65536) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x1024xf32>>
        %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c32768) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>>
        %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c131072) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>
        %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c131136) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x1024xi8>>
        %4 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [16, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x1024xf32>> -> tensor<16x1024xf32>
        %5 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>> -> tensor<1024xf32>
        %6 = tensor.empty() : tensor<16x1024xi8>
        %7 = tensor.empty() : tensor<16xf32>
        %8 = linalg.fill ins(%cst_6 : f32) outs(%7 : tensor<16xf32>) -> tensor<16xf32>
        %9 = tensor.empty() : tensor<16x1024xf32>
        %10 = linalg.fill ins(%cst_3 : f32) outs(%7 : tensor<16xf32>) -> tensor<16xf32>
        %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%4 : tensor<16x1024xf32>) outs(%10 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %16 = arith.mulf %in, %in : f32
          %17 = arith.addf %16, %out : f32
          linalg.yield %17 : f32
        } -> tensor<16xf32>
        %12 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%4, %11, %5 : tensor<16x1024xf32>, tensor<16xf32>, tensor<1024xf32>) outs(%9 : tensor<16x1024xf32>) {
        ^bb0(%in: f32, %in_10: f32, %in_11: f32, %out: f32):
          %16 = arith.mulf %in_10, %cst : f32
          %17 = arith.addf %16, %cst_0 : f32
          %18 = math.rsqrt %17 : f32
          %19 = arith.mulf %in, %18 : f32
          %20 = arith.mulf %19, %in_11 : f32
          linalg.yield %20 : f32
        } -> tensor<16x1024xf32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%12 : tensor<16x1024xf32>) outs(%8 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %16 = math.absf %in : f32
          %17 = arith.maximumf %16, %out : f32
          linalg.yield %17 : f32
        } -> tensor<16xf32>
        %14 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%13 : tensor<16xf32>) outs(%7 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %16 = arith.mulf %in, %cst_1 : f32
          linalg.yield %16 : f32
        } -> tensor<16xf32>
        %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%12, %14 : tensor<16x1024xf32>, tensor<16xf32>) outs(%6 : tensor<16x1024xi8>) {
        ^bb0(%in: f32, %in_10: f32, %out: i8):
          %16 = arith.divf %cst_2, %in_10 : f32
          %17 = arith.mulf %in, %16 : f32
          %18 = arith.cmpf une, %17, %17 : f32
          %19 = arith.select %18, %cst_3, %17 : f32
          %20 = arith.cmpf oeq, %19, %cst_4 : f32
          %21 = arith.select %20, %cst_5, %19 : f32
          %22 = arith.cmpf oeq, %21, %cst_6 : f32
          %23 = arith.select %22, %cst_7, %21 : f32
          %24 = math.roundeven %23 : f32
          %25 = arith.cmpf ult, %24, %cst_8 : f32
          %26 = arith.select %25, %cst_8, %24 : f32
          %27 = arith.cmpf ugt, %26, %cst_9 : f32
          %28 = arith.select %27, %cst_9, %26 : f32
          %29 = arith.fptosi %28 : f32 to i8
          linalg.yield %29 : i8
        } -> tensor<16x1024xi8>
        iree_tensor_ext.dispatch.tensor.store %14, %2, offsets = [0], sizes = [16], strides = [1] : tensor<16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>
        iree_tensor_ext.dispatch.tensor.store %15, %3, offsets = [0, 0], sizes = [16, 1024], strides = [1, 1] : tensor<16x1024xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x1024xi8>>
        return
      }
    }
  }
}
