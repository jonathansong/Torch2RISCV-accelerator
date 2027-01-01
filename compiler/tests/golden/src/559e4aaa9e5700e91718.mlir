hal.executable public @prefill$async_dispatch_254 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 64 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_254_reduction_1024_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_254_reduction_1024_f32() {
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
        %c0 = arith.constant 0 : index
        %c147456 = arith.constant 147456 : index
        %c233728 = arith.constant 233728 : index
        %c64 = arith.constant 64 : index
        %c128 = arith.constant 128 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16xf32>>
        %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c147456) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1024xf32>>
        %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c233728) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>>
        %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c64) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %4 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c128) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xi8>>
        %5 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>> -> tensor<1024xf32>
        %6 = tensor.empty() : tensor<1024xi8>
        %7 = tensor.empty() : tensor<f32>
        %8 = tensor.empty() : tensor<1024xf32>
        %9 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 15], sizes = [1, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16xf32>> -> tensor<f32>
        %10 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 15, 0], sizes = [1, 1, 1024], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1024xf32>> -> tensor<1024xf32>
        %11 = linalg.fill ins(%cst_6 : f32) outs(%7 : tensor<f32>) -> tensor<f32>
        %12 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%10, %9, %5 : tensor<1024xf32>, tensor<f32>, tensor<1024xf32>) outs(%8 : tensor<1024xf32>) {
        ^bb0(%in: f32, %in_10: f32, %in_11: f32, %out: f32):
          %15 = arith.mulf %in_10, %cst : f32
          %16 = arith.addf %15, %cst_0 : f32
          %17 = math.rsqrt %16 : f32
          %18 = arith.mulf %in, %17 : f32
          %19 = arith.mulf %18, %in_11 : f32
          linalg.yield %19 : f32
        } -> tensor<1024xf32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%12 : tensor<1024xf32>) outs(%11 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %15 = math.absf %in : f32
          %16 = arith.maximumf %15, %out : f32
          linalg.yield %16 : f32
        } -> tensor<f32>
        %14 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%12, %13 : tensor<1024xf32>, tensor<f32>) outs(%6 : tensor<1024xi8>) {
        ^bb0(%in: f32, %in_10: f32, %out: i8):
          %15 = arith.mulf %in_10, %cst_1 : f32
          %16 = arith.divf %cst_2, %15 : f32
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
        } -> tensor<1024xi8>
        iree_tensor_ext.dispatch.tensor.store %13, %3, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        iree_tensor_ext.dispatch.tensor.store %14, %4, offsets = [0], sizes = [1024], strides = [1] : tensor<1024xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xi8>>
        return
      }
    }
  }
}
