hal.executable public @main$async_dispatch_24 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 64 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_24_reduction_1024_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_24_reduction_1024_f32() {
        %cst = arith.constant 1.270000e+02 : f32
        %cst_0 = arith.constant -1.270000e+02 : f32
        %cst_1 = arith.constant -3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 0.000000e+00 : f32
        %cst_6 = arith.constant 1.000000e+00 : f32
        %cst_7 = arith.constant 0.00787401571 : f32
        %cst_8 = arith.constant 9.99999997E-7 : f32
        %cst_9 = arith.constant 9.765625E-4 : f32
        %c0 = arith.constant 0 : index
        %c64 = arith.constant 64 : index
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int 
            %2[<umin = 8704, umax = 8704, udiv = 8704>, <umin = 5312, umax = 5312, udiv = 5312>], 
            %3[<umin = 499968, umax = 499968, udiv = 499968>, <umin = 233728, umax = 233728, udiv = 233728>]
          : index, index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>>
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>>
        %7 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %8 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c64) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xi8>>
        %9 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>> -> tensor<1024xf32>
        %10 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>> -> tensor<1024xf32>
        %11 = tensor.empty() : tensor<1024xi8>
        %12 = tensor.empty() : tensor<f32>
        %13 = tensor.empty() : tensor<1024xf32>
        %14 = linalg.fill ins(%cst_5 : f32) outs(%12 : tensor<f32>) -> tensor<f32>
        %15 = linalg.fill ins(%cst_2 : f32) outs(%12 : tensor<f32>) -> tensor<f32>
        %16 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%9 : tensor<1024xf32>) outs(%14 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %20 = arith.mulf %in, %in : f32
          %21 = arith.addf %20, %out : f32
          linalg.yield %21 : f32
        } -> tensor<f32>
        %17 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%9, %16, %10 : tensor<1024xf32>, tensor<f32>, tensor<1024xf32>) outs(%13 : tensor<1024xf32>) {
        ^bb0(%in: f32, %in_10: f32, %in_11: f32, %out: f32):
          %20 = arith.mulf %in_10, %cst_9 : f32
          %21 = arith.addf %20, %cst_8 : f32
          %22 = math.rsqrt %21 : f32
          %23 = arith.mulf %in, %22 : f32
          %24 = arith.mulf %23, %in_11 : f32
          linalg.yield %24 : f32
        } -> tensor<1024xf32>
        %18 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%17 : tensor<1024xf32>) outs(%15 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %20 = math.absf %in : f32
          %21 = arith.maximumf %20, %out : f32
          linalg.yield %21 : f32
        } -> tensor<f32>
        %19 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%17, %18 : tensor<1024xf32>, tensor<f32>) outs(%11 : tensor<1024xi8>) {
        ^bb0(%in: f32, %in_10: f32, %out: i8):
          %20 = arith.mulf %in_10, %cst_7 : f32
          %21 = arith.divf %cst_6, %20 : f32
          %22 = arith.mulf %in, %21 : f32
          %23 = arith.cmpf une, %22, %22 : f32
          %24 = arith.select %23, %cst_5, %22 : f32
          %25 = arith.cmpf oeq, %24, %cst_4 : f32
          %26 = arith.select %25, %cst_3, %24 : f32
          %27 = arith.cmpf oeq, %26, %cst_2 : f32
          %28 = arith.select %27, %cst_1, %26 : f32
          %29 = math.roundeven %28 : f32
          %30 = arith.cmpf ult, %29, %cst_0 : f32
          %31 = arith.select %30, %cst_0, %29 : f32
          %32 = arith.cmpf ugt, %31, %cst : f32
          %33 = arith.select %32, %cst, %31 : f32
          %34 = arith.fptosi %33 : f32 to i8
          linalg.yield %34 : i8
        } -> tensor<1024xi8>
        iree_tensor_ext.dispatch.tensor.store %18, %7, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        iree_tensor_ext.dispatch.tensor.store %19, %8, offsets = [0], sizes = [1024], strides = [1] : tensor<1024xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xi8>>
        return
      }
    }
  }
}
