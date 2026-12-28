hal.executable public @prefill$async_dispatch_197 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_197_reduction_16xD_i64xf32xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_197_reduction_16xD_i64xf32xf32() {
        %c32_i64 = arith.constant 32 : i64
        %cst = arith.constant 0xFF800000 : f32
        %cst_0 = arith.constant 0.000000e+00 : f32
        %cst_1 = arith.constant 1.270000e+02 : f32
        %cst_2 = arith.constant 0x7F800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant -3.40282347E+38 : f32
        %cst_5 = arith.constant -1.270000e+02 : f32
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
        %7 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
        %8 = arith.extui %0 : i32 to i64
        %9 = arith.extui %1 : i32 to i64
        %10 = arith.shli %9, %c32_i64 : i64
        %11 = arith.ori %8, %10 : i64
        %12 = arith.index_castui %11 {stream.alignment = 64 : index} : i64 to index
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
        %28:4 = util.assume.int 
            %12[<umin = 738368, umax = 738368, udiv = 738368>, <umin = 738368, umax = 720575940380017664>, <umin = 738368, umax = 738368, udiv = 738368>, <umin = 738368, umax = 720575940380017664>], 
            %17<umin = 738368, umax = 576460752304161792>, 
            %22<umin = 0, umax = 9007199254740991>, 
            %27<umin = 0, umax = 9007199254740991>
          : index, index, index, index
        %29 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>>
        %30 = iree_tensor_ext.dispatch.workload.ordinal %28#2, 0 : index
        %31 = iree_tensor_ext.dispatch.workload.ordinal %28#3, 1 : index
        %32 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%28#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x?xf32>>{%30}
        %33 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%28#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x?xi8>>{%31}
        %34 = iree_tensor_ext.dispatch.tensor.load %32, offsets = [0, 0], sizes = [16, %30], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x?xf32>>{%30} -> tensor<16x?xf32>
        %35 = tensor.empty(%31) : tensor<16x?xi8>
        %36 = tensor.empty() : tensor<16xf32>
        %37 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [11], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %38 = linalg.fill ins(%cst : f32) outs(%36 : tensor<16xf32>) -> tensor<16xf32>
        %39 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%37, %34 : tensor<i64>, tensor<16x?xf32>) outs(%38 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_6: f32, %out: f32):
          %41 = linalg.index 1 : index
          %42 = arith.index_cast %41 : index to i64
          %43 = arith.cmpi sle, %42, %in : i64
          %44 = arith.select %43, %in_6, %cst : f32
          %45 = arith.maximumf %44, %out : f32
          linalg.yield %45 : f32
        } -> tensor<16xf32>
        %40 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%37, %34, %39 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%35 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_6: f32, %in_7: f32, %out: i8):
          %41 = linalg.index 1 : index
          %42 = arith.subf %in_6, %in_7 : f32
          %43 = math.exp %42 : f32
          %44 = arith.index_cast %41 : index to i64
          %45 = arith.cmpi sle, %44, %in : i64
          %46 = arith.select %45, %43, %cst_0 : f32
          %47 = arith.mulf %46, %cst_1 : f32
          %48 = arith.cmpf une, %47, %47 : f32
          %49 = arith.select %48, %cst_0, %47 : f32
          %50 = arith.cmpf oeq, %49, %cst_2 : f32
          %51 = arith.select %50, %cst_3, %49 : f32
          %52 = arith.cmpf oeq, %51, %cst : f32
          %53 = arith.select %52, %cst_4, %51 : f32
          %54 = math.roundeven %53 : f32
          %55 = arith.cmpf ult, %54, %cst_5 : f32
          %56 = arith.select %55, %cst_5, %54 : f32
          %57 = arith.cmpf ugt, %56, %cst_1 : f32
          %58 = arith.select %57, %cst_1, %56 : f32
          %59 = arith.fptosi %58 : f32 to i8
          linalg.yield %59 : i8
        } -> tensor<16x?xi8>
        iree_tensor_ext.dispatch.tensor.store %40, %33, offsets = [0, 0], sizes = [16, %31], strides = [1, 1] : tensor<16x?xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x?xi8>>{%31}
        return
      }
    }
  }
}
