hal.executable public @prefill$async_dispatch_165 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_165_reduction_4xD_i64xf32xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_165_reduction_4xD_i64xf32xf32() {
        %c32_i64 = arith.constant 32 : i64
        %cst = arith.constant 0xFF800000 : f32
        %cst_0 = arith.constant 0.000000e+00 : f32
        %cst_1 = arith.constant 1.270000e+02 : f32
        %cst_2 = arith.constant 0x7F800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant -3.40282347E+38 : f32
        %cst_5 = arith.constant -1.270000e+02 : f32
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = arith.extui %0 : i32 to i64
        %7 = arith.extui %1 : i32 to i64
        %8 = arith.shli %7, %c32_i64 : i64
        %9 = arith.ori %6, %8 : i64
        %10 = arith.index_castui %9 {stream.alignment = 4096 : index} : i64 to index
        %11 = arith.extui %2 : i32 to i64
        %12 = arith.extui %3 : i32 to i64
        %13 = arith.shli %12, %c32_i64 : i64
        %14 = arith.ori %11, %13 : i64
        %15 = arith.index_castui %14 : i64 to index
        %16 = arith.extui %4 : i32 to i64
        %17 = arith.extui %5 : i32 to i64
        %18 = arith.shli %17, %c32_i64 : i64
        %19 = arith.ori %16, %18 : i64
        %20 = arith.index_castui %19 : i64 to index
        %21:3 = util.assume.int 
            %10[<umin = 503808, umax = 503808, udiv = 503808>, <umin = 503808, umax = 180143985095323648>, <umin = 503808, umax = 503808, udiv = 503808>, <umin = 503808, umax = 180143985095323648>], 
            %15[<umin = 503808, umax = 144115188076359680>, <umin = 503808, umax = 324259173171179520>, <umin = 503808, umax = 144115188076359680>, <umin = 503808, umax = 324259173171179520>], 
            %20<umin = 0, umax = 9007199254740991>
          : index, index, index
        %22 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>>
        %23 = iree_tensor_ext.dispatch.workload.ordinal %21#2, 0 : index
        %24 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%21#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x?xf32>>{%23}
        %25 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%21#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x?xi8>>{%23}
        %26 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 0], sizes = [4, %23], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x?xf32>>{%23} -> tensor<4x?xf32>
        %27 = tensor.empty(%23) : tensor<4x?xi8>
        %28 = tensor.empty() : tensor<4xf32>
        %29 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [12], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %30 = linalg.fill ins(%cst : f32) outs(%28 : tensor<4xf32>) -> tensor<4xf32>
        %31 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%29, %26 : tensor<i64>, tensor<4x?xf32>) outs(%30 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_6: f32, %out: f32):
          %33 = linalg.index 1 : index
          %34 = arith.index_cast %33 : index to i64
          %35 = arith.cmpi sle, %34, %in : i64
          %36 = arith.select %35, %in_6, %cst : f32
          %37 = arith.maximumf %36, %out : f32
          linalg.yield %37 : f32
        } -> tensor<4xf32>
        %32 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%29, %26, %31 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%27 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_6: f32, %in_7: f32, %out: i8):
          %33 = linalg.index 1 : index
          %34 = arith.subf %in_6, %in_7 : f32
          %35 = math.exp %34 : f32
          %36 = arith.index_cast %33 : index to i64
          %37 = arith.cmpi sle, %36, %in : i64
          %38 = arith.select %37, %35, %cst_0 : f32
          %39 = arith.mulf %38, %cst_1 : f32
          %40 = arith.cmpf une, %39, %39 : f32
          %41 = arith.select %40, %cst_0, %39 : f32
          %42 = arith.cmpf oeq, %41, %cst_2 : f32
          %43 = arith.select %42, %cst_3, %41 : f32
          %44 = arith.cmpf oeq, %43, %cst : f32
          %45 = arith.select %44, %cst_4, %43 : f32
          %46 = math.roundeven %45 : f32
          %47 = arith.cmpf ult, %46, %cst_5 : f32
          %48 = arith.select %47, %cst_5, %46 : f32
          %49 = arith.cmpf ugt, %48, %cst_1 : f32
          %50 = arith.select %49, %cst_1, %48 : f32
          %51 = arith.fptosi %50 : f32 to i8
          linalg.yield %51 : i8
        } -> tensor<4x?xi8>
        iree_tensor_ext.dispatch.tensor.store %32, %25, offsets = [0, 0], sizes = [4, %23], strides = [1, 1] : tensor<4x?xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x?xi8>>{%23}
        return
      }
    }
  }
}
