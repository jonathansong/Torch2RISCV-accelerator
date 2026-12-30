hal.executable public @prefill$async_dispatch_166 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_166_scatter_3264x16xi8_dispatch_tensor_store ordinal(0) layout(#hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_166_scatter_3264x16xi8_dispatch_tensor_store() {
        %c272_i64 = arith.constant 272 : i64
        %cst = arith.constant 1.270000e+02 : f32
        %cst_0 = arith.constant -1.270000e+02 : f32
        %cst_1 = arith.constant -3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 0.000000e+00 : f32
        %cst_6 = arith.constant 42.8942146 : f32
        %c0 = arith.constant 0 : index
        %c108096 = arith.constant 108096 : index
        %0 = hal.interface.constant.load layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(0) : i32
        %1 = arith.index_castui %0 : i32 to index
        %2 = util.assume.int %1[<umin = 307200, umax = 307200, udiv = 307200>, <umin = 307200, umax = 307200, udiv = 307200>, <umin = 522240, umax = 522240, udiv = 522240>, <umin = 522240, umax = 522240, udiv = 522240>] : index
        %3 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>>
        %4 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(1) alignment(64) offset(%c108096) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x12x16xf32>>
        %5 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(2) alignment(64) offset(%2) flags("None") : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<3264x16xi8>>
        %6 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [3264, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<3264x16xi8>> -> tensor<3264x16xi8>
        %7 = tensor.empty() : tensor<12xi64>
        %8 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [14], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %9 = tensor.empty() : tensor<12x16xi8>
        %10 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 14, 0, 0], sizes = [1, 1, 12, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x12x16xf32>> -> tensor<12x16xf32>
        %11 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%8 : tensor<i64>) outs(%7 : tensor<12xi64>) {
        ^bb0(%in: i64, %out: i64):
          %14 = linalg.index 0 : index
          %15 = arith.index_cast %14 : index to i64
          %16 = arith.muli %15, %c272_i64 : i64
          %17 = arith.addi %16, %in : i64
          linalg.yield %17 : i64
        } -> tensor<12xi64>
        %12 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%10 : tensor<12x16xf32>) outs(%9 : tensor<12x16xi8>) {
        ^bb0(%in: f32, %out: i8):
          %14 = arith.mulf %in, %cst_6 : f32
          %15 = arith.cmpf une, %14, %14 : f32
          %16 = arith.select %15, %cst_5, %14 : f32
          %17 = arith.cmpf oeq, %16, %cst_4 : f32
          %18 = arith.select %17, %cst_3, %16 : f32
          %19 = arith.cmpf oeq, %18, %cst_2 : f32
          %20 = arith.select %19, %cst_1, %18 : f32
          %21 = math.roundeven %20 : f32
          %22 = arith.cmpf ult, %21, %cst_0 : f32
          %23 = arith.select %22, %cst_0, %21 : f32
          %24 = arith.cmpf ugt, %23, %cst : f32
          %25 = arith.select %24, %cst, %23 : f32
          %26 = arith.fptosi %25 : f32 to i8
          linalg.yield %26 : i8
        } -> tensor<12x16xi8>
        %13 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true) ins(%12, %11 : tensor<12x16xi8>, tensor<12xi64>) outs(%6 : tensor<3264x16xi8>) {
        ^bb0(%arg0: i8, %arg1: i8):
          iree_linalg_ext.yield %arg0 : i8
        } -> tensor<3264x16xi8>
        iree_tensor_ext.dispatch.tensor.store %13, %5, offsets = [0, 0], sizes = [3264, 16], strides = [1, 1] : tensor<3264x16xi8> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<3264x16xi8>>
        return
      }
    }
  }
}
