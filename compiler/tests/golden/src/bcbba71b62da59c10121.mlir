hal.executable public @prefill$async_dispatch_185 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_185_scatter_132096x16xi8_dispatch_tensor_store ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_185_scatter_132096x16xi8_dispatch_tensor_store() {
        %cst = arith.constant 149.496353 : f32
        %cst_0 = arith.constant 0.000000e+00 : f32
        %cst_1 = arith.constant 0x7F800000 : f32
        %cst_2 = arith.constant 3.40282347E+38 : f32
        %cst_3 = arith.constant 0xFF800000 : f32
        %cst_4 = arith.constant -3.40282347E+38 : f32
        %cst_5 = arith.constant -1.270000e+02 : f32
        %cst_6 = arith.constant 1.270000e+02 : f32
        %c2064_i64 = arith.constant 2064 : i64
        %c0 = arith.constant 0 : index
        %c345152 = arith.constant 345152 : index
        %c10584064 = arith.constant 10584064 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>>
        %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(1) alignment(64) offset(%c345152) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x64x16xf32>>
        %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(2) alignment(64) offset(%c10584064) flags("None") : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<132096x16xi8>>
        %3 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [132096, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<132096x16xi8>> -> tensor<132096x16xi8>
        %4 = tensor.empty() : tensor<64xi64>
        %5 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [11], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %6 = tensor.empty() : tensor<64x16xi8>
        %7 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 11, 0, 0], sizes = [1, 1, 64, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x64x16xf32>> -> tensor<64x16xf32>
        %8 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%5 : tensor<i64>) outs(%4 : tensor<64xi64>) {
        ^bb0(%in: i64, %out: i64):
          %11 = linalg.index 0 : index
          %12 = arith.index_cast %11 : index to i64
          %13 = arith.muli %12, %c2064_i64 : i64
          %14 = arith.addi %13, %in : i64
          linalg.yield %14 : i64
        } -> tensor<64xi64>
        %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%7 : tensor<64x16xf32>) outs(%6 : tensor<64x16xi8>) {
        ^bb0(%in: f32, %out: i8):
          %11 = arith.mulf %in, %cst : f32
          %12 = arith.cmpf une, %11, %11 : f32
          %13 = arith.select %12, %cst_0, %11 : f32
          %14 = arith.cmpf oeq, %13, %cst_1 : f32
          %15 = arith.select %14, %cst_2, %13 : f32
          %16 = arith.cmpf oeq, %15, %cst_3 : f32
          %17 = arith.select %16, %cst_4, %15 : f32
          %18 = math.roundeven %17 : f32
          %19 = arith.cmpf ult, %18, %cst_5 : f32
          %20 = arith.select %19, %cst_5, %18 : f32
          %21 = arith.cmpf ugt, %20, %cst_6 : f32
          %22 = arith.select %21, %cst_6, %20 : f32
          %23 = arith.fptosi %22 : f32 to i8
          linalg.yield %23 : i8
        } -> tensor<64x16xi8>
        %10 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true) ins(%9, %8 : tensor<64x16xi8>, tensor<64xi64>) outs(%3 : tensor<132096x16xi8>) {
        ^bb0(%arg0: i8, %arg1: i8):
          iree_linalg_ext.yield %arg0 : i8
        } -> tensor<132096x16xi8>
        iree_tensor_ext.dispatch.tensor.store %10, %2, offsets = [0, 0], sizes = [132096, 16], strides = [1, 1] : tensor<132096x16xi8> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<132096x16xi8>>
        return
      }
    }
  }
}
