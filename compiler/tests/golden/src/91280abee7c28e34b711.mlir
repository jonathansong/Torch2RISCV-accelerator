hal.executable public @prefill$async_dispatch_143 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_143_elementwise_16x3072_f32xf32xi8 ordinal(0) layout(#hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_143_elementwise_16x3072_f32xf32xi8() {
        %cst = arith.constant 1.270000e+02 : f32
        %cst_0 = arith.constant -1.270000e+02 : f32
        %cst_1 = arith.constant -3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 0.000000e+00 : f32
        %cst_6 = arith.constant 1.000000e+00 : f32
        %c65536 = arith.constant 65536 : index
        %c65600 = arith.constant 65600 : index
        %0 = hal.interface.constant.load layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = arith.index_castui %0 : i32 to index
        %2 = util.assume.int %1[<umin = 345152, umax = 345152, udiv = 345152>, <umin = 344128, umax = 344128, udiv = 344128>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 344128, umax = 344128, udiv = 344128>] : index
        %3 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x3072xf32>>
        %4 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c65536) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>
        %5 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c65600) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x3072xi8>>
        %6 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [16, 3072], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x3072xf32>> -> tensor<16x3072xf32>
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>> -> tensor<16xf32>
        %8 = tensor.empty() : tensor<16x3072xi8>
        %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%6, %7 : tensor<16x3072xf32>, tensor<16xf32>) outs(%8 : tensor<16x3072xi8>) {
        ^bb0(%in: f32, %in_7: f32, %out: i8):
          %10 = arith.divf %cst_6, %in_7 : f32
          %11 = arith.mulf %in, %10 : f32
          %12 = arith.cmpf une, %11, %11 : f32
          %13 = arith.select %12, %cst_5, %11 : f32
          %14 = arith.cmpf oeq, %13, %cst_4 : f32
          %15 = arith.select %14, %cst_3, %13 : f32
          %16 = arith.cmpf oeq, %15, %cst_2 : f32
          %17 = arith.select %16, %cst_1, %15 : f32
          %18 = math.roundeven %17 : f32
          %19 = arith.cmpf ult, %18, %cst_0 : f32
          %20 = arith.select %19, %cst_0, %18 : f32
          %21 = arith.cmpf ugt, %20, %cst : f32
          %22 = arith.select %21, %cst, %20 : f32
          %23 = arith.fptosi %22 : f32 to i8
          linalg.yield %23 : i8
        } -> tensor<16x3072xi8>
        iree_tensor_ext.dispatch.tensor.store %9, %5, offsets = [0, 0], sizes = [16, 3072], strides = [1, 1] : tensor<16x3072xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x3072xi8>>
        return
      }
    }
  }
}
