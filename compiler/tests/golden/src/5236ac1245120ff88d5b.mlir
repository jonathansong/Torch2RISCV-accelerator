hal.executable public @main$async_dispatch_25 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_25_elementwise_2048_f32xf32xi8 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_25_elementwise_2048_f32xf32xi8() {
        %cst = arith.constant 1.270000e+02 : f32
        %cst_0 = arith.constant -1.270000e+02 : f32
        %cst_1 = arith.constant -3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 0.000000e+00 : f32
        %cst_6 = arith.constant 1.000000e+00 : f32
        %cst_7 = arith.constant 0.00787401571 : f32
        %c13376 = arith.constant 13376 : index
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int 
            %2[<umin = 5184, umax = 5184, udiv = 5184>, <umin = 64, umax = 64, udiv = 64>], 
            %3[<umin = 5120, umax = 5120, udiv = 5120>, <umin = 0, umax = 0>]
          : index, index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xf32>>
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %7 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c13376) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048xi8>>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0], sizes = [2048], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xf32>> -> tensor<2048xf32>
        %9 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %10 = tensor.empty() : tensor<2048xi8>
        %11 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%8, %9 : tensor<2048xf32>, tensor<f32>) outs(%10 : tensor<2048xi8>) {
        ^bb0(%in: f32, %in_8: f32, %out: i8):
          %12 = arith.mulf %in_8, %cst_7 : f32
          %13 = arith.divf %cst_6, %12 : f32
          %14 = arith.mulf %in, %13 : f32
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
        } -> tensor<2048xi8>
        iree_tensor_ext.dispatch.tensor.store %11, %7, offsets = [0], sizes = [2048], strides = [1] : tensor<2048xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048xi8>>
        return
      }
    }
  }
}
