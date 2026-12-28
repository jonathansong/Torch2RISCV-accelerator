hal.executable public @main$async_dispatch_6 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_6_elementwise_576_f32xf32xi8 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_6_elementwise_576_f32xf32xi8() {
        %cst = arith.constant 1.270000e+02 : f32
        %cst_0 = arith.constant -1.270000e+02 : f32
        %cst_1 = arith.constant -3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 0.000000e+00 : f32
        %cst_6 = arith.constant 1.000000e+00 : f32
        %cst_7 = arith.constant 0.00787401571 : f32
        %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = arith.index_castui %0 : i32 to index
        %4 = arith.index_castui %1 : i32 to index
        %5 = arith.index_castui %2 : i32 to index
        %6:3 = util.assume.int 
            %3[<umin = 2880, umax = 2880, udiv = 2880>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 3008, umax = 3008, udiv = 3008>, <umin = 64, umax = 64, udiv = 64>, <umin = 128, umax = 128, udiv = 128>], 
            %4[<umin = 2816, umax = 2816, udiv = 2816>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 64, umax = 64, udiv = 64>], 
            %5[<umin = 5184, umax = 5184, udiv = 5184>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2432, umax = 2432, udiv = 2432>]
          : index, index, index
        %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xf32>>
        %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<576xi8>>
        %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0], sizes = [576], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xf32>> -> tensor<576xf32>
        %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %12 = tensor.empty() : tensor<576xi8>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%10, %11 : tensor<576xf32>, tensor<f32>) outs(%12 : tensor<576xi8>) {
        ^bb0(%in: f32, %in_8: f32, %out: i8):
          %14 = arith.mulf %in_8, %cst_7 : f32
          %15 = arith.divf %cst_6, %14 : f32
          %16 = arith.mulf %in, %15 : f32
          %17 = arith.cmpf une, %16, %16 : f32
          %18 = arith.select %17, %cst_5, %16 : f32
          %19 = arith.cmpf oeq, %18, %cst_4 : f32
          %20 = arith.select %19, %cst_3, %18 : f32
          %21 = arith.cmpf oeq, %20, %cst_2 : f32
          %22 = arith.select %21, %cst_1, %20 : f32
          %23 = math.roundeven %22 : f32
          %24 = arith.cmpf ult, %23, %cst_0 : f32
          %25 = arith.select %24, %cst_0, %23 : f32
          %26 = arith.cmpf ugt, %25, %cst : f32
          %27 = arith.select %26, %cst, %25 : f32
          %28 = arith.fptosi %27 : f32 to i8
          linalg.yield %28 : i8
        } -> tensor<576xi8>
        iree_tensor_ext.dispatch.tensor.store %13, %9, offsets = [0], sizes = [576], strides = [1] : tensor<576xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<576xi8>>
        return
      }
    }
  }
}
