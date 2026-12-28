hal.executable public @main$async_dispatch_42 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 8 : i64, dyn_fields = 2 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_42_elementwise_1536_f32xf32xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_42_elementwise_1536_f32xf32xi32() {
        %cst = arith.constant 1.270000e+02 : f32
        %cst_0 = arith.constant -1.270000e+02 : f32
        %cst_1 = arith.constant -3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 1.000000e+00 : f32
        %cst_6 = arith.constant 0.000000e+00 : f32
        %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = arith.index_castui %0 : i32 to index
        %4 = arith.index_castui %1 : i32 to index
        %5 = arith.index_castui %2 : i32 to index
        %6:3 = util.assume.int 
            %3[<umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 25408, umax = 25408, udiv = 25408>, <umin = 13184, umax = 13184, udiv = 13184>], 
            %4[<umin = 3968, umax = 3968, udiv = 3968>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 2368, umax = 2368, udiv = 2368>], 
            %5[<umin = 19264, umax = 19264, udiv = 19264>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 2432, umax = 2432, udiv = 2432>]
          : index, index, index
        %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1536xf32>>
        %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1536xi32>>
        %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0], sizes = [1536], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1536xf32>> -> tensor<1536xf32>
        %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %12 = tensor.empty() : tensor<1536xi32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%10, %11 : tensor<1536xf32>, tensor<f32>) outs(%12 : tensor<1536xi32>) {
        ^bb0(%in: f32, %in_7: f32, %out: i32):
          %14 = arith.divf %cst_5, %in_7 : f32
          %15 = arith.mulf %in, %14 : f32
          %16 = arith.cmpf une, %15, %15 : f32
          %17 = arith.select %16, %cst_6, %15 : f32
          %18 = arith.cmpf oeq, %17, %cst_4 : f32
          %19 = arith.select %18, %cst_3, %17 : f32
          %20 = arith.cmpf oeq, %19, %cst_2 : f32
          %21 = arith.select %20, %cst_1, %19 : f32
          %22 = math.roundeven %21 : f32
          %23 = arith.cmpf ult, %22, %cst_0 : f32
          %24 = arith.select %23, %cst_0, %22 : f32
          %25 = arith.cmpf ugt, %24, %cst : f32
          %26 = arith.select %25, %cst, %24 : f32
          %27 = arith.fptosi %26 : f32 to i8
          %28 = arith.extsi %27 : i8 to i32
          linalg.yield %28 : i32
        } -> tensor<1536xi32>
        iree_tensor_ext.dispatch.tensor.store %13, %9, offsets = [0], sizes = [1536], strides = [1] : tensor<1536xi32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1536xi32>>
        return
      }
    }
  }
}
