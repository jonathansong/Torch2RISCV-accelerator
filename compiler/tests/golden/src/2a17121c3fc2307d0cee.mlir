hal.executable public @prefill$async_dispatch_260 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 1024 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_260_reduction_16x2048_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_260_reduction_16x2048_f32() {
        %cst = arith.constant 1.270000e+02 : f32
        %cst_0 = arith.constant -1.270000e+02 : f32
        %cst_1 = arith.constant -3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 0.000000e+00 : f32
        %cst_6 = arith.constant 1.000000e+00 : f32
        %cst_7 = arith.constant 0.00787401571 : f32
        %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = arith.index_castui %0 : i32 to index
        %4 = arith.index_castui %1 : i32 to index
        %5 = arith.index_castui %2 : i32 to index
        %6:3 = util.assume.int 
            %3[<umin = 345152, umax = 345152, udiv = 345152>, <umin = 410688, umax = 410688, udiv = 410688>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 410688, umax = 410688, udiv = 410688>], 
            %4[<umin = 131072, umax = 131072, udiv = 131072>, <umin = 0, umax = 0>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 0, umax = 0>], 
            %5[<umin = 146496, umax = 146496, udiv = 146496>, <umin = 64, umax = 64, udiv = 64>, <umin = 146496, umax = 146496, udiv = 146496>, <umin = 64, umax = 64, udiv = 64>]
          : index, index, index
        %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x2048xf32>>
        %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>
        %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x2048xi8>>
        %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [16, 2048], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x2048xf32>> -> tensor<16x2048xf32>
        %11 = tensor.empty() : tensor<16x2048xi8>
        %12 = tensor.empty() : tensor<16xf32>
        %13 = linalg.fill ins(%cst_2 : f32) outs(%12 : tensor<16xf32>) -> tensor<16xf32>
        %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%10 : tensor<16x2048xf32>) outs(%13 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %17 = math.absf %in : f32
          %18 = arith.maximumf %17, %out : f32
          linalg.yield %18 : f32
        } -> tensor<16xf32>
        %15 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%14 : tensor<16xf32>) outs(%12 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %17 = arith.mulf %in, %cst_7 : f32
          linalg.yield %17 : f32
        } -> tensor<16xf32>
        %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%10, %15 : tensor<16x2048xf32>, tensor<16xf32>) outs(%11 : tensor<16x2048xi8>) {
        ^bb0(%in: f32, %in_8: f32, %out: i8):
          %17 = arith.divf %cst_6, %in_8 : f32
          %18 = arith.mulf %in, %17 : f32
          %19 = arith.cmpf une, %18, %18 : f32
          %20 = arith.select %19, %cst_5, %18 : f32
          %21 = arith.cmpf oeq, %20, %cst_4 : f32
          %22 = arith.select %21, %cst_3, %20 : f32
          %23 = arith.cmpf oeq, %22, %cst_2 : f32
          %24 = arith.select %23, %cst_1, %22 : f32
          %25 = math.roundeven %24 : f32
          %26 = arith.cmpf ult, %25, %cst_0 : f32
          %27 = arith.select %26, %cst_0, %25 : f32
          %28 = arith.cmpf ugt, %27, %cst : f32
          %29 = arith.select %28, %cst, %27 : f32
          %30 = arith.fptosi %29 : f32 to i8
          linalg.yield %30 : i8
        } -> tensor<16x2048xi8>
        iree_tensor_ext.dispatch.tensor.store %15, %8, offsets = [0], sizes = [16], strides = [1] : tensor<16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>
        iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0], sizes = [16, 2048], strides = [1, 1] : tensor<16x2048xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x2048xi8>>
        return
      }
    }
  }
}
