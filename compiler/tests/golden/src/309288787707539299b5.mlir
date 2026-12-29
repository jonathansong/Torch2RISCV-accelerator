hal.executable public @prefill$async_dispatch_20 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_20_elementwise_16x640_f32xf32xi8 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_20_elementwise_16x640_f32xf32xi8() {
        %cst = arith.constant 1.270000e+02 : f32
        %cst_0 = arith.constant -1.270000e+02 : f32
        %cst_1 = arith.constant -3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 0.000000e+00 : f32
        %cst_6 = arith.constant 1.000000e+00 : f32
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int 
            %2[<umin = 81920, umax = 81920, udiv = 81920>, <umin = 40000, umax = 40000, udiv = 40000>, <umin = 175104, umax = 175104, udiv = 175104>, <umin = 64, umax = 64, udiv = 64>, <umin = 81920, umax = 81920, udiv = 81920>, <umin = 40000, umax = 40000, udiv = 40000>, <umin = 175104, umax = 175104, udiv = 175104>, <umin = 64, umax = 64, udiv = 64>], 
            %3[<umin = 64, umax = 64, udiv = 64>, <umin = 9472, umax = 9472, udiv = 9472>, <umin = 9472, umax = 9472, udiv = 9472>, <umin = 41024, umax = 41024, udiv = 41024>, <umin = 64, umax = 64, udiv = 64>, <umin = 9472, umax = 9472, udiv = 9472>, <umin = 9472, umax = 9472, udiv = 9472>, <umin = 41024, umax = 41024, udiv = 41024>]
          : index, index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x640xf32>>
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>
        %7 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x640xi8>>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [16, 640], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x640xf32>> -> tensor<16x640xf32>
        %9 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>> -> tensor<16xf32>
        %10 = tensor.empty() : tensor<16x640xi8>
        %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%8, %9 : tensor<16x640xf32>, tensor<16xf32>) outs(%10 : tensor<16x640xi8>) {
        ^bb0(%in: f32, %in_7: f32, %out: i8):
          %12 = arith.divf %cst_6, %in_7 : f32
          %13 = arith.mulf %in, %12 : f32
          %14 = arith.cmpf une, %13, %13 : f32
          %15 = arith.select %14, %cst_5, %13 : f32
          %16 = arith.cmpf oeq, %15, %cst_4 : f32
          %17 = arith.select %16, %cst_3, %15 : f32
          %18 = arith.cmpf oeq, %17, %cst_2 : f32
          %19 = arith.select %18, %cst_1, %17 : f32
          %20 = math.roundeven %19 : f32
          %21 = arith.cmpf ult, %20, %cst_0 : f32
          %22 = arith.select %21, %cst_0, %20 : f32
          %23 = arith.cmpf ugt, %22, %cst : f32
          %24 = arith.select %23, %cst, %22 : f32
          %25 = arith.fptosi %24 : f32 to i8
          linalg.yield %25 : i8
        } -> tensor<16x640xi8>
        iree_tensor_ext.dispatch.tensor.store %11, %7, offsets = [0, 0], sizes = [16, 640], strides = [1, 1] : tensor<16x640xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x640xi8>>
        return
      }
    }
  }
}
