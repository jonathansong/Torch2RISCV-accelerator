hal.executable public @main$async_dispatch_10 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_10_elementwise_8x64_f32xf32xf32xf32xi8 ordinal(0) layout(#hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_10_elementwise_8x64_f32xf32xf32xf32xi8() {
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %cst = arith.constant 1.270000e+02 : f32
        %cst_0 = arith.constant -1.270000e+02 : f32
        %cst_1 = arith.constant -3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 0.000000e+00 : f32
        %c8 = arith.constant 8 : index
        %c0 = arith.constant 0 : index
        %c9792 = arith.constant 9792 : index
        %c4096 = arith.constant 4096 : index
        %c4352 = arith.constant 4352 : index
        %c12352 = arith.constant 12352 : index
        %0 = hal.interface.constant.load layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = arith.index_castui %0 : i32 to index
        %2 = util.assume.int %1[<umin = 8377344, umax = 8377344, udiv = 8377344>, <umin = 8371200, umax = 8371200, udiv = 8371200>, <umin = 8365056, umax = 8365056, udiv = 8365056>, <umin = 8358912, umax = 8358912, udiv = 8358912>, <umin = 8352768, umax = 8352768, udiv = 8352768>, <umin = 8346624, umax = 8346624, udiv = 8346624>, <umin = 8340480, umax = 8340480, udiv = 8340480>, <umin = 8334336, umax = 8334336, udiv = 8334336>, <umin = 8328192, umax = 8328192, udiv = 8328192>, <umin = 8322048, umax = 8322048, udiv = 8322048>, <umin = 8315904, umax = 8315904, udiv = 8315904>, <umin = 8309760, umax = 8309760, udiv = 8309760>, <umin = 8303616, umax = 8303616, udiv = 8303616>, <umin = 8297472, umax = 8297472, udiv = 8297472>, <umin = 8291328, umax = 8291328, udiv = 8291328>, <umin = 8285184, umax = 8285184, udiv = 8285184>, <umin = 8279040, umax = 8279040, udiv = 8279040>, <umin = 8272896, umax = 8272896, udiv = 8272896>, <umin = 8266752, umax = 8266752, udiv = 8266752>, <umin = 8260608, umax = 8260608, udiv = 8260608>, <umin = 8254464, umax = 8254464, udiv = 8254464>, <umin = 8248320, umax = 8248320, udiv = 8248320>, <umin = 8242176, umax = 8242176, udiv = 8242176>, <umin = 8236032, umax = 8236032, udiv = 8236032>] : index
        %3 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c9792) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x8x1x32x2x1xf32>>
        %4 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c9792) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x64xf32>>
        %5 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4096) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %6 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4352) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %7 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x64xf32>>
        %8 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c12352) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8x64xi8>>
        %9 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0, 0, 0, 0, 0], sizes = [1, 8, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x8x1x32x2x1xf32>> -> tensor<1x8x1x32x2x1xf32>
        %10 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0], sizes = [8, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x64xf32>> -> tensor<8x64xf32>
        %11 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %12 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %13 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [8, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x64xf32>> -> tensor<8x64xf32>
        %14 = tensor.empty() : tensor<8x64xi8>
        %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%10, %11, %12, %13 : tensor<8x64xf32>, tensor<64xf32>, tensor<64xf32>, tensor<8x64xf32>) outs(%14 : tensor<8x64xi8>) {
        ^bb0(%in: f32, %in_6: f32, %in_7: f32, %in_8: f32, %out: i8):
          %16 = linalg.index 0 : index
          %17 = arith.remsi %16, %c8 : index
          %18 = linalg.index 1 : index
          %19 = arith.remsi %18, %c2 : index
          %20 = arith.divsi %18, %c2 : index
          %21 = arith.subi %c1, %19 : index
          %extracted = tensor.extract %9[%c0, %17, %c0, %20, %21, %c0] : tensor<1x8x1x32x2x1xf32>
          %22 = arith.negf %extracted : f32
          %23 = arith.cmpi eq, %21, %c1 : index
          %24 = arith.select %23, %22, %extracted : f32
          %25 = arith.mulf %24, %in_7 : f32
          %26 = arith.mulf %in, %in_6 : f32
          %27 = arith.addf %26, %25 : f32
          %28 = arith.mulf %27, %in_8 : f32
          %29 = arith.cmpf une, %28, %28 : f32
          %30 = arith.select %29, %cst_5, %28 : f32
          %31 = arith.cmpf oeq, %30, %cst_4 : f32
          %32 = arith.select %31, %cst_3, %30 : f32
          %33 = arith.cmpf oeq, %32, %cst_2 : f32
          %34 = arith.select %33, %cst_1, %32 : f32
          %35 = math.roundeven %34 : f32
          %36 = arith.cmpf ult, %35, %cst_0 : f32
          %37 = arith.select %36, %cst_0, %35 : f32
          %38 = arith.cmpf ugt, %37, %cst : f32
          %39 = arith.select %38, %cst, %37 : f32
          %40 = arith.fptosi %39 : f32 to i8
          linalg.yield %40 : i8
        } -> tensor<8x64xi8>
        iree_tensor_ext.dispatch.tensor.store %15, %8, offsets = [0, 0], sizes = [8, 64], strides = [1, 1] : tensor<8x64xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8x64xi8>>
        return
      }
    }
  }
}
