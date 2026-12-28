hal.executable public @main$async_dispatch_10 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_10_matvec_like_64x16x1024_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_10_matvec_like_64x16x1024_i8xi8xi32() {
        %cst = arith.constant 1.270000e+02 : f32
        %cst_0 = arith.constant -1.270000e+02 : f32
        %cst_1 = arith.constant -3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 0.000000e+00 : f32
        %cst_6 = arith.constant 0.00787401571 : f32
        %c0 = arith.constant 0 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = arith.index_castui %0 : i32 to index
        %6 = arith.index_castui %1 : i32 to index
        %7 = arith.index_castui %2 : i32 to index
        %8 = arith.index_castui %3 : i32 to index
        %9 = arith.bitcast %4 : i32 to f32
        %10:4 = util.assume.int 
            %5[<umin = 9280, umax = 9280, udiv = 9280>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>], 
            %6[<umin = 5120, umax = 5120, udiv = 5120>, <umin = 9216, umax = 9216, udiv = 9216>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>], 
            %7[<umin = 1521152, umax = 1521152, udiv = 1521152>, <umin = 1504768, umax = 1504768, udiv = 1504768>, <umin = 1488384, umax = 1488384, udiv = 1488384>, <umin = 1472000, umax = 1472000, udiv = 1472000>, <umin = 1455616, umax = 1455616, udiv = 1455616>, <umin = 1439232, umax = 1439232, udiv = 1439232>, <umin = 1422848, umax = 1422848, udiv = 1422848>, <umin = 1406464, umax = 1406464, udiv = 1406464>, <umin = 1390080, umax = 1390080, udiv = 1390080>, <umin = 1373696, umax = 1373696, udiv = 1373696>, <umin = 1357312, umax = 1357312, udiv = 1357312>, <umin = 1340928, umax = 1340928, udiv = 1340928>, <umin = 1324544, umax = 1324544, udiv = 1324544>, <umin = 1308160, umax = 1308160, udiv = 1308160>, <umin = 1291776, umax = 1291776, udiv = 1291776>, <umin = 1275392, umax = 1275392, udiv = 1275392>, <umin = 1259008, umax = 1259008, udiv = 1259008>, <umin = 1242624, umax = 1242624, udiv = 1242624>, <umin = 1226240, umax = 1226240, udiv = 1226240>, <umin = 1209856, umax = 1209856, udiv = 1209856>, <umin = 1193472, umax = 1193472, udiv = 1193472>, <umin = 1177088, umax = 1177088, udiv = 1177088>, <umin = 1160704, umax = 1160704, udiv = 1160704>, <umin = 1144320, umax = 1144320, udiv = 1144320>, <umin = 1127936, umax = 1127936, udiv = 1127936>, <umin = 1111552, umax = 1111552, udiv = 1111552>, <umin = 1095168, umax = 1095168, udiv = 1095168>, <umin = 1078784, umax = 1078784, udiv = 1078784>], 
            %8[<umin = 5184, umax = 5184, udiv = 5184>, <umin = 10304, umax = 10304, udiv = 10304>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>, <umin = 6208, umax = 6208, udiv = 6208>]
          : index, index, index, index
        %11 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>>
        %12 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x1024x16xi8>>
        %13 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%10#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16xf32>>
        %14 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %15 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%10#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x16xi8>>
        %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>> -> tensor<1024xi8>
        %17 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0, 0], sizes = [64, 1024, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x1024x16xi8>> -> tensor<64x1024x16xi8>
        %18 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0, 0], sizes = [64, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16xf32>> -> tensor<64x16xf32>
        %19 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %20 = tensor.empty() : tensor<64x16xi8>
        %21 = tensor.empty() : tensor<64x16xi32>
        %22 = linalg.fill ins(%c0_i32 : i32) outs(%21 : tensor<64x16xi32>) -> tensor<64x16xi32>
        %23 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%16, %17 : tensor<1024xi8>, tensor<64x1024x16xi8>) outs(%22 : tensor<64x16xi32>) {
        ^bb0(%in: i8, %in_7: i8, %out: i32):
          %25 = arith.extsi %in : i8 to i32
          %26 = arith.extsi %in_7 : i8 to i32
          %27 = arith.muli %25, %26 : i32
          %28 = arith.addi %out, %27 : i32
          linalg.yield %28 : i32
        } -> tensor<64x16xi32>
        %24 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%23, %18, %19 : tensor<64x16xi32>, tensor<64x16xf32>, tensor<f32>) outs(%20 : tensor<64x16xi8>) {
        ^bb0(%in: i32, %in_7: f32, %in_8: f32, %out: i8):
          %25 = arith.sitofp %in : i32 to f32
          %26 = arith.mulf %25, %in_7 : f32
          %27 = arith.mulf %in_8, %cst_6 : f32
          %28 = arith.mulf %26, %27 : f32
          %29 = arith.mulf %28, %9 : f32
          %30 = arith.cmpf une, %29, %29 : f32
          %31 = arith.select %30, %cst_5, %29 : f32
          %32 = arith.cmpf oeq, %31, %cst_4 : f32
          %33 = arith.select %32, %cst_3, %31 : f32
          %34 = arith.cmpf oeq, %33, %cst_2 : f32
          %35 = arith.select %34, %cst_1, %33 : f32
          %36 = math.roundeven %35 : f32
          %37 = arith.cmpf ult, %36, %cst_0 : f32
          %38 = arith.select %37, %cst_0, %36 : f32
          %39 = arith.cmpf ugt, %38, %cst : f32
          %40 = arith.select %39, %cst, %38 : f32
          %41 = arith.fptosi %40 : f32 to i8
          linalg.yield %41 : i8
        } -> tensor<64x16xi8>
        iree_tensor_ext.dispatch.tensor.store %24, %15, offsets = [0, 0], sizes = [64, 16], strides = [1, 1] : tensor<64x16xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x16xi8>>
        return
      }
    }
  }
}
