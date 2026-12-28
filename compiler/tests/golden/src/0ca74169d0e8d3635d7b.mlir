hal.executable public @main$async_dispatch_9 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_9_matvec_like_12x16x576_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_9_matvec_like_12x16x576_i8xi8xi32() {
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
            %5[<umin = 5184, umax = 5184, udiv = 5184>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>], 
            %6[<umin = 2816, umax = 2816, udiv = 2816>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>], 
            %7[<umin = 589056, umax = 589056, udiv = 589056>, <umin = 582912, umax = 582912, udiv = 582912>, <umin = 576768, umax = 576768, udiv = 576768>, <umin = 570624, umax = 570624, udiv = 570624>, <umin = 564480, umax = 564480, udiv = 564480>, <umin = 558336, umax = 558336, udiv = 558336>, <umin = 552192, umax = 552192, udiv = 552192>, <umin = 546048, umax = 546048, udiv = 546048>, <umin = 539904, umax = 539904, udiv = 539904>, <umin = 533760, umax = 533760, udiv = 533760>, <umin = 527616, umax = 527616, udiv = 527616>, <umin = 521472, umax = 521472, udiv = 521472>, <umin = 515328, umax = 515328, udiv = 515328>, <umin = 509184, umax = 509184, udiv = 509184>, <umin = 503040, umax = 503040, udiv = 503040>, <umin = 496896, umax = 496896, udiv = 496896>, <umin = 490752, umax = 490752, udiv = 490752>, <umin = 484608, umax = 484608, udiv = 484608>, <umin = 478464, umax = 478464, udiv = 478464>, <umin = 472320, umax = 472320, udiv = 472320>, <umin = 466176, umax = 466176, udiv = 466176>, <umin = 460032, umax = 460032, udiv = 460032>, <umin = 453888, umax = 453888, udiv = 453888>, <umin = 447744, umax = 447744, udiv = 447744>, <umin = 441600, umax = 441600, udiv = 441600>, <umin = 435456, umax = 435456, udiv = 435456>, <umin = 429312, umax = 429312, udiv = 429312>, <umin = 423168, umax = 423168, udiv = 423168>, <umin = 417024, umax = 417024, udiv = 417024>, <umin = 410880, umax = 410880, udiv = 410880>], 
            %8[<umin = 6528, umax = 6528, udiv = 6528>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>, <umin = 1408, umax = 1408, udiv = 1408>]
          : index, index, index, index
        %11 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xi8>>
        %12 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12x576x16xi8>>
        %13 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%10#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12x16xf32>>
        %14 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %15 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%10#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<12x16xi8>>
        %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0], sizes = [576], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xi8>> -> tensor<576xi8>
        %17 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0, 0], sizes = [12, 576, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12x576x16xi8>> -> tensor<12x576x16xi8>
        %18 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0, 0], sizes = [12, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12x16xf32>> -> tensor<12x16xf32>
        %19 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %20 = tensor.empty() : tensor<12x16xi8>
        %21 = tensor.empty() : tensor<12x16xi32>
        %22 = linalg.fill ins(%c0_i32 : i32) outs(%21 : tensor<12x16xi32>) -> tensor<12x16xi32>
        %23 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%16, %17 : tensor<576xi8>, tensor<12x576x16xi8>) outs(%22 : tensor<12x16xi32>) {
        ^bb0(%in: i8, %in_7: i8, %out: i32):
          %25 = arith.extsi %in : i8 to i32
          %26 = arith.extsi %in_7 : i8 to i32
          %27 = arith.muli %25, %26 : i32
          %28 = arith.addi %out, %27 : i32
          linalg.yield %28 : i32
        } -> tensor<12x16xi32>
        %24 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%23, %18, %19 : tensor<12x16xi32>, tensor<12x16xf32>, tensor<f32>) outs(%20 : tensor<12x16xi8>) {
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
        } -> tensor<12x16xi8>
        iree_tensor_ext.dispatch.tensor.store %24, %15, offsets = [0, 0], sizes = [12, 16], strides = [1, 1] : tensor<12x16xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<12x16xi8>>
        return
      }
    }
  }
}
