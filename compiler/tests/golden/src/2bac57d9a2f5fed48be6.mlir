hal.executable public @main$async_dispatch_19 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_19_matvec_like_96x16x576_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_19_matvec_like_96x16x576_i8xi8xi32() {
        %cst = arith.constant 1.270000e+02 : f32
        %cst_0 = arith.constant -1.270000e+02 : f32
        %cst_1 = arith.constant -3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 0.000000e+00 : f32
        %cst_6 = arith.constant 1.000000e+00 : f32
        %cst_7 = arith.constant 0.00787401571 : f32
        %c64 = arith.constant 64 : index
        %c0 = arith.constant 0 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = arith.index_castui %0 : i32 to index
        %5 = arith.index_castui %1 : i32 to index
        %6 = arith.index_castui %2 : i32 to index
        %7 = arith.index_castui %3 : i32 to index
        %8:4 = util.assume.int 
            %4[<umin = 953088, umax = 953088, udiv = 953088>, <umin = 940800, umax = 940800, udiv = 940800>, <umin = 928512, umax = 928512, udiv = 928512>, <umin = 916224, umax = 916224, udiv = 916224>, <umin = 903936, umax = 903936, udiv = 903936>, <umin = 891648, umax = 891648, udiv = 891648>, <umin = 879360, umax = 879360, udiv = 879360>, <umin = 867072, umax = 867072, udiv = 867072>, <umin = 854784, umax = 854784, udiv = 854784>, <umin = 842496, umax = 842496, udiv = 842496>, <umin = 830208, umax = 830208, udiv = 830208>, <umin = 817920, umax = 817920, udiv = 817920>, <umin = 805632, umax = 805632, udiv = 805632>, <umin = 793344, umax = 793344, udiv = 793344>, <umin = 781056, umax = 781056, udiv = 781056>, <umin = 768768, umax = 768768, udiv = 768768>, <umin = 756480, umax = 756480, udiv = 756480>, <umin = 744192, umax = 744192, udiv = 744192>, <umin = 731904, umax = 731904, udiv = 731904>, <umin = 719616, umax = 719616, udiv = 719616>, <umin = 707328, umax = 707328, udiv = 707328>, <umin = 695040, umax = 695040, udiv = 695040>, <umin = 682752, umax = 682752, udiv = 682752>, <umin = 670464, umax = 670464, udiv = 670464>, <umin = 658176, umax = 658176, udiv = 658176>, <umin = 645888, umax = 645888, udiv = 645888>, <umin = 633600, umax = 633600, udiv = 633600>, <umin = 621312, umax = 621312, udiv = 621312>, <umin = 609024, umax = 609024, udiv = 609024>, <umin = 596736, umax = 596736, udiv = 596736>], 
            %5[<umin = 946944, umax = 946944, udiv = 946944>, <umin = 934656, umax = 934656, udiv = 934656>, <umin = 922368, umax = 922368, udiv = 922368>, <umin = 910080, umax = 910080, udiv = 910080>, <umin = 897792, umax = 897792, udiv = 897792>, <umin = 885504, umax = 885504, udiv = 885504>, <umin = 873216, umax = 873216, udiv = 873216>, <umin = 860928, umax = 860928, udiv = 860928>, <umin = 848640, umax = 848640, udiv = 848640>, <umin = 836352, umax = 836352, udiv = 836352>, <umin = 824064, umax = 824064, udiv = 824064>, <umin = 811776, umax = 811776, udiv = 811776>, <umin = 799488, umax = 799488, udiv = 799488>, <umin = 787200, umax = 787200, udiv = 787200>, <umin = 774912, umax = 774912, udiv = 774912>, <umin = 762624, umax = 762624, udiv = 762624>, <umin = 750336, umax = 750336, udiv = 750336>, <umin = 738048, umax = 738048, udiv = 738048>, <umin = 725760, umax = 725760, udiv = 725760>, <umin = 713472, umax = 713472, udiv = 713472>, <umin = 701184, umax = 701184, udiv = 701184>, <umin = 688896, umax = 688896, udiv = 688896>, <umin = 676608, umax = 676608, udiv = 676608>, <umin = 664320, umax = 664320, udiv = 664320>, <umin = 652032, umax = 652032, udiv = 652032>, <umin = 639744, umax = 639744, udiv = 639744>, <umin = 627456, umax = 627456, udiv = 627456>, <umin = 615168, umax = 615168, udiv = 615168>, <umin = 602880, umax = 602880, udiv = 602880>, <umin = 590592, umax = 590592, udiv = 590592>], 
            %6[<umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 3008, umax = 3008, udiv = 3008>], 
            %7[<umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 2176, umax = 2176, udiv = 2176>, <umin = 640, umax = 640, udiv = 640>]
          : index, index, index, index
        %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c64) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xi8>>
        %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<96x576x16xi8>>
        %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<96x576x16xi8>>
        %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%8#0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1536xf32>>
        %13 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %14 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%8#1) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1536xf32>>
        %15 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%8#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1536xi8>>
        %16 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %17 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0], sizes = [576], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xi8>> -> tensor<576xi8>
        %18 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0, 0], sizes = [96, 576, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<96x576x16xi8>> -> tensor<96x576x16xi8>
        %19 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0, 0], sizes = [96, 576, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<96x576x16xi8>> -> tensor<96x576x16xi8>
        %20 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0], sizes = [1536], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1536xf32>> -> tensor<1536xf32>
        %21 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %22 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0], sizes = [1536], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1536xf32>> -> tensor<1536xf32>
        %23 = tensor.empty() : tensor<1536xi8>
        %24 = tensor.empty() : tensor<f32>
        %25 = tensor.empty() : tensor<1536xf32>
        %26 = tensor.empty() : tensor<96x16xi32>
        %27 = linalg.fill ins(%cst_2 : f32) outs(%24 : tensor<f32>) -> tensor<f32>
        %28 = linalg.fill ins(%c0_i32 : i32) outs(%26 : tensor<96x16xi32>) -> tensor<96x16xi32>
        %29 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%17, %18 : tensor<576xi8>, tensor<96x576x16xi8>) outs(%28 : tensor<96x16xi32>) {
        ^bb0(%in: i8, %in_9: i8, %out: i32):
          %34 = arith.extsi %in : i8 to i32
          %35 = arith.extsi %in_9 : i8 to i32
          %36 = arith.muli %34, %35 : i32
          %37 = arith.addi %out, %36 : i32
          linalg.yield %37 : i32
        } -> tensor<96x16xi32>
        %collapsed = tensor.collapse_shape %29 [[0, 1]] : tensor<96x16xi32> into tensor<1536xi32>
        %30 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%17, %19 : tensor<576xi8>, tensor<96x576x16xi8>) outs(%28 : tensor<96x16xi32>) {
        ^bb0(%in: i8, %in_9: i8, %out: i32):
          %34 = arith.extsi %in : i8 to i32
          %35 = arith.extsi %in_9 : i8 to i32
          %36 = arith.muli %34, %35 : i32
          %37 = arith.addi %out, %36 : i32
          linalg.yield %37 : i32
        } -> tensor<96x16xi32>
        %collapsed_8 = tensor.collapse_shape %30 [[0, 1]] : tensor<96x16xi32> into tensor<1536xi32>
        %31 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed, %20, %21, %collapsed_8, %22 : tensor<1536xi32>, tensor<1536xf32>, tensor<f32>, tensor<1536xi32>, tensor<1536xf32>) outs(%25 : tensor<1536xf32>) {
        ^bb0(%in: i32, %in_9: f32, %in_10: f32, %in_11: i32, %in_12: f32, %out: f32):
          %34 = arith.sitofp %in : i32 to f32
          %35 = arith.mulf %34, %in_9 : f32
          %36 = arith.mulf %in_10, %cst_7 : f32
          %37 = arith.mulf %35, %36 : f32
          %38 = arith.negf %37 : f32
          %39 = math.exp %38 : f32
          %40 = arith.addf %39, %cst_6 : f32
          %41 = arith.divf %cst_6, %40 : f32
          %42 = arith.sitofp %in_11 : i32 to f32
          %43 = arith.mulf %42, %in_12 : f32
          %44 = arith.mulf %43, %36 : f32
          %45 = arith.mulf %41, %37 : f32
          %46 = arith.mulf %45, %44 : f32
          linalg.yield %46 : f32
        } -> tensor<1536xf32>
        %32 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%31 : tensor<1536xf32>) outs(%27 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %34 = math.absf %in : f32
          %35 = arith.maximumf %34, %out : f32
          linalg.yield %35 : f32
        } -> tensor<f32>
        %33 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%31, %32 : tensor<1536xf32>, tensor<f32>) outs(%23 : tensor<1536xi8>) {
        ^bb0(%in: f32, %in_9: f32, %out: i8):
          %34 = arith.mulf %in_9, %cst_7 : f32
          %35 = arith.divf %cst_6, %34 : f32
          %36 = arith.mulf %in, %35 : f32
          %37 = arith.cmpf une, %36, %36 : f32
          %38 = arith.select %37, %cst_5, %36 : f32
          %39 = arith.cmpf oeq, %38, %cst_4 : f32
          %40 = arith.select %39, %cst_3, %38 : f32
          %41 = arith.cmpf oeq, %40, %cst_2 : f32
          %42 = arith.select %41, %cst_1, %40 : f32
          %43 = math.roundeven %42 : f32
          %44 = arith.cmpf ult, %43, %cst_0 : f32
          %45 = arith.select %44, %cst_0, %43 : f32
          %46 = arith.cmpf ugt, %45, %cst : f32
          %47 = arith.select %46, %cst, %45 : f32
          %48 = arith.fptosi %47 : f32 to i8
          linalg.yield %48 : i8
        } -> tensor<1536xi8>
        iree_tensor_ext.dispatch.tensor.store %33, %15, offsets = [0], sizes = [1536], strides = [1] : tensor<1536xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1536xi8>>
        iree_tensor_ext.dispatch.tensor.store %32, %16, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        return
      }
    }
  }
}
