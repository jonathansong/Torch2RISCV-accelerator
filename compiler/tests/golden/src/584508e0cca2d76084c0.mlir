hal.executable public @main$async_dispatch_32 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_32_matvec_like_192x16x1024_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_32_matvec_like_192x16x1024_i8xi8xi32() {
        %cst = arith.constant 1.000000e+00 : f32
        %cst_0 = arith.constant 0.00787401571 : f32
        %c0 = arith.constant 0 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = arith.index_castui %0 : i32 to index
        %7 = arith.index_castui %1 : i32 to index
        %8 = arith.index_castui %2 : i32 to index
        %9 = arith.index_castui %3 : i32 to index
        %10 = arith.index_castui %4 : i32 to index
        %11 = arith.index_castui %5 : i32 to index
        %12:6 = util.assume.int 
            %6[<umin = 9280, umax = 9280, udiv = 9280>, <umin = 8256, umax = 8256, udiv = 8256>], 
            %7[<umin = 5120, umax = 5120, udiv = 5120>, <umin = 0, umax = 0>], 
            %8[<umin = 10304, umax = 10304, udiv = 10304>, <umin = 9280, umax = 9280, udiv = 9280>], 
            %9[<umin = 701952, umax = 701952, udiv = 701952>, <umin = 660992, umax = 660992, udiv = 660992>], 
            %10[<umin = 689664, umax = 689664, udiv = 689664>, <umin = 648704, umax = 648704, udiv = 648704>], 
            %11[<umin = 22592, umax = 22592, udiv = 22592>, <umin = 21568, umax = 21568, udiv = 21568>]
          : index, index, index, index, index, index
        %13 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>>
        %14 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x1024x16xi8>>
        %15 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%12#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x16xf32>>
        %16 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %17 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x16xi32>>
        %18 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%12#4) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x16xf32>>
        %19 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%12#5) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<192x16xf32>>
        %20 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>> -> tensor<1024xi8>
        %21 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0, 0, 0], sizes = [192, 1024, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x1024x16xi8>> -> tensor<192x1024x16xi8>
        %22 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [0, 0], sizes = [192, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x16xf32>> -> tensor<192x16xf32>
        %23 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %24 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [0, 0], sizes = [192, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x16xi32>> -> tensor<192x16xi32>
        %25 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [0, 0], sizes = [192, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x16xf32>> -> tensor<192x16xf32>
        %26 = tensor.empty() : tensor<192x16xf32>
        %27 = tensor.empty() : tensor<192x16xi32>
        %28 = linalg.fill ins(%c0_i32 : i32) outs(%27 : tensor<192x16xi32>) -> tensor<192x16xi32>
        %29 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%20, %21 : tensor<1024xi8>, tensor<192x1024x16xi8>) outs(%28 : tensor<192x16xi32>) {
        ^bb0(%in: i8, %in_1: i8, %out: i32):
          %31 = arith.extsi %in : i8 to i32
          %32 = arith.extsi %in_1 : i8 to i32
          %33 = arith.muli %31, %32 : i32
          %34 = arith.addi %out, %33 : i32
          linalg.yield %34 : i32
        } -> tensor<192x16xi32>
        %30 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%29, %22, %23, %24, %25 : tensor<192x16xi32>, tensor<192x16xf32>, tensor<f32>, tensor<192x16xi32>, tensor<192x16xf32>) outs(%26 : tensor<192x16xf32>) {
        ^bb0(%in: i32, %in_1: f32, %in_2: f32, %in_3: i32, %in_4: f32, %out: f32):
          %31 = arith.sitofp %in : i32 to f32
          %32 = arith.mulf %31, %in_1 : f32
          %33 = arith.mulf %in_2, %cst_0 : f32
          %34 = arith.mulf %32, %33 : f32
          %35 = arith.negf %34 : f32
          %36 = math.exp %35 : f32
          %37 = arith.addf %36, %cst : f32
          %38 = arith.divf %cst, %37 : f32
          %39 = arith.sitofp %in_3 : i32 to f32
          %40 = arith.mulf %39, %in_4 : f32
          %41 = arith.mulf %40, %33 : f32
          %42 = arith.mulf %38, %34 : f32
          %43 = arith.mulf %42, %41 : f32
          linalg.yield %43 : f32
        } -> tensor<192x16xf32>
        iree_tensor_ext.dispatch.tensor.store %30, %19, offsets = [0, 0], sizes = [192, 16], strides = [1, 1] : tensor<192x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<192x16xf32>>
        return
      }
    }
  }
}
