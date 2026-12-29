hal.executable public @prefill$async_dispatch_141 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_141_matmul_like_16x192x16x1024_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_141_matmul_like_16x192x16x1024_i8xi8xi32() {
        %cst = arith.constant 1.000000e+00 : f32
        %c65536 = arith.constant 65536 : index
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
        %9 = arith.index_castui %4 : i32 to index
        %10:5 = util.assume.int 
            %5[<umin = 65600, umax = 65600, udiv = 65600>, <umin = 131136, umax = 131136, udiv = 131136>, <umin = 65600, umax = 65600, udiv = 65600>, <umin = 131136, umax = 131136, udiv = 131136>], 
            %6[<umin = 146432, umax = 146432, udiv = 146432>, <umin = 147520, umax = 147520, udiv = 147520>, <umin = 146432, umax = 146432, udiv = 146432>, <umin = 147520, umax = 147520, udiv = 147520>], 
            %7[<umin = 3482624, umax = 3482624, udiv = 3482624>, <umin = 3445760, umax = 3445760, udiv = 3445760>, <umin = 3482624, umax = 3482624, udiv = 3482624>, <umin = 3445760, umax = 3445760, udiv = 3445760>], 
            %8[<umin = 3470336, umax = 3470336, udiv = 3470336>, <umin = 3433472, umax = 3433472, udiv = 3433472>, <umin = 3470336, umax = 3470336, udiv = 3470336>, <umin = 3433472, umax = 3433472, udiv = 3433472>], 
            %9[<umin = 345152, umax = 345152, udiv = 345152>, <umin = 344128, umax = 344128, udiv = 344128>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 344128, umax = 344128, udiv = 344128>]
          : index, index, index, index, index
        %11 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x1024xi8>>
        %12 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x1024x16xi8>>
        %13 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%10#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x16xf32>>
        %14 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c65536) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>
        %15 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x192x16xi32>>
        %16 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%10#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x16xf32>>
        %17 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%10#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x192x16xf32>>
        %18 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [16, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x1024xi8>> -> tensor<16x1024xi8>
        %19 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0, 0], sizes = [192, 1024, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x1024x16xi8>> -> tensor<192x1024x16xi8>
        %20 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0, 0], sizes = [192, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x16xf32>> -> tensor<192x16xf32>
        %21 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>> -> tensor<16xf32>
        %22 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [0, 0, 0], sizes = [16, 192, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x192x16xi32>> -> tensor<16x192x16xi32>
        %23 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [0, 0], sizes = [192, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x16xf32>> -> tensor<192x16xf32>
        %24 = tensor.empty() : tensor<16x192x16xf32>
        %25 = tensor.empty() : tensor<16x192x16xi32>
        %26 = linalg.fill ins(%c0_i32 : i32) outs(%25 : tensor<16x192x16xi32>) -> tensor<16x192x16xi32>
        %27 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%18, %19 : tensor<16x1024xi8>, tensor<192x1024x16xi8>) outs(%26 : tensor<16x192x16xi32>) {
        ^bb0(%in: i8, %in_0: i8, %out: i32):
          %29 = arith.extsi %in : i8 to i32
          %30 = arith.extsi %in_0 : i8 to i32
          %31 = arith.muli %29, %30 : i32
          %32 = arith.addi %out, %31 : i32
          linalg.yield %32 : i32
        } -> tensor<16x192x16xi32>
        %28 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%27, %20, %21, %22, %23 : tensor<16x192x16xi32>, tensor<192x16xf32>, tensor<16xf32>, tensor<16x192x16xi32>, tensor<192x16xf32>) outs(%24 : tensor<16x192x16xf32>) {
        ^bb0(%in: i32, %in_0: f32, %in_1: f32, %in_2: i32, %in_3: f32, %out: f32):
          %29 = arith.sitofp %in : i32 to f32
          %30 = arith.mulf %29, %in_0 : f32
          %31 = arith.mulf %30, %in_1 : f32
          %32 = arith.negf %31 : f32
          %33 = math.exp %32 : f32
          %34 = arith.addf %33, %cst : f32
          %35 = arith.divf %cst, %34 : f32
          %36 = arith.sitofp %in_2 : i32 to f32
          %37 = arith.mulf %36, %in_3 : f32
          %38 = arith.mulf %37, %in_1 : f32
          %39 = arith.mulf %35, %31 : f32
          %40 = arith.mulf %39, %38 : f32
          linalg.yield %40 : f32
        } -> tensor<16x192x16xf32>
        iree_tensor_ext.dispatch.tensor.store %28, %17, offsets = [0, 0, 0], sizes = [16, 192, 16], strides = [1, 1, 1] : tensor<16x192x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x192x16xf32>>
        return
      }
    }
  }
}
