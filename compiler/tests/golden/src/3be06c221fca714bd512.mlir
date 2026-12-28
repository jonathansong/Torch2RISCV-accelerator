hal.executable public @main$async_dispatch_14 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_14_matvec_like_128x16x2048_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_14_matvec_like_128x16x2048_i8xi8xi32() {
        %cst = arith.constant 0.00787401571 : f32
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
            %5[<umin = 17024, umax = 17024, udiv = 17024>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>], 
            %6[<umin = 0, umax = 0>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>, <umin = 25088, umax = 25088, udiv = 25088>], 
            %7[<umin = 16960, umax = 16960, udiv = 16960>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>], 
            %8[<umin = 1229824, umax = 1229824, udiv = 1229824>, <umin = 1209344, umax = 1209344, udiv = 1209344>, <umin = 1188864, umax = 1188864, udiv = 1188864>, <umin = 1168384, umax = 1168384, udiv = 1168384>, <umin = 1147904, umax = 1147904, udiv = 1147904>, <umin = 1127424, umax = 1127424, udiv = 1127424>, <umin = 1106944, umax = 1106944, udiv = 1106944>, <umin = 1086464, umax = 1086464, udiv = 1086464>, <umin = 1065984, umax = 1065984, udiv = 1065984>, <umin = 1045504, umax = 1045504, udiv = 1045504>, <umin = 1025024, umax = 1025024, udiv = 1025024>, <umin = 1004544, umax = 1004544, udiv = 1004544>, <umin = 984064, umax = 984064, udiv = 984064>, <umin = 963584, umax = 963584, udiv = 963584>, <umin = 943104, umax = 943104, udiv = 943104>, <umin = 922624, umax = 922624, udiv = 922624>], 
            %9[<umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 2176, umax = 2176, udiv = 2176>]
          : index, index, index, index, index
        %11 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xi8>>
        %12 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x2048x16xi8>>
        %13 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16xf32>>
        %14 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%10#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16xf32>>
        %15 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %16 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%10#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x16xf32>>
        %17 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0], sizes = [2048], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xi8>> -> tensor<2048xi8>
        %18 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0, 0], sizes = [128, 2048, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x2048x16xi8>> -> tensor<128x2048x16xi8>
        %19 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0, 0], sizes = [128, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16xf32>> -> tensor<128x16xf32>
        %20 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0, 0], sizes = [128, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16xf32>> -> tensor<128x16xf32>
        %21 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %22 = tensor.empty() : tensor<128x16xf32>
        %23 = tensor.empty() : tensor<128x16xi32>
        %24 = linalg.fill ins(%c0_i32 : i32) outs(%23 : tensor<128x16xi32>) -> tensor<128x16xi32>
        %25 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%17, %18 : tensor<2048xi8>, tensor<128x2048x16xi8>) outs(%24 : tensor<128x16xi32>) {
        ^bb0(%in: i8, %in_0: i8, %out: i32):
          %27 = arith.extsi %in : i8 to i32
          %28 = arith.extsi %in_0 : i8 to i32
          %29 = arith.muli %27, %28 : i32
          %30 = arith.addi %out, %29 : i32
          linalg.yield %30 : i32
        } -> tensor<128x16xi32>
        %26 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%19, %25, %20, %21 : tensor<128x16xf32>, tensor<128x16xi32>, tensor<128x16xf32>, tensor<f32>) outs(%22 : tensor<128x16xf32>) {
        ^bb0(%in: f32, %in_0: i32, %in_1: f32, %in_2: f32, %out: f32):
          %27 = arith.sitofp %in_0 : i32 to f32
          %28 = arith.mulf %27, %in_1 : f32
          %29 = arith.mulf %in_2, %cst : f32
          %30 = arith.mulf %28, %29 : f32
          %31 = arith.addf %in, %30 : f32
          linalg.yield %31 : f32
        } -> tensor<128x16xf32>
        iree_tensor_ext.dispatch.tensor.store %26, %16, offsets = [0, 0], sizes = [128, 16], strides = [1, 1] : tensor<128x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x16xf32>>
        return
      }
    }
  }
}
