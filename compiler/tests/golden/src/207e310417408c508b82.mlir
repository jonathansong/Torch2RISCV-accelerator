hal.executable public @main$async_dispatch_45 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_45_matvec_like_3072x16x576_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_45_matvec_like_3072x16x576_i8xi8xi32() {
        %cst = arith.constant 0.00787401571 : f32
        %c0 = arith.constant 0 : index
        %c16128 = arith.constant 16128 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int 
            %2[<umin = 2368, umax = 2368, udiv = 2368>, <umin = 128, umax = 128, udiv = 128>, <umin = 2368, umax = 2368, udiv = 2368>, <umin = 128, umax = 128, udiv = 128>], 
            %3[<umin = 0, umax = 0>, <umin = 64, umax = 64, udiv = 64>, <umin = 0, umax = 0>, <umin = 64, umax = 64, udiv = 64>]
          : index, index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xi8>>
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3072x576x16xi8>>
        %7 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c16128) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3072x16xf32>>
        %8 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %9 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3072x16xf32>>
        %10 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0], sizes = [576], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xi8>> -> tensor<576xi8>
        %11 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0, 0, 0], sizes = [3072, 576, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3072x576x16xi8>> -> tensor<3072x576x16xi8>
        %12 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [3072, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3072x16xf32>> -> tensor<3072x16xf32>
        %13 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %14 = tensor.empty() : tensor<3072x16xf32>
        %15 = tensor.empty() : tensor<3072x16xi32>
        %16 = linalg.fill ins(%c0_i32 : i32) outs(%15 : tensor<3072x16xi32>) -> tensor<3072x16xi32>
        %17 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<576xi8>, tensor<3072x576x16xi8>) outs(%16 : tensor<3072x16xi32>) {
        ^bb0(%in: i8, %in_0: i8, %out: i32):
          %19 = arith.extsi %in : i8 to i32
          %20 = arith.extsi %in_0 : i8 to i32
          %21 = arith.muli %19, %20 : i32
          %22 = arith.addi %out, %21 : i32
          linalg.yield %22 : i32
        } -> tensor<3072x16xi32>
        %18 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%17, %12, %13 : tensor<3072x16xi32>, tensor<3072x16xf32>, tensor<f32>) outs(%14 : tensor<3072x16xf32>) {
        ^bb0(%in: i32, %in_0: f32, %in_1: f32, %out: f32):
          %19 = arith.sitofp %in : i32 to f32
          %20 = arith.mulf %19, %in_0 : f32
          %21 = arith.mulf %in_1, %cst : f32
          %22 = arith.mulf %20, %21 : f32
          linalg.yield %22 : f32
        } -> tensor<3072x16xf32>
        iree_tensor_ext.dispatch.tensor.store %18, %9, offsets = [0, 0], sizes = [3072, 16], strides = [1, 1] : tensor<3072x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3072x16xf32>>
        return
      }
    }
  }
}
