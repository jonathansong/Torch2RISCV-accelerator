hal.executable public @main$async_dispatch_15 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_15_matvec_like_40x16x1024_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_15_matvec_like_40x16x1024_i8xi8xi32() {
        %cst = arith.constant 0.00787401571 : f32
        %c3712 = arith.constant 3712 : index
        %c3648 = arith.constant 3648 : index
        %c0 = arith.constant 0 : index
        %c4736 = arith.constant 4736 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = arith.index_castui %0 : i32 to index
        %2 = util.assume.int %1[<umin = 1087488, umax = 1087488, udiv = 1087488>, <umin = 1076224, umax = 1076224, udiv = 1076224>] : index
        %3 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c3712) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>>
        %4 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<40x1024x16xi8>>
        %5 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<40x16xf32>>
        %6 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c3648) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %7 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c4736) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<40x16xf32>>
        %8 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>> -> tensor<1024xi8>
        %9 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0, 0], sizes = [40, 1024, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<40x1024x16xi8>> -> tensor<40x1024x16xi8>
        %10 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [40, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<40x16xf32>> -> tensor<40x16xf32>
        %11 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %12 = tensor.empty() : tensor<40x16xf32>
        %13 = tensor.empty() : tensor<40x16xi32>
        %14 = linalg.fill ins(%c0_i32 : i32) outs(%13 : tensor<40x16xi32>) -> tensor<40x16xi32>
        %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%8, %9 : tensor<1024xi8>, tensor<40x1024x16xi8>) outs(%14 : tensor<40x16xi32>) {
        ^bb0(%in: i8, %in_0: i8, %out: i32):
          %17 = arith.extsi %in : i8 to i32
          %18 = arith.extsi %in_0 : i8 to i32
          %19 = arith.muli %17, %18 : i32
          %20 = arith.addi %out, %19 : i32
          linalg.yield %20 : i32
        } -> tensor<40x16xi32>
        %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15, %10, %11 : tensor<40x16xi32>, tensor<40x16xf32>, tensor<f32>) outs(%12 : tensor<40x16xf32>) {
        ^bb0(%in: i32, %in_0: f32, %in_1: f32, %out: f32):
          %17 = arith.sitofp %in : i32 to f32
          %18 = arith.mulf %17, %in_0 : f32
          %19 = arith.mulf %in_1, %cst : f32
          %20 = arith.mulf %18, %19 : f32
          linalg.yield %20 : f32
        } -> tensor<40x16xf32>
        iree_tensor_ext.dispatch.tensor.store %16, %7, offsets = [0, 0], sizes = [40, 16], strides = [1, 1] : tensor<40x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<40x16xf32>>
        return
      }
    }
  }
}
