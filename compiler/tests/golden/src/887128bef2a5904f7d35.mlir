hal.executable public @main$async_dispatch_8 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_8_matvec_like_32x16x1024_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_8_matvec_like_32x16x1024_i8xi8xi32() {
        %cst = arith.constant 0.00787401571 : f32
        %c8768 = arith.constant 8768 : index
        %c4608 = arith.constant 4608 : index
        %c0 = arith.constant 0 : index
        %c9792 = arith.constant 9792 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = arith.index_castui %0 : i32 to index
        %2 = util.assume.int %1[<umin = 3838976, umax = 3838976, udiv = 3838976>, <umin = 3699712, umax = 3699712, udiv = 3699712>, <umin = 3560448, umax = 3560448, udiv = 3560448>, <umin = 3421184, umax = 3421184, udiv = 3421184>, <umin = 3281920, umax = 3281920, udiv = 3281920>, <umin = 3142656, umax = 3142656, udiv = 3142656>, <umin = 3003392, umax = 3003392, udiv = 3003392>, <umin = 2864128, umax = 2864128, udiv = 2864128>, <umin = 2724864, umax = 2724864, udiv = 2724864>, <umin = 2585600, umax = 2585600, udiv = 2585600>, <umin = 2446336, umax = 2446336, udiv = 2446336>, <umin = 2307072, umax = 2307072, udiv = 2307072>, <umin = 2167808, umax = 2167808, udiv = 2167808>, <umin = 2028544, umax = 2028544, udiv = 2028544>, <umin = 1889280, umax = 1889280, udiv = 1889280>, <umin = 1750016, umax = 1750016, udiv = 1750016>, <umin = 1610752, umax = 1610752, udiv = 1610752>, <umin = 1471488, umax = 1471488, udiv = 1471488>, <umin = 1332224, umax = 1332224, udiv = 1332224>, <umin = 1192960, umax = 1192960, udiv = 1192960>, <umin = 1053696, umax = 1053696, udiv = 1053696>, <umin = 914432, umax = 914432, udiv = 914432>, <umin = 775168, umax = 775168, udiv = 775168>, <umin = 635904, umax = 635904, udiv = 635904>] : index
        %3 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c8768) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>>
        %4 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024x16xi8>>
        %5 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x16xf32>>
        %6 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4608) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %7 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c9792) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x16xf32>>
        %8 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>> -> tensor<1024xi8>
        %9 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0, 0], sizes = [32, 1024, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %10 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [32, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x16xf32>> -> tensor<32x16xf32>
        %11 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %12 = tensor.empty() : tensor<32x16xf32>
        %13 = tensor.empty() : tensor<32x16xi32>
        %14 = linalg.fill ins(%c0_i32 : i32) outs(%13 : tensor<32x16xi32>) -> tensor<32x16xi32>
        %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%8, %9 : tensor<1024xi8>, tensor<32x1024x16xi8>) outs(%14 : tensor<32x16xi32>) {
        ^bb0(%in: i8, %in_0: i8, %out: i32):
          %17 = arith.extsi %in : i8 to i32
          %18 = arith.extsi %in_0 : i8 to i32
          %19 = arith.muli %17, %18 : i32
          %20 = arith.addi %out, %19 : i32
          linalg.yield %20 : i32
        } -> tensor<32x16xi32>
        %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15, %10, %11 : tensor<32x16xi32>, tensor<32x16xf32>, tensor<f32>) outs(%12 : tensor<32x16xf32>) {
        ^bb0(%in: i32, %in_0: f32, %in_1: f32, %out: f32):
          %17 = arith.sitofp %in : i32 to f32
          %18 = arith.mulf %17, %in_0 : f32
          %19 = arith.mulf %in_1, %cst : f32
          %20 = arith.mulf %18, %19 : f32
          linalg.yield %20 : f32
        } -> tensor<32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %16, %7, offsets = [0, 0], sizes = [32, 16], strides = [1, 1] : tensor<32x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x16xf32>>
        return
      }
    }
  }
}
