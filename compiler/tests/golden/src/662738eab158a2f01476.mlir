hal.executable public @main$async_dispatch_14 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_14_matvec_like_64x16x1024_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_14_matvec_like_64x16x1024_i8xi8xi32() {
        %cst = arith.constant 2.200000e-01 : f32
        %cst_0 = arith.constant 0.00787401571 : f32
        %c8832 = arith.constant 8832 : index
        %c0 = arith.constant 0 : index
        %c8768 = arith.constant 8768 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int 
            %2[<umin = 3832832, umax = 3832832, udiv = 3832832>, <umin = 3693568, umax = 3693568, udiv = 3693568>, <umin = 3554304, umax = 3554304, udiv = 3554304>, <umin = 3415040, umax = 3415040, udiv = 3415040>, <umin = 3275776, umax = 3275776, udiv = 3275776>, <umin = 3136512, umax = 3136512, udiv = 3136512>, <umin = 2997248, umax = 2997248, udiv = 2997248>, <umin = 2857984, umax = 2857984, udiv = 2857984>, <umin = 2718720, umax = 2718720, udiv = 2718720>, <umin = 2579456, umax = 2579456, udiv = 2579456>, <umin = 2440192, umax = 2440192, udiv = 2440192>, <umin = 2300928, umax = 2300928, udiv = 2300928>, <umin = 2161664, umax = 2161664, udiv = 2161664>, <umin = 2022400, umax = 2022400, udiv = 2022400>, <umin = 1883136, umax = 1883136, udiv = 1883136>, <umin = 1743872, umax = 1743872, udiv = 1743872>, <umin = 1604608, umax = 1604608, udiv = 1604608>, <umin = 1465344, umax = 1465344, udiv = 1465344>, <umin = 1326080, umax = 1326080, udiv = 1326080>, <umin = 1186816, umax = 1186816, udiv = 1186816>, <umin = 1047552, umax = 1047552, udiv = 1047552>, <umin = 908288, umax = 908288, udiv = 908288>, <umin = 769024, umax = 769024, udiv = 769024>, <umin = 629760, umax = 629760, udiv = 629760>], 
            %3[<umin = 4608, umax = 4608, udiv = 4608>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 4096, umax = 4096, udiv = 4096>]
          : index, index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c8832) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>>
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x1024x16xi8>>
        %7 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16xf32>>
        %8 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%4#0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16xf32>>
        %9 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c8768) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %10 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x16xf32>>
        %11 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>> -> tensor<1024xi8>
        %12 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0, 0, 0], sizes = [64, 1024, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x1024x16xi8>> -> tensor<64x1024x16xi8>
        %13 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [64, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16xf32>> -> tensor<64x16xf32>
        %14 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16xf32>> -> tensor<64x16xf32>
        %15 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %16 = tensor.empty() : tensor<64x16xf32>
        %17 = tensor.empty() : tensor<64x16xi32>
        %18 = linalg.fill ins(%c0_i32 : i32) outs(%17 : tensor<64x16xi32>) -> tensor<64x16xi32>
        %19 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%11, %12 : tensor<1024xi8>, tensor<64x1024x16xi8>) outs(%18 : tensor<64x16xi32>) {
        ^bb0(%in: i8, %in_1: i8, %out: i32):
          %21 = arith.extsi %in : i8 to i32
          %22 = arith.extsi %in_1 : i8 to i32
          %23 = arith.muli %21, %22 : i32
          %24 = arith.addi %out, %23 : i32
          linalg.yield %24 : i32
        } -> tensor<64x16xi32>
        %20 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%13, %19, %14, %15 : tensor<64x16xf32>, tensor<64x16xi32>, tensor<64x16xf32>, tensor<f32>) outs(%16 : tensor<64x16xf32>) {
        ^bb0(%in: f32, %in_1: i32, %in_2: f32, %in_3: f32, %out: f32):
          %21 = arith.sitofp %in_1 : i32 to f32
          %22 = arith.mulf %21, %in_2 : f32
          %23 = arith.mulf %in_3, %cst_0 : f32
          %24 = arith.mulf %22, %23 : f32
          %25 = arith.mulf %24, %cst : f32
          %26 = arith.addf %in, %25 : f32
          linalg.yield %26 : f32
        } -> tensor<64x16xf32>
        iree_tensor_ext.dispatch.tensor.store %20, %10, offsets = [0, 0], sizes = [64, 16], strides = [1, 1] : tensor<64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x16xf32>>
        return
      }
    }
  }
}
