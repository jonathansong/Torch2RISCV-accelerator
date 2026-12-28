hal.executable public @main$async_dispatch_9 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_9_matvec_like_32x16x1024_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_9_matvec_like_32x16x1024_i8xi8xi32() {
        %cst = arith.constant 1.270000e+02 : f32
        %cst_0 = arith.constant -1.270000e+02 : f32
        %cst_1 = arith.constant -3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0x7F800000 : f32
        %cst_5 = arith.constant 0.000000e+00 : f32
        %cst_6 = arith.constant 0.00787401571 : f32
        %c8768 = arith.constant 8768 : index
        %c4608 = arith.constant 4608 : index
        %c0 = arith.constant 0 : index
        %c11840 = arith.constant 11840 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.bitcast %1 : i32 to f32
        %4 = util.assume.int %2[<umin = 3836928, umax = 3836928, udiv = 3836928>, <umin = 3697664, umax = 3697664, udiv = 3697664>, <umin = 3558400, umax = 3558400, udiv = 3558400>, <umin = 3419136, umax = 3419136, udiv = 3419136>, <umin = 3279872, umax = 3279872, udiv = 3279872>, <umin = 3140608, umax = 3140608, udiv = 3140608>, <umin = 3001344, umax = 3001344, udiv = 3001344>, <umin = 2862080, umax = 2862080, udiv = 2862080>, <umin = 2722816, umax = 2722816, udiv = 2722816>, <umin = 2583552, umax = 2583552, udiv = 2583552>, <umin = 2444288, umax = 2444288, udiv = 2444288>, <umin = 2305024, umax = 2305024, udiv = 2305024>, <umin = 2165760, umax = 2165760, udiv = 2165760>, <umin = 2026496, umax = 2026496, udiv = 2026496>, <umin = 1887232, umax = 1887232, udiv = 1887232>, <umin = 1747968, umax = 1747968, udiv = 1747968>, <umin = 1608704, umax = 1608704, udiv = 1608704>, <umin = 1469440, umax = 1469440, udiv = 1469440>, <umin = 1330176, umax = 1330176, udiv = 1330176>, <umin = 1190912, umax = 1190912, udiv = 1190912>, <umin = 1051648, umax = 1051648, udiv = 1051648>, <umin = 912384, umax = 912384, udiv = 912384>, <umin = 773120, umax = 773120, udiv = 773120>, <umin = 633856, umax = 633856, udiv = 633856>] : index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c8768) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>>
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024x16xi8>>
        %7 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%4) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x16xf32>>
        %8 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4608) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %9 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c11840) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x16xi8>>
        %10 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi8>> -> tensor<1024xi8>
        %11 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0, 0, 0], sizes = [32, 1024, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %12 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [32, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x16xf32>> -> tensor<32x16xf32>
        %13 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %14 = tensor.empty() : tensor<32x16xi8>
        %15 = tensor.empty() : tensor<32x16xi32>
        %16 = linalg.fill ins(%c0_i32 : i32) outs(%15 : tensor<32x16xi32>) -> tensor<32x16xi32>
        %17 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<1024xi8>, tensor<32x1024x16xi8>) outs(%16 : tensor<32x16xi32>) {
        ^bb0(%in: i8, %in_7: i8, %out: i32):
          %19 = arith.extsi %in : i8 to i32
          %20 = arith.extsi %in_7 : i8 to i32
          %21 = arith.muli %19, %20 : i32
          %22 = arith.addi %out, %21 : i32
          linalg.yield %22 : i32
        } -> tensor<32x16xi32>
        %18 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%17, %12, %13 : tensor<32x16xi32>, tensor<32x16xf32>, tensor<f32>) outs(%14 : tensor<32x16xi8>) {
        ^bb0(%in: i32, %in_7: f32, %in_8: f32, %out: i8):
          %19 = arith.sitofp %in : i32 to f32
          %20 = arith.mulf %19, %in_7 : f32
          %21 = arith.mulf %in_8, %cst_6 : f32
          %22 = arith.mulf %20, %21 : f32
          %23 = arith.mulf %22, %3 : f32
          %24 = arith.cmpf une, %23, %23 : f32
          %25 = arith.select %24, %cst_5, %23 : f32
          %26 = arith.cmpf oeq, %25, %cst_4 : f32
          %27 = arith.select %26, %cst_3, %25 : f32
          %28 = arith.cmpf oeq, %27, %cst_2 : f32
          %29 = arith.select %28, %cst_1, %27 : f32
          %30 = math.roundeven %29 : f32
          %31 = arith.cmpf ult, %30, %cst_0 : f32
          %32 = arith.select %31, %cst_0, %30 : f32
          %33 = arith.cmpf ugt, %32, %cst : f32
          %34 = arith.select %33, %cst, %32 : f32
          %35 = arith.fptosi %34 : f32 to i8
          linalg.yield %35 : i8
        } -> tensor<32x16xi8>
        iree_tensor_ext.dispatch.tensor.store %18, %9, offsets = [0, 0], sizes = [32, 16], strides = [1, 1] : tensor<32x16xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x16xi8>>
        return
      }
    }
  }
}
