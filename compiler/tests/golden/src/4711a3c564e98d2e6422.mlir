hal.executable public @main$async_dispatch_25 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_25_matvec_like_64x16x512_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_25_matvec_like_64x16x512_i8xi8xi32() {
        %cst = arith.constant 0.000000e+00 : f32
        %cst_0 = arith.constant 0.00787401571 : f32
        %c1152 = arith.constant 1152 : index
        %c1088 = arith.constant 1088 : index
        %c1344 = arith.constant 1344 : index
        %c1856 = arith.constant 1856 : index
        %c0 = arith.constant 0 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int 
            %2[<umin = 3701760, umax = 3701760, udiv = 3701760>, <umin = 3562496, umax = 3562496, udiv = 3562496>, <umin = 3423232, umax = 3423232, udiv = 3423232>, <umin = 3283968, umax = 3283968, udiv = 3283968>, <umin = 3144704, umax = 3144704, udiv = 3144704>, <umin = 3005440, umax = 3005440, udiv = 3005440>, <umin = 2866176, umax = 2866176, udiv = 2866176>, <umin = 2726912, umax = 2726912, udiv = 2726912>, <umin = 2587648, umax = 2587648, udiv = 2587648>, <umin = 2448384, umax = 2448384, udiv = 2448384>, <umin = 2309120, umax = 2309120, udiv = 2309120>, <umin = 2169856, umax = 2169856, udiv = 2169856>, <umin = 2030592, umax = 2030592, udiv = 2030592>, <umin = 1891328, umax = 1891328, udiv = 1891328>, <umin = 1752064, umax = 1752064, udiv = 1752064>, <umin = 1612800, umax = 1612800, udiv = 1612800>, <umin = 1473536, umax = 1473536, udiv = 1473536>, <umin = 1334272, umax = 1334272, udiv = 1334272>, <umin = 1195008, umax = 1195008, udiv = 1195008>, <umin = 1055744, umax = 1055744, udiv = 1055744>, <umin = 916480, umax = 916480, udiv = 916480>, <umin = 777216, umax = 777216, udiv = 777216>, <umin = 637952, umax = 637952, udiv = 637952>, <umin = 498688, umax = 498688, udiv = 498688>], 
            %3[<umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8192, umax = 8192, udiv = 8192>]
          : index, index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c1152) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8xi32>>
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c1088) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x8xf32>>
        %7 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x16xf32>>
        %8 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>>
        %9 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c1344) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512xi8>>
        %10 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c1856) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %11 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x16xf32>>
        %12 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0], sizes = [512], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512xi8>> -> tensor<512xi8>
        %13 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %14 = tensor.empty() : tensor<64x16xf32>
        %15 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8xi32>> -> tensor<i32>
        %16 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0, 0], sizes = [1, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x8xf32>> -> tensor<f32>
        %17 = tensor.empty() : tensor<64x16xi32>
        %18 = linalg.fill ins(%c0_i32 : i32) outs(%17 : tensor<64x16xi32>) -> tensor<64x16xi32>
        %extracted = tensor.extract %15[] : tensor<i32>
        %19 = arith.index_cast %extracted : i32 to index
        %20 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [%19, 0, 0], sizes = [1, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x16xf32>> -> tensor<64x16xf32>
        %21 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [%19, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %22 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%12, %21 : tensor<512xi8>, tensor<64x512x16xi8>) outs(%18 : tensor<64x16xi32>) {
        ^bb0(%in: i8, %in_1: i8, %out: i32):
          %24 = arith.extsi %in : i8 to i32
          %25 = arith.extsi %in_1 : i8 to i32
          %26 = arith.muli %24, %25 : i32
          %27 = arith.addi %out, %26 : i32
          linalg.yield %27 : i32
        } -> tensor<64x16xi32>
        %23 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%16, %22, %20, %13 : tensor<f32>, tensor<64x16xi32>, tensor<64x16xf32>, tensor<f32>) outs(%14 : tensor<64x16xf32>) {
        ^bb0(%in: f32, %in_1: i32, %in_2: f32, %in_3: f32, %out: f32):
          %24 = arith.sitofp %in_1 : i32 to f32
          %25 = arith.mulf %24, %in_2 : f32
          %26 = arith.mulf %in_3, %cst_0 : f32
          %27 = arith.mulf %25, %26 : f32
          %28 = arith.mulf %in, %27 : f32
          %29 = arith.addf %28, %cst : f32
          linalg.yield %29 : f32
        } -> tensor<64x16xf32>
        iree_tensor_ext.dispatch.tensor.store %23, %11, offsets = [0, 0], sizes = [64, 16], strides = [1, 1] : tensor<64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x16xf32>>
        return
      }
    }
  }
}
