hal.executable public @main$async_dispatch_8 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_8_matvec_like_12x16x576_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_8_matvec_like_12x16x576_i8xi8xi32() {
        %cst = arith.constant 0.00787401571 : f32
        %c0 = arith.constant 0 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = arith.index_castui %0 : i32 to index
        %5 = arith.index_castui %1 : i32 to index
        %6 = arith.index_castui %2 : i32 to index
        %7 = arith.index_castui %3 : i32 to index
        %8:4 = util.assume.int 
            %4[<umin = 5184, umax = 5184, udiv = 5184>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>], 
            %5[<umin = 2816, umax = 2816, udiv = 2816>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>], 
            %6[<umin = 589824, umax = 589824, udiv = 589824>, <umin = 583680, umax = 583680, udiv = 583680>, <umin = 577536, umax = 577536, udiv = 577536>, <umin = 571392, umax = 571392, udiv = 571392>, <umin = 565248, umax = 565248, udiv = 565248>, <umin = 559104, umax = 559104, udiv = 559104>, <umin = 552960, umax = 552960, udiv = 552960>, <umin = 546816, umax = 546816, udiv = 546816>, <umin = 540672, umax = 540672, udiv = 540672>, <umin = 534528, umax = 534528, udiv = 534528>, <umin = 528384, umax = 528384, udiv = 528384>, <umin = 522240, umax = 522240, udiv = 522240>, <umin = 516096, umax = 516096, udiv = 516096>, <umin = 509952, umax = 509952, udiv = 509952>, <umin = 503808, umax = 503808, udiv = 503808>, <umin = 497664, umax = 497664, udiv = 497664>, <umin = 491520, umax = 491520, udiv = 491520>, <umin = 485376, umax = 485376, udiv = 485376>, <umin = 479232, umax = 479232, udiv = 479232>, <umin = 473088, umax = 473088, udiv = 473088>, <umin = 466944, umax = 466944, udiv = 466944>, <umin = 460800, umax = 460800, udiv = 460800>, <umin = 454656, umax = 454656, udiv = 454656>, <umin = 448512, umax = 448512, udiv = 448512>, <umin = 442368, umax = 442368, udiv = 442368>, <umin = 436224, umax = 436224, udiv = 436224>, <umin = 430080, umax = 430080, udiv = 430080>, <umin = 423936, umax = 423936, udiv = 423936>, <umin = 417792, umax = 417792, udiv = 417792>, <umin = 411648, umax = 411648, udiv = 411648>], 
            %7[<umin = 5760, umax = 5760, udiv = 5760>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>, <umin = 640, umax = 640, udiv = 640>]
          : index, index, index, index
        %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xi8>>
        %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12x576x16xi8>>
        %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%8#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12x16xf32>>
        %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %13 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<12x16xf32>>
        %14 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0], sizes = [576], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xi8>> -> tensor<576xi8>
        %15 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0, 0], sizes = [12, 576, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12x576x16xi8>> -> tensor<12x576x16xi8>
        %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [12, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12x16xf32>> -> tensor<12x16xf32>
        %17 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %18 = tensor.empty() : tensor<12x16xf32>
        %19 = tensor.empty() : tensor<12x16xi32>
        %20 = linalg.fill ins(%c0_i32 : i32) outs(%19 : tensor<12x16xi32>) -> tensor<12x16xi32>
        %21 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%14, %15 : tensor<576xi8>, tensor<12x576x16xi8>) outs(%20 : tensor<12x16xi32>) {
        ^bb0(%in: i8, %in_0: i8, %out: i32):
          %23 = arith.extsi %in : i8 to i32
          %24 = arith.extsi %in_0 : i8 to i32
          %25 = arith.muli %23, %24 : i32
          %26 = arith.addi %out, %25 : i32
          linalg.yield %26 : i32
        } -> tensor<12x16xi32>
        %22 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%21, %16, %17 : tensor<12x16xi32>, tensor<12x16xf32>, tensor<f32>) outs(%18 : tensor<12x16xf32>) {
        ^bb0(%in: i32, %in_0: f32, %in_1: f32, %out: f32):
          %23 = arith.sitofp %in : i32 to f32
          %24 = arith.mulf %23, %in_0 : f32
          %25 = arith.mulf %in_1, %cst : f32
          %26 = arith.mulf %24, %25 : f32
          linalg.yield %26 : f32
        } -> tensor<12x16xf32>
        iree_tensor_ext.dispatch.tensor.store %22, %13, offsets = [0, 0], sizes = [12, 16], strides = [1, 1] : tensor<12x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<12x16xf32>>
        return
      }
    }
  }
}
