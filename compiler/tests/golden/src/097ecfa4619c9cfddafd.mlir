hal.executable public @main$async_dispatch_9 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_9_elementwise_256_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_9_elementwise_256_f32() {
        %cst = arith.constant 9.99999997E-7 : f32
        %cst_0 = arith.constant 3.906250e-03 : f32
        %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = arith.index_castui %0 : i32 to index
        %5 = arith.index_castui %1 : i32 to index
        %6 = arith.index_castui %2 : i32 to index
        %7 = arith.index_castui %3 : i32 to index
        %8:4 = util.assume.int 
            %4[<umin = 2624, umax = 2624, udiv = 2624>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 7040, umax = 7040, udiv = 7040>, <umin = 4672, umax = 4672, udiv = 4672>], 
            %5[<umin = 3904, umax = 3904, udiv = 3904>, <umin = 4928, umax = 4928, udiv = 4928>, <umin = 4928, umax = 4928, udiv = 4928>, <umin = 4928, umax = 4928, udiv = 4928>, <umin = 4928, umax = 4928, udiv = 4928>, <umin = 4928, umax = 4928, udiv = 4928>, <umin = 5568, umax = 5568, udiv = 5568>, <umin = 5568, umax = 5568, udiv = 5568>, <umin = 5568, umax = 5568, udiv = 5568>, <umin = 5568, umax = 5568, udiv = 5568>, <umin = 5568, umax = 5568, udiv = 5568>, <umin = 5568, umax = 5568, udiv = 5568>, <umin = 5568, umax = 5568, udiv = 5568>, <umin = 5568, umax = 5568, udiv = 5568>, <umin = 5568, umax = 5568, udiv = 5568>, <umin = 5568, umax = 5568, udiv = 5568>, <umin = 5568, umax = 5568, udiv = 5568>, <umin = 5952, umax = 5952, udiv = 5952>], 
            %6[<umin = 201728, umax = 201728, udiv = 201728>, <umin = 190464, umax = 190464, udiv = 190464>, <umin = 179200, umax = 179200, udiv = 179200>, <umin = 167936, umax = 167936, udiv = 167936>, <umin = 156672, umax = 156672, udiv = 156672>, <umin = 145408, umax = 145408, udiv = 145408>, <umin = 134144, umax = 134144, udiv = 134144>, <umin = 122880, umax = 122880, udiv = 122880>, <umin = 111616, umax = 111616, udiv = 111616>, <umin = 100352, umax = 100352, udiv = 100352>, <umin = 89088, umax = 89088, udiv = 89088>, <umin = 77824, umax = 77824, udiv = 77824>, <umin = 66560, umax = 66560, udiv = 66560>, <umin = 55296, umax = 55296, udiv = 55296>, <umin = 44032, umax = 44032, udiv = 44032>, <umin = 32768, umax = 32768, udiv = 32768>, <umin = 21504, umax = 21504, udiv = 21504>, <umin = 10240, umax = 10240, udiv = 10240>], 
            %7[<umin = 3968, umax = 3968, udiv = 3968>, <umin = 4992, umax = 4992, udiv = 4992>, <umin = 4992, umax = 4992, udiv = 4992>, <umin = 4992, umax = 4992, udiv = 4992>, <umin = 4992, umax = 4992, udiv = 4992>, <umin = 4992, umax = 4992, udiv = 4992>, <umin = 8064, umax = 8064, udiv = 8064>, <umin = 8064, umax = 8064, udiv = 8064>, <umin = 8064, umax = 8064, udiv = 8064>, <umin = 8064, umax = 8064, udiv = 8064>, <umin = 8064, umax = 8064, udiv = 8064>, <umin = 8064, umax = 8064, udiv = 8064>, <umin = 8064, umax = 8064, udiv = 8064>, <umin = 8064, umax = 8064, udiv = 8064>, <umin = 8064, umax = 8064, udiv = 8064>, <umin = 8064, umax = 8064, udiv = 8064>, <umin = 8064, umax = 8064, udiv = 8064>, <umin = 2624, umax = 2624, udiv = 2624>]
          : index, index, index, index
        %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%8#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xf32>>
        %13 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %14 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %15 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %16 = tensor.empty() : tensor<256xf32>
        %17 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%13, %14, %15 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%16 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f32):
          %18 = arith.mulf %in_1, %cst_0 : f32
          %19 = arith.addf %18, %cst : f32
          %20 = math.rsqrt %19 : f32
          %21 = arith.mulf %in, %20 : f32
          %22 = arith.mulf %21, %in_2 : f32
          linalg.yield %22 : f32
        } -> tensor<256xf32>
        iree_tensor_ext.dispatch.tensor.store %17, %12, offsets = [0], sizes = [256], strides = [1] : tensor<256xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xf32>>
        return
      }
    }
  }
}
