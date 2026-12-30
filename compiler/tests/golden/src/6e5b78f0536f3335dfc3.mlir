hal.executable public @main$async_dispatch_4 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_4_elementwise_576_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_4_elementwise_576_f32() {
        %cst = arith.constant 9.99999974E-6 : f32
        %cst_0 = arith.constant 0.00173611112 : f32
        %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = arith.index_castui %0 : i32 to index
        %5 = arith.index_castui %1 : i32 to index
        %6 = arith.index_castui %2 : i32 to index
        %7 = arith.index_castui %3 : i32 to index
        %8:4 = util.assume.int 
            %4[<umin = 0, umax = 0>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 704, umax = 704, udiv = 704>, <umin = 4544, umax = 4544, udiv = 4544>, <umin = 0, umax = 0>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 704, umax = 704, udiv = 704>, <umin = 4544, umax = 4544, udiv = 4544>], 
            %5[<umin = 2816, umax = 2816, udiv = 2816>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>], 
            %6[<umin = 13824, umax = 13824, udiv = 13824>, <umin = 9216, umax = 9216, udiv = 9216>, <umin = 6912, umax = 6912, udiv = 6912>, <umin = 2304, umax = 2304, udiv = 2304>, <umin = 0, umax = 0>, <umin = 13824, umax = 13824, udiv = 13824>, <umin = 9216, umax = 9216, udiv = 9216>, <umin = 6912, umax = 6912, udiv = 6912>, <umin = 2304, umax = 2304, udiv = 2304>, <umin = 0, umax = 0>], 
            %7[<umin = 2880, umax = 2880, udiv = 2880>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 3008, umax = 3008, udiv = 3008>, <umin = 64, umax = 64, udiv = 64>, <umin = 2880, umax = 2880, udiv = 2880>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 3008, umax = 3008, udiv = 3008>, <umin = 64, umax = 64, udiv = 64>]
          : index, index, index, index
        %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xf32>>
        %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%8#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xf32>>
        %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<576xf32>>
        %13 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0], sizes = [576], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xf32>> -> tensor<576xf32>
        %14 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %15 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0], sizes = [576], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xf32>> -> tensor<576xf32>
        %16 = tensor.empty() : tensor<576xf32>
        %17 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%13, %14, %15 : tensor<576xf32>, tensor<f32>, tensor<576xf32>) outs(%16 : tensor<576xf32>) {
        ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f32):
          %18 = arith.mulf %in_1, %cst_0 : f32
          %19 = arith.addf %18, %cst : f32
          %20 = math.rsqrt %19 : f32
          %21 = arith.mulf %in, %20 : f32
          %22 = arith.mulf %21, %in_2 : f32
          linalg.yield %22 : f32
        } -> tensor<576xf32>
        iree_tensor_ext.dispatch.tensor.store %17, %12, offsets = [0], sizes = [576], strides = [1] : tensor<576xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<576xf32>>
        return
      }
    }
  }
}
