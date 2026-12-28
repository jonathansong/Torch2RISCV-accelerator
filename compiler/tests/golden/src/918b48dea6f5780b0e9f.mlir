hal.executable public @main$async_dispatch_22 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_22_reduction_16xD_i8xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_22_reduction_16xD_i8xf32() {
        %c32_i64 = arith.constant 32 : i64
        %cst = arith.constant 0.000000e+00 : f32
        %0 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = arith.extui %0 : i32 to i64
        %6 = arith.extui %1 : i32 to i64
        %7 = arith.shli %6, %c32_i64 : i64
        %8 = arith.ori %5, %7 : i64
        %9 = arith.index_castui %8 : i64 to index
        %10 = arith.index_castui %2 : i32 to index
        %11 = arith.extui %3 : i32 to i64
        %12 = arith.extui %4 : i32 to i64
        %13 = arith.shli %12, %c32_i64 : i64
        %14 = arith.ori %11, %13 : i64
        %15 = arith.index_castui %14 : i64 to index
        %16:3 = util.assume.int 
            %9[<umin = 42048, umax = 576460752303465472>, <umin = 42048, umax = 576460752303465472>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>, <umin = 738368, umax = 576460752304161792>], 
            %10[<umin = 5120, umax = 5120, udiv = 5120>, <umin = 0, umax = 0>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 65536, umax = 65536, udiv = 65536>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 65536, umax = 65536, udiv = 65536>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>], 
            %15<umin = 0, umax = 9007199254740991>
          : index, index, index
        %17 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%16#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>
        %18 = iree_tensor_ext.dispatch.workload.ordinal %16#2, 0 : index
        %19 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x?xi8>>{%18}
        %20 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [0, 0], sizes = [16, %18], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x?xi8>>{%18} -> tensor<16x?xi8>
        %21 = tensor.empty() : tensor<16xf32>
        %22 = linalg.fill ins(%cst : f32) outs(%21 : tensor<16xf32>) -> tensor<16xf32>
        %23 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%20 : tensor<16x?xi8>) outs(%22 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %24 = arith.sitofp %in : i8 to f32
          %25 = arith.addf %24, %out : f32
          linalg.yield %25 : f32
        } -> tensor<16xf32>
        iree_tensor_ext.dispatch.tensor.store %23, %17, offsets = [0], sizes = [16], strides = [1] : tensor<16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>
        return
      }
    }
  }
}
