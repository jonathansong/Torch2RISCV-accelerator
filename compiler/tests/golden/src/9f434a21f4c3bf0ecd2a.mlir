hal.executable public @main$async_dispatch_15 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_15_slow_memcpy ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_15_slow_memcpy() {
        %c32_i64 = arith.constant 32 : i64
        %c16_i64 = arith.constant 16 : i64
        %c130_i64 = arith.constant 130 : i64
        %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = arith.index_castui %0 : i32 to index
        %5 = arith.index_castui %1 : i32 to index
        %6 = arith.extui %2 : i32 to i64
        %7 = arith.extui %3 : i32 to i64
        %8 = arith.shli %7, %c32_i64 : i64
        %9 = arith.ori %6, %8 : i64
        %10 = arith.index_castui %9 : i64 to index
        %11:3 = util.assume.int 
            %4[<umin = 18496, umax = 18496, udiv = 18496>, <umin = 23680, umax = 23680, udiv = 23680>, <umin = 65536, umax = 65536, udiv = 65536>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 65536, umax = 65536, udiv = 65536>, <umin = 131072, umax = 131072, udiv = 131072>], 
            %5[<umin = 34880, umax = 34880, udiv = 34880>, <umin = 40064, umax = 40064, udiv = 40064>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 410688, umax = 410688, udiv = 410688>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 410688, umax = 410688, udiv = 410688>], 
            %10<umin = 0, umax = 9007199254740991>
          : index, index, index
        %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%11#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x128x16xi8>>
        %13 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%11#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x130x128x16xi8>>
        %14 = iree_tensor_ext.dispatch.workload.ordinal %11#2, 0 : index
        %15 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0, 0], sizes = [8, 128, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x128x16xi8>> -> tensor<8x128x16xi8>
        %16 = arith.index_cast %14 : index to i64
        %17 = arith.divui %16, %c16_i64 : i64
        %18 = arith.minui %17, %c130_i64 : i64
        %19 = arith.index_castui %18 : i64 to index
        iree_tensor_ext.dispatch.tensor.store %15, %13, offsets = [0, %19, 0, 0], sizes = [8, 1, 128, 16], strides = [1, 1, 1, 1] : tensor<8x128x16xi8> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x130x128x16xi8>>
        return
      }
    }
  }
}
