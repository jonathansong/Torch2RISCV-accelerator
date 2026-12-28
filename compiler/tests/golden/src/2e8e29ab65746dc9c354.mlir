hal.executable public @main$async_dispatch_12 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_12_scatter_8448x16xi8_dispatch_tensor_store ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_12_scatter_8448x16xi8_dispatch_tensor_store() {
        %c528_i64 = arith.constant 528 : i64
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int 
            %2[<umin = 3648, umax = 3648, udiv = 3648>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 5312, umax = 5312, udiv = 5312>, <umin = 5312, umax = 5312, udiv = 5312>, <umin = 5312, umax = 5312, udiv = 5312>, <umin = 5312, umax = 5312, udiv = 5312>, <umin = 5312, umax = 5312, udiv = 5312>, <umin = 5312, umax = 5312, udiv = 5312>, <umin = 5312, umax = 5312, udiv = 5312>, <umin = 5312, umax = 5312, udiv = 5312>, <umin = 5312, umax = 5312, udiv = 5312>, <umin = 5312, umax = 5312, udiv = 5312>, <umin = 5312, umax = 5312, udiv = 5312>, <umin = 5696, umax = 5696, udiv = 5696>], 
            %3[<umin = 2359296, umax = 2359296, udiv = 2359296>, <umin = 2494464, umax = 2494464, udiv = 2494464>, <umin = 2629632, umax = 2629632, udiv = 2629632>, <umin = 2764800, umax = 2764800, udiv = 2764800>, <umin = 2899968, umax = 2899968, udiv = 2899968>, <umin = 3035136, umax = 3035136, udiv = 3035136>, <umin = 3170304, umax = 3170304, udiv = 3170304>, <umin = 3305472, umax = 3305472, udiv = 3305472>, <umin = 3440640, umax = 3440640, udiv = 3440640>, <umin = 3575808, umax = 3575808, udiv = 3575808>, <umin = 3710976, umax = 3710976, udiv = 3710976>, <umin = 3846144, umax = 3846144, udiv = 3846144>, <umin = 3981312, umax = 3981312, udiv = 3981312>, <umin = 4116480, umax = 4116480, udiv = 4116480>, <umin = 4251648, umax = 4251648, udiv = 4251648>, <umin = 4386816, umax = 4386816, udiv = 4386816>, <umin = 4521984, umax = 4521984, udiv = 4521984>, <umin = 4657152, umax = 4657152, udiv = 4657152>]
          : index, index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>>
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(1) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16xi8>>
        %7 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(2) alignment(64) offset(%4#1) flags("None") : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8448x16xi8>>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>> -> tensor<i64>
        %9 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0, 0], sizes = [16, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16xi8>> -> tensor<16x16xi8>
        %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [8448, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8448x16xi8>> -> tensor<8448x16xi8>
        %11 = tensor.empty() : tensor<16xi64>
        %12 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%8 : tensor<i64>) outs(%11 : tensor<16xi64>) {
        ^bb0(%in: i64, %out: i64):
          %14 = linalg.index 0 : index
          %15 = arith.index_cast %14 : index to i64
          %16 = arith.muli %15, %c528_i64 : i64
          %17 = arith.addi %16, %in : i64
          linalg.yield %17 : i64
        } -> tensor<16xi64>
        %13 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true) ins(%9, %12 : tensor<16x16xi8>, tensor<16xi64>) outs(%10 : tensor<8448x16xi8>) {
        ^bb0(%arg0: i8, %arg1: i8):
          iree_linalg_ext.yield %arg0 : i8
        } -> tensor<8448x16xi8>
        iree_tensor_ext.dispatch.tensor.store %13, %7, offsets = [0, 0], sizes = [8448, 16], strides = [1, 1] : tensor<8448x16xi8> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8448x16xi8>>
        return
      }
    }
  }
}
