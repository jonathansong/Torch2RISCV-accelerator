hal.executable public @main$async_dispatch_13 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_13_scatter_34x256x16xi8_dispatch_tensor_store ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_13_scatter_34x256x16xi8_dispatch_tensor_store() {
        %c32_i64 = arith.constant 32 : i64
        %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(3) : i32
        %4 = arith.index_castui %0 : i32 to index
        %5 = arith.index_castui %1 : i32 to index
        %6 = arith.extui %2 : i32 to i64
        %7 = arith.extui %3 : i32 to i64
        %8 = arith.shli %7, %c32_i64 : i64
        %9 = arith.ori %6, %8 : i64
        %10:2 = util.assume.int 
            %4[<umin = 10944, umax = 10944, udiv = 10944>, <umin = 15040, umax = 15040, udiv = 15040>, <umin = 175104, umax = 175104, udiv = 175104>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 175104, umax = 175104, udiv = 175104>, <umin = 163840, umax = 163840, udiv = 163840>], 
            %5[<umin = 401408, umax = 401408, udiv = 401408>, <umin = 675840, umax = 675840, udiv = 675840>, <umin = 401408, umax = 401408, udiv = 401408>, <umin = 675840, umax = 675840, udiv = 675840>, <umin = 401408, umax = 401408, udiv = 401408>, <umin = 675840, umax = 675840, udiv = 675840>]
          : index, index
        %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x16x256xi8>>
        %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(1) alignment(64) offset(%10#1) flags("None") : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<34x256x16xi8>>
        %13 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0, 0], sizes = [2, 16, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x16x256xi8>> -> tensor<2x16x256xi8>
        %14 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0, 0], sizes = [34, 256, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<34x256x16xi8>> -> tensor<34x256x16xi8>
        %15 = tensor.empty() : tensor<2xi64>
        %16 = tensor.empty() : tensor<2x256x16xi8>
        %17 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%15 : tensor<2xi64>) {
        ^bb0(%out: i64):
          %20 = linalg.index 0 : index
          %21 = arith.index_cast %20 : index to i64
          %22 = arith.addi %21, %9 : i64
          linalg.yield %22 : i64
        } -> tensor<2xi64>
        %18 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%13 : tensor<2x16x256xi8>) outs(%16 : tensor<2x256x16xi8>) {
        ^bb0(%in: i8, %out: i8):
          linalg.yield %in : i8
        } -> tensor<2x256x16xi8>
        %19 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true) ins(%18, %17 : tensor<2x256x16xi8>, tensor<2xi64>) outs(%14 : tensor<34x256x16xi8>) {
        ^bb0(%arg0: i8, %arg1: i8):
          iree_linalg_ext.yield %arg0 : i8
        } -> tensor<34x256x16xi8>
        iree_tensor_ext.dispatch.tensor.store %19, %12, offsets = [0, 0, 0], sizes = [34, 256, 16], strides = [1, 1, 1] : tensor<34x256x16xi8> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<34x256x16xi8>>
        return
      }
    }
  }
}
