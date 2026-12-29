hal.executable public @main$async_dispatch_14 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_14_scatter_1040x128x16xi8_dispatch_tensor_store ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = None>) count(%arg0: !hal.device, %arg1: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_14_scatter_1040x128x16xi8_dispatch_tensor_store() {
        %c32_i64 = arith.constant 32 : i64
        %c130_i64 = arith.constant 130 : i64
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = None>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = None>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = None>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = None>) ordinal(3) : i32
        %4 = arith.index_castui %0 : i32 to index
        %5 = arith.extui %1 : i32 to i64
        %6 = arith.extui %2 : i32 to i64
        %7 = arith.shli %6, %c32_i64 : i64
        %8 = arith.ori %5, %7 : i64
        %9 = arith.index_castui %3 : i32 to index
        %10:3 = util.assume.int 
            %4[<umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 6324224, umax = 6324224, udiv = 6324224>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>, <umin = 10567680, umax = 10567680, udiv = 10567680>], 
            %8<umin = 0, umax = 562949953421311>, 
            %9[<umin = 0, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 0, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>, <umin = 2048, umax = 4112>]
          : index, i64, index
        %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = None>) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4112x8x128xi8>>
        %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = None>) binding(1) alignment(64) offset(%10#0) flags("None") : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<1040x128x16xi8>>
        %13 = iree_tensor_ext.dispatch.workload.ordinal %10#2, 0 : index
        %14 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0, 0], sizes = [1040, 128, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<1040x128x16xi8>> -> tensor<1040x128x16xi8>
        %15 = tensor.empty() : tensor<8xi64>
        %16 = tensor.empty() : tensor<8x128x16xi8>
        %17 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%15 : tensor<8xi64>) {
        ^bb0(%out: i64):
          %21 = linalg.index 0 : index
          %22 = arith.index_cast %21 : index to i64
          %23 = arith.muli %22, %c130_i64 : i64
          %24 = arith.addi %23, %10#1 : i64
          linalg.yield %24 : i64
        } -> tensor<8xi64>
        %18 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [%13, 0, 0], sizes = [16, 8, 128], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4112x8x128xi8>> -> tensor<16x8x128xi8>
        %19 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%18 : tensor<16x8x128xi8>) outs(%16 : tensor<8x128x16xi8>) {
        ^bb0(%in: i8, %out: i8):
          linalg.yield %in : i8
        } -> tensor<8x128x16xi8>
        %20 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true) ins(%19, %17 : tensor<8x128x16xi8>, tensor<8xi64>) outs(%14 : tensor<1040x128x16xi8>) {
        ^bb0(%arg0: i8, %arg1: i8):
          iree_linalg_ext.yield %arg0 : i8
        } -> tensor<1040x128x16xi8>
        iree_tensor_ext.dispatch.tensor.store %20, %12, offsets = [0, 0, 0], sizes = [1040, 128, 16], strides = [1, 1, 1] : tensor<1040x128x16xi8> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<1040x128x16xi8>>
        return
      }
    }
  }
}
