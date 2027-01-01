hal.executable public @main$async_dispatch_22 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 64 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_22_topk_1x32xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_22_topk_1x32xf32() {
        %c2147483647_i32 = arith.constant 2147483647 : i32
        %cst = arith.constant 0xFF800000 : f32
        %c1088 = arith.constant 1088 : index
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int 
            %2[<umin = 1216, umax = 1216, udiv = 1216>, <umin = 5376, umax = 5376, udiv = 5376>], 
            %3[<umin = 1152, umax = 1152, udiv = 1152>, <umin = 5248, umax = 5248, udiv = 5248>]
          : index, index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x32xf32>>
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c1088) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1x8xf32>>
        %7 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1x8xi32>>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [1, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x32xf32>> -> tensor<1x32xf32>
        %9 = tensor.empty() : tensor<1x8xi32>
        %10 = tensor.empty() : tensor<1x8xf32>
        %11 = linalg.fill ins(%c2147483647_i32 : i32) outs(%9 : tensor<1x8xi32>) -> tensor<1x8xi32>
        %12 = linalg.fill ins(%cst : f32) outs(%10 : tensor<1x8xf32>) -> tensor<1x8xf32>
        %13:2 = iree_linalg_ext.topk {sa.moe.experts = 32 : i64, sa.moe.top_k = 8 : i64} dimension(1) ins(%8 : tensor<1x32xf32>) outs(%12, %11 : tensor<1x8xf32>, tensor<1x8xi32>) {
        ^bb0(%arg0: f32, %arg1: f32):
          %14 = arith.cmpf ogt, %arg0, %arg1 : f32
          iree_linalg_ext.yield %14 : i1
        } -> tensor<1x8xf32>, tensor<1x8xi32>
        iree_tensor_ext.dispatch.tensor.store %13#0, %6, offsets = [0, 0], sizes = [1, 8], strides = [1, 1] : tensor<1x8xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1x8xf32>>
        iree_tensor_ext.dispatch.tensor.store %13#1, %7, offsets = [0, 0], sizes = [1, 8], strides = [1, 1] : tensor<1x8xi32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1x8xi32>>
        return
      }
    }
  }
}
