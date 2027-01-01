hal.executable public @prefill$async_dispatch_115 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 64 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_115_reduction_449x16x8_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_115_reduction_449x16x8_i32() {
        %c2147483647_i32 = arith.constant 2147483647 : i32
        %cst = arith.constant 0xFF800000 : f32
        %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = arith.index_castui %0 : i32 to index
        %4 = arith.index_castui %1 : i32 to index
        %5 = arith.index_castui %2 : i32 to index
        %6:3 = util.assume.int 
            %3[<umin = 124480, umax = 124480, udiv = 124480>, <umin = 1088, umax = 1088, udiv = 1088>, <umin = 124480, umax = 124480, udiv = 124480>, <umin = 1088, umax = 1088, udiv = 1088>], 
            %4[<umin = 49728, umax = 49728, udiv = 49728>, <umin = 3136, umax = 3136, udiv = 3136>, <umin = 49728, umax = 49728, udiv = 49728>, <umin = 3136, umax = 3136, udiv = 3136>], 
            %5[<umin = 126528, umax = 126528, udiv = 126528>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 126528, umax = 126528, udiv = 126528>, <umin = 3648, umax = 3648, udiv = 3648>]
          : index, index, index
        %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32xf32>>
        %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8xf32>>
        %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<449xi32>>
        %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [16, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32xf32>> -> tensor<16x32xf32>
        %11 = tensor.empty() : tensor<16x8xi32>
        %12 = tensor.empty() : tensor<16x8xf32>
        %13 = linalg.fill ins(%c2147483647_i32 : i32) outs(%11 : tensor<16x8xi32>) -> tensor<16x8xi32>
        %14 = linalg.fill ins(%cst : f32) outs(%12 : tensor<16x8xf32>) -> tensor<16x8xf32>
        %15:2 = iree_linalg_ext.topk {sa.moe.experts = 32 : i64, sa.moe.top_k = 8 : i64} dimension(1) ins(%10 : tensor<16x32xf32>) outs(%14, %13 : tensor<16x8xf32>, tensor<16x8xi32>) {
        ^bb0(%arg0: f32, %arg1: f32):
          %18 = arith.cmpf ogt, %arg0, %arg1 : f32
          iree_linalg_ext.yield %18 : i1
        } -> tensor<16x8xf32>, tensor<16x8xi32>
        %16 = tensor.empty() : tensor<449xi32>
        %17 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>], iterator_types = ["parallel", "reduction", "reduction"]} ins(%15#1 : tensor<16x8xi32>) outs(%16 : tensor<449xi32>) attrs =  {sa.moe.group = array<i64: 16, 8, 32, 80, 524288>} {
        ^bb0(%in: i32, %out: i32):
          linalg.yield %in : i32
        } -> tensor<449xi32>
        iree_tensor_ext.dispatch.tensor.store %15#0, %8, offsets = [0, 0], sizes = [16, 8], strides = [1, 1] : tensor<16x8xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8xf32>>
        iree_tensor_ext.dispatch.tensor.store %17, %9, offsets = [0], sizes = [449], strides = [1] : tensor<449xi32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<449xi32>>
        return
      }
    }
  }
}
