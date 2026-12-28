hal.executable public @main$async_dispatch_14 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 8 : i64, dyn_fields = 2 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_14_elementwise_192_i64xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_14_elementwise_192_i64xf32() {
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int 
            %2[<umin = 10816, umax = 10816, udiv = 10816>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>, <umin = 3904, umax = 3904, udiv = 3904>], 
            %3[<umin = 3904, umax = 3904, udiv = 3904>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>]
          : index, index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192xi64>>
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<192xf32>>
        %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0], sizes = [192], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192xi64>> -> tensor<192xi64>
        %8 = tensor.empty() : tensor<192xf32>
        %9 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%7 : tensor<192xi64>) outs(%8 : tensor<192xf32>) {
        ^bb0(%in: i64, %out: f32):
          %10 = arith.trunci %in : i64 to i32
          %11 = arith.sitofp %10 : i32 to f32
          linalg.yield %11 : f32
        } -> tensor<192xf32>
        iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0], sizes = [192], strides = [1] : tensor<192xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<192xf32>>
        return
      }
    }
  }
}
