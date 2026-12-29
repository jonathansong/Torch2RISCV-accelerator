hal.executable public @prefill$async_dispatch_13 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_13_elementwise_broadcast_640_i64xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_13_elementwise_broadcast_640_i64xf32() {
        %c40 = arith.constant 40 : index
        %c16 = arith.constant 16 : index
        %c0 = arith.constant 0 : index
        %c2179584 = arith.constant 2179584 : index
        %c33280 = arith.constant 33280 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>>
        %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2179584) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<262144xf32>>
        %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x640x16xi8>>
        %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c33280) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<640xf32>>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [262144], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<262144xf32>> -> tensor<262144xf32>
        %5 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0, 0], sizes = [16384, 640, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x640x16xi8>> -> tensor<16384x640x16xi8>
        %6 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [13], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %7 = tensor.empty() : tensor<640xf32>
        %8 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%6 : tensor<i64>) outs(%7 : tensor<640xf32>) {
        ^bb0(%in: i64, %out: f32):
          %9 = linalg.index 0 : index
          %10 = arith.remsi %9, %c16 : index
          %11 = arith.divsi %9, %c16 : index
          %12 = arith.remsi %11, %c40 : index
          %13 = arith.index_cast %in : i64 to index
          %extracted = tensor.extract %4[%13] : tensor<262144xf32>
          %14 = arith.muli %12, %c16 overflow<nsw> : index
          %15 = arith.addi %14, %10 : index
          %16 = arith.divsi %13, %c16 : index
          %17 = arith.remsi %13, %c16 : index
          %extracted_0 = tensor.extract %5[%16, %15, %17] : tensor<16384x640x16xi8>
          %18 = arith.sitofp %extracted_0 : i8 to f32
          %19 = arith.mulf %18, %extracted : f32
          linalg.yield %19 : f32
        } -> tensor<640xf32>
        iree_tensor_ext.dispatch.tensor.store %8, %3, offsets = [0], sizes = [640], strides = [1] : tensor<640xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<640xf32>>
        return
      }
    }
  }
}
