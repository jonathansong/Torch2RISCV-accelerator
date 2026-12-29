hal.executable public @prefill_kv$async_dispatch_214 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill_kv$async_dispatch_214_elementwise_576_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill_kv$async_dispatch_214_elementwise_576_f32() {
        %cst = arith.constant 0.00173611112 : f32
        %cst_0 = arith.constant 9.99999974E-6 : f32
        %c0 = arith.constant 0 : index
        %c24640 = arith.constant 24640 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16xf32>>
        %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c24640) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x576xf32>>
        %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xf32>>
        %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<576xf32>>
        %4 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0], sizes = [576], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xf32>> -> tensor<576xf32>
        %5 = tensor.empty() : tensor<576xf32>
        %6 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 15], sizes = [1, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16xf32>> -> tensor<f32>
        %7 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 15, 0], sizes = [1, 1, 576], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x576xf32>> -> tensor<576xf32>
        %8 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%7, %6, %4 : tensor<576xf32>, tensor<f32>, tensor<576xf32>) outs(%5 : tensor<576xf32>) {
        ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f32):
          %9 = arith.mulf %in_1, %cst : f32
          %10 = arith.addf %9, %cst_0 : f32
          %11 = math.rsqrt %10 : f32
          %12 = arith.mulf %in, %11 : f32
          %13 = arith.mulf %12, %in_2 : f32
          linalg.yield %13 : f32
        } -> tensor<576xf32>
        iree_tensor_ext.dispatch.tensor.store %8, %3, offsets = [0], sizes = [576], strides = [1] : tensor<576xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<576xf32>>
        return
      }
    }
  }
}
