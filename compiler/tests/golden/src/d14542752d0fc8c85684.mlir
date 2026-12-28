hal.executable public @main$async_dispatch_1 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 8 : i64, dyn_fields = 2 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_1_elementwise ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_1_elementwise() {
        %c0_i64 = arith.constant 0 : i64
        %c49152_i64 = arith.constant 49152 : i64
        %c29268608 = arith.constant 29268608 : index
        %c0 = arith.constant 0 : index
        %c576 = arith.constant 576 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c29268608) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<49152xf32>>
        %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>>
        %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c576) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0], sizes = [49152], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<49152xf32>> -> tensor<49152xf32>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>> -> tensor<i64>
        %5 = tensor.empty() : tensor<f32>
        %6 = linalg.generic {indexing_maps = [affine_map<() -> ()>, affine_map<() -> ()>], iterator_types = []} ins(%4 : tensor<i64>) outs(%5 : tensor<f32>) {
        ^bb0(%in: i64, %out: f32):
          %7 = arith.cmpi slt, %in, %c0_i64 : i64
          %8 = arith.addi %in, %c49152_i64 : i64
          %9 = arith.select %7, %8, %in : i64
          %10 = arith.index_cast %9 : i64 to index
          %extracted = tensor.extract %3[%10] : tensor<49152xf32>
          linalg.yield %extracted : f32
        } -> tensor<f32>
        iree_tensor_ext.dispatch.tensor.store %6, %2, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        return
      }
    }
  }
}
