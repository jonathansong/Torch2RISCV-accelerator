hal.executable public @main$async_dispatch_919 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 8 : i64, dyn_fields = 2 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_919_batch_matmul_1x1x49152x576_i32xi32xi64 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_919_batch_matmul_1x1x49152x576_i32xi32xi64() {
        %c0_i64 = arith.constant 0 : i64
        %c135635840 = arith.constant 135635840 : index
        %c207360 = arith.constant 207360 : index
        %c2432 = arith.constant 2432 : index
        %c2368 = arith.constant 2368 : index
        %c0 = arith.constant 0 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c135635840) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<49152x1x576xi8>>
        %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2432) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x1x576xi32>>
        %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c207360) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x1x49152xf32>>
        %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2368) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %4 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1x1x49152xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0], sizes = [49152, 1, 576], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<49152x1x576xi8>> -> tensor<49152x1x576xi8>
        %6 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0, 0], sizes = [1, 1, 576], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x1x576xi32>> -> tensor<1x1x576xi32>
        %7 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0, 0], sizes = [1, 1, 49152], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x1x49152xf32>> -> tensor<1x1x49152xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %9 = tensor.empty() : tensor<1x1x49152xf32>
        %10 = tensor.empty() : tensor<1x1x49152xi64>
        %11 = tensor.empty() : tensor<1x576x49152xi32>
        %12 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%5 : tensor<49152x1x576xi8>) outs(%11 : tensor<1x576x49152xi32>) {
        ^bb0(%in: i8, %out: i32):
          %16 = arith.extsi %in : i8 to i32
          linalg.yield %16 : i32
        } -> tensor<1x576x49152xi32>
        %13 = linalg.fill ins(%c0_i64 : i64) outs(%10 : tensor<1x1x49152xi64>) -> tensor<1x1x49152xi64>
        %14 = linalg.batch_matmul ins(%6, %12 : tensor<1x1x576xi32>, tensor<1x576x49152xi32>) outs(%13 : tensor<1x1x49152xi64>) -> tensor<1x1x49152xi64>
        %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> ()>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%14, %7, %8 : tensor<1x1x49152xi64>, tensor<1x1x49152xf32>, tensor<f32>) outs(%9 : tensor<1x1x49152xf32>) {
        ^bb0(%in: i64, %in_0: f32, %in_1: f32, %out: f32):
          %16 = arith.trunci %in : i64 to i32
          %17 = arith.sitofp %16 : i32 to f32
          %18 = arith.mulf %17, %in_0 : f32
          %19 = arith.mulf %18, %in_1 : f32
          linalg.yield %19 : f32
        } -> tensor<1x1x49152xf32>
        iree_tensor_ext.dispatch.tensor.store %15, %4, offsets = [0, 0, 0], sizes = [1, 1, 49152], strides = [1, 1, 1] : tensor<1x1x49152xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1x1x49152xf32>>
        return
      }
    }
  }
}
