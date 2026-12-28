hal.executable public @main$async_dispatch_7 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 8 : i64, dyn_fields = 2 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_7_reduction_576_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_7_reduction_576_f32() {
        %cst = arith.constant 0.000000e+00 : f32
        %cst_0 = arith.constant 5.760000e+02 : f32
        %cst_1 = arith.constant 9.99999974E-6 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %c0 = arith.constant 0 : index
        %c576 = arith.constant 576 : index
        %c29465216 = arith.constant 29465216 : index
        %c2944 = arith.constant 2944 : index
        %c3904 = arith.constant 3904 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xi8>>
        %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c576) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c29465216) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xf32>>
        %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c2944) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %4 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c3904) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<576xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0], sizes = [576], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xi8>> -> tensor<576xi8>
        %6 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %7 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0], sizes = [576], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xf32>> -> tensor<576xf32>
        %8 = tensor.empty() : tensor<f32>
        %9 = tensor.empty() : tensor<576xf32>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%5, %6 : tensor<576xi8>, tensor<f32>) outs(%9 : tensor<576xf32>) {
        ^bb0(%in: i8, %in_3: f32, %out: f32):
          %16 = arith.sitofp %in : i8 to f32
          %17 = arith.mulf %16, %in_3 : f32
          linalg.yield %17 : f32
        } -> tensor<576xf32>
        %11 = linalg.fill ins(%cst_2 : f32) outs(%8 : tensor<f32>) -> tensor<f32>
        %12 = linalg.fill ins(%cst : f32) outs(%8 : tensor<f32>) -> tensor<f32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%10 : tensor<576xf32>) outs(%12 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %16 = arith.mulf %in, %in : f32
          %17 = arith.addf %16, %out : f32
          linalg.yield %17 : f32
        } -> tensor<f32>
        %14 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%7, %10, %13 : tensor<576xf32>, tensor<576xf32>, tensor<f32>) outs(%9 : tensor<576xf32>) {
        ^bb0(%in: f32, %in_3: f32, %in_4: f32, %out: f32):
          %16 = arith.divf %in_4, %cst_0 : f32
          %17 = arith.addf %16, %cst_1 : f32
          %18 = math.rsqrt %17 : f32
          %19 = arith.mulf %in_3, %18 : f32
          %20 = arith.mulf %in, %19 : f32
          linalg.yield %20 : f32
        } -> tensor<576xf32>
        %15 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%14 : tensor<576xf32>) outs(%11 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %16 = math.absf %in : f32
          %17 = arith.maximumf %16, %out : f32
          linalg.yield %17 : f32
        } -> tensor<f32>
        iree_tensor_ext.dispatch.tensor.store %15, %3, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        iree_tensor_ext.dispatch.tensor.store %14, %4, offsets = [0], sizes = [576], strides = [1] : tensor<576xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<576xf32>>
        return
      }
    }
  }
}
