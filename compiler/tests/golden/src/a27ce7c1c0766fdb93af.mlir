hal.executable public @main$async_dispatch_895 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 8 : i64, dyn_fields = 2 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_895_elementwise_9x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_895_elementwise_9x64_f32() {
        %c3 = arith.constant 3 : index
        %c32 = arith.constant 32 : index
        %c1 = arith.constant 1 : index
        %c19264 = arith.constant 19264 : index
        %c3392 = arith.constant 3392 : index
        %c3648 = arith.constant 3648 : index
        %c16960 = arith.constant 16960 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c19264) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<9x2x32xf32>>
        %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c19264) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<9x64xf32>>
        %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c3392) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c3648) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %4 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c16960) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<9x64xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0], sizes = [9, 2, 32], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<9x2x32xf32>> -> tensor<9x2x32xf32>
        %6 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [9, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<9x64xf32>> -> tensor<9x64xf32>
        %7 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %9 = tensor.empty() : tensor<9x64xf32>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%6, %7, %8 : tensor<9x64xf32>, tensor<64xf32>, tensor<64xf32>) outs(%9 : tensor<9x64xf32>) {
        ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32):
          %11 = linalg.index 0 : index
          %12 = arith.remsi %11, %c3 : index
          %13 = arith.divsi %11, %c3 : index
          %14 = linalg.index 1 : index
          %15 = arith.remsi %13, %c3 : index
          %16 = arith.remsi %14, %c32 : index
          %17 = arith.divsi %14, %c32 : index
          %18 = arith.muli %15, %c3 overflow<nsw> : index
          %19 = arith.addi %18, %12 : index
          %20 = arith.subi %c1, %17 : index
          %extracted = tensor.extract %5[%19, %20, %16] : tensor<9x2x32xf32>
          %21 = arith.negf %extracted : f32
          %22 = arith.cmpi eq, %20, %c1 : index
          %23 = arith.select %22, %21, %extracted : f32
          %24 = arith.mulf %23, %in_1 : f32
          %25 = arith.mulf %in, %in_0 : f32
          %26 = arith.addf %25, %24 : f32
          linalg.yield %26 : f32
        } -> tensor<9x64xf32>
        iree_tensor_ext.dispatch.tensor.store %10, %4, offsets = [0, 0], sizes = [9, 64], strides = [1, 1] : tensor<9x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<9x64xf32>>
        return
      }
    }
  }
}
