hal.executable public @main$async_dispatch_16 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 8 : i64, dyn_fields = 2 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_16_elementwise_9x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_16_elementwise_9x64_f32() {
        %c1 = arith.constant 1 : index
        %c3 = arith.constant 3 : index
        %c32 = arith.constant 32 : index
        %c3392 = arith.constant 3392 : index
        %c3648 = arith.constant 3648 : index
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %0 : i32 to index
        %4 = arith.index_castui %1 : i32 to index
        %5:3 = util.assume.int 
            %2[<umin = 8512, umax = 8512, udiv = 8512>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>], 
            %3[<umin = 8512, umax = 8512, udiv = 8512>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>, <umin = 19264, umax = 19264, udiv = 19264>], 
            %4[<umin = 12352, umax = 12352, udiv = 12352>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>]
          : index, index, index
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%5#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<9x2x32xf32>>
        %7 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%5#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<9x64xf32>>
        %8 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c3392) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %9 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c3648) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %10 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%5#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<9x64xf32>>
        %11 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0, 0, 0], sizes = [9, 2, 32], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<9x2x32xf32>> -> tensor<9x2x32xf32>
        %12 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [9, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<9x64xf32>> -> tensor<9x64xf32>
        %13 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %14 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %15 = tensor.empty() : tensor<9x64xf32>
        %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%12, %13, %14 : tensor<9x64xf32>, tensor<64xf32>, tensor<64xf32>) outs(%15 : tensor<9x64xf32>) {
        ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32):
          %17 = linalg.index 0 : index
          %18 = arith.remsi %17, %c3 : index
          %19 = arith.divsi %17, %c3 : index
          %20 = linalg.index 1 : index
          %21 = arith.remsi %20, %c32 : index
          %22 = arith.divsi %20, %c32 : index
          %23 = arith.remsi %19, %c3 : index
          %24 = arith.muli %23, %c3 overflow<nsw> : index
          %25 = arith.addi %18, %24 : index
          %26 = arith.subi %c1, %22 : index
          %extracted = tensor.extract %11[%25, %26, %21] : tensor<9x2x32xf32>
          %27 = arith.negf %extracted : f32
          %28 = arith.cmpi eq, %26, %c1 : index
          %29 = arith.select %28, %27, %extracted : f32
          %30 = arith.mulf %29, %in_1 : f32
          %31 = arith.mulf %in, %in_0 : f32
          %32 = arith.addf %31, %30 : f32
          linalg.yield %32 : f32
        } -> tensor<9x64xf32>
        iree_tensor_ext.dispatch.tensor.store %16, %10, offsets = [0, 0], sizes = [9, 64], strides = [1, 1] : tensor<9x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<9x64xf32>>
        return
      }
    }
  }
}
