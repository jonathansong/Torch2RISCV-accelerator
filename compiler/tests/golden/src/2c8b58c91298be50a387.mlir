hal.executable public @main$async_dispatch_15 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 8 : i64, dyn_fields = 2 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_15_batch_matmul_1x1x192x576_i32xi32xi64 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_15_batch_matmul_1x1x192x576_i32xi32xi64() {
        %c0_i64 = arith.constant 0 : i64
        %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = arith.index_castui %0 : i32 to index
        %4 = arith.index_castui %1 : i32 to index
        %5 = arith.index_castui %2 : i32 to index
        %6:3 = util.assume.int 
            %3[<umin = 29909888, umax = 29909888, udiv = 29909888>, <umin = 33448832, umax = 33448832, udiv = 33448832>, <umin = 36987776, umax = 36987776, udiv = 36987776>, <umin = 40526720, umax = 40526720, udiv = 40526720>, <umin = 44065664, umax = 44065664, udiv = 44065664>, <umin = 47604608, umax = 47604608, udiv = 47604608>, <umin = 51143552, umax = 51143552, udiv = 51143552>, <umin = 54682496, umax = 54682496, udiv = 54682496>, <umin = 58221440, umax = 58221440, udiv = 58221440>, <umin = 61760384, umax = 61760384, udiv = 61760384>, <umin = 65299328, umax = 65299328, udiv = 65299328>, <umin = 68838272, umax = 68838272, udiv = 68838272>, <umin = 72377216, umax = 72377216, udiv = 72377216>, <umin = 75916160, umax = 75916160, udiv = 75916160>, <umin = 79455104, umax = 79455104, udiv = 79455104>, <umin = 82994048, umax = 82994048, udiv = 82994048>, <umin = 86532992, umax = 86532992, udiv = 86532992>, <umin = 90071936, umax = 90071936, udiv = 90071936>, <umin = 93610880, umax = 93610880, udiv = 93610880>, <umin = 97149824, umax = 97149824, udiv = 97149824>, <umin = 100688768, umax = 100688768, udiv = 100688768>, <umin = 104227712, umax = 104227712, udiv = 104227712>, <umin = 107766656, umax = 107766656, udiv = 107766656>, <umin = 111305600, umax = 111305600, udiv = 111305600>, <umin = 114844544, umax = 114844544, udiv = 114844544>, <umin = 118383488, umax = 118383488, udiv = 118383488>, <umin = 121922432, umax = 121922432, udiv = 121922432>, <umin = 125461376, umax = 125461376, udiv = 125461376>, <umin = 129000320, umax = 129000320, udiv = 129000320>, <umin = 132539264, umax = 132539264, udiv = 132539264>], 
            %4[<umin = 6208, umax = 6208, udiv = 6208>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>, <umin = 16960, umax = 16960, udiv = 16960>], 
            %5[<umin = 4672, umax = 4672, udiv = 4672>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>, <umin = 768, umax = 768, udiv = 768>]
          : index, index, index
        %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x1x576xi8>>
        %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x1x576xi32>>
        %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1x1x192xf32>>
        %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [192, 1, 576], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x1x576xi8>> -> tensor<192x1x576xi8>
        %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [1, 1, 576], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x1x576xi32>> -> tensor<1x1x576xi32>
        %12 = tensor.empty() : tensor<1x1x192xf32>
        %13 = tensor.empty() : tensor<1x1x192xi64>
        %14 = tensor.empty() : tensor<1x576x192xi32>
        %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%10 : tensor<192x1x576xi8>) outs(%14 : tensor<1x576x192xi32>) {
        ^bb0(%in: i8, %out: i32):
          %19 = arith.extsi %in : i8 to i32
          linalg.yield %19 : i32
        } -> tensor<1x576x192xi32>
        %16 = linalg.fill ins(%c0_i64 : i64) outs(%13 : tensor<1x1x192xi64>) -> tensor<1x1x192xi64>
        %17 = linalg.batch_matmul ins(%11, %15 : tensor<1x1x576xi32>, tensor<1x576x192xi32>) outs(%16 : tensor<1x1x192xi64>) -> tensor<1x1x192xi64>
        %18 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%17 : tensor<1x1x192xi64>) outs(%12 : tensor<1x1x192xf32>) {
        ^bb0(%in: i64, %out: f32):
          %19 = arith.trunci %in : i64 to i32
          %20 = arith.sitofp %19 : i32 to f32
          linalg.yield %20 : f32
        } -> tensor<1x1x192xf32>
        iree_tensor_ext.dispatch.tensor.store %18, %9, offsets = [0, 0, 0], sizes = [1, 1, 192], strides = [1, 1, 1] : tensor<1x1x192xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1x1x192xf32>>
        return
      }
    }
  }
}
