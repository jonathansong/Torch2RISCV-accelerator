hal.executable public @prefill_all$async_dispatch_1911 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill_all$async_dispatch_1911_matmul_like_16x16384x16x640_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill_all$async_dispatch_1911_matmul_like_16x16384x16x640_i8xi8xi32() {
        %c0_i32 = arith.constant 0 : i32
        %c41024 = arith.constant 41024 : index
        %c0 = arith.constant 0 : index
        %c205312 = arith.constant 205312 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c41024) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x640xi8>>
        %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x640x16xi8>>
        %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c205312) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x16xf32>>
        %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>
        %4 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16384x16xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [16, 640], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x640xi8>> -> tensor<16x640xi8>
        %6 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0, 0], sizes = [16384, 640, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x640x16xi8>> -> tensor<16384x640x16xi8>
        %7 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [16384, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x16xf32>> -> tensor<16384x16xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>> -> tensor<16xf32>
        %9 = tensor.empty() : tensor<16x16384x16xf32>
        %10 = tensor.empty() : tensor<16x16384x16xi32>
        %11 = linalg.fill ins(%c0_i32 : i32) outs(%10 : tensor<16x16384x16xi32>) -> tensor<16x16384x16xi32>
        %12 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%5, %6 : tensor<16x640xi8>, tensor<16384x640x16xi8>) outs(%11 : tensor<16x16384x16xi32>) {
        ^bb0(%in: i8, %in_0: i8, %out: i32):
          %14 = arith.extsi %in : i8 to i32
          %15 = arith.extsi %in_0 : i8 to i32
          %16 = arith.muli %14, %15 : i32
          %17 = arith.addi %out, %16 : i32
          linalg.yield %17 : i32
        } -> tensor<16x16384x16xi32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%12, %7, %8 : tensor<16x16384x16xi32>, tensor<16384x16xf32>, tensor<16xf32>) outs(%9 : tensor<16x16384x16xf32>) {
        ^bb0(%in: i32, %in_0: f32, %in_1: f32, %out: f32):
          %14 = arith.sitofp %in : i32 to f32
          %15 = arith.mulf %14, %in_0 : f32
          %16 = arith.mulf %15, %in_1 : f32
          linalg.yield %16 : f32
        } -> tensor<16x16384x16xf32>
        iree_tensor_ext.dispatch.tensor.store %13, %4, offsets = [0, 0, 0], sizes = [16, 16384, 16], strides = [1, 1, 1] : tensor<16x16384x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16384x16xf32>>
        return
      }
    }
  }
}
