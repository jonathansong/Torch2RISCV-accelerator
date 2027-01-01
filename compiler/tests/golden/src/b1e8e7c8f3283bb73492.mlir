hal.executable public @prefill$async_dispatch_145 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 64 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_145_elementwise_broadcast_1024_f32xi32xf32xi32xf32xi32xf32xi32xf32xi32xf32xi32xf32xi32xf32xi32xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_145_elementwise_broadcast_1024_f32xi32xf32xi32xf32xi32xf32xi32xf32xi32xf32xi32xf32xi32xf32xi32xf32() {
        %c64 = arith.constant 64 : index
        %cst = arith.constant 0.000000e+00 : f32
        %c16 = arith.constant 16 : index
        %c127492 = arith.constant 127492 : index
        %c124480 = arith.constant 124480 : index
        %c360448 = arith.constant 360448 : index
        %c102976 = arith.constant 102976 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c127492) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8xi32>>
        %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c124480) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x1x8xf32>>
        %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c360448) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xf32>>
        %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c102976) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xf32>>
        %4 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [160, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xf32>> -> tensor<160x1024xf32>
        %5 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [11, 7], sizes = [1, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8xi32>> -> tensor<i32>
        %6 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [11, 0, 7], sizes = [1, 1, 1], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x1x8xf32>> -> tensor<f32>
        %7 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [11, 6], sizes = [1, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8xi32>> -> tensor<i32>
        %8 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [11, 0, 6], sizes = [1, 1, 1], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x1x8xf32>> -> tensor<f32>
        %9 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [11, 5], sizes = [1, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8xi32>> -> tensor<i32>
        %10 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [11, 0, 5], sizes = [1, 1, 1], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x1x8xf32>> -> tensor<f32>
        %11 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [11, 4], sizes = [1, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8xi32>> -> tensor<i32>
        %12 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [11, 0, 4], sizes = [1, 1, 1], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x1x8xf32>> -> tensor<f32>
        %13 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [11, 3], sizes = [1, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8xi32>> -> tensor<i32>
        %14 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [11, 0, 3], sizes = [1, 1, 1], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x1x8xf32>> -> tensor<f32>
        %15 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [11, 2], sizes = [1, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8xi32>> -> tensor<i32>
        %16 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [11, 0, 2], sizes = [1, 1, 1], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x1x8xf32>> -> tensor<f32>
        %17 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [11, 1], sizes = [1, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8xi32>> -> tensor<i32>
        %18 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [11, 0, 1], sizes = [1, 1, 1], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x1x8xf32>> -> tensor<f32>
        %19 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [11, 0], sizes = [1, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8xi32>> -> tensor<i32>
        %20 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [11, 0, 0], sizes = [1, 1, 1], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x1x8xf32>> -> tensor<f32>
        %21 = tensor.empty() : tensor<1024xf32>
        %22 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%20, %19, %18, %17, %16, %15, %14, %13, %12, %11, %10, %9, %8, %7, %6, %5 : tensor<f32>, tensor<i32>, tensor<f32>, tensor<i32>, tensor<f32>, tensor<i32>, tensor<f32>, tensor<i32>, tensor<f32>, tensor<i32>, tensor<f32>, tensor<i32>, tensor<f32>, tensor<i32>, tensor<f32>, tensor<i32>) outs(%21 : tensor<1024xf32>) {
        ^bb0(%in: f32, %in_0: i32, %in_1: f32, %in_2: i32, %in_3: f32, %in_4: i32, %in_5: f32, %in_6: i32, %in_7: f32, %in_8: i32, %in_9: f32, %in_10: i32, %in_11: f32, %in_12: i32, %in_13: f32, %in_14: i32, %out: f32):
          %23 = linalg.index 0 : index
          %24 = arith.remsi %23, %c16 : index
          %25 = arith.divsi %23, %c16 : index
          %26 = arith.remsi %25, %c64 : index
          %27 = arith.muli %26, %c16 overflow<nsw> : index
          %28 = arith.addi %27, %24 : index
          %29 = arith.index_cast %in_0 : i32 to index
          %extracted = tensor.extract %4[%29, %28] : tensor<160x1024xf32>
          %30 = arith.mulf %in, %extracted : f32
          %31 = arith.addf %30, %cst : f32
          %32 = arith.index_cast %in_2 : i32 to index
          %extracted_15 = tensor.extract %4[%32, %28] : tensor<160x1024xf32>
          %33 = arith.mulf %in_1, %extracted_15 : f32
          %34 = arith.addf %31, %33 : f32
          %35 = arith.index_cast %in_4 : i32 to index
          %extracted_16 = tensor.extract %4[%35, %28] : tensor<160x1024xf32>
          %36 = arith.mulf %in_3, %extracted_16 : f32
          %37 = arith.addf %34, %36 : f32
          %38 = arith.index_cast %in_6 : i32 to index
          %extracted_17 = tensor.extract %4[%38, %28] : tensor<160x1024xf32>
          %39 = arith.mulf %in_5, %extracted_17 : f32
          %40 = arith.addf %37, %39 : f32
          %41 = arith.index_cast %in_8 : i32 to index
          %extracted_18 = tensor.extract %4[%41, %28] : tensor<160x1024xf32>
          %42 = arith.mulf %in_7, %extracted_18 : f32
          %43 = arith.addf %40, %42 : f32
          %44 = arith.index_cast %in_10 : i32 to index
          %extracted_19 = tensor.extract %4[%44, %28] : tensor<160x1024xf32>
          %45 = arith.mulf %in_9, %extracted_19 : f32
          %46 = arith.addf %43, %45 : f32
          %47 = arith.index_cast %in_12 : i32 to index
          %extracted_20 = tensor.extract %4[%47, %28] : tensor<160x1024xf32>
          %48 = arith.mulf %in_11, %extracted_20 : f32
          %49 = arith.addf %46, %48 : f32
          %50 = arith.index_cast %in_14 : i32 to index
          %extracted_21 = tensor.extract %4[%50, %28] : tensor<160x1024xf32>
          %51 = arith.mulf %in_13, %extracted_21 : f32
          %52 = arith.addf %49, %51 : f32
          linalg.yield %52 : f32
        } -> tensor<1024xf32>
        iree_tensor_ext.dispatch.tensor.store %22, %3, offsets = [0], sizes = [1024], strides = [1] : tensor<1024xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xf32>>
        return
      }
    }
  }
}
