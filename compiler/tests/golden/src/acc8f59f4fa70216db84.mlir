hal.executable public @prefill$async_dispatch_160 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_160_elementwise_256_f32xi64xf32xf32xf32xi8 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_160_elementwise_256_f32xi64xf32xf32xf32xi8() {
        %c0 = arith.constant 0 : index
        %cst = arith.constant 0.000000e+00 : f32
        %cst_0 = arith.constant 0x7F800000 : f32
        %cst_1 = arith.constant 3.40282347E+38 : f32
        %cst_2 = arith.constant 0xFF800000 : f32
        %cst_3 = arith.constant -3.40282347E+38 : f32
        %cst_4 = arith.constant -1.270000e+02 : f32
        %cst_5 = arith.constant 1.270000e+02 : f32
        %c2 = arith.constant 2 : index
        %c128 = arith.constant 128 : index
        %c1 = arith.constant 1 : index
        %c1131008 = arith.constant 1131008 : index
        %c1655296 = arith.constant 1655296 : index
        %c3237376 = arith.constant 3237376 : index
        %c33920 = arith.constant 33920 : index
        %c235520 = arith.constant 235520 : index
        %c236544 = arith.constant 236544 : index
        %c40064 = arith.constant 40064 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>>
        %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c1131008) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x256xf32>>
        %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c1655296) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x256xf32>>
        %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c33920) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x1x1x128x2x1xf32>>
        %4 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c33920) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %5 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c3237376) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %6 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c235520) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xf32>>
        %7 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%c236544) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xf32>>
        %8 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%c40064) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xi8>>
        %9 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [512, 256], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x256xf32>> -> tensor<512x256xf32>
        %10 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [512, 256], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x256xf32>> -> tensor<512x256xf32>
        %11 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 128, 2, 1], strides = [1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x1x1x128x2x1xf32>> -> tensor<1x1x1x128x2x1xf32>
        %12 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %13 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %14 = tensor.empty() : tensor<256xi8>
        %15 = tensor.empty() : tensor<256xf32>
        %16 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [12], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %17:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%12, %16, %13 : tensor<256xf32>, tensor<i64>, tensor<256xf32>) outs(%15, %15, %14 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_6: i64, %in_7: f32, %out: f32, %out_8: f32, %out_9: i8):
          %18 = linalg.index 0 : index
          %19 = arith.index_cast %in_6 : i64 to index
          %extracted = tensor.extract %9[%19, %18] : tensor<512x256xf32>
          %extracted_10 = tensor.extract %10[%19, %18] : tensor<512x256xf32>
          %20 = arith.remsi %18, %c2 : index
          %21 = arith.divsi %18, %c2 : index
          %22 = arith.remsi %21, %c128 : index
          %23 = arith.subi %c1, %20 : index
          %extracted_11 = tensor.extract %11[%c0, %c0, %c0, %22, %23, %c0] : tensor<1x1x1x128x2x1xf32>
          %24 = arith.negf %extracted_11 : f32
          %25 = arith.cmpi eq, %23, %c1 : index
          %26 = arith.select %25, %24, %extracted_11 : f32
          %27 = arith.mulf %26, %extracted : f32
          %28 = arith.mulf %in, %extracted_10 : f32
          %29 = arith.addf %28, %27 : f32
          %30 = arith.mulf %29, %in_7 : f32
          %31 = arith.cmpf une, %30, %30 : f32
          %32 = arith.select %31, %cst, %30 : f32
          %33 = arith.cmpf oeq, %32, %cst_0 : f32
          %34 = arith.select %33, %cst_1, %32 : f32
          %35 = arith.cmpf oeq, %34, %cst_2 : f32
          %36 = arith.select %35, %cst_3, %34 : f32
          %37 = math.roundeven %36 : f32
          %38 = arith.cmpf ult, %37, %cst_4 : f32
          %39 = arith.select %38, %cst_4, %37 : f32
          %40 = arith.cmpf ugt, %39, %cst_5 : f32
          %41 = arith.select %40, %cst_5, %39 : f32
          %42 = arith.fptosi %41 : f32 to i8
          linalg.yield %extracted, %extracted_10, %42 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        iree_tensor_ext.dispatch.tensor.store %17#0, %6, offsets = [0], sizes = [256], strides = [1] : tensor<256xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xf32>>
        iree_tensor_ext.dispatch.tensor.store %17#1, %7, offsets = [0], sizes = [256], strides = [1] : tensor<256xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xf32>>
        iree_tensor_ext.dispatch.tensor.store %17#2, %8, offsets = [0], sizes = [256], strides = [1] : tensor<256xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256xi8>>
        return
      }
    }
  }
}
