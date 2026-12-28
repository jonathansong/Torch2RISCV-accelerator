hal.executable public @main$async_dispatch_25 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 8 : i64, dyn_fields = 2 : i64, max_dynamic = 256 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_25_scatter_1x3x256x64xf32_dispatch_tensor_store ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_25_scatter_1x3x256x64xf32_dispatch_tensor_store() {
        %c1 = arith.constant 1 : index
        %c3392 = arith.constant 3392 : index
        %c3648 = arith.constant 3648 : index
        %c5440 = arith.constant 5440 : index
        %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) ordinal(3) : i32
        %4 = arith.index_castui %0 : i32 to index
        %5 = arith.index_castui %1 : i32 to index
        %6 = arith.index_castui %2 : i32 to index
        %7 = arith.index_castui %3 : i32 to index
        %8:4 = util.assume.int 
            %4[<umin = 3904, umax = 3904, udiv = 3904>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>], 
            %5[<umin = 3008, umax = 3008, udiv = 3008>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>, <umin = 13952, umax = 13952, udiv = 13952>], 
            %6[<umin = 956160, umax = 956160, udiv = 956160>, <umin = 937728, umax = 937728, udiv = 937728>, <umin = 919296, umax = 919296, udiv = 919296>, <umin = 900864, umax = 900864, udiv = 900864>, <umin = 882432, umax = 882432, udiv = 882432>, <umin = 864000, umax = 864000, udiv = 864000>, <umin = 845568, umax = 845568, udiv = 845568>, <umin = 827136, umax = 827136, udiv = 827136>, <umin = 808704, umax = 808704, udiv = 808704>, <umin = 790272, umax = 790272, udiv = 790272>, <umin = 771840, umax = 771840, udiv = 771840>, <umin = 753408, umax = 753408, udiv = 753408>, <umin = 734976, umax = 734976, udiv = 734976>, <umin = 716544, umax = 716544, udiv = 716544>, <umin = 698112, umax = 698112, udiv = 698112>, <umin = 679680, umax = 679680, udiv = 679680>, <umin = 661248, umax = 661248, udiv = 661248>, <umin = 642816, umax = 642816, udiv = 642816>, <umin = 624384, umax = 624384, udiv = 624384>, <umin = 605952, umax = 605952, udiv = 605952>, <umin = 587520, umax = 587520, udiv = 587520>, <umin = 569088, umax = 569088, udiv = 569088>, <umin = 550656, umax = 550656, udiv = 550656>, <umin = 532224, umax = 532224, udiv = 532224>, <umin = 513792, umax = 513792, udiv = 513792>, <umin = 495360, umax = 495360, udiv = 495360>, <umin = 476928, umax = 476928, udiv = 476928>, <umin = 458496, umax = 458496, udiv = 458496>, <umin = 440064, umax = 440064, udiv = 440064>, <umin = 421632, umax = 421632, udiv = 421632>], 
            %7[<umin = 0, umax = 0>, <umin = 393216, umax = 393216, udiv = 393216>, <umin = 786432, umax = 786432, udiv = 786432>, <umin = 1179648, umax = 1179648, udiv = 1179648>, <umin = 1572864, umax = 1572864, udiv = 1572864>, <umin = 1966080, umax = 1966080, udiv = 1966080>, <umin = 2359296, umax = 2359296, udiv = 2359296>, <umin = 2752512, umax = 2752512, udiv = 2752512>, <umin = 3145728, umax = 3145728, udiv = 3145728>, <umin = 3538944, umax = 3538944, udiv = 3538944>, <umin = 3932160, umax = 3932160, udiv = 3932160>, <umin = 4325376, umax = 4325376, udiv = 4325376>, <umin = 4718592, umax = 4718592, udiv = 4718592>, <umin = 5111808, umax = 5111808, udiv = 5111808>, <umin = 5505024, umax = 5505024, udiv = 5505024>, <umin = 5898240, umax = 5898240, udiv = 5898240>, <umin = 6291456, umax = 6291456, udiv = 6291456>, <umin = 6684672, umax = 6684672, udiv = 6684672>, <umin = 7077888, umax = 7077888, udiv = 7077888>, <umin = 7471104, umax = 7471104, udiv = 7471104>, <umin = 7864320, umax = 7864320, udiv = 7864320>, <umin = 8257536, umax = 8257536, udiv = 8257536>, <umin = 8650752, umax = 8650752, udiv = 8650752>, <umin = 9043968, umax = 9043968, udiv = 9043968>, <umin = 9437184, umax = 9437184, udiv = 9437184>, <umin = 9830400, umax = 9830400, udiv = 9830400>, <umin = 10223616, umax = 10223616, udiv = 10223616>, <umin = 10616832, umax = 10616832, udiv = 10616832>, <umin = 11010048, umax = 11010048, udiv = 11010048>, <umin = 11403264, umax = 11403264, udiv = 11403264>]
          : index, index, index, index
        %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x2x32xf32>>
        %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(1) alignment(64) offset(%8#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x2x32xf32>>
        %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(0) alignment(64) offset(%c3392) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x32xf32>>
        %13 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(0) alignment(64) offset(%c3648) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x32xf32>>
        %14 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(0) alignment(64) offset(%c5440) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x2x32x4xi64>>
        %15 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>], flags = Indirect>) binding(2) alignment(64) offset(%8#3) flags("None") : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<1x3x256x64xf32>>
        %16 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0, 0], sizes = [3, 2, 32], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x2x32xf32>> -> tensor<3x2x32xf32>
        %17 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0, 0], sizes = [3, 2, 32], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x2x32xf32>> -> tensor<3x2x32xf32>
        %18 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %19 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0], sizes = [2, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x32xf32>> -> tensor<2x32xf32>
        %20 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0, 0], sizes = [2, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x32xf32>> -> tensor<2x32xf32>
        %21 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0, 0, 0, 0], sizes = [3, 2, 32, 4], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x2x32x4xi64>> -> tensor<3x2x32x4xi64>
        %22 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [0, 0, 0, 0], sizes = [1, 3, 256, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<1x3x256x64xf32>> -> tensor<1x3x256x64xf32>
        %23 = tensor.empty() : tensor<3x2x32xf32>
        %24 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> ()>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%16, %17, %18 : tensor<3x2x32xf32>, tensor<3x2x32xf32>, tensor<f32>) outs(%23 : tensor<3x2x32xf32>) {
        ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32):
          %27 = arith.mulf %in, %in_0 : f32
          %28 = arith.mulf %27, %in_1 : f32
          linalg.yield %28 : f32
        } -> tensor<3x2x32xf32>
        %25 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%24, %19, %20 : tensor<3x2x32xf32>, tensor<2x32xf32>, tensor<2x32xf32>) outs(%23 : tensor<3x2x32xf32>) {
        ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32):
          %27 = linalg.index 0 : index
          %28 = linalg.index 1 : index
          %29 = linalg.index 2 : index
          %30 = arith.subi %c1, %28 : index
          %extracted = tensor.extract %24[%27, %30, %29] : tensor<3x2x32xf32>
          %31 = arith.negf %extracted : f32
          %32 = arith.cmpi eq, %30, %c1 : index
          %33 = arith.select %32, %31, %extracted : f32
          %34 = arith.mulf %33, %in_1 : f32
          %35 = arith.mulf %in, %in_0 : f32
          %36 = arith.addf %35, %34 : f32
          linalg.yield %36 : f32
        } -> tensor<3x2x32xf32>
        %26 = iree_linalg_ext.scatter dimension_map = [0, 1, 2, 3] unique_indices(true) ins(%25, %21 : tensor<3x2x32xf32>, tensor<3x2x32x4xi64>) outs(%22 : tensor<1x3x256x64xf32>) {
        ^bb0(%arg0: f32, %arg1: f32):
          iree_linalg_ext.yield %arg0 : f32
        } -> tensor<1x3x256x64xf32>
        iree_tensor_ext.dispatch.tensor.store %26, %15, offsets = [0, 0, 0, 0], sizes = [1, 3, 256, 64], strides = [1, 1, 1, 1] : tensor<1x3x256x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<1x3x256x64xf32>>
        return
      }
    }
  }
}
