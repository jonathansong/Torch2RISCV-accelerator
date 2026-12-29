hal.executable public @main$async_dispatch_14 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_14_matmul_like_8x4xDx16x64_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2, %arg3)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_14_matmul_like_8x4xDx16x64_i32() {
        %c16 = arith.constant 16 : index
        %cst = arith.constant 1.250000e-01 : f32
        %cst_0 = arith.constant 1.000000e+00 : f32
        %cst_1 = arith.constant 0.000000e+00 : f32
        %cst_2 = arith.constant 0x7F800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0xFF800000 : f32
        %cst_5 = arith.constant -3.40282347E+38 : f32
        %cst_6 = arith.constant -1.270000e+02 : f32
        %cst_7 = arith.constant 1.270000e+02 : f32
        %c1 = arith.constant 1 : index
        %cst_8 = arith.constant 0.00787401571 : f32
        %c0 = arith.constant 0 : index
        %c8192 = arith.constant 8192 : index
        %c8448 = arith.constant 8448 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
        %7 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
        %8 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(8) : i32
        %9 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(9) : i32
        %10 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(10) : i32
        %11 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(11) : i32
        %12 = arith.index_castui %0 : i32 to index
        %13 = arith.index_castui %1 : i32 to index
        %14 = arith.index_castui %2 : i32 to index
        %15 = arith.index_castui %3 : i32 to index
        %16 = arith.index_castui %4 : i32 to index
        %17 = arith.index_castui %5 : i32 to index
        %18 = arith.index_castui %6 : i32 to index
        %19 = arith.index_castui %7 : i32 to index
        %20 = arith.index_castui %8 : i32 to index
        %21 = arith.index_castui %9 : i32 to index
        %22 = arith.index_castui %10 : i32 to index
        %23 = arith.bitcast %11 : i32 to f32
        %24:11 = util.assume.int 
            %12[<umin = 8768, umax = 8768, udiv = 8768>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>], 
            %13[<umin = 8704, umax = 8704, udiv = 8704>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>], 
            %14[<umin = 385024, umax = 385024, udiv = 385024>, <umin = 360448, umax = 360448, udiv = 360448>, <umin = 335872, umax = 335872, udiv = 335872>, <umin = 311296, umax = 311296, udiv = 311296>, <umin = 286720, umax = 286720, udiv = 286720>, <umin = 262144, umax = 262144, udiv = 262144>, <umin = 237568, umax = 237568, udiv = 237568>, <umin = 212992, umax = 212992, udiv = 212992>, <umin = 188416, umax = 188416, udiv = 188416>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 139264, umax = 139264, udiv = 139264>, <umin = 114688, umax = 114688, udiv = 114688>, <umin = 90112, umax = 90112, udiv = 90112>, <umin = 65536, umax = 65536, udiv = 65536>, <umin = 40960, umax = 40960, udiv = 40960>, <umin = 16384, umax = 16384, udiv = 16384>], 
            %15[<umin = 3975168, umax = 3975168, udiv = 3975168>, <umin = 3966976, umax = 3966976, udiv = 3966976>, <umin = 3958784, umax = 3958784, udiv = 3958784>, <umin = 3950592, umax = 3950592, udiv = 3950592>, <umin = 3942400, umax = 3942400, udiv = 3942400>, <umin = 3934208, umax = 3934208, udiv = 3934208>, <umin = 3926016, umax = 3926016, udiv = 3926016>, <umin = 3917824, umax = 3917824, udiv = 3917824>, <umin = 3909632, umax = 3909632, udiv = 3909632>, <umin = 3901440, umax = 3901440, udiv = 3901440>, <umin = 3893248, umax = 3893248, udiv = 3893248>, <umin = 3885056, umax = 3885056, udiv = 3885056>, <umin = 3876864, umax = 3876864, udiv = 3876864>, <umin = 3868672, umax = 3868672, udiv = 3868672>, <umin = 3860480, umax = 3860480, udiv = 3860480>, <umin = 3852288, umax = 3852288, udiv = 3852288>], 
            %16[<umin = 17842176, umax = 17842176, udiv = 17842176>, <umin = 19963904, umax = 19963904, udiv = 19963904>, <umin = 22085632, umax = 22085632, udiv = 22085632>, <umin = 24207360, umax = 24207360, udiv = 24207360>, <umin = 26329088, umax = 26329088, udiv = 26329088>, <umin = 28450816, umax = 28450816, udiv = 28450816>, <umin = 30572544, umax = 30572544, udiv = 30572544>, <umin = 32694272, umax = 32694272, udiv = 32694272>, <umin = 34816000, umax = 34816000, udiv = 34816000>, <umin = 36937728, umax = 36937728, udiv = 36937728>, <umin = 39059456, umax = 39059456, udiv = 39059456>, <umin = 41181184, umax = 41181184, udiv = 41181184>, <umin = 43302912, umax = 43302912, udiv = 43302912>, <umin = 45424640, umax = 45424640, udiv = 45424640>, <umin = 47546368, umax = 47546368, udiv = 47546368>, <umin = 49668096, umax = 49668096, udiv = 49668096>], 
            %17[<umin = 16785408, umax = 16785408, udiv = 16785408>, <umin = 18907136, umax = 18907136, udiv = 18907136>, <umin = 21028864, umax = 21028864, udiv = 21028864>, <umin = 23150592, umax = 23150592, udiv = 23150592>, <umin = 25272320, umax = 25272320, udiv = 25272320>, <umin = 27394048, umax = 27394048, udiv = 27394048>, <umin = 29515776, umax = 29515776, udiv = 29515776>, <umin = 31637504, umax = 31637504, udiv = 31637504>, <umin = 33759232, umax = 33759232, udiv = 33759232>, <umin = 35880960, umax = 35880960, udiv = 35880960>, <umin = 38002688, umax = 38002688, udiv = 38002688>, <umin = 40124416, umax = 40124416, udiv = 40124416>, <umin = 42246144, umax = 42246144, udiv = 42246144>, <umin = 44367872, umax = 44367872, udiv = 44367872>, <umin = 46489600, umax = 46489600, udiv = 46489600>, <umin = 48611328, umax = 48611328, udiv = 48611328>], 
            %18[<umin = 16960, umax = 16960, udiv = 16960>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>], 
            %19[<umin = 17024, umax = 17024, udiv = 17024>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>], 
            %20<umin = 0, umax = 129>, 
            %21<umin = 0, umax = 2064, udiv = 16>, 
            %22<umin = 0, umax = 2064>
          : index, index, index, index, index, index, index, index, index, index, index
        %25 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%24#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xi32>>
        %26 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%24#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xf32>>
        %27 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%24#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %28 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c8192) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %29 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c8448) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %30 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%24#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>>
        %31 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%24#4) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x130x64x16xi8>>
        %32 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>>
        %33 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%24#5) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x2064x16xi8>>
        %34 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%24#6) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %35 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%24#7) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048xi8>>
        %36 = iree_tensor_ext.dispatch.workload.ordinal %24#8, 0 : index
        %37 = iree_tensor_ext.dispatch.workload.ordinal %24#9, 1 : index
        %38 = iree_tensor_ext.dispatch.workload.ordinal %24#10, 2 : index
        %39 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0], sizes = [2048], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xi32>> -> tensor<2048xi32>
        %40 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [0], sizes = [2048], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xf32>> -> tensor<2048xf32>
        %41 = iree_tensor_ext.dispatch.tensor.load %27, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %42 = iree_tensor_ext.dispatch.tensor.load %28, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %43 = iree_tensor_ext.dispatch.tensor.load %29, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %44 = iree_tensor_ext.dispatch.tensor.load %30, offsets = [0, 0], sizes = [32, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>> -> tensor<32x64xf32>
        %45 = iree_tensor_ext.dispatch.tensor.load %32, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>> -> tensor<i64>
        %46 = util.assume.int %36<umin = 0, umax = 2048> : index
        %47 = util.assume.int %37<umin = 0, umax = 2048> : index
        %48 = util.assume.int %38<umin = 0, umax = 2048> : index
        %49 = tensor.empty() : tensor<2048xf32>
        %50 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%39, %40, %41 : tensor<2048xi32>, tensor<2048xf32>, tensor<f32>) outs(%49 : tensor<2048xf32>) {
        ^bb0(%in: i32, %in_16: f32, %in_17: f32, %out: f32):
          %90 = arith.sitofp %in : i32 to f32
          %91 = arith.mulf %90, %in_16 : f32
          %92 = arith.mulf %in_17, %cst_8 : f32
          %93 = arith.mulf %91, %92 : f32
          linalg.yield %93 : f32
        } -> tensor<2048xf32>
        %expanded = tensor.expand_shape %50 [[0, 1, 2, 3, 4, 5]] output_shape [1, 32, 1, 32, 2, 1] : tensor<2048xf32> into tensor<1x32x1x32x2x1xf32>
        %51 = tensor.empty() : tensor<1x32x1x32x2x1xf32>
        %52 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%51 : tensor<1x32x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %90 = linalg.index 1 : index
          %91 = linalg.index 3 : index
          %92 = linalg.index 4 : index
          %93 = arith.subi %c1, %92 : index
          %extracted = tensor.extract %expanded[%c0, %90, %c0, %91, %93, %c0] : tensor<1x32x1x32x2x1xf32>
          %94 = arith.negf %extracted : f32
          %95 = arith.cmpi eq, %93, %c1 : index
          %96 = arith.select %95, %94, %extracted : f32
          linalg.yield %96 : f32
        } -> tensor<1x32x1x32x2x1xf32>
        %collapsed = tensor.collapse_shape %52 [[0, 1, 2], [3, 4, 5]] : tensor<1x32x1x32x2x1xf32> into tensor<32x64xf32>
        %expanded_9 = tensor.expand_shape %50 [[0, 1]] output_shape [32, 64] : tensor<2048xf32> into tensor<32x64xf32>
        %53 = tensor.empty() : tensor<32xf32>
        %54 = linalg.fill ins(%cst_4 : f32) outs(%53 : tensor<32xf32>) -> tensor<32xf32>
        %55 = tensor.empty() : tensor<32x64xf32>
        %56 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%expanded_9, %42, %collapsed, %43, %44 : tensor<32x64xf32>, tensor<64xf32>, tensor<32x64xf32>, tensor<64xf32>, tensor<32x64xf32>) outs(%55 : tensor<32x64xf32>) {
        ^bb0(%in: f32, %in_16: f32, %in_17: f32, %in_18: f32, %in_19: f32, %out: f32):
          %90 = arith.mulf %in_17, %in_18 : f32
          %91 = arith.mulf %in, %in_16 : f32
          %92 = arith.addf %91, %90 : f32
          %93 = arith.mulf %92, %in_19 : f32
          linalg.yield %93 : f32
        } -> tensor<32x64xf32>
        %57 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%56 : tensor<32x64xf32>) outs(%54 : tensor<32xf32>) {
        ^bb0(%in: f32, %out: f32):
          %90 = math.absf %in : f32
          %91 = arith.maximumf %90, %out : f32
          linalg.yield %91 : f32
        } -> tensor<32xf32>
        %58 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%57 : tensor<32xf32>) outs(%53 : tensor<32xf32>) {
        ^bb0(%in: f32, %out: f32):
          %90 = arith.mulf %in, %cst_8 : f32
          linalg.yield %90 : f32
        } -> tensor<32xf32>
        %59 = tensor.empty() : tensor<32x64xi32>
        %60 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%56, %58 : tensor<32x64xf32>, tensor<32xf32>) outs(%59 : tensor<32x64xi32>) {
        ^bb0(%in: f32, %in_16: f32, %out: i32):
          %90 = arith.divf %cst_0, %in_16 : f32
          %91 = arith.mulf %in, %90 : f32
          %92 = arith.cmpf une, %91, %91 : f32
          %93 = arith.select %92, %cst_1, %91 : f32
          %94 = arith.cmpf oeq, %93, %cst_2 : f32
          %95 = arith.select %94, %cst_3, %93 : f32
          %96 = arith.cmpf oeq, %95, %cst_4 : f32
          %97 = arith.select %96, %cst_5, %95 : f32
          %98 = math.roundeven %97 : f32
          %99 = arith.cmpf ult, %98, %cst_6 : f32
          %100 = arith.select %99, %cst_6, %98 : f32
          %101 = arith.cmpf ugt, %100, %cst_7 : f32
          %102 = arith.select %101, %cst_7, %100 : f32
          %103 = arith.fptosi %102 : f32 to i8
          %104 = arith.extsi %103 : i8 to i32
          linalg.yield %104 : i32
        } -> tensor<32x64xi32>
        %expanded_10 = tensor.expand_shape %58 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %expanded_11 = tensor.expand_shape %60 [[0, 1], [2]] output_shape [8, 4, 64] : tensor<32x64xi32> into tensor<8x4x64xi32>
        %61 = tensor.empty(%46) : tensor<8x4x?x16xf32>
        %62 = tensor.empty(%46) : tensor<8x4x?x16xi32>
        %63 = tensor.empty(%46) : tensor<8x?x64x16xi32>
        %64 = iree_tensor_ext.dispatch.tensor.load %31, offsets = [0, 1, 0, 0], sizes = [8, %46, 64, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x130x64x16xi8>> -> tensor<8x?x64x16xi8>
        %65 = linalg.fill ins(%c0_i32 : i32) outs(%62 : tensor<8x4x?x16xi32>) -> tensor<8x4x?x16xi32>
        %66 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%64 : tensor<8x?x64x16xi8>) outs(%63 : tensor<8x?x64x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %90 = arith.extsi %in : i8 to i32
          linalg.yield %90 : i32
        } -> tensor<8x?x64x16xi32>
        %67 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%expanded_11, %66 : tensor<8x4x64xi32>, tensor<8x?x64x16xi32>) outs(%65 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i32, %in_16: i32, %out: i32):
          %90 = arith.muli %in, %in_16 : i32
          %91 = arith.addi %90, %out : i32
          linalg.yield %91 : i32
        } -> tensor<8x4x?x16xi32>
        %68 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%67, %expanded_10 : tensor<8x4x?x16xi32>, tensor<8x4xf32>) outs(%61 : tensor<8x4x?x16xf32>) {
        ^bb0(%in: i32, %in_16: f32, %out: f32):
          %90 = arith.sitofp %in : i32 to f32
          %91 = arith.mulf %90, %in_16 : f32
          %92 = arith.mulf %91, %cst : f32
          linalg.yield %92 : f32
        } -> tensor<8x4x?x16xf32>
        %collapsed_12 = tensor.collapse_shape %68 [[0, 1], [2, 3]] : tensor<8x4x?x16xf32> into tensor<32x?xf32>
        %69 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%45, %collapsed_12 : tensor<i64>, tensor<32x?xf32>) outs(%54 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_16: f32, %out: f32):
          %90 = linalg.index 1 : index
          %91 = arith.index_cast %90 : index to i64
          %92 = arith.cmpi sle, %91, %in : i64
          %93 = arith.select %92, %in_16, %cst_4 : f32
          %94 = arith.maximumf %93, %out : f32
          linalg.yield %94 : f32
        } -> tensor<32xf32>
        %70 = tensor.empty(%47) : tensor<32x?xi8>
        %71 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%45, %collapsed_12, %69 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%70 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_16: f32, %in_17: f32, %out: i8):
          %90 = linalg.index 1 : index
          %91 = arith.remsi %90, %c16 : index
          %92 = arith.divsi %90, %c16 : index
          %93 = arith.subf %in_16, %in_17 : f32
          %94 = math.exp %93 : f32
          %95 = arith.muli %92, %c16 overflow<nsw> : index
          %96 = arith.addi %91, %95 : index
          %97 = arith.index_cast %96 : index to i64
          %98 = arith.cmpi sle, %97, %in : i64
          %99 = arith.select %98, %94, %cst_1 : f32
          %100 = arith.mulf %99, %cst_7 : f32
          %101 = arith.cmpf une, %100, %100 : f32
          %102 = arith.select %101, %cst_1, %100 : f32
          %103 = arith.cmpf oeq, %102, %cst_2 : f32
          %104 = arith.select %103, %cst_3, %102 : f32
          %105 = arith.cmpf oeq, %104, %cst_4 : f32
          %106 = arith.select %105, %cst_5, %104 : f32
          %107 = math.roundeven %106 : f32
          %108 = arith.cmpf ult, %107, %cst_6 : f32
          %109 = arith.select %108, %cst_6, %107 : f32
          %110 = arith.cmpf ugt, %109, %cst_7 : f32
          %111 = arith.select %110, %cst_7, %109 : f32
          %112 = arith.fptosi %111 : f32 to i8
          linalg.yield %112 : i8
        } -> tensor<32x?xi8>
        %72 = arith.muli %46, %c16 overflow<nsw> : index
        %expanded_13 = tensor.expand_shape %71 [[0, 1], [2]] output_shape [8, 4, %72] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %73 = linalg.fill ins(%cst_1 : f32) outs(%53 : tensor<32xf32>) -> tensor<32xf32>
        %74 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%71 : tensor<32x?xi8>) outs(%73 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %90 = arith.sitofp %in : i8 to f32
          %91 = arith.addf %90, %out : f32
          linalg.yield %91 : f32
        } -> tensor<32xf32>
        %expanded_14 = tensor.expand_shape %74 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %75 = tensor.empty() : tensor<8x4x4x16xf32>
        %76 = tensor.empty() : tensor<8x4x4x16xi32>
        %77 = tensor.empty(%48) : tensor<8x4x?x16xi32>
        %78 = iree_tensor_ext.dispatch.tensor.load %33, offsets = [0, 0, 0, 0], sizes = [8, 4, %48, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x2064x16xi8>> -> tensor<8x4x?x16xi8>
        %79 = tensor.empty(%47) : tensor<8x4x?xi32>
        %80 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%78 : tensor<8x4x?x16xi8>) outs(%77 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %90 = arith.extsi %in : i8 to i32
          linalg.yield %90 : i32
        } -> tensor<8x4x?x16xi32>
        %81 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_13 : tensor<8x4x?xi8>) outs(%79 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %90 = arith.extsi %in : i8 to i32
          linalg.yield %90 : i32
        } -> tensor<8x4x?xi32>
        %82 = linalg.fill ins(%c0_i32 : i32) outs(%76 : tensor<8x4x4x16xi32>) -> tensor<8x4x4x16xi32>
        %83 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%81, %80 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%82 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_16: i32, %out: i32):
          %90 = arith.muli %in, %in_16 : i32
          %91 = arith.addi %90, %out : i32
          linalg.yield %91 : i32
        } -> tensor<8x4x4x16xi32>
        %84 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%83, %expanded_14 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%75 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_16: f32, %out: f32):
          %90 = arith.divf %cst_0, %in_16 : f32
          %91 = arith.mulf %90, %cst_7 : f32
          %92 = arith.sitofp %in : i32 to f32
          %93 = arith.mulf %92, %91 : f32
          %94 = arith.mulf %93, %23 : f32
          linalg.yield %94 : f32
        } -> tensor<8x4x4x16xf32>
        %collapsed_15 = tensor.collapse_shape %84 [[0, 1, 2, 3]] : tensor<8x4x4x16xf32> into tensor<2048xf32>
        %85 = tensor.empty() : tensor<f32>
        %86 = linalg.fill ins(%cst_4 : f32) outs(%85 : tensor<f32>) -> tensor<f32>
        %87 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%collapsed_15 : tensor<2048xf32>) outs(%86 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %90 = math.absf %in : f32
          %91 = arith.maximumf %90, %out : f32
          linalg.yield %91 : f32
        } -> tensor<f32>
        %88 = tensor.empty() : tensor<2048xi8>
        %89 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed_15, %87 : tensor<2048xf32>, tensor<f32>) outs(%88 : tensor<2048xi8>) {
        ^bb0(%in: f32, %in_16: f32, %out: i8):
          %90 = arith.mulf %in_16, %cst_8 : f32
          %91 = arith.divf %cst_0, %90 : f32
          %92 = arith.mulf %in, %91 : f32
          %93 = arith.cmpf une, %92, %92 : f32
          %94 = arith.select %93, %cst_1, %92 : f32
          %95 = arith.cmpf oeq, %94, %cst_2 : f32
          %96 = arith.select %95, %cst_3, %94 : f32
          %97 = arith.cmpf oeq, %96, %cst_4 : f32
          %98 = arith.select %97, %cst_5, %96 : f32
          %99 = math.roundeven %98 : f32
          %100 = arith.cmpf ult, %99, %cst_6 : f32
          %101 = arith.select %100, %cst_6, %99 : f32
          %102 = arith.cmpf ugt, %101, %cst_7 : f32
          %103 = arith.select %102, %cst_7, %101 : f32
          %104 = arith.fptosi %103 : f32 to i8
          linalg.yield %104 : i8
        } -> tensor<2048xi8>
        iree_tensor_ext.dispatch.tensor.store %87, %34, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        iree_tensor_ext.dispatch.tensor.store %89, %35, offsets = [0], sizes = [2048], strides = [1] : tensor<2048xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048xi8>>
        return
      }
    }
  }
}
