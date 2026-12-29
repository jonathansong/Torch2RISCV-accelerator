hal.executable public @prefill$async_dispatch_102 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_102_matmul_like_8x4xDx16x64_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2, %arg3)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_102_matmul_like_8x4xDx16x64_i32() {
        %c16 = arith.constant 16 : index
        %cst = arith.constant 1.250000e-01 : f32
        %cst_0 = arith.constant 0.00787401571 : f32
        %cst_1 = arith.constant 1.000000e+00 : f32
        %cst_2 = arith.constant 0.000000e+00 : f32
        %cst_3 = arith.constant 0x7F800000 : f32
        %cst_4 = arith.constant 3.40282347E+38 : f32
        %cst_5 = arith.constant 0xFF800000 : f32
        %cst_6 = arith.constant -3.40282347E+38 : f32
        %cst_7 = arith.constant -1.270000e+02 : f32
        %cst_8 = arith.constant 1.270000e+02 : f32
        %c1 = arith.constant 1 : index
        %c0 = arith.constant 0 : index
        %c2814976 = arith.constant 2814976 : index
        %c2290688 = arith.constant 2290688 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
        %7 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
        %8 = hal.interface.constant.load layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(8) : i32
        %9 = arith.index_castui %0 : i32 to index
        %10 = arith.index_castui %0 : i32 to index
        %11 = arith.index_castui %1 : i32 to index
        %12 = arith.index_castui %2 : i32 to index
        %13 = arith.index_castui %3 : i32 to index
        %14 = arith.index_castui %4 : i32 to index
        %15 = arith.index_castui %5 : i32 to index
        %16 = arith.index_castui %6 : i32 to index
        %17 = arith.index_castui %7 : i32 to index
        %18 = arith.bitcast %8 : i32 to f32
        %19:9 = util.assume.int 
            %9[<umin = 131072, umax = 131072, udiv = 131072>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>], 
            %10[<umin = 131072, umax = 131072, udiv = 131072>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>], 
            %11[<umin = 3975168, umax = 3975168, udiv = 3975168>, <umin = 3966976, umax = 3966976, udiv = 3966976>, <umin = 3958784, umax = 3958784, udiv = 3958784>, <umin = 3950592, umax = 3950592, udiv = 3950592>, <umin = 3942400, umax = 3942400, udiv = 3942400>, <umin = 3934208, umax = 3934208, udiv = 3934208>, <umin = 3926016, umax = 3926016, udiv = 3926016>, <umin = 3917824, umax = 3917824, udiv = 3917824>, <umin = 3909632, umax = 3909632, udiv = 3909632>, <umin = 3901440, umax = 3901440, udiv = 3901440>, <umin = 3893248, umax = 3893248, udiv = 3893248>, <umin = 3885056, umax = 3885056, udiv = 3885056>, <umin = 3876864, umax = 3876864, udiv = 3876864>, <umin = 3868672, umax = 3868672, udiv = 3868672>, <umin = 3860480, umax = 3860480, udiv = 3860480>, <umin = 3852288, umax = 3852288, udiv = 3852288>, <umin = 3975168, umax = 3975168, udiv = 3975168>, <umin = 3966976, umax = 3966976, udiv = 3966976>, <umin = 3958784, umax = 3958784, udiv = 3958784>, <umin = 3950592, umax = 3950592, udiv = 3950592>, <umin = 3942400, umax = 3942400, udiv = 3942400>, <umin = 3934208, umax = 3934208, udiv = 3934208>, <umin = 3926016, umax = 3926016, udiv = 3926016>, <umin = 3917824, umax = 3917824, udiv = 3917824>, <umin = 3909632, umax = 3909632, udiv = 3909632>, <umin = 3901440, umax = 3901440, udiv = 3901440>, <umin = 3893248, umax = 3893248, udiv = 3893248>, <umin = 3885056, umax = 3885056, udiv = 3885056>, <umin = 3876864, umax = 3876864, udiv = 3876864>, <umin = 3868672, umax = 3868672, udiv = 3868672>, <umin = 3860480, umax = 3860480, udiv = 3860480>, <umin = 3852288, umax = 3852288, udiv = 3852288>], 
            %12[<umin = 17842176, umax = 17842176, udiv = 17842176>, <umin = 19963904, umax = 19963904, udiv = 19963904>, <umin = 22085632, umax = 22085632, udiv = 22085632>, <umin = 24207360, umax = 24207360, udiv = 24207360>, <umin = 26329088, umax = 26329088, udiv = 26329088>, <umin = 28450816, umax = 28450816, udiv = 28450816>, <umin = 30572544, umax = 30572544, udiv = 30572544>, <umin = 32694272, umax = 32694272, udiv = 32694272>, <umin = 34816000, umax = 34816000, udiv = 34816000>, <umin = 36937728, umax = 36937728, udiv = 36937728>, <umin = 39059456, umax = 39059456, udiv = 39059456>, <umin = 41181184, umax = 41181184, udiv = 41181184>, <umin = 43302912, umax = 43302912, udiv = 43302912>, <umin = 45424640, umax = 45424640, udiv = 45424640>, <umin = 47546368, umax = 47546368, udiv = 47546368>, <umin = 49668096, umax = 49668096, udiv = 49668096>, <umin = 17842176, umax = 17842176, udiv = 17842176>, <umin = 19963904, umax = 19963904, udiv = 19963904>, <umin = 22085632, umax = 22085632, udiv = 22085632>, <umin = 24207360, umax = 24207360, udiv = 24207360>, <umin = 26329088, umax = 26329088, udiv = 26329088>, <umin = 28450816, umax = 28450816, udiv = 28450816>, <umin = 30572544, umax = 30572544, udiv = 30572544>, <umin = 32694272, umax = 32694272, udiv = 32694272>, <umin = 34816000, umax = 34816000, udiv = 34816000>, <umin = 36937728, umax = 36937728, udiv = 36937728>, <umin = 39059456, umax = 39059456, udiv = 39059456>, <umin = 41181184, umax = 41181184, udiv = 41181184>, <umin = 43302912, umax = 43302912, udiv = 43302912>, <umin = 45424640, umax = 45424640, udiv = 45424640>, <umin = 47546368, umax = 47546368, udiv = 47546368>, <umin = 49668096, umax = 49668096, udiv = 49668096>], 
            %13[<umin = 16785408, umax = 16785408, udiv = 16785408>, <umin = 18907136, umax = 18907136, udiv = 18907136>, <umin = 21028864, umax = 21028864, udiv = 21028864>, <umin = 23150592, umax = 23150592, udiv = 23150592>, <umin = 25272320, umax = 25272320, udiv = 25272320>, <umin = 27394048, umax = 27394048, udiv = 27394048>, <umin = 29515776, umax = 29515776, udiv = 29515776>, <umin = 31637504, umax = 31637504, udiv = 31637504>, <umin = 33759232, umax = 33759232, udiv = 33759232>, <umin = 35880960, umax = 35880960, udiv = 35880960>, <umin = 38002688, umax = 38002688, udiv = 38002688>, <umin = 40124416, umax = 40124416, udiv = 40124416>, <umin = 42246144, umax = 42246144, udiv = 42246144>, <umin = 44367872, umax = 44367872, udiv = 44367872>, <umin = 46489600, umax = 46489600, udiv = 46489600>, <umin = 48611328, umax = 48611328, udiv = 48611328>, <umin = 16785408, umax = 16785408, udiv = 16785408>, <umin = 18907136, umax = 18907136, udiv = 18907136>, <umin = 21028864, umax = 21028864, udiv = 21028864>, <umin = 23150592, umax = 23150592, udiv = 23150592>, <umin = 25272320, umax = 25272320, udiv = 25272320>, <umin = 27394048, umax = 27394048, udiv = 27394048>, <umin = 29515776, umax = 29515776, udiv = 29515776>, <umin = 31637504, umax = 31637504, udiv = 31637504>, <umin = 33759232, umax = 33759232, udiv = 33759232>, <umin = 35880960, umax = 35880960, udiv = 35880960>, <umin = 38002688, umax = 38002688, udiv = 38002688>, <umin = 40124416, umax = 40124416, udiv = 40124416>, <umin = 42246144, umax = 42246144, udiv = 42246144>, <umin = 44367872, umax = 44367872, udiv = 44367872>, <umin = 46489600, umax = 46489600, udiv = 46489600>, <umin = 48611328, umax = 48611328, udiv = 48611328>], 
            %14[<umin = 361024, umax = 361024, udiv = 361024>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>], 
            %15<umin = 0, umax = 129>, 
            %16<umin = 0, umax = 2064, udiv = 16>, 
            %17<umin = 0, umax = 2064>
          : index, index, index, index, index, index, index, index, index
        %20 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%19#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>>
        %21 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>>
        %22 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c2814976) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>>
        %23 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c2290688) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>>
        %24 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%19#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>>
        %25 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%19#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x64xf32>>
        %26 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%19#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x130x64x16xi8>>
        %27 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%19#4) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x2064x16xi8>>
        %28 = hal.interface.binding.subspan layout(<constants = 9, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%19#5) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x4x4x16xf32>>
        %29 = iree_tensor_ext.dispatch.workload.ordinal %19#6, 0 : index
        %30 = iree_tensor_ext.dispatch.workload.ordinal %19#7, 1 : index
        %31 = iree_tensor_ext.dispatch.workload.ordinal %19#8, 2 : index
        %32 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>> -> tensor<2048x64xf32>
        %33 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>> -> tensor<2048x64xf32>
        %34 = iree_tensor_ext.dispatch.tensor.load %25, offsets = [0, 0, 0], sizes = [8, 4, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x64xf32>> -> tensor<8x4x64xf32>
        %35 = util.assume.int %29<umin = 0, umax = 2048> : index
        %36 = util.assume.int %30<umin = 0, umax = 2048> : index
        %37 = util.assume.int %31<umin = 0, umax = 2048> : index
        %38 = tensor.empty() : tensor<1x32x1x32x2x1xf32>
        %39 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 0, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %40 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%38 : tensor<1x32x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %351 = linalg.index 1 : index
          %352 = linalg.index 3 : index
          %353 = linalg.index 4 : index
          %354 = arith.subi %c1, %353 : index
          %extracted = tensor.extract %39[%c0, %351, %c0, %352, %354, %c0] : tensor<1x32x1x32x2x1xf32>
          %355 = arith.negf %extracted : f32
          %356 = arith.cmpi eq, %354, %c1 : index
          %357 = arith.select %356, %355, %extracted : f32
          linalg.yield %357 : f32
        } -> tensor<1x32x1x32x2x1xf32>
        %collapsed = tensor.collapse_shape %40 [[0, 1, 2], [3, 4, 5]] : tensor<1x32x1x32x2x1xf32> into tensor<32x64xf32>
        %expanded = tensor.expand_shape %collapsed [[0, 1], [2]] output_shape [8, 4, 64] : tensor<32x64xf32> into tensor<8x4x64xf32>
        %41 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 1, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %42 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%38 : tensor<1x32x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %351 = linalg.index 1 : index
          %352 = linalg.index 3 : index
          %353 = linalg.index 4 : index
          %354 = arith.subi %c1, %353 : index
          %extracted = tensor.extract %41[%c0, %351, %c0, %352, %354, %c0] : tensor<1x32x1x32x2x1xf32>
          %355 = arith.negf %extracted : f32
          %356 = arith.cmpi eq, %354, %c1 : index
          %357 = arith.select %356, %355, %extracted : f32
          linalg.yield %357 : f32
        } -> tensor<1x32x1x32x2x1xf32>
        %collapsed_9 = tensor.collapse_shape %42 [[0, 1, 2], [3, 4, 5]] : tensor<1x32x1x32x2x1xf32> into tensor<32x64xf32>
        %expanded_10 = tensor.expand_shape %collapsed_9 [[0, 1], [2]] output_shape [8, 4, 64] : tensor<32x64xf32> into tensor<8x4x64xf32>
        %43 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 2, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %44 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%38 : tensor<1x32x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %351 = linalg.index 1 : index
          %352 = linalg.index 3 : index
          %353 = linalg.index 4 : index
          %354 = arith.subi %c1, %353 : index
          %extracted = tensor.extract %43[%c0, %351, %c0, %352, %354, %c0] : tensor<1x32x1x32x2x1xf32>
          %355 = arith.negf %extracted : f32
          %356 = arith.cmpi eq, %354, %c1 : index
          %357 = arith.select %356, %355, %extracted : f32
          linalg.yield %357 : f32
        } -> tensor<1x32x1x32x2x1xf32>
        %collapsed_11 = tensor.collapse_shape %44 [[0, 1, 2], [3, 4, 5]] : tensor<1x32x1x32x2x1xf32> into tensor<32x64xf32>
        %expanded_12 = tensor.expand_shape %collapsed_11 [[0, 1], [2]] output_shape [8, 4, 64] : tensor<32x64xf32> into tensor<8x4x64xf32>
        %45 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 3, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %46 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%38 : tensor<1x32x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %351 = linalg.index 1 : index
          %352 = linalg.index 3 : index
          %353 = linalg.index 4 : index
          %354 = arith.subi %c1, %353 : index
          %extracted = tensor.extract %45[%c0, %351, %c0, %352, %354, %c0] : tensor<1x32x1x32x2x1xf32>
          %355 = arith.negf %extracted : f32
          %356 = arith.cmpi eq, %354, %c1 : index
          %357 = arith.select %356, %355, %extracted : f32
          linalg.yield %357 : f32
        } -> tensor<1x32x1x32x2x1xf32>
        %collapsed_13 = tensor.collapse_shape %46 [[0, 1, 2], [3, 4, 5]] : tensor<1x32x1x32x2x1xf32> into tensor<32x64xf32>
        %expanded_14 = tensor.expand_shape %collapsed_13 [[0, 1], [2]] output_shape [8, 4, 64] : tensor<32x64xf32> into tensor<8x4x64xf32>
        %47 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 4, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %48 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%38 : tensor<1x32x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %351 = linalg.index 1 : index
          %352 = linalg.index 3 : index
          %353 = linalg.index 4 : index
          %354 = arith.subi %c1, %353 : index
          %extracted = tensor.extract %47[%c0, %351, %c0, %352, %354, %c0] : tensor<1x32x1x32x2x1xf32>
          %355 = arith.negf %extracted : f32
          %356 = arith.cmpi eq, %354, %c1 : index
          %357 = arith.select %356, %355, %extracted : f32
          linalg.yield %357 : f32
        } -> tensor<1x32x1x32x2x1xf32>
        %collapsed_15 = tensor.collapse_shape %48 [[0, 1, 2], [3, 4, 5]] : tensor<1x32x1x32x2x1xf32> into tensor<32x64xf32>
        %expanded_16 = tensor.expand_shape %collapsed_15 [[0, 1], [2]] output_shape [8, 4, 64] : tensor<32x64xf32> into tensor<8x4x64xf32>
        %49 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 5, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %50 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%38 : tensor<1x32x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %351 = linalg.index 1 : index
          %352 = linalg.index 3 : index
          %353 = linalg.index 4 : index
          %354 = arith.subi %c1, %353 : index
          %extracted = tensor.extract %49[%c0, %351, %c0, %352, %354, %c0] : tensor<1x32x1x32x2x1xf32>
          %355 = arith.negf %extracted : f32
          %356 = arith.cmpi eq, %354, %c1 : index
          %357 = arith.select %356, %355, %extracted : f32
          linalg.yield %357 : f32
        } -> tensor<1x32x1x32x2x1xf32>
        %collapsed_17 = tensor.collapse_shape %50 [[0, 1, 2], [3, 4, 5]] : tensor<1x32x1x32x2x1xf32> into tensor<32x64xf32>
        %expanded_18 = tensor.expand_shape %collapsed_17 [[0, 1], [2]] output_shape [8, 4, 64] : tensor<32x64xf32> into tensor<8x4x64xf32>
        %51 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 6, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %52 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%38 : tensor<1x32x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %351 = linalg.index 1 : index
          %352 = linalg.index 3 : index
          %353 = linalg.index 4 : index
          %354 = arith.subi %c1, %353 : index
          %extracted = tensor.extract %51[%c0, %351, %c0, %352, %354, %c0] : tensor<1x32x1x32x2x1xf32>
          %355 = arith.negf %extracted : f32
          %356 = arith.cmpi eq, %354, %c1 : index
          %357 = arith.select %356, %355, %extracted : f32
          linalg.yield %357 : f32
        } -> tensor<1x32x1x32x2x1xf32>
        %collapsed_19 = tensor.collapse_shape %52 [[0, 1, 2], [3, 4, 5]] : tensor<1x32x1x32x2x1xf32> into tensor<32x64xf32>
        %expanded_20 = tensor.expand_shape %collapsed_19 [[0, 1], [2]] output_shape [8, 4, 64] : tensor<32x64xf32> into tensor<8x4x64xf32>
        %53 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 7, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %54 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%38 : tensor<1x32x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %351 = linalg.index 1 : index
          %352 = linalg.index 3 : index
          %353 = linalg.index 4 : index
          %354 = arith.subi %c1, %353 : index
          %extracted = tensor.extract %53[%c0, %351, %c0, %352, %354, %c0] : tensor<1x32x1x32x2x1xf32>
          %355 = arith.negf %extracted : f32
          %356 = arith.cmpi eq, %354, %c1 : index
          %357 = arith.select %356, %355, %extracted : f32
          linalg.yield %357 : f32
        } -> tensor<1x32x1x32x2x1xf32>
        %collapsed_21 = tensor.collapse_shape %54 [[0, 1, 2], [3, 4, 5]] : tensor<1x32x1x32x2x1xf32> into tensor<32x64xf32>
        %expanded_22 = tensor.expand_shape %collapsed_21 [[0, 1], [2]] output_shape [8, 4, 64] : tensor<32x64xf32> into tensor<8x4x64xf32>
        %55 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 8, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %56 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%38 : tensor<1x32x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %351 = linalg.index 1 : index
          %352 = linalg.index 3 : index
          %353 = linalg.index 4 : index
          %354 = arith.subi %c1, %353 : index
          %extracted = tensor.extract %55[%c0, %351, %c0, %352, %354, %c0] : tensor<1x32x1x32x2x1xf32>
          %355 = arith.negf %extracted : f32
          %356 = arith.cmpi eq, %354, %c1 : index
          %357 = arith.select %356, %355, %extracted : f32
          linalg.yield %357 : f32
        } -> tensor<1x32x1x32x2x1xf32>
        %collapsed_23 = tensor.collapse_shape %56 [[0, 1, 2], [3, 4, 5]] : tensor<1x32x1x32x2x1xf32> into tensor<32x64xf32>
        %expanded_24 = tensor.expand_shape %collapsed_23 [[0, 1], [2]] output_shape [8, 4, 64] : tensor<32x64xf32> into tensor<8x4x64xf32>
        %57 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 9, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %58 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%38 : tensor<1x32x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %351 = linalg.index 1 : index
          %352 = linalg.index 3 : index
          %353 = linalg.index 4 : index
          %354 = arith.subi %c1, %353 : index
          %extracted = tensor.extract %57[%c0, %351, %c0, %352, %354, %c0] : tensor<1x32x1x32x2x1xf32>
          %355 = arith.negf %extracted : f32
          %356 = arith.cmpi eq, %354, %c1 : index
          %357 = arith.select %356, %355, %extracted : f32
          linalg.yield %357 : f32
        } -> tensor<1x32x1x32x2x1xf32>
        %collapsed_25 = tensor.collapse_shape %58 [[0, 1, 2], [3, 4, 5]] : tensor<1x32x1x32x2x1xf32> into tensor<32x64xf32>
        %expanded_26 = tensor.expand_shape %collapsed_25 [[0, 1], [2]] output_shape [8, 4, 64] : tensor<32x64xf32> into tensor<8x4x64xf32>
        %59 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 10, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %60 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%38 : tensor<1x32x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %351 = linalg.index 1 : index
          %352 = linalg.index 3 : index
          %353 = linalg.index 4 : index
          %354 = arith.subi %c1, %353 : index
          %extracted = tensor.extract %59[%c0, %351, %c0, %352, %354, %c0] : tensor<1x32x1x32x2x1xf32>
          %355 = arith.negf %extracted : f32
          %356 = arith.cmpi eq, %354, %c1 : index
          %357 = arith.select %356, %355, %extracted : f32
          linalg.yield %357 : f32
        } -> tensor<1x32x1x32x2x1xf32>
        %collapsed_27 = tensor.collapse_shape %60 [[0, 1, 2], [3, 4, 5]] : tensor<1x32x1x32x2x1xf32> into tensor<32x64xf32>
        %expanded_28 = tensor.expand_shape %collapsed_27 [[0, 1], [2]] output_shape [8, 4, 64] : tensor<32x64xf32> into tensor<8x4x64xf32>
        %61 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 11, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %62 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%38 : tensor<1x32x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %351 = linalg.index 1 : index
          %352 = linalg.index 3 : index
          %353 = linalg.index 4 : index
          %354 = arith.subi %c1, %353 : index
          %extracted = tensor.extract %61[%c0, %351, %c0, %352, %354, %c0] : tensor<1x32x1x32x2x1xf32>
          %355 = arith.negf %extracted : f32
          %356 = arith.cmpi eq, %354, %c1 : index
          %357 = arith.select %356, %355, %extracted : f32
          linalg.yield %357 : f32
        } -> tensor<1x32x1x32x2x1xf32>
        %collapsed_29 = tensor.collapse_shape %62 [[0, 1, 2], [3, 4, 5]] : tensor<1x32x1x32x2x1xf32> into tensor<32x64xf32>
        %expanded_30 = tensor.expand_shape %collapsed_29 [[0, 1], [2]] output_shape [8, 4, 64] : tensor<32x64xf32> into tensor<8x4x64xf32>
        %63 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 12, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %64 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%38 : tensor<1x32x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %351 = linalg.index 1 : index
          %352 = linalg.index 3 : index
          %353 = linalg.index 4 : index
          %354 = arith.subi %c1, %353 : index
          %extracted = tensor.extract %63[%c0, %351, %c0, %352, %354, %c0] : tensor<1x32x1x32x2x1xf32>
          %355 = arith.negf %extracted : f32
          %356 = arith.cmpi eq, %354, %c1 : index
          %357 = arith.select %356, %355, %extracted : f32
          linalg.yield %357 : f32
        } -> tensor<1x32x1x32x2x1xf32>
        %collapsed_31 = tensor.collapse_shape %64 [[0, 1, 2], [3, 4, 5]] : tensor<1x32x1x32x2x1xf32> into tensor<32x64xf32>
        %expanded_32 = tensor.expand_shape %collapsed_31 [[0, 1], [2]] output_shape [8, 4, 64] : tensor<32x64xf32> into tensor<8x4x64xf32>
        %65 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 13, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %66 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%38 : tensor<1x32x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %351 = linalg.index 1 : index
          %352 = linalg.index 3 : index
          %353 = linalg.index 4 : index
          %354 = arith.subi %c1, %353 : index
          %extracted = tensor.extract %65[%c0, %351, %c0, %352, %354, %c0] : tensor<1x32x1x32x2x1xf32>
          %355 = arith.negf %extracted : f32
          %356 = arith.cmpi eq, %354, %c1 : index
          %357 = arith.select %356, %355, %extracted : f32
          linalg.yield %357 : f32
        } -> tensor<1x32x1x32x2x1xf32>
        %collapsed_33 = tensor.collapse_shape %66 [[0, 1, 2], [3, 4, 5]] : tensor<1x32x1x32x2x1xf32> into tensor<32x64xf32>
        %expanded_34 = tensor.expand_shape %collapsed_33 [[0, 1], [2]] output_shape [8, 4, 64] : tensor<32x64xf32> into tensor<8x4x64xf32>
        %67 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 14, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %68 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%38 : tensor<1x32x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %351 = linalg.index 1 : index
          %352 = linalg.index 3 : index
          %353 = linalg.index 4 : index
          %354 = arith.subi %c1, %353 : index
          %extracted = tensor.extract %67[%c0, %351, %c0, %352, %354, %c0] : tensor<1x32x1x32x2x1xf32>
          %355 = arith.negf %extracted : f32
          %356 = arith.cmpi eq, %354, %c1 : index
          %357 = arith.select %356, %355, %extracted : f32
          linalg.yield %357 : f32
        } -> tensor<1x32x1x32x2x1xf32>
        %collapsed_35 = tensor.collapse_shape %68 [[0, 1, 2], [3, 4, 5]] : tensor<1x32x1x32x2x1xf32> into tensor<32x64xf32>
        %expanded_36 = tensor.expand_shape %collapsed_35 [[0, 1], [2]] output_shape [8, 4, 64] : tensor<32x64xf32> into tensor<8x4x64xf32>
        %69 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 15, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %70 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} outs(%38 : tensor<1x32x1x32x2x1xf32>) {
        ^bb0(%out: f32):
          %351 = linalg.index 1 : index
          %352 = linalg.index 3 : index
          %353 = linalg.index 4 : index
          %354 = arith.subi %c1, %353 : index
          %extracted = tensor.extract %69[%c0, %351, %c0, %352, %354, %c0] : tensor<1x32x1x32x2x1xf32>
          %355 = arith.negf %extracted : f32
          %356 = arith.cmpi eq, %354, %c1 : index
          %357 = arith.select %356, %355, %extracted : f32
          linalg.yield %357 : f32
        } -> tensor<1x32x1x32x2x1xf32>
        %collapsed_37 = tensor.collapse_shape %70 [[0, 1, 2], [3, 4, 5]] : tensor<1x32x1x32x2x1xf32> into tensor<32x64xf32>
        %expanded_38 = tensor.expand_shape %collapsed_37 [[0, 1], [2]] output_shape [8, 4, 64] : tensor<32x64xf32> into tensor<8x4x64xf32>
        %71 = tensor.empty() : tensor<64xf32>
        %72 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %73 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%72 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %32[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %74 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%72 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %33[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %75 = tensor.empty() : tensor<8x4x64xi32>
        %76 = tensor.empty() : tensor<8x4xf32>
        %77 = linalg.fill ins(%cst_5 : f32) outs(%76 : tensor<8x4xf32>) -> tensor<8x4xf32>
        %78 = tensor.empty() : tensor<8x4x64xf32>
        %79 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 0, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %80 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%79, %73, %expanded, %74, %34 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%78 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_102: f32, %in_103: f32, %in_104: f32, %in_105: f32, %out: f32):
          %351 = arith.mulf %in_103, %in_104 : f32
          %352 = arith.mulf %in, %in_102 : f32
          %353 = arith.addf %352, %351 : f32
          %354 = arith.mulf %353, %in_105 : f32
          linalg.yield %354 : f32
        } -> tensor<8x4x64xf32>
        %81 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%80 : tensor<8x4x64xf32>) outs(%77 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = math.absf %in : f32
          %352 = arith.maximumf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<8x4xf32>
        %82 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%81 : tensor<8x4xf32>) outs(%76 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = arith.mulf %in, %cst_0 : f32
          linalg.yield %351 : f32
        } -> tensor<8x4xf32>
        %83 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%80, %82 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%75 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_102: f32, %out: i32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %in, %351 : f32
          %353 = arith.cmpf une, %352, %352 : f32
          %354 = arith.select %353, %cst_2, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_3 : f32
          %356 = arith.select %355, %cst_4, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_5 : f32
          %358 = arith.select %357, %cst_6, %356 : f32
          %359 = math.roundeven %358 : f32
          %360 = arith.cmpf ult, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.cmpf ugt, %361, %cst_8 : f32
          %363 = arith.select %362, %cst_8, %361 : f32
          %364 = arith.fptosi %363 : f32 to i8
          %365 = arith.extsi %364 : i8 to i32
          linalg.yield %365 : i32
        } -> tensor<8x4x64xi32>
        %84 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [1], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %85 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%84 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %32[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %86 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%84 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %33[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %87 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 1, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %88 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%87, %85, %expanded_10, %86, %34 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%78 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_102: f32, %in_103: f32, %in_104: f32, %in_105: f32, %out: f32):
          %351 = arith.mulf %in_103, %in_104 : f32
          %352 = arith.mulf %in, %in_102 : f32
          %353 = arith.addf %352, %351 : f32
          %354 = arith.mulf %353, %in_105 : f32
          linalg.yield %354 : f32
        } -> tensor<8x4x64xf32>
        %89 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%88 : tensor<8x4x64xf32>) outs(%77 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = math.absf %in : f32
          %352 = arith.maximumf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<8x4xf32>
        %90 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%89 : tensor<8x4xf32>) outs(%76 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = arith.mulf %in, %cst_0 : f32
          linalg.yield %351 : f32
        } -> tensor<8x4xf32>
        %91 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%88, %90 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%75 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_102: f32, %out: i32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %in, %351 : f32
          %353 = arith.cmpf une, %352, %352 : f32
          %354 = arith.select %353, %cst_2, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_3 : f32
          %356 = arith.select %355, %cst_4, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_5 : f32
          %358 = arith.select %357, %cst_6, %356 : f32
          %359 = math.roundeven %358 : f32
          %360 = arith.cmpf ult, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.cmpf ugt, %361, %cst_8 : f32
          %363 = arith.select %362, %cst_8, %361 : f32
          %364 = arith.fptosi %363 : f32 to i8
          %365 = arith.extsi %364 : i8 to i32
          linalg.yield %365 : i32
        } -> tensor<8x4x64xi32>
        %92 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [2], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %93 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%92 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %32[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %94 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%92 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %33[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %95 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 2, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %96 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%95, %93, %expanded_12, %94, %34 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%78 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_102: f32, %in_103: f32, %in_104: f32, %in_105: f32, %out: f32):
          %351 = arith.mulf %in_103, %in_104 : f32
          %352 = arith.mulf %in, %in_102 : f32
          %353 = arith.addf %352, %351 : f32
          %354 = arith.mulf %353, %in_105 : f32
          linalg.yield %354 : f32
        } -> tensor<8x4x64xf32>
        %97 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%96 : tensor<8x4x64xf32>) outs(%77 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = math.absf %in : f32
          %352 = arith.maximumf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<8x4xf32>
        %98 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%97 : tensor<8x4xf32>) outs(%76 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = arith.mulf %in, %cst_0 : f32
          linalg.yield %351 : f32
        } -> tensor<8x4xf32>
        %99 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%96, %98 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%75 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_102: f32, %out: i32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %in, %351 : f32
          %353 = arith.cmpf une, %352, %352 : f32
          %354 = arith.select %353, %cst_2, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_3 : f32
          %356 = arith.select %355, %cst_4, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_5 : f32
          %358 = arith.select %357, %cst_6, %356 : f32
          %359 = math.roundeven %358 : f32
          %360 = arith.cmpf ult, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.cmpf ugt, %361, %cst_8 : f32
          %363 = arith.select %362, %cst_8, %361 : f32
          %364 = arith.fptosi %363 : f32 to i8
          %365 = arith.extsi %364 : i8 to i32
          linalg.yield %365 : i32
        } -> tensor<8x4x64xi32>
        %100 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [3], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %101 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%100 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %32[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %102 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%100 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %33[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %103 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 3, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %104 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%103, %101, %expanded_14, %102, %34 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%78 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_102: f32, %in_103: f32, %in_104: f32, %in_105: f32, %out: f32):
          %351 = arith.mulf %in_103, %in_104 : f32
          %352 = arith.mulf %in, %in_102 : f32
          %353 = arith.addf %352, %351 : f32
          %354 = arith.mulf %353, %in_105 : f32
          linalg.yield %354 : f32
        } -> tensor<8x4x64xf32>
        %105 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%104 : tensor<8x4x64xf32>) outs(%77 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = math.absf %in : f32
          %352 = arith.maximumf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<8x4xf32>
        %106 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%105 : tensor<8x4xf32>) outs(%76 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = arith.mulf %in, %cst_0 : f32
          linalg.yield %351 : f32
        } -> tensor<8x4xf32>
        %107 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%104, %106 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%75 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_102: f32, %out: i32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %in, %351 : f32
          %353 = arith.cmpf une, %352, %352 : f32
          %354 = arith.select %353, %cst_2, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_3 : f32
          %356 = arith.select %355, %cst_4, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_5 : f32
          %358 = arith.select %357, %cst_6, %356 : f32
          %359 = math.roundeven %358 : f32
          %360 = arith.cmpf ult, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.cmpf ugt, %361, %cst_8 : f32
          %363 = arith.select %362, %cst_8, %361 : f32
          %364 = arith.fptosi %363 : f32 to i8
          %365 = arith.extsi %364 : i8 to i32
          linalg.yield %365 : i32
        } -> tensor<8x4x64xi32>
        %108 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [4], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %109 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%108 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %32[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %110 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%108 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %33[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %111 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 4, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %112 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%111, %109, %expanded_16, %110, %34 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%78 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_102: f32, %in_103: f32, %in_104: f32, %in_105: f32, %out: f32):
          %351 = arith.mulf %in_103, %in_104 : f32
          %352 = arith.mulf %in, %in_102 : f32
          %353 = arith.addf %352, %351 : f32
          %354 = arith.mulf %353, %in_105 : f32
          linalg.yield %354 : f32
        } -> tensor<8x4x64xf32>
        %113 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%112 : tensor<8x4x64xf32>) outs(%77 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = math.absf %in : f32
          %352 = arith.maximumf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<8x4xf32>
        %114 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%113 : tensor<8x4xf32>) outs(%76 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = arith.mulf %in, %cst_0 : f32
          linalg.yield %351 : f32
        } -> tensor<8x4xf32>
        %115 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%112, %114 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%75 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_102: f32, %out: i32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %in, %351 : f32
          %353 = arith.cmpf une, %352, %352 : f32
          %354 = arith.select %353, %cst_2, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_3 : f32
          %356 = arith.select %355, %cst_4, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_5 : f32
          %358 = arith.select %357, %cst_6, %356 : f32
          %359 = math.roundeven %358 : f32
          %360 = arith.cmpf ult, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.cmpf ugt, %361, %cst_8 : f32
          %363 = arith.select %362, %cst_8, %361 : f32
          %364 = arith.fptosi %363 : f32 to i8
          %365 = arith.extsi %364 : i8 to i32
          linalg.yield %365 : i32
        } -> tensor<8x4x64xi32>
        %116 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [5], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %117 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%116 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %32[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %118 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%116 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %33[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %119 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 5, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %120 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%119, %117, %expanded_18, %118, %34 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%78 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_102: f32, %in_103: f32, %in_104: f32, %in_105: f32, %out: f32):
          %351 = arith.mulf %in_103, %in_104 : f32
          %352 = arith.mulf %in, %in_102 : f32
          %353 = arith.addf %352, %351 : f32
          %354 = arith.mulf %353, %in_105 : f32
          linalg.yield %354 : f32
        } -> tensor<8x4x64xf32>
        %121 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%120 : tensor<8x4x64xf32>) outs(%77 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = math.absf %in : f32
          %352 = arith.maximumf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<8x4xf32>
        %122 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%121 : tensor<8x4xf32>) outs(%76 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = arith.mulf %in, %cst_0 : f32
          linalg.yield %351 : f32
        } -> tensor<8x4xf32>
        %123 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%120, %122 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%75 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_102: f32, %out: i32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %in, %351 : f32
          %353 = arith.cmpf une, %352, %352 : f32
          %354 = arith.select %353, %cst_2, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_3 : f32
          %356 = arith.select %355, %cst_4, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_5 : f32
          %358 = arith.select %357, %cst_6, %356 : f32
          %359 = math.roundeven %358 : f32
          %360 = arith.cmpf ult, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.cmpf ugt, %361, %cst_8 : f32
          %363 = arith.select %362, %cst_8, %361 : f32
          %364 = arith.fptosi %363 : f32 to i8
          %365 = arith.extsi %364 : i8 to i32
          linalg.yield %365 : i32
        } -> tensor<8x4x64xi32>
        %124 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [6], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %125 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%124 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %32[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %126 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%124 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %33[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %127 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 6, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %128 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%127, %125, %expanded_20, %126, %34 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%78 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_102: f32, %in_103: f32, %in_104: f32, %in_105: f32, %out: f32):
          %351 = arith.mulf %in_103, %in_104 : f32
          %352 = arith.mulf %in, %in_102 : f32
          %353 = arith.addf %352, %351 : f32
          %354 = arith.mulf %353, %in_105 : f32
          linalg.yield %354 : f32
        } -> tensor<8x4x64xf32>
        %129 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%128 : tensor<8x4x64xf32>) outs(%77 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = math.absf %in : f32
          %352 = arith.maximumf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<8x4xf32>
        %130 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%129 : tensor<8x4xf32>) outs(%76 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = arith.mulf %in, %cst_0 : f32
          linalg.yield %351 : f32
        } -> tensor<8x4xf32>
        %131 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%128, %130 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%75 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_102: f32, %out: i32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %in, %351 : f32
          %353 = arith.cmpf une, %352, %352 : f32
          %354 = arith.select %353, %cst_2, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_3 : f32
          %356 = arith.select %355, %cst_4, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_5 : f32
          %358 = arith.select %357, %cst_6, %356 : f32
          %359 = math.roundeven %358 : f32
          %360 = arith.cmpf ult, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.cmpf ugt, %361, %cst_8 : f32
          %363 = arith.select %362, %cst_8, %361 : f32
          %364 = arith.fptosi %363 : f32 to i8
          %365 = arith.extsi %364 : i8 to i32
          linalg.yield %365 : i32
        } -> tensor<8x4x64xi32>
        %132 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [7], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %133 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%132 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %32[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %134 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%132 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %33[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %135 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 7, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %136 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%135, %133, %expanded_22, %134, %34 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%78 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_102: f32, %in_103: f32, %in_104: f32, %in_105: f32, %out: f32):
          %351 = arith.mulf %in_103, %in_104 : f32
          %352 = arith.mulf %in, %in_102 : f32
          %353 = arith.addf %352, %351 : f32
          %354 = arith.mulf %353, %in_105 : f32
          linalg.yield %354 : f32
        } -> tensor<8x4x64xf32>
        %137 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%136 : tensor<8x4x64xf32>) outs(%77 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = math.absf %in : f32
          %352 = arith.maximumf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<8x4xf32>
        %138 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%137 : tensor<8x4xf32>) outs(%76 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = arith.mulf %in, %cst_0 : f32
          linalg.yield %351 : f32
        } -> tensor<8x4xf32>
        %139 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%136, %138 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%75 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_102: f32, %out: i32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %in, %351 : f32
          %353 = arith.cmpf une, %352, %352 : f32
          %354 = arith.select %353, %cst_2, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_3 : f32
          %356 = arith.select %355, %cst_4, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_5 : f32
          %358 = arith.select %357, %cst_6, %356 : f32
          %359 = math.roundeven %358 : f32
          %360 = arith.cmpf ult, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.cmpf ugt, %361, %cst_8 : f32
          %363 = arith.select %362, %cst_8, %361 : f32
          %364 = arith.fptosi %363 : f32 to i8
          %365 = arith.extsi %364 : i8 to i32
          linalg.yield %365 : i32
        } -> tensor<8x4x64xi32>
        %140 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [8], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %141 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%140 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %32[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %142 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%140 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %33[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %143 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 8, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %144 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%143, %141, %expanded_24, %142, %34 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%78 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_102: f32, %in_103: f32, %in_104: f32, %in_105: f32, %out: f32):
          %351 = arith.mulf %in_103, %in_104 : f32
          %352 = arith.mulf %in, %in_102 : f32
          %353 = arith.addf %352, %351 : f32
          %354 = arith.mulf %353, %in_105 : f32
          linalg.yield %354 : f32
        } -> tensor<8x4x64xf32>
        %145 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%144 : tensor<8x4x64xf32>) outs(%77 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = math.absf %in : f32
          %352 = arith.maximumf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<8x4xf32>
        %146 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%145 : tensor<8x4xf32>) outs(%76 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = arith.mulf %in, %cst_0 : f32
          linalg.yield %351 : f32
        } -> tensor<8x4xf32>
        %147 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%144, %146 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%75 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_102: f32, %out: i32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %in, %351 : f32
          %353 = arith.cmpf une, %352, %352 : f32
          %354 = arith.select %353, %cst_2, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_3 : f32
          %356 = arith.select %355, %cst_4, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_5 : f32
          %358 = arith.select %357, %cst_6, %356 : f32
          %359 = math.roundeven %358 : f32
          %360 = arith.cmpf ult, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.cmpf ugt, %361, %cst_8 : f32
          %363 = arith.select %362, %cst_8, %361 : f32
          %364 = arith.fptosi %363 : f32 to i8
          %365 = arith.extsi %364 : i8 to i32
          linalg.yield %365 : i32
        } -> tensor<8x4x64xi32>
        %148 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [9], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %149 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%148 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %32[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %150 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%148 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %33[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %151 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 9, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %152 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%151, %149, %expanded_26, %150, %34 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%78 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_102: f32, %in_103: f32, %in_104: f32, %in_105: f32, %out: f32):
          %351 = arith.mulf %in_103, %in_104 : f32
          %352 = arith.mulf %in, %in_102 : f32
          %353 = arith.addf %352, %351 : f32
          %354 = arith.mulf %353, %in_105 : f32
          linalg.yield %354 : f32
        } -> tensor<8x4x64xf32>
        %153 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%152 : tensor<8x4x64xf32>) outs(%77 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = math.absf %in : f32
          %352 = arith.maximumf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<8x4xf32>
        %154 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%153 : tensor<8x4xf32>) outs(%76 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = arith.mulf %in, %cst_0 : f32
          linalg.yield %351 : f32
        } -> tensor<8x4xf32>
        %155 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%152, %154 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%75 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_102: f32, %out: i32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %in, %351 : f32
          %353 = arith.cmpf une, %352, %352 : f32
          %354 = arith.select %353, %cst_2, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_3 : f32
          %356 = arith.select %355, %cst_4, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_5 : f32
          %358 = arith.select %357, %cst_6, %356 : f32
          %359 = math.roundeven %358 : f32
          %360 = arith.cmpf ult, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.cmpf ugt, %361, %cst_8 : f32
          %363 = arith.select %362, %cst_8, %361 : f32
          %364 = arith.fptosi %363 : f32 to i8
          %365 = arith.extsi %364 : i8 to i32
          linalg.yield %365 : i32
        } -> tensor<8x4x64xi32>
        %156 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [10], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %157 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%156 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %32[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %158 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%156 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %33[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %159 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 10, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %160 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%159, %157, %expanded_28, %158, %34 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%78 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_102: f32, %in_103: f32, %in_104: f32, %in_105: f32, %out: f32):
          %351 = arith.mulf %in_103, %in_104 : f32
          %352 = arith.mulf %in, %in_102 : f32
          %353 = arith.addf %352, %351 : f32
          %354 = arith.mulf %353, %in_105 : f32
          linalg.yield %354 : f32
        } -> tensor<8x4x64xf32>
        %161 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%160 : tensor<8x4x64xf32>) outs(%77 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = math.absf %in : f32
          %352 = arith.maximumf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<8x4xf32>
        %162 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%161 : tensor<8x4xf32>) outs(%76 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = arith.mulf %in, %cst_0 : f32
          linalg.yield %351 : f32
        } -> tensor<8x4xf32>
        %163 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%160, %162 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%75 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_102: f32, %out: i32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %in, %351 : f32
          %353 = arith.cmpf une, %352, %352 : f32
          %354 = arith.select %353, %cst_2, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_3 : f32
          %356 = arith.select %355, %cst_4, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_5 : f32
          %358 = arith.select %357, %cst_6, %356 : f32
          %359 = math.roundeven %358 : f32
          %360 = arith.cmpf ult, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.cmpf ugt, %361, %cst_8 : f32
          %363 = arith.select %362, %cst_8, %361 : f32
          %364 = arith.fptosi %363 : f32 to i8
          %365 = arith.extsi %364 : i8 to i32
          linalg.yield %365 : i32
        } -> tensor<8x4x64xi32>
        %164 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [11], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %165 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%164 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %32[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %166 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%164 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %33[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %167 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 11, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %168 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%167, %165, %expanded_30, %166, %34 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%78 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_102: f32, %in_103: f32, %in_104: f32, %in_105: f32, %out: f32):
          %351 = arith.mulf %in_103, %in_104 : f32
          %352 = arith.mulf %in, %in_102 : f32
          %353 = arith.addf %352, %351 : f32
          %354 = arith.mulf %353, %in_105 : f32
          linalg.yield %354 : f32
        } -> tensor<8x4x64xf32>
        %169 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%168 : tensor<8x4x64xf32>) outs(%77 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = math.absf %in : f32
          %352 = arith.maximumf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<8x4xf32>
        %170 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%169 : tensor<8x4xf32>) outs(%76 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = arith.mulf %in, %cst_0 : f32
          linalg.yield %351 : f32
        } -> tensor<8x4xf32>
        %171 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%168, %170 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%75 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_102: f32, %out: i32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %in, %351 : f32
          %353 = arith.cmpf une, %352, %352 : f32
          %354 = arith.select %353, %cst_2, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_3 : f32
          %356 = arith.select %355, %cst_4, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_5 : f32
          %358 = arith.select %357, %cst_6, %356 : f32
          %359 = math.roundeven %358 : f32
          %360 = arith.cmpf ult, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.cmpf ugt, %361, %cst_8 : f32
          %363 = arith.select %362, %cst_8, %361 : f32
          %364 = arith.fptosi %363 : f32 to i8
          %365 = arith.extsi %364 : i8 to i32
          linalg.yield %365 : i32
        } -> tensor<8x4x64xi32>
        %172 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [12], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %173 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%172 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %32[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %174 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%172 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %33[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %175 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 12, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %176 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%175, %173, %expanded_32, %174, %34 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%78 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_102: f32, %in_103: f32, %in_104: f32, %in_105: f32, %out: f32):
          %351 = arith.mulf %in_103, %in_104 : f32
          %352 = arith.mulf %in, %in_102 : f32
          %353 = arith.addf %352, %351 : f32
          %354 = arith.mulf %353, %in_105 : f32
          linalg.yield %354 : f32
        } -> tensor<8x4x64xf32>
        %177 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%176 : tensor<8x4x64xf32>) outs(%77 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = math.absf %in : f32
          %352 = arith.maximumf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<8x4xf32>
        %178 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%177 : tensor<8x4xf32>) outs(%76 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = arith.mulf %in, %cst_0 : f32
          linalg.yield %351 : f32
        } -> tensor<8x4xf32>
        %179 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%176, %178 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%75 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_102: f32, %out: i32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %in, %351 : f32
          %353 = arith.cmpf une, %352, %352 : f32
          %354 = arith.select %353, %cst_2, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_3 : f32
          %356 = arith.select %355, %cst_4, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_5 : f32
          %358 = arith.select %357, %cst_6, %356 : f32
          %359 = math.roundeven %358 : f32
          %360 = arith.cmpf ult, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.cmpf ugt, %361, %cst_8 : f32
          %363 = arith.select %362, %cst_8, %361 : f32
          %364 = arith.fptosi %363 : f32 to i8
          %365 = arith.extsi %364 : i8 to i32
          linalg.yield %365 : i32
        } -> tensor<8x4x64xi32>
        %180 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [13], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %181 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%180 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %32[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %182 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%180 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %33[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %183 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 13, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %184 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%183, %181, %expanded_34, %182, %34 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%78 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_102: f32, %in_103: f32, %in_104: f32, %in_105: f32, %out: f32):
          %351 = arith.mulf %in_103, %in_104 : f32
          %352 = arith.mulf %in, %in_102 : f32
          %353 = arith.addf %352, %351 : f32
          %354 = arith.mulf %353, %in_105 : f32
          linalg.yield %354 : f32
        } -> tensor<8x4x64xf32>
        %185 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%184 : tensor<8x4x64xf32>) outs(%77 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = math.absf %in : f32
          %352 = arith.maximumf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<8x4xf32>
        %186 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%185 : tensor<8x4xf32>) outs(%76 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = arith.mulf %in, %cst_0 : f32
          linalg.yield %351 : f32
        } -> tensor<8x4xf32>
        %187 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%184, %186 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%75 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_102: f32, %out: i32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %in, %351 : f32
          %353 = arith.cmpf une, %352, %352 : f32
          %354 = arith.select %353, %cst_2, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_3 : f32
          %356 = arith.select %355, %cst_4, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_5 : f32
          %358 = arith.select %357, %cst_6, %356 : f32
          %359 = math.roundeven %358 : f32
          %360 = arith.cmpf ult, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.cmpf ugt, %361, %cst_8 : f32
          %363 = arith.select %362, %cst_8, %361 : f32
          %364 = arith.fptosi %363 : f32 to i8
          %365 = arith.extsi %364 : i8 to i32
          linalg.yield %365 : i32
        } -> tensor<8x4x64xi32>
        %188 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [14], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %189 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%188 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %32[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %190 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%188 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %33[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %191 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 14, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %192 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%191, %189, %expanded_36, %190, %34 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%78 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_102: f32, %in_103: f32, %in_104: f32, %in_105: f32, %out: f32):
          %351 = arith.mulf %in_103, %in_104 : f32
          %352 = arith.mulf %in, %in_102 : f32
          %353 = arith.addf %352, %351 : f32
          %354 = arith.mulf %353, %in_105 : f32
          linalg.yield %354 : f32
        } -> tensor<8x4x64xf32>
        %193 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%192 : tensor<8x4x64xf32>) outs(%77 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = math.absf %in : f32
          %352 = arith.maximumf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<8x4xf32>
        %194 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%193 : tensor<8x4xf32>) outs(%76 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = arith.mulf %in, %cst_0 : f32
          linalg.yield %351 : f32
        } -> tensor<8x4xf32>
        %195 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%192, %194 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%75 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_102: f32, %out: i32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %in, %351 : f32
          %353 = arith.cmpf une, %352, %352 : f32
          %354 = arith.select %353, %cst_2, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_3 : f32
          %356 = arith.select %355, %cst_4, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_5 : f32
          %358 = arith.select %357, %cst_6, %356 : f32
          %359 = math.roundeven %358 : f32
          %360 = arith.cmpf ult, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.cmpf ugt, %361, %cst_8 : f32
          %363 = arith.select %362, %cst_8, %361 : f32
          %364 = arith.fptosi %363 : f32 to i8
          %365 = arith.extsi %364 : i8 to i32
          linalg.yield %365 : i32
        } -> tensor<8x4x64xi32>
        %196 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [15], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %197 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%196 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %32[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %198 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%196 : tensor<i64>) outs(%71 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %351 = arith.index_cast %in : i64 to index
          %352 = linalg.index 0 : index
          %extracted = tensor.extract %33[%351, %352] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %199 = iree_tensor_ext.dispatch.tensor.load %24, offsets = [0, 15, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %200 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%199, %197, %expanded_38, %198, %34 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%78 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_102: f32, %in_103: f32, %in_104: f32, %in_105: f32, %out: f32):
          %351 = arith.mulf %in_103, %in_104 : f32
          %352 = arith.mulf %in, %in_102 : f32
          %353 = arith.addf %352, %351 : f32
          %354 = arith.mulf %353, %in_105 : f32
          linalg.yield %354 : f32
        } -> tensor<8x4x64xf32>
        %201 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%200 : tensor<8x4x64xf32>) outs(%77 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = math.absf %in : f32
          %352 = arith.maximumf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<8x4xf32>
        %202 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%201 : tensor<8x4xf32>) outs(%76 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %351 = arith.mulf %in, %cst_0 : f32
          linalg.yield %351 : f32
        } -> tensor<8x4xf32>
        %203 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%200, %202 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%75 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_102: f32, %out: i32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %in, %351 : f32
          %353 = arith.cmpf une, %352, %352 : f32
          %354 = arith.select %353, %cst_2, %352 : f32
          %355 = arith.cmpf oeq, %354, %cst_3 : f32
          %356 = arith.select %355, %cst_4, %354 : f32
          %357 = arith.cmpf oeq, %356, %cst_5 : f32
          %358 = arith.select %357, %cst_6, %356 : f32
          %359 = math.roundeven %358 : f32
          %360 = arith.cmpf ult, %359, %cst_7 : f32
          %361 = arith.select %360, %cst_7, %359 : f32
          %362 = arith.cmpf ugt, %361, %cst_8 : f32
          %363 = arith.select %362, %cst_8, %361 : f32
          %364 = arith.fptosi %363 : f32 to i8
          %365 = arith.extsi %364 : i8 to i32
          linalg.yield %365 : i32
        } -> tensor<8x4x64xi32>
        %204 = tensor.empty(%35) : tensor<8x4x?x16xf32>
        %205 = tensor.empty(%35) : tensor<8x4x?x16xi32>
        %206 = tensor.empty(%35) : tensor<8x?x64x16xi32>
        %207 = iree_tensor_ext.dispatch.tensor.load %26, offsets = [0, 1, 0, 0], sizes = [8, %35, 64, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x130x64x16xi8>> -> tensor<8x?x64x16xi8>
        %208 = linalg.fill ins(%c0_i32 : i32) outs(%205 : tensor<8x4x?x16xi32>) -> tensor<8x4x?x16xi32>
        %209 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%207 : tensor<8x?x64x16xi8>) outs(%206 : tensor<8x?x64x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %351 = arith.extsi %in : i8 to i32
          linalg.yield %351 : i32
        } -> tensor<8x?x64x16xi32>
        %210 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%83, %209 : tensor<8x4x64xi32>, tensor<8x?x64x16xi32>) outs(%208 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x?x16xi32>
        %211 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%210, %82 : tensor<8x4x?x16xi32>, tensor<8x4xf32>) outs(%204 : tensor<8x4x?x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %in_102 : f32
          %353 = arith.mulf %352, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x4x?x16xf32>
        %collapsed_39 = tensor.collapse_shape %211 [[0, 1], [2, 3]] : tensor<8x4x?x16xf32> into tensor<32x?xf32>
        %212 = tensor.empty() : tensor<32xf32>
        %213 = linalg.fill ins(%cst_5 : f32) outs(%212 : tensor<32xf32>) -> tensor<32xf32>
        %214 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%72, %collapsed_39 : tensor<i64>, tensor<32x?xf32>) outs(%213 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_102: f32, %out: f32):
          %351 = linalg.index 1 : index
          %352 = arith.index_cast %351 : index to i64
          %353 = arith.cmpi sle, %352, %in : i64
          %354 = arith.select %353, %in_102, %cst_5 : f32
          %355 = arith.maximumf %354, %out : f32
          linalg.yield %355 : f32
        } -> tensor<32xf32>
        %215 = tensor.empty(%36) : tensor<32x?xi8>
        %216 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%72, %collapsed_39, %214 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%215 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_102: f32, %in_103: f32, %out: i8):
          %351 = linalg.index 1 : index
          %352 = arith.remsi %351, %c16 : index
          %353 = arith.divsi %351, %c16 : index
          %354 = arith.subf %in_102, %in_103 : f32
          %355 = math.exp %354 : f32
          %356 = arith.muli %353, %c16 overflow<nsw> : index
          %357 = arith.addi %352, %356 : index
          %358 = arith.index_cast %357 : index to i64
          %359 = arith.cmpi sle, %358, %in : i64
          %360 = arith.select %359, %355, %cst_2 : f32
          %361 = arith.mulf %360, %cst_8 : f32
          %362 = arith.cmpf une, %361, %361 : f32
          %363 = arith.select %362, %cst_2, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_3 : f32
          %365 = arith.select %364, %cst_4, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_5 : f32
          %367 = arith.select %366, %cst_6, %365 : f32
          %368 = math.roundeven %367 : f32
          %369 = arith.cmpf ult, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.cmpf ugt, %370, %cst_8 : f32
          %372 = arith.select %371, %cst_8, %370 : f32
          %373 = arith.fptosi %372 : f32 to i8
          linalg.yield %373 : i8
        } -> tensor<32x?xi8>
        %217 = arith.muli %35, %c16 overflow<nsw> : index
        %expanded_40 = tensor.expand_shape %216 [[0, 1], [2]] output_shape [8, 4, %217] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %218 = linalg.fill ins(%cst_2 : f32) outs(%212 : tensor<32xf32>) -> tensor<32xf32>
        %219 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%216 : tensor<32x?xi8>) outs(%218 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %351 = arith.sitofp %in : i8 to f32
          %352 = arith.addf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<32xf32>
        %expanded_41 = tensor.expand_shape %219 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %220 = tensor.empty() : tensor<8x4x4x16xf32>
        %221 = tensor.empty() : tensor<8x4x4x16xi32>
        %222 = tensor.empty(%37) : tensor<8x4x?x16xi32>
        %223 = iree_tensor_ext.dispatch.tensor.load %27, offsets = [0, 0, 0, 0], sizes = [8, 4, %37, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x2064x16xi8>> -> tensor<8x4x?x16xi8>
        %224 = tensor.empty(%36) : tensor<8x4x?xi32>
        %225 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%223 : tensor<8x4x?x16xi8>) outs(%222 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %351 = arith.extsi %in : i8 to i32
          linalg.yield %351 : i32
        } -> tensor<8x4x?x16xi32>
        %226 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_40 : tensor<8x4x?xi8>) outs(%224 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %351 = arith.extsi %in : i8 to i32
          linalg.yield %351 : i32
        } -> tensor<8x4x?xi32>
        %227 = linalg.fill ins(%c0_i32 : i32) outs(%221 : tensor<8x4x4x16xi32>) -> tensor<8x4x4x16xi32>
        %228 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%226, %225 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%227 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x4x16xi32>
        %229 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%228, %expanded_41 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%220 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %351, %cst_8 : f32
          %353 = arith.sitofp %in : i32 to f32
          %354 = arith.mulf %353, %352 : f32
          %355 = arith.mulf %354, %18 : f32
          linalg.yield %355 : f32
        } -> tensor<8x4x4x16xf32>
        %230 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%91, %209 : tensor<8x4x64xi32>, tensor<8x?x64x16xi32>) outs(%208 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x?x16xi32>
        %231 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%230, %90 : tensor<8x4x?x16xi32>, tensor<8x4xf32>) outs(%204 : tensor<8x4x?x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %in_102 : f32
          %353 = arith.mulf %352, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x4x?x16xf32>
        %collapsed_42 = tensor.collapse_shape %231 [[0, 1], [2, 3]] : tensor<8x4x?x16xf32> into tensor<32x?xf32>
        %232 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%84, %collapsed_42 : tensor<i64>, tensor<32x?xf32>) outs(%213 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_102: f32, %out: f32):
          %351 = linalg.index 1 : index
          %352 = arith.index_cast %351 : index to i64
          %353 = arith.cmpi sle, %352, %in : i64
          %354 = arith.select %353, %in_102, %cst_5 : f32
          %355 = arith.maximumf %354, %out : f32
          linalg.yield %355 : f32
        } -> tensor<32xf32>
        %233 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%84, %collapsed_42, %232 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%215 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_102: f32, %in_103: f32, %out: i8):
          %351 = linalg.index 1 : index
          %352 = arith.remsi %351, %c16 : index
          %353 = arith.divsi %351, %c16 : index
          %354 = arith.subf %in_102, %in_103 : f32
          %355 = math.exp %354 : f32
          %356 = arith.muli %353, %c16 overflow<nsw> : index
          %357 = arith.addi %352, %356 : index
          %358 = arith.index_cast %357 : index to i64
          %359 = arith.cmpi sle, %358, %in : i64
          %360 = arith.select %359, %355, %cst_2 : f32
          %361 = arith.mulf %360, %cst_8 : f32
          %362 = arith.cmpf une, %361, %361 : f32
          %363 = arith.select %362, %cst_2, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_3 : f32
          %365 = arith.select %364, %cst_4, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_5 : f32
          %367 = arith.select %366, %cst_6, %365 : f32
          %368 = math.roundeven %367 : f32
          %369 = arith.cmpf ult, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.cmpf ugt, %370, %cst_8 : f32
          %372 = arith.select %371, %cst_8, %370 : f32
          %373 = arith.fptosi %372 : f32 to i8
          linalg.yield %373 : i8
        } -> tensor<32x?xi8>
        %expanded_43 = tensor.expand_shape %233 [[0, 1], [2]] output_shape [8, 4, %217] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %234 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%233 : tensor<32x?xi8>) outs(%218 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %351 = arith.sitofp %in : i8 to f32
          %352 = arith.addf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<32xf32>
        %expanded_44 = tensor.expand_shape %234 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %235 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_43 : tensor<8x4x?xi8>) outs(%224 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %351 = arith.extsi %in : i8 to i32
          linalg.yield %351 : i32
        } -> tensor<8x4x?xi32>
        %236 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%235, %225 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%227 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x4x16xi32>
        %237 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%236, %expanded_44 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%220 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %351, %cst_8 : f32
          %353 = arith.sitofp %in : i32 to f32
          %354 = arith.mulf %353, %352 : f32
          %355 = arith.mulf %354, %18 : f32
          linalg.yield %355 : f32
        } -> tensor<8x4x4x16xf32>
        %238 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%99, %209 : tensor<8x4x64xi32>, tensor<8x?x64x16xi32>) outs(%208 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x?x16xi32>
        %239 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%238, %98 : tensor<8x4x?x16xi32>, tensor<8x4xf32>) outs(%204 : tensor<8x4x?x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %in_102 : f32
          %353 = arith.mulf %352, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x4x?x16xf32>
        %collapsed_45 = tensor.collapse_shape %239 [[0, 1], [2, 3]] : tensor<8x4x?x16xf32> into tensor<32x?xf32>
        %240 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%92, %collapsed_45 : tensor<i64>, tensor<32x?xf32>) outs(%213 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_102: f32, %out: f32):
          %351 = linalg.index 1 : index
          %352 = arith.index_cast %351 : index to i64
          %353 = arith.cmpi sle, %352, %in : i64
          %354 = arith.select %353, %in_102, %cst_5 : f32
          %355 = arith.maximumf %354, %out : f32
          linalg.yield %355 : f32
        } -> tensor<32xf32>
        %241 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%92, %collapsed_45, %240 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%215 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_102: f32, %in_103: f32, %out: i8):
          %351 = linalg.index 1 : index
          %352 = arith.remsi %351, %c16 : index
          %353 = arith.divsi %351, %c16 : index
          %354 = arith.subf %in_102, %in_103 : f32
          %355 = math.exp %354 : f32
          %356 = arith.muli %353, %c16 overflow<nsw> : index
          %357 = arith.addi %352, %356 : index
          %358 = arith.index_cast %357 : index to i64
          %359 = arith.cmpi sle, %358, %in : i64
          %360 = arith.select %359, %355, %cst_2 : f32
          %361 = arith.mulf %360, %cst_8 : f32
          %362 = arith.cmpf une, %361, %361 : f32
          %363 = arith.select %362, %cst_2, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_3 : f32
          %365 = arith.select %364, %cst_4, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_5 : f32
          %367 = arith.select %366, %cst_6, %365 : f32
          %368 = math.roundeven %367 : f32
          %369 = arith.cmpf ult, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.cmpf ugt, %370, %cst_8 : f32
          %372 = arith.select %371, %cst_8, %370 : f32
          %373 = arith.fptosi %372 : f32 to i8
          linalg.yield %373 : i8
        } -> tensor<32x?xi8>
        %expanded_46 = tensor.expand_shape %241 [[0, 1], [2]] output_shape [8, 4, %217] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %242 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%241 : tensor<32x?xi8>) outs(%218 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %351 = arith.sitofp %in : i8 to f32
          %352 = arith.addf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<32xf32>
        %expanded_47 = tensor.expand_shape %242 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %243 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_46 : tensor<8x4x?xi8>) outs(%224 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %351 = arith.extsi %in : i8 to i32
          linalg.yield %351 : i32
        } -> tensor<8x4x?xi32>
        %244 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%243, %225 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%227 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x4x16xi32>
        %245 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%244, %expanded_47 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%220 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %351, %cst_8 : f32
          %353 = arith.sitofp %in : i32 to f32
          %354 = arith.mulf %353, %352 : f32
          %355 = arith.mulf %354, %18 : f32
          linalg.yield %355 : f32
        } -> tensor<8x4x4x16xf32>
        %246 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%107, %209 : tensor<8x4x64xi32>, tensor<8x?x64x16xi32>) outs(%208 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x?x16xi32>
        %247 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%246, %106 : tensor<8x4x?x16xi32>, tensor<8x4xf32>) outs(%204 : tensor<8x4x?x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %in_102 : f32
          %353 = arith.mulf %352, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x4x?x16xf32>
        %collapsed_48 = tensor.collapse_shape %247 [[0, 1], [2, 3]] : tensor<8x4x?x16xf32> into tensor<32x?xf32>
        %248 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%100, %collapsed_48 : tensor<i64>, tensor<32x?xf32>) outs(%213 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_102: f32, %out: f32):
          %351 = linalg.index 1 : index
          %352 = arith.index_cast %351 : index to i64
          %353 = arith.cmpi sle, %352, %in : i64
          %354 = arith.select %353, %in_102, %cst_5 : f32
          %355 = arith.maximumf %354, %out : f32
          linalg.yield %355 : f32
        } -> tensor<32xf32>
        %249 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%100, %collapsed_48, %248 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%215 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_102: f32, %in_103: f32, %out: i8):
          %351 = linalg.index 1 : index
          %352 = arith.remsi %351, %c16 : index
          %353 = arith.divsi %351, %c16 : index
          %354 = arith.subf %in_102, %in_103 : f32
          %355 = math.exp %354 : f32
          %356 = arith.muli %353, %c16 overflow<nsw> : index
          %357 = arith.addi %352, %356 : index
          %358 = arith.index_cast %357 : index to i64
          %359 = arith.cmpi sle, %358, %in : i64
          %360 = arith.select %359, %355, %cst_2 : f32
          %361 = arith.mulf %360, %cst_8 : f32
          %362 = arith.cmpf une, %361, %361 : f32
          %363 = arith.select %362, %cst_2, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_3 : f32
          %365 = arith.select %364, %cst_4, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_5 : f32
          %367 = arith.select %366, %cst_6, %365 : f32
          %368 = math.roundeven %367 : f32
          %369 = arith.cmpf ult, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.cmpf ugt, %370, %cst_8 : f32
          %372 = arith.select %371, %cst_8, %370 : f32
          %373 = arith.fptosi %372 : f32 to i8
          linalg.yield %373 : i8
        } -> tensor<32x?xi8>
        %expanded_49 = tensor.expand_shape %249 [[0, 1], [2]] output_shape [8, 4, %217] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %250 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%249 : tensor<32x?xi8>) outs(%218 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %351 = arith.sitofp %in : i8 to f32
          %352 = arith.addf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<32xf32>
        %expanded_50 = tensor.expand_shape %250 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %251 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_49 : tensor<8x4x?xi8>) outs(%224 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %351 = arith.extsi %in : i8 to i32
          linalg.yield %351 : i32
        } -> tensor<8x4x?xi32>
        %252 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%251, %225 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%227 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x4x16xi32>
        %253 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%252, %expanded_50 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%220 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %351, %cst_8 : f32
          %353 = arith.sitofp %in : i32 to f32
          %354 = arith.mulf %353, %352 : f32
          %355 = arith.mulf %354, %18 : f32
          linalg.yield %355 : f32
        } -> tensor<8x4x4x16xf32>
        %254 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%115, %209 : tensor<8x4x64xi32>, tensor<8x?x64x16xi32>) outs(%208 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x?x16xi32>
        %255 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%254, %114 : tensor<8x4x?x16xi32>, tensor<8x4xf32>) outs(%204 : tensor<8x4x?x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %in_102 : f32
          %353 = arith.mulf %352, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x4x?x16xf32>
        %collapsed_51 = tensor.collapse_shape %255 [[0, 1], [2, 3]] : tensor<8x4x?x16xf32> into tensor<32x?xf32>
        %256 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%108, %collapsed_51 : tensor<i64>, tensor<32x?xf32>) outs(%213 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_102: f32, %out: f32):
          %351 = linalg.index 1 : index
          %352 = arith.index_cast %351 : index to i64
          %353 = arith.cmpi sle, %352, %in : i64
          %354 = arith.select %353, %in_102, %cst_5 : f32
          %355 = arith.maximumf %354, %out : f32
          linalg.yield %355 : f32
        } -> tensor<32xf32>
        %257 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%108, %collapsed_51, %256 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%215 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_102: f32, %in_103: f32, %out: i8):
          %351 = linalg.index 1 : index
          %352 = arith.remsi %351, %c16 : index
          %353 = arith.divsi %351, %c16 : index
          %354 = arith.subf %in_102, %in_103 : f32
          %355 = math.exp %354 : f32
          %356 = arith.muli %353, %c16 overflow<nsw> : index
          %357 = arith.addi %352, %356 : index
          %358 = arith.index_cast %357 : index to i64
          %359 = arith.cmpi sle, %358, %in : i64
          %360 = arith.select %359, %355, %cst_2 : f32
          %361 = arith.mulf %360, %cst_8 : f32
          %362 = arith.cmpf une, %361, %361 : f32
          %363 = arith.select %362, %cst_2, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_3 : f32
          %365 = arith.select %364, %cst_4, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_5 : f32
          %367 = arith.select %366, %cst_6, %365 : f32
          %368 = math.roundeven %367 : f32
          %369 = arith.cmpf ult, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.cmpf ugt, %370, %cst_8 : f32
          %372 = arith.select %371, %cst_8, %370 : f32
          %373 = arith.fptosi %372 : f32 to i8
          linalg.yield %373 : i8
        } -> tensor<32x?xi8>
        %expanded_52 = tensor.expand_shape %257 [[0, 1], [2]] output_shape [8, 4, %217] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %258 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%257 : tensor<32x?xi8>) outs(%218 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %351 = arith.sitofp %in : i8 to f32
          %352 = arith.addf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<32xf32>
        %expanded_53 = tensor.expand_shape %258 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %259 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_52 : tensor<8x4x?xi8>) outs(%224 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %351 = arith.extsi %in : i8 to i32
          linalg.yield %351 : i32
        } -> tensor<8x4x?xi32>
        %260 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%259, %225 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%227 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x4x16xi32>
        %261 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%260, %expanded_53 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%220 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %351, %cst_8 : f32
          %353 = arith.sitofp %in : i32 to f32
          %354 = arith.mulf %353, %352 : f32
          %355 = arith.mulf %354, %18 : f32
          linalg.yield %355 : f32
        } -> tensor<8x4x4x16xf32>
        %262 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%123, %209 : tensor<8x4x64xi32>, tensor<8x?x64x16xi32>) outs(%208 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x?x16xi32>
        %263 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%262, %122 : tensor<8x4x?x16xi32>, tensor<8x4xf32>) outs(%204 : tensor<8x4x?x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %in_102 : f32
          %353 = arith.mulf %352, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x4x?x16xf32>
        %collapsed_54 = tensor.collapse_shape %263 [[0, 1], [2, 3]] : tensor<8x4x?x16xf32> into tensor<32x?xf32>
        %264 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%116, %collapsed_54 : tensor<i64>, tensor<32x?xf32>) outs(%213 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_102: f32, %out: f32):
          %351 = linalg.index 1 : index
          %352 = arith.index_cast %351 : index to i64
          %353 = arith.cmpi sle, %352, %in : i64
          %354 = arith.select %353, %in_102, %cst_5 : f32
          %355 = arith.maximumf %354, %out : f32
          linalg.yield %355 : f32
        } -> tensor<32xf32>
        %265 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%116, %collapsed_54, %264 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%215 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_102: f32, %in_103: f32, %out: i8):
          %351 = linalg.index 1 : index
          %352 = arith.remsi %351, %c16 : index
          %353 = arith.divsi %351, %c16 : index
          %354 = arith.subf %in_102, %in_103 : f32
          %355 = math.exp %354 : f32
          %356 = arith.muli %353, %c16 overflow<nsw> : index
          %357 = arith.addi %352, %356 : index
          %358 = arith.index_cast %357 : index to i64
          %359 = arith.cmpi sle, %358, %in : i64
          %360 = arith.select %359, %355, %cst_2 : f32
          %361 = arith.mulf %360, %cst_8 : f32
          %362 = arith.cmpf une, %361, %361 : f32
          %363 = arith.select %362, %cst_2, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_3 : f32
          %365 = arith.select %364, %cst_4, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_5 : f32
          %367 = arith.select %366, %cst_6, %365 : f32
          %368 = math.roundeven %367 : f32
          %369 = arith.cmpf ult, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.cmpf ugt, %370, %cst_8 : f32
          %372 = arith.select %371, %cst_8, %370 : f32
          %373 = arith.fptosi %372 : f32 to i8
          linalg.yield %373 : i8
        } -> tensor<32x?xi8>
        %expanded_55 = tensor.expand_shape %265 [[0, 1], [2]] output_shape [8, 4, %217] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %266 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%265 : tensor<32x?xi8>) outs(%218 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %351 = arith.sitofp %in : i8 to f32
          %352 = arith.addf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<32xf32>
        %expanded_56 = tensor.expand_shape %266 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %267 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_55 : tensor<8x4x?xi8>) outs(%224 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %351 = arith.extsi %in : i8 to i32
          linalg.yield %351 : i32
        } -> tensor<8x4x?xi32>
        %268 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%267, %225 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%227 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x4x16xi32>
        %269 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%268, %expanded_56 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%220 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %351, %cst_8 : f32
          %353 = arith.sitofp %in : i32 to f32
          %354 = arith.mulf %353, %352 : f32
          %355 = arith.mulf %354, %18 : f32
          linalg.yield %355 : f32
        } -> tensor<8x4x4x16xf32>
        %270 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%131, %209 : tensor<8x4x64xi32>, tensor<8x?x64x16xi32>) outs(%208 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x?x16xi32>
        %271 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%270, %130 : tensor<8x4x?x16xi32>, tensor<8x4xf32>) outs(%204 : tensor<8x4x?x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %in_102 : f32
          %353 = arith.mulf %352, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x4x?x16xf32>
        %collapsed_57 = tensor.collapse_shape %271 [[0, 1], [2, 3]] : tensor<8x4x?x16xf32> into tensor<32x?xf32>
        %272 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%124, %collapsed_57 : tensor<i64>, tensor<32x?xf32>) outs(%213 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_102: f32, %out: f32):
          %351 = linalg.index 1 : index
          %352 = arith.index_cast %351 : index to i64
          %353 = arith.cmpi sle, %352, %in : i64
          %354 = arith.select %353, %in_102, %cst_5 : f32
          %355 = arith.maximumf %354, %out : f32
          linalg.yield %355 : f32
        } -> tensor<32xf32>
        %273 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%124, %collapsed_57, %272 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%215 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_102: f32, %in_103: f32, %out: i8):
          %351 = linalg.index 1 : index
          %352 = arith.remsi %351, %c16 : index
          %353 = arith.divsi %351, %c16 : index
          %354 = arith.subf %in_102, %in_103 : f32
          %355 = math.exp %354 : f32
          %356 = arith.muli %353, %c16 overflow<nsw> : index
          %357 = arith.addi %352, %356 : index
          %358 = arith.index_cast %357 : index to i64
          %359 = arith.cmpi sle, %358, %in : i64
          %360 = arith.select %359, %355, %cst_2 : f32
          %361 = arith.mulf %360, %cst_8 : f32
          %362 = arith.cmpf une, %361, %361 : f32
          %363 = arith.select %362, %cst_2, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_3 : f32
          %365 = arith.select %364, %cst_4, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_5 : f32
          %367 = arith.select %366, %cst_6, %365 : f32
          %368 = math.roundeven %367 : f32
          %369 = arith.cmpf ult, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.cmpf ugt, %370, %cst_8 : f32
          %372 = arith.select %371, %cst_8, %370 : f32
          %373 = arith.fptosi %372 : f32 to i8
          linalg.yield %373 : i8
        } -> tensor<32x?xi8>
        %expanded_58 = tensor.expand_shape %273 [[0, 1], [2]] output_shape [8, 4, %217] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %274 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%273 : tensor<32x?xi8>) outs(%218 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %351 = arith.sitofp %in : i8 to f32
          %352 = arith.addf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<32xf32>
        %expanded_59 = tensor.expand_shape %274 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %275 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_58 : tensor<8x4x?xi8>) outs(%224 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %351 = arith.extsi %in : i8 to i32
          linalg.yield %351 : i32
        } -> tensor<8x4x?xi32>
        %276 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%275, %225 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%227 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x4x16xi32>
        %277 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%276, %expanded_59 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%220 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %351, %cst_8 : f32
          %353 = arith.sitofp %in : i32 to f32
          %354 = arith.mulf %353, %352 : f32
          %355 = arith.mulf %354, %18 : f32
          linalg.yield %355 : f32
        } -> tensor<8x4x4x16xf32>
        %278 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%139, %209 : tensor<8x4x64xi32>, tensor<8x?x64x16xi32>) outs(%208 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x?x16xi32>
        %279 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%278, %138 : tensor<8x4x?x16xi32>, tensor<8x4xf32>) outs(%204 : tensor<8x4x?x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %in_102 : f32
          %353 = arith.mulf %352, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x4x?x16xf32>
        %collapsed_60 = tensor.collapse_shape %279 [[0, 1], [2, 3]] : tensor<8x4x?x16xf32> into tensor<32x?xf32>
        %280 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%132, %collapsed_60 : tensor<i64>, tensor<32x?xf32>) outs(%213 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_102: f32, %out: f32):
          %351 = linalg.index 1 : index
          %352 = arith.index_cast %351 : index to i64
          %353 = arith.cmpi sle, %352, %in : i64
          %354 = arith.select %353, %in_102, %cst_5 : f32
          %355 = arith.maximumf %354, %out : f32
          linalg.yield %355 : f32
        } -> tensor<32xf32>
        %281 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%132, %collapsed_60, %280 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%215 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_102: f32, %in_103: f32, %out: i8):
          %351 = linalg.index 1 : index
          %352 = arith.remsi %351, %c16 : index
          %353 = arith.divsi %351, %c16 : index
          %354 = arith.subf %in_102, %in_103 : f32
          %355 = math.exp %354 : f32
          %356 = arith.muli %353, %c16 overflow<nsw> : index
          %357 = arith.addi %352, %356 : index
          %358 = arith.index_cast %357 : index to i64
          %359 = arith.cmpi sle, %358, %in : i64
          %360 = arith.select %359, %355, %cst_2 : f32
          %361 = arith.mulf %360, %cst_8 : f32
          %362 = arith.cmpf une, %361, %361 : f32
          %363 = arith.select %362, %cst_2, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_3 : f32
          %365 = arith.select %364, %cst_4, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_5 : f32
          %367 = arith.select %366, %cst_6, %365 : f32
          %368 = math.roundeven %367 : f32
          %369 = arith.cmpf ult, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.cmpf ugt, %370, %cst_8 : f32
          %372 = arith.select %371, %cst_8, %370 : f32
          %373 = arith.fptosi %372 : f32 to i8
          linalg.yield %373 : i8
        } -> tensor<32x?xi8>
        %expanded_61 = tensor.expand_shape %281 [[0, 1], [2]] output_shape [8, 4, %217] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %282 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%281 : tensor<32x?xi8>) outs(%218 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %351 = arith.sitofp %in : i8 to f32
          %352 = arith.addf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<32xf32>
        %expanded_62 = tensor.expand_shape %282 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %283 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_61 : tensor<8x4x?xi8>) outs(%224 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %351 = arith.extsi %in : i8 to i32
          linalg.yield %351 : i32
        } -> tensor<8x4x?xi32>
        %284 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%283, %225 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%227 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x4x16xi32>
        %285 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%284, %expanded_62 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%220 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %351, %cst_8 : f32
          %353 = arith.sitofp %in : i32 to f32
          %354 = arith.mulf %353, %352 : f32
          %355 = arith.mulf %354, %18 : f32
          linalg.yield %355 : f32
        } -> tensor<8x4x4x16xf32>
        %286 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%147, %209 : tensor<8x4x64xi32>, tensor<8x?x64x16xi32>) outs(%208 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x?x16xi32>
        %287 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%286, %146 : tensor<8x4x?x16xi32>, tensor<8x4xf32>) outs(%204 : tensor<8x4x?x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %in_102 : f32
          %353 = arith.mulf %352, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x4x?x16xf32>
        %collapsed_63 = tensor.collapse_shape %287 [[0, 1], [2, 3]] : tensor<8x4x?x16xf32> into tensor<32x?xf32>
        %288 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%140, %collapsed_63 : tensor<i64>, tensor<32x?xf32>) outs(%213 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_102: f32, %out: f32):
          %351 = linalg.index 1 : index
          %352 = arith.index_cast %351 : index to i64
          %353 = arith.cmpi sle, %352, %in : i64
          %354 = arith.select %353, %in_102, %cst_5 : f32
          %355 = arith.maximumf %354, %out : f32
          linalg.yield %355 : f32
        } -> tensor<32xf32>
        %289 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%140, %collapsed_63, %288 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%215 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_102: f32, %in_103: f32, %out: i8):
          %351 = linalg.index 1 : index
          %352 = arith.remsi %351, %c16 : index
          %353 = arith.divsi %351, %c16 : index
          %354 = arith.subf %in_102, %in_103 : f32
          %355 = math.exp %354 : f32
          %356 = arith.muli %353, %c16 overflow<nsw> : index
          %357 = arith.addi %352, %356 : index
          %358 = arith.index_cast %357 : index to i64
          %359 = arith.cmpi sle, %358, %in : i64
          %360 = arith.select %359, %355, %cst_2 : f32
          %361 = arith.mulf %360, %cst_8 : f32
          %362 = arith.cmpf une, %361, %361 : f32
          %363 = arith.select %362, %cst_2, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_3 : f32
          %365 = arith.select %364, %cst_4, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_5 : f32
          %367 = arith.select %366, %cst_6, %365 : f32
          %368 = math.roundeven %367 : f32
          %369 = arith.cmpf ult, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.cmpf ugt, %370, %cst_8 : f32
          %372 = arith.select %371, %cst_8, %370 : f32
          %373 = arith.fptosi %372 : f32 to i8
          linalg.yield %373 : i8
        } -> tensor<32x?xi8>
        %expanded_64 = tensor.expand_shape %289 [[0, 1], [2]] output_shape [8, 4, %217] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %290 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%289 : tensor<32x?xi8>) outs(%218 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %351 = arith.sitofp %in : i8 to f32
          %352 = arith.addf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<32xf32>
        %expanded_65 = tensor.expand_shape %290 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %291 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_64 : tensor<8x4x?xi8>) outs(%224 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %351 = arith.extsi %in : i8 to i32
          linalg.yield %351 : i32
        } -> tensor<8x4x?xi32>
        %292 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%291, %225 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%227 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x4x16xi32>
        %293 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%292, %expanded_65 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%220 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %351, %cst_8 : f32
          %353 = arith.sitofp %in : i32 to f32
          %354 = arith.mulf %353, %352 : f32
          %355 = arith.mulf %354, %18 : f32
          linalg.yield %355 : f32
        } -> tensor<8x4x4x16xf32>
        %294 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%155, %209 : tensor<8x4x64xi32>, tensor<8x?x64x16xi32>) outs(%208 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x?x16xi32>
        %295 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%294, %154 : tensor<8x4x?x16xi32>, tensor<8x4xf32>) outs(%204 : tensor<8x4x?x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %in_102 : f32
          %353 = arith.mulf %352, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x4x?x16xf32>
        %collapsed_66 = tensor.collapse_shape %295 [[0, 1], [2, 3]] : tensor<8x4x?x16xf32> into tensor<32x?xf32>
        %296 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%148, %collapsed_66 : tensor<i64>, tensor<32x?xf32>) outs(%213 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_102: f32, %out: f32):
          %351 = linalg.index 1 : index
          %352 = arith.index_cast %351 : index to i64
          %353 = arith.cmpi sle, %352, %in : i64
          %354 = arith.select %353, %in_102, %cst_5 : f32
          %355 = arith.maximumf %354, %out : f32
          linalg.yield %355 : f32
        } -> tensor<32xf32>
        %297 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%148, %collapsed_66, %296 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%215 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_102: f32, %in_103: f32, %out: i8):
          %351 = linalg.index 1 : index
          %352 = arith.remsi %351, %c16 : index
          %353 = arith.divsi %351, %c16 : index
          %354 = arith.subf %in_102, %in_103 : f32
          %355 = math.exp %354 : f32
          %356 = arith.muli %353, %c16 overflow<nsw> : index
          %357 = arith.addi %352, %356 : index
          %358 = arith.index_cast %357 : index to i64
          %359 = arith.cmpi sle, %358, %in : i64
          %360 = arith.select %359, %355, %cst_2 : f32
          %361 = arith.mulf %360, %cst_8 : f32
          %362 = arith.cmpf une, %361, %361 : f32
          %363 = arith.select %362, %cst_2, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_3 : f32
          %365 = arith.select %364, %cst_4, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_5 : f32
          %367 = arith.select %366, %cst_6, %365 : f32
          %368 = math.roundeven %367 : f32
          %369 = arith.cmpf ult, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.cmpf ugt, %370, %cst_8 : f32
          %372 = arith.select %371, %cst_8, %370 : f32
          %373 = arith.fptosi %372 : f32 to i8
          linalg.yield %373 : i8
        } -> tensor<32x?xi8>
        %expanded_67 = tensor.expand_shape %297 [[0, 1], [2]] output_shape [8, 4, %217] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %298 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%297 : tensor<32x?xi8>) outs(%218 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %351 = arith.sitofp %in : i8 to f32
          %352 = arith.addf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<32xf32>
        %expanded_68 = tensor.expand_shape %298 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %299 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_67 : tensor<8x4x?xi8>) outs(%224 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %351 = arith.extsi %in : i8 to i32
          linalg.yield %351 : i32
        } -> tensor<8x4x?xi32>
        %300 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%299, %225 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%227 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x4x16xi32>
        %301 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%300, %expanded_68 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%220 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %351, %cst_8 : f32
          %353 = arith.sitofp %in : i32 to f32
          %354 = arith.mulf %353, %352 : f32
          %355 = arith.mulf %354, %18 : f32
          linalg.yield %355 : f32
        } -> tensor<8x4x4x16xf32>
        %302 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%163, %209 : tensor<8x4x64xi32>, tensor<8x?x64x16xi32>) outs(%208 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x?x16xi32>
        %303 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%302, %162 : tensor<8x4x?x16xi32>, tensor<8x4xf32>) outs(%204 : tensor<8x4x?x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %in_102 : f32
          %353 = arith.mulf %352, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x4x?x16xf32>
        %collapsed_69 = tensor.collapse_shape %303 [[0, 1], [2, 3]] : tensor<8x4x?x16xf32> into tensor<32x?xf32>
        %304 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%156, %collapsed_69 : tensor<i64>, tensor<32x?xf32>) outs(%213 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_102: f32, %out: f32):
          %351 = linalg.index 1 : index
          %352 = arith.index_cast %351 : index to i64
          %353 = arith.cmpi sle, %352, %in : i64
          %354 = arith.select %353, %in_102, %cst_5 : f32
          %355 = arith.maximumf %354, %out : f32
          linalg.yield %355 : f32
        } -> tensor<32xf32>
        %305 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%156, %collapsed_69, %304 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%215 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_102: f32, %in_103: f32, %out: i8):
          %351 = linalg.index 1 : index
          %352 = arith.remsi %351, %c16 : index
          %353 = arith.divsi %351, %c16 : index
          %354 = arith.subf %in_102, %in_103 : f32
          %355 = math.exp %354 : f32
          %356 = arith.muli %353, %c16 overflow<nsw> : index
          %357 = arith.addi %352, %356 : index
          %358 = arith.index_cast %357 : index to i64
          %359 = arith.cmpi sle, %358, %in : i64
          %360 = arith.select %359, %355, %cst_2 : f32
          %361 = arith.mulf %360, %cst_8 : f32
          %362 = arith.cmpf une, %361, %361 : f32
          %363 = arith.select %362, %cst_2, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_3 : f32
          %365 = arith.select %364, %cst_4, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_5 : f32
          %367 = arith.select %366, %cst_6, %365 : f32
          %368 = math.roundeven %367 : f32
          %369 = arith.cmpf ult, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.cmpf ugt, %370, %cst_8 : f32
          %372 = arith.select %371, %cst_8, %370 : f32
          %373 = arith.fptosi %372 : f32 to i8
          linalg.yield %373 : i8
        } -> tensor<32x?xi8>
        %expanded_70 = tensor.expand_shape %305 [[0, 1], [2]] output_shape [8, 4, %217] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %306 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%305 : tensor<32x?xi8>) outs(%218 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %351 = arith.sitofp %in : i8 to f32
          %352 = arith.addf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<32xf32>
        %expanded_71 = tensor.expand_shape %306 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %307 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_70 : tensor<8x4x?xi8>) outs(%224 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %351 = arith.extsi %in : i8 to i32
          linalg.yield %351 : i32
        } -> tensor<8x4x?xi32>
        %308 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%307, %225 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%227 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x4x16xi32>
        %309 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%308, %expanded_71 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%220 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %351, %cst_8 : f32
          %353 = arith.sitofp %in : i32 to f32
          %354 = arith.mulf %353, %352 : f32
          %355 = arith.mulf %354, %18 : f32
          linalg.yield %355 : f32
        } -> tensor<8x4x4x16xf32>
        %310 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%171, %209 : tensor<8x4x64xi32>, tensor<8x?x64x16xi32>) outs(%208 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x?x16xi32>
        %311 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%310, %170 : tensor<8x4x?x16xi32>, tensor<8x4xf32>) outs(%204 : tensor<8x4x?x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %in_102 : f32
          %353 = arith.mulf %352, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x4x?x16xf32>
        %collapsed_72 = tensor.collapse_shape %311 [[0, 1], [2, 3]] : tensor<8x4x?x16xf32> into tensor<32x?xf32>
        %312 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%164, %collapsed_72 : tensor<i64>, tensor<32x?xf32>) outs(%213 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_102: f32, %out: f32):
          %351 = linalg.index 1 : index
          %352 = arith.index_cast %351 : index to i64
          %353 = arith.cmpi sle, %352, %in : i64
          %354 = arith.select %353, %in_102, %cst_5 : f32
          %355 = arith.maximumf %354, %out : f32
          linalg.yield %355 : f32
        } -> tensor<32xf32>
        %313 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%164, %collapsed_72, %312 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%215 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_102: f32, %in_103: f32, %out: i8):
          %351 = linalg.index 1 : index
          %352 = arith.remsi %351, %c16 : index
          %353 = arith.divsi %351, %c16 : index
          %354 = arith.subf %in_102, %in_103 : f32
          %355 = math.exp %354 : f32
          %356 = arith.muli %353, %c16 overflow<nsw> : index
          %357 = arith.addi %352, %356 : index
          %358 = arith.index_cast %357 : index to i64
          %359 = arith.cmpi sle, %358, %in : i64
          %360 = arith.select %359, %355, %cst_2 : f32
          %361 = arith.mulf %360, %cst_8 : f32
          %362 = arith.cmpf une, %361, %361 : f32
          %363 = arith.select %362, %cst_2, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_3 : f32
          %365 = arith.select %364, %cst_4, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_5 : f32
          %367 = arith.select %366, %cst_6, %365 : f32
          %368 = math.roundeven %367 : f32
          %369 = arith.cmpf ult, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.cmpf ugt, %370, %cst_8 : f32
          %372 = arith.select %371, %cst_8, %370 : f32
          %373 = arith.fptosi %372 : f32 to i8
          linalg.yield %373 : i8
        } -> tensor<32x?xi8>
        %expanded_73 = tensor.expand_shape %313 [[0, 1], [2]] output_shape [8, 4, %217] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %314 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%313 : tensor<32x?xi8>) outs(%218 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %351 = arith.sitofp %in : i8 to f32
          %352 = arith.addf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<32xf32>
        %expanded_74 = tensor.expand_shape %314 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %315 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_73 : tensor<8x4x?xi8>) outs(%224 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %351 = arith.extsi %in : i8 to i32
          linalg.yield %351 : i32
        } -> tensor<8x4x?xi32>
        %316 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%315, %225 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%227 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x4x16xi32>
        %317 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%316, %expanded_74 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%220 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %351, %cst_8 : f32
          %353 = arith.sitofp %in : i32 to f32
          %354 = arith.mulf %353, %352 : f32
          %355 = arith.mulf %354, %18 : f32
          linalg.yield %355 : f32
        } -> tensor<8x4x4x16xf32>
        %318 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%179, %209 : tensor<8x4x64xi32>, tensor<8x?x64x16xi32>) outs(%208 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x?x16xi32>
        %319 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%318, %178 : tensor<8x4x?x16xi32>, tensor<8x4xf32>) outs(%204 : tensor<8x4x?x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %in_102 : f32
          %353 = arith.mulf %352, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x4x?x16xf32>
        %collapsed_75 = tensor.collapse_shape %319 [[0, 1], [2, 3]] : tensor<8x4x?x16xf32> into tensor<32x?xf32>
        %320 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%172, %collapsed_75 : tensor<i64>, tensor<32x?xf32>) outs(%213 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_102: f32, %out: f32):
          %351 = linalg.index 1 : index
          %352 = arith.index_cast %351 : index to i64
          %353 = arith.cmpi sle, %352, %in : i64
          %354 = arith.select %353, %in_102, %cst_5 : f32
          %355 = arith.maximumf %354, %out : f32
          linalg.yield %355 : f32
        } -> tensor<32xf32>
        %321 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%172, %collapsed_75, %320 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%215 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_102: f32, %in_103: f32, %out: i8):
          %351 = linalg.index 1 : index
          %352 = arith.remsi %351, %c16 : index
          %353 = arith.divsi %351, %c16 : index
          %354 = arith.subf %in_102, %in_103 : f32
          %355 = math.exp %354 : f32
          %356 = arith.muli %353, %c16 overflow<nsw> : index
          %357 = arith.addi %352, %356 : index
          %358 = arith.index_cast %357 : index to i64
          %359 = arith.cmpi sle, %358, %in : i64
          %360 = arith.select %359, %355, %cst_2 : f32
          %361 = arith.mulf %360, %cst_8 : f32
          %362 = arith.cmpf une, %361, %361 : f32
          %363 = arith.select %362, %cst_2, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_3 : f32
          %365 = arith.select %364, %cst_4, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_5 : f32
          %367 = arith.select %366, %cst_6, %365 : f32
          %368 = math.roundeven %367 : f32
          %369 = arith.cmpf ult, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.cmpf ugt, %370, %cst_8 : f32
          %372 = arith.select %371, %cst_8, %370 : f32
          %373 = arith.fptosi %372 : f32 to i8
          linalg.yield %373 : i8
        } -> tensor<32x?xi8>
        %expanded_76 = tensor.expand_shape %321 [[0, 1], [2]] output_shape [8, 4, %217] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %322 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%321 : tensor<32x?xi8>) outs(%218 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %351 = arith.sitofp %in : i8 to f32
          %352 = arith.addf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<32xf32>
        %expanded_77 = tensor.expand_shape %322 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %323 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_76 : tensor<8x4x?xi8>) outs(%224 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %351 = arith.extsi %in : i8 to i32
          linalg.yield %351 : i32
        } -> tensor<8x4x?xi32>
        %324 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%323, %225 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%227 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x4x16xi32>
        %325 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%324, %expanded_77 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%220 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %351, %cst_8 : f32
          %353 = arith.sitofp %in : i32 to f32
          %354 = arith.mulf %353, %352 : f32
          %355 = arith.mulf %354, %18 : f32
          linalg.yield %355 : f32
        } -> tensor<8x4x4x16xf32>
        %326 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%187, %209 : tensor<8x4x64xi32>, tensor<8x?x64x16xi32>) outs(%208 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x?x16xi32>
        %327 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%326, %186 : tensor<8x4x?x16xi32>, tensor<8x4xf32>) outs(%204 : tensor<8x4x?x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %in_102 : f32
          %353 = arith.mulf %352, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x4x?x16xf32>
        %collapsed_78 = tensor.collapse_shape %327 [[0, 1], [2, 3]] : tensor<8x4x?x16xf32> into tensor<32x?xf32>
        %328 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%180, %collapsed_78 : tensor<i64>, tensor<32x?xf32>) outs(%213 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_102: f32, %out: f32):
          %351 = linalg.index 1 : index
          %352 = arith.index_cast %351 : index to i64
          %353 = arith.cmpi sle, %352, %in : i64
          %354 = arith.select %353, %in_102, %cst_5 : f32
          %355 = arith.maximumf %354, %out : f32
          linalg.yield %355 : f32
        } -> tensor<32xf32>
        %329 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%180, %collapsed_78, %328 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%215 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_102: f32, %in_103: f32, %out: i8):
          %351 = linalg.index 1 : index
          %352 = arith.remsi %351, %c16 : index
          %353 = arith.divsi %351, %c16 : index
          %354 = arith.subf %in_102, %in_103 : f32
          %355 = math.exp %354 : f32
          %356 = arith.muli %353, %c16 overflow<nsw> : index
          %357 = arith.addi %352, %356 : index
          %358 = arith.index_cast %357 : index to i64
          %359 = arith.cmpi sle, %358, %in : i64
          %360 = arith.select %359, %355, %cst_2 : f32
          %361 = arith.mulf %360, %cst_8 : f32
          %362 = arith.cmpf une, %361, %361 : f32
          %363 = arith.select %362, %cst_2, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_3 : f32
          %365 = arith.select %364, %cst_4, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_5 : f32
          %367 = arith.select %366, %cst_6, %365 : f32
          %368 = math.roundeven %367 : f32
          %369 = arith.cmpf ult, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.cmpf ugt, %370, %cst_8 : f32
          %372 = arith.select %371, %cst_8, %370 : f32
          %373 = arith.fptosi %372 : f32 to i8
          linalg.yield %373 : i8
        } -> tensor<32x?xi8>
        %expanded_79 = tensor.expand_shape %329 [[0, 1], [2]] output_shape [8, 4, %217] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %330 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%329 : tensor<32x?xi8>) outs(%218 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %351 = arith.sitofp %in : i8 to f32
          %352 = arith.addf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<32xf32>
        %expanded_80 = tensor.expand_shape %330 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %331 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_79 : tensor<8x4x?xi8>) outs(%224 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %351 = arith.extsi %in : i8 to i32
          linalg.yield %351 : i32
        } -> tensor<8x4x?xi32>
        %332 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%331, %225 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%227 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x4x16xi32>
        %333 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%332, %expanded_80 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%220 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %351, %cst_8 : f32
          %353 = arith.sitofp %in : i32 to f32
          %354 = arith.mulf %353, %352 : f32
          %355 = arith.mulf %354, %18 : f32
          linalg.yield %355 : f32
        } -> tensor<8x4x4x16xf32>
        %334 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%195, %209 : tensor<8x4x64xi32>, tensor<8x?x64x16xi32>) outs(%208 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x?x16xi32>
        %335 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%334, %194 : tensor<8x4x?x16xi32>, tensor<8x4xf32>) outs(%204 : tensor<8x4x?x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %in_102 : f32
          %353 = arith.mulf %352, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x4x?x16xf32>
        %collapsed_81 = tensor.collapse_shape %335 [[0, 1], [2, 3]] : tensor<8x4x?x16xf32> into tensor<32x?xf32>
        %336 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%188, %collapsed_81 : tensor<i64>, tensor<32x?xf32>) outs(%213 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_102: f32, %out: f32):
          %351 = linalg.index 1 : index
          %352 = arith.index_cast %351 : index to i64
          %353 = arith.cmpi sle, %352, %in : i64
          %354 = arith.select %353, %in_102, %cst_5 : f32
          %355 = arith.maximumf %354, %out : f32
          linalg.yield %355 : f32
        } -> tensor<32xf32>
        %337 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%188, %collapsed_81, %336 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%215 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_102: f32, %in_103: f32, %out: i8):
          %351 = linalg.index 1 : index
          %352 = arith.remsi %351, %c16 : index
          %353 = arith.divsi %351, %c16 : index
          %354 = arith.subf %in_102, %in_103 : f32
          %355 = math.exp %354 : f32
          %356 = arith.muli %353, %c16 overflow<nsw> : index
          %357 = arith.addi %352, %356 : index
          %358 = arith.index_cast %357 : index to i64
          %359 = arith.cmpi sle, %358, %in : i64
          %360 = arith.select %359, %355, %cst_2 : f32
          %361 = arith.mulf %360, %cst_8 : f32
          %362 = arith.cmpf une, %361, %361 : f32
          %363 = arith.select %362, %cst_2, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_3 : f32
          %365 = arith.select %364, %cst_4, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_5 : f32
          %367 = arith.select %366, %cst_6, %365 : f32
          %368 = math.roundeven %367 : f32
          %369 = arith.cmpf ult, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.cmpf ugt, %370, %cst_8 : f32
          %372 = arith.select %371, %cst_8, %370 : f32
          %373 = arith.fptosi %372 : f32 to i8
          linalg.yield %373 : i8
        } -> tensor<32x?xi8>
        %expanded_82 = tensor.expand_shape %337 [[0, 1], [2]] output_shape [8, 4, %217] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %338 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%337 : tensor<32x?xi8>) outs(%218 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %351 = arith.sitofp %in : i8 to f32
          %352 = arith.addf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<32xf32>
        %expanded_83 = tensor.expand_shape %338 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %339 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_82 : tensor<8x4x?xi8>) outs(%224 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %351 = arith.extsi %in : i8 to i32
          linalg.yield %351 : i32
        } -> tensor<8x4x?xi32>
        %340 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%339, %225 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%227 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x4x16xi32>
        %341 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%340, %expanded_83 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%220 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %351, %cst_8 : f32
          %353 = arith.sitofp %in : i32 to f32
          %354 = arith.mulf %353, %352 : f32
          %355 = arith.mulf %354, %18 : f32
          linalg.yield %355 : f32
        } -> tensor<8x4x4x16xf32>
        %342 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%203, %209 : tensor<8x4x64xi32>, tensor<8x?x64x16xi32>) outs(%208 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x?x16xi32>
        %343 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%342, %202 : tensor<8x4x?x16xi32>, tensor<8x4xf32>) outs(%204 : tensor<8x4x?x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.sitofp %in : i32 to f32
          %352 = arith.mulf %351, %in_102 : f32
          %353 = arith.mulf %352, %cst : f32
          linalg.yield %353 : f32
        } -> tensor<8x4x?x16xf32>
        %collapsed_84 = tensor.collapse_shape %343 [[0, 1], [2, 3]] : tensor<8x4x?x16xf32> into tensor<32x?xf32>
        %344 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%196, %collapsed_84 : tensor<i64>, tensor<32x?xf32>) outs(%213 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_102: f32, %out: f32):
          %351 = linalg.index 1 : index
          %352 = arith.index_cast %351 : index to i64
          %353 = arith.cmpi sle, %352, %in : i64
          %354 = arith.select %353, %in_102, %cst_5 : f32
          %355 = arith.maximumf %354, %out : f32
          linalg.yield %355 : f32
        } -> tensor<32xf32>
        %345 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%196, %collapsed_84, %344 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%215 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_102: f32, %in_103: f32, %out: i8):
          %351 = linalg.index 1 : index
          %352 = arith.remsi %351, %c16 : index
          %353 = arith.divsi %351, %c16 : index
          %354 = arith.subf %in_102, %in_103 : f32
          %355 = math.exp %354 : f32
          %356 = arith.muli %353, %c16 overflow<nsw> : index
          %357 = arith.addi %352, %356 : index
          %358 = arith.index_cast %357 : index to i64
          %359 = arith.cmpi sle, %358, %in : i64
          %360 = arith.select %359, %355, %cst_2 : f32
          %361 = arith.mulf %360, %cst_8 : f32
          %362 = arith.cmpf une, %361, %361 : f32
          %363 = arith.select %362, %cst_2, %361 : f32
          %364 = arith.cmpf oeq, %363, %cst_3 : f32
          %365 = arith.select %364, %cst_4, %363 : f32
          %366 = arith.cmpf oeq, %365, %cst_5 : f32
          %367 = arith.select %366, %cst_6, %365 : f32
          %368 = math.roundeven %367 : f32
          %369 = arith.cmpf ult, %368, %cst_7 : f32
          %370 = arith.select %369, %cst_7, %368 : f32
          %371 = arith.cmpf ugt, %370, %cst_8 : f32
          %372 = arith.select %371, %cst_8, %370 : f32
          %373 = arith.fptosi %372 : f32 to i8
          linalg.yield %373 : i8
        } -> tensor<32x?xi8>
        %expanded_85 = tensor.expand_shape %345 [[0, 1], [2]] output_shape [8, 4, %217] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %346 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%345 : tensor<32x?xi8>) outs(%218 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %351 = arith.sitofp %in : i8 to f32
          %352 = arith.addf %351, %out : f32
          linalg.yield %352 : f32
        } -> tensor<32xf32>
        %expanded_86 = tensor.expand_shape %346 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %347 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_85 : tensor<8x4x?xi8>) outs(%224 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %351 = arith.extsi %in : i8 to i32
          linalg.yield %351 : i32
        } -> tensor<8x4x?xi32>
        %348 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%347, %225 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%227 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_102: i32, %out: i32):
          %351 = arith.muli %in, %in_102 : i32
          %352 = arith.addi %351, %out : i32
          linalg.yield %352 : i32
        } -> tensor<8x4x4x16xi32>
        %349 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%348, %expanded_86 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%220 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_102: f32, %out: f32):
          %351 = arith.divf %cst_1, %in_102 : f32
          %352 = arith.mulf %351, %cst_8 : f32
          %353 = arith.sitofp %in : i32 to f32
          %354 = arith.mulf %353, %352 : f32
          %355 = arith.mulf %354, %18 : f32
          linalg.yield %355 : f32
        } -> tensor<8x4x4x16xf32>
        %350 = tensor.empty() : tensor<16x8x4x4x16xf32>
        %inserted_slice = tensor.insert_slice %229 into %350[0, 0, 0, 0, 0] [1, 8, 4, 4, 16] [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> into tensor<16x8x4x4x16xf32>
        %inserted_slice_87 = tensor.insert_slice %237 into %inserted_slice[1, 0, 0, 0, 0] [1, 8, 4, 4, 16] [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> into tensor<16x8x4x4x16xf32>
        %inserted_slice_88 = tensor.insert_slice %245 into %inserted_slice_87[2, 0, 0, 0, 0] [1, 8, 4, 4, 16] [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> into tensor<16x8x4x4x16xf32>
        %inserted_slice_89 = tensor.insert_slice %253 into %inserted_slice_88[3, 0, 0, 0, 0] [1, 8, 4, 4, 16] [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> into tensor<16x8x4x4x16xf32>
        %inserted_slice_90 = tensor.insert_slice %261 into %inserted_slice_89[4, 0, 0, 0, 0] [1, 8, 4, 4, 16] [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> into tensor<16x8x4x4x16xf32>
        %inserted_slice_91 = tensor.insert_slice %269 into %inserted_slice_90[5, 0, 0, 0, 0] [1, 8, 4, 4, 16] [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> into tensor<16x8x4x4x16xf32>
        %inserted_slice_92 = tensor.insert_slice %277 into %inserted_slice_91[6, 0, 0, 0, 0] [1, 8, 4, 4, 16] [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> into tensor<16x8x4x4x16xf32>
        %inserted_slice_93 = tensor.insert_slice %285 into %inserted_slice_92[7, 0, 0, 0, 0] [1, 8, 4, 4, 16] [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> into tensor<16x8x4x4x16xf32>
        %inserted_slice_94 = tensor.insert_slice %293 into %inserted_slice_93[8, 0, 0, 0, 0] [1, 8, 4, 4, 16] [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> into tensor<16x8x4x4x16xf32>
        %inserted_slice_95 = tensor.insert_slice %301 into %inserted_slice_94[9, 0, 0, 0, 0] [1, 8, 4, 4, 16] [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> into tensor<16x8x4x4x16xf32>
        %inserted_slice_96 = tensor.insert_slice %309 into %inserted_slice_95[10, 0, 0, 0, 0] [1, 8, 4, 4, 16] [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> into tensor<16x8x4x4x16xf32>
        %inserted_slice_97 = tensor.insert_slice %317 into %inserted_slice_96[11, 0, 0, 0, 0] [1, 8, 4, 4, 16] [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> into tensor<16x8x4x4x16xf32>
        %inserted_slice_98 = tensor.insert_slice %325 into %inserted_slice_97[12, 0, 0, 0, 0] [1, 8, 4, 4, 16] [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> into tensor<16x8x4x4x16xf32>
        %inserted_slice_99 = tensor.insert_slice %333 into %inserted_slice_98[13, 0, 0, 0, 0] [1, 8, 4, 4, 16] [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> into tensor<16x8x4x4x16xf32>
        %inserted_slice_100 = tensor.insert_slice %341 into %inserted_slice_99[14, 0, 0, 0, 0] [1, 8, 4, 4, 16] [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> into tensor<16x8x4x4x16xf32>
        %inserted_slice_101 = tensor.insert_slice %349 into %inserted_slice_100[15, 0, 0, 0, 0] [1, 8, 4, 4, 16] [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> into tensor<16x8x4x4x16xf32>
        iree_tensor_ext.dispatch.tensor.store %inserted_slice_101, %28, offsets = [0, 0, 0, 0, 0], sizes = [16, 8, 4, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<16x8x4x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x4x4x16xf32>>
        return
      }
    }
  }
}
