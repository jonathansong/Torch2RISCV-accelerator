hal.executable public @prefill$async_dispatch_100 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_100_matmul_like_8x4x4x16xD_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2, %arg3)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_100_matmul_like_8x4x4x16xD_i32() {
        %c32_i64 = arith.constant 32 : i64
        %cst = arith.constant 1.250000e-01 : f32
        %c0_i64 = arith.constant 0 : i64
        %cst_0 = arith.constant 0.00787401571 : f32
        %cst_1 = arith.constant 1.000000e+00 : f32
        %cst_2 = arith.constant 0.000000e+00 : f32
        %cst_3 = arith.constant 0x7F800000 : f32
        %cst_4 = arith.constant 3.40282347E+38 : f32
        %cst_5 = arith.constant 0xFF800000 : f32
        %cst_6 = arith.constant -3.40282347E+38 : f32
        %cst_7 = arith.constant -1.270000e+02 : f32
        %cst_8 = arith.constant 1.270000e+02 : f32
        %c32 = arith.constant 32 : index
        %c2 = arith.constant 2 : index
        %c1 = arith.constant 1 : index
        %c0 = arith.constant 0 : index
        %c2814976 = arith.constant 2814976 : index
        %c2290688 = arith.constant 2290688 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
        %7 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
        %8 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(8) : i32
        %9 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(9) : i32
        %10 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(10) : i32
        %11 = hal.interface.constant.load layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(11) : i32
        %12 = arith.index_castui %0 : i32 to index
        %13 = arith.index_castui %0 : i32 to index
        %14 = arith.index_castui %1 : i32 to index
        %15 = arith.index_castui %2 : i32 to index
        %16 = arith.index_castui %3 : i32 to index
        %17 = arith.extui %4 : i32 to i64
        %18 = arith.extui %5 : i32 to i64
        %19 = arith.shli %18, %c32_i64 : i64
        %20 = arith.ori %17, %19 : i64
        %21 = arith.index_castui %20 : i64 to index
        %22 = arith.extui %6 : i32 to i64
        %23 = arith.extui %7 : i32 to i64
        %24 = arith.shli %23, %c32_i64 : i64
        %25 = arith.ori %22, %24 : i64
        %26 = arith.index_castui %25 : i64 to index
        %27 = arith.extui %8 : i32 to i64
        %28 = arith.extui %9 : i32 to i64
        %29 = arith.shli %28, %c32_i64 : i64
        %30 = arith.ori %27, %29 : i64
        %31 = arith.index_castui %30 : i64 to index
        %32 = arith.bitcast %10 : i32 to f32
        %33 = arith.index_castui %11 : i32 to index
        %34:9 = util.assume.int 
            %12[<umin = 131072, umax = 131072, udiv = 131072>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>], 
            %13[<umin = 131072, umax = 131072, udiv = 131072>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>], 
            %14[<umin = 3975168, umax = 3975168, udiv = 3975168>, <umin = 3966976, umax = 3966976, udiv = 3966976>, <umin = 3958784, umax = 3958784, udiv = 3958784>, <umin = 3950592, umax = 3950592, udiv = 3950592>, <umin = 3942400, umax = 3942400, udiv = 3942400>, <umin = 3934208, umax = 3934208, udiv = 3934208>, <umin = 3926016, umax = 3926016, udiv = 3926016>, <umin = 3917824, umax = 3917824, udiv = 3917824>, <umin = 3909632, umax = 3909632, udiv = 3909632>, <umin = 3901440, umax = 3901440, udiv = 3901440>, <umin = 3893248, umax = 3893248, udiv = 3893248>, <umin = 3885056, umax = 3885056, udiv = 3885056>, <umin = 3876864, umax = 3876864, udiv = 3876864>, <umin = 3868672, umax = 3868672, udiv = 3868672>, <umin = 3860480, umax = 3860480, udiv = 3860480>, <umin = 3852288, umax = 3852288, udiv = 3852288>, <umin = 3975168, umax = 3975168, udiv = 3975168>, <umin = 3966976, umax = 3966976, udiv = 3966976>, <umin = 3958784, umax = 3958784, udiv = 3958784>, <umin = 3950592, umax = 3950592, udiv = 3950592>, <umin = 3942400, umax = 3942400, udiv = 3942400>, <umin = 3934208, umax = 3934208, udiv = 3934208>, <umin = 3926016, umax = 3926016, udiv = 3926016>, <umin = 3917824, umax = 3917824, udiv = 3917824>, <umin = 3909632, umax = 3909632, udiv = 3909632>, <umin = 3901440, umax = 3901440, udiv = 3901440>, <umin = 3893248, umax = 3893248, udiv = 3893248>, <umin = 3885056, umax = 3885056, udiv = 3885056>, <umin = 3876864, umax = 3876864, udiv = 3876864>, <umin = 3868672, umax = 3868672, udiv = 3868672>, <umin = 3860480, umax = 3860480, udiv = 3860480>, <umin = 3852288, umax = 3852288, udiv = 3852288>], 
            %15[<umin = 16777216, umax = 16777216, udiv = 16777216>, <umin = 17833984, umax = 17833984, udiv = 17833984>, <umin = 18890752, umax = 18890752, udiv = 18890752>, <umin = 19947520, umax = 19947520, udiv = 19947520>, <umin = 21004288, umax = 21004288, udiv = 21004288>, <umin = 22061056, umax = 22061056, udiv = 22061056>, <umin = 23117824, umax = 23117824, udiv = 23117824>, <umin = 24174592, umax = 24174592, udiv = 24174592>, <umin = 25231360, umax = 25231360, udiv = 25231360>, <umin = 26288128, umax = 26288128, udiv = 26288128>, <umin = 27344896, umax = 27344896, udiv = 27344896>, <umin = 28401664, umax = 28401664, udiv = 28401664>, <umin = 29458432, umax = 29458432, udiv = 29458432>, <umin = 30515200, umax = 30515200, udiv = 30515200>, <umin = 31571968, umax = 31571968, udiv = 31571968>, <umin = 32628736, umax = 32628736, udiv = 32628736>, <umin = 16777216, umax = 16777216, udiv = 16777216>, <umin = 17833984, umax = 17833984, udiv = 17833984>, <umin = 18890752, umax = 18890752, udiv = 18890752>, <umin = 19947520, umax = 19947520, udiv = 19947520>, <umin = 21004288, umax = 21004288, udiv = 21004288>, <umin = 22061056, umax = 22061056, udiv = 22061056>, <umin = 23117824, umax = 23117824, udiv = 23117824>, <umin = 24174592, umax = 24174592, udiv = 24174592>, <umin = 25231360, umax = 25231360, udiv = 25231360>, <umin = 26288128, umax = 26288128, udiv = 26288128>, <umin = 27344896, umax = 27344896, udiv = 27344896>, <umin = 28401664, umax = 28401664, udiv = 28401664>, <umin = 29458432, umax = 29458432, udiv = 29458432>, <umin = 30515200, umax = 30515200, udiv = 30515200>, <umin = 31571968, umax = 31571968, udiv = 31571968>, <umin = 32628736, umax = 32628736, udiv = 32628736>], 
            %16[<umin = 361024, umax = 361024, udiv = 361024>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 361024, umax = 361024, udiv = 361024>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>, <umin = 131072, umax = 131072, udiv = 131072>], 
            %21<umin = 0, umax = 9007199254740991>, 
            %26<umin = 0, umax = 9007199254740991>, 
            %31<umin = 0, umax = 9007199254740991>, 
            %33[<umin = 0, umax = 0>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 4096, umax = 4096, udiv = 4096>, <umin = 6144, umax = 6144, udiv = 6144>, <umin = 8192, umax = 8192, udiv = 8192>, <umin = 10240, umax = 10240, udiv = 10240>, <umin = 12288, umax = 12288, udiv = 12288>, <umin = 14336, umax = 14336, udiv = 14336>, <umin = 16384, umax = 16384, udiv = 16384>, <umin = 18432, umax = 18432, udiv = 18432>, <umin = 20480, umax = 20480, udiv = 20480>, <umin = 22528, umax = 22528, udiv = 22528>, <umin = 24576, umax = 24576, udiv = 24576>, <umin = 26624, umax = 26624, udiv = 26624>, <umin = 28672, umax = 28672, udiv = 28672>, <umin = 30720, umax = 30720, udiv = 30720>, <umin = 0, umax = 0>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 4096, umax = 4096, udiv = 4096>, <umin = 6144, umax = 6144, udiv = 6144>, <umin = 8192, umax = 8192, udiv = 8192>, <umin = 10240, umax = 10240, udiv = 10240>, <umin = 12288, umax = 12288, udiv = 12288>, <umin = 14336, umax = 14336, udiv = 14336>, <umin = 16384, umax = 16384, udiv = 16384>, <umin = 18432, umax = 18432, udiv = 18432>, <umin = 20480, umax = 20480, udiv = 20480>, <umin = 22528, umax = 22528, udiv = 22528>, <umin = 24576, umax = 24576, udiv = 24576>, <umin = 26624, umax = 26624, udiv = 26624>, <umin = 28672, umax = 28672, udiv = 28672>, <umin = 30720, umax = 30720, udiv = 30720>]
          : index, index, index, index, index, index, index, index, index
        %35 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%34#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>>
        %36 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>>
        %37 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c2814976) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>>
        %38 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c2290688) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>>
        %39 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%34#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>>
        %40 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%34#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x64xf32>>
        %41 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32768x8x64xi8>>
        %42 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%34#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x2064x16xi8>>
        %43 = hal.interface.binding.subspan layout(<constants = 12, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%34#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x4x4x16xf32>>
        %44 = iree_tensor_ext.dispatch.workload.ordinal %34#5, 0 : index
        %45 = iree_tensor_ext.dispatch.workload.ordinal %34#6, 1 : index
        %46 = iree_tensor_ext.dispatch.workload.ordinal %34#7, 2 : index
        %47 = iree_tensor_ext.dispatch.tensor.load %37, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>> -> tensor<2048x64xf32>
        %48 = iree_tensor_ext.dispatch.tensor.load %38, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>> -> tensor<2048x64xf32>
        %49 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [0, 0, 0], sizes = [8, 4, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x64xf32>> -> tensor<8x4x64xf32>
        %50 = util.assume.int %44<umin = 0, umax = 2048> : index
        %51 = util.assume.int %45<umin = 0, umax = 2048> : index
        %52 = util.assume.int %46<umin = 0, umax = 2048> : index
        %53 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 0, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %54 = tensor.empty() : tensor<2048xf32>
        %55 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%54 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %364 = linalg.index 0 : index
          %365 = arith.remsi %364, %c2 : index
          %366 = arith.divsi %364, %c2 : index
          %367 = arith.remsi %366, %c32 : index
          %368 = arith.divsi %366, %c32 : index
          %369 = arith.remsi %368, %c32 : index
          %370 = arith.subi %c1, %365 : index
          %extracted = tensor.extract %53[%c0, %369, %c0, %367, %370, %c0] : tensor<1x32x1x32x2x1xf32>
          %371 = arith.negf %extracted : f32
          %372 = arith.cmpi eq, %370, %c1 : index
          %373 = arith.select %372, %371, %extracted : f32
          linalg.yield %373 : f32
        } -> tensor<2048xf32>
        %expanded = tensor.expand_shape %55 [[0, 1, 2]] output_shape [8, 4, 64] : tensor<2048xf32> into tensor<8x4x64xf32>
        %56 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 1, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %57 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%54 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %364 = linalg.index 0 : index
          %365 = arith.remsi %364, %c2 : index
          %366 = arith.divsi %364, %c2 : index
          %367 = arith.remsi %366, %c32 : index
          %368 = arith.divsi %366, %c32 : index
          %369 = arith.remsi %368, %c32 : index
          %370 = arith.subi %c1, %365 : index
          %extracted = tensor.extract %56[%c0, %369, %c0, %367, %370, %c0] : tensor<1x32x1x32x2x1xf32>
          %371 = arith.negf %extracted : f32
          %372 = arith.cmpi eq, %370, %c1 : index
          %373 = arith.select %372, %371, %extracted : f32
          linalg.yield %373 : f32
        } -> tensor<2048xf32>
        %expanded_9 = tensor.expand_shape %57 [[0, 1, 2]] output_shape [8, 4, 64] : tensor<2048xf32> into tensor<8x4x64xf32>
        %58 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 2, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %59 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%54 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %364 = linalg.index 0 : index
          %365 = arith.remsi %364, %c2 : index
          %366 = arith.divsi %364, %c2 : index
          %367 = arith.remsi %366, %c32 : index
          %368 = arith.divsi %366, %c32 : index
          %369 = arith.remsi %368, %c32 : index
          %370 = arith.subi %c1, %365 : index
          %extracted = tensor.extract %58[%c0, %369, %c0, %367, %370, %c0] : tensor<1x32x1x32x2x1xf32>
          %371 = arith.negf %extracted : f32
          %372 = arith.cmpi eq, %370, %c1 : index
          %373 = arith.select %372, %371, %extracted : f32
          linalg.yield %373 : f32
        } -> tensor<2048xf32>
        %expanded_10 = tensor.expand_shape %59 [[0, 1, 2]] output_shape [8, 4, 64] : tensor<2048xf32> into tensor<8x4x64xf32>
        %60 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 3, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %61 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%54 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %364 = linalg.index 0 : index
          %365 = arith.remsi %364, %c2 : index
          %366 = arith.divsi %364, %c2 : index
          %367 = arith.remsi %366, %c32 : index
          %368 = arith.divsi %366, %c32 : index
          %369 = arith.remsi %368, %c32 : index
          %370 = arith.subi %c1, %365 : index
          %extracted = tensor.extract %60[%c0, %369, %c0, %367, %370, %c0] : tensor<1x32x1x32x2x1xf32>
          %371 = arith.negf %extracted : f32
          %372 = arith.cmpi eq, %370, %c1 : index
          %373 = arith.select %372, %371, %extracted : f32
          linalg.yield %373 : f32
        } -> tensor<2048xf32>
        %expanded_11 = tensor.expand_shape %61 [[0, 1, 2]] output_shape [8, 4, 64] : tensor<2048xf32> into tensor<8x4x64xf32>
        %62 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 4, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %63 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%54 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %364 = linalg.index 0 : index
          %365 = arith.remsi %364, %c2 : index
          %366 = arith.divsi %364, %c2 : index
          %367 = arith.remsi %366, %c32 : index
          %368 = arith.divsi %366, %c32 : index
          %369 = arith.remsi %368, %c32 : index
          %370 = arith.subi %c1, %365 : index
          %extracted = tensor.extract %62[%c0, %369, %c0, %367, %370, %c0] : tensor<1x32x1x32x2x1xf32>
          %371 = arith.negf %extracted : f32
          %372 = arith.cmpi eq, %370, %c1 : index
          %373 = arith.select %372, %371, %extracted : f32
          linalg.yield %373 : f32
        } -> tensor<2048xf32>
        %expanded_12 = tensor.expand_shape %63 [[0, 1, 2]] output_shape [8, 4, 64] : tensor<2048xf32> into tensor<8x4x64xf32>
        %64 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 5, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %65 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%54 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %364 = linalg.index 0 : index
          %365 = arith.remsi %364, %c2 : index
          %366 = arith.divsi %364, %c2 : index
          %367 = arith.remsi %366, %c32 : index
          %368 = arith.divsi %366, %c32 : index
          %369 = arith.remsi %368, %c32 : index
          %370 = arith.subi %c1, %365 : index
          %extracted = tensor.extract %64[%c0, %369, %c0, %367, %370, %c0] : tensor<1x32x1x32x2x1xf32>
          %371 = arith.negf %extracted : f32
          %372 = arith.cmpi eq, %370, %c1 : index
          %373 = arith.select %372, %371, %extracted : f32
          linalg.yield %373 : f32
        } -> tensor<2048xf32>
        %expanded_13 = tensor.expand_shape %65 [[0, 1, 2]] output_shape [8, 4, 64] : tensor<2048xf32> into tensor<8x4x64xf32>
        %66 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 6, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %67 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%54 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %364 = linalg.index 0 : index
          %365 = arith.remsi %364, %c2 : index
          %366 = arith.divsi %364, %c2 : index
          %367 = arith.remsi %366, %c32 : index
          %368 = arith.divsi %366, %c32 : index
          %369 = arith.remsi %368, %c32 : index
          %370 = arith.subi %c1, %365 : index
          %extracted = tensor.extract %66[%c0, %369, %c0, %367, %370, %c0] : tensor<1x32x1x32x2x1xf32>
          %371 = arith.negf %extracted : f32
          %372 = arith.cmpi eq, %370, %c1 : index
          %373 = arith.select %372, %371, %extracted : f32
          linalg.yield %373 : f32
        } -> tensor<2048xf32>
        %expanded_14 = tensor.expand_shape %67 [[0, 1, 2]] output_shape [8, 4, 64] : tensor<2048xf32> into tensor<8x4x64xf32>
        %68 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 7, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %69 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%54 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %364 = linalg.index 0 : index
          %365 = arith.remsi %364, %c2 : index
          %366 = arith.divsi %364, %c2 : index
          %367 = arith.remsi %366, %c32 : index
          %368 = arith.divsi %366, %c32 : index
          %369 = arith.remsi %368, %c32 : index
          %370 = arith.subi %c1, %365 : index
          %extracted = tensor.extract %68[%c0, %369, %c0, %367, %370, %c0] : tensor<1x32x1x32x2x1xf32>
          %371 = arith.negf %extracted : f32
          %372 = arith.cmpi eq, %370, %c1 : index
          %373 = arith.select %372, %371, %extracted : f32
          linalg.yield %373 : f32
        } -> tensor<2048xf32>
        %expanded_15 = tensor.expand_shape %69 [[0, 1, 2]] output_shape [8, 4, 64] : tensor<2048xf32> into tensor<8x4x64xf32>
        %70 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 8, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %71 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%54 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %364 = linalg.index 0 : index
          %365 = arith.remsi %364, %c2 : index
          %366 = arith.divsi %364, %c2 : index
          %367 = arith.remsi %366, %c32 : index
          %368 = arith.divsi %366, %c32 : index
          %369 = arith.remsi %368, %c32 : index
          %370 = arith.subi %c1, %365 : index
          %extracted = tensor.extract %70[%c0, %369, %c0, %367, %370, %c0] : tensor<1x32x1x32x2x1xf32>
          %371 = arith.negf %extracted : f32
          %372 = arith.cmpi eq, %370, %c1 : index
          %373 = arith.select %372, %371, %extracted : f32
          linalg.yield %373 : f32
        } -> tensor<2048xf32>
        %expanded_16 = tensor.expand_shape %71 [[0, 1, 2]] output_shape [8, 4, 64] : tensor<2048xf32> into tensor<8x4x64xf32>
        %72 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 9, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %73 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%54 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %364 = linalg.index 0 : index
          %365 = arith.remsi %364, %c2 : index
          %366 = arith.divsi %364, %c2 : index
          %367 = arith.remsi %366, %c32 : index
          %368 = arith.divsi %366, %c32 : index
          %369 = arith.remsi %368, %c32 : index
          %370 = arith.subi %c1, %365 : index
          %extracted = tensor.extract %72[%c0, %369, %c0, %367, %370, %c0] : tensor<1x32x1x32x2x1xf32>
          %371 = arith.negf %extracted : f32
          %372 = arith.cmpi eq, %370, %c1 : index
          %373 = arith.select %372, %371, %extracted : f32
          linalg.yield %373 : f32
        } -> tensor<2048xf32>
        %expanded_17 = tensor.expand_shape %73 [[0, 1, 2]] output_shape [8, 4, 64] : tensor<2048xf32> into tensor<8x4x64xf32>
        %74 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 10, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %75 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%54 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %364 = linalg.index 0 : index
          %365 = arith.remsi %364, %c2 : index
          %366 = arith.divsi %364, %c2 : index
          %367 = arith.remsi %366, %c32 : index
          %368 = arith.divsi %366, %c32 : index
          %369 = arith.remsi %368, %c32 : index
          %370 = arith.subi %c1, %365 : index
          %extracted = tensor.extract %74[%c0, %369, %c0, %367, %370, %c0] : tensor<1x32x1x32x2x1xf32>
          %371 = arith.negf %extracted : f32
          %372 = arith.cmpi eq, %370, %c1 : index
          %373 = arith.select %372, %371, %extracted : f32
          linalg.yield %373 : f32
        } -> tensor<2048xf32>
        %expanded_18 = tensor.expand_shape %75 [[0, 1, 2]] output_shape [8, 4, 64] : tensor<2048xf32> into tensor<8x4x64xf32>
        %76 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 11, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %77 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%54 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %364 = linalg.index 0 : index
          %365 = arith.remsi %364, %c2 : index
          %366 = arith.divsi %364, %c2 : index
          %367 = arith.remsi %366, %c32 : index
          %368 = arith.divsi %366, %c32 : index
          %369 = arith.remsi %368, %c32 : index
          %370 = arith.subi %c1, %365 : index
          %extracted = tensor.extract %76[%c0, %369, %c0, %367, %370, %c0] : tensor<1x32x1x32x2x1xf32>
          %371 = arith.negf %extracted : f32
          %372 = arith.cmpi eq, %370, %c1 : index
          %373 = arith.select %372, %371, %extracted : f32
          linalg.yield %373 : f32
        } -> tensor<2048xf32>
        %expanded_19 = tensor.expand_shape %77 [[0, 1, 2]] output_shape [8, 4, 64] : tensor<2048xf32> into tensor<8x4x64xf32>
        %78 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 12, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %79 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%54 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %364 = linalg.index 0 : index
          %365 = arith.remsi %364, %c2 : index
          %366 = arith.divsi %364, %c2 : index
          %367 = arith.remsi %366, %c32 : index
          %368 = arith.divsi %366, %c32 : index
          %369 = arith.remsi %368, %c32 : index
          %370 = arith.subi %c1, %365 : index
          %extracted = tensor.extract %78[%c0, %369, %c0, %367, %370, %c0] : tensor<1x32x1x32x2x1xf32>
          %371 = arith.negf %extracted : f32
          %372 = arith.cmpi eq, %370, %c1 : index
          %373 = arith.select %372, %371, %extracted : f32
          linalg.yield %373 : f32
        } -> tensor<2048xf32>
        %expanded_20 = tensor.expand_shape %79 [[0, 1, 2]] output_shape [8, 4, 64] : tensor<2048xf32> into tensor<8x4x64xf32>
        %80 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 13, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %81 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%54 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %364 = linalg.index 0 : index
          %365 = arith.remsi %364, %c2 : index
          %366 = arith.divsi %364, %c2 : index
          %367 = arith.remsi %366, %c32 : index
          %368 = arith.divsi %366, %c32 : index
          %369 = arith.remsi %368, %c32 : index
          %370 = arith.subi %c1, %365 : index
          %extracted = tensor.extract %80[%c0, %369, %c0, %367, %370, %c0] : tensor<1x32x1x32x2x1xf32>
          %371 = arith.negf %extracted : f32
          %372 = arith.cmpi eq, %370, %c1 : index
          %373 = arith.select %372, %371, %extracted : f32
          linalg.yield %373 : f32
        } -> tensor<2048xf32>
        %expanded_21 = tensor.expand_shape %81 [[0, 1, 2]] output_shape [8, 4, 64] : tensor<2048xf32> into tensor<8x4x64xf32>
        %82 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 14, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %83 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%54 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %364 = linalg.index 0 : index
          %365 = arith.remsi %364, %c2 : index
          %366 = arith.divsi %364, %c2 : index
          %367 = arith.remsi %366, %c32 : index
          %368 = arith.divsi %366, %c32 : index
          %369 = arith.remsi %368, %c32 : index
          %370 = arith.subi %c1, %365 : index
          %extracted = tensor.extract %82[%c0, %369, %c0, %367, %370, %c0] : tensor<1x32x1x32x2x1xf32>
          %371 = arith.negf %extracted : f32
          %372 = arith.cmpi eq, %370, %c1 : index
          %373 = arith.select %372, %371, %extracted : f32
          linalg.yield %373 : f32
        } -> tensor<2048xf32>
        %expanded_22 = tensor.expand_shape %83 [[0, 1, 2]] output_shape [8, 4, 64] : tensor<2048xf32> into tensor<8x4x64xf32>
        %84 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0, 15, 0, 0, 0, 0, 0, 0], sizes = [1, 1, 1, 32, 1, 32, 2, 1], strides = [1, 1, 1, 1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x1x32x1x32x2x1xf32>> -> tensor<1x32x1x32x2x1xf32>
        %85 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%54 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %364 = linalg.index 0 : index
          %365 = arith.remsi %364, %c2 : index
          %366 = arith.divsi %364, %c2 : index
          %367 = arith.remsi %366, %c32 : index
          %368 = arith.divsi %366, %c32 : index
          %369 = arith.remsi %368, %c32 : index
          %370 = arith.subi %c1, %365 : index
          %extracted = tensor.extract %84[%c0, %369, %c0, %367, %370, %c0] : tensor<1x32x1x32x2x1xf32>
          %371 = arith.negf %extracted : f32
          %372 = arith.cmpi eq, %370, %c1 : index
          %373 = arith.select %372, %371, %extracted : f32
          linalg.yield %373 : f32
        } -> tensor<2048xf32>
        %expanded_23 = tensor.expand_shape %85 [[0, 1, 2]] output_shape [8, 4, 64] : tensor<2048xf32> into tensor<8x4x64xf32>
        %86 = tensor.empty() : tensor<64xf32>
        %87 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [0], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %88 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%87 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %47[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %89 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%87 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %48[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %90 = tensor.empty() : tensor<8x4x64xi32>
        %91 = tensor.empty() : tensor<8x4xf32>
        %92 = linalg.fill ins(%cst_5 : f32) outs(%91 : tensor<8x4xf32>) -> tensor<8x4xf32>
        %93 = tensor.empty() : tensor<8x4x64xf32>
        %94 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 0, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %95 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%94, %88, %expanded, %89, %49 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%93 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_71: f32, %in_72: f32, %in_73: f32, %in_74: f32, %out: f32):
          %364 = arith.mulf %in_72, %in_73 : f32
          %365 = arith.mulf %in, %in_71 : f32
          %366 = arith.addf %365, %364 : f32
          %367 = arith.mulf %366, %in_74 : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x64xf32>
        %96 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%95 : tensor<8x4x64xf32>) outs(%92 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = math.absf %in : f32
          %365 = arith.maximumf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<8x4xf32>
        %97 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%96 : tensor<8x4xf32>) outs(%91 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = arith.mulf %in, %cst_0 : f32
          linalg.yield %364 : f32
        } -> tensor<8x4xf32>
        %98 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%95, %97 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%90 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_71: f32, %out: i32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %in, %364 : f32
          %366 = arith.cmpf une, %365, %365 : f32
          %367 = arith.select %366, %cst_2, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_3 : f32
          %369 = arith.select %368, %cst_4, %367 : f32
          %370 = arith.cmpf oeq, %369, %cst_5 : f32
          %371 = arith.select %370, %cst_6, %369 : f32
          %372 = math.roundeven %371 : f32
          %373 = arith.cmpf ult, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.cmpf ugt, %374, %cst_8 : f32
          %376 = arith.select %375, %cst_8, %374 : f32
          %377 = arith.fptosi %376 : f32 to i8
          %378 = arith.extsi %377 : i8 to i32
          linalg.yield %378 : i32
        } -> tensor<8x4x64xi32>
        %99 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [1], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %100 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%99 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %47[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %101 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%99 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %48[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %102 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 1, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %103 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%102, %100, %expanded_9, %101, %49 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%93 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_71: f32, %in_72: f32, %in_73: f32, %in_74: f32, %out: f32):
          %364 = arith.mulf %in_72, %in_73 : f32
          %365 = arith.mulf %in, %in_71 : f32
          %366 = arith.addf %365, %364 : f32
          %367 = arith.mulf %366, %in_74 : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x64xf32>
        %104 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%103 : tensor<8x4x64xf32>) outs(%92 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = math.absf %in : f32
          %365 = arith.maximumf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<8x4xf32>
        %105 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%104 : tensor<8x4xf32>) outs(%91 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = arith.mulf %in, %cst_0 : f32
          linalg.yield %364 : f32
        } -> tensor<8x4xf32>
        %106 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%103, %105 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%90 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_71: f32, %out: i32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %in, %364 : f32
          %366 = arith.cmpf une, %365, %365 : f32
          %367 = arith.select %366, %cst_2, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_3 : f32
          %369 = arith.select %368, %cst_4, %367 : f32
          %370 = arith.cmpf oeq, %369, %cst_5 : f32
          %371 = arith.select %370, %cst_6, %369 : f32
          %372 = math.roundeven %371 : f32
          %373 = arith.cmpf ult, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.cmpf ugt, %374, %cst_8 : f32
          %376 = arith.select %375, %cst_8, %374 : f32
          %377 = arith.fptosi %376 : f32 to i8
          %378 = arith.extsi %377 : i8 to i32
          linalg.yield %378 : i32
        } -> tensor<8x4x64xi32>
        %107 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [2], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %108 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%107 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %47[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %109 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%107 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %48[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %110 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 2, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %111 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%110, %108, %expanded_10, %109, %49 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%93 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_71: f32, %in_72: f32, %in_73: f32, %in_74: f32, %out: f32):
          %364 = arith.mulf %in_72, %in_73 : f32
          %365 = arith.mulf %in, %in_71 : f32
          %366 = arith.addf %365, %364 : f32
          %367 = arith.mulf %366, %in_74 : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x64xf32>
        %112 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%111 : tensor<8x4x64xf32>) outs(%92 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = math.absf %in : f32
          %365 = arith.maximumf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<8x4xf32>
        %113 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%112 : tensor<8x4xf32>) outs(%91 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = arith.mulf %in, %cst_0 : f32
          linalg.yield %364 : f32
        } -> tensor<8x4xf32>
        %114 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%111, %113 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%90 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_71: f32, %out: i32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %in, %364 : f32
          %366 = arith.cmpf une, %365, %365 : f32
          %367 = arith.select %366, %cst_2, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_3 : f32
          %369 = arith.select %368, %cst_4, %367 : f32
          %370 = arith.cmpf oeq, %369, %cst_5 : f32
          %371 = arith.select %370, %cst_6, %369 : f32
          %372 = math.roundeven %371 : f32
          %373 = arith.cmpf ult, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.cmpf ugt, %374, %cst_8 : f32
          %376 = arith.select %375, %cst_8, %374 : f32
          %377 = arith.fptosi %376 : f32 to i8
          %378 = arith.extsi %377 : i8 to i32
          linalg.yield %378 : i32
        } -> tensor<8x4x64xi32>
        %115 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [3], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %116 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%115 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %47[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %117 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%115 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %48[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %118 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 3, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %119 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%118, %116, %expanded_11, %117, %49 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%93 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_71: f32, %in_72: f32, %in_73: f32, %in_74: f32, %out: f32):
          %364 = arith.mulf %in_72, %in_73 : f32
          %365 = arith.mulf %in, %in_71 : f32
          %366 = arith.addf %365, %364 : f32
          %367 = arith.mulf %366, %in_74 : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x64xf32>
        %120 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%119 : tensor<8x4x64xf32>) outs(%92 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = math.absf %in : f32
          %365 = arith.maximumf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<8x4xf32>
        %121 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%120 : tensor<8x4xf32>) outs(%91 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = arith.mulf %in, %cst_0 : f32
          linalg.yield %364 : f32
        } -> tensor<8x4xf32>
        %122 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%119, %121 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%90 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_71: f32, %out: i32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %in, %364 : f32
          %366 = arith.cmpf une, %365, %365 : f32
          %367 = arith.select %366, %cst_2, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_3 : f32
          %369 = arith.select %368, %cst_4, %367 : f32
          %370 = arith.cmpf oeq, %369, %cst_5 : f32
          %371 = arith.select %370, %cst_6, %369 : f32
          %372 = math.roundeven %371 : f32
          %373 = arith.cmpf ult, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.cmpf ugt, %374, %cst_8 : f32
          %376 = arith.select %375, %cst_8, %374 : f32
          %377 = arith.fptosi %376 : f32 to i8
          %378 = arith.extsi %377 : i8 to i32
          linalg.yield %378 : i32
        } -> tensor<8x4x64xi32>
        %123 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [4], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %124 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%123 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %47[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %125 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%123 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %48[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %126 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 4, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %127 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%126, %124, %expanded_12, %125, %49 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%93 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_71: f32, %in_72: f32, %in_73: f32, %in_74: f32, %out: f32):
          %364 = arith.mulf %in_72, %in_73 : f32
          %365 = arith.mulf %in, %in_71 : f32
          %366 = arith.addf %365, %364 : f32
          %367 = arith.mulf %366, %in_74 : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x64xf32>
        %128 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%127 : tensor<8x4x64xf32>) outs(%92 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = math.absf %in : f32
          %365 = arith.maximumf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<8x4xf32>
        %129 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%128 : tensor<8x4xf32>) outs(%91 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = arith.mulf %in, %cst_0 : f32
          linalg.yield %364 : f32
        } -> tensor<8x4xf32>
        %130 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%127, %129 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%90 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_71: f32, %out: i32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %in, %364 : f32
          %366 = arith.cmpf une, %365, %365 : f32
          %367 = arith.select %366, %cst_2, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_3 : f32
          %369 = arith.select %368, %cst_4, %367 : f32
          %370 = arith.cmpf oeq, %369, %cst_5 : f32
          %371 = arith.select %370, %cst_6, %369 : f32
          %372 = math.roundeven %371 : f32
          %373 = arith.cmpf ult, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.cmpf ugt, %374, %cst_8 : f32
          %376 = arith.select %375, %cst_8, %374 : f32
          %377 = arith.fptosi %376 : f32 to i8
          %378 = arith.extsi %377 : i8 to i32
          linalg.yield %378 : i32
        } -> tensor<8x4x64xi32>
        %131 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [5], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %132 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%131 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %47[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %133 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%131 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %48[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %134 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 5, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %135 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%134, %132, %expanded_13, %133, %49 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%93 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_71: f32, %in_72: f32, %in_73: f32, %in_74: f32, %out: f32):
          %364 = arith.mulf %in_72, %in_73 : f32
          %365 = arith.mulf %in, %in_71 : f32
          %366 = arith.addf %365, %364 : f32
          %367 = arith.mulf %366, %in_74 : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x64xf32>
        %136 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%135 : tensor<8x4x64xf32>) outs(%92 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = math.absf %in : f32
          %365 = arith.maximumf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<8x4xf32>
        %137 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%136 : tensor<8x4xf32>) outs(%91 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = arith.mulf %in, %cst_0 : f32
          linalg.yield %364 : f32
        } -> tensor<8x4xf32>
        %138 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%135, %137 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%90 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_71: f32, %out: i32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %in, %364 : f32
          %366 = arith.cmpf une, %365, %365 : f32
          %367 = arith.select %366, %cst_2, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_3 : f32
          %369 = arith.select %368, %cst_4, %367 : f32
          %370 = arith.cmpf oeq, %369, %cst_5 : f32
          %371 = arith.select %370, %cst_6, %369 : f32
          %372 = math.roundeven %371 : f32
          %373 = arith.cmpf ult, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.cmpf ugt, %374, %cst_8 : f32
          %376 = arith.select %375, %cst_8, %374 : f32
          %377 = arith.fptosi %376 : f32 to i8
          %378 = arith.extsi %377 : i8 to i32
          linalg.yield %378 : i32
        } -> tensor<8x4x64xi32>
        %139 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [6], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %140 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%139 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %47[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %141 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%139 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %48[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %142 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 6, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %143 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%142, %140, %expanded_14, %141, %49 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%93 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_71: f32, %in_72: f32, %in_73: f32, %in_74: f32, %out: f32):
          %364 = arith.mulf %in_72, %in_73 : f32
          %365 = arith.mulf %in, %in_71 : f32
          %366 = arith.addf %365, %364 : f32
          %367 = arith.mulf %366, %in_74 : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x64xf32>
        %144 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%143 : tensor<8x4x64xf32>) outs(%92 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = math.absf %in : f32
          %365 = arith.maximumf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<8x4xf32>
        %145 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%144 : tensor<8x4xf32>) outs(%91 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = arith.mulf %in, %cst_0 : f32
          linalg.yield %364 : f32
        } -> tensor<8x4xf32>
        %146 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%143, %145 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%90 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_71: f32, %out: i32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %in, %364 : f32
          %366 = arith.cmpf une, %365, %365 : f32
          %367 = arith.select %366, %cst_2, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_3 : f32
          %369 = arith.select %368, %cst_4, %367 : f32
          %370 = arith.cmpf oeq, %369, %cst_5 : f32
          %371 = arith.select %370, %cst_6, %369 : f32
          %372 = math.roundeven %371 : f32
          %373 = arith.cmpf ult, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.cmpf ugt, %374, %cst_8 : f32
          %376 = arith.select %375, %cst_8, %374 : f32
          %377 = arith.fptosi %376 : f32 to i8
          %378 = arith.extsi %377 : i8 to i32
          linalg.yield %378 : i32
        } -> tensor<8x4x64xi32>
        %147 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [7], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %148 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%147 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %47[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %149 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%147 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %48[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %150 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 7, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %151 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%150, %148, %expanded_15, %149, %49 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%93 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_71: f32, %in_72: f32, %in_73: f32, %in_74: f32, %out: f32):
          %364 = arith.mulf %in_72, %in_73 : f32
          %365 = arith.mulf %in, %in_71 : f32
          %366 = arith.addf %365, %364 : f32
          %367 = arith.mulf %366, %in_74 : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x64xf32>
        %152 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%151 : tensor<8x4x64xf32>) outs(%92 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = math.absf %in : f32
          %365 = arith.maximumf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<8x4xf32>
        %153 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%152 : tensor<8x4xf32>) outs(%91 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = arith.mulf %in, %cst_0 : f32
          linalg.yield %364 : f32
        } -> tensor<8x4xf32>
        %154 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%151, %153 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%90 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_71: f32, %out: i32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %in, %364 : f32
          %366 = arith.cmpf une, %365, %365 : f32
          %367 = arith.select %366, %cst_2, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_3 : f32
          %369 = arith.select %368, %cst_4, %367 : f32
          %370 = arith.cmpf oeq, %369, %cst_5 : f32
          %371 = arith.select %370, %cst_6, %369 : f32
          %372 = math.roundeven %371 : f32
          %373 = arith.cmpf ult, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.cmpf ugt, %374, %cst_8 : f32
          %376 = arith.select %375, %cst_8, %374 : f32
          %377 = arith.fptosi %376 : f32 to i8
          %378 = arith.extsi %377 : i8 to i32
          linalg.yield %378 : i32
        } -> tensor<8x4x64xi32>
        %155 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [8], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %156 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%155 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %47[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %157 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%155 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %48[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %158 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 8, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %159 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%158, %156, %expanded_16, %157, %49 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%93 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_71: f32, %in_72: f32, %in_73: f32, %in_74: f32, %out: f32):
          %364 = arith.mulf %in_72, %in_73 : f32
          %365 = arith.mulf %in, %in_71 : f32
          %366 = arith.addf %365, %364 : f32
          %367 = arith.mulf %366, %in_74 : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x64xf32>
        %160 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%159 : tensor<8x4x64xf32>) outs(%92 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = math.absf %in : f32
          %365 = arith.maximumf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<8x4xf32>
        %161 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%160 : tensor<8x4xf32>) outs(%91 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = arith.mulf %in, %cst_0 : f32
          linalg.yield %364 : f32
        } -> tensor<8x4xf32>
        %162 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%159, %161 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%90 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_71: f32, %out: i32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %in, %364 : f32
          %366 = arith.cmpf une, %365, %365 : f32
          %367 = arith.select %366, %cst_2, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_3 : f32
          %369 = arith.select %368, %cst_4, %367 : f32
          %370 = arith.cmpf oeq, %369, %cst_5 : f32
          %371 = arith.select %370, %cst_6, %369 : f32
          %372 = math.roundeven %371 : f32
          %373 = arith.cmpf ult, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.cmpf ugt, %374, %cst_8 : f32
          %376 = arith.select %375, %cst_8, %374 : f32
          %377 = arith.fptosi %376 : f32 to i8
          %378 = arith.extsi %377 : i8 to i32
          linalg.yield %378 : i32
        } -> tensor<8x4x64xi32>
        %163 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [9], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %164 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%163 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %47[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %165 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%163 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %48[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %166 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 9, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %167 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%166, %164, %expanded_17, %165, %49 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%93 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_71: f32, %in_72: f32, %in_73: f32, %in_74: f32, %out: f32):
          %364 = arith.mulf %in_72, %in_73 : f32
          %365 = arith.mulf %in, %in_71 : f32
          %366 = arith.addf %365, %364 : f32
          %367 = arith.mulf %366, %in_74 : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x64xf32>
        %168 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%167 : tensor<8x4x64xf32>) outs(%92 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = math.absf %in : f32
          %365 = arith.maximumf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<8x4xf32>
        %169 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%168 : tensor<8x4xf32>) outs(%91 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = arith.mulf %in, %cst_0 : f32
          linalg.yield %364 : f32
        } -> tensor<8x4xf32>
        %170 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%167, %169 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%90 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_71: f32, %out: i32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %in, %364 : f32
          %366 = arith.cmpf une, %365, %365 : f32
          %367 = arith.select %366, %cst_2, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_3 : f32
          %369 = arith.select %368, %cst_4, %367 : f32
          %370 = arith.cmpf oeq, %369, %cst_5 : f32
          %371 = arith.select %370, %cst_6, %369 : f32
          %372 = math.roundeven %371 : f32
          %373 = arith.cmpf ult, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.cmpf ugt, %374, %cst_8 : f32
          %376 = arith.select %375, %cst_8, %374 : f32
          %377 = arith.fptosi %376 : f32 to i8
          %378 = arith.extsi %377 : i8 to i32
          linalg.yield %378 : i32
        } -> tensor<8x4x64xi32>
        %171 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [10], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %172 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%171 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %47[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %173 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%171 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %48[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %174 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 10, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %175 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%174, %172, %expanded_18, %173, %49 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%93 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_71: f32, %in_72: f32, %in_73: f32, %in_74: f32, %out: f32):
          %364 = arith.mulf %in_72, %in_73 : f32
          %365 = arith.mulf %in, %in_71 : f32
          %366 = arith.addf %365, %364 : f32
          %367 = arith.mulf %366, %in_74 : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x64xf32>
        %176 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%175 : tensor<8x4x64xf32>) outs(%92 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = math.absf %in : f32
          %365 = arith.maximumf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<8x4xf32>
        %177 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%176 : tensor<8x4xf32>) outs(%91 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = arith.mulf %in, %cst_0 : f32
          linalg.yield %364 : f32
        } -> tensor<8x4xf32>
        %178 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%175, %177 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%90 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_71: f32, %out: i32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %in, %364 : f32
          %366 = arith.cmpf une, %365, %365 : f32
          %367 = arith.select %366, %cst_2, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_3 : f32
          %369 = arith.select %368, %cst_4, %367 : f32
          %370 = arith.cmpf oeq, %369, %cst_5 : f32
          %371 = arith.select %370, %cst_6, %369 : f32
          %372 = math.roundeven %371 : f32
          %373 = arith.cmpf ult, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.cmpf ugt, %374, %cst_8 : f32
          %376 = arith.select %375, %cst_8, %374 : f32
          %377 = arith.fptosi %376 : f32 to i8
          %378 = arith.extsi %377 : i8 to i32
          linalg.yield %378 : i32
        } -> tensor<8x4x64xi32>
        %179 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [11], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %180 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%179 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %47[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %181 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%179 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %48[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %182 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 11, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %183 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%182, %180, %expanded_19, %181, %49 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%93 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_71: f32, %in_72: f32, %in_73: f32, %in_74: f32, %out: f32):
          %364 = arith.mulf %in_72, %in_73 : f32
          %365 = arith.mulf %in, %in_71 : f32
          %366 = arith.addf %365, %364 : f32
          %367 = arith.mulf %366, %in_74 : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x64xf32>
        %184 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%183 : tensor<8x4x64xf32>) outs(%92 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = math.absf %in : f32
          %365 = arith.maximumf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<8x4xf32>
        %185 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%184 : tensor<8x4xf32>) outs(%91 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = arith.mulf %in, %cst_0 : f32
          linalg.yield %364 : f32
        } -> tensor<8x4xf32>
        %186 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%183, %185 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%90 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_71: f32, %out: i32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %in, %364 : f32
          %366 = arith.cmpf une, %365, %365 : f32
          %367 = arith.select %366, %cst_2, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_3 : f32
          %369 = arith.select %368, %cst_4, %367 : f32
          %370 = arith.cmpf oeq, %369, %cst_5 : f32
          %371 = arith.select %370, %cst_6, %369 : f32
          %372 = math.roundeven %371 : f32
          %373 = arith.cmpf ult, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.cmpf ugt, %374, %cst_8 : f32
          %376 = arith.select %375, %cst_8, %374 : f32
          %377 = arith.fptosi %376 : f32 to i8
          %378 = arith.extsi %377 : i8 to i32
          linalg.yield %378 : i32
        } -> tensor<8x4x64xi32>
        %187 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [12], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %188 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%187 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %47[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %189 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%187 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %48[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %190 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 12, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %191 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%190, %188, %expanded_20, %189, %49 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%93 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_71: f32, %in_72: f32, %in_73: f32, %in_74: f32, %out: f32):
          %364 = arith.mulf %in_72, %in_73 : f32
          %365 = arith.mulf %in, %in_71 : f32
          %366 = arith.addf %365, %364 : f32
          %367 = arith.mulf %366, %in_74 : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x64xf32>
        %192 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%191 : tensor<8x4x64xf32>) outs(%92 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = math.absf %in : f32
          %365 = arith.maximumf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<8x4xf32>
        %193 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%192 : tensor<8x4xf32>) outs(%91 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = arith.mulf %in, %cst_0 : f32
          linalg.yield %364 : f32
        } -> tensor<8x4xf32>
        %194 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%191, %193 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%90 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_71: f32, %out: i32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %in, %364 : f32
          %366 = arith.cmpf une, %365, %365 : f32
          %367 = arith.select %366, %cst_2, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_3 : f32
          %369 = arith.select %368, %cst_4, %367 : f32
          %370 = arith.cmpf oeq, %369, %cst_5 : f32
          %371 = arith.select %370, %cst_6, %369 : f32
          %372 = math.roundeven %371 : f32
          %373 = arith.cmpf ult, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.cmpf ugt, %374, %cst_8 : f32
          %376 = arith.select %375, %cst_8, %374 : f32
          %377 = arith.fptosi %376 : f32 to i8
          %378 = arith.extsi %377 : i8 to i32
          linalg.yield %378 : i32
        } -> tensor<8x4x64xi32>
        %195 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [13], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %196 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%195 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %47[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %197 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%195 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %48[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %198 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 13, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %199 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%198, %196, %expanded_21, %197, %49 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%93 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_71: f32, %in_72: f32, %in_73: f32, %in_74: f32, %out: f32):
          %364 = arith.mulf %in_72, %in_73 : f32
          %365 = arith.mulf %in, %in_71 : f32
          %366 = arith.addf %365, %364 : f32
          %367 = arith.mulf %366, %in_74 : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x64xf32>
        %200 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%199 : tensor<8x4x64xf32>) outs(%92 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = math.absf %in : f32
          %365 = arith.maximumf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<8x4xf32>
        %201 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%200 : tensor<8x4xf32>) outs(%91 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = arith.mulf %in, %cst_0 : f32
          linalg.yield %364 : f32
        } -> tensor<8x4xf32>
        %202 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%199, %201 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%90 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_71: f32, %out: i32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %in, %364 : f32
          %366 = arith.cmpf une, %365, %365 : f32
          %367 = arith.select %366, %cst_2, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_3 : f32
          %369 = arith.select %368, %cst_4, %367 : f32
          %370 = arith.cmpf oeq, %369, %cst_5 : f32
          %371 = arith.select %370, %cst_6, %369 : f32
          %372 = math.roundeven %371 : f32
          %373 = arith.cmpf ult, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.cmpf ugt, %374, %cst_8 : f32
          %376 = arith.select %375, %cst_8, %374 : f32
          %377 = arith.fptosi %376 : f32 to i8
          %378 = arith.extsi %377 : i8 to i32
          linalg.yield %378 : i32
        } -> tensor<8x4x64xi32>
        %203 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [14], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %204 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%203 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %47[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %205 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%203 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %48[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %206 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 14, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %207 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%206, %204, %expanded_22, %205, %49 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%93 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_71: f32, %in_72: f32, %in_73: f32, %in_74: f32, %out: f32):
          %364 = arith.mulf %in_72, %in_73 : f32
          %365 = arith.mulf %in, %in_71 : f32
          %366 = arith.addf %365, %364 : f32
          %367 = arith.mulf %366, %in_74 : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x64xf32>
        %208 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%207 : tensor<8x4x64xf32>) outs(%92 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = math.absf %in : f32
          %365 = arith.maximumf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<8x4xf32>
        %209 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%208 : tensor<8x4xf32>) outs(%91 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = arith.mulf %in, %cst_0 : f32
          linalg.yield %364 : f32
        } -> tensor<8x4xf32>
        %210 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%207, %209 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%90 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_71: f32, %out: i32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %in, %364 : f32
          %366 = arith.cmpf une, %365, %365 : f32
          %367 = arith.select %366, %cst_2, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_3 : f32
          %369 = arith.select %368, %cst_4, %367 : f32
          %370 = arith.cmpf oeq, %369, %cst_5 : f32
          %371 = arith.select %370, %cst_6, %369 : f32
          %372 = math.roundeven %371 : f32
          %373 = arith.cmpf ult, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.cmpf ugt, %374, %cst_8 : f32
          %376 = arith.select %375, %cst_8, %374 : f32
          %377 = arith.fptosi %376 : f32 to i8
          %378 = arith.extsi %377 : i8 to i32
          linalg.yield %378 : i32
        } -> tensor<8x4x64xi32>
        %211 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [15], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %212 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%211 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %47[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %213 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%211 : tensor<i64>) outs(%86 : tensor<64xf32>) {
        ^bb0(%in: i64, %out: f32):
          %364 = arith.index_cast %in : i64 to index
          %365 = linalg.index 0 : index
          %extracted = tensor.extract %48[%364, %365] : tensor<2048x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<64xf32>
        %214 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 15, 0, 0, 0], sizes = [1, 1, 8, 4, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x8x4x64xf32>> -> tensor<8x4x64xf32>
        %215 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%214, %212, %expanded_23, %213, %49 : tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>, tensor<64xf32>, tensor<8x4x64xf32>) outs(%93 : tensor<8x4x64xf32>) {
        ^bb0(%in: f32, %in_71: f32, %in_72: f32, %in_73: f32, %in_74: f32, %out: f32):
          %364 = arith.mulf %in_72, %in_73 : f32
          %365 = arith.mulf %in, %in_71 : f32
          %366 = arith.addf %365, %364 : f32
          %367 = arith.mulf %366, %in_74 : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x64xf32>
        %216 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%215 : tensor<8x4x64xf32>) outs(%92 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = math.absf %in : f32
          %365 = arith.maximumf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<8x4xf32>
        %217 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%216 : tensor<8x4xf32>) outs(%91 : tensor<8x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %364 = arith.mulf %in, %cst_0 : f32
          linalg.yield %364 : f32
        } -> tensor<8x4xf32>
        %218 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%215, %217 : tensor<8x4x64xf32>, tensor<8x4xf32>) outs(%90 : tensor<8x4x64xi32>) {
        ^bb0(%in: f32, %in_71: f32, %out: i32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %in, %364 : f32
          %366 = arith.cmpf une, %365, %365 : f32
          %367 = arith.select %366, %cst_2, %365 : f32
          %368 = arith.cmpf oeq, %367, %cst_3 : f32
          %369 = arith.select %368, %cst_4, %367 : f32
          %370 = arith.cmpf oeq, %369, %cst_5 : f32
          %371 = arith.select %370, %cst_6, %369 : f32
          %372 = math.roundeven %371 : f32
          %373 = arith.cmpf ult, %372, %cst_7 : f32
          %374 = arith.select %373, %cst_7, %372 : f32
          %375 = arith.cmpf ugt, %374, %cst_8 : f32
          %376 = arith.select %375, %cst_8, %374 : f32
          %377 = arith.fptosi %376 : f32 to i8
          %378 = arith.extsi %377 : i8 to i32
          linalg.yield %378 : i32
        } -> tensor<8x4x64xi32>
        %219 = tensor.empty(%50) : tensor<8x4x?xf32>
        %220 = tensor.empty(%50) : tensor<8x4x?xi64>
        %221 = tensor.empty(%50) : tensor<8x64x?xi32>
        %222 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [%34#8, 0, 0], sizes = [%50, 8, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32768x8x64xi8>> -> tensor<?x8x64xi8>
        %223 = linalg.fill ins(%c0_i64 : i64) outs(%220 : tensor<8x4x?xi64>) -> tensor<8x4x?xi64>
        %224 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%222 : tensor<?x8x64xi8>) outs(%221 : tensor<8x64x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %364 = arith.extsi %in : i8 to i32
          linalg.yield %364 : i32
        } -> tensor<8x64x?xi32>
        %225 = linalg.batch_matmul ins(%98, %224 : tensor<8x4x64xi32>, tensor<8x64x?xi32>) outs(%223 : tensor<8x4x?xi64>) -> tensor<8x4x?xi64>
        %226 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%225, %97 : tensor<8x4x?xi64>, tensor<8x4xf32>) outs(%219 : tensor<8x4x?xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = arith.trunci %in : i64 to i32
          %365 = arith.sitofp %364 : i32 to f32
          %366 = arith.mulf %365, %in_71 : f32
          %367 = arith.mulf %366, %cst : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x?xf32>
        %collapsed = tensor.collapse_shape %226 [[0, 1], [2]] : tensor<8x4x?xf32> into tensor<32x?xf32>
        %227 = tensor.empty(%51) : tensor<32x?xi8>
        %228 = tensor.empty() : tensor<32xf32>
        %229 = linalg.fill ins(%cst_5 : f32) outs(%228 : tensor<32xf32>) -> tensor<32xf32>
        %230 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%87, %collapsed : tensor<i64>, tensor<32x?xf32>) outs(%229 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = linalg.index 1 : index
          %365 = arith.index_cast %364 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %in_71, %cst_5 : f32
          %368 = arith.maximumf %367, %out : f32
          linalg.yield %368 : f32
        } -> tensor<32xf32>
        %231 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%87, %collapsed, %230 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%227 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_71: f32, %in_72: f32, %out: i8):
          %364 = linalg.index 1 : index
          %365 = arith.subf %in_71, %in_72 : f32
          %366 = math.exp %365 : f32
          %367 = arith.index_cast %364 : index to i64
          %368 = arith.cmpi sle, %367, %in : i64
          %369 = arith.select %368, %366, %cst_2 : f32
          %370 = arith.mulf %369, %cst_8 : f32
          %371 = arith.cmpf une, %370, %370 : f32
          %372 = arith.select %371, %cst_2, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_3 : f32
          %374 = arith.select %373, %cst_4, %372 : f32
          %375 = arith.cmpf oeq, %374, %cst_5 : f32
          %376 = arith.select %375, %cst_6, %374 : f32
          %377 = math.roundeven %376 : f32
          %378 = arith.cmpf ult, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.cmpf ugt, %379, %cst_8 : f32
          %381 = arith.select %380, %cst_8, %379 : f32
          %382 = arith.fptosi %381 : f32 to i8
          linalg.yield %382 : i8
        } -> tensor<32x?xi8>
        %expanded_24 = tensor.expand_shape %231 [[0, 1], [2]] output_shape [8, 4, %50] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %232 = linalg.fill ins(%cst_2 : f32) outs(%228 : tensor<32xf32>) -> tensor<32xf32>
        %233 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%231 : tensor<32x?xi8>) outs(%232 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %364 = arith.sitofp %in : i8 to f32
          %365 = arith.addf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<32xf32>
        %expanded_25 = tensor.expand_shape %233 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %234 = tensor.empty() : tensor<8x4x4x16xf32>
        %235 = tensor.empty() : tensor<8x4x4x16xi32>
        %236 = tensor.empty(%52) : tensor<8x4x?x16xi32>
        %237 = iree_tensor_ext.dispatch.tensor.load %42, offsets = [0, 0, 0, 0], sizes = [8, 4, %52, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x2064x16xi8>> -> tensor<8x4x?x16xi8>
        %238 = tensor.empty(%51) : tensor<8x4x?xi32>
        %239 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%237 : tensor<8x4x?x16xi8>) outs(%236 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %364 = arith.extsi %in : i8 to i32
          linalg.yield %364 : i32
        } -> tensor<8x4x?x16xi32>
        %240 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_24 : tensor<8x4x?xi8>) outs(%238 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %364 = arith.extsi %in : i8 to i32
          linalg.yield %364 : i32
        } -> tensor<8x4x?xi32>
        %241 = linalg.fill ins(%c0_i32 : i32) outs(%235 : tensor<8x4x4x16xi32>) -> tensor<8x4x4x16xi32>
        %242 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%240, %239 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%241 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_71: i32, %out: i32):
          %364 = arith.muli %in, %in_71 : i32
          %365 = arith.addi %364, %out : i32
          linalg.yield %365 : i32
        } -> tensor<8x4x4x16xi32>
        %243 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%242, %expanded_25 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%234 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_71: f32, %out: f32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %364, %cst_8 : f32
          %366 = arith.sitofp %in : i32 to f32
          %367 = arith.mulf %366, %365 : f32
          %368 = arith.mulf %367, %32 : f32
          linalg.yield %368 : f32
        } -> tensor<8x4x4x16xf32>
        %244 = linalg.batch_matmul ins(%106, %224 : tensor<8x4x64xi32>, tensor<8x64x?xi32>) outs(%223 : tensor<8x4x?xi64>) -> tensor<8x4x?xi64>
        %245 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%244, %105 : tensor<8x4x?xi64>, tensor<8x4xf32>) outs(%219 : tensor<8x4x?xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = arith.trunci %in : i64 to i32
          %365 = arith.sitofp %364 : i32 to f32
          %366 = arith.mulf %365, %in_71 : f32
          %367 = arith.mulf %366, %cst : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x?xf32>
        %collapsed_26 = tensor.collapse_shape %245 [[0, 1], [2]] : tensor<8x4x?xf32> into tensor<32x?xf32>
        %246 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%99, %collapsed_26 : tensor<i64>, tensor<32x?xf32>) outs(%229 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = linalg.index 1 : index
          %365 = arith.index_cast %364 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %in_71, %cst_5 : f32
          %368 = arith.maximumf %367, %out : f32
          linalg.yield %368 : f32
        } -> tensor<32xf32>
        %247 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%99, %collapsed_26, %246 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%227 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_71: f32, %in_72: f32, %out: i8):
          %364 = linalg.index 1 : index
          %365 = arith.subf %in_71, %in_72 : f32
          %366 = math.exp %365 : f32
          %367 = arith.index_cast %364 : index to i64
          %368 = arith.cmpi sle, %367, %in : i64
          %369 = arith.select %368, %366, %cst_2 : f32
          %370 = arith.mulf %369, %cst_8 : f32
          %371 = arith.cmpf une, %370, %370 : f32
          %372 = arith.select %371, %cst_2, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_3 : f32
          %374 = arith.select %373, %cst_4, %372 : f32
          %375 = arith.cmpf oeq, %374, %cst_5 : f32
          %376 = arith.select %375, %cst_6, %374 : f32
          %377 = math.roundeven %376 : f32
          %378 = arith.cmpf ult, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.cmpf ugt, %379, %cst_8 : f32
          %381 = arith.select %380, %cst_8, %379 : f32
          %382 = arith.fptosi %381 : f32 to i8
          linalg.yield %382 : i8
        } -> tensor<32x?xi8>
        %expanded_27 = tensor.expand_shape %247 [[0, 1], [2]] output_shape [8, 4, %50] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %248 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%247 : tensor<32x?xi8>) outs(%232 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %364 = arith.sitofp %in : i8 to f32
          %365 = arith.addf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<32xf32>
        %expanded_28 = tensor.expand_shape %248 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %249 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_27 : tensor<8x4x?xi8>) outs(%238 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %364 = arith.extsi %in : i8 to i32
          linalg.yield %364 : i32
        } -> tensor<8x4x?xi32>
        %250 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%249, %239 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%241 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_71: i32, %out: i32):
          %364 = arith.muli %in, %in_71 : i32
          %365 = arith.addi %364, %out : i32
          linalg.yield %365 : i32
        } -> tensor<8x4x4x16xi32>
        %251 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%250, %expanded_28 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%234 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_71: f32, %out: f32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %364, %cst_8 : f32
          %366 = arith.sitofp %in : i32 to f32
          %367 = arith.mulf %366, %365 : f32
          %368 = arith.mulf %367, %32 : f32
          linalg.yield %368 : f32
        } -> tensor<8x4x4x16xf32>
        %252 = linalg.batch_matmul ins(%114, %224 : tensor<8x4x64xi32>, tensor<8x64x?xi32>) outs(%223 : tensor<8x4x?xi64>) -> tensor<8x4x?xi64>
        %253 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%252, %113 : tensor<8x4x?xi64>, tensor<8x4xf32>) outs(%219 : tensor<8x4x?xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = arith.trunci %in : i64 to i32
          %365 = arith.sitofp %364 : i32 to f32
          %366 = arith.mulf %365, %in_71 : f32
          %367 = arith.mulf %366, %cst : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x?xf32>
        %collapsed_29 = tensor.collapse_shape %253 [[0, 1], [2]] : tensor<8x4x?xf32> into tensor<32x?xf32>
        %254 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%107, %collapsed_29 : tensor<i64>, tensor<32x?xf32>) outs(%229 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = linalg.index 1 : index
          %365 = arith.index_cast %364 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %in_71, %cst_5 : f32
          %368 = arith.maximumf %367, %out : f32
          linalg.yield %368 : f32
        } -> tensor<32xf32>
        %255 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%107, %collapsed_29, %254 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%227 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_71: f32, %in_72: f32, %out: i8):
          %364 = linalg.index 1 : index
          %365 = arith.subf %in_71, %in_72 : f32
          %366 = math.exp %365 : f32
          %367 = arith.index_cast %364 : index to i64
          %368 = arith.cmpi sle, %367, %in : i64
          %369 = arith.select %368, %366, %cst_2 : f32
          %370 = arith.mulf %369, %cst_8 : f32
          %371 = arith.cmpf une, %370, %370 : f32
          %372 = arith.select %371, %cst_2, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_3 : f32
          %374 = arith.select %373, %cst_4, %372 : f32
          %375 = arith.cmpf oeq, %374, %cst_5 : f32
          %376 = arith.select %375, %cst_6, %374 : f32
          %377 = math.roundeven %376 : f32
          %378 = arith.cmpf ult, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.cmpf ugt, %379, %cst_8 : f32
          %381 = arith.select %380, %cst_8, %379 : f32
          %382 = arith.fptosi %381 : f32 to i8
          linalg.yield %382 : i8
        } -> tensor<32x?xi8>
        %expanded_30 = tensor.expand_shape %255 [[0, 1], [2]] output_shape [8, 4, %50] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %256 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%255 : tensor<32x?xi8>) outs(%232 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %364 = arith.sitofp %in : i8 to f32
          %365 = arith.addf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<32xf32>
        %expanded_31 = tensor.expand_shape %256 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %257 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_30 : tensor<8x4x?xi8>) outs(%238 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %364 = arith.extsi %in : i8 to i32
          linalg.yield %364 : i32
        } -> tensor<8x4x?xi32>
        %258 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%257, %239 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%241 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_71: i32, %out: i32):
          %364 = arith.muli %in, %in_71 : i32
          %365 = arith.addi %364, %out : i32
          linalg.yield %365 : i32
        } -> tensor<8x4x4x16xi32>
        %259 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%258, %expanded_31 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%234 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_71: f32, %out: f32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %364, %cst_8 : f32
          %366 = arith.sitofp %in : i32 to f32
          %367 = arith.mulf %366, %365 : f32
          %368 = arith.mulf %367, %32 : f32
          linalg.yield %368 : f32
        } -> tensor<8x4x4x16xf32>
        %260 = linalg.batch_matmul ins(%122, %224 : tensor<8x4x64xi32>, tensor<8x64x?xi32>) outs(%223 : tensor<8x4x?xi64>) -> tensor<8x4x?xi64>
        %261 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%260, %121 : tensor<8x4x?xi64>, tensor<8x4xf32>) outs(%219 : tensor<8x4x?xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = arith.trunci %in : i64 to i32
          %365 = arith.sitofp %364 : i32 to f32
          %366 = arith.mulf %365, %in_71 : f32
          %367 = arith.mulf %366, %cst : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x?xf32>
        %collapsed_32 = tensor.collapse_shape %261 [[0, 1], [2]] : tensor<8x4x?xf32> into tensor<32x?xf32>
        %262 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%115, %collapsed_32 : tensor<i64>, tensor<32x?xf32>) outs(%229 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = linalg.index 1 : index
          %365 = arith.index_cast %364 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %in_71, %cst_5 : f32
          %368 = arith.maximumf %367, %out : f32
          linalg.yield %368 : f32
        } -> tensor<32xf32>
        %263 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%115, %collapsed_32, %262 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%227 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_71: f32, %in_72: f32, %out: i8):
          %364 = linalg.index 1 : index
          %365 = arith.subf %in_71, %in_72 : f32
          %366 = math.exp %365 : f32
          %367 = arith.index_cast %364 : index to i64
          %368 = arith.cmpi sle, %367, %in : i64
          %369 = arith.select %368, %366, %cst_2 : f32
          %370 = arith.mulf %369, %cst_8 : f32
          %371 = arith.cmpf une, %370, %370 : f32
          %372 = arith.select %371, %cst_2, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_3 : f32
          %374 = arith.select %373, %cst_4, %372 : f32
          %375 = arith.cmpf oeq, %374, %cst_5 : f32
          %376 = arith.select %375, %cst_6, %374 : f32
          %377 = math.roundeven %376 : f32
          %378 = arith.cmpf ult, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.cmpf ugt, %379, %cst_8 : f32
          %381 = arith.select %380, %cst_8, %379 : f32
          %382 = arith.fptosi %381 : f32 to i8
          linalg.yield %382 : i8
        } -> tensor<32x?xi8>
        %expanded_33 = tensor.expand_shape %263 [[0, 1], [2]] output_shape [8, 4, %50] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %264 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%263 : tensor<32x?xi8>) outs(%232 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %364 = arith.sitofp %in : i8 to f32
          %365 = arith.addf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<32xf32>
        %expanded_34 = tensor.expand_shape %264 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %265 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_33 : tensor<8x4x?xi8>) outs(%238 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %364 = arith.extsi %in : i8 to i32
          linalg.yield %364 : i32
        } -> tensor<8x4x?xi32>
        %266 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%265, %239 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%241 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_71: i32, %out: i32):
          %364 = arith.muli %in, %in_71 : i32
          %365 = arith.addi %364, %out : i32
          linalg.yield %365 : i32
        } -> tensor<8x4x4x16xi32>
        %267 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%266, %expanded_34 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%234 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_71: f32, %out: f32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %364, %cst_8 : f32
          %366 = arith.sitofp %in : i32 to f32
          %367 = arith.mulf %366, %365 : f32
          %368 = arith.mulf %367, %32 : f32
          linalg.yield %368 : f32
        } -> tensor<8x4x4x16xf32>
        %268 = linalg.batch_matmul ins(%130, %224 : tensor<8x4x64xi32>, tensor<8x64x?xi32>) outs(%223 : tensor<8x4x?xi64>) -> tensor<8x4x?xi64>
        %269 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%268, %129 : tensor<8x4x?xi64>, tensor<8x4xf32>) outs(%219 : tensor<8x4x?xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = arith.trunci %in : i64 to i32
          %365 = arith.sitofp %364 : i32 to f32
          %366 = arith.mulf %365, %in_71 : f32
          %367 = arith.mulf %366, %cst : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x?xf32>
        %collapsed_35 = tensor.collapse_shape %269 [[0, 1], [2]] : tensor<8x4x?xf32> into tensor<32x?xf32>
        %270 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%123, %collapsed_35 : tensor<i64>, tensor<32x?xf32>) outs(%229 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = linalg.index 1 : index
          %365 = arith.index_cast %364 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %in_71, %cst_5 : f32
          %368 = arith.maximumf %367, %out : f32
          linalg.yield %368 : f32
        } -> tensor<32xf32>
        %271 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%123, %collapsed_35, %270 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%227 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_71: f32, %in_72: f32, %out: i8):
          %364 = linalg.index 1 : index
          %365 = arith.subf %in_71, %in_72 : f32
          %366 = math.exp %365 : f32
          %367 = arith.index_cast %364 : index to i64
          %368 = arith.cmpi sle, %367, %in : i64
          %369 = arith.select %368, %366, %cst_2 : f32
          %370 = arith.mulf %369, %cst_8 : f32
          %371 = arith.cmpf une, %370, %370 : f32
          %372 = arith.select %371, %cst_2, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_3 : f32
          %374 = arith.select %373, %cst_4, %372 : f32
          %375 = arith.cmpf oeq, %374, %cst_5 : f32
          %376 = arith.select %375, %cst_6, %374 : f32
          %377 = math.roundeven %376 : f32
          %378 = arith.cmpf ult, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.cmpf ugt, %379, %cst_8 : f32
          %381 = arith.select %380, %cst_8, %379 : f32
          %382 = arith.fptosi %381 : f32 to i8
          linalg.yield %382 : i8
        } -> tensor<32x?xi8>
        %expanded_36 = tensor.expand_shape %271 [[0, 1], [2]] output_shape [8, 4, %50] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %272 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%271 : tensor<32x?xi8>) outs(%232 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %364 = arith.sitofp %in : i8 to f32
          %365 = arith.addf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<32xf32>
        %expanded_37 = tensor.expand_shape %272 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %273 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_36 : tensor<8x4x?xi8>) outs(%238 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %364 = arith.extsi %in : i8 to i32
          linalg.yield %364 : i32
        } -> tensor<8x4x?xi32>
        %274 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%273, %239 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%241 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_71: i32, %out: i32):
          %364 = arith.muli %in, %in_71 : i32
          %365 = arith.addi %364, %out : i32
          linalg.yield %365 : i32
        } -> tensor<8x4x4x16xi32>
        %275 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%274, %expanded_37 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%234 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_71: f32, %out: f32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %364, %cst_8 : f32
          %366 = arith.sitofp %in : i32 to f32
          %367 = arith.mulf %366, %365 : f32
          %368 = arith.mulf %367, %32 : f32
          linalg.yield %368 : f32
        } -> tensor<8x4x4x16xf32>
        %276 = linalg.batch_matmul ins(%138, %224 : tensor<8x4x64xi32>, tensor<8x64x?xi32>) outs(%223 : tensor<8x4x?xi64>) -> tensor<8x4x?xi64>
        %277 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%276, %137 : tensor<8x4x?xi64>, tensor<8x4xf32>) outs(%219 : tensor<8x4x?xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = arith.trunci %in : i64 to i32
          %365 = arith.sitofp %364 : i32 to f32
          %366 = arith.mulf %365, %in_71 : f32
          %367 = arith.mulf %366, %cst : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x?xf32>
        %collapsed_38 = tensor.collapse_shape %277 [[0, 1], [2]] : tensor<8x4x?xf32> into tensor<32x?xf32>
        %278 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%131, %collapsed_38 : tensor<i64>, tensor<32x?xf32>) outs(%229 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = linalg.index 1 : index
          %365 = arith.index_cast %364 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %in_71, %cst_5 : f32
          %368 = arith.maximumf %367, %out : f32
          linalg.yield %368 : f32
        } -> tensor<32xf32>
        %279 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%131, %collapsed_38, %278 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%227 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_71: f32, %in_72: f32, %out: i8):
          %364 = linalg.index 1 : index
          %365 = arith.subf %in_71, %in_72 : f32
          %366 = math.exp %365 : f32
          %367 = arith.index_cast %364 : index to i64
          %368 = arith.cmpi sle, %367, %in : i64
          %369 = arith.select %368, %366, %cst_2 : f32
          %370 = arith.mulf %369, %cst_8 : f32
          %371 = arith.cmpf une, %370, %370 : f32
          %372 = arith.select %371, %cst_2, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_3 : f32
          %374 = arith.select %373, %cst_4, %372 : f32
          %375 = arith.cmpf oeq, %374, %cst_5 : f32
          %376 = arith.select %375, %cst_6, %374 : f32
          %377 = math.roundeven %376 : f32
          %378 = arith.cmpf ult, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.cmpf ugt, %379, %cst_8 : f32
          %381 = arith.select %380, %cst_8, %379 : f32
          %382 = arith.fptosi %381 : f32 to i8
          linalg.yield %382 : i8
        } -> tensor<32x?xi8>
        %expanded_39 = tensor.expand_shape %279 [[0, 1], [2]] output_shape [8, 4, %50] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %280 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%279 : tensor<32x?xi8>) outs(%232 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %364 = arith.sitofp %in : i8 to f32
          %365 = arith.addf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<32xf32>
        %expanded_40 = tensor.expand_shape %280 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %281 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_39 : tensor<8x4x?xi8>) outs(%238 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %364 = arith.extsi %in : i8 to i32
          linalg.yield %364 : i32
        } -> tensor<8x4x?xi32>
        %282 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%281, %239 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%241 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_71: i32, %out: i32):
          %364 = arith.muli %in, %in_71 : i32
          %365 = arith.addi %364, %out : i32
          linalg.yield %365 : i32
        } -> tensor<8x4x4x16xi32>
        %283 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%282, %expanded_40 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%234 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_71: f32, %out: f32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %364, %cst_8 : f32
          %366 = arith.sitofp %in : i32 to f32
          %367 = arith.mulf %366, %365 : f32
          %368 = arith.mulf %367, %32 : f32
          linalg.yield %368 : f32
        } -> tensor<8x4x4x16xf32>
        %284 = linalg.batch_matmul ins(%146, %224 : tensor<8x4x64xi32>, tensor<8x64x?xi32>) outs(%223 : tensor<8x4x?xi64>) -> tensor<8x4x?xi64>
        %285 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%284, %145 : tensor<8x4x?xi64>, tensor<8x4xf32>) outs(%219 : tensor<8x4x?xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = arith.trunci %in : i64 to i32
          %365 = arith.sitofp %364 : i32 to f32
          %366 = arith.mulf %365, %in_71 : f32
          %367 = arith.mulf %366, %cst : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x?xf32>
        %collapsed_41 = tensor.collapse_shape %285 [[0, 1], [2]] : tensor<8x4x?xf32> into tensor<32x?xf32>
        %286 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%139, %collapsed_41 : tensor<i64>, tensor<32x?xf32>) outs(%229 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = linalg.index 1 : index
          %365 = arith.index_cast %364 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %in_71, %cst_5 : f32
          %368 = arith.maximumf %367, %out : f32
          linalg.yield %368 : f32
        } -> tensor<32xf32>
        %287 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%139, %collapsed_41, %286 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%227 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_71: f32, %in_72: f32, %out: i8):
          %364 = linalg.index 1 : index
          %365 = arith.subf %in_71, %in_72 : f32
          %366 = math.exp %365 : f32
          %367 = arith.index_cast %364 : index to i64
          %368 = arith.cmpi sle, %367, %in : i64
          %369 = arith.select %368, %366, %cst_2 : f32
          %370 = arith.mulf %369, %cst_8 : f32
          %371 = arith.cmpf une, %370, %370 : f32
          %372 = arith.select %371, %cst_2, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_3 : f32
          %374 = arith.select %373, %cst_4, %372 : f32
          %375 = arith.cmpf oeq, %374, %cst_5 : f32
          %376 = arith.select %375, %cst_6, %374 : f32
          %377 = math.roundeven %376 : f32
          %378 = arith.cmpf ult, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.cmpf ugt, %379, %cst_8 : f32
          %381 = arith.select %380, %cst_8, %379 : f32
          %382 = arith.fptosi %381 : f32 to i8
          linalg.yield %382 : i8
        } -> tensor<32x?xi8>
        %expanded_42 = tensor.expand_shape %287 [[0, 1], [2]] output_shape [8, 4, %50] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %288 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%287 : tensor<32x?xi8>) outs(%232 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %364 = arith.sitofp %in : i8 to f32
          %365 = arith.addf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<32xf32>
        %expanded_43 = tensor.expand_shape %288 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %289 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_42 : tensor<8x4x?xi8>) outs(%238 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %364 = arith.extsi %in : i8 to i32
          linalg.yield %364 : i32
        } -> tensor<8x4x?xi32>
        %290 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%289, %239 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%241 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_71: i32, %out: i32):
          %364 = arith.muli %in, %in_71 : i32
          %365 = arith.addi %364, %out : i32
          linalg.yield %365 : i32
        } -> tensor<8x4x4x16xi32>
        %291 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%290, %expanded_43 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%234 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_71: f32, %out: f32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %364, %cst_8 : f32
          %366 = arith.sitofp %in : i32 to f32
          %367 = arith.mulf %366, %365 : f32
          %368 = arith.mulf %367, %32 : f32
          linalg.yield %368 : f32
        } -> tensor<8x4x4x16xf32>
        %292 = linalg.batch_matmul ins(%154, %224 : tensor<8x4x64xi32>, tensor<8x64x?xi32>) outs(%223 : tensor<8x4x?xi64>) -> tensor<8x4x?xi64>
        %293 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%292, %153 : tensor<8x4x?xi64>, tensor<8x4xf32>) outs(%219 : tensor<8x4x?xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = arith.trunci %in : i64 to i32
          %365 = arith.sitofp %364 : i32 to f32
          %366 = arith.mulf %365, %in_71 : f32
          %367 = arith.mulf %366, %cst : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x?xf32>
        %collapsed_44 = tensor.collapse_shape %293 [[0, 1], [2]] : tensor<8x4x?xf32> into tensor<32x?xf32>
        %294 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%147, %collapsed_44 : tensor<i64>, tensor<32x?xf32>) outs(%229 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = linalg.index 1 : index
          %365 = arith.index_cast %364 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %in_71, %cst_5 : f32
          %368 = arith.maximumf %367, %out : f32
          linalg.yield %368 : f32
        } -> tensor<32xf32>
        %295 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%147, %collapsed_44, %294 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%227 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_71: f32, %in_72: f32, %out: i8):
          %364 = linalg.index 1 : index
          %365 = arith.subf %in_71, %in_72 : f32
          %366 = math.exp %365 : f32
          %367 = arith.index_cast %364 : index to i64
          %368 = arith.cmpi sle, %367, %in : i64
          %369 = arith.select %368, %366, %cst_2 : f32
          %370 = arith.mulf %369, %cst_8 : f32
          %371 = arith.cmpf une, %370, %370 : f32
          %372 = arith.select %371, %cst_2, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_3 : f32
          %374 = arith.select %373, %cst_4, %372 : f32
          %375 = arith.cmpf oeq, %374, %cst_5 : f32
          %376 = arith.select %375, %cst_6, %374 : f32
          %377 = math.roundeven %376 : f32
          %378 = arith.cmpf ult, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.cmpf ugt, %379, %cst_8 : f32
          %381 = arith.select %380, %cst_8, %379 : f32
          %382 = arith.fptosi %381 : f32 to i8
          linalg.yield %382 : i8
        } -> tensor<32x?xi8>
        %expanded_45 = tensor.expand_shape %295 [[0, 1], [2]] output_shape [8, 4, %50] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %296 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%295 : tensor<32x?xi8>) outs(%232 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %364 = arith.sitofp %in : i8 to f32
          %365 = arith.addf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<32xf32>
        %expanded_46 = tensor.expand_shape %296 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %297 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_45 : tensor<8x4x?xi8>) outs(%238 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %364 = arith.extsi %in : i8 to i32
          linalg.yield %364 : i32
        } -> tensor<8x4x?xi32>
        %298 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%297, %239 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%241 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_71: i32, %out: i32):
          %364 = arith.muli %in, %in_71 : i32
          %365 = arith.addi %364, %out : i32
          linalg.yield %365 : i32
        } -> tensor<8x4x4x16xi32>
        %299 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%298, %expanded_46 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%234 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_71: f32, %out: f32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %364, %cst_8 : f32
          %366 = arith.sitofp %in : i32 to f32
          %367 = arith.mulf %366, %365 : f32
          %368 = arith.mulf %367, %32 : f32
          linalg.yield %368 : f32
        } -> tensor<8x4x4x16xf32>
        %300 = linalg.batch_matmul ins(%162, %224 : tensor<8x4x64xi32>, tensor<8x64x?xi32>) outs(%223 : tensor<8x4x?xi64>) -> tensor<8x4x?xi64>
        %301 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%300, %161 : tensor<8x4x?xi64>, tensor<8x4xf32>) outs(%219 : tensor<8x4x?xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = arith.trunci %in : i64 to i32
          %365 = arith.sitofp %364 : i32 to f32
          %366 = arith.mulf %365, %in_71 : f32
          %367 = arith.mulf %366, %cst : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x?xf32>
        %collapsed_47 = tensor.collapse_shape %301 [[0, 1], [2]] : tensor<8x4x?xf32> into tensor<32x?xf32>
        %302 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%155, %collapsed_47 : tensor<i64>, tensor<32x?xf32>) outs(%229 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = linalg.index 1 : index
          %365 = arith.index_cast %364 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %in_71, %cst_5 : f32
          %368 = arith.maximumf %367, %out : f32
          linalg.yield %368 : f32
        } -> tensor<32xf32>
        %303 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%155, %collapsed_47, %302 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%227 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_71: f32, %in_72: f32, %out: i8):
          %364 = linalg.index 1 : index
          %365 = arith.subf %in_71, %in_72 : f32
          %366 = math.exp %365 : f32
          %367 = arith.index_cast %364 : index to i64
          %368 = arith.cmpi sle, %367, %in : i64
          %369 = arith.select %368, %366, %cst_2 : f32
          %370 = arith.mulf %369, %cst_8 : f32
          %371 = arith.cmpf une, %370, %370 : f32
          %372 = arith.select %371, %cst_2, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_3 : f32
          %374 = arith.select %373, %cst_4, %372 : f32
          %375 = arith.cmpf oeq, %374, %cst_5 : f32
          %376 = arith.select %375, %cst_6, %374 : f32
          %377 = math.roundeven %376 : f32
          %378 = arith.cmpf ult, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.cmpf ugt, %379, %cst_8 : f32
          %381 = arith.select %380, %cst_8, %379 : f32
          %382 = arith.fptosi %381 : f32 to i8
          linalg.yield %382 : i8
        } -> tensor<32x?xi8>
        %expanded_48 = tensor.expand_shape %303 [[0, 1], [2]] output_shape [8, 4, %50] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %304 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%303 : tensor<32x?xi8>) outs(%232 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %364 = arith.sitofp %in : i8 to f32
          %365 = arith.addf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<32xf32>
        %expanded_49 = tensor.expand_shape %304 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %305 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_48 : tensor<8x4x?xi8>) outs(%238 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %364 = arith.extsi %in : i8 to i32
          linalg.yield %364 : i32
        } -> tensor<8x4x?xi32>
        %306 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%305, %239 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%241 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_71: i32, %out: i32):
          %364 = arith.muli %in, %in_71 : i32
          %365 = arith.addi %364, %out : i32
          linalg.yield %365 : i32
        } -> tensor<8x4x4x16xi32>
        %307 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%306, %expanded_49 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%234 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_71: f32, %out: f32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %364, %cst_8 : f32
          %366 = arith.sitofp %in : i32 to f32
          %367 = arith.mulf %366, %365 : f32
          %368 = arith.mulf %367, %32 : f32
          linalg.yield %368 : f32
        } -> tensor<8x4x4x16xf32>
        %308 = linalg.batch_matmul ins(%170, %224 : tensor<8x4x64xi32>, tensor<8x64x?xi32>) outs(%223 : tensor<8x4x?xi64>) -> tensor<8x4x?xi64>
        %309 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%308, %169 : tensor<8x4x?xi64>, tensor<8x4xf32>) outs(%219 : tensor<8x4x?xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = arith.trunci %in : i64 to i32
          %365 = arith.sitofp %364 : i32 to f32
          %366 = arith.mulf %365, %in_71 : f32
          %367 = arith.mulf %366, %cst : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x?xf32>
        %collapsed_50 = tensor.collapse_shape %309 [[0, 1], [2]] : tensor<8x4x?xf32> into tensor<32x?xf32>
        %310 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%163, %collapsed_50 : tensor<i64>, tensor<32x?xf32>) outs(%229 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = linalg.index 1 : index
          %365 = arith.index_cast %364 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %in_71, %cst_5 : f32
          %368 = arith.maximumf %367, %out : f32
          linalg.yield %368 : f32
        } -> tensor<32xf32>
        %311 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%163, %collapsed_50, %310 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%227 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_71: f32, %in_72: f32, %out: i8):
          %364 = linalg.index 1 : index
          %365 = arith.subf %in_71, %in_72 : f32
          %366 = math.exp %365 : f32
          %367 = arith.index_cast %364 : index to i64
          %368 = arith.cmpi sle, %367, %in : i64
          %369 = arith.select %368, %366, %cst_2 : f32
          %370 = arith.mulf %369, %cst_8 : f32
          %371 = arith.cmpf une, %370, %370 : f32
          %372 = arith.select %371, %cst_2, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_3 : f32
          %374 = arith.select %373, %cst_4, %372 : f32
          %375 = arith.cmpf oeq, %374, %cst_5 : f32
          %376 = arith.select %375, %cst_6, %374 : f32
          %377 = math.roundeven %376 : f32
          %378 = arith.cmpf ult, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.cmpf ugt, %379, %cst_8 : f32
          %381 = arith.select %380, %cst_8, %379 : f32
          %382 = arith.fptosi %381 : f32 to i8
          linalg.yield %382 : i8
        } -> tensor<32x?xi8>
        %expanded_51 = tensor.expand_shape %311 [[0, 1], [2]] output_shape [8, 4, %50] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %312 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%311 : tensor<32x?xi8>) outs(%232 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %364 = arith.sitofp %in : i8 to f32
          %365 = arith.addf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<32xf32>
        %expanded_52 = tensor.expand_shape %312 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %313 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_51 : tensor<8x4x?xi8>) outs(%238 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %364 = arith.extsi %in : i8 to i32
          linalg.yield %364 : i32
        } -> tensor<8x4x?xi32>
        %314 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%313, %239 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%241 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_71: i32, %out: i32):
          %364 = arith.muli %in, %in_71 : i32
          %365 = arith.addi %364, %out : i32
          linalg.yield %365 : i32
        } -> tensor<8x4x4x16xi32>
        %315 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%314, %expanded_52 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%234 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_71: f32, %out: f32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %364, %cst_8 : f32
          %366 = arith.sitofp %in : i32 to f32
          %367 = arith.mulf %366, %365 : f32
          %368 = arith.mulf %367, %32 : f32
          linalg.yield %368 : f32
        } -> tensor<8x4x4x16xf32>
        %316 = linalg.batch_matmul ins(%178, %224 : tensor<8x4x64xi32>, tensor<8x64x?xi32>) outs(%223 : tensor<8x4x?xi64>) -> tensor<8x4x?xi64>
        %317 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%316, %177 : tensor<8x4x?xi64>, tensor<8x4xf32>) outs(%219 : tensor<8x4x?xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = arith.trunci %in : i64 to i32
          %365 = arith.sitofp %364 : i32 to f32
          %366 = arith.mulf %365, %in_71 : f32
          %367 = arith.mulf %366, %cst : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x?xf32>
        %collapsed_53 = tensor.collapse_shape %317 [[0, 1], [2]] : tensor<8x4x?xf32> into tensor<32x?xf32>
        %318 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%171, %collapsed_53 : tensor<i64>, tensor<32x?xf32>) outs(%229 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = linalg.index 1 : index
          %365 = arith.index_cast %364 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %in_71, %cst_5 : f32
          %368 = arith.maximumf %367, %out : f32
          linalg.yield %368 : f32
        } -> tensor<32xf32>
        %319 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%171, %collapsed_53, %318 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%227 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_71: f32, %in_72: f32, %out: i8):
          %364 = linalg.index 1 : index
          %365 = arith.subf %in_71, %in_72 : f32
          %366 = math.exp %365 : f32
          %367 = arith.index_cast %364 : index to i64
          %368 = arith.cmpi sle, %367, %in : i64
          %369 = arith.select %368, %366, %cst_2 : f32
          %370 = arith.mulf %369, %cst_8 : f32
          %371 = arith.cmpf une, %370, %370 : f32
          %372 = arith.select %371, %cst_2, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_3 : f32
          %374 = arith.select %373, %cst_4, %372 : f32
          %375 = arith.cmpf oeq, %374, %cst_5 : f32
          %376 = arith.select %375, %cst_6, %374 : f32
          %377 = math.roundeven %376 : f32
          %378 = arith.cmpf ult, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.cmpf ugt, %379, %cst_8 : f32
          %381 = arith.select %380, %cst_8, %379 : f32
          %382 = arith.fptosi %381 : f32 to i8
          linalg.yield %382 : i8
        } -> tensor<32x?xi8>
        %expanded_54 = tensor.expand_shape %319 [[0, 1], [2]] output_shape [8, 4, %50] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %320 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%319 : tensor<32x?xi8>) outs(%232 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %364 = arith.sitofp %in : i8 to f32
          %365 = arith.addf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<32xf32>
        %expanded_55 = tensor.expand_shape %320 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %321 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_54 : tensor<8x4x?xi8>) outs(%238 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %364 = arith.extsi %in : i8 to i32
          linalg.yield %364 : i32
        } -> tensor<8x4x?xi32>
        %322 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%321, %239 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%241 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_71: i32, %out: i32):
          %364 = arith.muli %in, %in_71 : i32
          %365 = arith.addi %364, %out : i32
          linalg.yield %365 : i32
        } -> tensor<8x4x4x16xi32>
        %323 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%322, %expanded_55 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%234 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_71: f32, %out: f32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %364, %cst_8 : f32
          %366 = arith.sitofp %in : i32 to f32
          %367 = arith.mulf %366, %365 : f32
          %368 = arith.mulf %367, %32 : f32
          linalg.yield %368 : f32
        } -> tensor<8x4x4x16xf32>
        %324 = linalg.batch_matmul ins(%186, %224 : tensor<8x4x64xi32>, tensor<8x64x?xi32>) outs(%223 : tensor<8x4x?xi64>) -> tensor<8x4x?xi64>
        %325 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%324, %185 : tensor<8x4x?xi64>, tensor<8x4xf32>) outs(%219 : tensor<8x4x?xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = arith.trunci %in : i64 to i32
          %365 = arith.sitofp %364 : i32 to f32
          %366 = arith.mulf %365, %in_71 : f32
          %367 = arith.mulf %366, %cst : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x?xf32>
        %collapsed_56 = tensor.collapse_shape %325 [[0, 1], [2]] : tensor<8x4x?xf32> into tensor<32x?xf32>
        %326 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%179, %collapsed_56 : tensor<i64>, tensor<32x?xf32>) outs(%229 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = linalg.index 1 : index
          %365 = arith.index_cast %364 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %in_71, %cst_5 : f32
          %368 = arith.maximumf %367, %out : f32
          linalg.yield %368 : f32
        } -> tensor<32xf32>
        %327 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%179, %collapsed_56, %326 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%227 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_71: f32, %in_72: f32, %out: i8):
          %364 = linalg.index 1 : index
          %365 = arith.subf %in_71, %in_72 : f32
          %366 = math.exp %365 : f32
          %367 = arith.index_cast %364 : index to i64
          %368 = arith.cmpi sle, %367, %in : i64
          %369 = arith.select %368, %366, %cst_2 : f32
          %370 = arith.mulf %369, %cst_8 : f32
          %371 = arith.cmpf une, %370, %370 : f32
          %372 = arith.select %371, %cst_2, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_3 : f32
          %374 = arith.select %373, %cst_4, %372 : f32
          %375 = arith.cmpf oeq, %374, %cst_5 : f32
          %376 = arith.select %375, %cst_6, %374 : f32
          %377 = math.roundeven %376 : f32
          %378 = arith.cmpf ult, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.cmpf ugt, %379, %cst_8 : f32
          %381 = arith.select %380, %cst_8, %379 : f32
          %382 = arith.fptosi %381 : f32 to i8
          linalg.yield %382 : i8
        } -> tensor<32x?xi8>
        %expanded_57 = tensor.expand_shape %327 [[0, 1], [2]] output_shape [8, 4, %50] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %328 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%327 : tensor<32x?xi8>) outs(%232 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %364 = arith.sitofp %in : i8 to f32
          %365 = arith.addf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<32xf32>
        %expanded_58 = tensor.expand_shape %328 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %329 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_57 : tensor<8x4x?xi8>) outs(%238 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %364 = arith.extsi %in : i8 to i32
          linalg.yield %364 : i32
        } -> tensor<8x4x?xi32>
        %330 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%329, %239 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%241 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_71: i32, %out: i32):
          %364 = arith.muli %in, %in_71 : i32
          %365 = arith.addi %364, %out : i32
          linalg.yield %365 : i32
        } -> tensor<8x4x4x16xi32>
        %331 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%330, %expanded_58 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%234 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_71: f32, %out: f32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %364, %cst_8 : f32
          %366 = arith.sitofp %in : i32 to f32
          %367 = arith.mulf %366, %365 : f32
          %368 = arith.mulf %367, %32 : f32
          linalg.yield %368 : f32
        } -> tensor<8x4x4x16xf32>
        %332 = linalg.batch_matmul ins(%194, %224 : tensor<8x4x64xi32>, tensor<8x64x?xi32>) outs(%223 : tensor<8x4x?xi64>) -> tensor<8x4x?xi64>
        %333 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%332, %193 : tensor<8x4x?xi64>, tensor<8x4xf32>) outs(%219 : tensor<8x4x?xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = arith.trunci %in : i64 to i32
          %365 = arith.sitofp %364 : i32 to f32
          %366 = arith.mulf %365, %in_71 : f32
          %367 = arith.mulf %366, %cst : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x?xf32>
        %collapsed_59 = tensor.collapse_shape %333 [[0, 1], [2]] : tensor<8x4x?xf32> into tensor<32x?xf32>
        %334 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%187, %collapsed_59 : tensor<i64>, tensor<32x?xf32>) outs(%229 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = linalg.index 1 : index
          %365 = arith.index_cast %364 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %in_71, %cst_5 : f32
          %368 = arith.maximumf %367, %out : f32
          linalg.yield %368 : f32
        } -> tensor<32xf32>
        %335 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%187, %collapsed_59, %334 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%227 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_71: f32, %in_72: f32, %out: i8):
          %364 = linalg.index 1 : index
          %365 = arith.subf %in_71, %in_72 : f32
          %366 = math.exp %365 : f32
          %367 = arith.index_cast %364 : index to i64
          %368 = arith.cmpi sle, %367, %in : i64
          %369 = arith.select %368, %366, %cst_2 : f32
          %370 = arith.mulf %369, %cst_8 : f32
          %371 = arith.cmpf une, %370, %370 : f32
          %372 = arith.select %371, %cst_2, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_3 : f32
          %374 = arith.select %373, %cst_4, %372 : f32
          %375 = arith.cmpf oeq, %374, %cst_5 : f32
          %376 = arith.select %375, %cst_6, %374 : f32
          %377 = math.roundeven %376 : f32
          %378 = arith.cmpf ult, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.cmpf ugt, %379, %cst_8 : f32
          %381 = arith.select %380, %cst_8, %379 : f32
          %382 = arith.fptosi %381 : f32 to i8
          linalg.yield %382 : i8
        } -> tensor<32x?xi8>
        %expanded_60 = tensor.expand_shape %335 [[0, 1], [2]] output_shape [8, 4, %50] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %336 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%335 : tensor<32x?xi8>) outs(%232 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %364 = arith.sitofp %in : i8 to f32
          %365 = arith.addf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<32xf32>
        %expanded_61 = tensor.expand_shape %336 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %337 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_60 : tensor<8x4x?xi8>) outs(%238 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %364 = arith.extsi %in : i8 to i32
          linalg.yield %364 : i32
        } -> tensor<8x4x?xi32>
        %338 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%337, %239 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%241 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_71: i32, %out: i32):
          %364 = arith.muli %in, %in_71 : i32
          %365 = arith.addi %364, %out : i32
          linalg.yield %365 : i32
        } -> tensor<8x4x4x16xi32>
        %339 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%338, %expanded_61 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%234 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_71: f32, %out: f32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %364, %cst_8 : f32
          %366 = arith.sitofp %in : i32 to f32
          %367 = arith.mulf %366, %365 : f32
          %368 = arith.mulf %367, %32 : f32
          linalg.yield %368 : f32
        } -> tensor<8x4x4x16xf32>
        %340 = linalg.batch_matmul ins(%202, %224 : tensor<8x4x64xi32>, tensor<8x64x?xi32>) outs(%223 : tensor<8x4x?xi64>) -> tensor<8x4x?xi64>
        %341 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%340, %201 : tensor<8x4x?xi64>, tensor<8x4xf32>) outs(%219 : tensor<8x4x?xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = arith.trunci %in : i64 to i32
          %365 = arith.sitofp %364 : i32 to f32
          %366 = arith.mulf %365, %in_71 : f32
          %367 = arith.mulf %366, %cst : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x?xf32>
        %collapsed_62 = tensor.collapse_shape %341 [[0, 1], [2]] : tensor<8x4x?xf32> into tensor<32x?xf32>
        %342 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%195, %collapsed_62 : tensor<i64>, tensor<32x?xf32>) outs(%229 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = linalg.index 1 : index
          %365 = arith.index_cast %364 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %in_71, %cst_5 : f32
          %368 = arith.maximumf %367, %out : f32
          linalg.yield %368 : f32
        } -> tensor<32xf32>
        %343 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%195, %collapsed_62, %342 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%227 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_71: f32, %in_72: f32, %out: i8):
          %364 = linalg.index 1 : index
          %365 = arith.subf %in_71, %in_72 : f32
          %366 = math.exp %365 : f32
          %367 = arith.index_cast %364 : index to i64
          %368 = arith.cmpi sle, %367, %in : i64
          %369 = arith.select %368, %366, %cst_2 : f32
          %370 = arith.mulf %369, %cst_8 : f32
          %371 = arith.cmpf une, %370, %370 : f32
          %372 = arith.select %371, %cst_2, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_3 : f32
          %374 = arith.select %373, %cst_4, %372 : f32
          %375 = arith.cmpf oeq, %374, %cst_5 : f32
          %376 = arith.select %375, %cst_6, %374 : f32
          %377 = math.roundeven %376 : f32
          %378 = arith.cmpf ult, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.cmpf ugt, %379, %cst_8 : f32
          %381 = arith.select %380, %cst_8, %379 : f32
          %382 = arith.fptosi %381 : f32 to i8
          linalg.yield %382 : i8
        } -> tensor<32x?xi8>
        %expanded_63 = tensor.expand_shape %343 [[0, 1], [2]] output_shape [8, 4, %50] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %344 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%343 : tensor<32x?xi8>) outs(%232 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %364 = arith.sitofp %in : i8 to f32
          %365 = arith.addf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<32xf32>
        %expanded_64 = tensor.expand_shape %344 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %345 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_63 : tensor<8x4x?xi8>) outs(%238 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %364 = arith.extsi %in : i8 to i32
          linalg.yield %364 : i32
        } -> tensor<8x4x?xi32>
        %346 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%345, %239 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%241 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_71: i32, %out: i32):
          %364 = arith.muli %in, %in_71 : i32
          %365 = arith.addi %364, %out : i32
          linalg.yield %365 : i32
        } -> tensor<8x4x4x16xi32>
        %347 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%346, %expanded_64 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%234 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_71: f32, %out: f32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %364, %cst_8 : f32
          %366 = arith.sitofp %in : i32 to f32
          %367 = arith.mulf %366, %365 : f32
          %368 = arith.mulf %367, %32 : f32
          linalg.yield %368 : f32
        } -> tensor<8x4x4x16xf32>
        %348 = linalg.batch_matmul ins(%210, %224 : tensor<8x4x64xi32>, tensor<8x64x?xi32>) outs(%223 : tensor<8x4x?xi64>) -> tensor<8x4x?xi64>
        %349 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%348, %209 : tensor<8x4x?xi64>, tensor<8x4xf32>) outs(%219 : tensor<8x4x?xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = arith.trunci %in : i64 to i32
          %365 = arith.sitofp %364 : i32 to f32
          %366 = arith.mulf %365, %in_71 : f32
          %367 = arith.mulf %366, %cst : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x?xf32>
        %collapsed_65 = tensor.collapse_shape %349 [[0, 1], [2]] : tensor<8x4x?xf32> into tensor<32x?xf32>
        %350 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%203, %collapsed_65 : tensor<i64>, tensor<32x?xf32>) outs(%229 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = linalg.index 1 : index
          %365 = arith.index_cast %364 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %in_71, %cst_5 : f32
          %368 = arith.maximumf %367, %out : f32
          linalg.yield %368 : f32
        } -> tensor<32xf32>
        %351 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%203, %collapsed_65, %350 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%227 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_71: f32, %in_72: f32, %out: i8):
          %364 = linalg.index 1 : index
          %365 = arith.subf %in_71, %in_72 : f32
          %366 = math.exp %365 : f32
          %367 = arith.index_cast %364 : index to i64
          %368 = arith.cmpi sle, %367, %in : i64
          %369 = arith.select %368, %366, %cst_2 : f32
          %370 = arith.mulf %369, %cst_8 : f32
          %371 = arith.cmpf une, %370, %370 : f32
          %372 = arith.select %371, %cst_2, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_3 : f32
          %374 = arith.select %373, %cst_4, %372 : f32
          %375 = arith.cmpf oeq, %374, %cst_5 : f32
          %376 = arith.select %375, %cst_6, %374 : f32
          %377 = math.roundeven %376 : f32
          %378 = arith.cmpf ult, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.cmpf ugt, %379, %cst_8 : f32
          %381 = arith.select %380, %cst_8, %379 : f32
          %382 = arith.fptosi %381 : f32 to i8
          linalg.yield %382 : i8
        } -> tensor<32x?xi8>
        %expanded_66 = tensor.expand_shape %351 [[0, 1], [2]] output_shape [8, 4, %50] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %352 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%351 : tensor<32x?xi8>) outs(%232 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %364 = arith.sitofp %in : i8 to f32
          %365 = arith.addf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<32xf32>
        %expanded_67 = tensor.expand_shape %352 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %353 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_66 : tensor<8x4x?xi8>) outs(%238 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %364 = arith.extsi %in : i8 to i32
          linalg.yield %364 : i32
        } -> tensor<8x4x?xi32>
        %354 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%353, %239 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%241 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_71: i32, %out: i32):
          %364 = arith.muli %in, %in_71 : i32
          %365 = arith.addi %364, %out : i32
          linalg.yield %365 : i32
        } -> tensor<8x4x4x16xi32>
        %355 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%354, %expanded_67 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%234 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_71: f32, %out: f32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %364, %cst_8 : f32
          %366 = arith.sitofp %in : i32 to f32
          %367 = arith.mulf %366, %365 : f32
          %368 = arith.mulf %367, %32 : f32
          linalg.yield %368 : f32
        } -> tensor<8x4x4x16xf32>
        %356 = linalg.batch_matmul ins(%218, %224 : tensor<8x4x64xi32>, tensor<8x64x?xi32>) outs(%223 : tensor<8x4x?xi64>) -> tensor<8x4x?xi64>
        %357 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%356, %217 : tensor<8x4x?xi64>, tensor<8x4xf32>) outs(%219 : tensor<8x4x?xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = arith.trunci %in : i64 to i32
          %365 = arith.sitofp %364 : i32 to f32
          %366 = arith.mulf %365, %in_71 : f32
          %367 = arith.mulf %366, %cst : f32
          linalg.yield %367 : f32
        } -> tensor<8x4x?xf32>
        %collapsed_68 = tensor.collapse_shape %357 [[0, 1], [2]] : tensor<8x4x?xf32> into tensor<32x?xf32>
        %358 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%211, %collapsed_68 : tensor<i64>, tensor<32x?xf32>) outs(%229 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_71: f32, %out: f32):
          %364 = linalg.index 1 : index
          %365 = arith.index_cast %364 : index to i64
          %366 = arith.cmpi sle, %365, %in : i64
          %367 = arith.select %366, %in_71, %cst_5 : f32
          %368 = arith.maximumf %367, %out : f32
          linalg.yield %368 : f32
        } -> tensor<32xf32>
        %359 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%211, %collapsed_68, %358 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%227 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_71: f32, %in_72: f32, %out: i8):
          %364 = linalg.index 1 : index
          %365 = arith.subf %in_71, %in_72 : f32
          %366 = math.exp %365 : f32
          %367 = arith.index_cast %364 : index to i64
          %368 = arith.cmpi sle, %367, %in : i64
          %369 = arith.select %368, %366, %cst_2 : f32
          %370 = arith.mulf %369, %cst_8 : f32
          %371 = arith.cmpf une, %370, %370 : f32
          %372 = arith.select %371, %cst_2, %370 : f32
          %373 = arith.cmpf oeq, %372, %cst_3 : f32
          %374 = arith.select %373, %cst_4, %372 : f32
          %375 = arith.cmpf oeq, %374, %cst_5 : f32
          %376 = arith.select %375, %cst_6, %374 : f32
          %377 = math.roundeven %376 : f32
          %378 = arith.cmpf ult, %377, %cst_7 : f32
          %379 = arith.select %378, %cst_7, %377 : f32
          %380 = arith.cmpf ugt, %379, %cst_8 : f32
          %381 = arith.select %380, %cst_8, %379 : f32
          %382 = arith.fptosi %381 : f32 to i8
          linalg.yield %382 : i8
        } -> tensor<32x?xi8>
        %expanded_69 = tensor.expand_shape %359 [[0, 1], [2]] output_shape [8, 4, %50] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %360 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%359 : tensor<32x?xi8>) outs(%232 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %364 = arith.sitofp %in : i8 to f32
          %365 = arith.addf %364, %out : f32
          linalg.yield %365 : f32
        } -> tensor<32xf32>
        %expanded_70 = tensor.expand_shape %360 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %361 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_69 : tensor<8x4x?xi8>) outs(%238 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %364 = arith.extsi %in : i8 to i32
          linalg.yield %364 : i32
        } -> tensor<8x4x?xi32>
        %362 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%361, %239 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%241 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_71: i32, %out: i32):
          %364 = arith.muli %in, %in_71 : i32
          %365 = arith.addi %364, %out : i32
          linalg.yield %365 : i32
        } -> tensor<8x4x4x16xi32>
        %363 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%362, %expanded_70 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%234 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_71: f32, %out: f32):
          %364 = arith.divf %cst_1, %in_71 : f32
          %365 = arith.mulf %364, %cst_8 : f32
          %366 = arith.sitofp %in : i32 to f32
          %367 = arith.mulf %366, %365 : f32
          %368 = arith.mulf %367, %32 : f32
          linalg.yield %368 : f32
        } -> tensor<8x4x4x16xf32>
        iree_tensor_ext.dispatch.tensor.store %243, %43, offsets = [0, 0, 0, 0, 0], sizes = [1, 8, 4, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x4x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %251, %43, offsets = [1, 0, 0, 0, 0], sizes = [1, 8, 4, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x4x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %259, %43, offsets = [2, 0, 0, 0, 0], sizes = [1, 8, 4, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x4x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %267, %43, offsets = [3, 0, 0, 0, 0], sizes = [1, 8, 4, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x4x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %275, %43, offsets = [4, 0, 0, 0, 0], sizes = [1, 8, 4, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x4x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %283, %43, offsets = [5, 0, 0, 0, 0], sizes = [1, 8, 4, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x4x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %291, %43, offsets = [6, 0, 0, 0, 0], sizes = [1, 8, 4, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x4x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %299, %43, offsets = [7, 0, 0, 0, 0], sizes = [1, 8, 4, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x4x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %307, %43, offsets = [8, 0, 0, 0, 0], sizes = [1, 8, 4, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x4x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %315, %43, offsets = [9, 0, 0, 0, 0], sizes = [1, 8, 4, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x4x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %323, %43, offsets = [10, 0, 0, 0, 0], sizes = [1, 8, 4, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x4x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %331, %43, offsets = [11, 0, 0, 0, 0], sizes = [1, 8, 4, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x4x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %339, %43, offsets = [12, 0, 0, 0, 0], sizes = [1, 8, 4, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x4x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %347, %43, offsets = [13, 0, 0, 0, 0], sizes = [1, 8, 4, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x4x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %355, %43, offsets = [14, 0, 0, 0, 0], sizes = [1, 8, 4, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x4x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %363, %43, offsets = [15, 0, 0, 0, 0], sizes = [1, 8, 4, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<8x4x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x4x4x16xf32>>
        return
      }
    }
  }
}
