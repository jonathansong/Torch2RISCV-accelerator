hal.executable public @main$async_dispatch_13 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_13_matmul_like_8x4x4x16xD_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2, %arg3)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_13_matmul_like_8x4x4x16xD_i32() {
        %c32_i64 = arith.constant 32 : i64
        %cst = arith.constant 1.250000e-01 : f32
        %c0_i64 = arith.constant 0 : i64
        %cst_0 = arith.constant 1.000000e+00 : f32
        %cst_1 = arith.constant 0.000000e+00 : f32
        %cst_2 = arith.constant 0x7F800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0xFF800000 : f32
        %cst_5 = arith.constant -3.40282347E+38 : f32
        %cst_6 = arith.constant -1.270000e+02 : f32
        %cst_7 = arith.constant 1.270000e+02 : f32
        %c32 = arith.constant 32 : index
        %c2 = arith.constant 2 : index
        %c1 = arith.constant 1 : index
        %cst_8 = arith.constant 0.00787401571 : f32
        %c0 = arith.constant 0 : index
        %c8192 = arith.constant 8192 : index
        %c8448 = arith.constant 8448 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
        %7 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
        %8 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(8) : i32
        %9 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(9) : i32
        %10 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(10) : i32
        %11 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(11) : i32
        %12 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(12) : i32
        %13 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(13) : i32
        %14 = hal.interface.constant.load layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(14) : i32
        %15 = arith.index_castui %0 : i32 to index
        %16 = arith.index_castui %1 : i32 to index
        %17 = arith.index_castui %2 : i32 to index
        %18 = arith.index_castui %3 : i32 to index
        %19 = arith.index_castui %4 : i32 to index
        %20 = arith.index_castui %5 : i32 to index
        %21 = arith.index_castui %6 : i32 to index
        %22 = arith.extui %7 : i32 to i64
        %23 = arith.extui %8 : i32 to i64
        %24 = arith.shli %23, %c32_i64 : i64
        %25 = arith.ori %22, %24 : i64
        %26 = arith.index_castui %25 : i64 to index
        %27 = arith.extui %9 : i32 to i64
        %28 = arith.extui %10 : i32 to i64
        %29 = arith.shli %28, %c32_i64 : i64
        %30 = arith.ori %27, %29 : i64
        %31 = arith.index_castui %30 : i64 to index
        %32 = arith.extui %11 : i32 to i64
        %33 = arith.extui %12 : i32 to i64
        %34 = arith.shli %33, %c32_i64 : i64
        %35 = arith.ori %32, %34 : i64
        %36 = arith.index_castui %35 : i64 to index
        %37 = arith.bitcast %13 : i32 to f32
        %38 = arith.index_castui %14 : i32 to index
        %39:11 = util.assume.int 
            %15[<umin = 8768, umax = 8768, udiv = 8768>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 8704, umax = 8704, udiv = 8704>], 
            %16[<umin = 8704, umax = 8704, udiv = 8704>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>], 
            %17[<umin = 385024, umax = 385024, udiv = 385024>, <umin = 360448, umax = 360448, udiv = 360448>, <umin = 335872, umax = 335872, udiv = 335872>, <umin = 311296, umax = 311296, udiv = 311296>, <umin = 286720, umax = 286720, udiv = 286720>, <umin = 262144, umax = 262144, udiv = 262144>, <umin = 237568, umax = 237568, udiv = 237568>, <umin = 212992, umax = 212992, udiv = 212992>, <umin = 188416, umax = 188416, udiv = 188416>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 139264, umax = 139264, udiv = 139264>, <umin = 114688, umax = 114688, udiv = 114688>, <umin = 90112, umax = 90112, udiv = 90112>, <umin = 65536, umax = 65536, udiv = 65536>, <umin = 40960, umax = 40960, udiv = 40960>, <umin = 16384, umax = 16384, udiv = 16384>], 
            %18[<umin = 3975168, umax = 3975168, udiv = 3975168>, <umin = 3966976, umax = 3966976, udiv = 3966976>, <umin = 3958784, umax = 3958784, udiv = 3958784>, <umin = 3950592, umax = 3950592, udiv = 3950592>, <umin = 3942400, umax = 3942400, udiv = 3942400>, <umin = 3934208, umax = 3934208, udiv = 3934208>, <umin = 3926016, umax = 3926016, udiv = 3926016>, <umin = 3917824, umax = 3917824, udiv = 3917824>, <umin = 3909632, umax = 3909632, udiv = 3909632>, <umin = 3901440, umax = 3901440, udiv = 3901440>, <umin = 3893248, umax = 3893248, udiv = 3893248>, <umin = 3885056, umax = 3885056, udiv = 3885056>, <umin = 3876864, umax = 3876864, udiv = 3876864>, <umin = 3868672, umax = 3868672, udiv = 3868672>, <umin = 3860480, umax = 3860480, udiv = 3860480>, <umin = 3852288, umax = 3852288, udiv = 3852288>], 
            %19[<umin = 16777216, umax = 16777216, udiv = 16777216>, <umin = 17833984, umax = 17833984, udiv = 17833984>, <umin = 18890752, umax = 18890752, udiv = 18890752>, <umin = 19947520, umax = 19947520, udiv = 19947520>, <umin = 21004288, umax = 21004288, udiv = 21004288>, <umin = 22061056, umax = 22061056, udiv = 22061056>, <umin = 23117824, umax = 23117824, udiv = 23117824>, <umin = 24174592, umax = 24174592, udiv = 24174592>, <umin = 25231360, umax = 25231360, udiv = 25231360>, <umin = 26288128, umax = 26288128, udiv = 26288128>, <umin = 27344896, umax = 27344896, udiv = 27344896>, <umin = 28401664, umax = 28401664, udiv = 28401664>, <umin = 29458432, umax = 29458432, udiv = 29458432>, <umin = 30515200, umax = 30515200, udiv = 30515200>, <umin = 31571968, umax = 31571968, udiv = 31571968>, <umin = 32628736, umax = 32628736, udiv = 32628736>], 
            %20[<umin = 16960, umax = 16960, udiv = 16960>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>], 
            %21[<umin = 17024, umax = 17024, udiv = 17024>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>], 
            %26<umin = 0, umax = 9007199254740991>, 
            %31<umin = 0, umax = 9007199254740991>, 
            %36<umin = 0, umax = 9007199254740991>, 
            %38[<umin = 0, umax = 0>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 4096, umax = 4096, udiv = 4096>, <umin = 6144, umax = 6144, udiv = 6144>, <umin = 8192, umax = 8192, udiv = 8192>, <umin = 10240, umax = 10240, udiv = 10240>, <umin = 12288, umax = 12288, udiv = 12288>, <umin = 14336, umax = 14336, udiv = 14336>, <umin = 16384, umax = 16384, udiv = 16384>, <umin = 18432, umax = 18432, udiv = 18432>, <umin = 20480, umax = 20480, udiv = 20480>, <umin = 22528, umax = 22528, udiv = 22528>, <umin = 24576, umax = 24576, udiv = 24576>, <umin = 26624, umax = 26624, udiv = 26624>, <umin = 28672, umax = 28672, udiv = 28672>, <umin = 30720, umax = 30720, udiv = 30720>]
          : index, index, index, index, index, index, index, index, index, index, index
        %40 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%39#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xi32>>
        %41 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%39#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xf32>>
        %42 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%39#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %43 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c8192) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %44 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c8448) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %45 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%39#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>>
        %46 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32768x8x64xi8>>
        %47 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>>
        %48 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%39#4) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x2064x16xi8>>
        %49 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%39#5) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %50 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%39#6) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048xi8>>
        %51 = iree_tensor_ext.dispatch.workload.ordinal %39#7, 0 : index
        %52 = iree_tensor_ext.dispatch.workload.ordinal %39#8, 1 : index
        %53 = iree_tensor_ext.dispatch.workload.ordinal %39#9, 2 : index
        %54 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [0], sizes = [2048], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xi32>> -> tensor<2048xi32>
        %55 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [0], sizes = [2048], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xf32>> -> tensor<2048xf32>
        %56 = iree_tensor_ext.dispatch.tensor.load %42, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %57 = iree_tensor_ext.dispatch.tensor.load %43, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %58 = iree_tensor_ext.dispatch.tensor.load %44, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %59 = iree_tensor_ext.dispatch.tensor.load %45, offsets = [0, 0], sizes = [32, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>> -> tensor<32x64xf32>
        %60 = iree_tensor_ext.dispatch.tensor.load %47, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>> -> tensor<i64>
        %61 = util.assume.int %51<umin = 0, umax = 2048> : index
        %62 = util.assume.int %52<umin = 0, umax = 2048> : index
        %63 = util.assume.int %53<umin = 0, umax = 2048> : index
        %64 = tensor.empty() : tensor<2048xf32>
        %65 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%54, %55, %56 : tensor<2048xi32>, tensor<2048xf32>, tensor<f32>) outs(%64 : tensor<2048xf32>) {
        ^bb0(%in: i32, %in_16: f32, %in_17: f32, %out: f32):
          %103 = arith.sitofp %in : i32 to f32
          %104 = arith.mulf %103, %in_16 : f32
          %105 = arith.mulf %in_17, %cst_8 : f32
          %106 = arith.mulf %104, %105 : f32
          linalg.yield %106 : f32
        } -> tensor<2048xf32>
        %expanded = tensor.expand_shape %65 [[0, 1, 2, 3, 4, 5]] output_shape [1, 32, 1, 32, 2, 1] : tensor<2048xf32> into tensor<1x32x1x32x2x1xf32>
        %66 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%64 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %103 = linalg.index 0 : index
          %104 = arith.remsi %103, %c2 : index
          %105 = arith.divsi %103, %c2 : index
          %106 = arith.remsi %105, %c32 : index
          %107 = arith.divsi %105, %c32 : index
          %108 = arith.remsi %107, %c32 : index
          %109 = arith.subi %c1, %104 : index
          %extracted = tensor.extract %expanded[%c0, %108, %c0, %106, %109, %c0] : tensor<1x32x1x32x2x1xf32>
          %110 = arith.negf %extracted : f32
          %111 = arith.cmpi eq, %109, %c1 : index
          %112 = arith.select %111, %110, %extracted : f32
          linalg.yield %112 : f32
        } -> tensor<2048xf32>
        %expanded_9 = tensor.expand_shape %66 [[0, 1]] output_shape [32, 64] : tensor<2048xf32> into tensor<32x64xf32>
        %expanded_10 = tensor.expand_shape %65 [[0, 1]] output_shape [32, 64] : tensor<2048xf32> into tensor<32x64xf32>
        %67 = tensor.empty() : tensor<32xf32>
        %68 = linalg.fill ins(%cst_4 : f32) outs(%67 : tensor<32xf32>) -> tensor<32xf32>
        %69 = tensor.empty() : tensor<32x64xf32>
        %70 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%expanded_10, %57, %expanded_9, %58, %59 : tensor<32x64xf32>, tensor<64xf32>, tensor<32x64xf32>, tensor<64xf32>, tensor<32x64xf32>) outs(%69 : tensor<32x64xf32>) {
        ^bb0(%in: f32, %in_16: f32, %in_17: f32, %in_18: f32, %in_19: f32, %out: f32):
          %103 = arith.mulf %in_17, %in_18 : f32
          %104 = arith.mulf %in, %in_16 : f32
          %105 = arith.addf %104, %103 : f32
          %106 = arith.mulf %105, %in_19 : f32
          linalg.yield %106 : f32
        } -> tensor<32x64xf32>
        %71 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%70 : tensor<32x64xf32>) outs(%68 : tensor<32xf32>) {
        ^bb0(%in: f32, %out: f32):
          %103 = math.absf %in : f32
          %104 = arith.maximumf %103, %out : f32
          linalg.yield %104 : f32
        } -> tensor<32xf32>
        %72 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%71 : tensor<32xf32>) outs(%67 : tensor<32xf32>) {
        ^bb0(%in: f32, %out: f32):
          %103 = arith.mulf %in, %cst_8 : f32
          linalg.yield %103 : f32
        } -> tensor<32xf32>
        %73 = tensor.empty() : tensor<32x64xi32>
        %74 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%70, %72 : tensor<32x64xf32>, tensor<32xf32>) outs(%73 : tensor<32x64xi32>) {
        ^bb0(%in: f32, %in_16: f32, %out: i32):
          %103 = arith.divf %cst_0, %in_16 : f32
          %104 = arith.mulf %in, %103 : f32
          %105 = arith.cmpf une, %104, %104 : f32
          %106 = arith.select %105, %cst_1, %104 : f32
          %107 = arith.cmpf oeq, %106, %cst_2 : f32
          %108 = arith.select %107, %cst_3, %106 : f32
          %109 = arith.cmpf oeq, %108, %cst_4 : f32
          %110 = arith.select %109, %cst_5, %108 : f32
          %111 = math.roundeven %110 : f32
          %112 = arith.cmpf ult, %111, %cst_6 : f32
          %113 = arith.select %112, %cst_6, %111 : f32
          %114 = arith.cmpf ugt, %113, %cst_7 : f32
          %115 = arith.select %114, %cst_7, %113 : f32
          %116 = arith.fptosi %115 : f32 to i8
          %117 = arith.extsi %116 : i8 to i32
          linalg.yield %117 : i32
        } -> tensor<32x64xi32>
        %expanded_11 = tensor.expand_shape %72 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %expanded_12 = tensor.expand_shape %74 [[0, 1], [2]] output_shape [8, 4, 64] : tensor<32x64xi32> into tensor<8x4x64xi32>
        %75 = tensor.empty(%61) : tensor<8x4x?xf32>
        %76 = tensor.empty(%61) : tensor<8x4x?xi64>
        %77 = tensor.empty(%61) : tensor<8x64x?xi32>
        %78 = iree_tensor_ext.dispatch.tensor.load %46, offsets = [%39#10, 0, 0], sizes = [%61, 8, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32768x8x64xi8>> -> tensor<?x8x64xi8>
        %79 = linalg.fill ins(%c0_i64 : i64) outs(%76 : tensor<8x4x?xi64>) -> tensor<8x4x?xi64>
        %80 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%78 : tensor<?x8x64xi8>) outs(%77 : tensor<8x64x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %103 = arith.extsi %in : i8 to i32
          linalg.yield %103 : i32
        } -> tensor<8x64x?xi32>
        %81 = linalg.batch_matmul ins(%expanded_12, %80 : tensor<8x4x64xi32>, tensor<8x64x?xi32>) outs(%79 : tensor<8x4x?xi64>) -> tensor<8x4x?xi64>
        %82 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%81, %expanded_11 : tensor<8x4x?xi64>, tensor<8x4xf32>) outs(%75 : tensor<8x4x?xf32>) {
        ^bb0(%in: i64, %in_16: f32, %out: f32):
          %103 = arith.trunci %in : i64 to i32
          %104 = arith.sitofp %103 : i32 to f32
          %105 = arith.mulf %104, %in_16 : f32
          %106 = arith.mulf %105, %cst : f32
          linalg.yield %106 : f32
        } -> tensor<8x4x?xf32>
        %collapsed = tensor.collapse_shape %82 [[0, 1], [2]] : tensor<8x4x?xf32> into tensor<32x?xf32>
        %83 = tensor.empty(%62) : tensor<32x?xi8>
        %84 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%60, %collapsed : tensor<i64>, tensor<32x?xf32>) outs(%68 : tensor<32xf32>) {
        ^bb0(%in: i64, %in_16: f32, %out: f32):
          %103 = linalg.index 1 : index
          %104 = arith.index_cast %103 : index to i64
          %105 = arith.cmpi sle, %104, %in : i64
          %106 = arith.select %105, %in_16, %cst_4 : f32
          %107 = arith.maximumf %106, %out : f32
          linalg.yield %107 : f32
        } -> tensor<32xf32>
        %85 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%60, %collapsed, %84 : tensor<i64>, tensor<32x?xf32>, tensor<32xf32>) outs(%83 : tensor<32x?xi8>) {
        ^bb0(%in: i64, %in_16: f32, %in_17: f32, %out: i8):
          %103 = linalg.index 1 : index
          %104 = arith.subf %in_16, %in_17 : f32
          %105 = math.exp %104 : f32
          %106 = arith.index_cast %103 : index to i64
          %107 = arith.cmpi sle, %106, %in : i64
          %108 = arith.select %107, %105, %cst_1 : f32
          %109 = arith.mulf %108, %cst_7 : f32
          %110 = arith.cmpf une, %109, %109 : f32
          %111 = arith.select %110, %cst_1, %109 : f32
          %112 = arith.cmpf oeq, %111, %cst_2 : f32
          %113 = arith.select %112, %cst_3, %111 : f32
          %114 = arith.cmpf oeq, %113, %cst_4 : f32
          %115 = arith.select %114, %cst_5, %113 : f32
          %116 = math.roundeven %115 : f32
          %117 = arith.cmpf ult, %116, %cst_6 : f32
          %118 = arith.select %117, %cst_6, %116 : f32
          %119 = arith.cmpf ugt, %118, %cst_7 : f32
          %120 = arith.select %119, %cst_7, %118 : f32
          %121 = arith.fptosi %120 : f32 to i8
          linalg.yield %121 : i8
        } -> tensor<32x?xi8>
        %expanded_13 = tensor.expand_shape %85 [[0, 1], [2]] output_shape [8, 4, %61] : tensor<32x?xi8> into tensor<8x4x?xi8>
        %86 = linalg.fill ins(%cst_1 : f32) outs(%67 : tensor<32xf32>) -> tensor<32xf32>
        %87 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%85 : tensor<32x?xi8>) outs(%86 : tensor<32xf32>) {
        ^bb0(%in: i8, %out: f32):
          %103 = arith.sitofp %in : i8 to f32
          %104 = arith.addf %103, %out : f32
          linalg.yield %104 : f32
        } -> tensor<32xf32>
        %expanded_14 = tensor.expand_shape %87 [[0, 1]] output_shape [8, 4] : tensor<32xf32> into tensor<8x4xf32>
        %88 = tensor.empty() : tensor<8x4x4x16xf32>
        %89 = tensor.empty() : tensor<8x4x4x16xi32>
        %90 = tensor.empty(%63) : tensor<8x4x?x16xi32>
        %91 = iree_tensor_ext.dispatch.tensor.load %48, offsets = [0, 0, 0, 0], sizes = [8, 4, %63, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x2064x16xi8>> -> tensor<8x4x?x16xi8>
        %92 = tensor.empty(%62) : tensor<8x4x?xi32>
        %93 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%91 : tensor<8x4x?x16xi8>) outs(%90 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %103 = arith.extsi %in : i8 to i32
          linalg.yield %103 : i32
        } -> tensor<8x4x?x16xi32>
        %94 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_13 : tensor<8x4x?xi8>) outs(%92 : tensor<8x4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %103 = arith.extsi %in : i8 to i32
          linalg.yield %103 : i32
        } -> tensor<8x4x?xi32>
        %95 = linalg.fill ins(%c0_i32 : i32) outs(%89 : tensor<8x4x4x16xi32>) -> tensor<8x4x4x16xi32>
        %96 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%94, %93 : tensor<8x4x?xi32>, tensor<8x4x?x16xi32>) outs(%95 : tensor<8x4x4x16xi32>) {
        ^bb0(%in: i32, %in_16: i32, %out: i32):
          %103 = arith.muli %in, %in_16 : i32
          %104 = arith.addi %103, %out : i32
          linalg.yield %104 : i32
        } -> tensor<8x4x4x16xi32>
        %97 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%96, %expanded_14 : tensor<8x4x4x16xi32>, tensor<8x4xf32>) outs(%88 : tensor<8x4x4x16xf32>) {
        ^bb0(%in: i32, %in_16: f32, %out: f32):
          %103 = arith.divf %cst_0, %in_16 : f32
          %104 = arith.mulf %103, %cst_7 : f32
          %105 = arith.sitofp %in : i32 to f32
          %106 = arith.mulf %105, %104 : f32
          %107 = arith.mulf %106, %37 : f32
          linalg.yield %107 : f32
        } -> tensor<8x4x4x16xf32>
        %collapsed_15 = tensor.collapse_shape %97 [[0, 1, 2, 3]] : tensor<8x4x4x16xf32> into tensor<2048xf32>
        %98 = tensor.empty() : tensor<f32>
        %99 = linalg.fill ins(%cst_4 : f32) outs(%98 : tensor<f32>) -> tensor<f32>
        %100 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%collapsed_15 : tensor<2048xf32>) outs(%99 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %103 = math.absf %in : f32
          %104 = arith.maximumf %103, %out : f32
          linalg.yield %104 : f32
        } -> tensor<f32>
        %101 = tensor.empty() : tensor<2048xi8>
        %102 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed_15, %100 : tensor<2048xf32>, tensor<f32>) outs(%101 : tensor<2048xi8>) {
        ^bb0(%in: f32, %in_16: f32, %out: i8):
          %103 = arith.mulf %in_16, %cst_8 : f32
          %104 = arith.divf %cst_0, %103 : f32
          %105 = arith.mulf %in, %104 : f32
          %106 = arith.cmpf une, %105, %105 : f32
          %107 = arith.select %106, %cst_1, %105 : f32
          %108 = arith.cmpf oeq, %107, %cst_2 : f32
          %109 = arith.select %108, %cst_3, %107 : f32
          %110 = arith.cmpf oeq, %109, %cst_4 : f32
          %111 = arith.select %110, %cst_5, %109 : f32
          %112 = math.roundeven %111 : f32
          %113 = arith.cmpf ult, %112, %cst_6 : f32
          %114 = arith.select %113, %cst_6, %112 : f32
          %115 = arith.cmpf ugt, %114, %cst_7 : f32
          %116 = arith.select %115, %cst_7, %114 : f32
          %117 = arith.fptosi %116 : f32 to i8
          linalg.yield %117 : i8
        } -> tensor<2048xi8>
        iree_tensor_ext.dispatch.tensor.store %100, %49, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        iree_tensor_ext.dispatch.tensor.store %102, %50, offsets = [0], sizes = [2048], strides = [1] : tensor<2048xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048xi8>>
        return
      }
    }
  }
}
