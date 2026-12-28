hal.executable public @main$async_dispatch_13 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_13_matmul_like_8x2x4x16xD_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2, %arg3)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_13_matmul_like_8x2x4x16xD_i32() {
        %c32_i64 = arith.constant 32 : i64
        %cst = arith.constant 1.562500e-02 : f32
        %c0_i64 = arith.constant 0 : i64
        %cst_0 = arith.constant 1.000000e+00 : f32
        %cst_1 = arith.constant 0.000000e+00 : f32
        %cst_2 = arith.constant 0x7F800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0xFF800000 : f32
        %cst_5 = arith.constant -3.40282347E+38 : f32
        %cst_6 = arith.constant -1.270000e+02 : f32
        %cst_7 = arith.constant 1.270000e+02 : f32
        %c16 = arith.constant 16 : index
        %c32 = arith.constant 32 : index
        %c2 = arith.constant 2 : index
        %c1 = arith.constant 1 : index
        %cst_8 = arith.constant 0.00787401571 : f32
        %c0 = arith.constant 0 : index
        %c4672 = arith.constant 4672 : index
        %c4608 = arith.constant 4608 : index
        %c4096 = arith.constant 4096 : index
        %c4352 = arith.constant 4352 : index
        %c8768 = arith.constant 8768 : index
        %c8832 = arith.constant 8832 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = hal.interface.constant.load layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
        %7 = hal.interface.constant.load layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
        %8 = hal.interface.constant.load layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(8) : i32
        %9 = hal.interface.constant.load layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(9) : i32
        %10 = hal.interface.constant.load layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(10) : i32
        %11 = arith.index_castui %0 : i32 to index
        %12 = arith.index_castui %1 : i32 to index
        %13 = arith.index_castui %2 : i32 to index
        %14 = arith.extui %3 : i32 to i64
        %15 = arith.extui %4 : i32 to i64
        %16 = arith.shli %15, %c32_i64 : i64
        %17 = arith.ori %14, %16 : i64
        %18 = arith.index_castui %17 : i64 to index
        %19 = arith.extui %5 : i32 to i64
        %20 = arith.extui %6 : i32 to i64
        %21 = arith.shli %20, %c32_i64 : i64
        %22 = arith.ori %19, %21 : i64
        %23 = arith.index_castui %22 : i64 to index
        %24 = arith.extui %7 : i32 to i64
        %25 = arith.extui %8 : i32 to i64
        %26 = arith.shli %25, %c32_i64 : i64
        %27 = arith.ori %24, %26 : i64
        %28 = arith.index_castui %27 : i64 to index
        %29 = arith.bitcast %9 : i32 to f32
        %30 = arith.index_castui %10 : i32 to index
        %31:7 = util.assume.int 
            %11[<umin = 293888, umax = 293888, udiv = 293888>, <umin = 281472, umax = 281472, udiv = 281472>, <umin = 269056, umax = 269056, udiv = 269056>, <umin = 256640, umax = 256640, udiv = 256640>, <umin = 244224, umax = 244224, udiv = 244224>, <umin = 231808, umax = 231808, udiv = 231808>, <umin = 219392, umax = 219392, udiv = 219392>, <umin = 206976, umax = 206976, udiv = 206976>, <umin = 194560, umax = 194560, udiv = 194560>, <umin = 182144, umax = 182144, udiv = 182144>, <umin = 169728, umax = 169728, udiv = 169728>, <umin = 157312, umax = 157312, udiv = 157312>, <umin = 144896, umax = 144896, udiv = 144896>, <umin = 132480, umax = 132480, udiv = 132480>, <umin = 120064, umax = 120064, udiv = 120064>, <umin = 107648, umax = 107648, udiv = 107648>, <umin = 95232, umax = 95232, udiv = 95232>, <umin = 82816, umax = 82816, udiv = 82816>, <umin = 70400, umax = 70400, udiv = 70400>, <umin = 57984, umax = 57984, udiv = 57984>, <umin = 45568, umax = 45568, udiv = 45568>, <umin = 33152, umax = 33152, udiv = 33152>, <umin = 20736, umax = 20736, udiv = 20736>, <umin = 8320, umax = 8320, udiv = 8320>], 
            %12[<umin = 8373248, umax = 8373248, udiv = 8373248>, <umin = 8367104, umax = 8367104, udiv = 8367104>, <umin = 8360960, umax = 8360960, udiv = 8360960>, <umin = 8354816, umax = 8354816, udiv = 8354816>, <umin = 8348672, umax = 8348672, udiv = 8348672>, <umin = 8342528, umax = 8342528, udiv = 8342528>, <umin = 8336384, umax = 8336384, udiv = 8336384>, <umin = 8330240, umax = 8330240, udiv = 8330240>, <umin = 8324096, umax = 8324096, udiv = 8324096>, <umin = 8317952, umax = 8317952, udiv = 8317952>, <umin = 8311808, umax = 8311808, udiv = 8311808>, <umin = 8305664, umax = 8305664, udiv = 8305664>, <umin = 8299520, umax = 8299520, udiv = 8299520>, <umin = 8293376, umax = 8293376, udiv = 8293376>, <umin = 8287232, umax = 8287232, udiv = 8287232>, <umin = 8281088, umax = 8281088, udiv = 8281088>, <umin = 8274944, umax = 8274944, udiv = 8274944>, <umin = 8268800, umax = 8268800, udiv = 8268800>, <umin = 8262656, umax = 8262656, udiv = 8262656>, <umin = 8256512, umax = 8256512, udiv = 8256512>, <umin = 8250368, umax = 8250368, udiv = 8250368>, <umin = 8244224, umax = 8244224, udiv = 8244224>, <umin = 8238080, umax = 8238080, udiv = 8238080>, <umin = 8231936, umax = 8231936, udiv = 8231936>], 
            %13[<umin = 25165824, umax = 25165824, udiv = 25165824>, <umin = 26222592, umax = 26222592, udiv = 26222592>, <umin = 27279360, umax = 27279360, udiv = 27279360>, <umin = 28336128, umax = 28336128, udiv = 28336128>, <umin = 29392896, umax = 29392896, udiv = 29392896>, <umin = 30449664, umax = 30449664, udiv = 30449664>, <umin = 31506432, umax = 31506432, udiv = 31506432>, <umin = 32563200, umax = 32563200, udiv = 32563200>, <umin = 33619968, umax = 33619968, udiv = 33619968>, <umin = 34676736, umax = 34676736, udiv = 34676736>, <umin = 35733504, umax = 35733504, udiv = 35733504>, <umin = 36790272, umax = 36790272, udiv = 36790272>, <umin = 37847040, umax = 37847040, udiv = 37847040>, <umin = 38903808, umax = 38903808, udiv = 38903808>, <umin = 39960576, umax = 39960576, udiv = 39960576>, <umin = 41017344, umax = 41017344, udiv = 41017344>, <umin = 42074112, umax = 42074112, udiv = 42074112>, <umin = 43130880, umax = 43130880, udiv = 43130880>, <umin = 44187648, umax = 44187648, udiv = 44187648>, <umin = 45244416, umax = 45244416, udiv = 45244416>, <umin = 46301184, umax = 46301184, udiv = 46301184>, <umin = 47357952, umax = 47357952, udiv = 47357952>, <umin = 48414720, umax = 48414720, udiv = 48414720>, <umin = 49471488, umax = 49471488, udiv = 49471488>], 
            %18<umin = 0, umax = 9007199254740991>, 
            %23<umin = 0, umax = 9007199254740991>, 
            %28<umin = 0, umax = 9007199254740991>, 
            %30[<umin = 0, umax = 0>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 4096, umax = 4096, udiv = 4096>, <umin = 6144, umax = 6144, udiv = 6144>, <umin = 8192, umax = 8192, udiv = 8192>, <umin = 10240, umax = 10240, udiv = 10240>, <umin = 12288, umax = 12288, udiv = 12288>, <umin = 14336, umax = 14336, udiv = 14336>, <umin = 16384, umax = 16384, udiv = 16384>, <umin = 18432, umax = 18432, udiv = 18432>, <umin = 20480, umax = 20480, udiv = 20480>, <umin = 22528, umax = 22528, udiv = 22528>, <umin = 24576, umax = 24576, udiv = 24576>, <umin = 26624, umax = 26624, udiv = 26624>, <umin = 28672, umax = 28672, udiv = 28672>, <umin = 30720, umax = 30720, udiv = 30720>, <umin = 32768, umax = 32768, udiv = 32768>, <umin = 34816, umax = 34816, udiv = 34816>, <umin = 36864, umax = 36864, udiv = 36864>, <umin = 38912, umax = 38912, udiv = 38912>, <umin = 40960, umax = 40960, udiv = 40960>, <umin = 43008, umax = 43008, udiv = 43008>, <umin = 45056, umax = 45056, udiv = 45056>, <umin = 47104, umax = 47104, udiv = 47104>]
          : index, index, index, index, index, index, index
        %32 = hal.interface.binding.subspan layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4672) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi32>>
        %33 = hal.interface.binding.subspan layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%31#0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>>
        %34 = hal.interface.binding.subspan layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4608) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %35 = hal.interface.binding.subspan layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4096) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %36 = hal.interface.binding.subspan layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4352) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %37 = hal.interface.binding.subspan layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%31#1) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf32>>
        %38 = hal.interface.binding.subspan layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<49152x8x64xi8>>
        %39 = hal.interface.binding.subspan layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>>
        %40 = hal.interface.binding.subspan layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%31#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x2064x16xi8>>
        %41 = hal.interface.binding.subspan layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%c8768) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %42 = hal.interface.binding.subspan layout(<constants = 11, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%c8832) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xi8>>
        %43 = iree_tensor_ext.dispatch.workload.ordinal %31#3, 0 : index
        %44 = iree_tensor_ext.dispatch.workload.ordinal %31#4, 1 : index
        %45 = iree_tensor_ext.dispatch.workload.ordinal %31#5, 2 : index
        %46 = iree_tensor_ext.dispatch.tensor.load %32, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xi32>> -> tensor<1024xi32>
        %47 = iree_tensor_ext.dispatch.tensor.load %33, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>> -> tensor<1024xf32>
        %48 = iree_tensor_ext.dispatch.tensor.load %34, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %49 = iree_tensor_ext.dispatch.tensor.load %35, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %50 = iree_tensor_ext.dispatch.tensor.load %36, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %51 = iree_tensor_ext.dispatch.tensor.load %37, offsets = [0, 0], sizes = [16, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf32>> -> tensor<16x64xf32>
        %52 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>> -> tensor<i64>
        %53 = util.assume.int %43<umin = 0, umax = 2048> : index
        %54 = util.assume.int %44<umin = 0, umax = 2048> : index
        %55 = util.assume.int %45<umin = 0, umax = 2048> : index
        %56 = tensor.empty() : tensor<1024xf32>
        %57 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%46, %47, %48 : tensor<1024xi32>, tensor<1024xf32>, tensor<f32>) outs(%56 : tensor<1024xf32>) {
        ^bb0(%in: i32, %in_16: f32, %in_17: f32, %out: f32):
          %95 = arith.sitofp %in : i32 to f32
          %96 = arith.mulf %95, %in_16 : f32
          %97 = arith.mulf %in_17, %cst_8 : f32
          %98 = arith.mulf %96, %97 : f32
          linalg.yield %98 : f32
        } -> tensor<1024xf32>
        %expanded = tensor.expand_shape %57 [[0, 1, 2, 3, 4, 5]] output_shape [1, 16, 1, 32, 2, 1] : tensor<1024xf32> into tensor<1x16x1x32x2x1xf32>
        %58 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%56 : tensor<1024xf32>) {
        ^bb0(%out: f32):
          %95 = linalg.index 0 : index
          %96 = arith.remsi %95, %c2 : index
          %97 = arith.divsi %95, %c2 : index
          %98 = arith.remsi %97, %c32 : index
          %99 = arith.divsi %97, %c32 : index
          %100 = arith.remsi %99, %c16 : index
          %101 = arith.subi %c1, %96 : index
          %extracted = tensor.extract %expanded[%c0, %100, %c0, %98, %101, %c0] : tensor<1x16x1x32x2x1xf32>
          %102 = arith.negf %extracted : f32
          %103 = arith.cmpi eq, %101, %c1 : index
          %104 = arith.select %103, %102, %extracted : f32
          linalg.yield %104 : f32
        } -> tensor<1024xf32>
        %expanded_9 = tensor.expand_shape %58 [[0, 1]] output_shape [16, 64] : tensor<1024xf32> into tensor<16x64xf32>
        %expanded_10 = tensor.expand_shape %57 [[0, 1]] output_shape [16, 64] : tensor<1024xf32> into tensor<16x64xf32>
        %59 = tensor.empty() : tensor<16xf32>
        %60 = linalg.fill ins(%cst_4 : f32) outs(%59 : tensor<16xf32>) -> tensor<16xf32>
        %61 = tensor.empty() : tensor<16x64xf32>
        %62 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%expanded_10, %49, %expanded_9, %50, %51 : tensor<16x64xf32>, tensor<64xf32>, tensor<16x64xf32>, tensor<64xf32>, tensor<16x64xf32>) outs(%61 : tensor<16x64xf32>) {
        ^bb0(%in: f32, %in_16: f32, %in_17: f32, %in_18: f32, %in_19: f32, %out: f32):
          %95 = arith.mulf %in_17, %in_18 : f32
          %96 = arith.mulf %in, %in_16 : f32
          %97 = arith.addf %96, %95 : f32
          %98 = arith.mulf %97, %in_19 : f32
          linalg.yield %98 : f32
        } -> tensor<16x64xf32>
        %63 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%62 : tensor<16x64xf32>) outs(%60 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %95 = math.absf %in : f32
          %96 = arith.maximumf %95, %out : f32
          linalg.yield %96 : f32
        } -> tensor<16xf32>
        %64 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%63 : tensor<16xf32>) outs(%59 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %95 = arith.mulf %in, %cst_8 : f32
          linalg.yield %95 : f32
        } -> tensor<16xf32>
        %65 = tensor.empty() : tensor<16x64xi32>
        %66 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%62, %64 : tensor<16x64xf32>, tensor<16xf32>) outs(%65 : tensor<16x64xi32>) {
        ^bb0(%in: f32, %in_16: f32, %out: i32):
          %95 = arith.divf %cst_0, %in_16 : f32
          %96 = arith.mulf %in, %95 : f32
          %97 = arith.cmpf une, %96, %96 : f32
          %98 = arith.select %97, %cst_1, %96 : f32
          %99 = arith.cmpf oeq, %98, %cst_2 : f32
          %100 = arith.select %99, %cst_3, %98 : f32
          %101 = arith.cmpf oeq, %100, %cst_4 : f32
          %102 = arith.select %101, %cst_5, %100 : f32
          %103 = math.roundeven %102 : f32
          %104 = arith.cmpf ult, %103, %cst_6 : f32
          %105 = arith.select %104, %cst_6, %103 : f32
          %106 = arith.cmpf ugt, %105, %cst_7 : f32
          %107 = arith.select %106, %cst_7, %105 : f32
          %108 = arith.fptosi %107 : f32 to i8
          %109 = arith.extsi %108 : i8 to i32
          linalg.yield %109 : i32
        } -> tensor<16x64xi32>
        %expanded_11 = tensor.expand_shape %64 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %expanded_12 = tensor.expand_shape %66 [[0, 1], [2]] output_shape [8, 2, 64] : tensor<16x64xi32> into tensor<8x2x64xi32>
        %67 = tensor.empty(%53) : tensor<8x2x?xf32>
        %68 = tensor.empty(%53) : tensor<8x2x?xi64>
        %69 = tensor.empty(%53) : tensor<8x64x?xi32>
        %70 = iree_tensor_ext.dispatch.tensor.load %38, offsets = [%31#6, 0, 0], sizes = [%53, 8, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<49152x8x64xi8>> -> tensor<?x8x64xi8>
        %71 = linalg.fill ins(%c0_i64 : i64) outs(%68 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %72 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%70 : tensor<?x8x64xi8>) outs(%69 : tensor<8x64x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %95 = arith.extsi %in : i8 to i32
          linalg.yield %95 : i32
        } -> tensor<8x64x?xi32>
        %73 = linalg.batch_matmul ins(%expanded_12, %72 : tensor<8x2x64xi32>, tensor<8x64x?xi32>) outs(%71 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %74 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%73, %expanded_11 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%67 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_16: f32, %out: f32):
          %95 = arith.trunci %in : i64 to i32
          %96 = arith.sitofp %95 : i32 to f32
          %97 = arith.mulf %96, %in_16 : f32
          %98 = arith.mulf %97, %cst : f32
          linalg.yield %98 : f32
        } -> tensor<8x2x?xf32>
        %collapsed = tensor.collapse_shape %74 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %75 = tensor.empty(%54) : tensor<16x?xi8>
        %76 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%52, %collapsed : tensor<i64>, tensor<16x?xf32>) outs(%60 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_16: f32, %out: f32):
          %95 = linalg.index 1 : index
          %96 = arith.index_cast %95 : index to i64
          %97 = arith.cmpi sle, %96, %in : i64
          %98 = arith.select %97, %in_16, %cst_4 : f32
          %99 = arith.maximumf %98, %out : f32
          linalg.yield %99 : f32
        } -> tensor<16xf32>
        %77 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%52, %collapsed, %76 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%75 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_16: f32, %in_17: f32, %out: i8):
          %95 = linalg.index 1 : index
          %96 = arith.subf %in_16, %in_17 : f32
          %97 = math.exp %96 : f32
          %98 = arith.index_cast %95 : index to i64
          %99 = arith.cmpi sle, %98, %in : i64
          %100 = arith.select %99, %97, %cst_1 : f32
          %101 = arith.mulf %100, %cst_7 : f32
          %102 = arith.cmpf une, %101, %101 : f32
          %103 = arith.select %102, %cst_1, %101 : f32
          %104 = arith.cmpf oeq, %103, %cst_2 : f32
          %105 = arith.select %104, %cst_3, %103 : f32
          %106 = arith.cmpf oeq, %105, %cst_4 : f32
          %107 = arith.select %106, %cst_5, %105 : f32
          %108 = math.roundeven %107 : f32
          %109 = arith.cmpf ult, %108, %cst_6 : f32
          %110 = arith.select %109, %cst_6, %108 : f32
          %111 = arith.cmpf ugt, %110, %cst_7 : f32
          %112 = arith.select %111, %cst_7, %110 : f32
          %113 = arith.fptosi %112 : f32 to i8
          linalg.yield %113 : i8
        } -> tensor<16x?xi8>
        %expanded_13 = tensor.expand_shape %77 [[0, 1], [2]] output_shape [8, 2, %53] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %78 = linalg.fill ins(%cst_1 : f32) outs(%59 : tensor<16xf32>) -> tensor<16xf32>
        %79 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%77 : tensor<16x?xi8>) outs(%78 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %95 = arith.sitofp %in : i8 to f32
          %96 = arith.addf %95, %out : f32
          linalg.yield %96 : f32
        } -> tensor<16xf32>
        %expanded_14 = tensor.expand_shape %79 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %80 = tensor.empty() : tensor<8x2x4x16xf32>
        %81 = tensor.empty() : tensor<8x2x4x16xi32>
        %82 = tensor.empty(%55) : tensor<8x4x?x16xi32>
        %83 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [0, 0, 0, 0], sizes = [8, 4, %55, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x2064x16xi8>> -> tensor<8x4x?x16xi8>
        %84 = tensor.empty(%54) : tensor<8x2x?xi32>
        %85 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%83 : tensor<8x4x?x16xi8>) outs(%82 : tensor<8x4x?x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %95 = arith.extsi %in : i8 to i32
          linalg.yield %95 : i32
        } -> tensor<8x4x?x16xi32>
        %86 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_13 : tensor<8x2x?xi8>) outs(%84 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %95 = arith.extsi %in : i8 to i32
          linalg.yield %95 : i32
        } -> tensor<8x2x?xi32>
        %87 = linalg.fill ins(%c0_i32 : i32) outs(%81 : tensor<8x2x4x16xi32>) -> tensor<8x2x4x16xi32>
        %88 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%86, %85 : tensor<8x2x?xi32>, tensor<8x4x?x16xi32>) outs(%87 : tensor<8x2x4x16xi32>) {
        ^bb0(%in: i32, %in_16: i32, %out: i32):
          %95 = arith.muli %in, %in_16 : i32
          %96 = arith.addi %95, %out : i32
          linalg.yield %96 : i32
        } -> tensor<8x2x4x16xi32>
        %89 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%88, %expanded_14 : tensor<8x2x4x16xi32>, tensor<8x2xf32>) outs(%80 : tensor<8x2x4x16xf32>) {
        ^bb0(%in: i32, %in_16: f32, %out: f32):
          %95 = arith.divf %cst_0, %in_16 : f32
          %96 = arith.mulf %95, %cst_7 : f32
          %97 = arith.sitofp %in : i32 to f32
          %98 = arith.mulf %97, %96 : f32
          %99 = arith.mulf %98, %29 : f32
          linalg.yield %99 : f32
        } -> tensor<8x2x4x16xf32>
        %collapsed_15 = tensor.collapse_shape %89 [[0, 1, 2, 3]] : tensor<8x2x4x16xf32> into tensor<1024xf32>
        %90 = tensor.empty() : tensor<f32>
        %91 = linalg.fill ins(%cst_4 : f32) outs(%90 : tensor<f32>) -> tensor<f32>
        %92 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%collapsed_15 : tensor<1024xf32>) outs(%91 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %95 = math.absf %in : f32
          %96 = arith.maximumf %95, %out : f32
          linalg.yield %96 : f32
        } -> tensor<f32>
        %93 = tensor.empty() : tensor<1024xi8>
        %94 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed_15, %92 : tensor<1024xf32>, tensor<f32>) outs(%93 : tensor<1024xi8>) {
        ^bb0(%in: f32, %in_16: f32, %out: i8):
          %95 = arith.mulf %in_16, %cst_8 : f32
          %96 = arith.divf %cst_0, %95 : f32
          %97 = arith.mulf %in, %96 : f32
          %98 = arith.cmpf une, %97, %97 : f32
          %99 = arith.select %98, %cst_1, %97 : f32
          %100 = arith.cmpf oeq, %99, %cst_2 : f32
          %101 = arith.select %100, %cst_3, %99 : f32
          %102 = arith.cmpf oeq, %101, %cst_4 : f32
          %103 = arith.select %102, %cst_5, %101 : f32
          %104 = math.roundeven %103 : f32
          %105 = arith.cmpf ult, %104, %cst_6 : f32
          %106 = arith.select %105, %cst_6, %104 : f32
          %107 = arith.cmpf ugt, %106, %cst_7 : f32
          %108 = arith.select %107, %cst_7, %106 : f32
          %109 = arith.fptosi %108 : f32 to i8
          linalg.yield %109 : i8
        } -> tensor<1024xi8>
        iree_tensor_ext.dispatch.tensor.store %92, %41, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        iree_tensor_ext.dispatch.tensor.store %94, %42, offsets = [0], sizes = [1024], strides = [1] : tensor<1024xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xi8>>
        return
      }
    }
  }
}
