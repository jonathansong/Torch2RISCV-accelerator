hal.executable public @prefill$async_dispatch_133 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_mr = 2 : i64, gemv_ports = 4 : i64, gemv_rpitch = 1 : i64, max_dynamic = 64 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_133_matmul_like_2x64x16x512_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_133_matmul_like_2x64x16x512_i8xi8xi32() {
        %c448 = arith.constant 448 : index
        %c80 = arith.constant 80 : index
        %c447 = arith.constant 447 : index
        %c79 = arith.constant 79 : index
        %c446 = arith.constant 446 : index
        %c78 = arith.constant 78 : index
        %c445 = arith.constant 445 : index
        %c77 = arith.constant 77 : index
        %c444 = arith.constant 444 : index
        %c76 = arith.constant 76 : index
        %c443 = arith.constant 443 : index
        %c75 = arith.constant 75 : index
        %c442 = arith.constant 442 : index
        %c74 = arith.constant 74 : index
        %c441 = arith.constant 441 : index
        %c73 = arith.constant 73 : index
        %c440 = arith.constant 440 : index
        %c72 = arith.constant 72 : index
        %c439 = arith.constant 439 : index
        %c71 = arith.constant 71 : index
        %c438 = arith.constant 438 : index
        %c70 = arith.constant 70 : index
        %c437 = arith.constant 437 : index
        %c69 = arith.constant 69 : index
        %c436 = arith.constant 436 : index
        %c68 = arith.constant 68 : index
        %c435 = arith.constant 435 : index
        %c67 = arith.constant 67 : index
        %c434 = arith.constant 434 : index
        %c66 = arith.constant 66 : index
        %c433 = arith.constant 433 : index
        %c65 = arith.constant 65 : index
        %c432 = arith.constant 432 : index
        %c64 = arith.constant 64 : index
        %c431 = arith.constant 431 : index
        %c63 = arith.constant 63 : index
        %c430 = arith.constant 430 : index
        %c62 = arith.constant 62 : index
        %c429 = arith.constant 429 : index
        %c61 = arith.constant 61 : index
        %c428 = arith.constant 428 : index
        %c60 = arith.constant 60 : index
        %c427 = arith.constant 427 : index
        %c59 = arith.constant 59 : index
        %c426 = arith.constant 426 : index
        %c58 = arith.constant 58 : index
        %c425 = arith.constant 425 : index
        %c57 = arith.constant 57 : index
        %c424 = arith.constant 424 : index
        %c56 = arith.constant 56 : index
        %c423 = arith.constant 423 : index
        %c55 = arith.constant 55 : index
        %c422 = arith.constant 422 : index
        %c54 = arith.constant 54 : index
        %c421 = arith.constant 421 : index
        %c53 = arith.constant 53 : index
        %c420 = arith.constant 420 : index
        %c52 = arith.constant 52 : index
        %c419 = arith.constant 419 : index
        %c51 = arith.constant 51 : index
        %c418 = arith.constant 418 : index
        %c50 = arith.constant 50 : index
        %c417 = arith.constant 417 : index
        %c49 = arith.constant 49 : index
        %c416 = arith.constant 416 : index
        %c48 = arith.constant 48 : index
        %c415 = arith.constant 415 : index
        %c47 = arith.constant 47 : index
        %c414 = arith.constant 414 : index
        %c46 = arith.constant 46 : index
        %c413 = arith.constant 413 : index
        %c45 = arith.constant 45 : index
        %c412 = arith.constant 412 : index
        %c44 = arith.constant 44 : index
        %c411 = arith.constant 411 : index
        %c43 = arith.constant 43 : index
        %c410 = arith.constant 410 : index
        %c42 = arith.constant 42 : index
        %c409 = arith.constant 409 : index
        %c41 = arith.constant 41 : index
        %c408 = arith.constant 408 : index
        %c40 = arith.constant 40 : index
        %c407 = arith.constant 407 : index
        %c39 = arith.constant 39 : index
        %c406 = arith.constant 406 : index
        %c38 = arith.constant 38 : index
        %c405 = arith.constant 405 : index
        %c37 = arith.constant 37 : index
        %c404 = arith.constant 404 : index
        %c36 = arith.constant 36 : index
        %c403 = arith.constant 403 : index
        %c35 = arith.constant 35 : index
        %c402 = arith.constant 402 : index
        %c34 = arith.constant 34 : index
        %c401 = arith.constant 401 : index
        %c33 = arith.constant 33 : index
        %c400 = arith.constant 400 : index
        %c32 = arith.constant 32 : index
        %c399 = arith.constant 399 : index
        %c31 = arith.constant 31 : index
        %c398 = arith.constant 398 : index
        %c30 = arith.constant 30 : index
        %c397 = arith.constant 397 : index
        %c29 = arith.constant 29 : index
        %c396 = arith.constant 396 : index
        %c28 = arith.constant 28 : index
        %c395 = arith.constant 395 : index
        %c27 = arith.constant 27 : index
        %c394 = arith.constant 394 : index
        %c26 = arith.constant 26 : index
        %c393 = arith.constant 393 : index
        %c25 = arith.constant 25 : index
        %c392 = arith.constant 392 : index
        %c24 = arith.constant 24 : index
        %c391 = arith.constant 391 : index
        %c23 = arith.constant 23 : index
        %c390 = arith.constant 390 : index
        %c22 = arith.constant 22 : index
        %c389 = arith.constant 389 : index
        %c21 = arith.constant 21 : index
        %c388 = arith.constant 388 : index
        %c20 = arith.constant 20 : index
        %c387 = arith.constant 387 : index
        %c19 = arith.constant 19 : index
        %c386 = arith.constant 386 : index
        %c18 = arith.constant 18 : index
        %c385 = arith.constant 385 : index
        %c17 = arith.constant 17 : index
        %c384 = arith.constant 384 : index
        %c16 = arith.constant 16 : index
        %c383 = arith.constant 383 : index
        %c15 = arith.constant 15 : index
        %c382 = arith.constant 382 : index
        %c14 = arith.constant 14 : index
        %c381 = arith.constant 381 : index
        %c13 = arith.constant 13 : index
        %c380 = arith.constant 380 : index
        %c12 = arith.constant 12 : index
        %c379 = arith.constant 379 : index
        %c11 = arith.constant 11 : index
        %c378 = arith.constant 378 : index
        %c10 = arith.constant 10 : index
        %c377 = arith.constant 377 : index
        %c9 = arith.constant 9 : index
        %c376 = arith.constant 376 : index
        %c8 = arith.constant 8 : index
        %c375 = arith.constant 375 : index
        %c7 = arith.constant 7 : index
        %c374 = arith.constant 374 : index
        %c6 = arith.constant 6 : index
        %c373 = arith.constant 373 : index
        %c5 = arith.constant 5 : index
        %c372 = arith.constant 372 : index
        %c4 = arith.constant 4 : index
        %c371 = arith.constant 371 : index
        %c3 = arith.constant 3 : index
        %c370 = arith.constant 370 : index
        %c2 = arith.constant 2 : index
        %c524288 = arith.constant 524288 : index
        %c369 = arith.constant 369 : index
        %c1 = arith.constant 1 : index
        %cst = arith.constant 1.270000e+02 : f32
        %cst_0 = arith.constant -1.270000e+02 : f32
        %cst_1 = arith.constant -3.40282347E+38 : f32
        %cst_2 = arith.constant 3.40282347E+38 : f32
        %cst_3 = arith.constant 0x7F800000 : f32
        %cst_4 = arith.constant 0.000000e+00 : f32
        %cst_5 = arith.constant 0.00787401571 : f32
        %cst_6 = arith.constant 0xFF800000 : f32
        %cst_7 = arith.constant 1.000000e+00 : f32
        %c0 = arith.constant 0 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = hal.interface.constant.load layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
        %7 = arith.index_castui %0 : i32 to index
        %8 = arith.index_castui %1 : i32 to index
        %9 = arith.index_castui %2 : i32 to index
        %10 = arith.index_castui %3 : i32 to index
        %11 = arith.index_castui %4 : i32 to index
        %12 = arith.index_castui %5 : i32 to index
        %13 = arith.index_castui %6 : i32 to index
        %14:7 = util.assume.int 
            %7[<umin = 126528, umax = 126528, udiv = 126528>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 126528, umax = 126528, udiv = 126528>, <umin = 3648, umax = 3648, udiv = 3648>], 
            %8[<umin = 196608, umax = 196608, udiv = 196608>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 196608, umax = 196608, udiv = 196608>, <umin = 163840, umax = 163840, udiv = 163840>], 
            %9[<umin = 16384, umax = 16384, udiv = 16384>, <umin = 5504, umax = 5504, udiv = 5504>, <umin = 16384, umax = 16384, udiv = 16384>, <umin = 5504, umax = 5504, udiv = 5504>], 
            %10[<umin = 700672, umax = 700672, udiv = 700672>, <umin = 434432, umax = 434432, udiv = 434432>, <umin = 700672, umax = 700672, udiv = 700672>, <umin = 434432, umax = 434432, udiv = 434432>], 
            %11[<umin = 635136, umax = 635136, udiv = 635136>, <umin = 368896, umax = 368896, udiv = 368896>, <umin = 635136, umax = 635136, udiv = 635136>, <umin = 368896, umax = 368896, udiv = 368896>], 
            %12[<umin = 504064, umax = 504064, udiv = 504064>, <umin = 237824, umax = 237824, udiv = 237824>, <umin = 504064, umax = 504064, udiv = 504064>, <umin = 237824, umax = 237824, udiv = 237824>], 
            %13[<umin = 360448, umax = 360448, udiv = 360448>, <umin = 327680, umax = 327680, udiv = 327680>, <umin = 360448, umax = 360448, udiv = 360448>, <umin = 327680, umax = 327680, udiv = 327680>]
          : index, index, index, index, index, index, index
        %15 = hal.interface.binding.subspan layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%14#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<449xi32>>
        %16 = hal.interface.binding.subspan layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%14#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>>
        %17 = hal.interface.binding.subspan layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%14#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>>
        %18 = hal.interface.binding.subspan layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>>
        %19 = hal.interface.binding.subspan layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>>
        %20 = hal.interface.binding.subspan layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%14#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>>
        %21 = hal.interface.binding.subspan layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%14#4) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>>
        %22 = hal.interface.binding.subspan layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>>
        %23 = hal.interface.binding.subspan layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%14#5) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>>
        %24 = hal.interface.binding.subspan layout(<constants = 7, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%14#6) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<160x1024xf32>>
        %25 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [0], sizes = [449], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<449xi32>> -> tensor<449xi32>
        %26 = tensor.empty() : tensor<160x1024xf32>
        %extracted = tensor.extract %25[%c1] : tensor<449xi32>
        %27 = arith.index_cast %extracted : i32 to index
        %extracted_8 = tensor.extract %25[%c369] : tensor<449xi32>
        %28 = arith.index_cast %extracted_8 : i32 to index
        %29 = arith.divui %28, %c524288 : index
        %30 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [0, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %31 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [0, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %32 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%29, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %33 = tensor.empty() : tensor<2x32x16xi32>
        %34 = linalg.fill ins(%c0_i32 : i32) outs(%33 : tensor<2x32x16xi32>) -> tensor<2x32x16xi32>
        %35 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%30, %32 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed = tensor.collapse_shape %35 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %36 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%29, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %37 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%30, %36 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_9 = tensor.collapse_shape %37 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %38 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%27, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %39 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%27, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %40 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%29, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %41 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%27, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %42 = tensor.empty() : tensor<2x512xf32>
        %43 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed, %38, %31, %collapsed_9, %39 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %44 = tensor.empty() : tensor<2xf32>
        %45 = linalg.fill ins(%cst_6 : f32) outs(%44 : tensor<2xf32>) -> tensor<2xf32>
        %46 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%43 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %47 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%46 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %48 = tensor.empty() : tensor<2x512xi8>
        %49 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%43, %47 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %50 = tensor.empty() : tensor<2x64x16xi32>
        %51 = linalg.fill ins(%c0_i32 : i32) outs(%50 : tensor<2x64x16xi32>) -> tensor<2x64x16xi32>
        %52 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%49, %40 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_10 = tensor.collapse_shape %52 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %53 = tensor.empty() : tensor<2x1024xf32>
        %54 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_10, %41, %47 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice = tensor.insert_slice %54 into %26[0, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_11 = tensor.extract %25[%c2] : tensor<449xi32>
        %55 = arith.index_cast %extracted_11 : i32 to index
        %extracted_12 = tensor.extract %25[%c370] : tensor<449xi32>
        %56 = arith.index_cast %extracted_12 : i32 to index
        %57 = arith.divui %56, %c524288 : index
        %58 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [2, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %59 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [2, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %60 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%57, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %61 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%58, %60 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_13 = tensor.collapse_shape %61 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %62 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%57, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %63 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%58, %62 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_14 = tensor.collapse_shape %63 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %64 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%55, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %65 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%55, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %66 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%57, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %67 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%55, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %68 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_13, %64, %59, %collapsed_14, %65 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %69 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%68 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %70 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%69 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %71 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%68, %70 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %72 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%71, %66 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_15 = tensor.collapse_shape %72 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %73 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_15, %67, %70 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_16 = tensor.insert_slice %73 into %inserted_slice[2, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_17 = tensor.extract %25[%c3] : tensor<449xi32>
        %74 = arith.index_cast %extracted_17 : i32 to index
        %extracted_18 = tensor.extract %25[%c371] : tensor<449xi32>
        %75 = arith.index_cast %extracted_18 : i32 to index
        %76 = arith.divui %75, %c524288 : index
        %77 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [4, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %78 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [4, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %79 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%76, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %80 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%77, %79 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_19 = tensor.collapse_shape %80 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %81 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%76, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %82 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%77, %81 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_20 = tensor.collapse_shape %82 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %83 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%74, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %84 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%74, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %85 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%76, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %86 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%74, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %87 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_19, %83, %78, %collapsed_20, %84 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %88 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%87 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %89 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%88 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %90 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%87, %89 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %91 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%90, %85 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_21 = tensor.collapse_shape %91 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %92 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_21, %86, %89 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_22 = tensor.insert_slice %92 into %inserted_slice_16[4, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_23 = tensor.extract %25[%c4] : tensor<449xi32>
        %93 = arith.index_cast %extracted_23 : i32 to index
        %extracted_24 = tensor.extract %25[%c372] : tensor<449xi32>
        %94 = arith.index_cast %extracted_24 : i32 to index
        %95 = arith.divui %94, %c524288 : index
        %96 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [6, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %97 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [6, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %98 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%95, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %99 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%96, %98 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_25 = tensor.collapse_shape %99 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %100 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%95, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %101 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%96, %100 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_26 = tensor.collapse_shape %101 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %102 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%93, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %103 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%93, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %104 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%95, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %105 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%93, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %106 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_25, %102, %97, %collapsed_26, %103 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %107 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%106 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %108 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%107 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %109 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%106, %108 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %110 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%109, %104 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_27 = tensor.collapse_shape %110 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %111 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_27, %105, %108 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_28 = tensor.insert_slice %111 into %inserted_slice_22[6, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_29 = tensor.extract %25[%c5] : tensor<449xi32>
        %112 = arith.index_cast %extracted_29 : i32 to index
        %extracted_30 = tensor.extract %25[%c373] : tensor<449xi32>
        %113 = arith.index_cast %extracted_30 : i32 to index
        %114 = arith.divui %113, %c524288 : index
        %115 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [8, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %116 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [8, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %117 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%114, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %118 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%115, %117 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_31 = tensor.collapse_shape %118 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %119 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%114, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %120 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%115, %119 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_32 = tensor.collapse_shape %120 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %121 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%112, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %122 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%112, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %123 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%114, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %124 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%112, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %125 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_31, %121, %116, %collapsed_32, %122 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %126 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%125 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %127 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%126 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %128 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%125, %127 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %129 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%128, %123 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_33 = tensor.collapse_shape %129 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %130 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_33, %124, %127 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_34 = tensor.insert_slice %130 into %inserted_slice_28[8, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_35 = tensor.extract %25[%c6] : tensor<449xi32>
        %131 = arith.index_cast %extracted_35 : i32 to index
        %extracted_36 = tensor.extract %25[%c374] : tensor<449xi32>
        %132 = arith.index_cast %extracted_36 : i32 to index
        %133 = arith.divui %132, %c524288 : index
        %134 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [10, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %135 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [10, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %136 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%133, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %137 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%134, %136 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_37 = tensor.collapse_shape %137 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %138 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%133, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %139 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%134, %138 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_38 = tensor.collapse_shape %139 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %140 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%131, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %141 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%131, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %142 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%133, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %143 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%131, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %144 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_37, %140, %135, %collapsed_38, %141 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %145 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%144 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %146 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%145 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %147 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%144, %146 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %148 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%147, %142 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_39 = tensor.collapse_shape %148 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %149 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_39, %143, %146 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_40 = tensor.insert_slice %149 into %inserted_slice_34[10, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_41 = tensor.extract %25[%c7] : tensor<449xi32>
        %150 = arith.index_cast %extracted_41 : i32 to index
        %extracted_42 = tensor.extract %25[%c375] : tensor<449xi32>
        %151 = arith.index_cast %extracted_42 : i32 to index
        %152 = arith.divui %151, %c524288 : index
        %153 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [12, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %154 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [12, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %155 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%152, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %156 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%153, %155 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_43 = tensor.collapse_shape %156 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %157 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%152, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %158 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%153, %157 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_44 = tensor.collapse_shape %158 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %159 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%150, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %160 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%150, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %161 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%152, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %162 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%150, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %163 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_43, %159, %154, %collapsed_44, %160 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %164 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%163 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %165 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%164 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %166 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%163, %165 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %167 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%166, %161 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_45 = tensor.collapse_shape %167 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %168 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_45, %162, %165 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_46 = tensor.insert_slice %168 into %inserted_slice_40[12, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_47 = tensor.extract %25[%c8] : tensor<449xi32>
        %169 = arith.index_cast %extracted_47 : i32 to index
        %extracted_48 = tensor.extract %25[%c376] : tensor<449xi32>
        %170 = arith.index_cast %extracted_48 : i32 to index
        %171 = arith.divui %170, %c524288 : index
        %172 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [14, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %173 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [14, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %174 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%171, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %175 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%172, %174 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_49 = tensor.collapse_shape %175 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %176 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%171, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %177 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%172, %176 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_50 = tensor.collapse_shape %177 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %178 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%169, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %179 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%169, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %180 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%171, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %181 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%169, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %182 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_49, %178, %173, %collapsed_50, %179 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %183 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%182 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %184 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%183 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %185 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%182, %184 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %186 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%185, %180 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_51 = tensor.collapse_shape %186 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %187 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_51, %181, %184 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_52 = tensor.insert_slice %187 into %inserted_slice_46[14, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_53 = tensor.extract %25[%c9] : tensor<449xi32>
        %188 = arith.index_cast %extracted_53 : i32 to index
        %extracted_54 = tensor.extract %25[%c377] : tensor<449xi32>
        %189 = arith.index_cast %extracted_54 : i32 to index
        %190 = arith.divui %189, %c524288 : index
        %191 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [16, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %192 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [16, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %193 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%190, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %194 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%191, %193 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_55 = tensor.collapse_shape %194 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %195 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%190, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %196 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%191, %195 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_56 = tensor.collapse_shape %196 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %197 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%188, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %198 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%188, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %199 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%190, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %200 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%188, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %201 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_55, %197, %192, %collapsed_56, %198 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %202 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%201 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %203 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%202 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %204 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%201, %203 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %205 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%204, %199 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_57 = tensor.collapse_shape %205 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %206 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_57, %200, %203 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_58 = tensor.insert_slice %206 into %inserted_slice_52[16, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_59 = tensor.extract %25[%c10] : tensor<449xi32>
        %207 = arith.index_cast %extracted_59 : i32 to index
        %extracted_60 = tensor.extract %25[%c378] : tensor<449xi32>
        %208 = arith.index_cast %extracted_60 : i32 to index
        %209 = arith.divui %208, %c524288 : index
        %210 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [18, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %211 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [18, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %212 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%209, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %213 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%210, %212 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_61 = tensor.collapse_shape %213 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %214 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%209, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %215 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%210, %214 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_62 = tensor.collapse_shape %215 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %216 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%207, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %217 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%207, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %218 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%209, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %219 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%207, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %220 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_61, %216, %211, %collapsed_62, %217 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %221 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%220 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %222 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%221 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %223 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%220, %222 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %224 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%223, %218 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_63 = tensor.collapse_shape %224 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %225 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_63, %219, %222 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_64 = tensor.insert_slice %225 into %inserted_slice_58[18, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_65 = tensor.extract %25[%c11] : tensor<449xi32>
        %226 = arith.index_cast %extracted_65 : i32 to index
        %extracted_66 = tensor.extract %25[%c379] : tensor<449xi32>
        %227 = arith.index_cast %extracted_66 : i32 to index
        %228 = arith.divui %227, %c524288 : index
        %229 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [20, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %230 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [20, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %231 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%228, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %232 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%229, %231 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_67 = tensor.collapse_shape %232 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %233 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%228, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %234 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%229, %233 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_68 = tensor.collapse_shape %234 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %235 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%226, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %236 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%226, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %237 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%228, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %238 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%226, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %239 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_67, %235, %230, %collapsed_68, %236 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %240 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%239 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %241 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%240 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %242 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%239, %241 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %243 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%242, %237 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_69 = tensor.collapse_shape %243 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %244 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_69, %238, %241 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_70 = tensor.insert_slice %244 into %inserted_slice_64[20, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_71 = tensor.extract %25[%c12] : tensor<449xi32>
        %245 = arith.index_cast %extracted_71 : i32 to index
        %extracted_72 = tensor.extract %25[%c380] : tensor<449xi32>
        %246 = arith.index_cast %extracted_72 : i32 to index
        %247 = arith.divui %246, %c524288 : index
        %248 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [22, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %249 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [22, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %250 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%247, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %251 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%248, %250 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_73 = tensor.collapse_shape %251 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %252 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%247, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %253 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%248, %252 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_74 = tensor.collapse_shape %253 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %254 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%245, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %255 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%245, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %256 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%247, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %257 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%245, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %258 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_73, %254, %249, %collapsed_74, %255 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %259 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%258 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %260 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%259 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %261 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%258, %260 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %262 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%261, %256 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_75 = tensor.collapse_shape %262 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %263 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_75, %257, %260 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_76 = tensor.insert_slice %263 into %inserted_slice_70[22, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_77 = tensor.extract %25[%c13] : tensor<449xi32>
        %264 = arith.index_cast %extracted_77 : i32 to index
        %extracted_78 = tensor.extract %25[%c381] : tensor<449xi32>
        %265 = arith.index_cast %extracted_78 : i32 to index
        %266 = arith.divui %265, %c524288 : index
        %267 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [24, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %268 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [24, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %269 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%266, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %270 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%267, %269 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_79 = tensor.collapse_shape %270 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %271 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%266, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %272 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%267, %271 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_80 = tensor.collapse_shape %272 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %273 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%264, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %274 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%264, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %275 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%266, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %276 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%264, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %277 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_79, %273, %268, %collapsed_80, %274 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %278 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%277 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %279 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%278 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %280 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%277, %279 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %281 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%280, %275 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_81 = tensor.collapse_shape %281 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %282 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_81, %276, %279 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_82 = tensor.insert_slice %282 into %inserted_slice_76[24, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_83 = tensor.extract %25[%c14] : tensor<449xi32>
        %283 = arith.index_cast %extracted_83 : i32 to index
        %extracted_84 = tensor.extract %25[%c382] : tensor<449xi32>
        %284 = arith.index_cast %extracted_84 : i32 to index
        %285 = arith.divui %284, %c524288 : index
        %286 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [26, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %287 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [26, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %288 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%285, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %289 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%286, %288 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_85 = tensor.collapse_shape %289 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %290 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%285, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %291 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%286, %290 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_86 = tensor.collapse_shape %291 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %292 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%283, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %293 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%283, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %294 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%285, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %295 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%283, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %296 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_85, %292, %287, %collapsed_86, %293 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %297 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%296 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %298 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%297 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %299 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%296, %298 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %300 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%299, %294 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_87 = tensor.collapse_shape %300 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %301 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_87, %295, %298 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_88 = tensor.insert_slice %301 into %inserted_slice_82[26, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_89 = tensor.extract %25[%c15] : tensor<449xi32>
        %302 = arith.index_cast %extracted_89 : i32 to index
        %extracted_90 = tensor.extract %25[%c383] : tensor<449xi32>
        %303 = arith.index_cast %extracted_90 : i32 to index
        %304 = arith.divui %303, %c524288 : index
        %305 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [28, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %306 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [28, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %307 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%304, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %308 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%305, %307 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_91 = tensor.collapse_shape %308 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %309 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%304, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %310 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%305, %309 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_92 = tensor.collapse_shape %310 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %311 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%302, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %312 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%302, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %313 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%304, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %314 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%302, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %315 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_91, %311, %306, %collapsed_92, %312 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %316 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%315 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %317 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%316 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %318 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%315, %317 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %319 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%318, %313 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_93 = tensor.collapse_shape %319 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %320 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_93, %314, %317 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_94 = tensor.insert_slice %320 into %inserted_slice_88[28, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_95 = tensor.extract %25[%c16] : tensor<449xi32>
        %321 = arith.index_cast %extracted_95 : i32 to index
        %extracted_96 = tensor.extract %25[%c384] : tensor<449xi32>
        %322 = arith.index_cast %extracted_96 : i32 to index
        %323 = arith.divui %322, %c524288 : index
        %324 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [30, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %325 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [30, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %326 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%323, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %327 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%324, %326 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_97 = tensor.collapse_shape %327 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %328 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%323, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %329 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%324, %328 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_98 = tensor.collapse_shape %329 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %330 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%321, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %331 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%321, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %332 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%323, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %333 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%321, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %334 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_97, %330, %325, %collapsed_98, %331 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %335 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%334 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %336 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%335 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %337 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%334, %336 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %338 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%337, %332 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_99 = tensor.collapse_shape %338 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %339 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_99, %333, %336 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_100 = tensor.insert_slice %339 into %inserted_slice_94[30, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_101 = tensor.extract %25[%c17] : tensor<449xi32>
        %340 = arith.index_cast %extracted_101 : i32 to index
        %extracted_102 = tensor.extract %25[%c385] : tensor<449xi32>
        %341 = arith.index_cast %extracted_102 : i32 to index
        %342 = arith.divui %341, %c524288 : index
        %343 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [32, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %344 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [32, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %345 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%342, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %346 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%343, %345 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_103 = tensor.collapse_shape %346 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %347 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%342, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %348 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%343, %347 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_104 = tensor.collapse_shape %348 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %349 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%340, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %350 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%340, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %351 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%342, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %352 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%340, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %353 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_103, %349, %344, %collapsed_104, %350 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %354 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%353 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %355 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%354 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %356 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%353, %355 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %357 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%356, %351 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_105 = tensor.collapse_shape %357 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %358 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_105, %352, %355 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_106 = tensor.insert_slice %358 into %inserted_slice_100[32, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_107 = tensor.extract %25[%c18] : tensor<449xi32>
        %359 = arith.index_cast %extracted_107 : i32 to index
        %extracted_108 = tensor.extract %25[%c386] : tensor<449xi32>
        %360 = arith.index_cast %extracted_108 : i32 to index
        %361 = arith.divui %360, %c524288 : index
        %362 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [34, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %363 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [34, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %364 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%361, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %365 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%362, %364 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_109 = tensor.collapse_shape %365 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %366 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%361, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %367 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%362, %366 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_110 = tensor.collapse_shape %367 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %368 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%359, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %369 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%359, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %370 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%361, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %371 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%359, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %372 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_109, %368, %363, %collapsed_110, %369 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %373 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%372 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %374 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%373 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %375 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%372, %374 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %376 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%375, %370 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_111 = tensor.collapse_shape %376 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %377 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_111, %371, %374 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_112 = tensor.insert_slice %377 into %inserted_slice_106[34, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_113 = tensor.extract %25[%c19] : tensor<449xi32>
        %378 = arith.index_cast %extracted_113 : i32 to index
        %extracted_114 = tensor.extract %25[%c387] : tensor<449xi32>
        %379 = arith.index_cast %extracted_114 : i32 to index
        %380 = arith.divui %379, %c524288 : index
        %381 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [36, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %382 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [36, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %383 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%380, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %384 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%381, %383 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_115 = tensor.collapse_shape %384 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %385 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%380, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %386 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%381, %385 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_116 = tensor.collapse_shape %386 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %387 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%378, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %388 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%378, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %389 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%380, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %390 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%378, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %391 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_115, %387, %382, %collapsed_116, %388 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %392 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%391 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %393 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%392 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %394 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%391, %393 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %395 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%394, %389 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_117 = tensor.collapse_shape %395 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %396 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_117, %390, %393 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_118 = tensor.insert_slice %396 into %inserted_slice_112[36, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_119 = tensor.extract %25[%c20] : tensor<449xi32>
        %397 = arith.index_cast %extracted_119 : i32 to index
        %extracted_120 = tensor.extract %25[%c388] : tensor<449xi32>
        %398 = arith.index_cast %extracted_120 : i32 to index
        %399 = arith.divui %398, %c524288 : index
        %400 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [38, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %401 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [38, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %402 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%399, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %403 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%400, %402 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_121 = tensor.collapse_shape %403 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %404 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%399, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %405 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%400, %404 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_122 = tensor.collapse_shape %405 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %406 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%397, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %407 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%397, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %408 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%399, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %409 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%397, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %410 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_121, %406, %401, %collapsed_122, %407 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %411 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%410 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %412 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%411 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %413 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%410, %412 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %414 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%413, %408 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_123 = tensor.collapse_shape %414 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %415 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_123, %409, %412 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_124 = tensor.insert_slice %415 into %inserted_slice_118[38, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_125 = tensor.extract %25[%c21] : tensor<449xi32>
        %416 = arith.index_cast %extracted_125 : i32 to index
        %extracted_126 = tensor.extract %25[%c389] : tensor<449xi32>
        %417 = arith.index_cast %extracted_126 : i32 to index
        %418 = arith.divui %417, %c524288 : index
        %419 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [40, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %420 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [40, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %421 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%418, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %422 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%419, %421 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_127 = tensor.collapse_shape %422 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %423 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%418, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %424 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%419, %423 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_128 = tensor.collapse_shape %424 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %425 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%416, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %426 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%416, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %427 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%418, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %428 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%416, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %429 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_127, %425, %420, %collapsed_128, %426 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %430 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%429 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %431 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%430 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %432 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%429, %431 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %433 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%432, %427 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_129 = tensor.collapse_shape %433 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %434 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_129, %428, %431 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_130 = tensor.insert_slice %434 into %inserted_slice_124[40, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_131 = tensor.extract %25[%c22] : tensor<449xi32>
        %435 = arith.index_cast %extracted_131 : i32 to index
        %extracted_132 = tensor.extract %25[%c390] : tensor<449xi32>
        %436 = arith.index_cast %extracted_132 : i32 to index
        %437 = arith.divui %436, %c524288 : index
        %438 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [42, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %439 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [42, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %440 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%437, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %441 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%438, %440 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_133 = tensor.collapse_shape %441 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %442 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%437, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %443 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%438, %442 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_134 = tensor.collapse_shape %443 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %444 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%435, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %445 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%435, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %446 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%437, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %447 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%435, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %448 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_133, %444, %439, %collapsed_134, %445 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %449 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%448 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %450 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%449 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %451 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%448, %450 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %452 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%451, %446 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_135 = tensor.collapse_shape %452 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %453 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_135, %447, %450 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_136 = tensor.insert_slice %453 into %inserted_slice_130[42, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_137 = tensor.extract %25[%c23] : tensor<449xi32>
        %454 = arith.index_cast %extracted_137 : i32 to index
        %extracted_138 = tensor.extract %25[%c391] : tensor<449xi32>
        %455 = arith.index_cast %extracted_138 : i32 to index
        %456 = arith.divui %455, %c524288 : index
        %457 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [44, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %458 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [44, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %459 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%456, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %460 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%457, %459 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_139 = tensor.collapse_shape %460 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %461 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%456, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %462 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%457, %461 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_140 = tensor.collapse_shape %462 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %463 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%454, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %464 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%454, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %465 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%456, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %466 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%454, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %467 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_139, %463, %458, %collapsed_140, %464 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %468 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%467 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %469 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%468 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %470 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%467, %469 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %471 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%470, %465 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_141 = tensor.collapse_shape %471 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %472 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_141, %466, %469 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_142 = tensor.insert_slice %472 into %inserted_slice_136[44, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_143 = tensor.extract %25[%c24] : tensor<449xi32>
        %473 = arith.index_cast %extracted_143 : i32 to index
        %extracted_144 = tensor.extract %25[%c392] : tensor<449xi32>
        %474 = arith.index_cast %extracted_144 : i32 to index
        %475 = arith.divui %474, %c524288 : index
        %476 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [46, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %477 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [46, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %478 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%475, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %479 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%476, %478 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_145 = tensor.collapse_shape %479 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %480 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%475, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %481 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%476, %480 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_146 = tensor.collapse_shape %481 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %482 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%473, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %483 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%473, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %484 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%475, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %485 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%473, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %486 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_145, %482, %477, %collapsed_146, %483 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %487 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%486 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %488 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%487 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %489 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%486, %488 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %490 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%489, %484 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_147 = tensor.collapse_shape %490 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %491 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_147, %485, %488 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_148 = tensor.insert_slice %491 into %inserted_slice_142[46, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_149 = tensor.extract %25[%c25] : tensor<449xi32>
        %492 = arith.index_cast %extracted_149 : i32 to index
        %extracted_150 = tensor.extract %25[%c393] : tensor<449xi32>
        %493 = arith.index_cast %extracted_150 : i32 to index
        %494 = arith.divui %493, %c524288 : index
        %495 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [48, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %496 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [48, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %497 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%494, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %498 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%495, %497 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_151 = tensor.collapse_shape %498 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %499 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%494, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %500 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%495, %499 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_152 = tensor.collapse_shape %500 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %501 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%492, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %502 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%492, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %503 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%494, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %504 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%492, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %505 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_151, %501, %496, %collapsed_152, %502 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %506 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%505 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %507 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%506 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %508 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%505, %507 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %509 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%508, %503 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_153 = tensor.collapse_shape %509 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %510 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_153, %504, %507 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_154 = tensor.insert_slice %510 into %inserted_slice_148[48, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_155 = tensor.extract %25[%c26] : tensor<449xi32>
        %511 = arith.index_cast %extracted_155 : i32 to index
        %extracted_156 = tensor.extract %25[%c394] : tensor<449xi32>
        %512 = arith.index_cast %extracted_156 : i32 to index
        %513 = arith.divui %512, %c524288 : index
        %514 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [50, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %515 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [50, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %516 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%513, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %517 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%514, %516 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_157 = tensor.collapse_shape %517 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %518 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%513, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %519 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%514, %518 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_158 = tensor.collapse_shape %519 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %520 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%511, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %521 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%511, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %522 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%513, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %523 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%511, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %524 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_157, %520, %515, %collapsed_158, %521 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %525 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%524 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %526 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%525 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %527 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%524, %526 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %528 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%527, %522 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_159 = tensor.collapse_shape %528 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %529 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_159, %523, %526 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_160 = tensor.insert_slice %529 into %inserted_slice_154[50, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_161 = tensor.extract %25[%c27] : tensor<449xi32>
        %530 = arith.index_cast %extracted_161 : i32 to index
        %extracted_162 = tensor.extract %25[%c395] : tensor<449xi32>
        %531 = arith.index_cast %extracted_162 : i32 to index
        %532 = arith.divui %531, %c524288 : index
        %533 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [52, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %534 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [52, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %535 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%532, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %536 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%533, %535 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_163 = tensor.collapse_shape %536 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %537 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%532, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %538 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%533, %537 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_164 = tensor.collapse_shape %538 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %539 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%530, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %540 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%530, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %541 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%532, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %542 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%530, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %543 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_163, %539, %534, %collapsed_164, %540 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %544 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%543 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %545 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%544 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %546 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%543, %545 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %547 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%546, %541 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_165 = tensor.collapse_shape %547 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %548 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_165, %542, %545 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_166 = tensor.insert_slice %548 into %inserted_slice_160[52, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_167 = tensor.extract %25[%c28] : tensor<449xi32>
        %549 = arith.index_cast %extracted_167 : i32 to index
        %extracted_168 = tensor.extract %25[%c396] : tensor<449xi32>
        %550 = arith.index_cast %extracted_168 : i32 to index
        %551 = arith.divui %550, %c524288 : index
        %552 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [54, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %553 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [54, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %554 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%551, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %555 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%552, %554 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_169 = tensor.collapse_shape %555 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %556 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%551, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %557 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%552, %556 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_170 = tensor.collapse_shape %557 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %558 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%549, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %559 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%549, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %560 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%551, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %561 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%549, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %562 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_169, %558, %553, %collapsed_170, %559 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %563 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%562 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %564 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%563 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %565 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%562, %564 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %566 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%565, %560 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_171 = tensor.collapse_shape %566 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %567 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_171, %561, %564 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_172 = tensor.insert_slice %567 into %inserted_slice_166[54, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_173 = tensor.extract %25[%c29] : tensor<449xi32>
        %568 = arith.index_cast %extracted_173 : i32 to index
        %extracted_174 = tensor.extract %25[%c397] : tensor<449xi32>
        %569 = arith.index_cast %extracted_174 : i32 to index
        %570 = arith.divui %569, %c524288 : index
        %571 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [56, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %572 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [56, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %573 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%570, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %574 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%571, %573 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_175 = tensor.collapse_shape %574 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %575 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%570, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %576 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%571, %575 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_176 = tensor.collapse_shape %576 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %577 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%568, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %578 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%568, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %579 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%570, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %580 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%568, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %581 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_175, %577, %572, %collapsed_176, %578 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %582 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%581 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %583 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%582 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %584 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%581, %583 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %585 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%584, %579 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_177 = tensor.collapse_shape %585 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %586 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_177, %580, %583 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_178 = tensor.insert_slice %586 into %inserted_slice_172[56, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_179 = tensor.extract %25[%c30] : tensor<449xi32>
        %587 = arith.index_cast %extracted_179 : i32 to index
        %extracted_180 = tensor.extract %25[%c398] : tensor<449xi32>
        %588 = arith.index_cast %extracted_180 : i32 to index
        %589 = arith.divui %588, %c524288 : index
        %590 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [58, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %591 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [58, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %592 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%589, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %593 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%590, %592 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_181 = tensor.collapse_shape %593 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %594 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%589, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %595 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%590, %594 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_182 = tensor.collapse_shape %595 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %596 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%587, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %597 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%587, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %598 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%589, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %599 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%587, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %600 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_181, %596, %591, %collapsed_182, %597 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %601 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%600 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %602 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%601 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %603 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%600, %602 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %604 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%603, %598 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_183 = tensor.collapse_shape %604 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %605 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_183, %599, %602 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_184 = tensor.insert_slice %605 into %inserted_slice_178[58, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_185 = tensor.extract %25[%c31] : tensor<449xi32>
        %606 = arith.index_cast %extracted_185 : i32 to index
        %extracted_186 = tensor.extract %25[%c399] : tensor<449xi32>
        %607 = arith.index_cast %extracted_186 : i32 to index
        %608 = arith.divui %607, %c524288 : index
        %609 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [60, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %610 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [60, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %611 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%608, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %612 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%609, %611 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_187 = tensor.collapse_shape %612 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %613 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%608, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %614 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%609, %613 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_188 = tensor.collapse_shape %614 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %615 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%606, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %616 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%606, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %617 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%608, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %618 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%606, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %619 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_187, %615, %610, %collapsed_188, %616 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %620 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%619 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %621 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%620 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %622 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%619, %621 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %623 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%622, %617 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_189 = tensor.collapse_shape %623 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %624 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_189, %618, %621 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_190 = tensor.insert_slice %624 into %inserted_slice_184[60, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_191 = tensor.extract %25[%c32] : tensor<449xi32>
        %625 = arith.index_cast %extracted_191 : i32 to index
        %extracted_192 = tensor.extract %25[%c400] : tensor<449xi32>
        %626 = arith.index_cast %extracted_192 : i32 to index
        %627 = arith.divui %626, %c524288 : index
        %628 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [62, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %629 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [62, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %630 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%627, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %631 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%628, %630 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_193 = tensor.collapse_shape %631 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %632 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%627, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %633 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%628, %632 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_194 = tensor.collapse_shape %633 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %634 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%625, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %635 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%625, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %636 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%627, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %637 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%625, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %638 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_193, %634, %629, %collapsed_194, %635 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %639 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%638 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %640 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%639 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %641 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%638, %640 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %642 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%641, %636 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_195 = tensor.collapse_shape %642 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %643 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_195, %637, %640 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_196 = tensor.insert_slice %643 into %inserted_slice_190[62, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_197 = tensor.extract %25[%c33] : tensor<449xi32>
        %644 = arith.index_cast %extracted_197 : i32 to index
        %extracted_198 = tensor.extract %25[%c401] : tensor<449xi32>
        %645 = arith.index_cast %extracted_198 : i32 to index
        %646 = arith.divui %645, %c524288 : index
        %647 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [64, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %648 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [64, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %649 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%646, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %650 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%647, %649 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_199 = tensor.collapse_shape %650 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %651 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%646, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %652 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%647, %651 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_200 = tensor.collapse_shape %652 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %653 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%644, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %654 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%644, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %655 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%646, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %656 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%644, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %657 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_199, %653, %648, %collapsed_200, %654 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %658 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%657 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %659 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%658 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %660 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%657, %659 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %661 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%660, %655 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_201 = tensor.collapse_shape %661 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %662 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_201, %656, %659 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_202 = tensor.insert_slice %662 into %inserted_slice_196[64, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_203 = tensor.extract %25[%c34] : tensor<449xi32>
        %663 = arith.index_cast %extracted_203 : i32 to index
        %extracted_204 = tensor.extract %25[%c402] : tensor<449xi32>
        %664 = arith.index_cast %extracted_204 : i32 to index
        %665 = arith.divui %664, %c524288 : index
        %666 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [66, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %667 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [66, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %668 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%665, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %669 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%666, %668 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_205 = tensor.collapse_shape %669 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %670 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%665, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %671 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%666, %670 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_206 = tensor.collapse_shape %671 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %672 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%663, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %673 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%663, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %674 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%665, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %675 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%663, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %676 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_205, %672, %667, %collapsed_206, %673 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %677 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%676 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %678 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%677 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %679 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%676, %678 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %680 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%679, %674 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_207 = tensor.collapse_shape %680 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %681 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_207, %675, %678 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_208 = tensor.insert_slice %681 into %inserted_slice_202[66, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_209 = tensor.extract %25[%c35] : tensor<449xi32>
        %682 = arith.index_cast %extracted_209 : i32 to index
        %extracted_210 = tensor.extract %25[%c403] : tensor<449xi32>
        %683 = arith.index_cast %extracted_210 : i32 to index
        %684 = arith.divui %683, %c524288 : index
        %685 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [68, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %686 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [68, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %687 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%684, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %688 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%685, %687 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_211 = tensor.collapse_shape %688 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %689 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%684, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %690 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%685, %689 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_212 = tensor.collapse_shape %690 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %691 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%682, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %692 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%682, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %693 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%684, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %694 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%682, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %695 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_211, %691, %686, %collapsed_212, %692 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %696 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%695 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %697 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%696 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %698 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%695, %697 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %699 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%698, %693 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_213 = tensor.collapse_shape %699 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %700 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_213, %694, %697 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_214 = tensor.insert_slice %700 into %inserted_slice_208[68, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_215 = tensor.extract %25[%c36] : tensor<449xi32>
        %701 = arith.index_cast %extracted_215 : i32 to index
        %extracted_216 = tensor.extract %25[%c404] : tensor<449xi32>
        %702 = arith.index_cast %extracted_216 : i32 to index
        %703 = arith.divui %702, %c524288 : index
        %704 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [70, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %705 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [70, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %706 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%703, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %707 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%704, %706 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_217 = tensor.collapse_shape %707 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %708 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%703, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %709 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%704, %708 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_218 = tensor.collapse_shape %709 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %710 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%701, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %711 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%701, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %712 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%703, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %713 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%701, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %714 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_217, %710, %705, %collapsed_218, %711 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %715 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%714 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %716 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%715 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %717 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%714, %716 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %718 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%717, %712 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_219 = tensor.collapse_shape %718 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %719 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_219, %713, %716 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_220 = tensor.insert_slice %719 into %inserted_slice_214[70, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_221 = tensor.extract %25[%c37] : tensor<449xi32>
        %720 = arith.index_cast %extracted_221 : i32 to index
        %extracted_222 = tensor.extract %25[%c405] : tensor<449xi32>
        %721 = arith.index_cast %extracted_222 : i32 to index
        %722 = arith.divui %721, %c524288 : index
        %723 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [72, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %724 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [72, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %725 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%722, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %726 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%723, %725 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_223 = tensor.collapse_shape %726 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %727 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%722, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %728 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%723, %727 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_224 = tensor.collapse_shape %728 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %729 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%720, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %730 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%720, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %731 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%722, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %732 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%720, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %733 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_223, %729, %724, %collapsed_224, %730 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %734 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%733 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %735 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%734 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %736 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%733, %735 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %737 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%736, %731 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_225 = tensor.collapse_shape %737 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %738 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_225, %732, %735 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_226 = tensor.insert_slice %738 into %inserted_slice_220[72, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_227 = tensor.extract %25[%c38] : tensor<449xi32>
        %739 = arith.index_cast %extracted_227 : i32 to index
        %extracted_228 = tensor.extract %25[%c406] : tensor<449xi32>
        %740 = arith.index_cast %extracted_228 : i32 to index
        %741 = arith.divui %740, %c524288 : index
        %742 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [74, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %743 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [74, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %744 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%741, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %745 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%742, %744 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_229 = tensor.collapse_shape %745 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %746 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%741, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %747 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%742, %746 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_230 = tensor.collapse_shape %747 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %748 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%739, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %749 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%739, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %750 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%741, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %751 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%739, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %752 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_229, %748, %743, %collapsed_230, %749 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %753 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%752 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %754 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%753 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %755 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%752, %754 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %756 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%755, %750 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_231 = tensor.collapse_shape %756 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %757 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_231, %751, %754 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_232 = tensor.insert_slice %757 into %inserted_slice_226[74, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_233 = tensor.extract %25[%c39] : tensor<449xi32>
        %758 = arith.index_cast %extracted_233 : i32 to index
        %extracted_234 = tensor.extract %25[%c407] : tensor<449xi32>
        %759 = arith.index_cast %extracted_234 : i32 to index
        %760 = arith.divui %759, %c524288 : index
        %761 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [76, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %762 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [76, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %763 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%760, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %764 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%761, %763 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_235 = tensor.collapse_shape %764 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %765 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%760, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %766 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%761, %765 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_236 = tensor.collapse_shape %766 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %767 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%758, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %768 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%758, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %769 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%760, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %770 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%758, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %771 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_235, %767, %762, %collapsed_236, %768 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %772 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%771 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %773 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%772 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %774 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%771, %773 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %775 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%774, %769 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_237 = tensor.collapse_shape %775 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %776 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_237, %770, %773 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_238 = tensor.insert_slice %776 into %inserted_slice_232[76, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_239 = tensor.extract %25[%c40] : tensor<449xi32>
        %777 = arith.index_cast %extracted_239 : i32 to index
        %extracted_240 = tensor.extract %25[%c408] : tensor<449xi32>
        %778 = arith.index_cast %extracted_240 : i32 to index
        %779 = arith.divui %778, %c524288 : index
        %780 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [78, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %781 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [78, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %782 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%779, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %783 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%780, %782 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_241 = tensor.collapse_shape %783 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %784 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%779, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %785 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%780, %784 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_242 = tensor.collapse_shape %785 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %786 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%777, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %787 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%777, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %788 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%779, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %789 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%777, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %790 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_241, %786, %781, %collapsed_242, %787 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %791 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%790 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %792 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%791 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %793 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%790, %792 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %794 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%793, %788 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_243 = tensor.collapse_shape %794 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %795 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_243, %789, %792 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_244 = tensor.insert_slice %795 into %inserted_slice_238[78, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_245 = tensor.extract %25[%c41] : tensor<449xi32>
        %796 = arith.index_cast %extracted_245 : i32 to index
        %extracted_246 = tensor.extract %25[%c409] : tensor<449xi32>
        %797 = arith.index_cast %extracted_246 : i32 to index
        %798 = arith.divui %797, %c524288 : index
        %799 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [80, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %800 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [80, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %801 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%798, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %802 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%799, %801 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_247 = tensor.collapse_shape %802 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %803 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%798, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %804 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%799, %803 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_248 = tensor.collapse_shape %804 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %805 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%796, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %806 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%796, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %807 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%798, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %808 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%796, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %809 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_247, %805, %800, %collapsed_248, %806 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %810 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%809 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %811 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%810 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %812 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%809, %811 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %813 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%812, %807 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_249 = tensor.collapse_shape %813 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %814 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_249, %808, %811 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_250 = tensor.insert_slice %814 into %inserted_slice_244[80, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_251 = tensor.extract %25[%c42] : tensor<449xi32>
        %815 = arith.index_cast %extracted_251 : i32 to index
        %extracted_252 = tensor.extract %25[%c410] : tensor<449xi32>
        %816 = arith.index_cast %extracted_252 : i32 to index
        %817 = arith.divui %816, %c524288 : index
        %818 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [82, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %819 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [82, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %820 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%817, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %821 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%818, %820 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_253 = tensor.collapse_shape %821 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %822 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%817, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %823 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%818, %822 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_254 = tensor.collapse_shape %823 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %824 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%815, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %825 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%815, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %826 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%817, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %827 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%815, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %828 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_253, %824, %819, %collapsed_254, %825 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %829 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%828 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %830 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%829 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %831 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%828, %830 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %832 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%831, %826 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_255 = tensor.collapse_shape %832 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %833 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_255, %827, %830 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_256 = tensor.insert_slice %833 into %inserted_slice_250[82, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_257 = tensor.extract %25[%c43] : tensor<449xi32>
        %834 = arith.index_cast %extracted_257 : i32 to index
        %extracted_258 = tensor.extract %25[%c411] : tensor<449xi32>
        %835 = arith.index_cast %extracted_258 : i32 to index
        %836 = arith.divui %835, %c524288 : index
        %837 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [84, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %838 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [84, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %839 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%836, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %840 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%837, %839 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_259 = tensor.collapse_shape %840 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %841 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%836, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %842 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%837, %841 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_260 = tensor.collapse_shape %842 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %843 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%834, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %844 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%834, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %845 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%836, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %846 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%834, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %847 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_259, %843, %838, %collapsed_260, %844 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %848 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%847 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %849 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%848 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %850 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%847, %849 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %851 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%850, %845 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_261 = tensor.collapse_shape %851 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %852 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_261, %846, %849 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_262 = tensor.insert_slice %852 into %inserted_slice_256[84, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_263 = tensor.extract %25[%c44] : tensor<449xi32>
        %853 = arith.index_cast %extracted_263 : i32 to index
        %extracted_264 = tensor.extract %25[%c412] : tensor<449xi32>
        %854 = arith.index_cast %extracted_264 : i32 to index
        %855 = arith.divui %854, %c524288 : index
        %856 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [86, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %857 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [86, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %858 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%855, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %859 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%856, %858 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_265 = tensor.collapse_shape %859 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %860 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%855, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %861 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%856, %860 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_266 = tensor.collapse_shape %861 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %862 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%853, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %863 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%853, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %864 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%855, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %865 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%853, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %866 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_265, %862, %857, %collapsed_266, %863 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %867 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%866 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %868 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%867 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %869 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%866, %868 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %870 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%869, %864 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_267 = tensor.collapse_shape %870 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %871 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_267, %865, %868 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_268 = tensor.insert_slice %871 into %inserted_slice_262[86, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_269 = tensor.extract %25[%c45] : tensor<449xi32>
        %872 = arith.index_cast %extracted_269 : i32 to index
        %extracted_270 = tensor.extract %25[%c413] : tensor<449xi32>
        %873 = arith.index_cast %extracted_270 : i32 to index
        %874 = arith.divui %873, %c524288 : index
        %875 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [88, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %876 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [88, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %877 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%874, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %878 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%875, %877 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_271 = tensor.collapse_shape %878 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %879 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%874, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %880 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%875, %879 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_272 = tensor.collapse_shape %880 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %881 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%872, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %882 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%872, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %883 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%874, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %884 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%872, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %885 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_271, %881, %876, %collapsed_272, %882 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %886 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%885 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %887 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%886 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %888 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%885, %887 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %889 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%888, %883 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_273 = tensor.collapse_shape %889 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %890 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_273, %884, %887 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_274 = tensor.insert_slice %890 into %inserted_slice_268[88, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_275 = tensor.extract %25[%c46] : tensor<449xi32>
        %891 = arith.index_cast %extracted_275 : i32 to index
        %extracted_276 = tensor.extract %25[%c414] : tensor<449xi32>
        %892 = arith.index_cast %extracted_276 : i32 to index
        %893 = arith.divui %892, %c524288 : index
        %894 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [90, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %895 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [90, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %896 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%893, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %897 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%894, %896 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_277 = tensor.collapse_shape %897 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %898 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%893, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %899 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%894, %898 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_278 = tensor.collapse_shape %899 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %900 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%891, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %901 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%891, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %902 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%893, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %903 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%891, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %904 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_277, %900, %895, %collapsed_278, %901 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %905 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%904 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %906 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%905 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %907 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%904, %906 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %908 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%907, %902 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_279 = tensor.collapse_shape %908 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %909 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_279, %903, %906 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_280 = tensor.insert_slice %909 into %inserted_slice_274[90, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_281 = tensor.extract %25[%c47] : tensor<449xi32>
        %910 = arith.index_cast %extracted_281 : i32 to index
        %extracted_282 = tensor.extract %25[%c415] : tensor<449xi32>
        %911 = arith.index_cast %extracted_282 : i32 to index
        %912 = arith.divui %911, %c524288 : index
        %913 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [92, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %914 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [92, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %915 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%912, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %916 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%913, %915 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_283 = tensor.collapse_shape %916 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %917 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%912, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %918 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%913, %917 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_284 = tensor.collapse_shape %918 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %919 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%910, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %920 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%910, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %921 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%912, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %922 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%910, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %923 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_283, %919, %914, %collapsed_284, %920 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %924 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%923 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %925 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%924 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %926 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%923, %925 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %927 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%926, %921 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_285 = tensor.collapse_shape %927 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %928 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_285, %922, %925 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_286 = tensor.insert_slice %928 into %inserted_slice_280[92, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_287 = tensor.extract %25[%c48] : tensor<449xi32>
        %929 = arith.index_cast %extracted_287 : i32 to index
        %extracted_288 = tensor.extract %25[%c416] : tensor<449xi32>
        %930 = arith.index_cast %extracted_288 : i32 to index
        %931 = arith.divui %930, %c524288 : index
        %932 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [94, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %933 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [94, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %934 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%931, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %935 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%932, %934 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_289 = tensor.collapse_shape %935 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %936 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%931, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %937 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%932, %936 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_290 = tensor.collapse_shape %937 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %938 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%929, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %939 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%929, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %940 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%931, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %941 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%929, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %942 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_289, %938, %933, %collapsed_290, %939 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %943 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%942 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %944 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%943 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %945 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%942, %944 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %946 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%945, %940 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_291 = tensor.collapse_shape %946 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %947 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_291, %941, %944 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_292 = tensor.insert_slice %947 into %inserted_slice_286[94, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_293 = tensor.extract %25[%c49] : tensor<449xi32>
        %948 = arith.index_cast %extracted_293 : i32 to index
        %extracted_294 = tensor.extract %25[%c417] : tensor<449xi32>
        %949 = arith.index_cast %extracted_294 : i32 to index
        %950 = arith.divui %949, %c524288 : index
        %951 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [96, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %952 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [96, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %953 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%950, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %954 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%951, %953 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_295 = tensor.collapse_shape %954 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %955 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%950, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %956 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%951, %955 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_296 = tensor.collapse_shape %956 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %957 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%948, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %958 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%948, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %959 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%950, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %960 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%948, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %961 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_295, %957, %952, %collapsed_296, %958 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %962 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%961 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %963 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%962 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %964 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%961, %963 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %965 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%964, %959 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_297 = tensor.collapse_shape %965 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %966 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_297, %960, %963 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_298 = tensor.insert_slice %966 into %inserted_slice_292[96, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_299 = tensor.extract %25[%c50] : tensor<449xi32>
        %967 = arith.index_cast %extracted_299 : i32 to index
        %extracted_300 = tensor.extract %25[%c418] : tensor<449xi32>
        %968 = arith.index_cast %extracted_300 : i32 to index
        %969 = arith.divui %968, %c524288 : index
        %970 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [98, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %971 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [98, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %972 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%969, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %973 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%970, %972 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_301 = tensor.collapse_shape %973 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %974 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%969, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %975 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%970, %974 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_302 = tensor.collapse_shape %975 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %976 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%967, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %977 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%967, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %978 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%969, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %979 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%967, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %980 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_301, %976, %971, %collapsed_302, %977 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %981 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%980 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %982 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%981 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %983 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%980, %982 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %984 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%983, %978 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_303 = tensor.collapse_shape %984 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %985 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_303, %979, %982 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_304 = tensor.insert_slice %985 into %inserted_slice_298[98, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_305 = tensor.extract %25[%c51] : tensor<449xi32>
        %986 = arith.index_cast %extracted_305 : i32 to index
        %extracted_306 = tensor.extract %25[%c419] : tensor<449xi32>
        %987 = arith.index_cast %extracted_306 : i32 to index
        %988 = arith.divui %987, %c524288 : index
        %989 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [100, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %990 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [100, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %991 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%988, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %992 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%989, %991 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_307 = tensor.collapse_shape %992 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %993 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%988, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %994 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%989, %993 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_308 = tensor.collapse_shape %994 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %995 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%986, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %996 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%986, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %997 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%988, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %998 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%986, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %999 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_307, %995, %990, %collapsed_308, %996 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1000 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%999 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1001 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1000 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1002 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%999, %1001 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1003 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1002, %997 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_309 = tensor.collapse_shape %1003 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1004 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_309, %998, %1001 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_310 = tensor.insert_slice %1004 into %inserted_slice_304[100, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_311 = tensor.extract %25[%c52] : tensor<449xi32>
        %1005 = arith.index_cast %extracted_311 : i32 to index
        %extracted_312 = tensor.extract %25[%c420] : tensor<449xi32>
        %1006 = arith.index_cast %extracted_312 : i32 to index
        %1007 = arith.divui %1006, %c524288 : index
        %1008 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [102, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1009 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [102, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1010 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1007, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1011 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1008, %1010 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_313 = tensor.collapse_shape %1011 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1012 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1007, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1013 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1008, %1012 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_314 = tensor.collapse_shape %1013 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1014 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1005, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1015 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1005, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1016 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1007, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1017 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1005, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1018 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_313, %1014, %1009, %collapsed_314, %1015 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1019 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1018 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1020 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1019 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1021 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1018, %1020 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1022 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1021, %1016 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_315 = tensor.collapse_shape %1022 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1023 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_315, %1017, %1020 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_316 = tensor.insert_slice %1023 into %inserted_slice_310[102, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_317 = tensor.extract %25[%c53] : tensor<449xi32>
        %1024 = arith.index_cast %extracted_317 : i32 to index
        %extracted_318 = tensor.extract %25[%c421] : tensor<449xi32>
        %1025 = arith.index_cast %extracted_318 : i32 to index
        %1026 = arith.divui %1025, %c524288 : index
        %1027 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [104, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1028 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [104, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1029 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1026, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1030 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1027, %1029 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_319 = tensor.collapse_shape %1030 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1031 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1026, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1032 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1027, %1031 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_320 = tensor.collapse_shape %1032 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1033 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1024, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1034 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1024, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1035 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1026, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1036 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1024, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1037 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_319, %1033, %1028, %collapsed_320, %1034 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1038 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1037 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1039 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1038 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1040 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1037, %1039 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1041 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1040, %1035 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_321 = tensor.collapse_shape %1041 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1042 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_321, %1036, %1039 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_322 = tensor.insert_slice %1042 into %inserted_slice_316[104, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_323 = tensor.extract %25[%c54] : tensor<449xi32>
        %1043 = arith.index_cast %extracted_323 : i32 to index
        %extracted_324 = tensor.extract %25[%c422] : tensor<449xi32>
        %1044 = arith.index_cast %extracted_324 : i32 to index
        %1045 = arith.divui %1044, %c524288 : index
        %1046 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [106, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1047 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [106, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1048 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1045, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1049 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1046, %1048 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_325 = tensor.collapse_shape %1049 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1050 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1045, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1051 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1046, %1050 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_326 = tensor.collapse_shape %1051 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1052 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1043, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1053 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1043, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1054 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1045, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1055 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1043, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1056 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_325, %1052, %1047, %collapsed_326, %1053 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1057 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1056 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1058 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1057 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1059 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1056, %1058 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1060 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1059, %1054 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_327 = tensor.collapse_shape %1060 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1061 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_327, %1055, %1058 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_328 = tensor.insert_slice %1061 into %inserted_slice_322[106, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_329 = tensor.extract %25[%c55] : tensor<449xi32>
        %1062 = arith.index_cast %extracted_329 : i32 to index
        %extracted_330 = tensor.extract %25[%c423] : tensor<449xi32>
        %1063 = arith.index_cast %extracted_330 : i32 to index
        %1064 = arith.divui %1063, %c524288 : index
        %1065 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [108, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1066 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [108, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1067 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1064, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1068 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1065, %1067 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_331 = tensor.collapse_shape %1068 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1069 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1064, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1070 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1065, %1069 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_332 = tensor.collapse_shape %1070 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1071 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1062, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1072 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1062, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1073 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1064, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1074 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1062, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1075 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_331, %1071, %1066, %collapsed_332, %1072 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1076 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1075 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1077 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1076 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1078 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1075, %1077 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1079 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1078, %1073 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_333 = tensor.collapse_shape %1079 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1080 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_333, %1074, %1077 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_334 = tensor.insert_slice %1080 into %inserted_slice_328[108, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_335 = tensor.extract %25[%c56] : tensor<449xi32>
        %1081 = arith.index_cast %extracted_335 : i32 to index
        %extracted_336 = tensor.extract %25[%c424] : tensor<449xi32>
        %1082 = arith.index_cast %extracted_336 : i32 to index
        %1083 = arith.divui %1082, %c524288 : index
        %1084 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [110, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1085 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [110, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1086 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1083, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1087 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1084, %1086 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_337 = tensor.collapse_shape %1087 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1088 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1083, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1089 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1084, %1088 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_338 = tensor.collapse_shape %1089 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1090 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1081, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1091 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1081, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1092 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1083, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1093 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1081, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1094 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_337, %1090, %1085, %collapsed_338, %1091 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1095 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1094 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1096 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1095 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1097 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1094, %1096 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1098 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1097, %1092 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_339 = tensor.collapse_shape %1098 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1099 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_339, %1093, %1096 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_340 = tensor.insert_slice %1099 into %inserted_slice_334[110, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_341 = tensor.extract %25[%c57] : tensor<449xi32>
        %1100 = arith.index_cast %extracted_341 : i32 to index
        %extracted_342 = tensor.extract %25[%c425] : tensor<449xi32>
        %1101 = arith.index_cast %extracted_342 : i32 to index
        %1102 = arith.divui %1101, %c524288 : index
        %1103 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [112, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1104 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [112, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1105 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1102, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1106 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1103, %1105 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_343 = tensor.collapse_shape %1106 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1107 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1102, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1108 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1103, %1107 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_344 = tensor.collapse_shape %1108 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1109 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1100, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1110 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1100, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1111 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1102, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1112 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1100, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1113 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_343, %1109, %1104, %collapsed_344, %1110 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1114 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1113 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1115 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1114 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1116 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1113, %1115 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1117 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1116, %1111 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_345 = tensor.collapse_shape %1117 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1118 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_345, %1112, %1115 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_346 = tensor.insert_slice %1118 into %inserted_slice_340[112, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_347 = tensor.extract %25[%c58] : tensor<449xi32>
        %1119 = arith.index_cast %extracted_347 : i32 to index
        %extracted_348 = tensor.extract %25[%c426] : tensor<449xi32>
        %1120 = arith.index_cast %extracted_348 : i32 to index
        %1121 = arith.divui %1120, %c524288 : index
        %1122 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [114, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1123 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [114, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1124 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1121, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1125 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1122, %1124 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_349 = tensor.collapse_shape %1125 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1126 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1121, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1127 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1122, %1126 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_350 = tensor.collapse_shape %1127 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1128 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1119, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1129 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1119, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1130 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1121, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1131 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1119, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1132 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_349, %1128, %1123, %collapsed_350, %1129 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1133 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1132 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1134 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1133 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1135 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1132, %1134 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1136 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1135, %1130 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_351 = tensor.collapse_shape %1136 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1137 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_351, %1131, %1134 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_352 = tensor.insert_slice %1137 into %inserted_slice_346[114, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_353 = tensor.extract %25[%c59] : tensor<449xi32>
        %1138 = arith.index_cast %extracted_353 : i32 to index
        %extracted_354 = tensor.extract %25[%c427] : tensor<449xi32>
        %1139 = arith.index_cast %extracted_354 : i32 to index
        %1140 = arith.divui %1139, %c524288 : index
        %1141 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [116, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1142 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [116, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1143 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1140, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1144 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1141, %1143 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_355 = tensor.collapse_shape %1144 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1145 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1140, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1146 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1141, %1145 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_356 = tensor.collapse_shape %1146 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1147 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1138, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1148 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1138, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1149 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1140, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1150 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1138, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1151 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_355, %1147, %1142, %collapsed_356, %1148 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1152 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1151 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1153 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1152 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1154 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1151, %1153 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1155 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1154, %1149 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_357 = tensor.collapse_shape %1155 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1156 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_357, %1150, %1153 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_358 = tensor.insert_slice %1156 into %inserted_slice_352[116, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_359 = tensor.extract %25[%c60] : tensor<449xi32>
        %1157 = arith.index_cast %extracted_359 : i32 to index
        %extracted_360 = tensor.extract %25[%c428] : tensor<449xi32>
        %1158 = arith.index_cast %extracted_360 : i32 to index
        %1159 = arith.divui %1158, %c524288 : index
        %1160 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [118, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1161 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [118, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1162 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1159, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1163 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1160, %1162 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_361 = tensor.collapse_shape %1163 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1164 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1159, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1165 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1160, %1164 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_362 = tensor.collapse_shape %1165 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1166 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1157, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1167 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1157, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1168 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1159, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1169 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1157, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1170 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_361, %1166, %1161, %collapsed_362, %1167 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1171 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1170 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1172 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1171 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1173 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1170, %1172 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1174 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1173, %1168 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_363 = tensor.collapse_shape %1174 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1175 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_363, %1169, %1172 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_364 = tensor.insert_slice %1175 into %inserted_slice_358[118, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_365 = tensor.extract %25[%c61] : tensor<449xi32>
        %1176 = arith.index_cast %extracted_365 : i32 to index
        %extracted_366 = tensor.extract %25[%c429] : tensor<449xi32>
        %1177 = arith.index_cast %extracted_366 : i32 to index
        %1178 = arith.divui %1177, %c524288 : index
        %1179 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [120, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1180 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [120, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1181 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1178, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1182 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1179, %1181 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_367 = tensor.collapse_shape %1182 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1183 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1178, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1184 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1179, %1183 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_368 = tensor.collapse_shape %1184 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1185 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1176, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1186 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1176, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1187 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1178, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1188 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1176, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1189 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_367, %1185, %1180, %collapsed_368, %1186 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1190 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1189 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1191 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1190 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1192 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1189, %1191 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1193 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1192, %1187 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_369 = tensor.collapse_shape %1193 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1194 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_369, %1188, %1191 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_370 = tensor.insert_slice %1194 into %inserted_slice_364[120, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_371 = tensor.extract %25[%c62] : tensor<449xi32>
        %1195 = arith.index_cast %extracted_371 : i32 to index
        %extracted_372 = tensor.extract %25[%c430] : tensor<449xi32>
        %1196 = arith.index_cast %extracted_372 : i32 to index
        %1197 = arith.divui %1196, %c524288 : index
        %1198 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [122, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1199 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [122, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1200 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1197, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1201 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1198, %1200 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_373 = tensor.collapse_shape %1201 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1202 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1197, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1203 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1198, %1202 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_374 = tensor.collapse_shape %1203 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1204 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1195, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1205 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1195, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1206 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1197, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1207 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1195, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1208 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_373, %1204, %1199, %collapsed_374, %1205 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1209 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1208 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1210 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1209 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1211 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1208, %1210 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1212 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1211, %1206 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_375 = tensor.collapse_shape %1212 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1213 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_375, %1207, %1210 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_376 = tensor.insert_slice %1213 into %inserted_slice_370[122, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_377 = tensor.extract %25[%c63] : tensor<449xi32>
        %1214 = arith.index_cast %extracted_377 : i32 to index
        %extracted_378 = tensor.extract %25[%c431] : tensor<449xi32>
        %1215 = arith.index_cast %extracted_378 : i32 to index
        %1216 = arith.divui %1215, %c524288 : index
        %1217 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [124, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1218 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [124, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1219 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1216, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1220 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1217, %1219 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_379 = tensor.collapse_shape %1220 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1221 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1216, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1222 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1217, %1221 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_380 = tensor.collapse_shape %1222 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1223 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1214, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1224 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1214, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1225 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1216, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1226 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1214, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1227 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_379, %1223, %1218, %collapsed_380, %1224 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1228 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1227 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1229 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1228 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1230 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1227, %1229 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1231 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1230, %1225 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_381 = tensor.collapse_shape %1231 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1232 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_381, %1226, %1229 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_382 = tensor.insert_slice %1232 into %inserted_slice_376[124, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_383 = tensor.extract %25[%c64] : tensor<449xi32>
        %1233 = arith.index_cast %extracted_383 : i32 to index
        %extracted_384 = tensor.extract %25[%c432] : tensor<449xi32>
        %1234 = arith.index_cast %extracted_384 : i32 to index
        %1235 = arith.divui %1234, %c524288 : index
        %1236 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [126, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1237 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [126, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1238 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1235, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1239 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1236, %1238 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_385 = tensor.collapse_shape %1239 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1240 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1235, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1241 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1236, %1240 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_386 = tensor.collapse_shape %1241 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1242 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1233, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1243 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1233, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1244 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1235, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1245 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1233, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1246 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_385, %1242, %1237, %collapsed_386, %1243 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1247 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1246 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1248 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1247 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1249 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1246, %1248 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1250 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1249, %1244 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_387 = tensor.collapse_shape %1250 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1251 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_387, %1245, %1248 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_388 = tensor.insert_slice %1251 into %inserted_slice_382[126, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_389 = tensor.extract %25[%c65] : tensor<449xi32>
        %1252 = arith.index_cast %extracted_389 : i32 to index
        %extracted_390 = tensor.extract %25[%c433] : tensor<449xi32>
        %1253 = arith.index_cast %extracted_390 : i32 to index
        %1254 = arith.divui %1253, %c524288 : index
        %1255 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [128, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1256 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [128, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1257 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1254, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1258 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1255, %1257 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_391 = tensor.collapse_shape %1258 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1259 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1254, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1260 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1255, %1259 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_392 = tensor.collapse_shape %1260 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1261 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1252, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1262 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1252, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1263 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1254, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1264 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1252, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1265 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_391, %1261, %1256, %collapsed_392, %1262 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1266 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1265 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1267 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1266 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1268 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1265, %1267 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1269 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1268, %1263 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_393 = tensor.collapse_shape %1269 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1270 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_393, %1264, %1267 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_394 = tensor.insert_slice %1270 into %inserted_slice_388[128, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_395 = tensor.extract %25[%c66] : tensor<449xi32>
        %1271 = arith.index_cast %extracted_395 : i32 to index
        %extracted_396 = tensor.extract %25[%c434] : tensor<449xi32>
        %1272 = arith.index_cast %extracted_396 : i32 to index
        %1273 = arith.divui %1272, %c524288 : index
        %1274 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [130, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1275 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [130, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1276 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1273, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1277 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1274, %1276 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_397 = tensor.collapse_shape %1277 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1278 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1273, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1279 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1274, %1278 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_398 = tensor.collapse_shape %1279 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1280 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1271, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1281 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1271, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1282 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1273, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1283 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1271, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1284 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_397, %1280, %1275, %collapsed_398, %1281 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1285 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1284 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1286 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1285 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1287 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1284, %1286 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1288 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1287, %1282 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_399 = tensor.collapse_shape %1288 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1289 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_399, %1283, %1286 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_400 = tensor.insert_slice %1289 into %inserted_slice_394[130, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_401 = tensor.extract %25[%c67] : tensor<449xi32>
        %1290 = arith.index_cast %extracted_401 : i32 to index
        %extracted_402 = tensor.extract %25[%c435] : tensor<449xi32>
        %1291 = arith.index_cast %extracted_402 : i32 to index
        %1292 = arith.divui %1291, %c524288 : index
        %1293 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [132, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1294 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [132, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1295 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1292, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1296 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1293, %1295 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_403 = tensor.collapse_shape %1296 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1297 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1292, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1298 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1293, %1297 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_404 = tensor.collapse_shape %1298 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1299 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1290, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1300 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1290, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1301 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1292, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1302 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1290, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1303 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_403, %1299, %1294, %collapsed_404, %1300 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1304 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1303 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1305 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1304 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1306 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1303, %1305 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1307 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1306, %1301 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_405 = tensor.collapse_shape %1307 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1308 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_405, %1302, %1305 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_406 = tensor.insert_slice %1308 into %inserted_slice_400[132, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_407 = tensor.extract %25[%c68] : tensor<449xi32>
        %1309 = arith.index_cast %extracted_407 : i32 to index
        %extracted_408 = tensor.extract %25[%c436] : tensor<449xi32>
        %1310 = arith.index_cast %extracted_408 : i32 to index
        %1311 = arith.divui %1310, %c524288 : index
        %1312 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [134, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1313 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [134, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1314 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1311, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1315 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1312, %1314 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_409 = tensor.collapse_shape %1315 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1316 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1311, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1317 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1312, %1316 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_410 = tensor.collapse_shape %1317 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1318 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1309, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1319 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1309, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1320 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1311, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1321 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1309, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1322 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_409, %1318, %1313, %collapsed_410, %1319 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1323 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1322 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1324 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1323 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1325 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1322, %1324 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1326 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1325, %1320 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_411 = tensor.collapse_shape %1326 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1327 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_411, %1321, %1324 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_412 = tensor.insert_slice %1327 into %inserted_slice_406[134, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_413 = tensor.extract %25[%c69] : tensor<449xi32>
        %1328 = arith.index_cast %extracted_413 : i32 to index
        %extracted_414 = tensor.extract %25[%c437] : tensor<449xi32>
        %1329 = arith.index_cast %extracted_414 : i32 to index
        %1330 = arith.divui %1329, %c524288 : index
        %1331 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [136, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1332 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [136, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1333 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1330, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1334 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1331, %1333 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_415 = tensor.collapse_shape %1334 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1335 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1330, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1336 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1331, %1335 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_416 = tensor.collapse_shape %1336 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1337 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1328, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1338 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1328, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1339 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1330, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1340 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1328, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1341 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_415, %1337, %1332, %collapsed_416, %1338 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1342 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1341 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1343 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1342 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1344 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1341, %1343 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1345 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1344, %1339 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_417 = tensor.collapse_shape %1345 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1346 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_417, %1340, %1343 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_418 = tensor.insert_slice %1346 into %inserted_slice_412[136, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_419 = tensor.extract %25[%c70] : tensor<449xi32>
        %1347 = arith.index_cast %extracted_419 : i32 to index
        %extracted_420 = tensor.extract %25[%c438] : tensor<449xi32>
        %1348 = arith.index_cast %extracted_420 : i32 to index
        %1349 = arith.divui %1348, %c524288 : index
        %1350 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [138, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1351 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [138, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1352 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1349, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1353 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1350, %1352 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_421 = tensor.collapse_shape %1353 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1354 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1349, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1355 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1350, %1354 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_422 = tensor.collapse_shape %1355 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1356 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1347, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1357 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1347, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1358 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1349, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1359 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1347, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1360 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_421, %1356, %1351, %collapsed_422, %1357 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1361 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1360 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1362 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1361 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1363 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1360, %1362 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1364 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1363, %1358 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_423 = tensor.collapse_shape %1364 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1365 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_423, %1359, %1362 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_424 = tensor.insert_slice %1365 into %inserted_slice_418[138, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_425 = tensor.extract %25[%c71] : tensor<449xi32>
        %1366 = arith.index_cast %extracted_425 : i32 to index
        %extracted_426 = tensor.extract %25[%c439] : tensor<449xi32>
        %1367 = arith.index_cast %extracted_426 : i32 to index
        %1368 = arith.divui %1367, %c524288 : index
        %1369 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [140, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1370 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [140, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1371 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1368, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1372 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1369, %1371 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_427 = tensor.collapse_shape %1372 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1373 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1368, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1374 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1369, %1373 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_428 = tensor.collapse_shape %1374 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1375 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1366, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1376 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1366, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1377 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1368, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1378 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1366, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1379 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_427, %1375, %1370, %collapsed_428, %1376 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1380 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1379 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1381 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1380 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1382 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1379, %1381 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1383 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1382, %1377 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_429 = tensor.collapse_shape %1383 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1384 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_429, %1378, %1381 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_430 = tensor.insert_slice %1384 into %inserted_slice_424[140, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_431 = tensor.extract %25[%c72] : tensor<449xi32>
        %1385 = arith.index_cast %extracted_431 : i32 to index
        %extracted_432 = tensor.extract %25[%c440] : tensor<449xi32>
        %1386 = arith.index_cast %extracted_432 : i32 to index
        %1387 = arith.divui %1386, %c524288 : index
        %1388 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [142, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1389 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [142, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1390 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1387, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1391 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1388, %1390 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_433 = tensor.collapse_shape %1391 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1392 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1387, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1393 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1388, %1392 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_434 = tensor.collapse_shape %1393 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1394 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1385, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1395 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1385, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1396 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1387, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1397 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1385, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1398 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_433, %1394, %1389, %collapsed_434, %1395 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1399 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1398 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1400 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1399 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1401 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1398, %1400 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1402 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1401, %1396 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_435 = tensor.collapse_shape %1402 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1403 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_435, %1397, %1400 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_436 = tensor.insert_slice %1403 into %inserted_slice_430[142, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_437 = tensor.extract %25[%c73] : tensor<449xi32>
        %1404 = arith.index_cast %extracted_437 : i32 to index
        %extracted_438 = tensor.extract %25[%c441] : tensor<449xi32>
        %1405 = arith.index_cast %extracted_438 : i32 to index
        %1406 = arith.divui %1405, %c524288 : index
        %1407 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [144, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1408 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [144, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1409 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1406, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1410 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1407, %1409 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_439 = tensor.collapse_shape %1410 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1411 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1406, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1412 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1407, %1411 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_440 = tensor.collapse_shape %1412 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1413 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1404, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1414 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1404, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1415 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1406, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1416 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1404, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1417 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_439, %1413, %1408, %collapsed_440, %1414 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1418 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1417 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1419 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1418 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1420 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1417, %1419 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1421 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1420, %1415 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_441 = tensor.collapse_shape %1421 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1422 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_441, %1416, %1419 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_442 = tensor.insert_slice %1422 into %inserted_slice_436[144, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_443 = tensor.extract %25[%c74] : tensor<449xi32>
        %1423 = arith.index_cast %extracted_443 : i32 to index
        %extracted_444 = tensor.extract %25[%c442] : tensor<449xi32>
        %1424 = arith.index_cast %extracted_444 : i32 to index
        %1425 = arith.divui %1424, %c524288 : index
        %1426 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [146, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1427 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [146, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1428 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1425, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1429 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1426, %1428 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_445 = tensor.collapse_shape %1429 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1430 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1425, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1431 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1426, %1430 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_446 = tensor.collapse_shape %1431 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1432 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1423, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1433 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1423, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1434 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1425, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1435 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1423, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1436 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_445, %1432, %1427, %collapsed_446, %1433 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1437 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1436 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1438 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1437 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1439 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1436, %1438 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1440 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1439, %1434 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_447 = tensor.collapse_shape %1440 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1441 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_447, %1435, %1438 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_448 = tensor.insert_slice %1441 into %inserted_slice_442[146, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_449 = tensor.extract %25[%c75] : tensor<449xi32>
        %1442 = arith.index_cast %extracted_449 : i32 to index
        %extracted_450 = tensor.extract %25[%c443] : tensor<449xi32>
        %1443 = arith.index_cast %extracted_450 : i32 to index
        %1444 = arith.divui %1443, %c524288 : index
        %1445 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [148, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1446 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [148, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1447 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1444, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1448 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1445, %1447 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_451 = tensor.collapse_shape %1448 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1449 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1444, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1450 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1445, %1449 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_452 = tensor.collapse_shape %1450 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1451 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1442, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1452 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1442, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1453 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1444, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1454 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1442, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1455 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_451, %1451, %1446, %collapsed_452, %1452 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1456 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1455 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1457 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1456 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1458 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1455, %1457 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1459 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1458, %1453 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_453 = tensor.collapse_shape %1459 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1460 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_453, %1454, %1457 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_454 = tensor.insert_slice %1460 into %inserted_slice_448[148, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_455 = tensor.extract %25[%c76] : tensor<449xi32>
        %1461 = arith.index_cast %extracted_455 : i32 to index
        %extracted_456 = tensor.extract %25[%c444] : tensor<449xi32>
        %1462 = arith.index_cast %extracted_456 : i32 to index
        %1463 = arith.divui %1462, %c524288 : index
        %1464 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [150, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1465 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [150, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1466 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1463, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1467 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1464, %1466 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_457 = tensor.collapse_shape %1467 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1468 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1463, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1469 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1464, %1468 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_458 = tensor.collapse_shape %1469 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1470 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1461, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1471 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1461, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1472 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1463, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1473 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1461, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1474 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_457, %1470, %1465, %collapsed_458, %1471 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1475 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1474 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1476 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1475 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1477 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1474, %1476 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1478 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1477, %1472 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_459 = tensor.collapse_shape %1478 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1479 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_459, %1473, %1476 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_460 = tensor.insert_slice %1479 into %inserted_slice_454[150, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_461 = tensor.extract %25[%c77] : tensor<449xi32>
        %1480 = arith.index_cast %extracted_461 : i32 to index
        %extracted_462 = tensor.extract %25[%c445] : tensor<449xi32>
        %1481 = arith.index_cast %extracted_462 : i32 to index
        %1482 = arith.divui %1481, %c524288 : index
        %1483 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [152, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1484 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [152, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1485 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1482, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1486 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1483, %1485 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_463 = tensor.collapse_shape %1486 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1487 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1482, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1488 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1483, %1487 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_464 = tensor.collapse_shape %1488 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1489 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1480, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1490 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1480, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1491 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1482, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1492 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1480, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1493 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_463, %1489, %1484, %collapsed_464, %1490 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1494 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1493 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1495 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1494 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1496 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1493, %1495 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1497 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1496, %1491 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_465 = tensor.collapse_shape %1497 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1498 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_465, %1492, %1495 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_466 = tensor.insert_slice %1498 into %inserted_slice_460[152, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_467 = tensor.extract %25[%c78] : tensor<449xi32>
        %1499 = arith.index_cast %extracted_467 : i32 to index
        %extracted_468 = tensor.extract %25[%c446] : tensor<449xi32>
        %1500 = arith.index_cast %extracted_468 : i32 to index
        %1501 = arith.divui %1500, %c524288 : index
        %1502 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [154, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1503 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [154, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1504 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1501, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1505 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1502, %1504 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_469 = tensor.collapse_shape %1505 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1506 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1501, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1507 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1502, %1506 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_470 = tensor.collapse_shape %1507 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1508 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1499, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1509 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1499, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1510 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1501, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1511 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1499, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1512 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_469, %1508, %1503, %collapsed_470, %1509 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1513 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1512 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1514 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1513 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1515 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1512, %1514 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1516 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1515, %1510 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_471 = tensor.collapse_shape %1516 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1517 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_471, %1511, %1514 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_472 = tensor.insert_slice %1517 into %inserted_slice_466[154, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_473 = tensor.extract %25[%c79] : tensor<449xi32>
        %1518 = arith.index_cast %extracted_473 : i32 to index
        %extracted_474 = tensor.extract %25[%c447] : tensor<449xi32>
        %1519 = arith.index_cast %extracted_474 : i32 to index
        %1520 = arith.divui %1519, %c524288 : index
        %1521 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [156, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1522 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [156, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1523 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1520, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1524 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1521, %1523 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_475 = tensor.collapse_shape %1524 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1525 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1520, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1526 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1521, %1525 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_476 = tensor.collapse_shape %1526 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1527 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1518, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1528 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1518, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1529 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1520, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1530 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1518, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1531 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_475, %1527, %1522, %collapsed_476, %1528 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1532 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1531 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1533 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1532 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1534 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1531, %1533 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1535 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1534, %1529 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_477 = tensor.collapse_shape %1535 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1536 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_477, %1530, %1533 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_478 = tensor.insert_slice %1536 into %inserted_slice_472[156, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        %extracted_479 = tensor.extract %25[%c80] : tensor<449xi32>
        %1537 = arith.index_cast %extracted_479 : i32 to index
        %extracted_480 = tensor.extract %25[%c448] : tensor<449xi32>
        %1538 = arith.index_cast %extracted_480 : i32 to index
        %1539 = arith.divui %1538, %c524288 : index
        %1540 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [158, 0], sizes = [2, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x1024xi8>> -> tensor<2x1024xi8>
        %1541 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [158, 0], sizes = [2, 1], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160x16xf32>> -> tensor<2xf32>
        %1542 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [%1539, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1543 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1540, %1542 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_481 = tensor.collapse_shape %1543 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1544 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [%1539, 0, 0, 0], sizes = [1, 32, 1024, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x1024x16xi8>> -> tensor<32x1024x16xi8>
        %1545 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1540, %1544 : tensor<2x1024xi8>, tensor<32x1024x16xi8>) outs(%34 : tensor<2x32x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x32x16xi32>
        %collapsed_482 = tensor.collapse_shape %1545 [[0], [1, 2]] : tensor<2x32x16xi32> into tensor<2x512xi32>
        %1546 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [%1537, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1547 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [%1537, 0], sizes = [1, 512], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x512xf32>> -> tensor<512xf32>
        %1548 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [%1539, 0, 0, 0], sizes = [1, 64, 512, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x512x16xi8>> -> tensor<64x512x16xi8>
        %1549 = iree_tensor_ext.dispatch.tensor.load %23, offsets = [%1537, 0], sizes = [1, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x1024xf32>> -> tensor<1024xf32>
        %1550 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_481, %1546, %1541, %collapsed_482, %1547 : tensor<2x512xi32>, tensor<512xf32>, tensor<2xf32>, tensor<2x512xi32>, tensor<512xf32>) outs(%42 : tensor<2x512xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %in_487: i32, %in_488: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          %1559 = arith.sitofp %in_487 : i32 to f32
          %1560 = arith.mulf %1559, %in_488 : f32
          %1561 = arith.negf %1558 : f32
          %1562 = math.exp %1561 : f32
          %1563 = arith.addf %1562, %cst_7 : f32
          %1564 = arith.divf %cst_7, %1563 : f32
          %1565 = arith.mulf %1560, %in_486 : f32
          %1566 = arith.mulf %1564, %1558 : f32
          %1567 = arith.mulf %1566, %1565 : f32
          linalg.yield %1567 : f32
        } -> tensor<2x512xf32>
        %1551 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%1550 : tensor<2x512xf32>) outs(%45 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = math.absf %in : f32
          %1557 = arith.maximumf %1556, %out : f32
          linalg.yield %1557 : f32
        } -> tensor<2xf32>
        %1552 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%1551 : tensor<2xf32>) outs(%44 : tensor<2xf32>) {
        ^bb0(%in: f32, %out: f32):
          %1556 = arith.mulf %in, %cst_5 : f32
          linalg.yield %1556 : f32
        } -> tensor<2xf32>
        %1553 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%1550, %1552 : tensor<2x512xf32>, tensor<2xf32>) outs(%48 : tensor<2x512xi8>) {
        ^bb0(%in: f32, %in_485: f32, %out: i8):
          %1556 = arith.divf %cst_7, %in_485 : f32
          %1557 = arith.mulf %in, %1556 : f32
          %1558 = arith.cmpf une, %1557, %1557 : f32
          %1559 = arith.select %1558, %cst_4, %1557 : f32
          %1560 = arith.cmpf oeq, %1559, %cst_3 : f32
          %1561 = arith.select %1560, %cst_2, %1559 : f32
          %1562 = arith.cmpf oeq, %1561, %cst_6 : f32
          %1563 = arith.select %1562, %cst_1, %1561 : f32
          %1564 = math.roundeven %1563 : f32
          %1565 = arith.cmpf ult, %1564, %cst_0 : f32
          %1566 = arith.select %1565, %cst_0, %1564 : f32
          %1567 = arith.cmpf ugt, %1566, %cst : f32
          %1568 = arith.select %1567, %cst, %1566 : f32
          %1569 = arith.fptosi %1568 : f32 to i8
          linalg.yield %1569 : i8
        } -> tensor<2x512xi8>
        %1554 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%1553, %1548 : tensor<2x512xi8>, tensor<64x512x16xi8>) outs(%51 : tensor<2x64x16xi32>) {
        ^bb0(%in: i8, %in_485: i8, %out: i32):
          %1556 = arith.extsi %in : i8 to i32
          %1557 = arith.extsi %in_485 : i8 to i32
          %1558 = arith.muli %1556, %1557 : i32
          %1559 = arith.addi %out, %1558 : i32
          linalg.yield %1559 : i32
        } -> tensor<2x64x16xi32>
        %collapsed_483 = tensor.collapse_shape %1554 [[0], [1, 2]] : tensor<2x64x16xi32> into tensor<2x1024xi32>
        %1555 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_483, %1549, %1552 : tensor<2x1024xi32>, tensor<1024xf32>, tensor<2xf32>) outs(%53 : tensor<2x1024xf32>) {
        ^bb0(%in: i32, %in_485: f32, %in_486: f32, %out: f32):
          %1556 = arith.sitofp %in : i32 to f32
          %1557 = arith.mulf %1556, %in_485 : f32
          %1558 = arith.mulf %1557, %in_486 : f32
          linalg.yield %1558 : f32
        } -> tensor<2x1024xf32>
        %inserted_slice_484 = tensor.insert_slice %1555 into %inserted_slice_478[158, 0] [2, 1024] [1, 1] : tensor<2x1024xf32> into tensor<160x1024xf32>
        iree_tensor_ext.dispatch.tensor.store %inserted_slice_484, %24, offsets = [0, 0], sizes = [160, 1024], strides = [1, 1] : tensor<160x1024xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<160x1024xf32>>
        return
      }
    }
  }
}
