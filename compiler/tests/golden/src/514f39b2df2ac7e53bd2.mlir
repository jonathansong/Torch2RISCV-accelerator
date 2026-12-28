hal.executable public @main$async_dispatch_14 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_14_matmul_like_8x2x8x16xD_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2, %arg3)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_14_matmul_like_8x2x8x16xD_i32() {
        %c32_i64 = arith.constant 32 : i64
        %cst = arith.constant 0.0883883461 : f32
        %c0_i64 = arith.constant 0 : i64
        %cst_0 = arith.constant 1.000000e+00 : f32
        %cst_1 = arith.constant 0x7F800000 : f32
        %cst_2 = arith.constant 3.40282347E+38 : f32
        %cst_3 = arith.constant -3.40282347E+38 : f32
        %cst_4 = arith.constant -1.270000e+02 : f32
        %cst_5 = arith.constant 1.270000e+02 : f32
        %cst_6 = arith.constant 0xFF800000 : f32
        %c16 = arith.constant 16 : index
        %c64 = arith.constant 64 : index
        %c2 = arith.constant 2 : index
        %c1 = arith.constant 1 : index
        %cst_7 = arith.constant 0.000000e+00 : f32
        %cst_8 = arith.constant 7.812500e-03 : f32
        %cst_9 = arith.constant 9.99999997E-7 : f32
        %cst_10 = arith.constant 0.00787401571 : f32
        %c0 = arith.constant 0 : index
        %c4096 = arith.constant 4096 : index
        %c4608 = arith.constant 4608 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
        %7 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
        %8 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(8) : i32
        %9 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(9) : i32
        %10 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(10) : i32
        %11 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(11) : i32
        %12 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(12) : i32
        %13 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(13) : i32
        %14 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(14) : i32
        %15 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(15) : i32
        %16 = arith.index_castui %0 : i32 to index
        %17 = arith.index_castui %1 : i32 to index
        %18 = arith.index_castui %2 : i32 to index
        %19 = arith.index_castui %3 : i32 to index
        %20 = arith.index_castui %4 : i32 to index
        %21 = arith.index_castui %5 : i32 to index
        %22 = arith.index_castui %6 : i32 to index
        %23 = arith.index_castui %7 : i32 to index
        %24 = arith.extui %8 : i32 to i64
        %25 = arith.extui %9 : i32 to i64
        %26 = arith.shli %25, %c32_i64 : i64
        %27 = arith.ori %24, %26 : i64
        %28 = arith.index_castui %27 : i64 to index
        %29 = arith.extui %10 : i32 to i64
        %30 = arith.extui %11 : i32 to i64
        %31 = arith.shli %30, %c32_i64 : i64
        %32 = arith.ori %29, %31 : i64
        %33 = arith.index_castui %32 : i64 to index
        %34 = arith.extui %12 : i32 to i64
        %35 = arith.extui %13 : i32 to i64
        %36 = arith.shli %35, %c32_i64 : i64
        %37 = arith.ori %34, %36 : i64
        %38 = arith.index_castui %37 : i64 to index
        %39 = arith.bitcast %14 : i32 to f32
        %40 = arith.index_castui %15 : i32 to index
        %41:12 = util.assume.int 
            %16[<umin = 10304, umax = 10304, udiv = 10304>, <umin = 15488, umax = 15488, udiv = 15488>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>, <umin = 12416, umax = 12416, udiv = 12416>], 
            %17[<umin = 5120, umax = 5120, udiv = 5120>, <umin = 9216, umax = 9216, udiv = 9216>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5120, umax = 5120, udiv = 5120>], 
            %18[<umin = 450560, umax = 450560, udiv = 450560>, <umin = 434176, umax = 434176, udiv = 434176>, <umin = 417792, umax = 417792, udiv = 417792>, <umin = 401408, umax = 401408, udiv = 401408>, <umin = 385024, umax = 385024, udiv = 385024>, <umin = 368640, umax = 368640, udiv = 368640>, <umin = 352256, umax = 352256, udiv = 352256>, <umin = 335872, umax = 335872, udiv = 335872>, <umin = 319488, umax = 319488, udiv = 319488>, <umin = 303104, umax = 303104, udiv = 303104>, <umin = 286720, umax = 286720, udiv = 286720>, <umin = 270336, umax = 270336, udiv = 270336>, <umin = 253952, umax = 253952, udiv = 253952>, <umin = 237568, umax = 237568, udiv = 237568>, <umin = 221184, umax = 221184, udiv = 221184>, <umin = 204800, umax = 204800, udiv = 204800>, <umin = 188416, umax = 188416, udiv = 188416>, <umin = 172032, umax = 172032, udiv = 172032>, <umin = 155648, umax = 155648, udiv = 155648>, <umin = 139264, umax = 139264, udiv = 139264>, <umin = 122880, umax = 122880, udiv = 122880>, <umin = 106496, umax = 106496, udiv = 106496>, <umin = 90112, umax = 90112, udiv = 90112>, <umin = 73728, umax = 73728, udiv = 73728>, <umin = 57344, umax = 57344, udiv = 57344>, <umin = 40960, umax = 40960, udiv = 40960>, <umin = 24576, umax = 24576, udiv = 24576>, <umin = 8192, umax = 8192, udiv = 8192>], 
            %19[<umin = 2245632, umax = 2245632, udiv = 2245632>, <umin = 2220032, umax = 2220032, udiv = 2220032>, <umin = 2194432, umax = 2194432, udiv = 2194432>, <umin = 2168832, umax = 2168832, udiv = 2168832>, <umin = 2143232, umax = 2143232, udiv = 2143232>, <umin = 2117632, umax = 2117632, udiv = 2117632>, <umin = 2092032, umax = 2092032, udiv = 2092032>, <umin = 2066432, umax = 2066432, udiv = 2066432>, <umin = 2040832, umax = 2040832, udiv = 2040832>, <umin = 2015232, umax = 2015232, udiv = 2015232>, <umin = 1989632, umax = 1989632, udiv = 1989632>, <umin = 1964032, umax = 1964032, udiv = 1964032>, <umin = 1938432, umax = 1938432, udiv = 1938432>, <umin = 1912832, umax = 1912832, udiv = 1912832>, <umin = 1887232, umax = 1887232, udiv = 1887232>, <umin = 1861632, umax = 1861632, udiv = 1861632>, <umin = 1836032, umax = 1836032, udiv = 1836032>, <umin = 1810432, umax = 1810432, udiv = 1810432>, <umin = 1784832, umax = 1784832, udiv = 1784832>, <umin = 1759232, umax = 1759232, udiv = 1759232>, <umin = 1733632, umax = 1733632, udiv = 1733632>, <umin = 1708032, umax = 1708032, udiv = 1708032>, <umin = 1682432, umax = 1682432, udiv = 1682432>, <umin = 1656832, umax = 1656832, udiv = 1656832>, <umin = 1631232, umax = 1631232, udiv = 1631232>, <umin = 1605632, umax = 1605632, udiv = 1605632>, <umin = 1580032, umax = 1580032, udiv = 1580032>, <umin = 1554432, umax = 1554432, udiv = 1554432>], 
            %20[<umin = 5172224, umax = 5172224, udiv = 5172224>, <umin = 5164032, umax = 5164032, udiv = 5164032>, <umin = 5155840, umax = 5155840, udiv = 5155840>, <umin = 5147648, umax = 5147648, udiv = 5147648>, <umin = 5139456, umax = 5139456, udiv = 5139456>, <umin = 5131264, umax = 5131264, udiv = 5131264>, <umin = 5123072, umax = 5123072, udiv = 5123072>, <umin = 5114880, umax = 5114880, udiv = 5114880>, <umin = 5106688, umax = 5106688, udiv = 5106688>, <umin = 5098496, umax = 5098496, udiv = 5098496>, <umin = 5090304, umax = 5090304, udiv = 5090304>, <umin = 5082112, umax = 5082112, udiv = 5082112>, <umin = 5073920, umax = 5073920, udiv = 5073920>, <umin = 5065728, umax = 5065728, udiv = 5065728>, <umin = 5057536, umax = 5057536, udiv = 5057536>, <umin = 5049344, umax = 5049344, udiv = 5049344>, <umin = 5041152, umax = 5041152, udiv = 5041152>, <umin = 5032960, umax = 5032960, udiv = 5032960>, <umin = 5024768, umax = 5024768, udiv = 5024768>, <umin = 5016576, umax = 5016576, udiv = 5016576>, <umin = 5008384, umax = 5008384, udiv = 5008384>, <umin = 5000192, umax = 5000192, udiv = 5000192>, <umin = 4992000, umax = 4992000, udiv = 4992000>, <umin = 4983808, umax = 4983808, udiv = 4983808>, <umin = 4975616, umax = 4975616, udiv = 4975616>, <umin = 4967424, umax = 4967424, udiv = 4967424>, <umin = 4959232, umax = 4959232, udiv = 4959232>, <umin = 4951040, umax = 4951040, udiv = 4951040>], 
            %21[<umin = 58720256, umax = 58720256, udiv = 58720256>, <umin = 60833792, umax = 60833792, udiv = 60833792>, <umin = 62947328, umax = 62947328, udiv = 62947328>, <umin = 65060864, umax = 65060864, udiv = 65060864>, <umin = 67174400, umax = 67174400, udiv = 67174400>, <umin = 69287936, umax = 69287936, udiv = 69287936>, <umin = 71401472, umax = 71401472, udiv = 71401472>, <umin = 73515008, umax = 73515008, udiv = 73515008>, <umin = 75628544, umax = 75628544, udiv = 75628544>, <umin = 77742080, umax = 77742080, udiv = 77742080>, <umin = 79855616, umax = 79855616, udiv = 79855616>, <umin = 81969152, umax = 81969152, udiv = 81969152>, <umin = 84082688, umax = 84082688, udiv = 84082688>, <umin = 86196224, umax = 86196224, udiv = 86196224>, <umin = 88309760, umax = 88309760, udiv = 88309760>, <umin = 90423296, umax = 90423296, udiv = 90423296>, <umin = 92536832, umax = 92536832, udiv = 92536832>, <umin = 94650368, umax = 94650368, udiv = 94650368>, <umin = 96763904, umax = 96763904, udiv = 96763904>, <umin = 98877440, umax = 98877440, udiv = 98877440>, <umin = 100990976, umax = 100990976, udiv = 100990976>, <umin = 103104512, umax = 103104512, udiv = 103104512>, <umin = 105218048, umax = 105218048, udiv = 105218048>, <umin = 107331584, umax = 107331584, udiv = 107331584>, <umin = 109445120, umax = 109445120, udiv = 109445120>, <umin = 111558656, umax = 111558656, udiv = 111558656>, <umin = 113672192, umax = 113672192, udiv = 113672192>, <umin = 115785728, umax = 115785728, udiv = 115785728>], 
            %22[<umin = 5184, umax = 5184, udiv = 5184>, <umin = 9280, umax = 9280, udiv = 9280>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>, <umin = 5184, umax = 5184, udiv = 5184>], 
            %23[<umin = 5248, umax = 5248, udiv = 5248>, <umin = 9344, umax = 9344, udiv = 9344>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>, <umin = 5248, umax = 5248, udiv = 5248>], 
            %28<umin = 0, umax = 9007199254740991>, 
            %33<umin = 0, umax = 9007199254740991>, 
            %38<umin = 0, umax = 9007199254740991>, 
            %40[<umin = 0, umax = 0>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 4096, umax = 4096, udiv = 4096>, <umin = 6144, umax = 6144, udiv = 6144>, <umin = 8192, umax = 8192, udiv = 8192>, <umin = 10240, umax = 10240, udiv = 10240>, <umin = 12288, umax = 12288, udiv = 12288>, <umin = 14336, umax = 14336, udiv = 14336>, <umin = 16384, umax = 16384, udiv = 16384>, <umin = 18432, umax = 18432, udiv = 18432>, <umin = 20480, umax = 20480, udiv = 20480>, <umin = 22528, umax = 22528, udiv = 22528>, <umin = 24576, umax = 24576, udiv = 24576>, <umin = 26624, umax = 26624, udiv = 26624>, <umin = 28672, umax = 28672, udiv = 28672>, <umin = 30720, umax = 30720, udiv = 30720>, <umin = 32768, umax = 32768, udiv = 32768>, <umin = 34816, umax = 34816, udiv = 34816>, <umin = 36864, umax = 36864, udiv = 36864>, <umin = 38912, umax = 38912, udiv = 38912>, <umin = 40960, umax = 40960, udiv = 40960>, <umin = 43008, umax = 43008, udiv = 43008>, <umin = 45056, umax = 45056, udiv = 45056>, <umin = 47104, umax = 47104, udiv = 47104>, <umin = 49152, umax = 49152, udiv = 49152>, <umin = 51200, umax = 51200, udiv = 51200>, <umin = 53248, umax = 53248, udiv = 53248>, <umin = 55296, umax = 55296, udiv = 55296>]
          : index, index, index, index, index, index, index, index, index, index, index, index
        %42 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%41#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xi32>>
        %43 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%41#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xf32>>
        %44 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%41#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %45 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%41#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>>
        %46 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4096) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>>
        %47 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4608) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>>
        %48 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%41#4) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x128xf32>>
        %49 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<57344x8x128xi8>>
        %50 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>>
        %51 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%41#5) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x8x2064x16xi8>>
        %52 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%41#6) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %53 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%41#7) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048xi8>>
        %54 = iree_tensor_ext.dispatch.workload.ordinal %41#8, 0 : index
        %55 = iree_tensor_ext.dispatch.workload.ordinal %41#9, 1 : index
        %56 = iree_tensor_ext.dispatch.workload.ordinal %41#10, 2 : index
        %57 = iree_tensor_ext.dispatch.tensor.load %42, offsets = [0], sizes = [2048], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xi32>> -> tensor<2048xi32>
        %58 = iree_tensor_ext.dispatch.tensor.load %43, offsets = [0], sizes = [2048], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xf32>> -> tensor<2048xf32>
        %59 = iree_tensor_ext.dispatch.tensor.load %44, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %60 = iree_tensor_ext.dispatch.tensor.load %45, offsets = [0], sizes = [128], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>> -> tensor<128xf32>
        %61 = iree_tensor_ext.dispatch.tensor.load %46, offsets = [0], sizes = [128], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>> -> tensor<128xf32>
        %62 = iree_tensor_ext.dispatch.tensor.load %47, offsets = [0], sizes = [128], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>> -> tensor<128xf32>
        %63 = iree_tensor_ext.dispatch.tensor.load %48, offsets = [0, 0], sizes = [16, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x128xf32>> -> tensor<16x128xf32>
        %64 = iree_tensor_ext.dispatch.tensor.load %50, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>> -> tensor<i64>
        %65 = util.assume.int %54<umin = 0, umax = 2048> : index
        %66 = util.assume.int %55<umin = 0, umax = 2048> : index
        %67 = util.assume.int %56<umin = 0, umax = 2048> : index
        %68 = tensor.empty() : tensor<2048xf32>
        %69 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%57, %58, %59 : tensor<2048xi32>, tensor<2048xf32>, tensor<f32>) outs(%68 : tensor<2048xf32>) {
        ^bb0(%in: i32, %in_18: f32, %in_19: f32, %out: f32):
          %109 = arith.sitofp %in : i32 to f32
          %110 = arith.mulf %109, %in_18 : f32
          %111 = arith.mulf %in_19, %cst_10 : f32
          %112 = arith.mulf %110, %111 : f32
          linalg.yield %112 : f32
        } -> tensor<2048xf32>
        %expanded = tensor.expand_shape %69 [[0, 1]] output_shape [16, 128] : tensor<2048xf32> into tensor<16x128xf32>
        %70 = tensor.empty() : tensor<16x128xf32>
        %71 = tensor.empty() : tensor<16xf32>
        %72 = linalg.fill ins(%cst_7 : f32) outs(%71 : tensor<16xf32>) -> tensor<16xf32>
        %73 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%expanded : tensor<16x128xf32>) outs(%72 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %109 = arith.mulf %in, %in : f32
          %110 = arith.addf %109, %out : f32
          linalg.yield %110 : f32
        } -> tensor<16xf32>
        %74 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%expanded, %73, %60 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%70 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_18: f32, %in_19: f32, %out: f32):
          %109 = arith.mulf %in_18, %cst_8 : f32
          %110 = arith.addf %109, %cst_9 : f32
          %111 = math.rsqrt %110 : f32
          %112 = arith.mulf %in, %111 : f32
          %113 = arith.mulf %112, %in_19 : f32
          linalg.yield %113 : f32
        } -> tensor<16x128xf32>
        %expanded_11 = tensor.expand_shape %74 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %75 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%68 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %109 = linalg.index 0 : index
          %110 = arith.remsi %109, %c2 : index
          %111 = arith.divsi %109, %c2 : index
          %112 = arith.remsi %111, %c64 : index
          %113 = arith.divsi %111, %c64 : index
          %114 = arith.remsi %113, %c16 : index
          %115 = arith.subi %c1, %110 : index
          %extracted = tensor.extract %expanded_11[%c0, %114, %c0, %112, %115, %c0] : tensor<1x16x1x64x2x1xf32>
          %116 = arith.negf %extracted : f32
          %117 = arith.cmpi eq, %115, %c1 : index
          %118 = arith.select %117, %116, %extracted : f32
          linalg.yield %118 : f32
        } -> tensor<2048xf32>
        %expanded_12 = tensor.expand_shape %75 [[0, 1]] output_shape [16, 128] : tensor<2048xf32> into tensor<16x128xf32>
        %76 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%74, %61, %expanded_12, %62, %63 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>) outs(%70 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_18: f32, %in_19: f32, %in_20: f32, %in_21: f32, %out: f32):
          %109 = arith.mulf %in_19, %in_20 : f32
          %110 = arith.mulf %in, %in_18 : f32
          %111 = arith.addf %110, %109 : f32
          %112 = arith.mulf %111, %in_21 : f32
          linalg.yield %112 : f32
        } -> tensor<16x128xf32>
        %77 = linalg.fill ins(%cst_6 : f32) outs(%71 : tensor<16xf32>) -> tensor<16xf32>
        %78 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%76 : tensor<16x128xf32>) outs(%77 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %109 = math.absf %in : f32
          %110 = arith.maximumf %109, %out : f32
          linalg.yield %110 : f32
        } -> tensor<16xf32>
        %79 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%78 : tensor<16xf32>) outs(%71 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %109 = arith.mulf %in, %cst_10 : f32
          linalg.yield %109 : f32
        } -> tensor<16xf32>
        %expanded_13 = tensor.expand_shape %79 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %80 = tensor.empty() : tensor<16x128xi32>
        %81 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%76, %79 : tensor<16x128xf32>, tensor<16xf32>) outs(%80 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_18: f32, %out: i32):
          %109 = arith.divf %cst_0, %in_18 : f32
          %110 = arith.mulf %in, %109 : f32
          %111 = arith.cmpf une, %110, %110 : f32
          %112 = arith.select %111, %cst_7, %110 : f32
          %113 = arith.cmpf oeq, %112, %cst_1 : f32
          %114 = arith.select %113, %cst_2, %112 : f32
          %115 = arith.cmpf oeq, %114, %cst_6 : f32
          %116 = arith.select %115, %cst_3, %114 : f32
          %117 = math.roundeven %116 : f32
          %118 = arith.cmpf ult, %117, %cst_4 : f32
          %119 = arith.select %118, %cst_4, %117 : f32
          %120 = arith.cmpf ugt, %119, %cst_5 : f32
          %121 = arith.select %120, %cst_5, %119 : f32
          %122 = arith.fptosi %121 : f32 to i8
          %123 = arith.extsi %122 : i8 to i32
          linalg.yield %123 : i32
        } -> tensor<16x128xi32>
        %expanded_14 = tensor.expand_shape %81 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %82 = tensor.empty(%65) : tensor<8x2x?xf32>
        %83 = tensor.empty(%65) : tensor<8x2x?xi64>
        %84 = tensor.empty(%65) : tensor<8x128x?xi32>
        %85 = iree_tensor_ext.dispatch.tensor.load %49, offsets = [%41#11, 0, 0], sizes = [%65, 8, 128], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<57344x8x128xi8>> -> tensor<?x8x128xi8>
        %86 = linalg.fill ins(%c0_i64 : i64) outs(%83 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %87 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%85 : tensor<?x8x128xi8>) outs(%84 : tensor<8x128x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %109 = arith.extsi %in : i8 to i32
          linalg.yield %109 : i32
        } -> tensor<8x128x?xi32>
        %88 = linalg.batch_matmul ins(%expanded_14, %87 : tensor<8x2x128xi32>, tensor<8x128x?xi32>) outs(%86 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %89 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%88, %expanded_13 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%82 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_18: f32, %out: f32):
          %109 = arith.trunci %in : i64 to i32
          %110 = arith.sitofp %109 : i32 to f32
          %111 = arith.mulf %110, %in_18 : f32
          %112 = arith.mulf %111, %cst : f32
          linalg.yield %112 : f32
        } -> tensor<8x2x?xf32>
        %collapsed = tensor.collapse_shape %89 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %90 = tensor.empty(%66) : tensor<16x?xi8>
        %91 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%64, %collapsed : tensor<i64>, tensor<16x?xf32>) outs(%77 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_18: f32, %out: f32):
          %109 = linalg.index 1 : index
          %110 = arith.index_cast %109 : index to i64
          %111 = arith.cmpi sle, %110, %in : i64
          %112 = arith.select %111, %in_18, %cst_6 : f32
          %113 = arith.maximumf %112, %out : f32
          linalg.yield %113 : f32
        } -> tensor<16xf32>
        %92 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%64, %collapsed, %91 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%90 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_18: f32, %in_19: f32, %out: i8):
          %109 = linalg.index 1 : index
          %110 = arith.subf %in_18, %in_19 : f32
          %111 = math.exp %110 : f32
          %112 = arith.index_cast %109 : index to i64
          %113 = arith.cmpi sle, %112, %in : i64
          %114 = arith.select %113, %111, %cst_7 : f32
          %115 = arith.mulf %114, %cst_5 : f32
          %116 = arith.cmpf une, %115, %115 : f32
          %117 = arith.select %116, %cst_7, %115 : f32
          %118 = arith.cmpf oeq, %117, %cst_1 : f32
          %119 = arith.select %118, %cst_2, %117 : f32
          %120 = arith.cmpf oeq, %119, %cst_6 : f32
          %121 = arith.select %120, %cst_3, %119 : f32
          %122 = math.roundeven %121 : f32
          %123 = arith.cmpf ult, %122, %cst_4 : f32
          %124 = arith.select %123, %cst_4, %122 : f32
          %125 = arith.cmpf ugt, %124, %cst_5 : f32
          %126 = arith.select %125, %cst_5, %124 : f32
          %127 = arith.fptosi %126 : f32 to i8
          linalg.yield %127 : i8
        } -> tensor<16x?xi8>
        %expanded_15 = tensor.expand_shape %92 [[0, 1], [2]] output_shape [8, 2, %65] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %93 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%92 : tensor<16x?xi8>) outs(%72 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %109 = arith.sitofp %in : i8 to f32
          %110 = arith.addf %109, %out : f32
          linalg.yield %110 : f32
        } -> tensor<16xf32>
        %expanded_16 = tensor.expand_shape %93 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %94 = tensor.empty() : tensor<8x2x8x16xf32>
        %95 = tensor.empty() : tensor<8x2x8x16xi32>
        %96 = tensor.empty(%67) : tensor<8x8x?x16xi32>
        %97 = iree_tensor_ext.dispatch.tensor.load %51, offsets = [0, 0, 0, 0], sizes = [8, 8, %67, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x8x2064x16xi8>> -> tensor<8x8x?x16xi8>
        %98 = tensor.empty(%66) : tensor<8x2x?xi32>
        %99 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%97 : tensor<8x8x?x16xi8>) outs(%96 : tensor<8x8x?x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %109 = arith.extsi %in : i8 to i32
          linalg.yield %109 : i32
        } -> tensor<8x8x?x16xi32>
        %100 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_15 : tensor<8x2x?xi8>) outs(%98 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %109 = arith.extsi %in : i8 to i32
          linalg.yield %109 : i32
        } -> tensor<8x2x?xi32>
        %101 = linalg.fill ins(%c0_i32 : i32) outs(%95 : tensor<8x2x8x16xi32>) -> tensor<8x2x8x16xi32>
        %102 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%100, %99 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%101 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_18: i32, %out: i32):
          %109 = arith.muli %in, %in_18 : i32
          %110 = arith.addi %109, %out : i32
          linalg.yield %110 : i32
        } -> tensor<8x2x8x16xi32>
        %103 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%102, %expanded_16 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%94 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_18: f32, %out: f32):
          %109 = arith.divf %cst_0, %in_18 : f32
          %110 = arith.mulf %109, %cst_5 : f32
          %111 = arith.sitofp %in : i32 to f32
          %112 = arith.mulf %111, %110 : f32
          %113 = arith.mulf %112, %39 : f32
          linalg.yield %113 : f32
        } -> tensor<8x2x8x16xf32>
        %collapsed_17 = tensor.collapse_shape %103 [[0, 1, 2, 3]] : tensor<8x2x8x16xf32> into tensor<2048xf32>
        %104 = tensor.empty() : tensor<f32>
        %105 = linalg.fill ins(%cst_6 : f32) outs(%104 : tensor<f32>) -> tensor<f32>
        %106 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%collapsed_17 : tensor<2048xf32>) outs(%105 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %109 = math.absf %in : f32
          %110 = arith.maximumf %109, %out : f32
          linalg.yield %110 : f32
        } -> tensor<f32>
        %107 = tensor.empty() : tensor<2048xi8>
        %108 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed_17, %106 : tensor<2048xf32>, tensor<f32>) outs(%107 : tensor<2048xi8>) {
        ^bb0(%in: f32, %in_18: f32, %out: i8):
          %109 = arith.mulf %in_18, %cst_10 : f32
          %110 = arith.divf %cst_0, %109 : f32
          %111 = arith.mulf %in, %110 : f32
          %112 = arith.cmpf une, %111, %111 : f32
          %113 = arith.select %112, %cst_7, %111 : f32
          %114 = arith.cmpf oeq, %113, %cst_1 : f32
          %115 = arith.select %114, %cst_2, %113 : f32
          %116 = arith.cmpf oeq, %115, %cst_6 : f32
          %117 = arith.select %116, %cst_3, %115 : f32
          %118 = math.roundeven %117 : f32
          %119 = arith.cmpf ult, %118, %cst_4 : f32
          %120 = arith.select %119, %cst_4, %118 : f32
          %121 = arith.cmpf ugt, %120, %cst_5 : f32
          %122 = arith.select %121, %cst_5, %120 : f32
          %123 = arith.fptosi %122 : f32 to i8
          linalg.yield %123 : i8
        } -> tensor<2048xi8>
        iree_tensor_ext.dispatch.tensor.store %106, %52, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        iree_tensor_ext.dispatch.tensor.store %108, %53, offsets = [0], sizes = [2048], strides = [1] : tensor<2048xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048xi8>>
        return
      }
    }
  }
}
