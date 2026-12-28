hal.executable public @prefill$async_dispatch_116 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_116_matmul_like_8x2x8x16xD_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2, %arg3)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_116_matmul_like_8x2x8x16xD_i32() {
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
        %cst_7 = arith.constant 0.00787401571 : f32
        %c16 = arith.constant 16 : index
        %c64 = arith.constant 64 : index
        %c2 = arith.constant 2 : index
        %c1 = arith.constant 1 : index
        %cst_8 = arith.constant 0.000000e+00 : f32
        %cst_9 = arith.constant 7.812500e-03 : f32
        %cst_10 = arith.constant 9.99999997E-7 : f32
        %c0 = arith.constant 0 : index
        %c3294720 = arith.constant 3294720 : index
        %c2246144 = arith.constant 2246144 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
        %7 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
        %8 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(8) : i32
        %9 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(9) : i32
        %10 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(10) : i32
        %11 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(11) : i32
        %12 = hal.interface.constant.load layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(12) : i32
        %13 = arith.index_castui %0 : i32 to index
        %14 = arith.index_castui %0 : i32 to index
        %15 = arith.index_castui %1 : i32 to index
        %16 = arith.index_castui %2 : i32 to index
        %17 = arith.index_castui %3 : i32 to index
        %18 = arith.index_castui %4 : i32 to index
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
        %29 = arith.extui %9 : i32 to i64
        %30 = arith.extui %10 : i32 to i64
        %31 = arith.shli %30, %c32_i64 : i64
        %32 = arith.ori %29, %31 : i64
        %33 = arith.index_castui %32 : i64 to index
        %34 = arith.bitcast %11 : i32 to f32
        %35 = arith.index_castui %12 : i32 to index
        %36:10 = util.assume.int 
            %13[<umin = 147520, umax = 147520, udiv = 147520>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 147520, umax = 147520, udiv = 147520>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>], 
            %14[<umin = 147520, umax = 147520, udiv = 147520>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 147520, umax = 147520, udiv = 147520>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>], 
            %15[<umin = 2245632, umax = 2245632, udiv = 2245632>, <umin = 2220032, umax = 2220032, udiv = 2220032>, <umin = 2194432, umax = 2194432, udiv = 2194432>, <umin = 2168832, umax = 2168832, udiv = 2168832>, <umin = 2143232, umax = 2143232, udiv = 2143232>, <umin = 2117632, umax = 2117632, udiv = 2117632>, <umin = 2092032, umax = 2092032, udiv = 2092032>, <umin = 2066432, umax = 2066432, udiv = 2066432>, <umin = 2040832, umax = 2040832, udiv = 2040832>, <umin = 2015232, umax = 2015232, udiv = 2015232>, <umin = 1989632, umax = 1989632, udiv = 1989632>, <umin = 1964032, umax = 1964032, udiv = 1964032>, <umin = 1938432, umax = 1938432, udiv = 1938432>, <umin = 1912832, umax = 1912832, udiv = 1912832>, <umin = 1887232, umax = 1887232, udiv = 1887232>, <umin = 1861632, umax = 1861632, udiv = 1861632>, <umin = 1836032, umax = 1836032, udiv = 1836032>, <umin = 1810432, umax = 1810432, udiv = 1810432>, <umin = 1784832, umax = 1784832, udiv = 1784832>, <umin = 1759232, umax = 1759232, udiv = 1759232>, <umin = 1733632, umax = 1733632, udiv = 1733632>, <umin = 1708032, umax = 1708032, udiv = 1708032>, <umin = 1682432, umax = 1682432, udiv = 1682432>, <umin = 1656832, umax = 1656832, udiv = 1656832>, <umin = 1631232, umax = 1631232, udiv = 1631232>, <umin = 1605632, umax = 1605632, udiv = 1605632>, <umin = 1580032, umax = 1580032, udiv = 1580032>, <umin = 1554432, umax = 1554432, udiv = 1554432>, <umin = 2245632, umax = 2245632, udiv = 2245632>, <umin = 2220032, umax = 2220032, udiv = 2220032>, <umin = 2194432, umax = 2194432, udiv = 2194432>, <umin = 2168832, umax = 2168832, udiv = 2168832>, <umin = 2143232, umax = 2143232, udiv = 2143232>, <umin = 2117632, umax = 2117632, udiv = 2117632>, <umin = 2092032, umax = 2092032, udiv = 2092032>, <umin = 2066432, umax = 2066432, udiv = 2066432>, <umin = 2040832, umax = 2040832, udiv = 2040832>, <umin = 2015232, umax = 2015232, udiv = 2015232>, <umin = 1989632, umax = 1989632, udiv = 1989632>, <umin = 1964032, umax = 1964032, udiv = 1964032>, <umin = 1938432, umax = 1938432, udiv = 1938432>, <umin = 1912832, umax = 1912832, udiv = 1912832>, <umin = 1887232, umax = 1887232, udiv = 1887232>, <umin = 1861632, umax = 1861632, udiv = 1861632>, <umin = 1836032, umax = 1836032, udiv = 1836032>, <umin = 1810432, umax = 1810432, udiv = 1810432>, <umin = 1784832, umax = 1784832, udiv = 1784832>, <umin = 1759232, umax = 1759232, udiv = 1759232>, <umin = 1733632, umax = 1733632, udiv = 1733632>, <umin = 1708032, umax = 1708032, udiv = 1708032>, <umin = 1682432, umax = 1682432, udiv = 1682432>, <umin = 1656832, umax = 1656832, udiv = 1656832>, <umin = 1631232, umax = 1631232, udiv = 1631232>, <umin = 1605632, umax = 1605632, udiv = 1605632>, <umin = 1580032, umax = 1580032, udiv = 1580032>, <umin = 1554432, umax = 1554432, udiv = 1554432>], 
            %16[<umin = 5172224, umax = 5172224, udiv = 5172224>, <umin = 5164032, umax = 5164032, udiv = 5164032>, <umin = 5155840, umax = 5155840, udiv = 5155840>, <umin = 5147648, umax = 5147648, udiv = 5147648>, <umin = 5139456, umax = 5139456, udiv = 5139456>, <umin = 5131264, umax = 5131264, udiv = 5131264>, <umin = 5123072, umax = 5123072, udiv = 5123072>, <umin = 5114880, umax = 5114880, udiv = 5114880>, <umin = 5106688, umax = 5106688, udiv = 5106688>, <umin = 5098496, umax = 5098496, udiv = 5098496>, <umin = 5090304, umax = 5090304, udiv = 5090304>, <umin = 5082112, umax = 5082112, udiv = 5082112>, <umin = 5073920, umax = 5073920, udiv = 5073920>, <umin = 5065728, umax = 5065728, udiv = 5065728>, <umin = 5057536, umax = 5057536, udiv = 5057536>, <umin = 5049344, umax = 5049344, udiv = 5049344>, <umin = 5041152, umax = 5041152, udiv = 5041152>, <umin = 5032960, umax = 5032960, udiv = 5032960>, <umin = 5024768, umax = 5024768, udiv = 5024768>, <umin = 5016576, umax = 5016576, udiv = 5016576>, <umin = 5008384, umax = 5008384, udiv = 5008384>, <umin = 5000192, umax = 5000192, udiv = 5000192>, <umin = 4992000, umax = 4992000, udiv = 4992000>, <umin = 4983808, umax = 4983808, udiv = 4983808>, <umin = 4975616, umax = 4975616, udiv = 4975616>, <umin = 4967424, umax = 4967424, udiv = 4967424>, <umin = 4959232, umax = 4959232, udiv = 4959232>, <umin = 4951040, umax = 4951040, udiv = 4951040>, <umin = 5172224, umax = 5172224, udiv = 5172224>, <umin = 5164032, umax = 5164032, udiv = 5164032>, <umin = 5155840, umax = 5155840, udiv = 5155840>, <umin = 5147648, umax = 5147648, udiv = 5147648>, <umin = 5139456, umax = 5139456, udiv = 5139456>, <umin = 5131264, umax = 5131264, udiv = 5131264>, <umin = 5123072, umax = 5123072, udiv = 5123072>, <umin = 5114880, umax = 5114880, udiv = 5114880>, <umin = 5106688, umax = 5106688, udiv = 5106688>, <umin = 5098496, umax = 5098496, udiv = 5098496>, <umin = 5090304, umax = 5090304, udiv = 5090304>, <umin = 5082112, umax = 5082112, udiv = 5082112>, <umin = 5073920, umax = 5073920, udiv = 5073920>, <umin = 5065728, umax = 5065728, udiv = 5065728>, <umin = 5057536, umax = 5057536, udiv = 5057536>, <umin = 5049344, umax = 5049344, udiv = 5049344>, <umin = 5041152, umax = 5041152, udiv = 5041152>, <umin = 5032960, umax = 5032960, udiv = 5032960>, <umin = 5024768, umax = 5024768, udiv = 5024768>, <umin = 5016576, umax = 5016576, udiv = 5016576>, <umin = 5008384, umax = 5008384, udiv = 5008384>, <umin = 5000192, umax = 5000192, udiv = 5000192>, <umin = 4992000, umax = 4992000, udiv = 4992000>, <umin = 4983808, umax = 4983808, udiv = 4983808>, <umin = 4975616, umax = 4975616, udiv = 4975616>, <umin = 4967424, umax = 4967424, udiv = 4967424>, <umin = 4959232, umax = 4959232, udiv = 4959232>, <umin = 4951040, umax = 4951040, udiv = 4951040>], 
            %17[<umin = 58720256, umax = 58720256, udiv = 58720256>, <umin = 60833792, umax = 60833792, udiv = 60833792>, <umin = 62947328, umax = 62947328, udiv = 62947328>, <umin = 65060864, umax = 65060864, udiv = 65060864>, <umin = 67174400, umax = 67174400, udiv = 67174400>, <umin = 69287936, umax = 69287936, udiv = 69287936>, <umin = 71401472, umax = 71401472, udiv = 71401472>, <umin = 73515008, umax = 73515008, udiv = 73515008>, <umin = 75628544, umax = 75628544, udiv = 75628544>, <umin = 77742080, umax = 77742080, udiv = 77742080>, <umin = 79855616, umax = 79855616, udiv = 79855616>, <umin = 81969152, umax = 81969152, udiv = 81969152>, <umin = 84082688, umax = 84082688, udiv = 84082688>, <umin = 86196224, umax = 86196224, udiv = 86196224>, <umin = 88309760, umax = 88309760, udiv = 88309760>, <umin = 90423296, umax = 90423296, udiv = 90423296>, <umin = 92536832, umax = 92536832, udiv = 92536832>, <umin = 94650368, umax = 94650368, udiv = 94650368>, <umin = 96763904, umax = 96763904, udiv = 96763904>, <umin = 98877440, umax = 98877440, udiv = 98877440>, <umin = 100990976, umax = 100990976, udiv = 100990976>, <umin = 103104512, umax = 103104512, udiv = 103104512>, <umin = 105218048, umax = 105218048, udiv = 105218048>, <umin = 107331584, umax = 107331584, udiv = 107331584>, <umin = 109445120, umax = 109445120, udiv = 109445120>, <umin = 111558656, umax = 111558656, udiv = 111558656>, <umin = 113672192, umax = 113672192, udiv = 113672192>, <umin = 115785728, umax = 115785728, udiv = 115785728>, <umin = 58720256, umax = 58720256, udiv = 58720256>, <umin = 60833792, umax = 60833792, udiv = 60833792>, <umin = 62947328, umax = 62947328, udiv = 62947328>, <umin = 65060864, umax = 65060864, udiv = 65060864>, <umin = 67174400, umax = 67174400, udiv = 67174400>, <umin = 69287936, umax = 69287936, udiv = 69287936>, <umin = 71401472, umax = 71401472, udiv = 71401472>, <umin = 73515008, umax = 73515008, udiv = 73515008>, <umin = 75628544, umax = 75628544, udiv = 75628544>, <umin = 77742080, umax = 77742080, udiv = 77742080>, <umin = 79855616, umax = 79855616, udiv = 79855616>, <umin = 81969152, umax = 81969152, udiv = 81969152>, <umin = 84082688, umax = 84082688, udiv = 84082688>, <umin = 86196224, umax = 86196224, udiv = 86196224>, <umin = 88309760, umax = 88309760, udiv = 88309760>, <umin = 90423296, umax = 90423296, udiv = 90423296>, <umin = 92536832, umax = 92536832, udiv = 92536832>, <umin = 94650368, umax = 94650368, udiv = 94650368>, <umin = 96763904, umax = 96763904, udiv = 96763904>, <umin = 98877440, umax = 98877440, udiv = 98877440>, <umin = 100990976, umax = 100990976, udiv = 100990976>, <umin = 103104512, umax = 103104512, udiv = 103104512>, <umin = 105218048, umax = 105218048, udiv = 105218048>, <umin = 107331584, umax = 107331584, udiv = 107331584>, <umin = 109445120, umax = 109445120, udiv = 109445120>, <umin = 111558656, umax = 111558656, udiv = 111558656>, <umin = 113672192, umax = 113672192, udiv = 113672192>, <umin = 115785728, umax = 115785728, udiv = 115785728>], 
            %18[<umin = 345152, umax = 345152, udiv = 345152>, <umin = 212992, umax = 212992, udiv = 212992>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 262144, umax = 262144, udiv = 262144>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 212992, umax = 212992, udiv = 212992>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 345152, umax = 345152, udiv = 345152>, <umin = 262144, umax = 262144, udiv = 262144>], 
            %23<umin = 0, umax = 9007199254740991>, 
            %28<umin = 0, umax = 9007199254740991>, 
            %33<umin = 0, umax = 9007199254740991>, 
            %35[<umin = 0, umax = 0>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 4096, umax = 4096, udiv = 4096>, <umin = 6144, umax = 6144, udiv = 6144>, <umin = 8192, umax = 8192, udiv = 8192>, <umin = 10240, umax = 10240, udiv = 10240>, <umin = 12288, umax = 12288, udiv = 12288>, <umin = 14336, umax = 14336, udiv = 14336>, <umin = 16384, umax = 16384, udiv = 16384>, <umin = 18432, umax = 18432, udiv = 18432>, <umin = 20480, umax = 20480, udiv = 20480>, <umin = 22528, umax = 22528, udiv = 22528>, <umin = 24576, umax = 24576, udiv = 24576>, <umin = 26624, umax = 26624, udiv = 26624>, <umin = 28672, umax = 28672, udiv = 28672>, <umin = 30720, umax = 30720, udiv = 30720>, <umin = 32768, umax = 32768, udiv = 32768>, <umin = 34816, umax = 34816, udiv = 34816>, <umin = 36864, umax = 36864, udiv = 36864>, <umin = 38912, umax = 38912, udiv = 38912>, <umin = 40960, umax = 40960, udiv = 40960>, <umin = 43008, umax = 43008, udiv = 43008>, <umin = 45056, umax = 45056, udiv = 45056>, <umin = 47104, umax = 47104, udiv = 47104>, <umin = 49152, umax = 49152, udiv = 49152>, <umin = 51200, umax = 51200, udiv = 51200>, <umin = 53248, umax = 53248, udiv = 53248>, <umin = 55296, umax = 55296, udiv = 55296>, <umin = 0, umax = 0>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 4096, umax = 4096, udiv = 4096>, <umin = 6144, umax = 6144, udiv = 6144>, <umin = 8192, umax = 8192, udiv = 8192>, <umin = 10240, umax = 10240, udiv = 10240>, <umin = 12288, umax = 12288, udiv = 12288>, <umin = 14336, umax = 14336, udiv = 14336>, <umin = 16384, umax = 16384, udiv = 16384>, <umin = 18432, umax = 18432, udiv = 18432>, <umin = 20480, umax = 20480, udiv = 20480>, <umin = 22528, umax = 22528, udiv = 22528>, <umin = 24576, umax = 24576, udiv = 24576>, <umin = 26624, umax = 26624, udiv = 26624>, <umin = 28672, umax = 28672, udiv = 28672>, <umin = 30720, umax = 30720, udiv = 30720>, <umin = 32768, umax = 32768, udiv = 32768>, <umin = 34816, umax = 34816, udiv = 34816>, <umin = 36864, umax = 36864, udiv = 36864>, <umin = 38912, umax = 38912, udiv = 38912>, <umin = 40960, umax = 40960, udiv = 40960>, <umin = 43008, umax = 43008, udiv = 43008>, <umin = 45056, umax = 45056, udiv = 45056>, <umin = 47104, umax = 47104, udiv = 47104>, <umin = 49152, umax = 49152, udiv = 49152>, <umin = 51200, umax = 51200, udiv = 51200>, <umin = 53248, umax = 53248, udiv = 53248>, <umin = 55296, umax = 55296, udiv = 55296>]
          : index, index, index, index, index, index, index, index, index, index
        %37 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%36#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x128x16xf32>>
        %38 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%36#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>>
        %39 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%36#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>>
        %40 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>>
        %41 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c3294720) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x128xf32>>
        %42 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2246144) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x128xf32>>
        %43 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%36#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x128xf32>>
        %44 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<57344x8x128xi8>>
        %45 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%36#4) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x8x2064x16xi8>>
        %46 = hal.interface.binding.subspan layout(<constants = 13, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%36#5) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x8x16xf32>>
        %47 = iree_tensor_ext.dispatch.workload.ordinal %36#6, 0 : index
        %48 = iree_tensor_ext.dispatch.workload.ordinal %36#7, 1 : index
        %49 = iree_tensor_ext.dispatch.workload.ordinal %36#8, 2 : index
        %50 = iree_tensor_ext.dispatch.tensor.load %37, offsets = [0, 0, 0], sizes = [16, 128, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x128x16xf32>> -> tensor<16x128x16xf32>
        %51 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0], sizes = [128], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>> -> tensor<128xf32>
        %52 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [0, 0], sizes = [2048, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x128xf32>> -> tensor<2048x128xf32>
        %53 = iree_tensor_ext.dispatch.tensor.load %42, offsets = [0, 0], sizes = [2048, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x128xf32>> -> tensor<2048x128xf32>
        %54 = iree_tensor_ext.dispatch.tensor.load %43, offsets = [0, 0], sizes = [16, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x128xf32>> -> tensor<16x128xf32>
        %55 = util.assume.int %47<umin = 0, umax = 2048> : index
        %56 = util.assume.int %48<umin = 0, umax = 2048> : index
        %57 = util.assume.int %49<umin = 0, umax = 2048> : index
        %collapsed = tensor.collapse_shape %50 [[0], [1, 2]] : tensor<16x128x16xf32> into tensor<16x2048xf32>
        %expanded = tensor.expand_shape %collapsed [[0, 1], [2, 3, 4]] output_shape [1, 16, 8, 2, 128] : tensor<16x2048xf32> into tensor<1x16x8x2x128xf32>
        %extracted_slice = tensor.extract_slice %expanded[0, 0, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_11 = tensor.collapse_shape %extracted_slice [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %58 = tensor.empty() : tensor<16x128xf32>
        %59 = tensor.empty() : tensor<16xf32>
        %60 = iree_tensor_ext.dispatch.tensor.load %38, offsets = [0, 0, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %61 = linalg.fill ins(%cst_8 : f32) outs(%59 : tensor<16xf32>) -> tensor<16xf32>
        %62 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%60 : tensor<16x128xf32>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %in : f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %63 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_11, %62, %51 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %out: f32):
          %383 = arith.mulf %in_154, %cst_9 : f32
          %384 = arith.addf %383, %cst_10 : f32
          %385 = math.rsqrt %384 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.mulf %386, %in_155 : f32
          linalg.yield %387 : f32
        } -> tensor<16x128xf32>
        %expanded_12 = tensor.expand_shape %63 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %64 = tensor.empty() : tensor<2048xf32>
        %65 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%64 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %383 = linalg.index 0 : index
          %384 = arith.remsi %383, %c2 : index
          %385 = arith.divsi %383, %c2 : index
          %386 = arith.remsi %385, %c64 : index
          %387 = arith.divsi %385, %c64 : index
          %388 = arith.remsi %387, %c16 : index
          %389 = arith.subi %c1, %384 : index
          %extracted = tensor.extract %expanded_12[%c0, %388, %c0, %386, %389, %c0] : tensor<1x16x1x64x2x1xf32>
          %390 = arith.negf %extracted : f32
          %391 = arith.cmpi eq, %389, %c1 : index
          %392 = arith.select %391, %390, %extracted : f32
          linalg.yield %392 : f32
        } -> tensor<2048xf32>
        %expanded_13 = tensor.expand_shape %65 [[0, 1]] output_shape [16, 128] : tensor<2048xf32> into tensor<16x128xf32>
        %extracted_slice_14 = tensor.extract_slice %expanded[0, 1, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_15 = tensor.collapse_shape %extracted_slice_14 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %66 = iree_tensor_ext.dispatch.tensor.load %38, offsets = [0, 1, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %67 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%66 : tensor<16x128xf32>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %in : f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %68 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_15, %67, %51 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %out: f32):
          %383 = arith.mulf %in_154, %cst_9 : f32
          %384 = arith.addf %383, %cst_10 : f32
          %385 = math.rsqrt %384 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.mulf %386, %in_155 : f32
          linalg.yield %387 : f32
        } -> tensor<16x128xf32>
        %expanded_16 = tensor.expand_shape %68 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %69 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%64 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %383 = linalg.index 0 : index
          %384 = arith.remsi %383, %c2 : index
          %385 = arith.divsi %383, %c2 : index
          %386 = arith.remsi %385, %c64 : index
          %387 = arith.divsi %385, %c64 : index
          %388 = arith.remsi %387, %c16 : index
          %389 = arith.subi %c1, %384 : index
          %extracted = tensor.extract %expanded_16[%c0, %388, %c0, %386, %389, %c0] : tensor<1x16x1x64x2x1xf32>
          %390 = arith.negf %extracted : f32
          %391 = arith.cmpi eq, %389, %c1 : index
          %392 = arith.select %391, %390, %extracted : f32
          linalg.yield %392 : f32
        } -> tensor<2048xf32>
        %expanded_17 = tensor.expand_shape %69 [[0, 1]] output_shape [16, 128] : tensor<2048xf32> into tensor<16x128xf32>
        %extracted_slice_18 = tensor.extract_slice %expanded[0, 2, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_19 = tensor.collapse_shape %extracted_slice_18 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %70 = iree_tensor_ext.dispatch.tensor.load %38, offsets = [0, 2, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %71 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%70 : tensor<16x128xf32>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %in : f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %72 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_19, %71, %51 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %out: f32):
          %383 = arith.mulf %in_154, %cst_9 : f32
          %384 = arith.addf %383, %cst_10 : f32
          %385 = math.rsqrt %384 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.mulf %386, %in_155 : f32
          linalg.yield %387 : f32
        } -> tensor<16x128xf32>
        %expanded_20 = tensor.expand_shape %72 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %73 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%64 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %383 = linalg.index 0 : index
          %384 = arith.remsi %383, %c2 : index
          %385 = arith.divsi %383, %c2 : index
          %386 = arith.remsi %385, %c64 : index
          %387 = arith.divsi %385, %c64 : index
          %388 = arith.remsi %387, %c16 : index
          %389 = arith.subi %c1, %384 : index
          %extracted = tensor.extract %expanded_20[%c0, %388, %c0, %386, %389, %c0] : tensor<1x16x1x64x2x1xf32>
          %390 = arith.negf %extracted : f32
          %391 = arith.cmpi eq, %389, %c1 : index
          %392 = arith.select %391, %390, %extracted : f32
          linalg.yield %392 : f32
        } -> tensor<2048xf32>
        %expanded_21 = tensor.expand_shape %73 [[0, 1]] output_shape [16, 128] : tensor<2048xf32> into tensor<16x128xf32>
        %extracted_slice_22 = tensor.extract_slice %expanded[0, 3, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_23 = tensor.collapse_shape %extracted_slice_22 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %74 = iree_tensor_ext.dispatch.tensor.load %38, offsets = [0, 3, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %75 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%74 : tensor<16x128xf32>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %in : f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %76 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_23, %75, %51 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %out: f32):
          %383 = arith.mulf %in_154, %cst_9 : f32
          %384 = arith.addf %383, %cst_10 : f32
          %385 = math.rsqrt %384 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.mulf %386, %in_155 : f32
          linalg.yield %387 : f32
        } -> tensor<16x128xf32>
        %expanded_24 = tensor.expand_shape %76 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %77 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%64 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %383 = linalg.index 0 : index
          %384 = arith.remsi %383, %c2 : index
          %385 = arith.divsi %383, %c2 : index
          %386 = arith.remsi %385, %c64 : index
          %387 = arith.divsi %385, %c64 : index
          %388 = arith.remsi %387, %c16 : index
          %389 = arith.subi %c1, %384 : index
          %extracted = tensor.extract %expanded_24[%c0, %388, %c0, %386, %389, %c0] : tensor<1x16x1x64x2x1xf32>
          %390 = arith.negf %extracted : f32
          %391 = arith.cmpi eq, %389, %c1 : index
          %392 = arith.select %391, %390, %extracted : f32
          linalg.yield %392 : f32
        } -> tensor<2048xf32>
        %expanded_25 = tensor.expand_shape %77 [[0, 1]] output_shape [16, 128] : tensor<2048xf32> into tensor<16x128xf32>
        %extracted_slice_26 = tensor.extract_slice %expanded[0, 4, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_27 = tensor.collapse_shape %extracted_slice_26 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %78 = iree_tensor_ext.dispatch.tensor.load %38, offsets = [0, 4, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %79 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%78 : tensor<16x128xf32>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %in : f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %80 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_27, %79, %51 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %out: f32):
          %383 = arith.mulf %in_154, %cst_9 : f32
          %384 = arith.addf %383, %cst_10 : f32
          %385 = math.rsqrt %384 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.mulf %386, %in_155 : f32
          linalg.yield %387 : f32
        } -> tensor<16x128xf32>
        %expanded_28 = tensor.expand_shape %80 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %81 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%64 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %383 = linalg.index 0 : index
          %384 = arith.remsi %383, %c2 : index
          %385 = arith.divsi %383, %c2 : index
          %386 = arith.remsi %385, %c64 : index
          %387 = arith.divsi %385, %c64 : index
          %388 = arith.remsi %387, %c16 : index
          %389 = arith.subi %c1, %384 : index
          %extracted = tensor.extract %expanded_28[%c0, %388, %c0, %386, %389, %c0] : tensor<1x16x1x64x2x1xf32>
          %390 = arith.negf %extracted : f32
          %391 = arith.cmpi eq, %389, %c1 : index
          %392 = arith.select %391, %390, %extracted : f32
          linalg.yield %392 : f32
        } -> tensor<2048xf32>
        %expanded_29 = tensor.expand_shape %81 [[0, 1]] output_shape [16, 128] : tensor<2048xf32> into tensor<16x128xf32>
        %extracted_slice_30 = tensor.extract_slice %expanded[0, 5, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_31 = tensor.collapse_shape %extracted_slice_30 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %82 = iree_tensor_ext.dispatch.tensor.load %38, offsets = [0, 5, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %83 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%82 : tensor<16x128xf32>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %in : f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %84 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_31, %83, %51 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %out: f32):
          %383 = arith.mulf %in_154, %cst_9 : f32
          %384 = arith.addf %383, %cst_10 : f32
          %385 = math.rsqrt %384 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.mulf %386, %in_155 : f32
          linalg.yield %387 : f32
        } -> tensor<16x128xf32>
        %expanded_32 = tensor.expand_shape %84 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %85 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%64 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %383 = linalg.index 0 : index
          %384 = arith.remsi %383, %c2 : index
          %385 = arith.divsi %383, %c2 : index
          %386 = arith.remsi %385, %c64 : index
          %387 = arith.divsi %385, %c64 : index
          %388 = arith.remsi %387, %c16 : index
          %389 = arith.subi %c1, %384 : index
          %extracted = tensor.extract %expanded_32[%c0, %388, %c0, %386, %389, %c0] : tensor<1x16x1x64x2x1xf32>
          %390 = arith.negf %extracted : f32
          %391 = arith.cmpi eq, %389, %c1 : index
          %392 = arith.select %391, %390, %extracted : f32
          linalg.yield %392 : f32
        } -> tensor<2048xf32>
        %expanded_33 = tensor.expand_shape %85 [[0, 1]] output_shape [16, 128] : tensor<2048xf32> into tensor<16x128xf32>
        %extracted_slice_34 = tensor.extract_slice %expanded[0, 6, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_35 = tensor.collapse_shape %extracted_slice_34 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %86 = iree_tensor_ext.dispatch.tensor.load %38, offsets = [0, 6, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %87 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%86 : tensor<16x128xf32>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %in : f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %88 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_35, %87, %51 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %out: f32):
          %383 = arith.mulf %in_154, %cst_9 : f32
          %384 = arith.addf %383, %cst_10 : f32
          %385 = math.rsqrt %384 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.mulf %386, %in_155 : f32
          linalg.yield %387 : f32
        } -> tensor<16x128xf32>
        %expanded_36 = tensor.expand_shape %88 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %89 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%64 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %383 = linalg.index 0 : index
          %384 = arith.remsi %383, %c2 : index
          %385 = arith.divsi %383, %c2 : index
          %386 = arith.remsi %385, %c64 : index
          %387 = arith.divsi %385, %c64 : index
          %388 = arith.remsi %387, %c16 : index
          %389 = arith.subi %c1, %384 : index
          %extracted = tensor.extract %expanded_36[%c0, %388, %c0, %386, %389, %c0] : tensor<1x16x1x64x2x1xf32>
          %390 = arith.negf %extracted : f32
          %391 = arith.cmpi eq, %389, %c1 : index
          %392 = arith.select %391, %390, %extracted : f32
          linalg.yield %392 : f32
        } -> tensor<2048xf32>
        %expanded_37 = tensor.expand_shape %89 [[0, 1]] output_shape [16, 128] : tensor<2048xf32> into tensor<16x128xf32>
        %extracted_slice_38 = tensor.extract_slice %expanded[0, 7, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_39 = tensor.collapse_shape %extracted_slice_38 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %90 = iree_tensor_ext.dispatch.tensor.load %38, offsets = [0, 7, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %91 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%90 : tensor<16x128xf32>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %in : f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %92 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_39, %91, %51 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %out: f32):
          %383 = arith.mulf %in_154, %cst_9 : f32
          %384 = arith.addf %383, %cst_10 : f32
          %385 = math.rsqrt %384 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.mulf %386, %in_155 : f32
          linalg.yield %387 : f32
        } -> tensor<16x128xf32>
        %expanded_40 = tensor.expand_shape %92 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %93 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%64 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %383 = linalg.index 0 : index
          %384 = arith.remsi %383, %c2 : index
          %385 = arith.divsi %383, %c2 : index
          %386 = arith.remsi %385, %c64 : index
          %387 = arith.divsi %385, %c64 : index
          %388 = arith.remsi %387, %c16 : index
          %389 = arith.subi %c1, %384 : index
          %extracted = tensor.extract %expanded_40[%c0, %388, %c0, %386, %389, %c0] : tensor<1x16x1x64x2x1xf32>
          %390 = arith.negf %extracted : f32
          %391 = arith.cmpi eq, %389, %c1 : index
          %392 = arith.select %391, %390, %extracted : f32
          linalg.yield %392 : f32
        } -> tensor<2048xf32>
        %expanded_41 = tensor.expand_shape %93 [[0, 1]] output_shape [16, 128] : tensor<2048xf32> into tensor<16x128xf32>
        %extracted_slice_42 = tensor.extract_slice %expanded[0, 8, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_43 = tensor.collapse_shape %extracted_slice_42 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %94 = iree_tensor_ext.dispatch.tensor.load %38, offsets = [0, 8, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %95 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%94 : tensor<16x128xf32>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %in : f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %96 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_43, %95, %51 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %out: f32):
          %383 = arith.mulf %in_154, %cst_9 : f32
          %384 = arith.addf %383, %cst_10 : f32
          %385 = math.rsqrt %384 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.mulf %386, %in_155 : f32
          linalg.yield %387 : f32
        } -> tensor<16x128xf32>
        %expanded_44 = tensor.expand_shape %96 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %97 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%64 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %383 = linalg.index 0 : index
          %384 = arith.remsi %383, %c2 : index
          %385 = arith.divsi %383, %c2 : index
          %386 = arith.remsi %385, %c64 : index
          %387 = arith.divsi %385, %c64 : index
          %388 = arith.remsi %387, %c16 : index
          %389 = arith.subi %c1, %384 : index
          %extracted = tensor.extract %expanded_44[%c0, %388, %c0, %386, %389, %c0] : tensor<1x16x1x64x2x1xf32>
          %390 = arith.negf %extracted : f32
          %391 = arith.cmpi eq, %389, %c1 : index
          %392 = arith.select %391, %390, %extracted : f32
          linalg.yield %392 : f32
        } -> tensor<2048xf32>
        %expanded_45 = tensor.expand_shape %97 [[0, 1]] output_shape [16, 128] : tensor<2048xf32> into tensor<16x128xf32>
        %extracted_slice_46 = tensor.extract_slice %expanded[0, 9, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_47 = tensor.collapse_shape %extracted_slice_46 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %98 = iree_tensor_ext.dispatch.tensor.load %38, offsets = [0, 9, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %99 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%98 : tensor<16x128xf32>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %in : f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %100 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_47, %99, %51 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %out: f32):
          %383 = arith.mulf %in_154, %cst_9 : f32
          %384 = arith.addf %383, %cst_10 : f32
          %385 = math.rsqrt %384 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.mulf %386, %in_155 : f32
          linalg.yield %387 : f32
        } -> tensor<16x128xf32>
        %expanded_48 = tensor.expand_shape %100 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %101 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%64 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %383 = linalg.index 0 : index
          %384 = arith.remsi %383, %c2 : index
          %385 = arith.divsi %383, %c2 : index
          %386 = arith.remsi %385, %c64 : index
          %387 = arith.divsi %385, %c64 : index
          %388 = arith.remsi %387, %c16 : index
          %389 = arith.subi %c1, %384 : index
          %extracted = tensor.extract %expanded_48[%c0, %388, %c0, %386, %389, %c0] : tensor<1x16x1x64x2x1xf32>
          %390 = arith.negf %extracted : f32
          %391 = arith.cmpi eq, %389, %c1 : index
          %392 = arith.select %391, %390, %extracted : f32
          linalg.yield %392 : f32
        } -> tensor<2048xf32>
        %expanded_49 = tensor.expand_shape %101 [[0, 1]] output_shape [16, 128] : tensor<2048xf32> into tensor<16x128xf32>
        %extracted_slice_50 = tensor.extract_slice %expanded[0, 10, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_51 = tensor.collapse_shape %extracted_slice_50 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %102 = iree_tensor_ext.dispatch.tensor.load %38, offsets = [0, 10, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %103 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%102 : tensor<16x128xf32>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %in : f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %104 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_51, %103, %51 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %out: f32):
          %383 = arith.mulf %in_154, %cst_9 : f32
          %384 = arith.addf %383, %cst_10 : f32
          %385 = math.rsqrt %384 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.mulf %386, %in_155 : f32
          linalg.yield %387 : f32
        } -> tensor<16x128xf32>
        %expanded_52 = tensor.expand_shape %104 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %105 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%64 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %383 = linalg.index 0 : index
          %384 = arith.remsi %383, %c2 : index
          %385 = arith.divsi %383, %c2 : index
          %386 = arith.remsi %385, %c64 : index
          %387 = arith.divsi %385, %c64 : index
          %388 = arith.remsi %387, %c16 : index
          %389 = arith.subi %c1, %384 : index
          %extracted = tensor.extract %expanded_52[%c0, %388, %c0, %386, %389, %c0] : tensor<1x16x1x64x2x1xf32>
          %390 = arith.negf %extracted : f32
          %391 = arith.cmpi eq, %389, %c1 : index
          %392 = arith.select %391, %390, %extracted : f32
          linalg.yield %392 : f32
        } -> tensor<2048xf32>
        %expanded_53 = tensor.expand_shape %105 [[0, 1]] output_shape [16, 128] : tensor<2048xf32> into tensor<16x128xf32>
        %extracted_slice_54 = tensor.extract_slice %expanded[0, 11, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_55 = tensor.collapse_shape %extracted_slice_54 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %106 = iree_tensor_ext.dispatch.tensor.load %38, offsets = [0, 11, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %107 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%106 : tensor<16x128xf32>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %in : f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %108 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_55, %107, %51 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %out: f32):
          %383 = arith.mulf %in_154, %cst_9 : f32
          %384 = arith.addf %383, %cst_10 : f32
          %385 = math.rsqrt %384 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.mulf %386, %in_155 : f32
          linalg.yield %387 : f32
        } -> tensor<16x128xf32>
        %expanded_56 = tensor.expand_shape %108 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %109 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%64 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %383 = linalg.index 0 : index
          %384 = arith.remsi %383, %c2 : index
          %385 = arith.divsi %383, %c2 : index
          %386 = arith.remsi %385, %c64 : index
          %387 = arith.divsi %385, %c64 : index
          %388 = arith.remsi %387, %c16 : index
          %389 = arith.subi %c1, %384 : index
          %extracted = tensor.extract %expanded_56[%c0, %388, %c0, %386, %389, %c0] : tensor<1x16x1x64x2x1xf32>
          %390 = arith.negf %extracted : f32
          %391 = arith.cmpi eq, %389, %c1 : index
          %392 = arith.select %391, %390, %extracted : f32
          linalg.yield %392 : f32
        } -> tensor<2048xf32>
        %expanded_57 = tensor.expand_shape %109 [[0, 1]] output_shape [16, 128] : tensor<2048xf32> into tensor<16x128xf32>
        %extracted_slice_58 = tensor.extract_slice %expanded[0, 12, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_59 = tensor.collapse_shape %extracted_slice_58 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %110 = iree_tensor_ext.dispatch.tensor.load %38, offsets = [0, 12, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %111 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%110 : tensor<16x128xf32>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %in : f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %112 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_59, %111, %51 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %out: f32):
          %383 = arith.mulf %in_154, %cst_9 : f32
          %384 = arith.addf %383, %cst_10 : f32
          %385 = math.rsqrt %384 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.mulf %386, %in_155 : f32
          linalg.yield %387 : f32
        } -> tensor<16x128xf32>
        %expanded_60 = tensor.expand_shape %112 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %113 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%64 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %383 = linalg.index 0 : index
          %384 = arith.remsi %383, %c2 : index
          %385 = arith.divsi %383, %c2 : index
          %386 = arith.remsi %385, %c64 : index
          %387 = arith.divsi %385, %c64 : index
          %388 = arith.remsi %387, %c16 : index
          %389 = arith.subi %c1, %384 : index
          %extracted = tensor.extract %expanded_60[%c0, %388, %c0, %386, %389, %c0] : tensor<1x16x1x64x2x1xf32>
          %390 = arith.negf %extracted : f32
          %391 = arith.cmpi eq, %389, %c1 : index
          %392 = arith.select %391, %390, %extracted : f32
          linalg.yield %392 : f32
        } -> tensor<2048xf32>
        %expanded_61 = tensor.expand_shape %113 [[0, 1]] output_shape [16, 128] : tensor<2048xf32> into tensor<16x128xf32>
        %extracted_slice_62 = tensor.extract_slice %expanded[0, 13, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_63 = tensor.collapse_shape %extracted_slice_62 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %114 = iree_tensor_ext.dispatch.tensor.load %38, offsets = [0, 13, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %115 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%114 : tensor<16x128xf32>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %in : f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %116 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_63, %115, %51 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %out: f32):
          %383 = arith.mulf %in_154, %cst_9 : f32
          %384 = arith.addf %383, %cst_10 : f32
          %385 = math.rsqrt %384 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.mulf %386, %in_155 : f32
          linalg.yield %387 : f32
        } -> tensor<16x128xf32>
        %expanded_64 = tensor.expand_shape %116 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %117 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%64 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %383 = linalg.index 0 : index
          %384 = arith.remsi %383, %c2 : index
          %385 = arith.divsi %383, %c2 : index
          %386 = arith.remsi %385, %c64 : index
          %387 = arith.divsi %385, %c64 : index
          %388 = arith.remsi %387, %c16 : index
          %389 = arith.subi %c1, %384 : index
          %extracted = tensor.extract %expanded_64[%c0, %388, %c0, %386, %389, %c0] : tensor<1x16x1x64x2x1xf32>
          %390 = arith.negf %extracted : f32
          %391 = arith.cmpi eq, %389, %c1 : index
          %392 = arith.select %391, %390, %extracted : f32
          linalg.yield %392 : f32
        } -> tensor<2048xf32>
        %expanded_65 = tensor.expand_shape %117 [[0, 1]] output_shape [16, 128] : tensor<2048xf32> into tensor<16x128xf32>
        %extracted_slice_66 = tensor.extract_slice %expanded[0, 14, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_67 = tensor.collapse_shape %extracted_slice_66 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %118 = iree_tensor_ext.dispatch.tensor.load %38, offsets = [0, 14, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %119 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%118 : tensor<16x128xf32>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %in : f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %120 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_67, %119, %51 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %out: f32):
          %383 = arith.mulf %in_154, %cst_9 : f32
          %384 = arith.addf %383, %cst_10 : f32
          %385 = math.rsqrt %384 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.mulf %386, %in_155 : f32
          linalg.yield %387 : f32
        } -> tensor<16x128xf32>
        %expanded_68 = tensor.expand_shape %120 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %121 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%64 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %383 = linalg.index 0 : index
          %384 = arith.remsi %383, %c2 : index
          %385 = arith.divsi %383, %c2 : index
          %386 = arith.remsi %385, %c64 : index
          %387 = arith.divsi %385, %c64 : index
          %388 = arith.remsi %387, %c16 : index
          %389 = arith.subi %c1, %384 : index
          %extracted = tensor.extract %expanded_68[%c0, %388, %c0, %386, %389, %c0] : tensor<1x16x1x64x2x1xf32>
          %390 = arith.negf %extracted : f32
          %391 = arith.cmpi eq, %389, %c1 : index
          %392 = arith.select %391, %390, %extracted : f32
          linalg.yield %392 : f32
        } -> tensor<2048xf32>
        %expanded_69 = tensor.expand_shape %121 [[0, 1]] output_shape [16, 128] : tensor<2048xf32> into tensor<16x128xf32>
        %extracted_slice_70 = tensor.extract_slice %expanded[0, 15, 0, 0, 0] [1, 1, 8, 2, 128] [1, 1, 1, 1, 1] : tensor<1x16x8x2x128xf32> to tensor<8x2x128xf32>
        %collapsed_71 = tensor.collapse_shape %extracted_slice_70 [[0, 1], [2]] : tensor<8x2x128xf32> into tensor<16x128xf32>
        %122 = iree_tensor_ext.dispatch.tensor.load %38, offsets = [0, 15, 0, 0], sizes = [1, 1, 16, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x16x128xf32>> -> tensor<16x128xf32>
        %123 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%122 : tensor<16x128xf32>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %in : f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %124 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%collapsed_71, %123, %51 : tensor<16x128xf32>, tensor<16xf32>, tensor<128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %out: f32):
          %383 = arith.mulf %in_154, %cst_9 : f32
          %384 = arith.addf %383, %cst_10 : f32
          %385 = math.rsqrt %384 : f32
          %386 = arith.mulf %in, %385 : f32
          %387 = arith.mulf %386, %in_155 : f32
          linalg.yield %387 : f32
        } -> tensor<16x128xf32>
        %expanded_72 = tensor.expand_shape %124 [[0, 1, 2], [3, 4, 5]] output_shape [1, 16, 1, 64, 2, 1] : tensor<16x128xf32> into tensor<1x16x1x64x2x1xf32>
        %125 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%64 : tensor<2048xf32>) {
        ^bb0(%out: f32):
          %383 = linalg.index 0 : index
          %384 = arith.remsi %383, %c2 : index
          %385 = arith.divsi %383, %c2 : index
          %386 = arith.remsi %385, %c64 : index
          %387 = arith.divsi %385, %c64 : index
          %388 = arith.remsi %387, %c16 : index
          %389 = arith.subi %c1, %384 : index
          %extracted = tensor.extract %expanded_72[%c0, %388, %c0, %386, %389, %c0] : tensor<1x16x1x64x2x1xf32>
          %390 = arith.negf %extracted : f32
          %391 = arith.cmpi eq, %389, %c1 : index
          %392 = arith.select %391, %390, %extracted : f32
          linalg.yield %392 : f32
        } -> tensor<2048xf32>
        %expanded_73 = tensor.expand_shape %125 [[0, 1]] output_shape [16, 128] : tensor<2048xf32> into tensor<16x128xf32>
        %126 = tensor.empty() : tensor<128xf32>
        %127 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [0], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %128 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%127 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %52[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %129 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%127 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %53[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %130 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%63, %128, %expanded_13, %129, %54 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %in_156: f32, %in_157: f32, %out: f32):
          %383 = arith.mulf %in_155, %in_156 : f32
          %384 = arith.mulf %in, %in_154 : f32
          %385 = arith.addf %384, %383 : f32
          %386 = arith.mulf %385, %in_157 : f32
          linalg.yield %386 : f32
        } -> tensor<16x128xf32>
        %131 = linalg.fill ins(%cst_6 : f32) outs(%59 : tensor<16xf32>) -> tensor<16xf32>
        %132 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%130 : tensor<16x128xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = math.absf %in : f32
          %384 = arith.maximumf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %133 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%132 : tensor<16xf32>) outs(%59 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %cst_7 : f32
          linalg.yield %383 : f32
        } -> tensor<16xf32>
        %expanded_74 = tensor.expand_shape %133 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %134 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [1], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %135 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%134 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %52[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %136 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%134 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %53[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %137 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%68, %135, %expanded_17, %136, %54 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %in_156: f32, %in_157: f32, %out: f32):
          %383 = arith.mulf %in_155, %in_156 : f32
          %384 = arith.mulf %in, %in_154 : f32
          %385 = arith.addf %384, %383 : f32
          %386 = arith.mulf %385, %in_157 : f32
          linalg.yield %386 : f32
        } -> tensor<16x128xf32>
        %138 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%137 : tensor<16x128xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = math.absf %in : f32
          %384 = arith.maximumf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %139 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%138 : tensor<16xf32>) outs(%59 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %cst_7 : f32
          linalg.yield %383 : f32
        } -> tensor<16xf32>
        %expanded_75 = tensor.expand_shape %139 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %140 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [2], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %141 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%140 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %52[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %142 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%140 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %53[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %143 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%72, %141, %expanded_21, %142, %54 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %in_156: f32, %in_157: f32, %out: f32):
          %383 = arith.mulf %in_155, %in_156 : f32
          %384 = arith.mulf %in, %in_154 : f32
          %385 = arith.addf %384, %383 : f32
          %386 = arith.mulf %385, %in_157 : f32
          linalg.yield %386 : f32
        } -> tensor<16x128xf32>
        %144 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%143 : tensor<16x128xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = math.absf %in : f32
          %384 = arith.maximumf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %145 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%144 : tensor<16xf32>) outs(%59 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %cst_7 : f32
          linalg.yield %383 : f32
        } -> tensor<16xf32>
        %expanded_76 = tensor.expand_shape %145 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %146 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [3], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %147 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%146 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %52[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %148 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%146 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %53[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %149 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%76, %147, %expanded_25, %148, %54 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %in_156: f32, %in_157: f32, %out: f32):
          %383 = arith.mulf %in_155, %in_156 : f32
          %384 = arith.mulf %in, %in_154 : f32
          %385 = arith.addf %384, %383 : f32
          %386 = arith.mulf %385, %in_157 : f32
          linalg.yield %386 : f32
        } -> tensor<16x128xf32>
        %150 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%149 : tensor<16x128xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = math.absf %in : f32
          %384 = arith.maximumf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %151 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%150 : tensor<16xf32>) outs(%59 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %cst_7 : f32
          linalg.yield %383 : f32
        } -> tensor<16xf32>
        %expanded_77 = tensor.expand_shape %151 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %152 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [4], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %153 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%152 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %52[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %154 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%152 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %53[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %155 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%80, %153, %expanded_29, %154, %54 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %in_156: f32, %in_157: f32, %out: f32):
          %383 = arith.mulf %in_155, %in_156 : f32
          %384 = arith.mulf %in, %in_154 : f32
          %385 = arith.addf %384, %383 : f32
          %386 = arith.mulf %385, %in_157 : f32
          linalg.yield %386 : f32
        } -> tensor<16x128xf32>
        %156 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%155 : tensor<16x128xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = math.absf %in : f32
          %384 = arith.maximumf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %157 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%156 : tensor<16xf32>) outs(%59 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %cst_7 : f32
          linalg.yield %383 : f32
        } -> tensor<16xf32>
        %expanded_78 = tensor.expand_shape %157 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %158 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [5], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %159 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%158 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %52[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %160 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%158 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %53[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %161 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%84, %159, %expanded_33, %160, %54 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %in_156: f32, %in_157: f32, %out: f32):
          %383 = arith.mulf %in_155, %in_156 : f32
          %384 = arith.mulf %in, %in_154 : f32
          %385 = arith.addf %384, %383 : f32
          %386 = arith.mulf %385, %in_157 : f32
          linalg.yield %386 : f32
        } -> tensor<16x128xf32>
        %162 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%161 : tensor<16x128xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = math.absf %in : f32
          %384 = arith.maximumf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %163 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%162 : tensor<16xf32>) outs(%59 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %cst_7 : f32
          linalg.yield %383 : f32
        } -> tensor<16xf32>
        %expanded_79 = tensor.expand_shape %163 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %164 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [6], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %165 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%164 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %52[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %166 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%164 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %53[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %167 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%88, %165, %expanded_37, %166, %54 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %in_156: f32, %in_157: f32, %out: f32):
          %383 = arith.mulf %in_155, %in_156 : f32
          %384 = arith.mulf %in, %in_154 : f32
          %385 = arith.addf %384, %383 : f32
          %386 = arith.mulf %385, %in_157 : f32
          linalg.yield %386 : f32
        } -> tensor<16x128xf32>
        %168 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%167 : tensor<16x128xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = math.absf %in : f32
          %384 = arith.maximumf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %169 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%168 : tensor<16xf32>) outs(%59 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %cst_7 : f32
          linalg.yield %383 : f32
        } -> tensor<16xf32>
        %expanded_80 = tensor.expand_shape %169 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %170 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [7], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %171 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%170 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %52[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %172 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%170 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %53[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %173 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%92, %171, %expanded_41, %172, %54 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %in_156: f32, %in_157: f32, %out: f32):
          %383 = arith.mulf %in_155, %in_156 : f32
          %384 = arith.mulf %in, %in_154 : f32
          %385 = arith.addf %384, %383 : f32
          %386 = arith.mulf %385, %in_157 : f32
          linalg.yield %386 : f32
        } -> tensor<16x128xf32>
        %174 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%173 : tensor<16x128xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = math.absf %in : f32
          %384 = arith.maximumf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %175 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%174 : tensor<16xf32>) outs(%59 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %cst_7 : f32
          linalg.yield %383 : f32
        } -> tensor<16xf32>
        %expanded_81 = tensor.expand_shape %175 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %176 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [8], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %177 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%176 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %52[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %178 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%176 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %53[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %179 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%96, %177, %expanded_45, %178, %54 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %in_156: f32, %in_157: f32, %out: f32):
          %383 = arith.mulf %in_155, %in_156 : f32
          %384 = arith.mulf %in, %in_154 : f32
          %385 = arith.addf %384, %383 : f32
          %386 = arith.mulf %385, %in_157 : f32
          linalg.yield %386 : f32
        } -> tensor<16x128xf32>
        %180 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%179 : tensor<16x128xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = math.absf %in : f32
          %384 = arith.maximumf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %181 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%180 : tensor<16xf32>) outs(%59 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %cst_7 : f32
          linalg.yield %383 : f32
        } -> tensor<16xf32>
        %expanded_82 = tensor.expand_shape %181 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %182 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [9], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %183 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%182 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %52[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %184 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%182 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %53[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %185 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%100, %183, %expanded_49, %184, %54 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %in_156: f32, %in_157: f32, %out: f32):
          %383 = arith.mulf %in_155, %in_156 : f32
          %384 = arith.mulf %in, %in_154 : f32
          %385 = arith.addf %384, %383 : f32
          %386 = arith.mulf %385, %in_157 : f32
          linalg.yield %386 : f32
        } -> tensor<16x128xf32>
        %186 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%185 : tensor<16x128xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = math.absf %in : f32
          %384 = arith.maximumf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %187 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%186 : tensor<16xf32>) outs(%59 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %cst_7 : f32
          linalg.yield %383 : f32
        } -> tensor<16xf32>
        %expanded_83 = tensor.expand_shape %187 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %188 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [10], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %189 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%188 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %52[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %190 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%188 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %53[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %191 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%104, %189, %expanded_53, %190, %54 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %in_156: f32, %in_157: f32, %out: f32):
          %383 = arith.mulf %in_155, %in_156 : f32
          %384 = arith.mulf %in, %in_154 : f32
          %385 = arith.addf %384, %383 : f32
          %386 = arith.mulf %385, %in_157 : f32
          linalg.yield %386 : f32
        } -> tensor<16x128xf32>
        %192 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%191 : tensor<16x128xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = math.absf %in : f32
          %384 = arith.maximumf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %193 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%192 : tensor<16xf32>) outs(%59 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %cst_7 : f32
          linalg.yield %383 : f32
        } -> tensor<16xf32>
        %expanded_84 = tensor.expand_shape %193 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %194 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [11], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %195 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%194 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %52[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %196 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%194 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %53[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %197 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%108, %195, %expanded_57, %196, %54 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %in_156: f32, %in_157: f32, %out: f32):
          %383 = arith.mulf %in_155, %in_156 : f32
          %384 = arith.mulf %in, %in_154 : f32
          %385 = arith.addf %384, %383 : f32
          %386 = arith.mulf %385, %in_157 : f32
          linalg.yield %386 : f32
        } -> tensor<16x128xf32>
        %198 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%197 : tensor<16x128xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = math.absf %in : f32
          %384 = arith.maximumf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %199 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%198 : tensor<16xf32>) outs(%59 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %cst_7 : f32
          linalg.yield %383 : f32
        } -> tensor<16xf32>
        %expanded_85 = tensor.expand_shape %199 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %200 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [12], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %201 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%200 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %52[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %202 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%200 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %53[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %203 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%112, %201, %expanded_61, %202, %54 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %in_156: f32, %in_157: f32, %out: f32):
          %383 = arith.mulf %in_155, %in_156 : f32
          %384 = arith.mulf %in, %in_154 : f32
          %385 = arith.addf %384, %383 : f32
          %386 = arith.mulf %385, %in_157 : f32
          linalg.yield %386 : f32
        } -> tensor<16x128xf32>
        %204 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%203 : tensor<16x128xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = math.absf %in : f32
          %384 = arith.maximumf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %205 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%204 : tensor<16xf32>) outs(%59 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %cst_7 : f32
          linalg.yield %383 : f32
        } -> tensor<16xf32>
        %expanded_86 = tensor.expand_shape %205 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %206 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [13], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %207 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%206 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %52[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %208 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%206 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %53[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %209 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%116, %207, %expanded_65, %208, %54 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %in_156: f32, %in_157: f32, %out: f32):
          %383 = arith.mulf %in_155, %in_156 : f32
          %384 = arith.mulf %in, %in_154 : f32
          %385 = arith.addf %384, %383 : f32
          %386 = arith.mulf %385, %in_157 : f32
          linalg.yield %386 : f32
        } -> tensor<16x128xf32>
        %210 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%209 : tensor<16x128xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = math.absf %in : f32
          %384 = arith.maximumf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %211 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%210 : tensor<16xf32>) outs(%59 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %cst_7 : f32
          linalg.yield %383 : f32
        } -> tensor<16xf32>
        %expanded_87 = tensor.expand_shape %211 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %212 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [14], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %213 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%212 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %52[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %214 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%212 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %53[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %215 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%120, %213, %expanded_69, %214, %54 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %in_156: f32, %in_157: f32, %out: f32):
          %383 = arith.mulf %in_155, %in_156 : f32
          %384 = arith.mulf %in, %in_154 : f32
          %385 = arith.addf %384, %383 : f32
          %386 = arith.mulf %385, %in_157 : f32
          linalg.yield %386 : f32
        } -> tensor<16x128xf32>
        %216 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%215 : tensor<16x128xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = math.absf %in : f32
          %384 = arith.maximumf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %217 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%216 : tensor<16xf32>) outs(%59 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %cst_7 : f32
          linalg.yield %383 : f32
        } -> tensor<16xf32>
        %expanded_88 = tensor.expand_shape %217 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %218 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [15], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %219 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%218 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %52[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %220 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%218 : tensor<i64>) outs(%126 : tensor<128xf32>) {
        ^bb0(%in: i64, %out: f32):
          %383 = arith.index_cast %in : i64 to index
          %384 = linalg.index 0 : index
          %extracted = tensor.extract %53[%383, %384] : tensor<2048x128xf32>
          linalg.yield %extracted : f32
        } -> tensor<128xf32>
        %221 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%124, %219, %expanded_73, %220, %54 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>) outs(%58 : tensor<16x128xf32>) {
        ^bb0(%in: f32, %in_154: f32, %in_155: f32, %in_156: f32, %in_157: f32, %out: f32):
          %383 = arith.mulf %in_155, %in_156 : f32
          %384 = arith.mulf %in, %in_154 : f32
          %385 = arith.addf %384, %383 : f32
          %386 = arith.mulf %385, %in_157 : f32
          linalg.yield %386 : f32
        } -> tensor<16x128xf32>
        %222 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%221 : tensor<16x128xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = math.absf %in : f32
          %384 = arith.maximumf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %223 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%222 : tensor<16xf32>) outs(%59 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %383 = arith.mulf %in, %cst_7 : f32
          linalg.yield %383 : f32
        } -> tensor<16xf32>
        %expanded_89 = tensor.expand_shape %223 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %224 = tensor.empty() : tensor<16x128xi32>
        %225 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%130, %133 : tensor<16x128xf32>, tensor<16xf32>) outs(%224 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_154: f32, %out: i32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %in, %383 : f32
          %385 = arith.cmpf une, %384, %384 : f32
          %386 = arith.select %385, %cst_8, %384 : f32
          %387 = arith.cmpf oeq, %386, %cst_1 : f32
          %388 = arith.select %387, %cst_2, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_6 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = math.roundeven %390 : f32
          %392 = arith.cmpf ult, %391, %cst_4 : f32
          %393 = arith.select %392, %cst_4, %391 : f32
          %394 = arith.cmpf ugt, %393, %cst_5 : f32
          %395 = arith.select %394, %cst_5, %393 : f32
          %396 = arith.fptosi %395 : f32 to i8
          %397 = arith.extsi %396 : i8 to i32
          linalg.yield %397 : i32
        } -> tensor<16x128xi32>
        %expanded_90 = tensor.expand_shape %225 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %226 = tensor.empty(%55) : tensor<8x2x?xf32>
        %227 = tensor.empty(%55) : tensor<8x2x?xi64>
        %228 = tensor.empty(%55) : tensor<8x128x?xi32>
        %229 = iree_tensor_ext.dispatch.tensor.load %44, offsets = [%36#9, 0, 0], sizes = [%55, 8, 128], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<57344x8x128xi8>> -> tensor<?x8x128xi8>
        %230 = linalg.fill ins(%c0_i64 : i64) outs(%227 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %231 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%229 : tensor<?x8x128xi8>) outs(%228 : tensor<8x128x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %383 = arith.extsi %in : i8 to i32
          linalg.yield %383 : i32
        } -> tensor<8x128x?xi32>
        %232 = linalg.batch_matmul ins(%expanded_90, %231 : tensor<8x2x128xi32>, tensor<8x128x?xi32>) outs(%230 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %233 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%232, %expanded_74 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%226 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = arith.trunci %in : i64 to i32
          %384 = arith.sitofp %383 : i32 to f32
          %385 = arith.mulf %384, %in_154 : f32
          %386 = arith.mulf %385, %cst : f32
          linalg.yield %386 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_91 = tensor.collapse_shape %233 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %234 = tensor.empty(%56) : tensor<16x?xi8>
        %235 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%127, %collapsed_91 : tensor<i64>, tensor<16x?xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = linalg.index 1 : index
          %384 = arith.index_cast %383 : index to i64
          %385 = arith.cmpi sle, %384, %in : i64
          %386 = arith.select %385, %in_154, %cst_6 : f32
          %387 = arith.maximumf %386, %out : f32
          linalg.yield %387 : f32
        } -> tensor<16xf32>
        %236 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%127, %collapsed_91, %235 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%234 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_154: f32, %in_155: f32, %out: i8):
          %383 = linalg.index 1 : index
          %384 = arith.subf %in_154, %in_155 : f32
          %385 = math.exp %384 : f32
          %386 = arith.index_cast %383 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %385, %cst_8 : f32
          %389 = arith.mulf %388, %cst_5 : f32
          %390 = arith.cmpf une, %389, %389 : f32
          %391 = arith.select %390, %cst_8, %389 : f32
          %392 = arith.cmpf oeq, %391, %cst_1 : f32
          %393 = arith.select %392, %cst_2, %391 : f32
          %394 = arith.cmpf oeq, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_3, %393 : f32
          %396 = math.roundeven %395 : f32
          %397 = arith.cmpf ult, %396, %cst_4 : f32
          %398 = arith.select %397, %cst_4, %396 : f32
          %399 = arith.cmpf ugt, %398, %cst_5 : f32
          %400 = arith.select %399, %cst_5, %398 : f32
          %401 = arith.fptosi %400 : f32 to i8
          linalg.yield %401 : i8
        } -> tensor<16x?xi8>
        %expanded_92 = tensor.expand_shape %236 [[0, 1], [2]] output_shape [8, 2, %55] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %237 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%236 : tensor<16x?xi8>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %383 = arith.sitofp %in : i8 to f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %expanded_93 = tensor.expand_shape %237 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %238 = tensor.empty() : tensor<8x2x8x16xf32>
        %239 = tensor.empty() : tensor<8x2x8x16xi32>
        %240 = tensor.empty(%57) : tensor<8x8x?x16xi32>
        %241 = iree_tensor_ext.dispatch.tensor.load %45, offsets = [0, 0, 0, 0], sizes = [8, 8, %57, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x8x2064x16xi8>> -> tensor<8x8x?x16xi8>
        %242 = tensor.empty(%56) : tensor<8x2x?xi32>
        %243 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%241 : tensor<8x8x?x16xi8>) outs(%240 : tensor<8x8x?x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %383 = arith.extsi %in : i8 to i32
          linalg.yield %383 : i32
        } -> tensor<8x8x?x16xi32>
        %244 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_92 : tensor<8x2x?xi8>) outs(%242 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %383 = arith.extsi %in : i8 to i32
          linalg.yield %383 : i32
        } -> tensor<8x2x?xi32>
        %245 = linalg.fill ins(%c0_i32 : i32) outs(%239 : tensor<8x2x8x16xi32>) -> tensor<8x2x8x16xi32>
        %246 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%244, %243 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%245 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_154: i32, %out: i32):
          %383 = arith.muli %in, %in_154 : i32
          %384 = arith.addi %383, %out : i32
          linalg.yield %384 : i32
        } -> tensor<8x2x8x16xi32>
        %247 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%246, %expanded_93 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%238 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_154: f32, %out: f32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %383, %cst_5 : f32
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %384 : f32
          %387 = arith.mulf %386, %34 : f32
          linalg.yield %387 : f32
        } -> tensor<8x2x8x16xf32>
        %248 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%137, %139 : tensor<16x128xf32>, tensor<16xf32>) outs(%224 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_154: f32, %out: i32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %in, %383 : f32
          %385 = arith.cmpf une, %384, %384 : f32
          %386 = arith.select %385, %cst_8, %384 : f32
          %387 = arith.cmpf oeq, %386, %cst_1 : f32
          %388 = arith.select %387, %cst_2, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_6 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = math.roundeven %390 : f32
          %392 = arith.cmpf ult, %391, %cst_4 : f32
          %393 = arith.select %392, %cst_4, %391 : f32
          %394 = arith.cmpf ugt, %393, %cst_5 : f32
          %395 = arith.select %394, %cst_5, %393 : f32
          %396 = arith.fptosi %395 : f32 to i8
          %397 = arith.extsi %396 : i8 to i32
          linalg.yield %397 : i32
        } -> tensor<16x128xi32>
        %expanded_94 = tensor.expand_shape %248 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %249 = linalg.batch_matmul ins(%expanded_94, %231 : tensor<8x2x128xi32>, tensor<8x128x?xi32>) outs(%230 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %250 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%249, %expanded_75 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%226 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = arith.trunci %in : i64 to i32
          %384 = arith.sitofp %383 : i32 to f32
          %385 = arith.mulf %384, %in_154 : f32
          %386 = arith.mulf %385, %cst : f32
          linalg.yield %386 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_95 = tensor.collapse_shape %250 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %251 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%134, %collapsed_95 : tensor<i64>, tensor<16x?xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = linalg.index 1 : index
          %384 = arith.index_cast %383 : index to i64
          %385 = arith.cmpi sle, %384, %in : i64
          %386 = arith.select %385, %in_154, %cst_6 : f32
          %387 = arith.maximumf %386, %out : f32
          linalg.yield %387 : f32
        } -> tensor<16xf32>
        %252 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%134, %collapsed_95, %251 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%234 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_154: f32, %in_155: f32, %out: i8):
          %383 = linalg.index 1 : index
          %384 = arith.subf %in_154, %in_155 : f32
          %385 = math.exp %384 : f32
          %386 = arith.index_cast %383 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %385, %cst_8 : f32
          %389 = arith.mulf %388, %cst_5 : f32
          %390 = arith.cmpf une, %389, %389 : f32
          %391 = arith.select %390, %cst_8, %389 : f32
          %392 = arith.cmpf oeq, %391, %cst_1 : f32
          %393 = arith.select %392, %cst_2, %391 : f32
          %394 = arith.cmpf oeq, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_3, %393 : f32
          %396 = math.roundeven %395 : f32
          %397 = arith.cmpf ult, %396, %cst_4 : f32
          %398 = arith.select %397, %cst_4, %396 : f32
          %399 = arith.cmpf ugt, %398, %cst_5 : f32
          %400 = arith.select %399, %cst_5, %398 : f32
          %401 = arith.fptosi %400 : f32 to i8
          linalg.yield %401 : i8
        } -> tensor<16x?xi8>
        %expanded_96 = tensor.expand_shape %252 [[0, 1], [2]] output_shape [8, 2, %55] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %253 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%252 : tensor<16x?xi8>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %383 = arith.sitofp %in : i8 to f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %expanded_97 = tensor.expand_shape %253 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %254 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_96 : tensor<8x2x?xi8>) outs(%242 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %383 = arith.extsi %in : i8 to i32
          linalg.yield %383 : i32
        } -> tensor<8x2x?xi32>
        %255 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%254, %243 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%245 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_154: i32, %out: i32):
          %383 = arith.muli %in, %in_154 : i32
          %384 = arith.addi %383, %out : i32
          linalg.yield %384 : i32
        } -> tensor<8x2x8x16xi32>
        %256 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%255, %expanded_97 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%238 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_154: f32, %out: f32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %383, %cst_5 : f32
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %384 : f32
          %387 = arith.mulf %386, %34 : f32
          linalg.yield %387 : f32
        } -> tensor<8x2x8x16xf32>
        %257 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%143, %145 : tensor<16x128xf32>, tensor<16xf32>) outs(%224 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_154: f32, %out: i32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %in, %383 : f32
          %385 = arith.cmpf une, %384, %384 : f32
          %386 = arith.select %385, %cst_8, %384 : f32
          %387 = arith.cmpf oeq, %386, %cst_1 : f32
          %388 = arith.select %387, %cst_2, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_6 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = math.roundeven %390 : f32
          %392 = arith.cmpf ult, %391, %cst_4 : f32
          %393 = arith.select %392, %cst_4, %391 : f32
          %394 = arith.cmpf ugt, %393, %cst_5 : f32
          %395 = arith.select %394, %cst_5, %393 : f32
          %396 = arith.fptosi %395 : f32 to i8
          %397 = arith.extsi %396 : i8 to i32
          linalg.yield %397 : i32
        } -> tensor<16x128xi32>
        %expanded_98 = tensor.expand_shape %257 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %258 = linalg.batch_matmul ins(%expanded_98, %231 : tensor<8x2x128xi32>, tensor<8x128x?xi32>) outs(%230 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %259 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%258, %expanded_76 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%226 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = arith.trunci %in : i64 to i32
          %384 = arith.sitofp %383 : i32 to f32
          %385 = arith.mulf %384, %in_154 : f32
          %386 = arith.mulf %385, %cst : f32
          linalg.yield %386 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_99 = tensor.collapse_shape %259 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %260 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%140, %collapsed_99 : tensor<i64>, tensor<16x?xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = linalg.index 1 : index
          %384 = arith.index_cast %383 : index to i64
          %385 = arith.cmpi sle, %384, %in : i64
          %386 = arith.select %385, %in_154, %cst_6 : f32
          %387 = arith.maximumf %386, %out : f32
          linalg.yield %387 : f32
        } -> tensor<16xf32>
        %261 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%140, %collapsed_99, %260 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%234 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_154: f32, %in_155: f32, %out: i8):
          %383 = linalg.index 1 : index
          %384 = arith.subf %in_154, %in_155 : f32
          %385 = math.exp %384 : f32
          %386 = arith.index_cast %383 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %385, %cst_8 : f32
          %389 = arith.mulf %388, %cst_5 : f32
          %390 = arith.cmpf une, %389, %389 : f32
          %391 = arith.select %390, %cst_8, %389 : f32
          %392 = arith.cmpf oeq, %391, %cst_1 : f32
          %393 = arith.select %392, %cst_2, %391 : f32
          %394 = arith.cmpf oeq, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_3, %393 : f32
          %396 = math.roundeven %395 : f32
          %397 = arith.cmpf ult, %396, %cst_4 : f32
          %398 = arith.select %397, %cst_4, %396 : f32
          %399 = arith.cmpf ugt, %398, %cst_5 : f32
          %400 = arith.select %399, %cst_5, %398 : f32
          %401 = arith.fptosi %400 : f32 to i8
          linalg.yield %401 : i8
        } -> tensor<16x?xi8>
        %expanded_100 = tensor.expand_shape %261 [[0, 1], [2]] output_shape [8, 2, %55] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %262 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%261 : tensor<16x?xi8>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %383 = arith.sitofp %in : i8 to f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %expanded_101 = tensor.expand_shape %262 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %263 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_100 : tensor<8x2x?xi8>) outs(%242 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %383 = arith.extsi %in : i8 to i32
          linalg.yield %383 : i32
        } -> tensor<8x2x?xi32>
        %264 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%263, %243 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%245 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_154: i32, %out: i32):
          %383 = arith.muli %in, %in_154 : i32
          %384 = arith.addi %383, %out : i32
          linalg.yield %384 : i32
        } -> tensor<8x2x8x16xi32>
        %265 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%264, %expanded_101 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%238 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_154: f32, %out: f32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %383, %cst_5 : f32
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %384 : f32
          %387 = arith.mulf %386, %34 : f32
          linalg.yield %387 : f32
        } -> tensor<8x2x8x16xf32>
        %266 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%149, %151 : tensor<16x128xf32>, tensor<16xf32>) outs(%224 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_154: f32, %out: i32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %in, %383 : f32
          %385 = arith.cmpf une, %384, %384 : f32
          %386 = arith.select %385, %cst_8, %384 : f32
          %387 = arith.cmpf oeq, %386, %cst_1 : f32
          %388 = arith.select %387, %cst_2, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_6 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = math.roundeven %390 : f32
          %392 = arith.cmpf ult, %391, %cst_4 : f32
          %393 = arith.select %392, %cst_4, %391 : f32
          %394 = arith.cmpf ugt, %393, %cst_5 : f32
          %395 = arith.select %394, %cst_5, %393 : f32
          %396 = arith.fptosi %395 : f32 to i8
          %397 = arith.extsi %396 : i8 to i32
          linalg.yield %397 : i32
        } -> tensor<16x128xi32>
        %expanded_102 = tensor.expand_shape %266 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %267 = linalg.batch_matmul ins(%expanded_102, %231 : tensor<8x2x128xi32>, tensor<8x128x?xi32>) outs(%230 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %268 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%267, %expanded_77 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%226 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = arith.trunci %in : i64 to i32
          %384 = arith.sitofp %383 : i32 to f32
          %385 = arith.mulf %384, %in_154 : f32
          %386 = arith.mulf %385, %cst : f32
          linalg.yield %386 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_103 = tensor.collapse_shape %268 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %269 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%146, %collapsed_103 : tensor<i64>, tensor<16x?xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = linalg.index 1 : index
          %384 = arith.index_cast %383 : index to i64
          %385 = arith.cmpi sle, %384, %in : i64
          %386 = arith.select %385, %in_154, %cst_6 : f32
          %387 = arith.maximumf %386, %out : f32
          linalg.yield %387 : f32
        } -> tensor<16xf32>
        %270 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%146, %collapsed_103, %269 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%234 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_154: f32, %in_155: f32, %out: i8):
          %383 = linalg.index 1 : index
          %384 = arith.subf %in_154, %in_155 : f32
          %385 = math.exp %384 : f32
          %386 = arith.index_cast %383 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %385, %cst_8 : f32
          %389 = arith.mulf %388, %cst_5 : f32
          %390 = arith.cmpf une, %389, %389 : f32
          %391 = arith.select %390, %cst_8, %389 : f32
          %392 = arith.cmpf oeq, %391, %cst_1 : f32
          %393 = arith.select %392, %cst_2, %391 : f32
          %394 = arith.cmpf oeq, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_3, %393 : f32
          %396 = math.roundeven %395 : f32
          %397 = arith.cmpf ult, %396, %cst_4 : f32
          %398 = arith.select %397, %cst_4, %396 : f32
          %399 = arith.cmpf ugt, %398, %cst_5 : f32
          %400 = arith.select %399, %cst_5, %398 : f32
          %401 = arith.fptosi %400 : f32 to i8
          linalg.yield %401 : i8
        } -> tensor<16x?xi8>
        %expanded_104 = tensor.expand_shape %270 [[0, 1], [2]] output_shape [8, 2, %55] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %271 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%270 : tensor<16x?xi8>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %383 = arith.sitofp %in : i8 to f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %expanded_105 = tensor.expand_shape %271 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %272 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_104 : tensor<8x2x?xi8>) outs(%242 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %383 = arith.extsi %in : i8 to i32
          linalg.yield %383 : i32
        } -> tensor<8x2x?xi32>
        %273 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%272, %243 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%245 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_154: i32, %out: i32):
          %383 = arith.muli %in, %in_154 : i32
          %384 = arith.addi %383, %out : i32
          linalg.yield %384 : i32
        } -> tensor<8x2x8x16xi32>
        %274 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%273, %expanded_105 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%238 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_154: f32, %out: f32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %383, %cst_5 : f32
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %384 : f32
          %387 = arith.mulf %386, %34 : f32
          linalg.yield %387 : f32
        } -> tensor<8x2x8x16xf32>
        %275 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%155, %157 : tensor<16x128xf32>, tensor<16xf32>) outs(%224 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_154: f32, %out: i32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %in, %383 : f32
          %385 = arith.cmpf une, %384, %384 : f32
          %386 = arith.select %385, %cst_8, %384 : f32
          %387 = arith.cmpf oeq, %386, %cst_1 : f32
          %388 = arith.select %387, %cst_2, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_6 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = math.roundeven %390 : f32
          %392 = arith.cmpf ult, %391, %cst_4 : f32
          %393 = arith.select %392, %cst_4, %391 : f32
          %394 = arith.cmpf ugt, %393, %cst_5 : f32
          %395 = arith.select %394, %cst_5, %393 : f32
          %396 = arith.fptosi %395 : f32 to i8
          %397 = arith.extsi %396 : i8 to i32
          linalg.yield %397 : i32
        } -> tensor<16x128xi32>
        %expanded_106 = tensor.expand_shape %275 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %276 = linalg.batch_matmul ins(%expanded_106, %231 : tensor<8x2x128xi32>, tensor<8x128x?xi32>) outs(%230 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %277 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%276, %expanded_78 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%226 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = arith.trunci %in : i64 to i32
          %384 = arith.sitofp %383 : i32 to f32
          %385 = arith.mulf %384, %in_154 : f32
          %386 = arith.mulf %385, %cst : f32
          linalg.yield %386 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_107 = tensor.collapse_shape %277 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %278 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%152, %collapsed_107 : tensor<i64>, tensor<16x?xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = linalg.index 1 : index
          %384 = arith.index_cast %383 : index to i64
          %385 = arith.cmpi sle, %384, %in : i64
          %386 = arith.select %385, %in_154, %cst_6 : f32
          %387 = arith.maximumf %386, %out : f32
          linalg.yield %387 : f32
        } -> tensor<16xf32>
        %279 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%152, %collapsed_107, %278 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%234 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_154: f32, %in_155: f32, %out: i8):
          %383 = linalg.index 1 : index
          %384 = arith.subf %in_154, %in_155 : f32
          %385 = math.exp %384 : f32
          %386 = arith.index_cast %383 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %385, %cst_8 : f32
          %389 = arith.mulf %388, %cst_5 : f32
          %390 = arith.cmpf une, %389, %389 : f32
          %391 = arith.select %390, %cst_8, %389 : f32
          %392 = arith.cmpf oeq, %391, %cst_1 : f32
          %393 = arith.select %392, %cst_2, %391 : f32
          %394 = arith.cmpf oeq, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_3, %393 : f32
          %396 = math.roundeven %395 : f32
          %397 = arith.cmpf ult, %396, %cst_4 : f32
          %398 = arith.select %397, %cst_4, %396 : f32
          %399 = arith.cmpf ugt, %398, %cst_5 : f32
          %400 = arith.select %399, %cst_5, %398 : f32
          %401 = arith.fptosi %400 : f32 to i8
          linalg.yield %401 : i8
        } -> tensor<16x?xi8>
        %expanded_108 = tensor.expand_shape %279 [[0, 1], [2]] output_shape [8, 2, %55] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %280 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%279 : tensor<16x?xi8>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %383 = arith.sitofp %in : i8 to f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %expanded_109 = tensor.expand_shape %280 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %281 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_108 : tensor<8x2x?xi8>) outs(%242 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %383 = arith.extsi %in : i8 to i32
          linalg.yield %383 : i32
        } -> tensor<8x2x?xi32>
        %282 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%281, %243 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%245 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_154: i32, %out: i32):
          %383 = arith.muli %in, %in_154 : i32
          %384 = arith.addi %383, %out : i32
          linalg.yield %384 : i32
        } -> tensor<8x2x8x16xi32>
        %283 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%282, %expanded_109 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%238 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_154: f32, %out: f32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %383, %cst_5 : f32
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %384 : f32
          %387 = arith.mulf %386, %34 : f32
          linalg.yield %387 : f32
        } -> tensor<8x2x8x16xf32>
        %284 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%161, %163 : tensor<16x128xf32>, tensor<16xf32>) outs(%224 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_154: f32, %out: i32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %in, %383 : f32
          %385 = arith.cmpf une, %384, %384 : f32
          %386 = arith.select %385, %cst_8, %384 : f32
          %387 = arith.cmpf oeq, %386, %cst_1 : f32
          %388 = arith.select %387, %cst_2, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_6 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = math.roundeven %390 : f32
          %392 = arith.cmpf ult, %391, %cst_4 : f32
          %393 = arith.select %392, %cst_4, %391 : f32
          %394 = arith.cmpf ugt, %393, %cst_5 : f32
          %395 = arith.select %394, %cst_5, %393 : f32
          %396 = arith.fptosi %395 : f32 to i8
          %397 = arith.extsi %396 : i8 to i32
          linalg.yield %397 : i32
        } -> tensor<16x128xi32>
        %expanded_110 = tensor.expand_shape %284 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %285 = linalg.batch_matmul ins(%expanded_110, %231 : tensor<8x2x128xi32>, tensor<8x128x?xi32>) outs(%230 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %286 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%285, %expanded_79 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%226 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = arith.trunci %in : i64 to i32
          %384 = arith.sitofp %383 : i32 to f32
          %385 = arith.mulf %384, %in_154 : f32
          %386 = arith.mulf %385, %cst : f32
          linalg.yield %386 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_111 = tensor.collapse_shape %286 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %287 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%158, %collapsed_111 : tensor<i64>, tensor<16x?xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = linalg.index 1 : index
          %384 = arith.index_cast %383 : index to i64
          %385 = arith.cmpi sle, %384, %in : i64
          %386 = arith.select %385, %in_154, %cst_6 : f32
          %387 = arith.maximumf %386, %out : f32
          linalg.yield %387 : f32
        } -> tensor<16xf32>
        %288 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%158, %collapsed_111, %287 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%234 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_154: f32, %in_155: f32, %out: i8):
          %383 = linalg.index 1 : index
          %384 = arith.subf %in_154, %in_155 : f32
          %385 = math.exp %384 : f32
          %386 = arith.index_cast %383 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %385, %cst_8 : f32
          %389 = arith.mulf %388, %cst_5 : f32
          %390 = arith.cmpf une, %389, %389 : f32
          %391 = arith.select %390, %cst_8, %389 : f32
          %392 = arith.cmpf oeq, %391, %cst_1 : f32
          %393 = arith.select %392, %cst_2, %391 : f32
          %394 = arith.cmpf oeq, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_3, %393 : f32
          %396 = math.roundeven %395 : f32
          %397 = arith.cmpf ult, %396, %cst_4 : f32
          %398 = arith.select %397, %cst_4, %396 : f32
          %399 = arith.cmpf ugt, %398, %cst_5 : f32
          %400 = arith.select %399, %cst_5, %398 : f32
          %401 = arith.fptosi %400 : f32 to i8
          linalg.yield %401 : i8
        } -> tensor<16x?xi8>
        %expanded_112 = tensor.expand_shape %288 [[0, 1], [2]] output_shape [8, 2, %55] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %289 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%288 : tensor<16x?xi8>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %383 = arith.sitofp %in : i8 to f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %expanded_113 = tensor.expand_shape %289 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %290 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_112 : tensor<8x2x?xi8>) outs(%242 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %383 = arith.extsi %in : i8 to i32
          linalg.yield %383 : i32
        } -> tensor<8x2x?xi32>
        %291 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%290, %243 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%245 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_154: i32, %out: i32):
          %383 = arith.muli %in, %in_154 : i32
          %384 = arith.addi %383, %out : i32
          linalg.yield %384 : i32
        } -> tensor<8x2x8x16xi32>
        %292 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%291, %expanded_113 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%238 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_154: f32, %out: f32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %383, %cst_5 : f32
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %384 : f32
          %387 = arith.mulf %386, %34 : f32
          linalg.yield %387 : f32
        } -> tensor<8x2x8x16xf32>
        %293 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%167, %169 : tensor<16x128xf32>, tensor<16xf32>) outs(%224 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_154: f32, %out: i32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %in, %383 : f32
          %385 = arith.cmpf une, %384, %384 : f32
          %386 = arith.select %385, %cst_8, %384 : f32
          %387 = arith.cmpf oeq, %386, %cst_1 : f32
          %388 = arith.select %387, %cst_2, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_6 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = math.roundeven %390 : f32
          %392 = arith.cmpf ult, %391, %cst_4 : f32
          %393 = arith.select %392, %cst_4, %391 : f32
          %394 = arith.cmpf ugt, %393, %cst_5 : f32
          %395 = arith.select %394, %cst_5, %393 : f32
          %396 = arith.fptosi %395 : f32 to i8
          %397 = arith.extsi %396 : i8 to i32
          linalg.yield %397 : i32
        } -> tensor<16x128xi32>
        %expanded_114 = tensor.expand_shape %293 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %294 = linalg.batch_matmul ins(%expanded_114, %231 : tensor<8x2x128xi32>, tensor<8x128x?xi32>) outs(%230 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %295 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%294, %expanded_80 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%226 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = arith.trunci %in : i64 to i32
          %384 = arith.sitofp %383 : i32 to f32
          %385 = arith.mulf %384, %in_154 : f32
          %386 = arith.mulf %385, %cst : f32
          linalg.yield %386 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_115 = tensor.collapse_shape %295 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %296 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%164, %collapsed_115 : tensor<i64>, tensor<16x?xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = linalg.index 1 : index
          %384 = arith.index_cast %383 : index to i64
          %385 = arith.cmpi sle, %384, %in : i64
          %386 = arith.select %385, %in_154, %cst_6 : f32
          %387 = arith.maximumf %386, %out : f32
          linalg.yield %387 : f32
        } -> tensor<16xf32>
        %297 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%164, %collapsed_115, %296 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%234 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_154: f32, %in_155: f32, %out: i8):
          %383 = linalg.index 1 : index
          %384 = arith.subf %in_154, %in_155 : f32
          %385 = math.exp %384 : f32
          %386 = arith.index_cast %383 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %385, %cst_8 : f32
          %389 = arith.mulf %388, %cst_5 : f32
          %390 = arith.cmpf une, %389, %389 : f32
          %391 = arith.select %390, %cst_8, %389 : f32
          %392 = arith.cmpf oeq, %391, %cst_1 : f32
          %393 = arith.select %392, %cst_2, %391 : f32
          %394 = arith.cmpf oeq, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_3, %393 : f32
          %396 = math.roundeven %395 : f32
          %397 = arith.cmpf ult, %396, %cst_4 : f32
          %398 = arith.select %397, %cst_4, %396 : f32
          %399 = arith.cmpf ugt, %398, %cst_5 : f32
          %400 = arith.select %399, %cst_5, %398 : f32
          %401 = arith.fptosi %400 : f32 to i8
          linalg.yield %401 : i8
        } -> tensor<16x?xi8>
        %expanded_116 = tensor.expand_shape %297 [[0, 1], [2]] output_shape [8, 2, %55] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %298 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%297 : tensor<16x?xi8>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %383 = arith.sitofp %in : i8 to f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %expanded_117 = tensor.expand_shape %298 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %299 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_116 : tensor<8x2x?xi8>) outs(%242 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %383 = arith.extsi %in : i8 to i32
          linalg.yield %383 : i32
        } -> tensor<8x2x?xi32>
        %300 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%299, %243 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%245 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_154: i32, %out: i32):
          %383 = arith.muli %in, %in_154 : i32
          %384 = arith.addi %383, %out : i32
          linalg.yield %384 : i32
        } -> tensor<8x2x8x16xi32>
        %301 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%300, %expanded_117 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%238 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_154: f32, %out: f32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %383, %cst_5 : f32
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %384 : f32
          %387 = arith.mulf %386, %34 : f32
          linalg.yield %387 : f32
        } -> tensor<8x2x8x16xf32>
        %302 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%173, %175 : tensor<16x128xf32>, tensor<16xf32>) outs(%224 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_154: f32, %out: i32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %in, %383 : f32
          %385 = arith.cmpf une, %384, %384 : f32
          %386 = arith.select %385, %cst_8, %384 : f32
          %387 = arith.cmpf oeq, %386, %cst_1 : f32
          %388 = arith.select %387, %cst_2, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_6 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = math.roundeven %390 : f32
          %392 = arith.cmpf ult, %391, %cst_4 : f32
          %393 = arith.select %392, %cst_4, %391 : f32
          %394 = arith.cmpf ugt, %393, %cst_5 : f32
          %395 = arith.select %394, %cst_5, %393 : f32
          %396 = arith.fptosi %395 : f32 to i8
          %397 = arith.extsi %396 : i8 to i32
          linalg.yield %397 : i32
        } -> tensor<16x128xi32>
        %expanded_118 = tensor.expand_shape %302 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %303 = linalg.batch_matmul ins(%expanded_118, %231 : tensor<8x2x128xi32>, tensor<8x128x?xi32>) outs(%230 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %304 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%303, %expanded_81 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%226 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = arith.trunci %in : i64 to i32
          %384 = arith.sitofp %383 : i32 to f32
          %385 = arith.mulf %384, %in_154 : f32
          %386 = arith.mulf %385, %cst : f32
          linalg.yield %386 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_119 = tensor.collapse_shape %304 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %305 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%170, %collapsed_119 : tensor<i64>, tensor<16x?xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = linalg.index 1 : index
          %384 = arith.index_cast %383 : index to i64
          %385 = arith.cmpi sle, %384, %in : i64
          %386 = arith.select %385, %in_154, %cst_6 : f32
          %387 = arith.maximumf %386, %out : f32
          linalg.yield %387 : f32
        } -> tensor<16xf32>
        %306 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%170, %collapsed_119, %305 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%234 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_154: f32, %in_155: f32, %out: i8):
          %383 = linalg.index 1 : index
          %384 = arith.subf %in_154, %in_155 : f32
          %385 = math.exp %384 : f32
          %386 = arith.index_cast %383 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %385, %cst_8 : f32
          %389 = arith.mulf %388, %cst_5 : f32
          %390 = arith.cmpf une, %389, %389 : f32
          %391 = arith.select %390, %cst_8, %389 : f32
          %392 = arith.cmpf oeq, %391, %cst_1 : f32
          %393 = arith.select %392, %cst_2, %391 : f32
          %394 = arith.cmpf oeq, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_3, %393 : f32
          %396 = math.roundeven %395 : f32
          %397 = arith.cmpf ult, %396, %cst_4 : f32
          %398 = arith.select %397, %cst_4, %396 : f32
          %399 = arith.cmpf ugt, %398, %cst_5 : f32
          %400 = arith.select %399, %cst_5, %398 : f32
          %401 = arith.fptosi %400 : f32 to i8
          linalg.yield %401 : i8
        } -> tensor<16x?xi8>
        %expanded_120 = tensor.expand_shape %306 [[0, 1], [2]] output_shape [8, 2, %55] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %307 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%306 : tensor<16x?xi8>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %383 = arith.sitofp %in : i8 to f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %expanded_121 = tensor.expand_shape %307 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %308 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_120 : tensor<8x2x?xi8>) outs(%242 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %383 = arith.extsi %in : i8 to i32
          linalg.yield %383 : i32
        } -> tensor<8x2x?xi32>
        %309 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%308, %243 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%245 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_154: i32, %out: i32):
          %383 = arith.muli %in, %in_154 : i32
          %384 = arith.addi %383, %out : i32
          linalg.yield %384 : i32
        } -> tensor<8x2x8x16xi32>
        %310 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%309, %expanded_121 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%238 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_154: f32, %out: f32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %383, %cst_5 : f32
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %384 : f32
          %387 = arith.mulf %386, %34 : f32
          linalg.yield %387 : f32
        } -> tensor<8x2x8x16xf32>
        %311 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%179, %181 : tensor<16x128xf32>, tensor<16xf32>) outs(%224 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_154: f32, %out: i32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %in, %383 : f32
          %385 = arith.cmpf une, %384, %384 : f32
          %386 = arith.select %385, %cst_8, %384 : f32
          %387 = arith.cmpf oeq, %386, %cst_1 : f32
          %388 = arith.select %387, %cst_2, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_6 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = math.roundeven %390 : f32
          %392 = arith.cmpf ult, %391, %cst_4 : f32
          %393 = arith.select %392, %cst_4, %391 : f32
          %394 = arith.cmpf ugt, %393, %cst_5 : f32
          %395 = arith.select %394, %cst_5, %393 : f32
          %396 = arith.fptosi %395 : f32 to i8
          %397 = arith.extsi %396 : i8 to i32
          linalg.yield %397 : i32
        } -> tensor<16x128xi32>
        %expanded_122 = tensor.expand_shape %311 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %312 = linalg.batch_matmul ins(%expanded_122, %231 : tensor<8x2x128xi32>, tensor<8x128x?xi32>) outs(%230 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %313 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%312, %expanded_82 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%226 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = arith.trunci %in : i64 to i32
          %384 = arith.sitofp %383 : i32 to f32
          %385 = arith.mulf %384, %in_154 : f32
          %386 = arith.mulf %385, %cst : f32
          linalg.yield %386 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_123 = tensor.collapse_shape %313 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %314 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%176, %collapsed_123 : tensor<i64>, tensor<16x?xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = linalg.index 1 : index
          %384 = arith.index_cast %383 : index to i64
          %385 = arith.cmpi sle, %384, %in : i64
          %386 = arith.select %385, %in_154, %cst_6 : f32
          %387 = arith.maximumf %386, %out : f32
          linalg.yield %387 : f32
        } -> tensor<16xf32>
        %315 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%176, %collapsed_123, %314 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%234 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_154: f32, %in_155: f32, %out: i8):
          %383 = linalg.index 1 : index
          %384 = arith.subf %in_154, %in_155 : f32
          %385 = math.exp %384 : f32
          %386 = arith.index_cast %383 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %385, %cst_8 : f32
          %389 = arith.mulf %388, %cst_5 : f32
          %390 = arith.cmpf une, %389, %389 : f32
          %391 = arith.select %390, %cst_8, %389 : f32
          %392 = arith.cmpf oeq, %391, %cst_1 : f32
          %393 = arith.select %392, %cst_2, %391 : f32
          %394 = arith.cmpf oeq, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_3, %393 : f32
          %396 = math.roundeven %395 : f32
          %397 = arith.cmpf ult, %396, %cst_4 : f32
          %398 = arith.select %397, %cst_4, %396 : f32
          %399 = arith.cmpf ugt, %398, %cst_5 : f32
          %400 = arith.select %399, %cst_5, %398 : f32
          %401 = arith.fptosi %400 : f32 to i8
          linalg.yield %401 : i8
        } -> tensor<16x?xi8>
        %expanded_124 = tensor.expand_shape %315 [[0, 1], [2]] output_shape [8, 2, %55] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %316 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%315 : tensor<16x?xi8>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %383 = arith.sitofp %in : i8 to f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %expanded_125 = tensor.expand_shape %316 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %317 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_124 : tensor<8x2x?xi8>) outs(%242 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %383 = arith.extsi %in : i8 to i32
          linalg.yield %383 : i32
        } -> tensor<8x2x?xi32>
        %318 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%317, %243 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%245 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_154: i32, %out: i32):
          %383 = arith.muli %in, %in_154 : i32
          %384 = arith.addi %383, %out : i32
          linalg.yield %384 : i32
        } -> tensor<8x2x8x16xi32>
        %319 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%318, %expanded_125 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%238 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_154: f32, %out: f32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %383, %cst_5 : f32
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %384 : f32
          %387 = arith.mulf %386, %34 : f32
          linalg.yield %387 : f32
        } -> tensor<8x2x8x16xf32>
        %320 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%185, %187 : tensor<16x128xf32>, tensor<16xf32>) outs(%224 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_154: f32, %out: i32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %in, %383 : f32
          %385 = arith.cmpf une, %384, %384 : f32
          %386 = arith.select %385, %cst_8, %384 : f32
          %387 = arith.cmpf oeq, %386, %cst_1 : f32
          %388 = arith.select %387, %cst_2, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_6 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = math.roundeven %390 : f32
          %392 = arith.cmpf ult, %391, %cst_4 : f32
          %393 = arith.select %392, %cst_4, %391 : f32
          %394 = arith.cmpf ugt, %393, %cst_5 : f32
          %395 = arith.select %394, %cst_5, %393 : f32
          %396 = arith.fptosi %395 : f32 to i8
          %397 = arith.extsi %396 : i8 to i32
          linalg.yield %397 : i32
        } -> tensor<16x128xi32>
        %expanded_126 = tensor.expand_shape %320 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %321 = linalg.batch_matmul ins(%expanded_126, %231 : tensor<8x2x128xi32>, tensor<8x128x?xi32>) outs(%230 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %322 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%321, %expanded_83 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%226 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = arith.trunci %in : i64 to i32
          %384 = arith.sitofp %383 : i32 to f32
          %385 = arith.mulf %384, %in_154 : f32
          %386 = arith.mulf %385, %cst : f32
          linalg.yield %386 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_127 = tensor.collapse_shape %322 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %323 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%182, %collapsed_127 : tensor<i64>, tensor<16x?xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = linalg.index 1 : index
          %384 = arith.index_cast %383 : index to i64
          %385 = arith.cmpi sle, %384, %in : i64
          %386 = arith.select %385, %in_154, %cst_6 : f32
          %387 = arith.maximumf %386, %out : f32
          linalg.yield %387 : f32
        } -> tensor<16xf32>
        %324 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%182, %collapsed_127, %323 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%234 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_154: f32, %in_155: f32, %out: i8):
          %383 = linalg.index 1 : index
          %384 = arith.subf %in_154, %in_155 : f32
          %385 = math.exp %384 : f32
          %386 = arith.index_cast %383 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %385, %cst_8 : f32
          %389 = arith.mulf %388, %cst_5 : f32
          %390 = arith.cmpf une, %389, %389 : f32
          %391 = arith.select %390, %cst_8, %389 : f32
          %392 = arith.cmpf oeq, %391, %cst_1 : f32
          %393 = arith.select %392, %cst_2, %391 : f32
          %394 = arith.cmpf oeq, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_3, %393 : f32
          %396 = math.roundeven %395 : f32
          %397 = arith.cmpf ult, %396, %cst_4 : f32
          %398 = arith.select %397, %cst_4, %396 : f32
          %399 = arith.cmpf ugt, %398, %cst_5 : f32
          %400 = arith.select %399, %cst_5, %398 : f32
          %401 = arith.fptosi %400 : f32 to i8
          linalg.yield %401 : i8
        } -> tensor<16x?xi8>
        %expanded_128 = tensor.expand_shape %324 [[0, 1], [2]] output_shape [8, 2, %55] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %325 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%324 : tensor<16x?xi8>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %383 = arith.sitofp %in : i8 to f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %expanded_129 = tensor.expand_shape %325 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %326 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_128 : tensor<8x2x?xi8>) outs(%242 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %383 = arith.extsi %in : i8 to i32
          linalg.yield %383 : i32
        } -> tensor<8x2x?xi32>
        %327 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%326, %243 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%245 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_154: i32, %out: i32):
          %383 = arith.muli %in, %in_154 : i32
          %384 = arith.addi %383, %out : i32
          linalg.yield %384 : i32
        } -> tensor<8x2x8x16xi32>
        %328 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%327, %expanded_129 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%238 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_154: f32, %out: f32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %383, %cst_5 : f32
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %384 : f32
          %387 = arith.mulf %386, %34 : f32
          linalg.yield %387 : f32
        } -> tensor<8x2x8x16xf32>
        %329 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%191, %193 : tensor<16x128xf32>, tensor<16xf32>) outs(%224 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_154: f32, %out: i32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %in, %383 : f32
          %385 = arith.cmpf une, %384, %384 : f32
          %386 = arith.select %385, %cst_8, %384 : f32
          %387 = arith.cmpf oeq, %386, %cst_1 : f32
          %388 = arith.select %387, %cst_2, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_6 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = math.roundeven %390 : f32
          %392 = arith.cmpf ult, %391, %cst_4 : f32
          %393 = arith.select %392, %cst_4, %391 : f32
          %394 = arith.cmpf ugt, %393, %cst_5 : f32
          %395 = arith.select %394, %cst_5, %393 : f32
          %396 = arith.fptosi %395 : f32 to i8
          %397 = arith.extsi %396 : i8 to i32
          linalg.yield %397 : i32
        } -> tensor<16x128xi32>
        %expanded_130 = tensor.expand_shape %329 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %330 = linalg.batch_matmul ins(%expanded_130, %231 : tensor<8x2x128xi32>, tensor<8x128x?xi32>) outs(%230 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %331 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%330, %expanded_84 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%226 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = arith.trunci %in : i64 to i32
          %384 = arith.sitofp %383 : i32 to f32
          %385 = arith.mulf %384, %in_154 : f32
          %386 = arith.mulf %385, %cst : f32
          linalg.yield %386 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_131 = tensor.collapse_shape %331 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %332 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%188, %collapsed_131 : tensor<i64>, tensor<16x?xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = linalg.index 1 : index
          %384 = arith.index_cast %383 : index to i64
          %385 = arith.cmpi sle, %384, %in : i64
          %386 = arith.select %385, %in_154, %cst_6 : f32
          %387 = arith.maximumf %386, %out : f32
          linalg.yield %387 : f32
        } -> tensor<16xf32>
        %333 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%188, %collapsed_131, %332 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%234 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_154: f32, %in_155: f32, %out: i8):
          %383 = linalg.index 1 : index
          %384 = arith.subf %in_154, %in_155 : f32
          %385 = math.exp %384 : f32
          %386 = arith.index_cast %383 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %385, %cst_8 : f32
          %389 = arith.mulf %388, %cst_5 : f32
          %390 = arith.cmpf une, %389, %389 : f32
          %391 = arith.select %390, %cst_8, %389 : f32
          %392 = arith.cmpf oeq, %391, %cst_1 : f32
          %393 = arith.select %392, %cst_2, %391 : f32
          %394 = arith.cmpf oeq, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_3, %393 : f32
          %396 = math.roundeven %395 : f32
          %397 = arith.cmpf ult, %396, %cst_4 : f32
          %398 = arith.select %397, %cst_4, %396 : f32
          %399 = arith.cmpf ugt, %398, %cst_5 : f32
          %400 = arith.select %399, %cst_5, %398 : f32
          %401 = arith.fptosi %400 : f32 to i8
          linalg.yield %401 : i8
        } -> tensor<16x?xi8>
        %expanded_132 = tensor.expand_shape %333 [[0, 1], [2]] output_shape [8, 2, %55] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %334 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%333 : tensor<16x?xi8>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %383 = arith.sitofp %in : i8 to f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %expanded_133 = tensor.expand_shape %334 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %335 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_132 : tensor<8x2x?xi8>) outs(%242 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %383 = arith.extsi %in : i8 to i32
          linalg.yield %383 : i32
        } -> tensor<8x2x?xi32>
        %336 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%335, %243 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%245 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_154: i32, %out: i32):
          %383 = arith.muli %in, %in_154 : i32
          %384 = arith.addi %383, %out : i32
          linalg.yield %384 : i32
        } -> tensor<8x2x8x16xi32>
        %337 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%336, %expanded_133 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%238 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_154: f32, %out: f32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %383, %cst_5 : f32
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %384 : f32
          %387 = arith.mulf %386, %34 : f32
          linalg.yield %387 : f32
        } -> tensor<8x2x8x16xf32>
        %338 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%197, %199 : tensor<16x128xf32>, tensor<16xf32>) outs(%224 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_154: f32, %out: i32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %in, %383 : f32
          %385 = arith.cmpf une, %384, %384 : f32
          %386 = arith.select %385, %cst_8, %384 : f32
          %387 = arith.cmpf oeq, %386, %cst_1 : f32
          %388 = arith.select %387, %cst_2, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_6 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = math.roundeven %390 : f32
          %392 = arith.cmpf ult, %391, %cst_4 : f32
          %393 = arith.select %392, %cst_4, %391 : f32
          %394 = arith.cmpf ugt, %393, %cst_5 : f32
          %395 = arith.select %394, %cst_5, %393 : f32
          %396 = arith.fptosi %395 : f32 to i8
          %397 = arith.extsi %396 : i8 to i32
          linalg.yield %397 : i32
        } -> tensor<16x128xi32>
        %expanded_134 = tensor.expand_shape %338 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %339 = linalg.batch_matmul ins(%expanded_134, %231 : tensor<8x2x128xi32>, tensor<8x128x?xi32>) outs(%230 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %340 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%339, %expanded_85 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%226 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = arith.trunci %in : i64 to i32
          %384 = arith.sitofp %383 : i32 to f32
          %385 = arith.mulf %384, %in_154 : f32
          %386 = arith.mulf %385, %cst : f32
          linalg.yield %386 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_135 = tensor.collapse_shape %340 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %341 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%194, %collapsed_135 : tensor<i64>, tensor<16x?xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = linalg.index 1 : index
          %384 = arith.index_cast %383 : index to i64
          %385 = arith.cmpi sle, %384, %in : i64
          %386 = arith.select %385, %in_154, %cst_6 : f32
          %387 = arith.maximumf %386, %out : f32
          linalg.yield %387 : f32
        } -> tensor<16xf32>
        %342 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%194, %collapsed_135, %341 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%234 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_154: f32, %in_155: f32, %out: i8):
          %383 = linalg.index 1 : index
          %384 = arith.subf %in_154, %in_155 : f32
          %385 = math.exp %384 : f32
          %386 = arith.index_cast %383 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %385, %cst_8 : f32
          %389 = arith.mulf %388, %cst_5 : f32
          %390 = arith.cmpf une, %389, %389 : f32
          %391 = arith.select %390, %cst_8, %389 : f32
          %392 = arith.cmpf oeq, %391, %cst_1 : f32
          %393 = arith.select %392, %cst_2, %391 : f32
          %394 = arith.cmpf oeq, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_3, %393 : f32
          %396 = math.roundeven %395 : f32
          %397 = arith.cmpf ult, %396, %cst_4 : f32
          %398 = arith.select %397, %cst_4, %396 : f32
          %399 = arith.cmpf ugt, %398, %cst_5 : f32
          %400 = arith.select %399, %cst_5, %398 : f32
          %401 = arith.fptosi %400 : f32 to i8
          linalg.yield %401 : i8
        } -> tensor<16x?xi8>
        %expanded_136 = tensor.expand_shape %342 [[0, 1], [2]] output_shape [8, 2, %55] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %343 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%342 : tensor<16x?xi8>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %383 = arith.sitofp %in : i8 to f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %expanded_137 = tensor.expand_shape %343 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %344 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_136 : tensor<8x2x?xi8>) outs(%242 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %383 = arith.extsi %in : i8 to i32
          linalg.yield %383 : i32
        } -> tensor<8x2x?xi32>
        %345 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%344, %243 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%245 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_154: i32, %out: i32):
          %383 = arith.muli %in, %in_154 : i32
          %384 = arith.addi %383, %out : i32
          linalg.yield %384 : i32
        } -> tensor<8x2x8x16xi32>
        %346 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%345, %expanded_137 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%238 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_154: f32, %out: f32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %383, %cst_5 : f32
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %384 : f32
          %387 = arith.mulf %386, %34 : f32
          linalg.yield %387 : f32
        } -> tensor<8x2x8x16xf32>
        %347 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%203, %205 : tensor<16x128xf32>, tensor<16xf32>) outs(%224 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_154: f32, %out: i32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %in, %383 : f32
          %385 = arith.cmpf une, %384, %384 : f32
          %386 = arith.select %385, %cst_8, %384 : f32
          %387 = arith.cmpf oeq, %386, %cst_1 : f32
          %388 = arith.select %387, %cst_2, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_6 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = math.roundeven %390 : f32
          %392 = arith.cmpf ult, %391, %cst_4 : f32
          %393 = arith.select %392, %cst_4, %391 : f32
          %394 = arith.cmpf ugt, %393, %cst_5 : f32
          %395 = arith.select %394, %cst_5, %393 : f32
          %396 = arith.fptosi %395 : f32 to i8
          %397 = arith.extsi %396 : i8 to i32
          linalg.yield %397 : i32
        } -> tensor<16x128xi32>
        %expanded_138 = tensor.expand_shape %347 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %348 = linalg.batch_matmul ins(%expanded_138, %231 : tensor<8x2x128xi32>, tensor<8x128x?xi32>) outs(%230 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %349 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%348, %expanded_86 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%226 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = arith.trunci %in : i64 to i32
          %384 = arith.sitofp %383 : i32 to f32
          %385 = arith.mulf %384, %in_154 : f32
          %386 = arith.mulf %385, %cst : f32
          linalg.yield %386 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_139 = tensor.collapse_shape %349 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %350 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%200, %collapsed_139 : tensor<i64>, tensor<16x?xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = linalg.index 1 : index
          %384 = arith.index_cast %383 : index to i64
          %385 = arith.cmpi sle, %384, %in : i64
          %386 = arith.select %385, %in_154, %cst_6 : f32
          %387 = arith.maximumf %386, %out : f32
          linalg.yield %387 : f32
        } -> tensor<16xf32>
        %351 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%200, %collapsed_139, %350 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%234 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_154: f32, %in_155: f32, %out: i8):
          %383 = linalg.index 1 : index
          %384 = arith.subf %in_154, %in_155 : f32
          %385 = math.exp %384 : f32
          %386 = arith.index_cast %383 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %385, %cst_8 : f32
          %389 = arith.mulf %388, %cst_5 : f32
          %390 = arith.cmpf une, %389, %389 : f32
          %391 = arith.select %390, %cst_8, %389 : f32
          %392 = arith.cmpf oeq, %391, %cst_1 : f32
          %393 = arith.select %392, %cst_2, %391 : f32
          %394 = arith.cmpf oeq, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_3, %393 : f32
          %396 = math.roundeven %395 : f32
          %397 = arith.cmpf ult, %396, %cst_4 : f32
          %398 = arith.select %397, %cst_4, %396 : f32
          %399 = arith.cmpf ugt, %398, %cst_5 : f32
          %400 = arith.select %399, %cst_5, %398 : f32
          %401 = arith.fptosi %400 : f32 to i8
          linalg.yield %401 : i8
        } -> tensor<16x?xi8>
        %expanded_140 = tensor.expand_shape %351 [[0, 1], [2]] output_shape [8, 2, %55] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %352 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%351 : tensor<16x?xi8>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %383 = arith.sitofp %in : i8 to f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %expanded_141 = tensor.expand_shape %352 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %353 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_140 : tensor<8x2x?xi8>) outs(%242 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %383 = arith.extsi %in : i8 to i32
          linalg.yield %383 : i32
        } -> tensor<8x2x?xi32>
        %354 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%353, %243 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%245 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_154: i32, %out: i32):
          %383 = arith.muli %in, %in_154 : i32
          %384 = arith.addi %383, %out : i32
          linalg.yield %384 : i32
        } -> tensor<8x2x8x16xi32>
        %355 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%354, %expanded_141 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%238 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_154: f32, %out: f32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %383, %cst_5 : f32
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %384 : f32
          %387 = arith.mulf %386, %34 : f32
          linalg.yield %387 : f32
        } -> tensor<8x2x8x16xf32>
        %356 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%209, %211 : tensor<16x128xf32>, tensor<16xf32>) outs(%224 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_154: f32, %out: i32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %in, %383 : f32
          %385 = arith.cmpf une, %384, %384 : f32
          %386 = arith.select %385, %cst_8, %384 : f32
          %387 = arith.cmpf oeq, %386, %cst_1 : f32
          %388 = arith.select %387, %cst_2, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_6 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = math.roundeven %390 : f32
          %392 = arith.cmpf ult, %391, %cst_4 : f32
          %393 = arith.select %392, %cst_4, %391 : f32
          %394 = arith.cmpf ugt, %393, %cst_5 : f32
          %395 = arith.select %394, %cst_5, %393 : f32
          %396 = arith.fptosi %395 : f32 to i8
          %397 = arith.extsi %396 : i8 to i32
          linalg.yield %397 : i32
        } -> tensor<16x128xi32>
        %expanded_142 = tensor.expand_shape %356 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %357 = linalg.batch_matmul ins(%expanded_142, %231 : tensor<8x2x128xi32>, tensor<8x128x?xi32>) outs(%230 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %358 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%357, %expanded_87 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%226 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = arith.trunci %in : i64 to i32
          %384 = arith.sitofp %383 : i32 to f32
          %385 = arith.mulf %384, %in_154 : f32
          %386 = arith.mulf %385, %cst : f32
          linalg.yield %386 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_143 = tensor.collapse_shape %358 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %359 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%206, %collapsed_143 : tensor<i64>, tensor<16x?xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = linalg.index 1 : index
          %384 = arith.index_cast %383 : index to i64
          %385 = arith.cmpi sle, %384, %in : i64
          %386 = arith.select %385, %in_154, %cst_6 : f32
          %387 = arith.maximumf %386, %out : f32
          linalg.yield %387 : f32
        } -> tensor<16xf32>
        %360 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%206, %collapsed_143, %359 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%234 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_154: f32, %in_155: f32, %out: i8):
          %383 = linalg.index 1 : index
          %384 = arith.subf %in_154, %in_155 : f32
          %385 = math.exp %384 : f32
          %386 = arith.index_cast %383 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %385, %cst_8 : f32
          %389 = arith.mulf %388, %cst_5 : f32
          %390 = arith.cmpf une, %389, %389 : f32
          %391 = arith.select %390, %cst_8, %389 : f32
          %392 = arith.cmpf oeq, %391, %cst_1 : f32
          %393 = arith.select %392, %cst_2, %391 : f32
          %394 = arith.cmpf oeq, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_3, %393 : f32
          %396 = math.roundeven %395 : f32
          %397 = arith.cmpf ult, %396, %cst_4 : f32
          %398 = arith.select %397, %cst_4, %396 : f32
          %399 = arith.cmpf ugt, %398, %cst_5 : f32
          %400 = arith.select %399, %cst_5, %398 : f32
          %401 = arith.fptosi %400 : f32 to i8
          linalg.yield %401 : i8
        } -> tensor<16x?xi8>
        %expanded_144 = tensor.expand_shape %360 [[0, 1], [2]] output_shape [8, 2, %55] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %361 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%360 : tensor<16x?xi8>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %383 = arith.sitofp %in : i8 to f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %expanded_145 = tensor.expand_shape %361 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %362 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_144 : tensor<8x2x?xi8>) outs(%242 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %383 = arith.extsi %in : i8 to i32
          linalg.yield %383 : i32
        } -> tensor<8x2x?xi32>
        %363 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%362, %243 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%245 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_154: i32, %out: i32):
          %383 = arith.muli %in, %in_154 : i32
          %384 = arith.addi %383, %out : i32
          linalg.yield %384 : i32
        } -> tensor<8x2x8x16xi32>
        %364 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%363, %expanded_145 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%238 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_154: f32, %out: f32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %383, %cst_5 : f32
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %384 : f32
          %387 = arith.mulf %386, %34 : f32
          linalg.yield %387 : f32
        } -> tensor<8x2x8x16xf32>
        %365 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%215, %217 : tensor<16x128xf32>, tensor<16xf32>) outs(%224 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_154: f32, %out: i32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %in, %383 : f32
          %385 = arith.cmpf une, %384, %384 : f32
          %386 = arith.select %385, %cst_8, %384 : f32
          %387 = arith.cmpf oeq, %386, %cst_1 : f32
          %388 = arith.select %387, %cst_2, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_6 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = math.roundeven %390 : f32
          %392 = arith.cmpf ult, %391, %cst_4 : f32
          %393 = arith.select %392, %cst_4, %391 : f32
          %394 = arith.cmpf ugt, %393, %cst_5 : f32
          %395 = arith.select %394, %cst_5, %393 : f32
          %396 = arith.fptosi %395 : f32 to i8
          %397 = arith.extsi %396 : i8 to i32
          linalg.yield %397 : i32
        } -> tensor<16x128xi32>
        %expanded_146 = tensor.expand_shape %365 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %366 = linalg.batch_matmul ins(%expanded_146, %231 : tensor<8x2x128xi32>, tensor<8x128x?xi32>) outs(%230 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %367 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%366, %expanded_88 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%226 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = arith.trunci %in : i64 to i32
          %384 = arith.sitofp %383 : i32 to f32
          %385 = arith.mulf %384, %in_154 : f32
          %386 = arith.mulf %385, %cst : f32
          linalg.yield %386 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_147 = tensor.collapse_shape %367 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %368 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%212, %collapsed_147 : tensor<i64>, tensor<16x?xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = linalg.index 1 : index
          %384 = arith.index_cast %383 : index to i64
          %385 = arith.cmpi sle, %384, %in : i64
          %386 = arith.select %385, %in_154, %cst_6 : f32
          %387 = arith.maximumf %386, %out : f32
          linalg.yield %387 : f32
        } -> tensor<16xf32>
        %369 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%212, %collapsed_147, %368 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%234 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_154: f32, %in_155: f32, %out: i8):
          %383 = linalg.index 1 : index
          %384 = arith.subf %in_154, %in_155 : f32
          %385 = math.exp %384 : f32
          %386 = arith.index_cast %383 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %385, %cst_8 : f32
          %389 = arith.mulf %388, %cst_5 : f32
          %390 = arith.cmpf une, %389, %389 : f32
          %391 = arith.select %390, %cst_8, %389 : f32
          %392 = arith.cmpf oeq, %391, %cst_1 : f32
          %393 = arith.select %392, %cst_2, %391 : f32
          %394 = arith.cmpf oeq, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_3, %393 : f32
          %396 = math.roundeven %395 : f32
          %397 = arith.cmpf ult, %396, %cst_4 : f32
          %398 = arith.select %397, %cst_4, %396 : f32
          %399 = arith.cmpf ugt, %398, %cst_5 : f32
          %400 = arith.select %399, %cst_5, %398 : f32
          %401 = arith.fptosi %400 : f32 to i8
          linalg.yield %401 : i8
        } -> tensor<16x?xi8>
        %expanded_148 = tensor.expand_shape %369 [[0, 1], [2]] output_shape [8, 2, %55] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %370 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%369 : tensor<16x?xi8>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %383 = arith.sitofp %in : i8 to f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %expanded_149 = tensor.expand_shape %370 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %371 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_148 : tensor<8x2x?xi8>) outs(%242 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %383 = arith.extsi %in : i8 to i32
          linalg.yield %383 : i32
        } -> tensor<8x2x?xi32>
        %372 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%371, %243 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%245 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_154: i32, %out: i32):
          %383 = arith.muli %in, %in_154 : i32
          %384 = arith.addi %383, %out : i32
          linalg.yield %384 : i32
        } -> tensor<8x2x8x16xi32>
        %373 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%372, %expanded_149 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%238 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_154: f32, %out: f32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %383, %cst_5 : f32
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %384 : f32
          %387 = arith.mulf %386, %34 : f32
          linalg.yield %387 : f32
        } -> tensor<8x2x8x16xf32>
        %374 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%221, %223 : tensor<16x128xf32>, tensor<16xf32>) outs(%224 : tensor<16x128xi32>) {
        ^bb0(%in: f32, %in_154: f32, %out: i32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %in, %383 : f32
          %385 = arith.cmpf une, %384, %384 : f32
          %386 = arith.select %385, %cst_8, %384 : f32
          %387 = arith.cmpf oeq, %386, %cst_1 : f32
          %388 = arith.select %387, %cst_2, %386 : f32
          %389 = arith.cmpf oeq, %388, %cst_6 : f32
          %390 = arith.select %389, %cst_3, %388 : f32
          %391 = math.roundeven %390 : f32
          %392 = arith.cmpf ult, %391, %cst_4 : f32
          %393 = arith.select %392, %cst_4, %391 : f32
          %394 = arith.cmpf ugt, %393, %cst_5 : f32
          %395 = arith.select %394, %cst_5, %393 : f32
          %396 = arith.fptosi %395 : f32 to i8
          %397 = arith.extsi %396 : i8 to i32
          linalg.yield %397 : i32
        } -> tensor<16x128xi32>
        %expanded_150 = tensor.expand_shape %374 [[0, 1], [2]] output_shape [8, 2, 128] : tensor<16x128xi32> into tensor<8x2x128xi32>
        %375 = linalg.batch_matmul ins(%expanded_150, %231 : tensor<8x2x128xi32>, tensor<8x128x?xi32>) outs(%230 : tensor<8x2x?xi64>) -> tensor<8x2x?xi64>
        %376 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%375, %expanded_89 : tensor<8x2x?xi64>, tensor<8x2xf32>) outs(%226 : tensor<8x2x?xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = arith.trunci %in : i64 to i32
          %384 = arith.sitofp %383 : i32 to f32
          %385 = arith.mulf %384, %in_154 : f32
          %386 = arith.mulf %385, %cst : f32
          linalg.yield %386 : f32
        } -> tensor<8x2x?xf32>
        %collapsed_151 = tensor.collapse_shape %376 [[0, 1], [2]] : tensor<8x2x?xf32> into tensor<16x?xf32>
        %377 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%218, %collapsed_151 : tensor<i64>, tensor<16x?xf32>) outs(%131 : tensor<16xf32>) {
        ^bb0(%in: i64, %in_154: f32, %out: f32):
          %383 = linalg.index 1 : index
          %384 = arith.index_cast %383 : index to i64
          %385 = arith.cmpi sle, %384, %in : i64
          %386 = arith.select %385, %in_154, %cst_6 : f32
          %387 = arith.maximumf %386, %out : f32
          linalg.yield %387 : f32
        } -> tensor<16xf32>
        %378 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%218, %collapsed_151, %377 : tensor<i64>, tensor<16x?xf32>, tensor<16xf32>) outs(%234 : tensor<16x?xi8>) {
        ^bb0(%in: i64, %in_154: f32, %in_155: f32, %out: i8):
          %383 = linalg.index 1 : index
          %384 = arith.subf %in_154, %in_155 : f32
          %385 = math.exp %384 : f32
          %386 = arith.index_cast %383 : index to i64
          %387 = arith.cmpi sle, %386, %in : i64
          %388 = arith.select %387, %385, %cst_8 : f32
          %389 = arith.mulf %388, %cst_5 : f32
          %390 = arith.cmpf une, %389, %389 : f32
          %391 = arith.select %390, %cst_8, %389 : f32
          %392 = arith.cmpf oeq, %391, %cst_1 : f32
          %393 = arith.select %392, %cst_2, %391 : f32
          %394 = arith.cmpf oeq, %393, %cst_6 : f32
          %395 = arith.select %394, %cst_3, %393 : f32
          %396 = math.roundeven %395 : f32
          %397 = arith.cmpf ult, %396, %cst_4 : f32
          %398 = arith.select %397, %cst_4, %396 : f32
          %399 = arith.cmpf ugt, %398, %cst_5 : f32
          %400 = arith.select %399, %cst_5, %398 : f32
          %401 = arith.fptosi %400 : f32 to i8
          linalg.yield %401 : i8
        } -> tensor<16x?xi8>
        %expanded_152 = tensor.expand_shape %378 [[0, 1], [2]] output_shape [8, 2, %55] : tensor<16x?xi8> into tensor<8x2x?xi8>
        %379 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%378 : tensor<16x?xi8>) outs(%61 : tensor<16xf32>) {
        ^bb0(%in: i8, %out: f32):
          %383 = arith.sitofp %in : i8 to f32
          %384 = arith.addf %383, %out : f32
          linalg.yield %384 : f32
        } -> tensor<16xf32>
        %expanded_153 = tensor.expand_shape %379 [[0, 1]] output_shape [8, 2] : tensor<16xf32> into tensor<8x2xf32>
        %380 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_152 : tensor<8x2x?xi8>) outs(%242 : tensor<8x2x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %383 = arith.extsi %in : i8 to i32
          linalg.yield %383 : i32
        } -> tensor<8x2x?xi32>
        %381 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%380, %243 : tensor<8x2x?xi32>, tensor<8x8x?x16xi32>) outs(%245 : tensor<8x2x8x16xi32>) {
        ^bb0(%in: i32, %in_154: i32, %out: i32):
          %383 = arith.muli %in, %in_154 : i32
          %384 = arith.addi %383, %out : i32
          linalg.yield %384 : i32
        } -> tensor<8x2x8x16xi32>
        %382 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%381, %expanded_153 : tensor<8x2x8x16xi32>, tensor<8x2xf32>) outs(%238 : tensor<8x2x8x16xf32>) {
        ^bb0(%in: i32, %in_154: f32, %out: f32):
          %383 = arith.divf %cst_0, %in_154 : f32
          %384 = arith.mulf %383, %cst_5 : f32
          %385 = arith.sitofp %in : i32 to f32
          %386 = arith.mulf %385, %384 : f32
          %387 = arith.mulf %386, %34 : f32
          linalg.yield %387 : f32
        } -> tensor<8x2x8x16xf32>
        iree_tensor_ext.dispatch.tensor.store %247, %46, offsets = [0, 0, 0, 0, 0], sizes = [1, 8, 2, 8, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x8x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %256, %46, offsets = [1, 0, 0, 0, 0], sizes = [1, 8, 2, 8, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x8x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %265, %46, offsets = [2, 0, 0, 0, 0], sizes = [1, 8, 2, 8, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x8x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %274, %46, offsets = [3, 0, 0, 0, 0], sizes = [1, 8, 2, 8, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x8x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %283, %46, offsets = [4, 0, 0, 0, 0], sizes = [1, 8, 2, 8, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x8x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %292, %46, offsets = [5, 0, 0, 0, 0], sizes = [1, 8, 2, 8, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x8x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %301, %46, offsets = [6, 0, 0, 0, 0], sizes = [1, 8, 2, 8, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x8x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %310, %46, offsets = [7, 0, 0, 0, 0], sizes = [1, 8, 2, 8, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x8x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %319, %46, offsets = [8, 0, 0, 0, 0], sizes = [1, 8, 2, 8, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x8x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %328, %46, offsets = [9, 0, 0, 0, 0], sizes = [1, 8, 2, 8, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x8x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %337, %46, offsets = [10, 0, 0, 0, 0], sizes = [1, 8, 2, 8, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x8x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %346, %46, offsets = [11, 0, 0, 0, 0], sizes = [1, 8, 2, 8, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x8x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %355, %46, offsets = [12, 0, 0, 0, 0], sizes = [1, 8, 2, 8, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x8x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %364, %46, offsets = [13, 0, 0, 0, 0], sizes = [1, 8, 2, 8, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x8x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %373, %46, offsets = [14, 0, 0, 0, 0], sizes = [1, 8, 2, 8, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x8x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %382, %46, offsets = [15, 0, 0, 0, 0], sizes = [1, 8, 2, 8, 16], strides = [1, 1, 1, 1, 1] : tensor<8x2x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x2x8x16xf32>>
        return
      }
    }
  }
}
