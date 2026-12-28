hal.executable public @main$async_dispatch_13 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 2048 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_13_matmul_like_3x3x4x16xD_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2, %arg3)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_13_matmul_like_3x3x4x16xD_i32() {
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
        %c9 = arith.constant 9 : index
        %c32 = arith.constant 32 : index
        %c2 = arith.constant 2 : index
        %c1 = arith.constant 1 : index
        %cst_8 = arith.constant 0.00787401571 : f32
        %c0 = arith.constant 0 : index
        %c2304 = arith.constant 2304 : index
        %c2560 = arith.constant 2560 : index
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
            %15[<umin = 2880, umax = 2880, udiv = 2880>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>, <umin = 2816, umax = 2816, udiv = 2816>], 
            %16[<umin = 2816, umax = 2816, udiv = 2816>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>], 
            %17[<umin = 205056, umax = 205056, udiv = 205056>, <umin = 198144, umax = 198144, udiv = 198144>, <umin = 191232, umax = 191232, udiv = 191232>, <umin = 184320, umax = 184320, udiv = 184320>, <umin = 177408, umax = 177408, udiv = 177408>, <umin = 170496, umax = 170496, udiv = 170496>, <umin = 163584, umax = 163584, udiv = 163584>, <umin = 156672, umax = 156672, udiv = 156672>, <umin = 149760, umax = 149760, udiv = 149760>, <umin = 142848, umax = 142848, udiv = 142848>, <umin = 135936, umax = 135936, udiv = 135936>, <umin = 129024, umax = 129024, udiv = 129024>, <umin = 122112, umax = 122112, udiv = 122112>, <umin = 115200, umax = 115200, udiv = 115200>, <umin = 108288, umax = 108288, udiv = 108288>, <umin = 101376, umax = 101376, udiv = 101376>, <umin = 94464, umax = 94464, udiv = 94464>, <umin = 87552, umax = 87552, udiv = 87552>, <umin = 80640, umax = 80640, udiv = 80640>, <umin = 73728, umax = 73728, udiv = 73728>, <umin = 66816, umax = 66816, udiv = 66816>, <umin = 59904, umax = 59904, udiv = 59904>, <umin = 52992, umax = 52992, udiv = 52992>, <umin = 46080, umax = 46080, udiv = 46080>, <umin = 39168, umax = 39168, udiv = 39168>, <umin = 32256, umax = 32256, udiv = 32256>, <umin = 25344, umax = 25344, udiv = 25344>, <umin = 18432, umax = 18432, udiv = 18432>, <umin = 11520, umax = 11520, udiv = 11520>, <umin = 4608, umax = 4608, udiv = 4608>], 
            %18[<umin = 2293504, umax = 2293504, udiv = 2293504>, <umin = 2290432, umax = 2290432, udiv = 2290432>, <umin = 2287360, umax = 2287360, udiv = 2287360>, <umin = 2284288, umax = 2284288, udiv = 2284288>, <umin = 2281216, umax = 2281216, udiv = 2281216>, <umin = 2278144, umax = 2278144, udiv = 2278144>, <umin = 2275072, umax = 2275072, udiv = 2275072>, <umin = 2272000, umax = 2272000, udiv = 2272000>, <umin = 2268928, umax = 2268928, udiv = 2268928>, <umin = 2265856, umax = 2265856, udiv = 2265856>, <umin = 2262784, umax = 2262784, udiv = 2262784>, <umin = 2259712, umax = 2259712, udiv = 2259712>, <umin = 2256640, umax = 2256640, udiv = 2256640>, <umin = 2253568, umax = 2253568, udiv = 2253568>, <umin = 2250496, umax = 2250496, udiv = 2250496>, <umin = 2247424, umax = 2247424, udiv = 2247424>, <umin = 2244352, umax = 2244352, udiv = 2244352>, <umin = 2241280, umax = 2241280, udiv = 2241280>, <umin = 2238208, umax = 2238208, udiv = 2238208>, <umin = 2235136, umax = 2235136, udiv = 2235136>, <umin = 2232064, umax = 2232064, udiv = 2232064>, <umin = 2228992, umax = 2228992, udiv = 2228992>, <umin = 2225920, umax = 2225920, udiv = 2225920>, <umin = 2222848, umax = 2222848, udiv = 2222848>, <umin = 2219776, umax = 2219776, udiv = 2219776>, <umin = 2216704, umax = 2216704, udiv = 2216704>, <umin = 2213632, umax = 2213632, udiv = 2213632>, <umin = 2210560, umax = 2210560, udiv = 2210560>, <umin = 2207488, umax = 2207488, udiv = 2207488>, <umin = 2204416, umax = 2204416, udiv = 2204416>], 
            %19[<umin = 11796480, umax = 11796480, udiv = 11796480>, <umin = 12192768, umax = 12192768, udiv = 12192768>, <umin = 12589056, umax = 12589056, udiv = 12589056>, <umin = 12985344, umax = 12985344, udiv = 12985344>, <umin = 13381632, umax = 13381632, udiv = 13381632>, <umin = 13777920, umax = 13777920, udiv = 13777920>, <umin = 14174208, umax = 14174208, udiv = 14174208>, <umin = 14570496, umax = 14570496, udiv = 14570496>, <umin = 14966784, umax = 14966784, udiv = 14966784>, <umin = 15363072, umax = 15363072, udiv = 15363072>, <umin = 15759360, umax = 15759360, udiv = 15759360>, <umin = 16155648, umax = 16155648, udiv = 16155648>, <umin = 16551936, umax = 16551936, udiv = 16551936>, <umin = 16948224, umax = 16948224, udiv = 16948224>, <umin = 17344512, umax = 17344512, udiv = 17344512>, <umin = 17740800, umax = 17740800, udiv = 17740800>, <umin = 18137088, umax = 18137088, udiv = 18137088>, <umin = 18533376, umax = 18533376, udiv = 18533376>, <umin = 18929664, umax = 18929664, udiv = 18929664>, <umin = 19325952, umax = 19325952, udiv = 19325952>, <umin = 19722240, umax = 19722240, udiv = 19722240>, <umin = 20118528, umax = 20118528, udiv = 20118528>, <umin = 20514816, umax = 20514816, udiv = 20514816>, <umin = 20911104, umax = 20911104, udiv = 20911104>, <umin = 21307392, umax = 21307392, udiv = 21307392>, <umin = 21703680, umax = 21703680, udiv = 21703680>, <umin = 22099968, umax = 22099968, udiv = 22099968>, <umin = 22496256, umax = 22496256, udiv = 22496256>, <umin = 22892544, umax = 22892544, udiv = 22892544>, <umin = 23288832, umax = 23288832, udiv = 23288832>], 
            %20[<umin = 5184, umax = 5184, udiv = 5184>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>, <umin = 64, umax = 64, udiv = 64>], 
            %21[<umin = 5248, umax = 5248, udiv = 5248>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>, <umin = 128, umax = 128, udiv = 128>], 
            %26<umin = 0, umax = 9007199254740991>, 
            %31<umin = 0, umax = 9007199254740991>, 
            %36<umin = 0, umax = 9007199254740991>, 
            %38[<umin = 0, umax = 0>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 4096, umax = 4096, udiv = 4096>, <umin = 6144, umax = 6144, udiv = 6144>, <umin = 8192, umax = 8192, udiv = 8192>, <umin = 10240, umax = 10240, udiv = 10240>, <umin = 12288, umax = 12288, udiv = 12288>, <umin = 14336, umax = 14336, udiv = 14336>, <umin = 16384, umax = 16384, udiv = 16384>, <umin = 18432, umax = 18432, udiv = 18432>, <umin = 20480, umax = 20480, udiv = 20480>, <umin = 22528, umax = 22528, udiv = 22528>, <umin = 24576, umax = 24576, udiv = 24576>, <umin = 26624, umax = 26624, udiv = 26624>, <umin = 28672, umax = 28672, udiv = 28672>, <umin = 30720, umax = 30720, udiv = 30720>, <umin = 32768, umax = 32768, udiv = 32768>, <umin = 34816, umax = 34816, udiv = 34816>, <umin = 36864, umax = 36864, udiv = 36864>, <umin = 38912, umax = 38912, udiv = 38912>, <umin = 40960, umax = 40960, udiv = 40960>, <umin = 43008, umax = 43008, udiv = 43008>, <umin = 45056, umax = 45056, udiv = 45056>, <umin = 47104, umax = 47104, udiv = 47104>, <umin = 49152, umax = 49152, udiv = 49152>, <umin = 51200, umax = 51200, udiv = 51200>, <umin = 53248, umax = 53248, udiv = 53248>, <umin = 55296, umax = 55296, udiv = 55296>, <umin = 57344, umax = 57344, udiv = 57344>, <umin = 59392, umax = 59392, udiv = 59392>]
          : index, index, index, index, index, index, index, index, index, index, index
        %40 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%39#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xi32>>
        %41 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%39#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xf32>>
        %42 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%39#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %43 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2304) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %44 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2560) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %45 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%39#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<9x64xf32>>
        %46 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<61440x3x64xi8>>
        %47 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>>
        %48 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%39#4) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x4x2064x16xi8>>
        %49 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%39#5) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %50 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%39#6) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<576xi8>>
        %51 = iree_tensor_ext.dispatch.workload.ordinal %39#7, 0 : index
        %52 = iree_tensor_ext.dispatch.workload.ordinal %39#8, 1 : index
        %53 = iree_tensor_ext.dispatch.workload.ordinal %39#9, 2 : index
        %54 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [0], sizes = [576], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xi32>> -> tensor<576xi32>
        %55 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [0], sizes = [576], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576xf32>> -> tensor<576xf32>
        %56 = iree_tensor_ext.dispatch.tensor.load %42, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %57 = iree_tensor_ext.dispatch.tensor.load %43, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %58 = iree_tensor_ext.dispatch.tensor.load %44, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %59 = iree_tensor_ext.dispatch.tensor.load %45, offsets = [0, 0], sizes = [9, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<9x64xf32>> -> tensor<9x64xf32>
        %60 = iree_tensor_ext.dispatch.tensor.load %47, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>> -> tensor<i64>
        %61 = util.assume.int %51<umin = 0, umax = 2048> : index
        %62 = util.assume.int %52<umin = 0, umax = 2048> : index
        %63 = util.assume.int %53<umin = 0, umax = 2048> : index
        %64 = tensor.empty() : tensor<576xf32>
        %65 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%54, %55, %56 : tensor<576xi32>, tensor<576xf32>, tensor<f32>) outs(%64 : tensor<576xf32>) {
        ^bb0(%in: i32, %in_16: f32, %in_17: f32, %out: f32):
          %103 = arith.sitofp %in : i32 to f32
          %104 = arith.mulf %103, %in_16 : f32
          %105 = arith.mulf %in_17, %cst_8 : f32
          %106 = arith.mulf %104, %105 : f32
          linalg.yield %106 : f32
        } -> tensor<576xf32>
        %expanded = tensor.expand_shape %65 [[0, 1, 2, 3, 4, 5]] output_shape [1, 9, 1, 32, 2, 1] : tensor<576xf32> into tensor<1x9x1x32x2x1xf32>
        %66 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%64 : tensor<576xf32>) {
        ^bb0(%out: f32):
          %103 = linalg.index 0 : index
          %104 = arith.remsi %103, %c2 : index
          %105 = arith.divsi %103, %c2 : index
          %106 = arith.remsi %105, %c32 : index
          %107 = arith.divsi %105, %c32 : index
          %108 = arith.remsi %107, %c9 : index
          %109 = arith.subi %c1, %104 : index
          %extracted = tensor.extract %expanded[%c0, %108, %c0, %106, %109, %c0] : tensor<1x9x1x32x2x1xf32>
          %110 = arith.negf %extracted : f32
          %111 = arith.cmpi eq, %109, %c1 : index
          %112 = arith.select %111, %110, %extracted : f32
          linalg.yield %112 : f32
        } -> tensor<576xf32>
        %expanded_9 = tensor.expand_shape %66 [[0, 1]] output_shape [9, 64] : tensor<576xf32> into tensor<9x64xf32>
        %expanded_10 = tensor.expand_shape %65 [[0, 1]] output_shape [9, 64] : tensor<576xf32> into tensor<9x64xf32>
        %67 = tensor.empty() : tensor<9xf32>
        %68 = linalg.fill ins(%cst_4 : f32) outs(%67 : tensor<9xf32>) -> tensor<9xf32>
        %69 = tensor.empty() : tensor<9x64xf32>
        %70 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%expanded_10, %57, %expanded_9, %58, %59 : tensor<9x64xf32>, tensor<64xf32>, tensor<9x64xf32>, tensor<64xf32>, tensor<9x64xf32>) outs(%69 : tensor<9x64xf32>) {
        ^bb0(%in: f32, %in_16: f32, %in_17: f32, %in_18: f32, %in_19: f32, %out: f32):
          %103 = arith.mulf %in_17, %in_18 : f32
          %104 = arith.mulf %in, %in_16 : f32
          %105 = arith.addf %104, %103 : f32
          %106 = arith.mulf %105, %in_19 : f32
          linalg.yield %106 : f32
        } -> tensor<9x64xf32>
        %71 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%70 : tensor<9x64xf32>) outs(%68 : tensor<9xf32>) {
        ^bb0(%in: f32, %out: f32):
          %103 = math.absf %in : f32
          %104 = arith.maximumf %103, %out : f32
          linalg.yield %104 : f32
        } -> tensor<9xf32>
        %72 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%71 : tensor<9xf32>) outs(%67 : tensor<9xf32>) {
        ^bb0(%in: f32, %out: f32):
          %103 = arith.mulf %in, %cst_8 : f32
          linalg.yield %103 : f32
        } -> tensor<9xf32>
        %73 = tensor.empty() : tensor<9x64xi32>
        %74 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%70, %72 : tensor<9x64xf32>, tensor<9xf32>) outs(%73 : tensor<9x64xi32>) {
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
        } -> tensor<9x64xi32>
        %expanded_11 = tensor.expand_shape %72 [[0, 1]] output_shape [3, 3] : tensor<9xf32> into tensor<3x3xf32>
        %expanded_12 = tensor.expand_shape %74 [[0, 1], [2]] output_shape [3, 3, 64] : tensor<9x64xi32> into tensor<3x3x64xi32>
        %75 = tensor.empty(%61) : tensor<3x3x?xf32>
        %76 = tensor.empty(%61) : tensor<3x3x?xi64>
        %77 = tensor.empty(%61) : tensor<3x64x?xi32>
        %78 = iree_tensor_ext.dispatch.tensor.load %46, offsets = [%39#10, 0, 0], sizes = [%61, 3, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<61440x3x64xi8>> -> tensor<?x3x64xi8>
        %79 = linalg.fill ins(%c0_i64 : i64) outs(%76 : tensor<3x3x?xi64>) -> tensor<3x3x?xi64>
        %80 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%78 : tensor<?x3x64xi8>) outs(%77 : tensor<3x64x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %103 = arith.extsi %in : i8 to i32
          linalg.yield %103 : i32
        } -> tensor<3x64x?xi32>
        %81 = linalg.batch_matmul ins(%expanded_12, %80 : tensor<3x3x64xi32>, tensor<3x64x?xi32>) outs(%79 : tensor<3x3x?xi64>) -> tensor<3x3x?xi64>
        %82 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%81, %expanded_11 : tensor<3x3x?xi64>, tensor<3x3xf32>) outs(%75 : tensor<3x3x?xf32>) {
        ^bb0(%in: i64, %in_16: f32, %out: f32):
          %103 = arith.trunci %in : i64 to i32
          %104 = arith.sitofp %103 : i32 to f32
          %105 = arith.mulf %104, %in_16 : f32
          %106 = arith.mulf %105, %cst : f32
          linalg.yield %106 : f32
        } -> tensor<3x3x?xf32>
        %collapsed = tensor.collapse_shape %82 [[0, 1], [2]] : tensor<3x3x?xf32> into tensor<9x?xf32>
        %83 = tensor.empty(%62) : tensor<9x?xi8>
        %84 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%60, %collapsed : tensor<i64>, tensor<9x?xf32>) outs(%68 : tensor<9xf32>) {
        ^bb0(%in: i64, %in_16: f32, %out: f32):
          %103 = linalg.index 1 : index
          %104 = arith.index_cast %103 : index to i64
          %105 = arith.cmpi sle, %104, %in : i64
          %106 = arith.select %105, %in_16, %cst_4 : f32
          %107 = arith.maximumf %106, %out : f32
          linalg.yield %107 : f32
        } -> tensor<9xf32>
        %85 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%60, %collapsed, %84 : tensor<i64>, tensor<9x?xf32>, tensor<9xf32>) outs(%83 : tensor<9x?xi8>) {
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
        } -> tensor<9x?xi8>
        %expanded_13 = tensor.expand_shape %85 [[0, 1], [2]] output_shape [3, 3, %61] : tensor<9x?xi8> into tensor<3x3x?xi8>
        %86 = linalg.fill ins(%cst_1 : f32) outs(%67 : tensor<9xf32>) -> tensor<9xf32>
        %87 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%85 : tensor<9x?xi8>) outs(%86 : tensor<9xf32>) {
        ^bb0(%in: i8, %out: f32):
          %103 = arith.sitofp %in : i8 to f32
          %104 = arith.addf %103, %out : f32
          linalg.yield %104 : f32
        } -> tensor<9xf32>
        %expanded_14 = tensor.expand_shape %87 [[0, 1]] output_shape [3, 3] : tensor<9xf32> into tensor<3x3xf32>
        %88 = tensor.empty() : tensor<3x3x4x16xf32>
        %89 = tensor.empty() : tensor<3x3x4x16xi32>
        %90 = tensor.empty(%63) : tensor<3x4x?x16xi32>
        %91 = iree_tensor_ext.dispatch.tensor.load %48, offsets = [0, 0, 0, 0], sizes = [3, 4, %63, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x4x2064x16xi8>> -> tensor<3x4x?x16xi8>
        %92 = tensor.empty(%62) : tensor<3x3x?xi32>
        %93 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%91 : tensor<3x4x?x16xi8>) outs(%90 : tensor<3x4x?x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %103 = arith.extsi %in : i8 to i32
          linalg.yield %103 : i32
        } -> tensor<3x4x?x16xi32>
        %94 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_13 : tensor<3x3x?xi8>) outs(%92 : tensor<3x3x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %103 = arith.extsi %in : i8 to i32
          linalg.yield %103 : i32
        } -> tensor<3x3x?xi32>
        %95 = linalg.fill ins(%c0_i32 : i32) outs(%89 : tensor<3x3x4x16xi32>) -> tensor<3x3x4x16xi32>
        %96 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]} ins(%94, %93 : tensor<3x3x?xi32>, tensor<3x4x?x16xi32>) outs(%95 : tensor<3x3x4x16xi32>) {
        ^bb0(%in: i32, %in_16: i32, %out: i32):
          %103 = arith.muli %in, %in_16 : i32
          %104 = arith.addi %103, %out : i32
          linalg.yield %104 : i32
        } -> tensor<3x3x4x16xi32>
        %97 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%96, %expanded_14 : tensor<3x3x4x16xi32>, tensor<3x3xf32>) outs(%88 : tensor<3x3x4x16xf32>) {
        ^bb0(%in: i32, %in_16: f32, %out: f32):
          %103 = arith.divf %cst_0, %in_16 : f32
          %104 = arith.mulf %103, %cst_7 : f32
          %105 = arith.sitofp %in : i32 to f32
          %106 = arith.mulf %105, %104 : f32
          %107 = arith.mulf %106, %37 : f32
          linalg.yield %107 : f32
        } -> tensor<3x3x4x16xf32>
        %collapsed_15 = tensor.collapse_shape %97 [[0, 1, 2, 3]] : tensor<3x3x4x16xf32> into tensor<576xf32>
        %98 = tensor.empty() : tensor<f32>
        %99 = linalg.fill ins(%cst_4 : f32) outs(%98 : tensor<f32>) -> tensor<f32>
        %100 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%collapsed_15 : tensor<576xf32>) outs(%99 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %103 = math.absf %in : f32
          %104 = arith.maximumf %103, %out : f32
          linalg.yield %104 : f32
        } -> tensor<f32>
        %101 = tensor.empty() : tensor<576xi8>
        %102 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed_15, %100 : tensor<576xf32>, tensor<f32>) outs(%101 : tensor<576xi8>) {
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
        } -> tensor<576xi8>
        iree_tensor_ext.dispatch.tensor.store %100, %49, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        iree_tensor_ext.dispatch.tensor.store %102, %50, offsets = [0], sizes = [576], strides = [1] : tensor<576xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<576xi8>>
        return
      }
    }
  }
}
