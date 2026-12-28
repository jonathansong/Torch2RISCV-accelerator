hal.executable public @main$async_dispatch_13 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @main$async_dispatch_13_matmul_like_4x16x16xD_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_13_matmul_like_4x16x16xD_i32() {
        %c32_i64 = arith.constant 32 : i64
        %cst = arith.constant 6.250000e-02 : f32
        %c0_i64 = arith.constant 0 : i64
        %cst_0 = arith.constant 1.000000e+00 : f32
        %cst_1 = arith.constant 0x7F800000 : f32
        %cst_2 = arith.constant 3.40282347E+38 : f32
        %cst_3 = arith.constant 0xFF800000 : f32
        %cst_4 = arith.constant -3.40282347E+38 : f32
        %cst_5 = arith.constant -1.270000e+02 : f32
        %cst_6 = arith.constant 1.270000e+02 : f32
        %c4 = arith.constant 4 : index
        %c2 = arith.constant 2 : index
        %c1 = arith.constant 1 : index
        %cst_7 = arith.constant 0.00787401571 : f32
        %cst_8 = arith.constant 0.000000e+00 : f32
        %cst_9 = arith.constant 3.906250e-03 : f32
        %cst_10 = arith.constant 9.99999997E-7 : f32
        %c0 = arith.constant 0 : index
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
        %22 = arith.index_castui %7 : i32 to index
        %23 = arith.index_castui %8 : i32 to index
        %24 = arith.extui %9 : i32 to i64
        %25 = arith.extui %10 : i32 to i64
        %26 = arith.shli %25, %c32_i64 : i64
        %27 = arith.ori %24, %26 : i64
        %28 = arith.index_castui %27 : i64 to index
        %29 = arith.extui %11 : i32 to i64
        %30 = arith.extui %12 : i32 to i64
        %31 = arith.shli %30, %c32_i64 : i64
        %32 = arith.ori %29, %31 : i64
        %33 = arith.index_castui %32 : i64 to index
        %34 = arith.bitcast %13 : i32 to f32
        %35 = arith.index_castui %14 : i32 to index
        %36:12 = util.assume.int 
            %15[<umin = 5824, umax = 5824, udiv = 5824>, <umin = 10944, umax = 10944, udiv = 10944>, <umin = 10944, umax = 10944, udiv = 10944>, <umin = 10944, umax = 10944, udiv = 10944>, <umin = 10944, umax = 10944, udiv = 10944>, <umin = 10944, umax = 10944, udiv = 10944>, <umin = 10944, umax = 10944, udiv = 10944>, <umin = 10944, umax = 10944, udiv = 10944>, <umin = 10944, umax = 10944, udiv = 10944>, <umin = 10944, umax = 10944, udiv = 10944>, <umin = 10944, umax = 10944, udiv = 10944>, <umin = 10944, umax = 10944, udiv = 10944>, <umin = 10944, umax = 10944, udiv = 10944>, <umin = 10944, umax = 10944, udiv = 10944>, <umin = 10944, umax = 10944, udiv = 10944>, <umin = 10944, umax = 10944, udiv = 10944>, <umin = 10944, umax = 10944, udiv = 10944>, <umin = 9600, umax = 9600, udiv = 9600>], 
            %16[<umin = 9920, umax = 9920, udiv = 9920>, <umin = 9920, umax = 9920, udiv = 9920>, <umin = 9920, umax = 9920, udiv = 9920>, <umin = 9920, umax = 9920, udiv = 9920>, <umin = 9920, umax = 9920, udiv = 9920>, <umin = 6016, umax = 6016, udiv = 6016>, <umin = 9920, umax = 9920, udiv = 9920>, <umin = 9920, umax = 9920, udiv = 9920>, <umin = 9920, umax = 9920, udiv = 9920>, <umin = 9920, umax = 9920, udiv = 9920>, <umin = 9920, umax = 9920, udiv = 9920>, <umin = 6016, umax = 6016, udiv = 6016>, <umin = 9920, umax = 9920, udiv = 9920>, <umin = 9920, umax = 9920, udiv = 9920>, <umin = 9920, umax = 9920, udiv = 9920>, <umin = 9920, umax = 9920, udiv = 9920>, <umin = 9920, umax = 9920, udiv = 9920>, <umin = 6016, umax = 6016, udiv = 6016>], 
            %17[<umin = 2624, umax = 2624, udiv = 2624>, <umin = 2624, umax = 2624, udiv = 2624>, <umin = 2624, umax = 2624, udiv = 2624>, <umin = 2624, umax = 2624, udiv = 2624>, <umin = 2624, umax = 2624, udiv = 2624>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 2624, umax = 2624, udiv = 2624>, <umin = 2624, umax = 2624, udiv = 2624>, <umin = 2624, umax = 2624, udiv = 2624>, <umin = 2624, umax = 2624, udiv = 2624>, <umin = 2624, umax = 2624, udiv = 2624>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 2624, umax = 2624, udiv = 2624>, <umin = 2624, umax = 2624, udiv = 2624>, <umin = 2624, umax = 2624, udiv = 2624>, <umin = 2624, umax = 2624, udiv = 2624>, <umin = 2624, umax = 2624, udiv = 2624>, <umin = 3648, umax = 3648, udiv = 3648>], 
            %18[<umin = 1452544, umax = 1452544, udiv = 1452544>, <umin = 1441280, umax = 1441280, udiv = 1441280>, <umin = 1430016, umax = 1430016, udiv = 1430016>, <umin = 1418752, umax = 1418752, udiv = 1418752>, <umin = 1407488, umax = 1407488, udiv = 1407488>, <umin = 1396224, umax = 1396224, udiv = 1396224>, <umin = 1384960, umax = 1384960, udiv = 1384960>, <umin = 1373696, umax = 1373696, udiv = 1373696>, <umin = 1362432, umax = 1362432, udiv = 1362432>, <umin = 1351168, umax = 1351168, udiv = 1351168>, <umin = 1339904, umax = 1339904, udiv = 1339904>, <umin = 1328640, umax = 1328640, udiv = 1328640>, <umin = 1317376, umax = 1317376, udiv = 1317376>, <umin = 1306112, umax = 1306112, udiv = 1306112>, <umin = 1294848, umax = 1294848, udiv = 1294848>, <umin = 1283584, umax = 1283584, udiv = 1283584>, <umin = 1272320, umax = 1272320, udiv = 1272320>, <umin = 1261056, umax = 1261056, udiv = 1261056>], 
            %19[<umin = 1768960, umax = 1768960, udiv = 1768960>, <umin = 1751552, umax = 1751552, udiv = 1751552>, <umin = 1734144, umax = 1734144, udiv = 1734144>, <umin = 1716736, umax = 1716736, udiv = 1716736>, <umin = 1699328, umax = 1699328, udiv = 1699328>, <umin = 1681920, umax = 1681920, udiv = 1681920>, <umin = 1664512, umax = 1664512, udiv = 1664512>, <umin = 1647104, umax = 1647104, udiv = 1647104>, <umin = 1629696, umax = 1629696, udiv = 1629696>, <umin = 1612288, umax = 1612288, udiv = 1612288>, <umin = 1594880, umax = 1594880, udiv = 1594880>, <umin = 1577472, umax = 1577472, udiv = 1577472>, <umin = 1560064, umax = 1560064, udiv = 1560064>, <umin = 1542656, umax = 1542656, udiv = 1542656>, <umin = 1525248, umax = 1525248, udiv = 1525248>, <umin = 1507840, umax = 1507840, udiv = 1507840>, <umin = 1490432, umax = 1490432, udiv = 1490432>, <umin = 1473024, umax = 1473024, udiv = 1473024>], 
            %20[<umin = 5002752, umax = 5002752, udiv = 5002752>, <umin = 4997632, umax = 4997632, udiv = 4997632>, <umin = 4992512, umax = 4992512, udiv = 4992512>, <umin = 4987392, umax = 4987392, udiv = 4987392>, <umin = 4982272, umax = 4982272, udiv = 4982272>, <umin = 4977152, umax = 4977152, udiv = 4977152>, <umin = 4972032, umax = 4972032, udiv = 4972032>, <umin = 4966912, umax = 4966912, udiv = 4966912>, <umin = 4961792, umax = 4961792, udiv = 4961792>, <umin = 4956672, umax = 4956672, udiv = 4956672>, <umin = 4951552, umax = 4951552, udiv = 4951552>, <umin = 4946432, umax = 4946432, udiv = 4946432>, <umin = 4941312, umax = 4941312, udiv = 4941312>, <umin = 4936192, umax = 4936192, udiv = 4936192>, <umin = 4931072, umax = 4931072, udiv = 4931072>, <umin = 4925952, umax = 4925952, udiv = 4925952>, <umin = 4920832, umax = 4920832, udiv = 4920832>, <umin = 4915712, umax = 4915712, udiv = 4915712>], 
            %21[<umin = 2359296, umax = 2359296, udiv = 2359296>, <umin = 2494464, umax = 2494464, udiv = 2494464>, <umin = 2629632, umax = 2629632, udiv = 2629632>, <umin = 2764800, umax = 2764800, udiv = 2764800>, <umin = 2899968, umax = 2899968, udiv = 2899968>, <umin = 3035136, umax = 3035136, udiv = 3035136>, <umin = 3170304, umax = 3170304, udiv = 3170304>, <umin = 3305472, umax = 3305472, udiv = 3305472>, <umin = 3440640, umax = 3440640, udiv = 3440640>, <umin = 3575808, umax = 3575808, udiv = 3575808>, <umin = 3710976, umax = 3710976, udiv = 3710976>, <umin = 3846144, umax = 3846144, udiv = 3846144>, <umin = 3981312, umax = 3981312, udiv = 3981312>, <umin = 4116480, umax = 4116480, udiv = 4116480>, <umin = 4251648, umax = 4251648, udiv = 4251648>, <umin = 4386816, umax = 4386816, udiv = 4386816>, <umin = 4521984, umax = 4521984, udiv = 4521984>, <umin = 4657152, umax = 4657152, udiv = 4657152>], 
            %22[<umin = 3648, umax = 3648, udiv = 3648>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 3648, umax = 3648, udiv = 3648>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 4672, umax = 4672, udiv = 4672>, <umin = 2624, umax = 2624, udiv = 2624>], 
            %23[<umin = 3712, umax = 3712, udiv = 3712>, <umin = 3712, umax = 3712, udiv = 3712>, <umin = 3712, umax = 3712, udiv = 3712>, <umin = 3712, umax = 3712, udiv = 3712>, <umin = 3712, umax = 3712, udiv = 3712>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4736, umax = 4736, udiv = 4736>, <umin = 4672, umax = 4672, udiv = 4672>], 
            %28<umin = 0, umax = 9007199254740991>, 
            %33<umin = 0, umax = 9007199254740991>, 
            %35[<umin = 0, umax = 0>, <umin = 512, umax = 512, udiv = 512>, <umin = 1024, umax = 1024, udiv = 1024>, <umin = 1536, umax = 1536, udiv = 1536>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 2560, umax = 2560, udiv = 2560>, <umin = 3072, umax = 3072, udiv = 3072>, <umin = 3584, umax = 3584, udiv = 3584>, <umin = 4096, umax = 4096, udiv = 4096>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5632, umax = 5632, udiv = 5632>, <umin = 6144, umax = 6144, udiv = 6144>, <umin = 6656, umax = 6656, udiv = 6656>, <umin = 7168, umax = 7168, udiv = 7168>, <umin = 7680, umax = 7680, udiv = 7680>, <umin = 8192, umax = 8192, udiv = 8192>, <umin = 8704, umax = 8704, udiv = 8704>]
          : index, index, index, index, index, index, index, index, index, index, index, index
        %37 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%36#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x256xi32>>
        %38 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%36#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x256xf32>>
        %39 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2560) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %40 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%36#4) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %41 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%36#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %42 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%36#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %43 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%36#5) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x256xf32>>
        %44 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<9216x1x256xi8>>
        %45 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>>
        %46 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%36#6) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x528x16xi8>>
        %47 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%36#7) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %48 = hal.interface.binding.subspan layout(<constants = 15, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%36#8) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xi8>>
        %49 = iree_tensor_ext.dispatch.workload.ordinal %36#9, 0 : index
        %50 = iree_tensor_ext.dispatch.workload.ordinal %36#10, 1 : index
        %51 = iree_tensor_ext.dispatch.tensor.load %37, offsets = [0, 0], sizes = [4, 256], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x256xi32>> -> tensor<4x256xi32>
        %52 = iree_tensor_ext.dispatch.tensor.load %38, offsets = [0, 0], sizes = [4, 256], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x256xf32>> -> tensor<4x256xf32>
        %53 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %54 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %55 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %56 = iree_tensor_ext.dispatch.tensor.load %42, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %57 = iree_tensor_ext.dispatch.tensor.load %43, offsets = [0, 0], sizes = [4, 256], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x256xf32>> -> tensor<4x256xf32>
        %58 = iree_tensor_ext.dispatch.tensor.load %45, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i64>> -> tensor<i64>
        %59 = util.assume.int %49<umin = 0, umax = 512> : index
        %60 = util.assume.int %50<umin = 0, umax = 512> : index
        %61 = tensor.empty() : tensor<4xf32>
        %62 = tensor.empty() : tensor<4x256xf32>
        %63 = linalg.fill ins(%cst_8 : f32) outs(%61 : tensor<4xf32>) -> tensor<4xf32>
        %64 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%51, %52, %53 : tensor<4x256xi32>, tensor<4x256xf32>, tensor<f32>) outs(%62 : tensor<4x256xf32>) {
        ^bb0(%in: i32, %in_13: f32, %in_14: f32, %out: f32):
          %100 = arith.sitofp %in : i32 to f32
          %101 = arith.mulf %100, %in_13 : f32
          %102 = arith.mulf %in_14, %cst_7 : f32
          %103 = arith.mulf %101, %102 : f32
          linalg.yield %103 : f32
        } -> tensor<4x256xf32>
        %65 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%64 : tensor<4x256xf32>) outs(%63 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %100 = arith.mulf %in, %in : f32
          %101 = arith.addf %100, %out : f32
          linalg.yield %101 : f32
        } -> tensor<4xf32>
        %66 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%64, %65, %54 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%62 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_13: f32, %in_14: f32, %out: f32):
          %100 = arith.mulf %in_13, %cst_9 : f32
          %101 = arith.addf %100, %cst_10 : f32
          %102 = math.rsqrt %101 : f32
          %103 = arith.mulf %in, %102 : f32
          %104 = arith.mulf %103, %in_14 : f32
          linalg.yield %104 : f32
        } -> tensor<4x256xf32>
        %expanded = tensor.expand_shape %66 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %67 = tensor.empty() : tensor<4x256xi32>
        %68 = linalg.fill ins(%cst_3 : f32) outs(%61 : tensor<4xf32>) -> tensor<4xf32>
        %69 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%66, %55, %56, %57 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>, tensor<4x256xf32>) outs(%62 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_13: f32, %in_14: f32, %in_15: f32, %out: f32):
          %100 = linalg.index 0 : index
          %101 = arith.remsi %100, %c4 : index
          %102 = linalg.index 1 : index
          %103 = arith.remsi %102, %c2 : index
          %104 = arith.divsi %102, %c2 : index
          %105 = arith.subi %c1, %103 : index
          %extracted = tensor.extract %expanded[%c0, %101, %c0, %104, %105, %c0] : tensor<1x4x1x128x2x1xf32>
          %106 = arith.negf %extracted : f32
          %107 = arith.cmpi eq, %105, %c1 : index
          %108 = arith.select %107, %106, %extracted : f32
          %109 = arith.mulf %108, %in_14 : f32
          %110 = arith.mulf %in, %in_13 : f32
          %111 = arith.addf %110, %109 : f32
          %112 = arith.mulf %111, %in_15 : f32
          linalg.yield %112 : f32
        } -> tensor<4x256xf32>
        %70 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%69 : tensor<4x256xf32>) outs(%68 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %100 = math.absf %in : f32
          %101 = arith.maximumf %100, %out : f32
          linalg.yield %101 : f32
        } -> tensor<4xf32>
        %71 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%70 : tensor<4xf32>) outs(%61 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %100 = arith.mulf %in, %cst_7 : f32
          linalg.yield %100 : f32
        } -> tensor<4xf32>
        %72 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%69, %71 : tensor<4x256xf32>, tensor<4xf32>) outs(%67 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_13: f32, %out: i32):
          %100 = arith.divf %cst_0, %in_13 : f32
          %101 = arith.mulf %in, %100 : f32
          %102 = arith.cmpf une, %101, %101 : f32
          %103 = arith.select %102, %cst_8, %101 : f32
          %104 = arith.cmpf oeq, %103, %cst_1 : f32
          %105 = arith.select %104, %cst_2, %103 : f32
          %106 = arith.cmpf oeq, %105, %cst_3 : f32
          %107 = arith.select %106, %cst_4, %105 : f32
          %108 = math.roundeven %107 : f32
          %109 = arith.cmpf ult, %108, %cst_5 : f32
          %110 = arith.select %109, %cst_5, %108 : f32
          %111 = arith.cmpf ugt, %110, %cst_6 : f32
          %112 = arith.select %111, %cst_6, %110 : f32
          %113 = arith.fptosi %112 : f32 to i8
          %114 = arith.extsi %113 : i8 to i32
          linalg.yield %114 : i32
        } -> tensor<4x256xi32>
        %expanded_11 = tensor.expand_shape %72 [[0, 1], [2]] output_shape [1, 4, 256] : tensor<4x256xi32> into tensor<1x4x256xi32>
        %expanded_12 = tensor.expand_shape %71 [[0, 1]] output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
        %73 = tensor.empty(%59) : tensor<1x4x?xf32>
        %74 = tensor.empty(%59) : tensor<1x4x?xi64>
        %75 = tensor.empty(%59) : tensor<1x256x?xi32>
        %76 = iree_tensor_ext.dispatch.tensor.load %44, offsets = [%36#11, 0, 0], sizes = [%59, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<9216x1x256xi8>> -> tensor<?x1x256xi8>
        %77 = linalg.fill ins(%c0_i64 : i64) outs(%74 : tensor<1x4x?xi64>) -> tensor<1x4x?xi64>
        %78 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%76 : tensor<?x1x256xi8>) outs(%75 : tensor<1x256x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %100 = arith.extsi %in : i8 to i32
          linalg.yield %100 : i32
        } -> tensor<1x256x?xi32>
        %79 = linalg.batch_matmul ins(%expanded_11, %78 : tensor<1x4x256xi32>, tensor<1x256x?xi32>) outs(%77 : tensor<1x4x?xi64>) -> tensor<1x4x?xi64>
        %80 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%79, %expanded_12 : tensor<1x4x?xi64>, tensor<1x4xf32>) outs(%73 : tensor<1x4x?xf32>) {
        ^bb0(%in: i64, %in_13: f32, %out: f32):
          %100 = arith.trunci %in : i64 to i32
          %101 = arith.sitofp %100 : i32 to f32
          %102 = arith.mulf %101, %in_13 : f32
          %103 = arith.mulf %102, %cst : f32
          linalg.yield %103 : f32
        } -> tensor<1x4x?xf32>
        %extracted_slice = tensor.extract_slice %80[0, 0, 0] [1, 4, %59] [1, 1, 1] : tensor<1x4x?xf32> to tensor<4x?xf32>
        %81 = tensor.empty(%59) : tensor<4x?xi8>
        %82 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%58, %extracted_slice : tensor<i64>, tensor<4x?xf32>) outs(%68 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_13: f32, %out: f32):
          %100 = linalg.index 1 : index
          %101 = arith.index_cast %100 : index to i64
          %102 = arith.cmpi sle, %101, %in : i64
          %103 = arith.select %102, %in_13, %cst_3 : f32
          %104 = arith.maximumf %103, %out : f32
          linalg.yield %104 : f32
        } -> tensor<4xf32>
        %83 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%58, %extracted_slice, %82 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%81 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_13: f32, %in_14: f32, %out: i8):
          %100 = linalg.index 1 : index
          %101 = arith.subf %in_13, %in_14 : f32
          %102 = math.exp %101 : f32
          %103 = arith.index_cast %100 : index to i64
          %104 = arith.cmpi sle, %103, %in : i64
          %105 = arith.select %104, %102, %cst_8 : f32
          %106 = arith.mulf %105, %cst_6 : f32
          %107 = arith.cmpf une, %106, %106 : f32
          %108 = arith.select %107, %cst_8, %106 : f32
          %109 = arith.cmpf oeq, %108, %cst_1 : f32
          %110 = arith.select %109, %cst_2, %108 : f32
          %111 = arith.cmpf oeq, %110, %cst_3 : f32
          %112 = arith.select %111, %cst_4, %110 : f32
          %113 = math.roundeven %112 : f32
          %114 = arith.cmpf ult, %113, %cst_5 : f32
          %115 = arith.select %114, %cst_5, %113 : f32
          %116 = arith.cmpf ugt, %115, %cst_6 : f32
          %117 = arith.select %116, %cst_6, %115 : f32
          %118 = arith.fptosi %117 : f32 to i8
          linalg.yield %118 : i8
        } -> tensor<4x?xi8>
        %84 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%83 : tensor<4x?xi8>) outs(%63 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %100 = arith.sitofp %in : i8 to f32
          %101 = arith.addf %100, %out : f32
          linalg.yield %101 : f32
        } -> tensor<4xf32>
        %85 = tensor.empty() : tensor<4x16x16xf32>
        %86 = tensor.empty() : tensor<4x16x16xi32>
        %87 = tensor.empty(%60) : tensor<16x?x16xi32>
        %88 = iree_tensor_ext.dispatch.tensor.load %46, offsets = [0, 0, 0], sizes = [16, %60, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x528x16xi8>> -> tensor<16x?x16xi8>
        %89 = tensor.empty(%59) : tensor<4x?xi32>
        %90 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%88 : tensor<16x?x16xi8>) outs(%87 : tensor<16x?x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %100 = arith.extsi %in : i8 to i32
          linalg.yield %100 : i32
        } -> tensor<16x?x16xi32>
        %91 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%83 : tensor<4x?xi8>) outs(%89 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %100 = arith.extsi %in : i8 to i32
          linalg.yield %100 : i32
        } -> tensor<4x?xi32>
        %92 = linalg.fill ins(%c0_i32 : i32) outs(%86 : tensor<4x16x16xi32>) -> tensor<4x16x16xi32>
        %93 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%91, %90 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%92 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_13: i32, %out: i32):
          %100 = arith.muli %in, %in_13 : i32
          %101 = arith.addi %100, %out : i32
          linalg.yield %101 : i32
        } -> tensor<4x16x16xi32>
        %94 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%93, %84 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%85 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_13: f32, %out: f32):
          %100 = arith.divf %cst_0, %in_13 : f32
          %101 = arith.mulf %100, %cst_6 : f32
          %102 = arith.sitofp %in : i32 to f32
          %103 = arith.mulf %102, %101 : f32
          %104 = arith.mulf %103, %34 : f32
          linalg.yield %104 : f32
        } -> tensor<4x16x16xf32>
        %collapsed = tensor.collapse_shape %94 [[0, 1, 2]] : tensor<4x16x16xf32> into tensor<1024xf32>
        %95 = tensor.empty() : tensor<f32>
        %96 = linalg.fill ins(%cst_3 : f32) outs(%95 : tensor<f32>) -> tensor<f32>
        %97 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%collapsed : tensor<1024xf32>) outs(%96 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %100 = math.absf %in : f32
          %101 = arith.maximumf %100, %out : f32
          linalg.yield %101 : f32
        } -> tensor<f32>
        %98 = tensor.empty() : tensor<1024xi8>
        %99 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%collapsed, %97 : tensor<1024xf32>, tensor<f32>) outs(%98 : tensor<1024xi8>) {
        ^bb0(%in: f32, %in_13: f32, %out: i8):
          %100 = arith.mulf %in_13, %cst_7 : f32
          %101 = arith.divf %cst_0, %100 : f32
          %102 = arith.mulf %in, %101 : f32
          %103 = arith.cmpf une, %102, %102 : f32
          %104 = arith.select %103, %cst_8, %102 : f32
          %105 = arith.cmpf oeq, %104, %cst_1 : f32
          %106 = arith.select %105, %cst_2, %104 : f32
          %107 = arith.cmpf oeq, %106, %cst_3 : f32
          %108 = arith.select %107, %cst_4, %106 : f32
          %109 = math.roundeven %108 : f32
          %110 = arith.cmpf ult, %109, %cst_5 : f32
          %111 = arith.select %110, %cst_5, %109 : f32
          %112 = arith.cmpf ugt, %111, %cst_6 : f32
          %113 = arith.select %112, %cst_6, %111 : f32
          %114 = arith.fptosi %113 : f32 to i8
          linalg.yield %114 : i8
        } -> tensor<1024xi8>
        iree_tensor_ext.dispatch.tensor.store %97, %47, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        iree_tensor_ext.dispatch.tensor.store %99, %48, offsets = [0], sizes = [1024], strides = [1] : tensor<1024xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xi8>>
        return
      }
    }
  }
}
