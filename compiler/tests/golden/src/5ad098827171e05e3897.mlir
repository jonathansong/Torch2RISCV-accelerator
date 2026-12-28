hal.executable public @prefill$async_dispatch_105 {
  hal.executable.variant public @sa_desc_v1 target(<"sa", "sa-desc-v1", {acc_bytes = 262144 : i64, bases = 16 : i64, d = 16 : i64, dyn_fields = 2 : i64, gemv_ports = 4 : i64, max_dynamic = 512 : i64, params = 8 : i64, spad_bytes = 131072 : i64}>) {
    hal.executable.export public @prefill$async_dispatch_105_matmul_like_4x16x16xD_i32 ordinal(0) layout(#hal.pipeline.layout<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device, %arg1: index, %arg2: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @prefill$async_dispatch_105_matmul_like_4x16x16xD_i32() {
        %c32_i64 = arith.constant 32 : i64
        %cst = arith.constant 6.250000e-02 : f32
        %c0_i64 = arith.constant 0 : i64
        %cst_0 = arith.constant 0.00787401571 : f32
        %cst_1 = arith.constant 1.000000e+00 : f32
        %c4 = arith.constant 4 : index
        %cst_2 = arith.constant 0x7F800000 : f32
        %cst_3 = arith.constant 3.40282347E+38 : f32
        %cst_4 = arith.constant 0xFF800000 : f32
        %cst_5 = arith.constant -3.40282347E+38 : f32
        %cst_6 = arith.constant -1.270000e+02 : f32
        %cst_7 = arith.constant 1.270000e+02 : f32
        %c2 = arith.constant 2 : index
        %c128 = arith.constant 128 : index
        %c1 = arith.constant 1 : index
        %cst_8 = arith.constant 0.000000e+00 : f32
        %cst_9 = arith.constant 3.906250e-03 : f32
        %cst_10 = arith.constant 9.99999997E-7 : f32
        %c0 = arith.constant 0 : index
        %c0_i32 = arith.constant 0 : i32
        %0 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
        %6 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
        %7 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
        %8 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(8) : i32
        %9 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(9) : i32
        %10 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(10) : i32
        %11 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(11) : i32
        %12 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(12) : i32
        %13 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(13) : i32
        %14 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(14) : i32
        %15 = hal.interface.constant.load layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(15) : i32
        %16 = arith.index_castui %0 : i32 to index
        %17 = arith.index_castui %1 : i32 to index
        %18 = arith.index_castui %2 : i32 to index
        %19 = arith.index_castui %3 : i32 to index
        %20 = arith.index_castui %4 : i32 to index
        %21 = arith.index_castui %5 : i32 to index
        %22 = arith.index_castui %6 : i32 to index
        %23 = arith.index_castui %7 : i32 to index
        %24 = arith.index_castui %8 : i32 to index
        %25 = arith.index_castui %9 : i32 to index
        %26 = arith.extui %10 : i32 to i64
        %27 = arith.extui %11 : i32 to i64
        %28 = arith.shli %27, %c32_i64 : i64
        %29 = arith.ori %26, %28 : i64
        %30 = arith.index_castui %29 : i64 to index
        %31 = arith.extui %12 : i32 to i64
        %32 = arith.extui %13 : i32 to i64
        %33 = arith.shli %32, %c32_i64 : i64
        %34 = arith.ori %31, %33 : i64
        %35 = arith.index_castui %34 : i64 to index
        %36 = arith.bitcast %14 : i32 to f32
        %37 = arith.index_castui %15 : i32 to index
        %38:13 = util.assume.int 
            %16[<umin = 81920, umax = 81920, udiv = 81920>, <umin = 40000, umax = 40000, udiv = 40000>, <umin = 174080, umax = 174080, udiv = 174080>, <umin = 40000, umax = 40000, udiv = 40000>, <umin = 174080, umax = 174080, udiv = 174080>, <umin = 40000, umax = 40000, udiv = 40000>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 81920, umax = 81920, udiv = 81920>, <umin = 40000, umax = 40000, udiv = 40000>, <umin = 174080, umax = 174080, udiv = 174080>, <umin = 40000, umax = 40000, udiv = 40000>, <umin = 174080, umax = 174080, udiv = 174080>, <umin = 40000, umax = 40000, udiv = 40000>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 81920, umax = 81920, udiv = 81920>, <umin = 40000, umax = 40000, udiv = 40000>, <umin = 174080, umax = 174080, udiv = 174080>, <umin = 40000, umax = 40000, udiv = 40000>, <umin = 174080, umax = 174080, udiv = 174080>, <umin = 40000, umax = 40000, udiv = 40000>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>, <umin = 215040, umax = 215040, udiv = 215040>], 
            %17[<umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 190464, umax = 190464, udiv = 190464>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 190464, umax = 190464, udiv = 190464>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 190464, umax = 190464, udiv = 190464>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 190464, umax = 190464, udiv = 190464>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 190464, umax = 190464, udiv = 190464>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 190464, umax = 190464, udiv = 190464>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 190464, umax = 190464, udiv = 190464>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 190464, umax = 190464, udiv = 190464>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 147456, umax = 147456, udiv = 147456>, <umin = 190464, umax = 190464, udiv = 190464>], 
            %18[<umin = 1768960, umax = 1768960, udiv = 1768960>, <umin = 1751552, umax = 1751552, udiv = 1751552>, <umin = 1734144, umax = 1734144, udiv = 1734144>, <umin = 1716736, umax = 1716736, udiv = 1716736>, <umin = 1699328, umax = 1699328, udiv = 1699328>, <umin = 1681920, umax = 1681920, udiv = 1681920>, <umin = 1664512, umax = 1664512, udiv = 1664512>, <umin = 1647104, umax = 1647104, udiv = 1647104>, <umin = 1629696, umax = 1629696, udiv = 1629696>, <umin = 1612288, umax = 1612288, udiv = 1612288>, <umin = 1594880, umax = 1594880, udiv = 1594880>, <umin = 1577472, umax = 1577472, udiv = 1577472>, <umin = 1560064, umax = 1560064, udiv = 1560064>, <umin = 1542656, umax = 1542656, udiv = 1542656>, <umin = 1525248, umax = 1525248, udiv = 1525248>, <umin = 1507840, umax = 1507840, udiv = 1507840>, <umin = 1490432, umax = 1490432, udiv = 1490432>, <umin = 1473024, umax = 1473024, udiv = 1473024>, <umin = 1768960, umax = 1768960, udiv = 1768960>, <umin = 1751552, umax = 1751552, udiv = 1751552>, <umin = 1734144, umax = 1734144, udiv = 1734144>, <umin = 1716736, umax = 1716736, udiv = 1716736>, <umin = 1699328, umax = 1699328, udiv = 1699328>, <umin = 1681920, umax = 1681920, udiv = 1681920>, <umin = 1664512, umax = 1664512, udiv = 1664512>, <umin = 1647104, umax = 1647104, udiv = 1647104>, <umin = 1629696, umax = 1629696, udiv = 1629696>, <umin = 1612288, umax = 1612288, udiv = 1612288>, <umin = 1594880, umax = 1594880, udiv = 1594880>, <umin = 1577472, umax = 1577472, udiv = 1577472>, <umin = 1560064, umax = 1560064, udiv = 1560064>, <umin = 1542656, umax = 1542656, udiv = 1542656>, <umin = 1525248, umax = 1525248, udiv = 1525248>, <umin = 1507840, umax = 1507840, udiv = 1507840>, <umin = 1490432, umax = 1490432, udiv = 1490432>, <umin = 1473024, umax = 1473024, udiv = 1473024>, <umin = 1768960, umax = 1768960, udiv = 1768960>, <umin = 1751552, umax = 1751552, udiv = 1751552>, <umin = 1734144, umax = 1734144, udiv = 1734144>, <umin = 1716736, umax = 1716736, udiv = 1716736>, <umin = 1699328, umax = 1699328, udiv = 1699328>, <umin = 1681920, umax = 1681920, udiv = 1681920>, <umin = 1664512, umax = 1664512, udiv = 1664512>, <umin = 1647104, umax = 1647104, udiv = 1647104>, <umin = 1629696, umax = 1629696, udiv = 1629696>, <umin = 1612288, umax = 1612288, udiv = 1612288>, <umin = 1594880, umax = 1594880, udiv = 1594880>, <umin = 1577472, umax = 1577472, udiv = 1577472>, <umin = 1560064, umax = 1560064, udiv = 1560064>, <umin = 1542656, umax = 1542656, udiv = 1542656>, <umin = 1525248, umax = 1525248, udiv = 1525248>, <umin = 1507840, umax = 1507840, udiv = 1507840>, <umin = 1490432, umax = 1490432, udiv = 1490432>, <umin = 1473024, umax = 1473024, udiv = 1473024>], 
            %19[<umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 145408, umax = 145408, udiv = 145408>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 145408, umax = 145408, udiv = 145408>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 145408, umax = 145408, udiv = 145408>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 145408, umax = 145408, udiv = 145408>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 145408, umax = 145408, udiv = 145408>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 145408, umax = 145408, udiv = 145408>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 145408, umax = 145408, udiv = 145408>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 145408, umax = 145408, udiv = 145408>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 201728, umax = 201728, udiv = 201728>, <umin = 145408, umax = 145408, udiv = 145408>], 
            %20[<umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 2818560, umax = 2818560, udiv = 2818560>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 2818560, umax = 2818560, udiv = 2818560>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 2818560, umax = 2818560, udiv = 2818560>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 2818560, umax = 2818560, udiv = 2818560>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 2818560, umax = 2818560, udiv = 2818560>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 2818560, umax = 2818560, udiv = 2818560>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 2818560, umax = 2818560, udiv = 2818560>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 2818560, umax = 2818560, udiv = 2818560>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 1769984, umax = 1769984, udiv = 1769984>, <umin = 2818560, umax = 2818560, udiv = 2818560>], 
            %21[<umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 3342848, umax = 3342848, udiv = 3342848>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 3342848, umax = 3342848, udiv = 3342848>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 3342848, umax = 3342848, udiv = 3342848>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 3342848, umax = 3342848, udiv = 3342848>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 3342848, umax = 3342848, udiv = 3342848>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 3342848, umax = 3342848, udiv = 3342848>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 3342848, umax = 3342848, udiv = 3342848>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 3342848, umax = 3342848, udiv = 3342848>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 2294272, umax = 2294272, udiv = 2294272>, <umin = 3342848, umax = 3342848, udiv = 3342848>], 
            %22[<umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 4981248, umax = 4981248, udiv = 4981248>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 4981248, umax = 4981248, udiv = 4981248>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 4981248, umax = 4981248, udiv = 4981248>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 4981248, umax = 4981248, udiv = 4981248>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 4981248, umax = 4981248, udiv = 4981248>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 4981248, umax = 4981248, udiv = 4981248>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 4981248, umax = 4981248, udiv = 4981248>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 4981248, umax = 4981248, udiv = 4981248>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 5006848, umax = 5006848, udiv = 5006848>, <umin = 4981248, umax = 4981248, udiv = 4981248>], 
            %23[<umin = 5002752, umax = 5002752, udiv = 5002752>, <umin = 4997632, umax = 4997632, udiv = 4997632>, <umin = 4992512, umax = 4992512, udiv = 4992512>, <umin = 4987392, umax = 4987392, udiv = 4987392>, <umin = 4982272, umax = 4982272, udiv = 4982272>, <umin = 4977152, umax = 4977152, udiv = 4977152>, <umin = 4972032, umax = 4972032, udiv = 4972032>, <umin = 4966912, umax = 4966912, udiv = 4966912>, <umin = 4961792, umax = 4961792, udiv = 4961792>, <umin = 4956672, umax = 4956672, udiv = 4956672>, <umin = 4951552, umax = 4951552, udiv = 4951552>, <umin = 4946432, umax = 4946432, udiv = 4946432>, <umin = 4941312, umax = 4941312, udiv = 4941312>, <umin = 4936192, umax = 4936192, udiv = 4936192>, <umin = 4931072, umax = 4931072, udiv = 4931072>, <umin = 4925952, umax = 4925952, udiv = 4925952>, <umin = 4920832, umax = 4920832, udiv = 4920832>, <umin = 4915712, umax = 4915712, udiv = 4915712>, <umin = 5002752, umax = 5002752, udiv = 5002752>, <umin = 4997632, umax = 4997632, udiv = 4997632>, <umin = 4992512, umax = 4992512, udiv = 4992512>, <umin = 4987392, umax = 4987392, udiv = 4987392>, <umin = 4982272, umax = 4982272, udiv = 4982272>, <umin = 4977152, umax = 4977152, udiv = 4977152>, <umin = 4972032, umax = 4972032, udiv = 4972032>, <umin = 4966912, umax = 4966912, udiv = 4966912>, <umin = 4961792, umax = 4961792, udiv = 4961792>, <umin = 4956672, umax = 4956672, udiv = 4956672>, <umin = 4951552, umax = 4951552, udiv = 4951552>, <umin = 4946432, umax = 4946432, udiv = 4946432>, <umin = 4941312, umax = 4941312, udiv = 4941312>, <umin = 4936192, umax = 4936192, udiv = 4936192>, <umin = 4931072, umax = 4931072, udiv = 4931072>, <umin = 4925952, umax = 4925952, udiv = 4925952>, <umin = 4920832, umax = 4920832, udiv = 4920832>, <umin = 4915712, umax = 4915712, udiv = 4915712>, <umin = 5002752, umax = 5002752, udiv = 5002752>, <umin = 4997632, umax = 4997632, udiv = 4997632>, <umin = 4992512, umax = 4992512, udiv = 4992512>, <umin = 4987392, umax = 4987392, udiv = 4987392>, <umin = 4982272, umax = 4982272, udiv = 4982272>, <umin = 4977152, umax = 4977152, udiv = 4977152>, <umin = 4972032, umax = 4972032, udiv = 4972032>, <umin = 4966912, umax = 4966912, udiv = 4966912>, <umin = 4961792, umax = 4961792, udiv = 4961792>, <umin = 4956672, umax = 4956672, udiv = 4956672>, <umin = 4951552, umax = 4951552, udiv = 4951552>, <umin = 4946432, umax = 4946432, udiv = 4946432>, <umin = 4941312, umax = 4941312, udiv = 4941312>, <umin = 4936192, umax = 4936192, udiv = 4936192>, <umin = 4931072, umax = 4931072, udiv = 4931072>, <umin = 4925952, umax = 4925952, udiv = 4925952>, <umin = 4920832, umax = 4920832, udiv = 4920832>, <umin = 4915712, umax = 4915712, udiv = 4915712>], 
            %24[<umin = 2359296, umax = 2359296, udiv = 2359296>, <umin = 2494464, umax = 2494464, udiv = 2494464>, <umin = 2629632, umax = 2629632, udiv = 2629632>, <umin = 2764800, umax = 2764800, udiv = 2764800>, <umin = 2899968, umax = 2899968, udiv = 2899968>, <umin = 3035136, umax = 3035136, udiv = 3035136>, <umin = 3170304, umax = 3170304, udiv = 3170304>, <umin = 3305472, umax = 3305472, udiv = 3305472>, <umin = 3440640, umax = 3440640, udiv = 3440640>, <umin = 3575808, umax = 3575808, udiv = 3575808>, <umin = 3710976, umax = 3710976, udiv = 3710976>, <umin = 3846144, umax = 3846144, udiv = 3846144>, <umin = 3981312, umax = 3981312, udiv = 3981312>, <umin = 4116480, umax = 4116480, udiv = 4116480>, <umin = 4251648, umax = 4251648, udiv = 4251648>, <umin = 4386816, umax = 4386816, udiv = 4386816>, <umin = 4521984, umax = 4521984, udiv = 4521984>, <umin = 4657152, umax = 4657152, udiv = 4657152>, <umin = 2359296, umax = 2359296, udiv = 2359296>, <umin = 2494464, umax = 2494464, udiv = 2494464>, <umin = 2629632, umax = 2629632, udiv = 2629632>, <umin = 2764800, umax = 2764800, udiv = 2764800>, <umin = 2899968, umax = 2899968, udiv = 2899968>, <umin = 3035136, umax = 3035136, udiv = 3035136>, <umin = 3170304, umax = 3170304, udiv = 3170304>, <umin = 3305472, umax = 3305472, udiv = 3305472>, <umin = 3440640, umax = 3440640, udiv = 3440640>, <umin = 3575808, umax = 3575808, udiv = 3575808>, <umin = 3710976, umax = 3710976, udiv = 3710976>, <umin = 3846144, umax = 3846144, udiv = 3846144>, <umin = 3981312, umax = 3981312, udiv = 3981312>, <umin = 4116480, umax = 4116480, udiv = 4116480>, <umin = 4251648, umax = 4251648, udiv = 4251648>, <umin = 4386816, umax = 4386816, udiv = 4386816>, <umin = 4521984, umax = 4521984, udiv = 4521984>, <umin = 4657152, umax = 4657152, udiv = 4657152>, <umin = 2359296, umax = 2359296, udiv = 2359296>, <umin = 2494464, umax = 2494464, udiv = 2494464>, <umin = 2629632, umax = 2629632, udiv = 2629632>, <umin = 2764800, umax = 2764800, udiv = 2764800>, <umin = 2899968, umax = 2899968, udiv = 2899968>, <umin = 3035136, umax = 3035136, udiv = 3035136>, <umin = 3170304, umax = 3170304, udiv = 3170304>, <umin = 3305472, umax = 3305472, udiv = 3305472>, <umin = 3440640, umax = 3440640, udiv = 3440640>, <umin = 3575808, umax = 3575808, udiv = 3575808>, <umin = 3710976, umax = 3710976, udiv = 3710976>, <umin = 3846144, umax = 3846144, udiv = 3846144>, <umin = 3981312, umax = 3981312, udiv = 3981312>, <umin = 4116480, umax = 4116480, udiv = 4116480>, <umin = 4251648, umax = 4251648, udiv = 4251648>, <umin = 4386816, umax = 4386816, udiv = 4386816>, <umin = 4521984, umax = 4521984, udiv = 4521984>, <umin = 4657152, umax = 4657152, udiv = 4657152>], 
            %25[<umin = 174080, umax = 174080, udiv = 174080>, <umin = 256000, umax = 256000, udiv = 256000>, <umin = 239616, umax = 239616, udiv = 239616>, <umin = 256000, umax = 256000, udiv = 256000>, <umin = 239616, umax = 239616, udiv = 239616>, <umin = 256000, umax = 256000, udiv = 256000>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 67584, umax = 67584, udiv = 67584>, <umin = 174080, umax = 174080, udiv = 174080>, <umin = 256000, umax = 256000, udiv = 256000>, <umin = 239616, umax = 239616, udiv = 239616>, <umin = 256000, umax = 256000, udiv = 256000>, <umin = 239616, umax = 239616, udiv = 239616>, <umin = 256000, umax = 256000, udiv = 256000>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 67584, umax = 67584, udiv = 67584>, <umin = 174080, umax = 174080, udiv = 174080>, <umin = 256000, umax = 256000, udiv = 256000>, <umin = 239616, umax = 239616, udiv = 239616>, <umin = 256000, umax = 256000, udiv = 256000>, <umin = 239616, umax = 239616, udiv = 239616>, <umin = 256000, umax = 256000, udiv = 256000>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 280576, umax = 280576, udiv = 280576>, <umin = 67584, umax = 67584, udiv = 67584>], 
            %30<umin = 0, umax = 9007199254740991>, 
            %35<umin = 0, umax = 9007199254740991>, 
            %37[<umin = 0, umax = 0>, <umin = 512, umax = 512, udiv = 512>, <umin = 1024, umax = 1024, udiv = 1024>, <umin = 1536, umax = 1536, udiv = 1536>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 2560, umax = 2560, udiv = 2560>, <umin = 3072, umax = 3072, udiv = 3072>, <umin = 3584, umax = 3584, udiv = 3584>, <umin = 4096, umax = 4096, udiv = 4096>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5632, umax = 5632, udiv = 5632>, <umin = 6144, umax = 6144, udiv = 6144>, <umin = 6656, umax = 6656, udiv = 6656>, <umin = 7168, umax = 7168, udiv = 7168>, <umin = 7680, umax = 7680, udiv = 7680>, <umin = 8192, umax = 8192, udiv = 8192>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 0, umax = 0>, <umin = 512, umax = 512, udiv = 512>, <umin = 1024, umax = 1024, udiv = 1024>, <umin = 1536, umax = 1536, udiv = 1536>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 2560, umax = 2560, udiv = 2560>, <umin = 3072, umax = 3072, udiv = 3072>, <umin = 3584, umax = 3584, udiv = 3584>, <umin = 4096, umax = 4096, udiv = 4096>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5632, umax = 5632, udiv = 5632>, <umin = 6144, umax = 6144, udiv = 6144>, <umin = 6656, umax = 6656, udiv = 6656>, <umin = 7168, umax = 7168, udiv = 7168>, <umin = 7680, umax = 7680, udiv = 7680>, <umin = 8192, umax = 8192, udiv = 8192>, <umin = 8704, umax = 8704, udiv = 8704>, <umin = 0, umax = 0>, <umin = 512, umax = 512, udiv = 512>, <umin = 1024, umax = 1024, udiv = 1024>, <umin = 1536, umax = 1536, udiv = 1536>, <umin = 2048, umax = 2048, udiv = 2048>, <umin = 2560, umax = 2560, udiv = 2560>, <umin = 3072, umax = 3072, udiv = 3072>, <umin = 3584, umax = 3584, udiv = 3584>, <umin = 4096, umax = 4096, udiv = 4096>, <umin = 4608, umax = 4608, udiv = 4608>, <umin = 5120, umax = 5120, udiv = 5120>, <umin = 5632, umax = 5632, udiv = 5632>, <umin = 6144, umax = 6144, udiv = 6144>, <umin = 6656, umax = 6656, udiv = 6656>, <umin = 7168, umax = 7168, udiv = 7168>, <umin = 7680, umax = 7680, udiv = 7680>, <umin = 8192, umax = 8192, udiv = 8192>, <umin = 8704, umax = 8704, udiv = 8704>]
          : index, index, index, index, index, index, index, index, index, index, index, index, index
        %39 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%38#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>>
        %40 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%38#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %41 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%38#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>>
        %42 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%38#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %43 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>>
        %44 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%38#4) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x256xf32>>
        %45 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%38#5) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x256xf32>>
        %46 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%38#6) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>>
        %47 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%38#7) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x256xf32>>
        %48 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<9216x1x256xi8>>
        %49 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%38#8) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x528x16xi8>>
        %50 = hal.interface.binding.subspan layout(<constants = 16, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%38#9) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x16x16xf32>>
        %51 = iree_tensor_ext.dispatch.workload.ordinal %38#10, 0 : index
        %52 = iree_tensor_ext.dispatch.workload.ordinal %38#11, 1 : index
        %53 = iree_tensor_ext.dispatch.tensor.load %40, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %54 = iree_tensor_ext.dispatch.tensor.load %42, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %55 = iree_tensor_ext.dispatch.tensor.load %44, offsets = [0, 0], sizes = [512, 256], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x256xf32>> -> tensor<512x256xf32>
        %56 = iree_tensor_ext.dispatch.tensor.load %45, offsets = [0, 0], sizes = [512, 256], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x256xf32>> -> tensor<512x256xf32>
        %57 = iree_tensor_ext.dispatch.tensor.load %46, offsets = [0], sizes = [256], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256xf32>> -> tensor<256xf32>
        %58 = iree_tensor_ext.dispatch.tensor.load %47, offsets = [0, 0], sizes = [4, 256], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x256xf32>> -> tensor<4x256xf32>
        %59 = util.assume.int %51<umin = 0, umax = 512> : index
        %60 = util.assume.int %52<umin = 0, umax = 512> : index
        %61 = tensor.empty() : tensor<4x256xf32>
        %62 = tensor.empty() : tensor<4xf32>
        %63 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 0, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %64 = linalg.fill ins(%cst_8 : f32) outs(%62 : tensor<4xf32>) -> tensor<4xf32>
        %65 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%63 : tensor<4x256xf32>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %66 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%63, %65, %53 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<4x256xf32>
        %expanded = tensor.expand_shape %66 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %67 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 1, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %68 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%67 : tensor<4x256xf32>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %69 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%67, %68, %53 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<4x256xf32>
        %expanded_11 = tensor.expand_shape %69 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %70 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 2, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %71 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%70 : tensor<4x256xf32>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %72 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%70, %71, %53 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<4x256xf32>
        %expanded_12 = tensor.expand_shape %72 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %73 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 3, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %74 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%73 : tensor<4x256xf32>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %75 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%73, %74, %53 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<4x256xf32>
        %expanded_13 = tensor.expand_shape %75 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %76 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 4, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %77 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%76 : tensor<4x256xf32>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %78 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%76, %77, %53 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<4x256xf32>
        %expanded_14 = tensor.expand_shape %78 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %79 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 5, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %80 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%79 : tensor<4x256xf32>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %81 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%79, %80, %53 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<4x256xf32>
        %expanded_15 = tensor.expand_shape %81 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %82 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 6, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %83 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%82 : tensor<4x256xf32>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %84 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%82, %83, %53 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<4x256xf32>
        %expanded_16 = tensor.expand_shape %84 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %85 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 7, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %86 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%85 : tensor<4x256xf32>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %87 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%85, %86, %53 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<4x256xf32>
        %expanded_17 = tensor.expand_shape %87 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %88 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 8, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %89 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%88 : tensor<4x256xf32>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %90 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%88, %89, %53 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<4x256xf32>
        %expanded_18 = tensor.expand_shape %90 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %91 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 9, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %92 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%91 : tensor<4x256xf32>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %93 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%91, %92, %53 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<4x256xf32>
        %expanded_19 = tensor.expand_shape %93 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %94 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 10, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %95 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%94 : tensor<4x256xf32>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %96 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%94, %95, %53 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<4x256xf32>
        %expanded_20 = tensor.expand_shape %96 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %97 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 11, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %98 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%97 : tensor<4x256xf32>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %99 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%97, %98, %53 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<4x256xf32>
        %expanded_21 = tensor.expand_shape %99 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %100 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 12, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %101 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%100 : tensor<4x256xf32>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %102 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%100, %101, %53 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<4x256xf32>
        %expanded_22 = tensor.expand_shape %102 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %103 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 13, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %104 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%103 : tensor<4x256xf32>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %105 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%103, %104, %53 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<4x256xf32>
        %expanded_23 = tensor.expand_shape %105 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %106 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 14, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %107 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%106 : tensor<4x256xf32>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %108 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%106, %107, %53 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<4x256xf32>
        %expanded_24 = tensor.expand_shape %108 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %109 = iree_tensor_ext.dispatch.tensor.load %39, offsets = [0, 15, 0, 0], sizes = [1, 1, 4, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x4x256xf32>> -> tensor<4x256xf32>
        %110 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%109 : tensor<4x256xf32>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %111 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%109, %110, %53 : tensor<4x256xf32>, tensor<4xf32>, tensor<256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<4x256xf32>
        %expanded_25 = tensor.expand_shape %111 [[0, 1, 2], [3, 4, 5]] output_shape [1, 4, 1, 128, 2, 1] : tensor<4x256xf32> into tensor<1x4x1x128x2x1xf32>
        %112 = tensor.empty() : tensor<f32>
        %113 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [0, 0, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %114 = linalg.fill ins(%cst_8 : f32) outs(%112 : tensor<f32>) -> tensor<f32>
        %115 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%113 : tensor<256xf32>) outs(%114 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<f32>
        %116 = tensor.empty() : tensor<256xf32>
        %117 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%113, %115, %54 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%116 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<256xf32>
        %expanded_26 = tensor.expand_shape %117 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %118 = tensor.empty() : tensor<256xi8>
        %119 = iree_tensor_ext.dispatch.tensor.load %43, offsets = [0], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %120:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%117, %119, %57 : tensor<256xf32>, tensor<i64>, tensor<256xf32>) outs(%116, %116, %118 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_89: i64, %in_90: f32, %out: f32, %out_91: f32, %out_92: i8):
          %404 = linalg.index 0 : index
          %405 = arith.index_cast %in_89 : i64 to index
          %extracted = tensor.extract %55[%405, %404] : tensor<512x256xf32>
          %extracted_93 = tensor.extract %56[%405, %404] : tensor<512x256xf32>
          %406 = arith.remsi %404, %c2 : index
          %407 = arith.divsi %404, %c2 : index
          %408 = arith.remsi %407, %c128 : index
          %409 = arith.subi %c1, %406 : index
          %extracted_94 = tensor.extract %expanded_26[%c0, %c0, %c0, %408, %409, %c0] : tensor<1x1x1x128x2x1xf32>
          %410 = arith.negf %extracted_94 : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted_94 : f32
          %413 = arith.mulf %412, %extracted : f32
          %414 = arith.mulf %in, %extracted_93 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_90 : f32
          %417 = arith.cmpf une, %416, %416 : f32
          %418 = arith.select %417, %cst_8, %416 : f32
          %419 = arith.cmpf oeq, %418, %cst_2 : f32
          %420 = arith.select %419, %cst_3, %418 : f32
          %421 = arith.cmpf oeq, %420, %cst_4 : f32
          %422 = arith.select %421, %cst_5, %420 : f32
          %423 = math.roundeven %422 : f32
          %424 = arith.cmpf ult, %423, %cst_6 : f32
          %425 = arith.select %424, %cst_6, %423 : f32
          %426 = arith.cmpf ugt, %425, %cst_7 : f32
          %427 = arith.select %426, %cst_7, %425 : f32
          %428 = arith.fptosi %427 : f32 to i8
          linalg.yield %extracted, %extracted_93, %428 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %121 = tensor.empty() : tensor<4x256xi32>
        %122 = linalg.fill ins(%cst_4 : f32) outs(%62 : tensor<4xf32>) -> tensor<4xf32>
        %123 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%66, %120#1, %120#0, %58 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>, tensor<4x256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %in_91: f32, %out: f32):
          %404 = linalg.index 0 : index
          %405 = arith.remsi %404, %c4 : index
          %406 = linalg.index 1 : index
          %407 = arith.remsi %406, %c2 : index
          %408 = arith.divsi %406, %c2 : index
          %409 = arith.subi %c1, %407 : index
          %extracted = tensor.extract %expanded[%c0, %405, %c0, %408, %409, %c0] : tensor<1x4x1x128x2x1xf32>
          %410 = arith.negf %extracted : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted : f32
          %413 = arith.mulf %412, %in_90 : f32
          %414 = arith.mulf %in, %in_89 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_91 : f32
          linalg.yield %416 : f32
        } -> tensor<4x256xf32>
        %124 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%123 : tensor<4x256xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = math.absf %in : f32
          %405 = arith.maximumf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %125 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%124 : tensor<4xf32>) outs(%62 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %cst_0 : f32
          linalg.yield %404 : f32
        } -> tensor<4xf32>
        %126 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%123, %125 : tensor<4x256xf32>, tensor<4xf32>) outs(%121 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_89: f32, %out: i32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %in, %404 : f32
          %406 = arith.cmpf une, %405, %405 : f32
          %407 = arith.select %406, %cst_8, %405 : f32
          %408 = arith.cmpf oeq, %407, %cst_2 : f32
          %409 = arith.select %408, %cst_3, %407 : f32
          %410 = arith.cmpf oeq, %409, %cst_4 : f32
          %411 = arith.select %410, %cst_5, %409 : f32
          %412 = math.roundeven %411 : f32
          %413 = arith.cmpf ult, %412, %cst_6 : f32
          %414 = arith.select %413, %cst_6, %412 : f32
          %415 = arith.cmpf ugt, %414, %cst_7 : f32
          %416 = arith.select %415, %cst_7, %414 : f32
          %417 = arith.fptosi %416 : f32 to i8
          %418 = arith.extsi %417 : i8 to i32
          linalg.yield %418 : i32
        } -> tensor<4x256xi32>
        %127 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [0, 1, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %128 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%127 : tensor<256xf32>) outs(%114 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<f32>
        %129 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%127, %128, %54 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%116 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<256xf32>
        %expanded_27 = tensor.expand_shape %129 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %130 = iree_tensor_ext.dispatch.tensor.load %43, offsets = [1], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %131:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%129, %130, %57 : tensor<256xf32>, tensor<i64>, tensor<256xf32>) outs(%116, %116, %118 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_89: i64, %in_90: f32, %out: f32, %out_91: f32, %out_92: i8):
          %404 = linalg.index 0 : index
          %405 = arith.index_cast %in_89 : i64 to index
          %extracted = tensor.extract %55[%405, %404] : tensor<512x256xf32>
          %extracted_93 = tensor.extract %56[%405, %404] : tensor<512x256xf32>
          %406 = arith.remsi %404, %c2 : index
          %407 = arith.divsi %404, %c2 : index
          %408 = arith.remsi %407, %c128 : index
          %409 = arith.subi %c1, %406 : index
          %extracted_94 = tensor.extract %expanded_27[%c0, %c0, %c0, %408, %409, %c0] : tensor<1x1x1x128x2x1xf32>
          %410 = arith.negf %extracted_94 : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted_94 : f32
          %413 = arith.mulf %412, %extracted : f32
          %414 = arith.mulf %in, %extracted_93 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_90 : f32
          %417 = arith.cmpf une, %416, %416 : f32
          %418 = arith.select %417, %cst_8, %416 : f32
          %419 = arith.cmpf oeq, %418, %cst_2 : f32
          %420 = arith.select %419, %cst_3, %418 : f32
          %421 = arith.cmpf oeq, %420, %cst_4 : f32
          %422 = arith.select %421, %cst_5, %420 : f32
          %423 = math.roundeven %422 : f32
          %424 = arith.cmpf ult, %423, %cst_6 : f32
          %425 = arith.select %424, %cst_6, %423 : f32
          %426 = arith.cmpf ugt, %425, %cst_7 : f32
          %427 = arith.select %426, %cst_7, %425 : f32
          %428 = arith.fptosi %427 : f32 to i8
          linalg.yield %extracted, %extracted_93, %428 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %132 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%69, %131#1, %131#0, %58 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>, tensor<4x256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %in_91: f32, %out: f32):
          %404 = linalg.index 0 : index
          %405 = arith.remsi %404, %c4 : index
          %406 = linalg.index 1 : index
          %407 = arith.remsi %406, %c2 : index
          %408 = arith.divsi %406, %c2 : index
          %409 = arith.subi %c1, %407 : index
          %extracted = tensor.extract %expanded_11[%c0, %405, %c0, %408, %409, %c0] : tensor<1x4x1x128x2x1xf32>
          %410 = arith.negf %extracted : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted : f32
          %413 = arith.mulf %412, %in_90 : f32
          %414 = arith.mulf %in, %in_89 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_91 : f32
          linalg.yield %416 : f32
        } -> tensor<4x256xf32>
        %133 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%132 : tensor<4x256xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = math.absf %in : f32
          %405 = arith.maximumf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %134 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%133 : tensor<4xf32>) outs(%62 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %cst_0 : f32
          linalg.yield %404 : f32
        } -> tensor<4xf32>
        %135 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%132, %134 : tensor<4x256xf32>, tensor<4xf32>) outs(%121 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_89: f32, %out: i32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %in, %404 : f32
          %406 = arith.cmpf une, %405, %405 : f32
          %407 = arith.select %406, %cst_8, %405 : f32
          %408 = arith.cmpf oeq, %407, %cst_2 : f32
          %409 = arith.select %408, %cst_3, %407 : f32
          %410 = arith.cmpf oeq, %409, %cst_4 : f32
          %411 = arith.select %410, %cst_5, %409 : f32
          %412 = math.roundeven %411 : f32
          %413 = arith.cmpf ult, %412, %cst_6 : f32
          %414 = arith.select %413, %cst_6, %412 : f32
          %415 = arith.cmpf ugt, %414, %cst_7 : f32
          %416 = arith.select %415, %cst_7, %414 : f32
          %417 = arith.fptosi %416 : f32 to i8
          %418 = arith.extsi %417 : i8 to i32
          linalg.yield %418 : i32
        } -> tensor<4x256xi32>
        %136 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [0, 2, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %137 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%136 : tensor<256xf32>) outs(%114 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<f32>
        %138 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%136, %137, %54 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%116 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<256xf32>
        %expanded_28 = tensor.expand_shape %138 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %139 = iree_tensor_ext.dispatch.tensor.load %43, offsets = [2], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %140:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%138, %139, %57 : tensor<256xf32>, tensor<i64>, tensor<256xf32>) outs(%116, %116, %118 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_89: i64, %in_90: f32, %out: f32, %out_91: f32, %out_92: i8):
          %404 = linalg.index 0 : index
          %405 = arith.index_cast %in_89 : i64 to index
          %extracted = tensor.extract %55[%405, %404] : tensor<512x256xf32>
          %extracted_93 = tensor.extract %56[%405, %404] : tensor<512x256xf32>
          %406 = arith.remsi %404, %c2 : index
          %407 = arith.divsi %404, %c2 : index
          %408 = arith.remsi %407, %c128 : index
          %409 = arith.subi %c1, %406 : index
          %extracted_94 = tensor.extract %expanded_28[%c0, %c0, %c0, %408, %409, %c0] : tensor<1x1x1x128x2x1xf32>
          %410 = arith.negf %extracted_94 : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted_94 : f32
          %413 = arith.mulf %412, %extracted : f32
          %414 = arith.mulf %in, %extracted_93 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_90 : f32
          %417 = arith.cmpf une, %416, %416 : f32
          %418 = arith.select %417, %cst_8, %416 : f32
          %419 = arith.cmpf oeq, %418, %cst_2 : f32
          %420 = arith.select %419, %cst_3, %418 : f32
          %421 = arith.cmpf oeq, %420, %cst_4 : f32
          %422 = arith.select %421, %cst_5, %420 : f32
          %423 = math.roundeven %422 : f32
          %424 = arith.cmpf ult, %423, %cst_6 : f32
          %425 = arith.select %424, %cst_6, %423 : f32
          %426 = arith.cmpf ugt, %425, %cst_7 : f32
          %427 = arith.select %426, %cst_7, %425 : f32
          %428 = arith.fptosi %427 : f32 to i8
          linalg.yield %extracted, %extracted_93, %428 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %141 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%72, %140#1, %140#0, %58 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>, tensor<4x256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %in_91: f32, %out: f32):
          %404 = linalg.index 0 : index
          %405 = arith.remsi %404, %c4 : index
          %406 = linalg.index 1 : index
          %407 = arith.remsi %406, %c2 : index
          %408 = arith.divsi %406, %c2 : index
          %409 = arith.subi %c1, %407 : index
          %extracted = tensor.extract %expanded_12[%c0, %405, %c0, %408, %409, %c0] : tensor<1x4x1x128x2x1xf32>
          %410 = arith.negf %extracted : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted : f32
          %413 = arith.mulf %412, %in_90 : f32
          %414 = arith.mulf %in, %in_89 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_91 : f32
          linalg.yield %416 : f32
        } -> tensor<4x256xf32>
        %142 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%141 : tensor<4x256xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = math.absf %in : f32
          %405 = arith.maximumf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %143 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%142 : tensor<4xf32>) outs(%62 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %cst_0 : f32
          linalg.yield %404 : f32
        } -> tensor<4xf32>
        %144 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%141, %143 : tensor<4x256xf32>, tensor<4xf32>) outs(%121 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_89: f32, %out: i32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %in, %404 : f32
          %406 = arith.cmpf une, %405, %405 : f32
          %407 = arith.select %406, %cst_8, %405 : f32
          %408 = arith.cmpf oeq, %407, %cst_2 : f32
          %409 = arith.select %408, %cst_3, %407 : f32
          %410 = arith.cmpf oeq, %409, %cst_4 : f32
          %411 = arith.select %410, %cst_5, %409 : f32
          %412 = math.roundeven %411 : f32
          %413 = arith.cmpf ult, %412, %cst_6 : f32
          %414 = arith.select %413, %cst_6, %412 : f32
          %415 = arith.cmpf ugt, %414, %cst_7 : f32
          %416 = arith.select %415, %cst_7, %414 : f32
          %417 = arith.fptosi %416 : f32 to i8
          %418 = arith.extsi %417 : i8 to i32
          linalg.yield %418 : i32
        } -> tensor<4x256xi32>
        %145 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [0, 3, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %146 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%145 : tensor<256xf32>) outs(%114 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<f32>
        %147 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%145, %146, %54 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%116 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<256xf32>
        %expanded_29 = tensor.expand_shape %147 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %148 = iree_tensor_ext.dispatch.tensor.load %43, offsets = [3], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %149:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%147, %148, %57 : tensor<256xf32>, tensor<i64>, tensor<256xf32>) outs(%116, %116, %118 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_89: i64, %in_90: f32, %out: f32, %out_91: f32, %out_92: i8):
          %404 = linalg.index 0 : index
          %405 = arith.index_cast %in_89 : i64 to index
          %extracted = tensor.extract %55[%405, %404] : tensor<512x256xf32>
          %extracted_93 = tensor.extract %56[%405, %404] : tensor<512x256xf32>
          %406 = arith.remsi %404, %c2 : index
          %407 = arith.divsi %404, %c2 : index
          %408 = arith.remsi %407, %c128 : index
          %409 = arith.subi %c1, %406 : index
          %extracted_94 = tensor.extract %expanded_29[%c0, %c0, %c0, %408, %409, %c0] : tensor<1x1x1x128x2x1xf32>
          %410 = arith.negf %extracted_94 : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted_94 : f32
          %413 = arith.mulf %412, %extracted : f32
          %414 = arith.mulf %in, %extracted_93 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_90 : f32
          %417 = arith.cmpf une, %416, %416 : f32
          %418 = arith.select %417, %cst_8, %416 : f32
          %419 = arith.cmpf oeq, %418, %cst_2 : f32
          %420 = arith.select %419, %cst_3, %418 : f32
          %421 = arith.cmpf oeq, %420, %cst_4 : f32
          %422 = arith.select %421, %cst_5, %420 : f32
          %423 = math.roundeven %422 : f32
          %424 = arith.cmpf ult, %423, %cst_6 : f32
          %425 = arith.select %424, %cst_6, %423 : f32
          %426 = arith.cmpf ugt, %425, %cst_7 : f32
          %427 = arith.select %426, %cst_7, %425 : f32
          %428 = arith.fptosi %427 : f32 to i8
          linalg.yield %extracted, %extracted_93, %428 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %150 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%75, %149#1, %149#0, %58 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>, tensor<4x256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %in_91: f32, %out: f32):
          %404 = linalg.index 0 : index
          %405 = arith.remsi %404, %c4 : index
          %406 = linalg.index 1 : index
          %407 = arith.remsi %406, %c2 : index
          %408 = arith.divsi %406, %c2 : index
          %409 = arith.subi %c1, %407 : index
          %extracted = tensor.extract %expanded_13[%c0, %405, %c0, %408, %409, %c0] : tensor<1x4x1x128x2x1xf32>
          %410 = arith.negf %extracted : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted : f32
          %413 = arith.mulf %412, %in_90 : f32
          %414 = arith.mulf %in, %in_89 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_91 : f32
          linalg.yield %416 : f32
        } -> tensor<4x256xf32>
        %151 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%150 : tensor<4x256xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = math.absf %in : f32
          %405 = arith.maximumf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %152 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%151 : tensor<4xf32>) outs(%62 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %cst_0 : f32
          linalg.yield %404 : f32
        } -> tensor<4xf32>
        %153 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%150, %152 : tensor<4x256xf32>, tensor<4xf32>) outs(%121 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_89: f32, %out: i32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %in, %404 : f32
          %406 = arith.cmpf une, %405, %405 : f32
          %407 = arith.select %406, %cst_8, %405 : f32
          %408 = arith.cmpf oeq, %407, %cst_2 : f32
          %409 = arith.select %408, %cst_3, %407 : f32
          %410 = arith.cmpf oeq, %409, %cst_4 : f32
          %411 = arith.select %410, %cst_5, %409 : f32
          %412 = math.roundeven %411 : f32
          %413 = arith.cmpf ult, %412, %cst_6 : f32
          %414 = arith.select %413, %cst_6, %412 : f32
          %415 = arith.cmpf ugt, %414, %cst_7 : f32
          %416 = arith.select %415, %cst_7, %414 : f32
          %417 = arith.fptosi %416 : f32 to i8
          %418 = arith.extsi %417 : i8 to i32
          linalg.yield %418 : i32
        } -> tensor<4x256xi32>
        %154 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [0, 4, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %155 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%154 : tensor<256xf32>) outs(%114 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<f32>
        %156 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%154, %155, %54 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%116 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<256xf32>
        %expanded_30 = tensor.expand_shape %156 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %157 = iree_tensor_ext.dispatch.tensor.load %43, offsets = [4], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %158:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%156, %157, %57 : tensor<256xf32>, tensor<i64>, tensor<256xf32>) outs(%116, %116, %118 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_89: i64, %in_90: f32, %out: f32, %out_91: f32, %out_92: i8):
          %404 = linalg.index 0 : index
          %405 = arith.index_cast %in_89 : i64 to index
          %extracted = tensor.extract %55[%405, %404] : tensor<512x256xf32>
          %extracted_93 = tensor.extract %56[%405, %404] : tensor<512x256xf32>
          %406 = arith.remsi %404, %c2 : index
          %407 = arith.divsi %404, %c2 : index
          %408 = arith.remsi %407, %c128 : index
          %409 = arith.subi %c1, %406 : index
          %extracted_94 = tensor.extract %expanded_30[%c0, %c0, %c0, %408, %409, %c0] : tensor<1x1x1x128x2x1xf32>
          %410 = arith.negf %extracted_94 : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted_94 : f32
          %413 = arith.mulf %412, %extracted : f32
          %414 = arith.mulf %in, %extracted_93 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_90 : f32
          %417 = arith.cmpf une, %416, %416 : f32
          %418 = arith.select %417, %cst_8, %416 : f32
          %419 = arith.cmpf oeq, %418, %cst_2 : f32
          %420 = arith.select %419, %cst_3, %418 : f32
          %421 = arith.cmpf oeq, %420, %cst_4 : f32
          %422 = arith.select %421, %cst_5, %420 : f32
          %423 = math.roundeven %422 : f32
          %424 = arith.cmpf ult, %423, %cst_6 : f32
          %425 = arith.select %424, %cst_6, %423 : f32
          %426 = arith.cmpf ugt, %425, %cst_7 : f32
          %427 = arith.select %426, %cst_7, %425 : f32
          %428 = arith.fptosi %427 : f32 to i8
          linalg.yield %extracted, %extracted_93, %428 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %159 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%78, %158#1, %158#0, %58 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>, tensor<4x256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %in_91: f32, %out: f32):
          %404 = linalg.index 0 : index
          %405 = arith.remsi %404, %c4 : index
          %406 = linalg.index 1 : index
          %407 = arith.remsi %406, %c2 : index
          %408 = arith.divsi %406, %c2 : index
          %409 = arith.subi %c1, %407 : index
          %extracted = tensor.extract %expanded_14[%c0, %405, %c0, %408, %409, %c0] : tensor<1x4x1x128x2x1xf32>
          %410 = arith.negf %extracted : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted : f32
          %413 = arith.mulf %412, %in_90 : f32
          %414 = arith.mulf %in, %in_89 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_91 : f32
          linalg.yield %416 : f32
        } -> tensor<4x256xf32>
        %160 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%159 : tensor<4x256xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = math.absf %in : f32
          %405 = arith.maximumf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %161 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%160 : tensor<4xf32>) outs(%62 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %cst_0 : f32
          linalg.yield %404 : f32
        } -> tensor<4xf32>
        %162 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%159, %161 : tensor<4x256xf32>, tensor<4xf32>) outs(%121 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_89: f32, %out: i32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %in, %404 : f32
          %406 = arith.cmpf une, %405, %405 : f32
          %407 = arith.select %406, %cst_8, %405 : f32
          %408 = arith.cmpf oeq, %407, %cst_2 : f32
          %409 = arith.select %408, %cst_3, %407 : f32
          %410 = arith.cmpf oeq, %409, %cst_4 : f32
          %411 = arith.select %410, %cst_5, %409 : f32
          %412 = math.roundeven %411 : f32
          %413 = arith.cmpf ult, %412, %cst_6 : f32
          %414 = arith.select %413, %cst_6, %412 : f32
          %415 = arith.cmpf ugt, %414, %cst_7 : f32
          %416 = arith.select %415, %cst_7, %414 : f32
          %417 = arith.fptosi %416 : f32 to i8
          %418 = arith.extsi %417 : i8 to i32
          linalg.yield %418 : i32
        } -> tensor<4x256xi32>
        %163 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [0, 5, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %164 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%163 : tensor<256xf32>) outs(%114 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<f32>
        %165 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%163, %164, %54 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%116 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<256xf32>
        %expanded_31 = tensor.expand_shape %165 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %166 = iree_tensor_ext.dispatch.tensor.load %43, offsets = [5], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %167:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%165, %166, %57 : tensor<256xf32>, tensor<i64>, tensor<256xf32>) outs(%116, %116, %118 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_89: i64, %in_90: f32, %out: f32, %out_91: f32, %out_92: i8):
          %404 = linalg.index 0 : index
          %405 = arith.index_cast %in_89 : i64 to index
          %extracted = tensor.extract %55[%405, %404] : tensor<512x256xf32>
          %extracted_93 = tensor.extract %56[%405, %404] : tensor<512x256xf32>
          %406 = arith.remsi %404, %c2 : index
          %407 = arith.divsi %404, %c2 : index
          %408 = arith.remsi %407, %c128 : index
          %409 = arith.subi %c1, %406 : index
          %extracted_94 = tensor.extract %expanded_31[%c0, %c0, %c0, %408, %409, %c0] : tensor<1x1x1x128x2x1xf32>
          %410 = arith.negf %extracted_94 : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted_94 : f32
          %413 = arith.mulf %412, %extracted : f32
          %414 = arith.mulf %in, %extracted_93 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_90 : f32
          %417 = arith.cmpf une, %416, %416 : f32
          %418 = arith.select %417, %cst_8, %416 : f32
          %419 = arith.cmpf oeq, %418, %cst_2 : f32
          %420 = arith.select %419, %cst_3, %418 : f32
          %421 = arith.cmpf oeq, %420, %cst_4 : f32
          %422 = arith.select %421, %cst_5, %420 : f32
          %423 = math.roundeven %422 : f32
          %424 = arith.cmpf ult, %423, %cst_6 : f32
          %425 = arith.select %424, %cst_6, %423 : f32
          %426 = arith.cmpf ugt, %425, %cst_7 : f32
          %427 = arith.select %426, %cst_7, %425 : f32
          %428 = arith.fptosi %427 : f32 to i8
          linalg.yield %extracted, %extracted_93, %428 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %168 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%81, %167#1, %167#0, %58 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>, tensor<4x256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %in_91: f32, %out: f32):
          %404 = linalg.index 0 : index
          %405 = arith.remsi %404, %c4 : index
          %406 = linalg.index 1 : index
          %407 = arith.remsi %406, %c2 : index
          %408 = arith.divsi %406, %c2 : index
          %409 = arith.subi %c1, %407 : index
          %extracted = tensor.extract %expanded_15[%c0, %405, %c0, %408, %409, %c0] : tensor<1x4x1x128x2x1xf32>
          %410 = arith.negf %extracted : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted : f32
          %413 = arith.mulf %412, %in_90 : f32
          %414 = arith.mulf %in, %in_89 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_91 : f32
          linalg.yield %416 : f32
        } -> tensor<4x256xf32>
        %169 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%168 : tensor<4x256xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = math.absf %in : f32
          %405 = arith.maximumf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %170 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%169 : tensor<4xf32>) outs(%62 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %cst_0 : f32
          linalg.yield %404 : f32
        } -> tensor<4xf32>
        %171 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%168, %170 : tensor<4x256xf32>, tensor<4xf32>) outs(%121 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_89: f32, %out: i32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %in, %404 : f32
          %406 = arith.cmpf une, %405, %405 : f32
          %407 = arith.select %406, %cst_8, %405 : f32
          %408 = arith.cmpf oeq, %407, %cst_2 : f32
          %409 = arith.select %408, %cst_3, %407 : f32
          %410 = arith.cmpf oeq, %409, %cst_4 : f32
          %411 = arith.select %410, %cst_5, %409 : f32
          %412 = math.roundeven %411 : f32
          %413 = arith.cmpf ult, %412, %cst_6 : f32
          %414 = arith.select %413, %cst_6, %412 : f32
          %415 = arith.cmpf ugt, %414, %cst_7 : f32
          %416 = arith.select %415, %cst_7, %414 : f32
          %417 = arith.fptosi %416 : f32 to i8
          %418 = arith.extsi %417 : i8 to i32
          linalg.yield %418 : i32
        } -> tensor<4x256xi32>
        %172 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [0, 6, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %173 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%172 : tensor<256xf32>) outs(%114 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<f32>
        %174 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%172, %173, %54 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%116 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<256xf32>
        %expanded_32 = tensor.expand_shape %174 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %175 = iree_tensor_ext.dispatch.tensor.load %43, offsets = [6], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %176:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%174, %175, %57 : tensor<256xf32>, tensor<i64>, tensor<256xf32>) outs(%116, %116, %118 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_89: i64, %in_90: f32, %out: f32, %out_91: f32, %out_92: i8):
          %404 = linalg.index 0 : index
          %405 = arith.index_cast %in_89 : i64 to index
          %extracted = tensor.extract %55[%405, %404] : tensor<512x256xf32>
          %extracted_93 = tensor.extract %56[%405, %404] : tensor<512x256xf32>
          %406 = arith.remsi %404, %c2 : index
          %407 = arith.divsi %404, %c2 : index
          %408 = arith.remsi %407, %c128 : index
          %409 = arith.subi %c1, %406 : index
          %extracted_94 = tensor.extract %expanded_32[%c0, %c0, %c0, %408, %409, %c0] : tensor<1x1x1x128x2x1xf32>
          %410 = arith.negf %extracted_94 : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted_94 : f32
          %413 = arith.mulf %412, %extracted : f32
          %414 = arith.mulf %in, %extracted_93 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_90 : f32
          %417 = arith.cmpf une, %416, %416 : f32
          %418 = arith.select %417, %cst_8, %416 : f32
          %419 = arith.cmpf oeq, %418, %cst_2 : f32
          %420 = arith.select %419, %cst_3, %418 : f32
          %421 = arith.cmpf oeq, %420, %cst_4 : f32
          %422 = arith.select %421, %cst_5, %420 : f32
          %423 = math.roundeven %422 : f32
          %424 = arith.cmpf ult, %423, %cst_6 : f32
          %425 = arith.select %424, %cst_6, %423 : f32
          %426 = arith.cmpf ugt, %425, %cst_7 : f32
          %427 = arith.select %426, %cst_7, %425 : f32
          %428 = arith.fptosi %427 : f32 to i8
          linalg.yield %extracted, %extracted_93, %428 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %177 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%84, %176#1, %176#0, %58 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>, tensor<4x256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %in_91: f32, %out: f32):
          %404 = linalg.index 0 : index
          %405 = arith.remsi %404, %c4 : index
          %406 = linalg.index 1 : index
          %407 = arith.remsi %406, %c2 : index
          %408 = arith.divsi %406, %c2 : index
          %409 = arith.subi %c1, %407 : index
          %extracted = tensor.extract %expanded_16[%c0, %405, %c0, %408, %409, %c0] : tensor<1x4x1x128x2x1xf32>
          %410 = arith.negf %extracted : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted : f32
          %413 = arith.mulf %412, %in_90 : f32
          %414 = arith.mulf %in, %in_89 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_91 : f32
          linalg.yield %416 : f32
        } -> tensor<4x256xf32>
        %178 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%177 : tensor<4x256xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = math.absf %in : f32
          %405 = arith.maximumf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %179 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%178 : tensor<4xf32>) outs(%62 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %cst_0 : f32
          linalg.yield %404 : f32
        } -> tensor<4xf32>
        %180 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%177, %179 : tensor<4x256xf32>, tensor<4xf32>) outs(%121 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_89: f32, %out: i32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %in, %404 : f32
          %406 = arith.cmpf une, %405, %405 : f32
          %407 = arith.select %406, %cst_8, %405 : f32
          %408 = arith.cmpf oeq, %407, %cst_2 : f32
          %409 = arith.select %408, %cst_3, %407 : f32
          %410 = arith.cmpf oeq, %409, %cst_4 : f32
          %411 = arith.select %410, %cst_5, %409 : f32
          %412 = math.roundeven %411 : f32
          %413 = arith.cmpf ult, %412, %cst_6 : f32
          %414 = arith.select %413, %cst_6, %412 : f32
          %415 = arith.cmpf ugt, %414, %cst_7 : f32
          %416 = arith.select %415, %cst_7, %414 : f32
          %417 = arith.fptosi %416 : f32 to i8
          %418 = arith.extsi %417 : i8 to i32
          linalg.yield %418 : i32
        } -> tensor<4x256xi32>
        %181 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [0, 7, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %182 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%181 : tensor<256xf32>) outs(%114 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<f32>
        %183 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%181, %182, %54 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%116 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<256xf32>
        %expanded_33 = tensor.expand_shape %183 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %184 = iree_tensor_ext.dispatch.tensor.load %43, offsets = [7], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %185:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%183, %184, %57 : tensor<256xf32>, tensor<i64>, tensor<256xf32>) outs(%116, %116, %118 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_89: i64, %in_90: f32, %out: f32, %out_91: f32, %out_92: i8):
          %404 = linalg.index 0 : index
          %405 = arith.index_cast %in_89 : i64 to index
          %extracted = tensor.extract %55[%405, %404] : tensor<512x256xf32>
          %extracted_93 = tensor.extract %56[%405, %404] : tensor<512x256xf32>
          %406 = arith.remsi %404, %c2 : index
          %407 = arith.divsi %404, %c2 : index
          %408 = arith.remsi %407, %c128 : index
          %409 = arith.subi %c1, %406 : index
          %extracted_94 = tensor.extract %expanded_33[%c0, %c0, %c0, %408, %409, %c0] : tensor<1x1x1x128x2x1xf32>
          %410 = arith.negf %extracted_94 : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted_94 : f32
          %413 = arith.mulf %412, %extracted : f32
          %414 = arith.mulf %in, %extracted_93 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_90 : f32
          %417 = arith.cmpf une, %416, %416 : f32
          %418 = arith.select %417, %cst_8, %416 : f32
          %419 = arith.cmpf oeq, %418, %cst_2 : f32
          %420 = arith.select %419, %cst_3, %418 : f32
          %421 = arith.cmpf oeq, %420, %cst_4 : f32
          %422 = arith.select %421, %cst_5, %420 : f32
          %423 = math.roundeven %422 : f32
          %424 = arith.cmpf ult, %423, %cst_6 : f32
          %425 = arith.select %424, %cst_6, %423 : f32
          %426 = arith.cmpf ugt, %425, %cst_7 : f32
          %427 = arith.select %426, %cst_7, %425 : f32
          %428 = arith.fptosi %427 : f32 to i8
          linalg.yield %extracted, %extracted_93, %428 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %186 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%87, %185#1, %185#0, %58 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>, tensor<4x256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %in_91: f32, %out: f32):
          %404 = linalg.index 0 : index
          %405 = arith.remsi %404, %c4 : index
          %406 = linalg.index 1 : index
          %407 = arith.remsi %406, %c2 : index
          %408 = arith.divsi %406, %c2 : index
          %409 = arith.subi %c1, %407 : index
          %extracted = tensor.extract %expanded_17[%c0, %405, %c0, %408, %409, %c0] : tensor<1x4x1x128x2x1xf32>
          %410 = arith.negf %extracted : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted : f32
          %413 = arith.mulf %412, %in_90 : f32
          %414 = arith.mulf %in, %in_89 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_91 : f32
          linalg.yield %416 : f32
        } -> tensor<4x256xf32>
        %187 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%186 : tensor<4x256xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = math.absf %in : f32
          %405 = arith.maximumf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %188 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%187 : tensor<4xf32>) outs(%62 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %cst_0 : f32
          linalg.yield %404 : f32
        } -> tensor<4xf32>
        %189 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%186, %188 : tensor<4x256xf32>, tensor<4xf32>) outs(%121 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_89: f32, %out: i32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %in, %404 : f32
          %406 = arith.cmpf une, %405, %405 : f32
          %407 = arith.select %406, %cst_8, %405 : f32
          %408 = arith.cmpf oeq, %407, %cst_2 : f32
          %409 = arith.select %408, %cst_3, %407 : f32
          %410 = arith.cmpf oeq, %409, %cst_4 : f32
          %411 = arith.select %410, %cst_5, %409 : f32
          %412 = math.roundeven %411 : f32
          %413 = arith.cmpf ult, %412, %cst_6 : f32
          %414 = arith.select %413, %cst_6, %412 : f32
          %415 = arith.cmpf ugt, %414, %cst_7 : f32
          %416 = arith.select %415, %cst_7, %414 : f32
          %417 = arith.fptosi %416 : f32 to i8
          %418 = arith.extsi %417 : i8 to i32
          linalg.yield %418 : i32
        } -> tensor<4x256xi32>
        %190 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [0, 8, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %191 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%190 : tensor<256xf32>) outs(%114 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<f32>
        %192 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%190, %191, %54 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%116 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<256xf32>
        %expanded_34 = tensor.expand_shape %192 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %193 = iree_tensor_ext.dispatch.tensor.load %43, offsets = [8], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %194:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%192, %193, %57 : tensor<256xf32>, tensor<i64>, tensor<256xf32>) outs(%116, %116, %118 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_89: i64, %in_90: f32, %out: f32, %out_91: f32, %out_92: i8):
          %404 = linalg.index 0 : index
          %405 = arith.index_cast %in_89 : i64 to index
          %extracted = tensor.extract %55[%405, %404] : tensor<512x256xf32>
          %extracted_93 = tensor.extract %56[%405, %404] : tensor<512x256xf32>
          %406 = arith.remsi %404, %c2 : index
          %407 = arith.divsi %404, %c2 : index
          %408 = arith.remsi %407, %c128 : index
          %409 = arith.subi %c1, %406 : index
          %extracted_94 = tensor.extract %expanded_34[%c0, %c0, %c0, %408, %409, %c0] : tensor<1x1x1x128x2x1xf32>
          %410 = arith.negf %extracted_94 : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted_94 : f32
          %413 = arith.mulf %412, %extracted : f32
          %414 = arith.mulf %in, %extracted_93 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_90 : f32
          %417 = arith.cmpf une, %416, %416 : f32
          %418 = arith.select %417, %cst_8, %416 : f32
          %419 = arith.cmpf oeq, %418, %cst_2 : f32
          %420 = arith.select %419, %cst_3, %418 : f32
          %421 = arith.cmpf oeq, %420, %cst_4 : f32
          %422 = arith.select %421, %cst_5, %420 : f32
          %423 = math.roundeven %422 : f32
          %424 = arith.cmpf ult, %423, %cst_6 : f32
          %425 = arith.select %424, %cst_6, %423 : f32
          %426 = arith.cmpf ugt, %425, %cst_7 : f32
          %427 = arith.select %426, %cst_7, %425 : f32
          %428 = arith.fptosi %427 : f32 to i8
          linalg.yield %extracted, %extracted_93, %428 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %195 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%90, %194#1, %194#0, %58 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>, tensor<4x256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %in_91: f32, %out: f32):
          %404 = linalg.index 0 : index
          %405 = arith.remsi %404, %c4 : index
          %406 = linalg.index 1 : index
          %407 = arith.remsi %406, %c2 : index
          %408 = arith.divsi %406, %c2 : index
          %409 = arith.subi %c1, %407 : index
          %extracted = tensor.extract %expanded_18[%c0, %405, %c0, %408, %409, %c0] : tensor<1x4x1x128x2x1xf32>
          %410 = arith.negf %extracted : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted : f32
          %413 = arith.mulf %412, %in_90 : f32
          %414 = arith.mulf %in, %in_89 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_91 : f32
          linalg.yield %416 : f32
        } -> tensor<4x256xf32>
        %196 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%195 : tensor<4x256xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = math.absf %in : f32
          %405 = arith.maximumf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %197 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%196 : tensor<4xf32>) outs(%62 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %cst_0 : f32
          linalg.yield %404 : f32
        } -> tensor<4xf32>
        %198 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%195, %197 : tensor<4x256xf32>, tensor<4xf32>) outs(%121 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_89: f32, %out: i32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %in, %404 : f32
          %406 = arith.cmpf une, %405, %405 : f32
          %407 = arith.select %406, %cst_8, %405 : f32
          %408 = arith.cmpf oeq, %407, %cst_2 : f32
          %409 = arith.select %408, %cst_3, %407 : f32
          %410 = arith.cmpf oeq, %409, %cst_4 : f32
          %411 = arith.select %410, %cst_5, %409 : f32
          %412 = math.roundeven %411 : f32
          %413 = arith.cmpf ult, %412, %cst_6 : f32
          %414 = arith.select %413, %cst_6, %412 : f32
          %415 = arith.cmpf ugt, %414, %cst_7 : f32
          %416 = arith.select %415, %cst_7, %414 : f32
          %417 = arith.fptosi %416 : f32 to i8
          %418 = arith.extsi %417 : i8 to i32
          linalg.yield %418 : i32
        } -> tensor<4x256xi32>
        %199 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [0, 9, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %200 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%199 : tensor<256xf32>) outs(%114 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<f32>
        %201 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%199, %200, %54 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%116 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<256xf32>
        %expanded_35 = tensor.expand_shape %201 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %202 = iree_tensor_ext.dispatch.tensor.load %43, offsets = [9], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %203:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%201, %202, %57 : tensor<256xf32>, tensor<i64>, tensor<256xf32>) outs(%116, %116, %118 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_89: i64, %in_90: f32, %out: f32, %out_91: f32, %out_92: i8):
          %404 = linalg.index 0 : index
          %405 = arith.index_cast %in_89 : i64 to index
          %extracted = tensor.extract %55[%405, %404] : tensor<512x256xf32>
          %extracted_93 = tensor.extract %56[%405, %404] : tensor<512x256xf32>
          %406 = arith.remsi %404, %c2 : index
          %407 = arith.divsi %404, %c2 : index
          %408 = arith.remsi %407, %c128 : index
          %409 = arith.subi %c1, %406 : index
          %extracted_94 = tensor.extract %expanded_35[%c0, %c0, %c0, %408, %409, %c0] : tensor<1x1x1x128x2x1xf32>
          %410 = arith.negf %extracted_94 : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted_94 : f32
          %413 = arith.mulf %412, %extracted : f32
          %414 = arith.mulf %in, %extracted_93 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_90 : f32
          %417 = arith.cmpf une, %416, %416 : f32
          %418 = arith.select %417, %cst_8, %416 : f32
          %419 = arith.cmpf oeq, %418, %cst_2 : f32
          %420 = arith.select %419, %cst_3, %418 : f32
          %421 = arith.cmpf oeq, %420, %cst_4 : f32
          %422 = arith.select %421, %cst_5, %420 : f32
          %423 = math.roundeven %422 : f32
          %424 = arith.cmpf ult, %423, %cst_6 : f32
          %425 = arith.select %424, %cst_6, %423 : f32
          %426 = arith.cmpf ugt, %425, %cst_7 : f32
          %427 = arith.select %426, %cst_7, %425 : f32
          %428 = arith.fptosi %427 : f32 to i8
          linalg.yield %extracted, %extracted_93, %428 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %204 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%93, %203#1, %203#0, %58 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>, tensor<4x256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %in_91: f32, %out: f32):
          %404 = linalg.index 0 : index
          %405 = arith.remsi %404, %c4 : index
          %406 = linalg.index 1 : index
          %407 = arith.remsi %406, %c2 : index
          %408 = arith.divsi %406, %c2 : index
          %409 = arith.subi %c1, %407 : index
          %extracted = tensor.extract %expanded_19[%c0, %405, %c0, %408, %409, %c0] : tensor<1x4x1x128x2x1xf32>
          %410 = arith.negf %extracted : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted : f32
          %413 = arith.mulf %412, %in_90 : f32
          %414 = arith.mulf %in, %in_89 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_91 : f32
          linalg.yield %416 : f32
        } -> tensor<4x256xf32>
        %205 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%204 : tensor<4x256xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = math.absf %in : f32
          %405 = arith.maximumf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %206 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%205 : tensor<4xf32>) outs(%62 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %cst_0 : f32
          linalg.yield %404 : f32
        } -> tensor<4xf32>
        %207 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%204, %206 : tensor<4x256xf32>, tensor<4xf32>) outs(%121 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_89: f32, %out: i32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %in, %404 : f32
          %406 = arith.cmpf une, %405, %405 : f32
          %407 = arith.select %406, %cst_8, %405 : f32
          %408 = arith.cmpf oeq, %407, %cst_2 : f32
          %409 = arith.select %408, %cst_3, %407 : f32
          %410 = arith.cmpf oeq, %409, %cst_4 : f32
          %411 = arith.select %410, %cst_5, %409 : f32
          %412 = math.roundeven %411 : f32
          %413 = arith.cmpf ult, %412, %cst_6 : f32
          %414 = arith.select %413, %cst_6, %412 : f32
          %415 = arith.cmpf ugt, %414, %cst_7 : f32
          %416 = arith.select %415, %cst_7, %414 : f32
          %417 = arith.fptosi %416 : f32 to i8
          %418 = arith.extsi %417 : i8 to i32
          linalg.yield %418 : i32
        } -> tensor<4x256xi32>
        %208 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [0, 10, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %209 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%208 : tensor<256xf32>) outs(%114 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<f32>
        %210 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%208, %209, %54 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%116 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<256xf32>
        %expanded_36 = tensor.expand_shape %210 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %211 = iree_tensor_ext.dispatch.tensor.load %43, offsets = [10], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %212:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%210, %211, %57 : tensor<256xf32>, tensor<i64>, tensor<256xf32>) outs(%116, %116, %118 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_89: i64, %in_90: f32, %out: f32, %out_91: f32, %out_92: i8):
          %404 = linalg.index 0 : index
          %405 = arith.index_cast %in_89 : i64 to index
          %extracted = tensor.extract %55[%405, %404] : tensor<512x256xf32>
          %extracted_93 = tensor.extract %56[%405, %404] : tensor<512x256xf32>
          %406 = arith.remsi %404, %c2 : index
          %407 = arith.divsi %404, %c2 : index
          %408 = arith.remsi %407, %c128 : index
          %409 = arith.subi %c1, %406 : index
          %extracted_94 = tensor.extract %expanded_36[%c0, %c0, %c0, %408, %409, %c0] : tensor<1x1x1x128x2x1xf32>
          %410 = arith.negf %extracted_94 : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted_94 : f32
          %413 = arith.mulf %412, %extracted : f32
          %414 = arith.mulf %in, %extracted_93 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_90 : f32
          %417 = arith.cmpf une, %416, %416 : f32
          %418 = arith.select %417, %cst_8, %416 : f32
          %419 = arith.cmpf oeq, %418, %cst_2 : f32
          %420 = arith.select %419, %cst_3, %418 : f32
          %421 = arith.cmpf oeq, %420, %cst_4 : f32
          %422 = arith.select %421, %cst_5, %420 : f32
          %423 = math.roundeven %422 : f32
          %424 = arith.cmpf ult, %423, %cst_6 : f32
          %425 = arith.select %424, %cst_6, %423 : f32
          %426 = arith.cmpf ugt, %425, %cst_7 : f32
          %427 = arith.select %426, %cst_7, %425 : f32
          %428 = arith.fptosi %427 : f32 to i8
          linalg.yield %extracted, %extracted_93, %428 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %213 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%96, %212#1, %212#0, %58 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>, tensor<4x256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %in_91: f32, %out: f32):
          %404 = linalg.index 0 : index
          %405 = arith.remsi %404, %c4 : index
          %406 = linalg.index 1 : index
          %407 = arith.remsi %406, %c2 : index
          %408 = arith.divsi %406, %c2 : index
          %409 = arith.subi %c1, %407 : index
          %extracted = tensor.extract %expanded_20[%c0, %405, %c0, %408, %409, %c0] : tensor<1x4x1x128x2x1xf32>
          %410 = arith.negf %extracted : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted : f32
          %413 = arith.mulf %412, %in_90 : f32
          %414 = arith.mulf %in, %in_89 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_91 : f32
          linalg.yield %416 : f32
        } -> tensor<4x256xf32>
        %214 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%213 : tensor<4x256xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = math.absf %in : f32
          %405 = arith.maximumf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %215 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%214 : tensor<4xf32>) outs(%62 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %cst_0 : f32
          linalg.yield %404 : f32
        } -> tensor<4xf32>
        %216 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%213, %215 : tensor<4x256xf32>, tensor<4xf32>) outs(%121 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_89: f32, %out: i32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %in, %404 : f32
          %406 = arith.cmpf une, %405, %405 : f32
          %407 = arith.select %406, %cst_8, %405 : f32
          %408 = arith.cmpf oeq, %407, %cst_2 : f32
          %409 = arith.select %408, %cst_3, %407 : f32
          %410 = arith.cmpf oeq, %409, %cst_4 : f32
          %411 = arith.select %410, %cst_5, %409 : f32
          %412 = math.roundeven %411 : f32
          %413 = arith.cmpf ult, %412, %cst_6 : f32
          %414 = arith.select %413, %cst_6, %412 : f32
          %415 = arith.cmpf ugt, %414, %cst_7 : f32
          %416 = arith.select %415, %cst_7, %414 : f32
          %417 = arith.fptosi %416 : f32 to i8
          %418 = arith.extsi %417 : i8 to i32
          linalg.yield %418 : i32
        } -> tensor<4x256xi32>
        %217 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [0, 11, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %218 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%217 : tensor<256xf32>) outs(%114 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<f32>
        %219 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%217, %218, %54 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%116 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<256xf32>
        %expanded_37 = tensor.expand_shape %219 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %220 = iree_tensor_ext.dispatch.tensor.load %43, offsets = [11], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %221:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%219, %220, %57 : tensor<256xf32>, tensor<i64>, tensor<256xf32>) outs(%116, %116, %118 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_89: i64, %in_90: f32, %out: f32, %out_91: f32, %out_92: i8):
          %404 = linalg.index 0 : index
          %405 = arith.index_cast %in_89 : i64 to index
          %extracted = tensor.extract %55[%405, %404] : tensor<512x256xf32>
          %extracted_93 = tensor.extract %56[%405, %404] : tensor<512x256xf32>
          %406 = arith.remsi %404, %c2 : index
          %407 = arith.divsi %404, %c2 : index
          %408 = arith.remsi %407, %c128 : index
          %409 = arith.subi %c1, %406 : index
          %extracted_94 = tensor.extract %expanded_37[%c0, %c0, %c0, %408, %409, %c0] : tensor<1x1x1x128x2x1xf32>
          %410 = arith.negf %extracted_94 : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted_94 : f32
          %413 = arith.mulf %412, %extracted : f32
          %414 = arith.mulf %in, %extracted_93 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_90 : f32
          %417 = arith.cmpf une, %416, %416 : f32
          %418 = arith.select %417, %cst_8, %416 : f32
          %419 = arith.cmpf oeq, %418, %cst_2 : f32
          %420 = arith.select %419, %cst_3, %418 : f32
          %421 = arith.cmpf oeq, %420, %cst_4 : f32
          %422 = arith.select %421, %cst_5, %420 : f32
          %423 = math.roundeven %422 : f32
          %424 = arith.cmpf ult, %423, %cst_6 : f32
          %425 = arith.select %424, %cst_6, %423 : f32
          %426 = arith.cmpf ugt, %425, %cst_7 : f32
          %427 = arith.select %426, %cst_7, %425 : f32
          %428 = arith.fptosi %427 : f32 to i8
          linalg.yield %extracted, %extracted_93, %428 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %222 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%99, %221#1, %221#0, %58 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>, tensor<4x256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %in_91: f32, %out: f32):
          %404 = linalg.index 0 : index
          %405 = arith.remsi %404, %c4 : index
          %406 = linalg.index 1 : index
          %407 = arith.remsi %406, %c2 : index
          %408 = arith.divsi %406, %c2 : index
          %409 = arith.subi %c1, %407 : index
          %extracted = tensor.extract %expanded_21[%c0, %405, %c0, %408, %409, %c0] : tensor<1x4x1x128x2x1xf32>
          %410 = arith.negf %extracted : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted : f32
          %413 = arith.mulf %412, %in_90 : f32
          %414 = arith.mulf %in, %in_89 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_91 : f32
          linalg.yield %416 : f32
        } -> tensor<4x256xf32>
        %223 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%222 : tensor<4x256xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = math.absf %in : f32
          %405 = arith.maximumf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %224 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%223 : tensor<4xf32>) outs(%62 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %cst_0 : f32
          linalg.yield %404 : f32
        } -> tensor<4xf32>
        %225 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%222, %224 : tensor<4x256xf32>, tensor<4xf32>) outs(%121 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_89: f32, %out: i32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %in, %404 : f32
          %406 = arith.cmpf une, %405, %405 : f32
          %407 = arith.select %406, %cst_8, %405 : f32
          %408 = arith.cmpf oeq, %407, %cst_2 : f32
          %409 = arith.select %408, %cst_3, %407 : f32
          %410 = arith.cmpf oeq, %409, %cst_4 : f32
          %411 = arith.select %410, %cst_5, %409 : f32
          %412 = math.roundeven %411 : f32
          %413 = arith.cmpf ult, %412, %cst_6 : f32
          %414 = arith.select %413, %cst_6, %412 : f32
          %415 = arith.cmpf ugt, %414, %cst_7 : f32
          %416 = arith.select %415, %cst_7, %414 : f32
          %417 = arith.fptosi %416 : f32 to i8
          %418 = arith.extsi %417 : i8 to i32
          linalg.yield %418 : i32
        } -> tensor<4x256xi32>
        %226 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [0, 12, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %227 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%226 : tensor<256xf32>) outs(%114 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<f32>
        %228 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%226, %227, %54 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%116 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<256xf32>
        %expanded_38 = tensor.expand_shape %228 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %229 = iree_tensor_ext.dispatch.tensor.load %43, offsets = [12], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %230:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%228, %229, %57 : tensor<256xf32>, tensor<i64>, tensor<256xf32>) outs(%116, %116, %118 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_89: i64, %in_90: f32, %out: f32, %out_91: f32, %out_92: i8):
          %404 = linalg.index 0 : index
          %405 = arith.index_cast %in_89 : i64 to index
          %extracted = tensor.extract %55[%405, %404] : tensor<512x256xf32>
          %extracted_93 = tensor.extract %56[%405, %404] : tensor<512x256xf32>
          %406 = arith.remsi %404, %c2 : index
          %407 = arith.divsi %404, %c2 : index
          %408 = arith.remsi %407, %c128 : index
          %409 = arith.subi %c1, %406 : index
          %extracted_94 = tensor.extract %expanded_38[%c0, %c0, %c0, %408, %409, %c0] : tensor<1x1x1x128x2x1xf32>
          %410 = arith.negf %extracted_94 : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted_94 : f32
          %413 = arith.mulf %412, %extracted : f32
          %414 = arith.mulf %in, %extracted_93 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_90 : f32
          %417 = arith.cmpf une, %416, %416 : f32
          %418 = arith.select %417, %cst_8, %416 : f32
          %419 = arith.cmpf oeq, %418, %cst_2 : f32
          %420 = arith.select %419, %cst_3, %418 : f32
          %421 = arith.cmpf oeq, %420, %cst_4 : f32
          %422 = arith.select %421, %cst_5, %420 : f32
          %423 = math.roundeven %422 : f32
          %424 = arith.cmpf ult, %423, %cst_6 : f32
          %425 = arith.select %424, %cst_6, %423 : f32
          %426 = arith.cmpf ugt, %425, %cst_7 : f32
          %427 = arith.select %426, %cst_7, %425 : f32
          %428 = arith.fptosi %427 : f32 to i8
          linalg.yield %extracted, %extracted_93, %428 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %231 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%102, %230#1, %230#0, %58 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>, tensor<4x256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %in_91: f32, %out: f32):
          %404 = linalg.index 0 : index
          %405 = arith.remsi %404, %c4 : index
          %406 = linalg.index 1 : index
          %407 = arith.remsi %406, %c2 : index
          %408 = arith.divsi %406, %c2 : index
          %409 = arith.subi %c1, %407 : index
          %extracted = tensor.extract %expanded_22[%c0, %405, %c0, %408, %409, %c0] : tensor<1x4x1x128x2x1xf32>
          %410 = arith.negf %extracted : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted : f32
          %413 = arith.mulf %412, %in_90 : f32
          %414 = arith.mulf %in, %in_89 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_91 : f32
          linalg.yield %416 : f32
        } -> tensor<4x256xf32>
        %232 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%231 : tensor<4x256xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = math.absf %in : f32
          %405 = arith.maximumf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %233 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%232 : tensor<4xf32>) outs(%62 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %cst_0 : f32
          linalg.yield %404 : f32
        } -> tensor<4xf32>
        %234 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%231, %233 : tensor<4x256xf32>, tensor<4xf32>) outs(%121 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_89: f32, %out: i32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %in, %404 : f32
          %406 = arith.cmpf une, %405, %405 : f32
          %407 = arith.select %406, %cst_8, %405 : f32
          %408 = arith.cmpf oeq, %407, %cst_2 : f32
          %409 = arith.select %408, %cst_3, %407 : f32
          %410 = arith.cmpf oeq, %409, %cst_4 : f32
          %411 = arith.select %410, %cst_5, %409 : f32
          %412 = math.roundeven %411 : f32
          %413 = arith.cmpf ult, %412, %cst_6 : f32
          %414 = arith.select %413, %cst_6, %412 : f32
          %415 = arith.cmpf ugt, %414, %cst_7 : f32
          %416 = arith.select %415, %cst_7, %414 : f32
          %417 = arith.fptosi %416 : f32 to i8
          %418 = arith.extsi %417 : i8 to i32
          linalg.yield %418 : i32
        } -> tensor<4x256xi32>
        %235 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [0, 13, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %236 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%235 : tensor<256xf32>) outs(%114 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<f32>
        %237 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%235, %236, %54 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%116 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<256xf32>
        %expanded_39 = tensor.expand_shape %237 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %238 = iree_tensor_ext.dispatch.tensor.load %43, offsets = [13], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %239:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%237, %238, %57 : tensor<256xf32>, tensor<i64>, tensor<256xf32>) outs(%116, %116, %118 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_89: i64, %in_90: f32, %out: f32, %out_91: f32, %out_92: i8):
          %404 = linalg.index 0 : index
          %405 = arith.index_cast %in_89 : i64 to index
          %extracted = tensor.extract %55[%405, %404] : tensor<512x256xf32>
          %extracted_93 = tensor.extract %56[%405, %404] : tensor<512x256xf32>
          %406 = arith.remsi %404, %c2 : index
          %407 = arith.divsi %404, %c2 : index
          %408 = arith.remsi %407, %c128 : index
          %409 = arith.subi %c1, %406 : index
          %extracted_94 = tensor.extract %expanded_39[%c0, %c0, %c0, %408, %409, %c0] : tensor<1x1x1x128x2x1xf32>
          %410 = arith.negf %extracted_94 : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted_94 : f32
          %413 = arith.mulf %412, %extracted : f32
          %414 = arith.mulf %in, %extracted_93 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_90 : f32
          %417 = arith.cmpf une, %416, %416 : f32
          %418 = arith.select %417, %cst_8, %416 : f32
          %419 = arith.cmpf oeq, %418, %cst_2 : f32
          %420 = arith.select %419, %cst_3, %418 : f32
          %421 = arith.cmpf oeq, %420, %cst_4 : f32
          %422 = arith.select %421, %cst_5, %420 : f32
          %423 = math.roundeven %422 : f32
          %424 = arith.cmpf ult, %423, %cst_6 : f32
          %425 = arith.select %424, %cst_6, %423 : f32
          %426 = arith.cmpf ugt, %425, %cst_7 : f32
          %427 = arith.select %426, %cst_7, %425 : f32
          %428 = arith.fptosi %427 : f32 to i8
          linalg.yield %extracted, %extracted_93, %428 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %240 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%105, %239#1, %239#0, %58 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>, tensor<4x256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %in_91: f32, %out: f32):
          %404 = linalg.index 0 : index
          %405 = arith.remsi %404, %c4 : index
          %406 = linalg.index 1 : index
          %407 = arith.remsi %406, %c2 : index
          %408 = arith.divsi %406, %c2 : index
          %409 = arith.subi %c1, %407 : index
          %extracted = tensor.extract %expanded_23[%c0, %405, %c0, %408, %409, %c0] : tensor<1x4x1x128x2x1xf32>
          %410 = arith.negf %extracted : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted : f32
          %413 = arith.mulf %412, %in_90 : f32
          %414 = arith.mulf %in, %in_89 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_91 : f32
          linalg.yield %416 : f32
        } -> tensor<4x256xf32>
        %241 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%240 : tensor<4x256xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = math.absf %in : f32
          %405 = arith.maximumf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %242 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%241 : tensor<4xf32>) outs(%62 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %cst_0 : f32
          linalg.yield %404 : f32
        } -> tensor<4xf32>
        %243 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%240, %242 : tensor<4x256xf32>, tensor<4xf32>) outs(%121 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_89: f32, %out: i32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %in, %404 : f32
          %406 = arith.cmpf une, %405, %405 : f32
          %407 = arith.select %406, %cst_8, %405 : f32
          %408 = arith.cmpf oeq, %407, %cst_2 : f32
          %409 = arith.select %408, %cst_3, %407 : f32
          %410 = arith.cmpf oeq, %409, %cst_4 : f32
          %411 = arith.select %410, %cst_5, %409 : f32
          %412 = math.roundeven %411 : f32
          %413 = arith.cmpf ult, %412, %cst_6 : f32
          %414 = arith.select %413, %cst_6, %412 : f32
          %415 = arith.cmpf ugt, %414, %cst_7 : f32
          %416 = arith.select %415, %cst_7, %414 : f32
          %417 = arith.fptosi %416 : f32 to i8
          %418 = arith.extsi %417 : i8 to i32
          linalg.yield %418 : i32
        } -> tensor<4x256xi32>
        %244 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [0, 14, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %245 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%244 : tensor<256xf32>) outs(%114 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<f32>
        %246 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%244, %245, %54 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%116 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<256xf32>
        %expanded_40 = tensor.expand_shape %246 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %247 = iree_tensor_ext.dispatch.tensor.load %43, offsets = [14], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %248:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%246, %247, %57 : tensor<256xf32>, tensor<i64>, tensor<256xf32>) outs(%116, %116, %118 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_89: i64, %in_90: f32, %out: f32, %out_91: f32, %out_92: i8):
          %404 = linalg.index 0 : index
          %405 = arith.index_cast %in_89 : i64 to index
          %extracted = tensor.extract %55[%405, %404] : tensor<512x256xf32>
          %extracted_93 = tensor.extract %56[%405, %404] : tensor<512x256xf32>
          %406 = arith.remsi %404, %c2 : index
          %407 = arith.divsi %404, %c2 : index
          %408 = arith.remsi %407, %c128 : index
          %409 = arith.subi %c1, %406 : index
          %extracted_94 = tensor.extract %expanded_40[%c0, %c0, %c0, %408, %409, %c0] : tensor<1x1x1x128x2x1xf32>
          %410 = arith.negf %extracted_94 : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted_94 : f32
          %413 = arith.mulf %412, %extracted : f32
          %414 = arith.mulf %in, %extracted_93 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_90 : f32
          %417 = arith.cmpf une, %416, %416 : f32
          %418 = arith.select %417, %cst_8, %416 : f32
          %419 = arith.cmpf oeq, %418, %cst_2 : f32
          %420 = arith.select %419, %cst_3, %418 : f32
          %421 = arith.cmpf oeq, %420, %cst_4 : f32
          %422 = arith.select %421, %cst_5, %420 : f32
          %423 = math.roundeven %422 : f32
          %424 = arith.cmpf ult, %423, %cst_6 : f32
          %425 = arith.select %424, %cst_6, %423 : f32
          %426 = arith.cmpf ugt, %425, %cst_7 : f32
          %427 = arith.select %426, %cst_7, %425 : f32
          %428 = arith.fptosi %427 : f32 to i8
          linalg.yield %extracted, %extracted_93, %428 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %249 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%108, %248#1, %248#0, %58 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>, tensor<4x256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %in_91: f32, %out: f32):
          %404 = linalg.index 0 : index
          %405 = arith.remsi %404, %c4 : index
          %406 = linalg.index 1 : index
          %407 = arith.remsi %406, %c2 : index
          %408 = arith.divsi %406, %c2 : index
          %409 = arith.subi %c1, %407 : index
          %extracted = tensor.extract %expanded_24[%c0, %405, %c0, %408, %409, %c0] : tensor<1x4x1x128x2x1xf32>
          %410 = arith.negf %extracted : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted : f32
          %413 = arith.mulf %412, %in_90 : f32
          %414 = arith.mulf %in, %in_89 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_91 : f32
          linalg.yield %416 : f32
        } -> tensor<4x256xf32>
        %250 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%249 : tensor<4x256xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = math.absf %in : f32
          %405 = arith.maximumf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %251 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%250 : tensor<4xf32>) outs(%62 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %cst_0 : f32
          linalg.yield %404 : f32
        } -> tensor<4xf32>
        %252 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%249, %251 : tensor<4x256xf32>, tensor<4xf32>) outs(%121 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_89: f32, %out: i32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %in, %404 : f32
          %406 = arith.cmpf une, %405, %405 : f32
          %407 = arith.select %406, %cst_8, %405 : f32
          %408 = arith.cmpf oeq, %407, %cst_2 : f32
          %409 = arith.select %408, %cst_3, %407 : f32
          %410 = arith.cmpf oeq, %409, %cst_4 : f32
          %411 = arith.select %410, %cst_5, %409 : f32
          %412 = math.roundeven %411 : f32
          %413 = arith.cmpf ult, %412, %cst_6 : f32
          %414 = arith.select %413, %cst_6, %412 : f32
          %415 = arith.cmpf ugt, %414, %cst_7 : f32
          %416 = arith.select %415, %cst_7, %414 : f32
          %417 = arith.fptosi %416 : f32 to i8
          %418 = arith.extsi %417 : i8 to i32
          linalg.yield %418 : i32
        } -> tensor<4x256xi32>
        %253 = iree_tensor_ext.dispatch.tensor.load %41, offsets = [0, 15, 0], sizes = [1, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16x256xf32>> -> tensor<256xf32>
        %254 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%253 : tensor<256xf32>) outs(%114 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %in : f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<f32>
        %255 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%253, %254, %54 : tensor<256xf32>, tensor<f32>, tensor<256xf32>) outs(%116 : tensor<256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %out: f32):
          %404 = arith.mulf %in_89, %cst_9 : f32
          %405 = arith.addf %404, %cst_10 : f32
          %406 = math.rsqrt %405 : f32
          %407 = arith.mulf %in, %406 : f32
          %408 = arith.mulf %407, %in_90 : f32
          linalg.yield %408 : f32
        } -> tensor<256xf32>
        %expanded_41 = tensor.expand_shape %255 [[0, 1, 2, 3, 4, 5]] output_shape [1, 1, 1, 128, 2, 1] : tensor<256xf32> into tensor<1x1x1x128x2x1xf32>
        %256 = iree_tensor_ext.dispatch.tensor.load %43, offsets = [15], sizes = [1], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi64>> -> tensor<i64>
        %257:3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%255, %256, %57 : tensor<256xf32>, tensor<i64>, tensor<256xf32>) outs(%116, %116, %118 : tensor<256xf32>, tensor<256xf32>, tensor<256xi8>) {
        ^bb0(%in: f32, %in_89: i64, %in_90: f32, %out: f32, %out_91: f32, %out_92: i8):
          %404 = linalg.index 0 : index
          %405 = arith.index_cast %in_89 : i64 to index
          %extracted = tensor.extract %55[%405, %404] : tensor<512x256xf32>
          %extracted_93 = tensor.extract %56[%405, %404] : tensor<512x256xf32>
          %406 = arith.remsi %404, %c2 : index
          %407 = arith.divsi %404, %c2 : index
          %408 = arith.remsi %407, %c128 : index
          %409 = arith.subi %c1, %406 : index
          %extracted_94 = tensor.extract %expanded_41[%c0, %c0, %c0, %408, %409, %c0] : tensor<1x1x1x128x2x1xf32>
          %410 = arith.negf %extracted_94 : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted_94 : f32
          %413 = arith.mulf %412, %extracted : f32
          %414 = arith.mulf %in, %extracted_93 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_90 : f32
          %417 = arith.cmpf une, %416, %416 : f32
          %418 = arith.select %417, %cst_8, %416 : f32
          %419 = arith.cmpf oeq, %418, %cst_2 : f32
          %420 = arith.select %419, %cst_3, %418 : f32
          %421 = arith.cmpf oeq, %420, %cst_4 : f32
          %422 = arith.select %421, %cst_5, %420 : f32
          %423 = math.roundeven %422 : f32
          %424 = arith.cmpf ult, %423, %cst_6 : f32
          %425 = arith.select %424, %cst_6, %423 : f32
          %426 = arith.cmpf ugt, %425, %cst_7 : f32
          %427 = arith.select %426, %cst_7, %425 : f32
          %428 = arith.fptosi %427 : f32 to i8
          linalg.yield %extracted, %extracted_93, %428 : f32, f32, i8
        } -> (tensor<256xf32>, tensor<256xf32>, tensor<256xi8>)
        %258 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%111, %257#1, %257#0, %58 : tensor<4x256xf32>, tensor<256xf32>, tensor<256xf32>, tensor<4x256xf32>) outs(%61 : tensor<4x256xf32>) {
        ^bb0(%in: f32, %in_89: f32, %in_90: f32, %in_91: f32, %out: f32):
          %404 = linalg.index 0 : index
          %405 = arith.remsi %404, %c4 : index
          %406 = linalg.index 1 : index
          %407 = arith.remsi %406, %c2 : index
          %408 = arith.divsi %406, %c2 : index
          %409 = arith.subi %c1, %407 : index
          %extracted = tensor.extract %expanded_25[%c0, %405, %c0, %408, %409, %c0] : tensor<1x4x1x128x2x1xf32>
          %410 = arith.negf %extracted : f32
          %411 = arith.cmpi eq, %409, %c1 : index
          %412 = arith.select %411, %410, %extracted : f32
          %413 = arith.mulf %412, %in_90 : f32
          %414 = arith.mulf %in, %in_89 : f32
          %415 = arith.addf %414, %413 : f32
          %416 = arith.mulf %415, %in_91 : f32
          linalg.yield %416 : f32
        } -> tensor<4x256xf32>
        %259 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%258 : tensor<4x256xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = math.absf %in : f32
          %405 = arith.maximumf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %260 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%259 : tensor<4xf32>) outs(%62 : tensor<4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %404 = arith.mulf %in, %cst_0 : f32
          linalg.yield %404 : f32
        } -> tensor<4xf32>
        %261 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%258, %260 : tensor<4x256xf32>, tensor<4xf32>) outs(%121 : tensor<4x256xi32>) {
        ^bb0(%in: f32, %in_89: f32, %out: i32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %in, %404 : f32
          %406 = arith.cmpf une, %405, %405 : f32
          %407 = arith.select %406, %cst_8, %405 : f32
          %408 = arith.cmpf oeq, %407, %cst_2 : f32
          %409 = arith.select %408, %cst_3, %407 : f32
          %410 = arith.cmpf oeq, %409, %cst_4 : f32
          %411 = arith.select %410, %cst_5, %409 : f32
          %412 = math.roundeven %411 : f32
          %413 = arith.cmpf ult, %412, %cst_6 : f32
          %414 = arith.select %413, %cst_6, %412 : f32
          %415 = arith.cmpf ugt, %414, %cst_7 : f32
          %416 = arith.select %415, %cst_7, %414 : f32
          %417 = arith.fptosi %416 : f32 to i8
          %418 = arith.extsi %417 : i8 to i32
          linalg.yield %418 : i32
        } -> tensor<4x256xi32>
        %expanded_42 = tensor.expand_shape %126 [[0, 1], [2]] output_shape [1, 4, 256] : tensor<4x256xi32> into tensor<1x4x256xi32>
        %expanded_43 = tensor.expand_shape %125 [[0, 1]] output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
        %262 = tensor.empty(%59) : tensor<1x4x?xf32>
        %263 = tensor.empty(%59) : tensor<1x4x?xi64>
        %264 = tensor.empty(%59) : tensor<1x256x?xi32>
        %265 = iree_tensor_ext.dispatch.tensor.load %48, offsets = [%38#12, 0, 0], sizes = [%59, 1, 256], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<9216x1x256xi8>> -> tensor<?x1x256xi8>
        %266 = linalg.fill ins(%c0_i64 : i64) outs(%263 : tensor<1x4x?xi64>) -> tensor<1x4x?xi64>
        %267 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%265 : tensor<?x1x256xi8>) outs(%264 : tensor<1x256x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %404 = arith.extsi %in : i8 to i32
          linalg.yield %404 : i32
        } -> tensor<1x256x?xi32>
        %268 = linalg.batch_matmul ins(%expanded_42, %267 : tensor<1x4x256xi32>, tensor<1x256x?xi32>) outs(%266 : tensor<1x4x?xi64>) -> tensor<1x4x?xi64>
        %269 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%268, %expanded_43 : tensor<1x4x?xi64>, tensor<1x4xf32>) outs(%262 : tensor<1x4x?xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = arith.trunci %in : i64 to i32
          %405 = arith.sitofp %404 : i32 to f32
          %406 = arith.mulf %405, %in_89 : f32
          %407 = arith.mulf %406, %cst : f32
          linalg.yield %407 : f32
        } -> tensor<1x4x?xf32>
        %extracted_slice = tensor.extract_slice %269[0, 0, 0] [1, 4, %59] [1, 1, 1] : tensor<1x4x?xf32> to tensor<4x?xf32>
        %270 = tensor.empty(%59) : tensor<4x?xi8>
        %271 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%119, %extracted_slice : tensor<i64>, tensor<4x?xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = linalg.index 1 : index
          %405 = arith.index_cast %404 : index to i64
          %406 = arith.cmpi sle, %405, %in : i64
          %407 = arith.select %406, %in_89, %cst_4 : f32
          %408 = arith.maximumf %407, %out : f32
          linalg.yield %408 : f32
        } -> tensor<4xf32>
        %272 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%119, %extracted_slice, %271 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%270 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_89: f32, %in_90: f32, %out: i8):
          %404 = linalg.index 1 : index
          %405 = arith.subf %in_89, %in_90 : f32
          %406 = math.exp %405 : f32
          %407 = arith.index_cast %404 : index to i64
          %408 = arith.cmpi sle, %407, %in : i64
          %409 = arith.select %408, %406, %cst_8 : f32
          %410 = arith.mulf %409, %cst_7 : f32
          %411 = arith.cmpf une, %410, %410 : f32
          %412 = arith.select %411, %cst_8, %410 : f32
          %413 = arith.cmpf oeq, %412, %cst_2 : f32
          %414 = arith.select %413, %cst_3, %412 : f32
          %415 = arith.cmpf oeq, %414, %cst_4 : f32
          %416 = arith.select %415, %cst_5, %414 : f32
          %417 = math.roundeven %416 : f32
          %418 = arith.cmpf ult, %417, %cst_6 : f32
          %419 = arith.select %418, %cst_6, %417 : f32
          %420 = arith.cmpf ugt, %419, %cst_7 : f32
          %421 = arith.select %420, %cst_7, %419 : f32
          %422 = arith.fptosi %421 : f32 to i8
          linalg.yield %422 : i8
        } -> tensor<4x?xi8>
        %273 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%272 : tensor<4x?xi8>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %404 = arith.sitofp %in : i8 to f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %274 = tensor.empty() : tensor<4x16x16xf32>
        %275 = tensor.empty() : tensor<4x16x16xi32>
        %276 = tensor.empty(%60) : tensor<16x?x16xi32>
        %277 = iree_tensor_ext.dispatch.tensor.load %49, offsets = [0, 0, 0], sizes = [16, %60, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x528x16xi8>> -> tensor<16x?x16xi8>
        %278 = tensor.empty(%59) : tensor<4x?xi32>
        %279 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%277 : tensor<16x?x16xi8>) outs(%276 : tensor<16x?x16xi32>) {
        ^bb0(%in: i8, %out: i32):
          %404 = arith.extsi %in : i8 to i32
          linalg.yield %404 : i32
        } -> tensor<16x?x16xi32>
        %280 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%272 : tensor<4x?xi8>) outs(%278 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %404 = arith.extsi %in : i8 to i32
          linalg.yield %404 : i32
        } -> tensor<4x?xi32>
        %281 = linalg.fill ins(%c0_i32 : i32) outs(%275 : tensor<4x16x16xi32>) -> tensor<4x16x16xi32>
        %282 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%280, %279 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%281 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_89: i32, %out: i32):
          %404 = arith.muli %in, %in_89 : i32
          %405 = arith.addi %404, %out : i32
          linalg.yield %405 : i32
        } -> tensor<4x16x16xi32>
        %283 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%282, %273 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%274 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_89: f32, %out: f32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %404, %cst_7 : f32
          %406 = arith.sitofp %in : i32 to f32
          %407 = arith.mulf %406, %405 : f32
          %408 = arith.mulf %407, %36 : f32
          linalg.yield %408 : f32
        } -> tensor<4x16x16xf32>
        %expanded_44 = tensor.expand_shape %135 [[0, 1], [2]] output_shape [1, 4, 256] : tensor<4x256xi32> into tensor<1x4x256xi32>
        %expanded_45 = tensor.expand_shape %134 [[0, 1]] output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
        %284 = linalg.batch_matmul ins(%expanded_44, %267 : tensor<1x4x256xi32>, tensor<1x256x?xi32>) outs(%266 : tensor<1x4x?xi64>) -> tensor<1x4x?xi64>
        %285 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%284, %expanded_45 : tensor<1x4x?xi64>, tensor<1x4xf32>) outs(%262 : tensor<1x4x?xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = arith.trunci %in : i64 to i32
          %405 = arith.sitofp %404 : i32 to f32
          %406 = arith.mulf %405, %in_89 : f32
          %407 = arith.mulf %406, %cst : f32
          linalg.yield %407 : f32
        } -> tensor<1x4x?xf32>
        %extracted_slice_46 = tensor.extract_slice %285[0, 0, 0] [1, 4, %59] [1, 1, 1] : tensor<1x4x?xf32> to tensor<4x?xf32>
        %286 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%130, %extracted_slice_46 : tensor<i64>, tensor<4x?xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = linalg.index 1 : index
          %405 = arith.index_cast %404 : index to i64
          %406 = arith.cmpi sle, %405, %in : i64
          %407 = arith.select %406, %in_89, %cst_4 : f32
          %408 = arith.maximumf %407, %out : f32
          linalg.yield %408 : f32
        } -> tensor<4xf32>
        %287 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%130, %extracted_slice_46, %286 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%270 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_89: f32, %in_90: f32, %out: i8):
          %404 = linalg.index 1 : index
          %405 = arith.subf %in_89, %in_90 : f32
          %406 = math.exp %405 : f32
          %407 = arith.index_cast %404 : index to i64
          %408 = arith.cmpi sle, %407, %in : i64
          %409 = arith.select %408, %406, %cst_8 : f32
          %410 = arith.mulf %409, %cst_7 : f32
          %411 = arith.cmpf une, %410, %410 : f32
          %412 = arith.select %411, %cst_8, %410 : f32
          %413 = arith.cmpf oeq, %412, %cst_2 : f32
          %414 = arith.select %413, %cst_3, %412 : f32
          %415 = arith.cmpf oeq, %414, %cst_4 : f32
          %416 = arith.select %415, %cst_5, %414 : f32
          %417 = math.roundeven %416 : f32
          %418 = arith.cmpf ult, %417, %cst_6 : f32
          %419 = arith.select %418, %cst_6, %417 : f32
          %420 = arith.cmpf ugt, %419, %cst_7 : f32
          %421 = arith.select %420, %cst_7, %419 : f32
          %422 = arith.fptosi %421 : f32 to i8
          linalg.yield %422 : i8
        } -> tensor<4x?xi8>
        %288 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%287 : tensor<4x?xi8>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %404 = arith.sitofp %in : i8 to f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %289 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%287 : tensor<4x?xi8>) outs(%278 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %404 = arith.extsi %in : i8 to i32
          linalg.yield %404 : i32
        } -> tensor<4x?xi32>
        %290 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%289, %279 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%281 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_89: i32, %out: i32):
          %404 = arith.muli %in, %in_89 : i32
          %405 = arith.addi %404, %out : i32
          linalg.yield %405 : i32
        } -> tensor<4x16x16xi32>
        %291 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%290, %288 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%274 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_89: f32, %out: f32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %404, %cst_7 : f32
          %406 = arith.sitofp %in : i32 to f32
          %407 = arith.mulf %406, %405 : f32
          %408 = arith.mulf %407, %36 : f32
          linalg.yield %408 : f32
        } -> tensor<4x16x16xf32>
        %expanded_47 = tensor.expand_shape %144 [[0, 1], [2]] output_shape [1, 4, 256] : tensor<4x256xi32> into tensor<1x4x256xi32>
        %expanded_48 = tensor.expand_shape %143 [[0, 1]] output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
        %292 = linalg.batch_matmul ins(%expanded_47, %267 : tensor<1x4x256xi32>, tensor<1x256x?xi32>) outs(%266 : tensor<1x4x?xi64>) -> tensor<1x4x?xi64>
        %293 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%292, %expanded_48 : tensor<1x4x?xi64>, tensor<1x4xf32>) outs(%262 : tensor<1x4x?xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = arith.trunci %in : i64 to i32
          %405 = arith.sitofp %404 : i32 to f32
          %406 = arith.mulf %405, %in_89 : f32
          %407 = arith.mulf %406, %cst : f32
          linalg.yield %407 : f32
        } -> tensor<1x4x?xf32>
        %extracted_slice_49 = tensor.extract_slice %293[0, 0, 0] [1, 4, %59] [1, 1, 1] : tensor<1x4x?xf32> to tensor<4x?xf32>
        %294 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%139, %extracted_slice_49 : tensor<i64>, tensor<4x?xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = linalg.index 1 : index
          %405 = arith.index_cast %404 : index to i64
          %406 = arith.cmpi sle, %405, %in : i64
          %407 = arith.select %406, %in_89, %cst_4 : f32
          %408 = arith.maximumf %407, %out : f32
          linalg.yield %408 : f32
        } -> tensor<4xf32>
        %295 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%139, %extracted_slice_49, %294 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%270 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_89: f32, %in_90: f32, %out: i8):
          %404 = linalg.index 1 : index
          %405 = arith.subf %in_89, %in_90 : f32
          %406 = math.exp %405 : f32
          %407 = arith.index_cast %404 : index to i64
          %408 = arith.cmpi sle, %407, %in : i64
          %409 = arith.select %408, %406, %cst_8 : f32
          %410 = arith.mulf %409, %cst_7 : f32
          %411 = arith.cmpf une, %410, %410 : f32
          %412 = arith.select %411, %cst_8, %410 : f32
          %413 = arith.cmpf oeq, %412, %cst_2 : f32
          %414 = arith.select %413, %cst_3, %412 : f32
          %415 = arith.cmpf oeq, %414, %cst_4 : f32
          %416 = arith.select %415, %cst_5, %414 : f32
          %417 = math.roundeven %416 : f32
          %418 = arith.cmpf ult, %417, %cst_6 : f32
          %419 = arith.select %418, %cst_6, %417 : f32
          %420 = arith.cmpf ugt, %419, %cst_7 : f32
          %421 = arith.select %420, %cst_7, %419 : f32
          %422 = arith.fptosi %421 : f32 to i8
          linalg.yield %422 : i8
        } -> tensor<4x?xi8>
        %296 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%295 : tensor<4x?xi8>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %404 = arith.sitofp %in : i8 to f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %297 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%295 : tensor<4x?xi8>) outs(%278 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %404 = arith.extsi %in : i8 to i32
          linalg.yield %404 : i32
        } -> tensor<4x?xi32>
        %298 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%297, %279 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%281 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_89: i32, %out: i32):
          %404 = arith.muli %in, %in_89 : i32
          %405 = arith.addi %404, %out : i32
          linalg.yield %405 : i32
        } -> tensor<4x16x16xi32>
        %299 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%298, %296 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%274 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_89: f32, %out: f32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %404, %cst_7 : f32
          %406 = arith.sitofp %in : i32 to f32
          %407 = arith.mulf %406, %405 : f32
          %408 = arith.mulf %407, %36 : f32
          linalg.yield %408 : f32
        } -> tensor<4x16x16xf32>
        %expanded_50 = tensor.expand_shape %153 [[0, 1], [2]] output_shape [1, 4, 256] : tensor<4x256xi32> into tensor<1x4x256xi32>
        %expanded_51 = tensor.expand_shape %152 [[0, 1]] output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
        %300 = linalg.batch_matmul ins(%expanded_50, %267 : tensor<1x4x256xi32>, tensor<1x256x?xi32>) outs(%266 : tensor<1x4x?xi64>) -> tensor<1x4x?xi64>
        %301 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%300, %expanded_51 : tensor<1x4x?xi64>, tensor<1x4xf32>) outs(%262 : tensor<1x4x?xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = arith.trunci %in : i64 to i32
          %405 = arith.sitofp %404 : i32 to f32
          %406 = arith.mulf %405, %in_89 : f32
          %407 = arith.mulf %406, %cst : f32
          linalg.yield %407 : f32
        } -> tensor<1x4x?xf32>
        %extracted_slice_52 = tensor.extract_slice %301[0, 0, 0] [1, 4, %59] [1, 1, 1] : tensor<1x4x?xf32> to tensor<4x?xf32>
        %302 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%148, %extracted_slice_52 : tensor<i64>, tensor<4x?xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = linalg.index 1 : index
          %405 = arith.index_cast %404 : index to i64
          %406 = arith.cmpi sle, %405, %in : i64
          %407 = arith.select %406, %in_89, %cst_4 : f32
          %408 = arith.maximumf %407, %out : f32
          linalg.yield %408 : f32
        } -> tensor<4xf32>
        %303 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%148, %extracted_slice_52, %302 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%270 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_89: f32, %in_90: f32, %out: i8):
          %404 = linalg.index 1 : index
          %405 = arith.subf %in_89, %in_90 : f32
          %406 = math.exp %405 : f32
          %407 = arith.index_cast %404 : index to i64
          %408 = arith.cmpi sle, %407, %in : i64
          %409 = arith.select %408, %406, %cst_8 : f32
          %410 = arith.mulf %409, %cst_7 : f32
          %411 = arith.cmpf une, %410, %410 : f32
          %412 = arith.select %411, %cst_8, %410 : f32
          %413 = arith.cmpf oeq, %412, %cst_2 : f32
          %414 = arith.select %413, %cst_3, %412 : f32
          %415 = arith.cmpf oeq, %414, %cst_4 : f32
          %416 = arith.select %415, %cst_5, %414 : f32
          %417 = math.roundeven %416 : f32
          %418 = arith.cmpf ult, %417, %cst_6 : f32
          %419 = arith.select %418, %cst_6, %417 : f32
          %420 = arith.cmpf ugt, %419, %cst_7 : f32
          %421 = arith.select %420, %cst_7, %419 : f32
          %422 = arith.fptosi %421 : f32 to i8
          linalg.yield %422 : i8
        } -> tensor<4x?xi8>
        %304 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%303 : tensor<4x?xi8>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %404 = arith.sitofp %in : i8 to f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %305 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%303 : tensor<4x?xi8>) outs(%278 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %404 = arith.extsi %in : i8 to i32
          linalg.yield %404 : i32
        } -> tensor<4x?xi32>
        %306 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%305, %279 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%281 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_89: i32, %out: i32):
          %404 = arith.muli %in, %in_89 : i32
          %405 = arith.addi %404, %out : i32
          linalg.yield %405 : i32
        } -> tensor<4x16x16xi32>
        %307 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%306, %304 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%274 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_89: f32, %out: f32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %404, %cst_7 : f32
          %406 = arith.sitofp %in : i32 to f32
          %407 = arith.mulf %406, %405 : f32
          %408 = arith.mulf %407, %36 : f32
          linalg.yield %408 : f32
        } -> tensor<4x16x16xf32>
        %expanded_53 = tensor.expand_shape %162 [[0, 1], [2]] output_shape [1, 4, 256] : tensor<4x256xi32> into tensor<1x4x256xi32>
        %expanded_54 = tensor.expand_shape %161 [[0, 1]] output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
        %308 = linalg.batch_matmul ins(%expanded_53, %267 : tensor<1x4x256xi32>, tensor<1x256x?xi32>) outs(%266 : tensor<1x4x?xi64>) -> tensor<1x4x?xi64>
        %309 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%308, %expanded_54 : tensor<1x4x?xi64>, tensor<1x4xf32>) outs(%262 : tensor<1x4x?xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = arith.trunci %in : i64 to i32
          %405 = arith.sitofp %404 : i32 to f32
          %406 = arith.mulf %405, %in_89 : f32
          %407 = arith.mulf %406, %cst : f32
          linalg.yield %407 : f32
        } -> tensor<1x4x?xf32>
        %extracted_slice_55 = tensor.extract_slice %309[0, 0, 0] [1, 4, %59] [1, 1, 1] : tensor<1x4x?xf32> to tensor<4x?xf32>
        %310 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%157, %extracted_slice_55 : tensor<i64>, tensor<4x?xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = linalg.index 1 : index
          %405 = arith.index_cast %404 : index to i64
          %406 = arith.cmpi sle, %405, %in : i64
          %407 = arith.select %406, %in_89, %cst_4 : f32
          %408 = arith.maximumf %407, %out : f32
          linalg.yield %408 : f32
        } -> tensor<4xf32>
        %311 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%157, %extracted_slice_55, %310 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%270 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_89: f32, %in_90: f32, %out: i8):
          %404 = linalg.index 1 : index
          %405 = arith.subf %in_89, %in_90 : f32
          %406 = math.exp %405 : f32
          %407 = arith.index_cast %404 : index to i64
          %408 = arith.cmpi sle, %407, %in : i64
          %409 = arith.select %408, %406, %cst_8 : f32
          %410 = arith.mulf %409, %cst_7 : f32
          %411 = arith.cmpf une, %410, %410 : f32
          %412 = arith.select %411, %cst_8, %410 : f32
          %413 = arith.cmpf oeq, %412, %cst_2 : f32
          %414 = arith.select %413, %cst_3, %412 : f32
          %415 = arith.cmpf oeq, %414, %cst_4 : f32
          %416 = arith.select %415, %cst_5, %414 : f32
          %417 = math.roundeven %416 : f32
          %418 = arith.cmpf ult, %417, %cst_6 : f32
          %419 = arith.select %418, %cst_6, %417 : f32
          %420 = arith.cmpf ugt, %419, %cst_7 : f32
          %421 = arith.select %420, %cst_7, %419 : f32
          %422 = arith.fptosi %421 : f32 to i8
          linalg.yield %422 : i8
        } -> tensor<4x?xi8>
        %312 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%311 : tensor<4x?xi8>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %404 = arith.sitofp %in : i8 to f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %313 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%311 : tensor<4x?xi8>) outs(%278 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %404 = arith.extsi %in : i8 to i32
          linalg.yield %404 : i32
        } -> tensor<4x?xi32>
        %314 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%313, %279 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%281 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_89: i32, %out: i32):
          %404 = arith.muli %in, %in_89 : i32
          %405 = arith.addi %404, %out : i32
          linalg.yield %405 : i32
        } -> tensor<4x16x16xi32>
        %315 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%314, %312 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%274 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_89: f32, %out: f32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %404, %cst_7 : f32
          %406 = arith.sitofp %in : i32 to f32
          %407 = arith.mulf %406, %405 : f32
          %408 = arith.mulf %407, %36 : f32
          linalg.yield %408 : f32
        } -> tensor<4x16x16xf32>
        %expanded_56 = tensor.expand_shape %171 [[0, 1], [2]] output_shape [1, 4, 256] : tensor<4x256xi32> into tensor<1x4x256xi32>
        %expanded_57 = tensor.expand_shape %170 [[0, 1]] output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
        %316 = linalg.batch_matmul ins(%expanded_56, %267 : tensor<1x4x256xi32>, tensor<1x256x?xi32>) outs(%266 : tensor<1x4x?xi64>) -> tensor<1x4x?xi64>
        %317 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%316, %expanded_57 : tensor<1x4x?xi64>, tensor<1x4xf32>) outs(%262 : tensor<1x4x?xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = arith.trunci %in : i64 to i32
          %405 = arith.sitofp %404 : i32 to f32
          %406 = arith.mulf %405, %in_89 : f32
          %407 = arith.mulf %406, %cst : f32
          linalg.yield %407 : f32
        } -> tensor<1x4x?xf32>
        %extracted_slice_58 = tensor.extract_slice %317[0, 0, 0] [1, 4, %59] [1, 1, 1] : tensor<1x4x?xf32> to tensor<4x?xf32>
        %318 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%166, %extracted_slice_58 : tensor<i64>, tensor<4x?xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = linalg.index 1 : index
          %405 = arith.index_cast %404 : index to i64
          %406 = arith.cmpi sle, %405, %in : i64
          %407 = arith.select %406, %in_89, %cst_4 : f32
          %408 = arith.maximumf %407, %out : f32
          linalg.yield %408 : f32
        } -> tensor<4xf32>
        %319 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%166, %extracted_slice_58, %318 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%270 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_89: f32, %in_90: f32, %out: i8):
          %404 = linalg.index 1 : index
          %405 = arith.subf %in_89, %in_90 : f32
          %406 = math.exp %405 : f32
          %407 = arith.index_cast %404 : index to i64
          %408 = arith.cmpi sle, %407, %in : i64
          %409 = arith.select %408, %406, %cst_8 : f32
          %410 = arith.mulf %409, %cst_7 : f32
          %411 = arith.cmpf une, %410, %410 : f32
          %412 = arith.select %411, %cst_8, %410 : f32
          %413 = arith.cmpf oeq, %412, %cst_2 : f32
          %414 = arith.select %413, %cst_3, %412 : f32
          %415 = arith.cmpf oeq, %414, %cst_4 : f32
          %416 = arith.select %415, %cst_5, %414 : f32
          %417 = math.roundeven %416 : f32
          %418 = arith.cmpf ult, %417, %cst_6 : f32
          %419 = arith.select %418, %cst_6, %417 : f32
          %420 = arith.cmpf ugt, %419, %cst_7 : f32
          %421 = arith.select %420, %cst_7, %419 : f32
          %422 = arith.fptosi %421 : f32 to i8
          linalg.yield %422 : i8
        } -> tensor<4x?xi8>
        %320 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%319 : tensor<4x?xi8>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %404 = arith.sitofp %in : i8 to f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %321 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%319 : tensor<4x?xi8>) outs(%278 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %404 = arith.extsi %in : i8 to i32
          linalg.yield %404 : i32
        } -> tensor<4x?xi32>
        %322 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%321, %279 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%281 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_89: i32, %out: i32):
          %404 = arith.muli %in, %in_89 : i32
          %405 = arith.addi %404, %out : i32
          linalg.yield %405 : i32
        } -> tensor<4x16x16xi32>
        %323 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%322, %320 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%274 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_89: f32, %out: f32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %404, %cst_7 : f32
          %406 = arith.sitofp %in : i32 to f32
          %407 = arith.mulf %406, %405 : f32
          %408 = arith.mulf %407, %36 : f32
          linalg.yield %408 : f32
        } -> tensor<4x16x16xf32>
        %expanded_59 = tensor.expand_shape %180 [[0, 1], [2]] output_shape [1, 4, 256] : tensor<4x256xi32> into tensor<1x4x256xi32>
        %expanded_60 = tensor.expand_shape %179 [[0, 1]] output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
        %324 = linalg.batch_matmul ins(%expanded_59, %267 : tensor<1x4x256xi32>, tensor<1x256x?xi32>) outs(%266 : tensor<1x4x?xi64>) -> tensor<1x4x?xi64>
        %325 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%324, %expanded_60 : tensor<1x4x?xi64>, tensor<1x4xf32>) outs(%262 : tensor<1x4x?xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = arith.trunci %in : i64 to i32
          %405 = arith.sitofp %404 : i32 to f32
          %406 = arith.mulf %405, %in_89 : f32
          %407 = arith.mulf %406, %cst : f32
          linalg.yield %407 : f32
        } -> tensor<1x4x?xf32>
        %extracted_slice_61 = tensor.extract_slice %325[0, 0, 0] [1, 4, %59] [1, 1, 1] : tensor<1x4x?xf32> to tensor<4x?xf32>
        %326 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%175, %extracted_slice_61 : tensor<i64>, tensor<4x?xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = linalg.index 1 : index
          %405 = arith.index_cast %404 : index to i64
          %406 = arith.cmpi sle, %405, %in : i64
          %407 = arith.select %406, %in_89, %cst_4 : f32
          %408 = arith.maximumf %407, %out : f32
          linalg.yield %408 : f32
        } -> tensor<4xf32>
        %327 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%175, %extracted_slice_61, %326 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%270 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_89: f32, %in_90: f32, %out: i8):
          %404 = linalg.index 1 : index
          %405 = arith.subf %in_89, %in_90 : f32
          %406 = math.exp %405 : f32
          %407 = arith.index_cast %404 : index to i64
          %408 = arith.cmpi sle, %407, %in : i64
          %409 = arith.select %408, %406, %cst_8 : f32
          %410 = arith.mulf %409, %cst_7 : f32
          %411 = arith.cmpf une, %410, %410 : f32
          %412 = arith.select %411, %cst_8, %410 : f32
          %413 = arith.cmpf oeq, %412, %cst_2 : f32
          %414 = arith.select %413, %cst_3, %412 : f32
          %415 = arith.cmpf oeq, %414, %cst_4 : f32
          %416 = arith.select %415, %cst_5, %414 : f32
          %417 = math.roundeven %416 : f32
          %418 = arith.cmpf ult, %417, %cst_6 : f32
          %419 = arith.select %418, %cst_6, %417 : f32
          %420 = arith.cmpf ugt, %419, %cst_7 : f32
          %421 = arith.select %420, %cst_7, %419 : f32
          %422 = arith.fptosi %421 : f32 to i8
          linalg.yield %422 : i8
        } -> tensor<4x?xi8>
        %328 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%327 : tensor<4x?xi8>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %404 = arith.sitofp %in : i8 to f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %329 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%327 : tensor<4x?xi8>) outs(%278 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %404 = arith.extsi %in : i8 to i32
          linalg.yield %404 : i32
        } -> tensor<4x?xi32>
        %330 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%329, %279 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%281 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_89: i32, %out: i32):
          %404 = arith.muli %in, %in_89 : i32
          %405 = arith.addi %404, %out : i32
          linalg.yield %405 : i32
        } -> tensor<4x16x16xi32>
        %331 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%330, %328 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%274 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_89: f32, %out: f32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %404, %cst_7 : f32
          %406 = arith.sitofp %in : i32 to f32
          %407 = arith.mulf %406, %405 : f32
          %408 = arith.mulf %407, %36 : f32
          linalg.yield %408 : f32
        } -> tensor<4x16x16xf32>
        %expanded_62 = tensor.expand_shape %189 [[0, 1], [2]] output_shape [1, 4, 256] : tensor<4x256xi32> into tensor<1x4x256xi32>
        %expanded_63 = tensor.expand_shape %188 [[0, 1]] output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
        %332 = linalg.batch_matmul ins(%expanded_62, %267 : tensor<1x4x256xi32>, tensor<1x256x?xi32>) outs(%266 : tensor<1x4x?xi64>) -> tensor<1x4x?xi64>
        %333 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%332, %expanded_63 : tensor<1x4x?xi64>, tensor<1x4xf32>) outs(%262 : tensor<1x4x?xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = arith.trunci %in : i64 to i32
          %405 = arith.sitofp %404 : i32 to f32
          %406 = arith.mulf %405, %in_89 : f32
          %407 = arith.mulf %406, %cst : f32
          linalg.yield %407 : f32
        } -> tensor<1x4x?xf32>
        %extracted_slice_64 = tensor.extract_slice %333[0, 0, 0] [1, 4, %59] [1, 1, 1] : tensor<1x4x?xf32> to tensor<4x?xf32>
        %334 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%184, %extracted_slice_64 : tensor<i64>, tensor<4x?xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = linalg.index 1 : index
          %405 = arith.index_cast %404 : index to i64
          %406 = arith.cmpi sle, %405, %in : i64
          %407 = arith.select %406, %in_89, %cst_4 : f32
          %408 = arith.maximumf %407, %out : f32
          linalg.yield %408 : f32
        } -> tensor<4xf32>
        %335 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%184, %extracted_slice_64, %334 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%270 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_89: f32, %in_90: f32, %out: i8):
          %404 = linalg.index 1 : index
          %405 = arith.subf %in_89, %in_90 : f32
          %406 = math.exp %405 : f32
          %407 = arith.index_cast %404 : index to i64
          %408 = arith.cmpi sle, %407, %in : i64
          %409 = arith.select %408, %406, %cst_8 : f32
          %410 = arith.mulf %409, %cst_7 : f32
          %411 = arith.cmpf une, %410, %410 : f32
          %412 = arith.select %411, %cst_8, %410 : f32
          %413 = arith.cmpf oeq, %412, %cst_2 : f32
          %414 = arith.select %413, %cst_3, %412 : f32
          %415 = arith.cmpf oeq, %414, %cst_4 : f32
          %416 = arith.select %415, %cst_5, %414 : f32
          %417 = math.roundeven %416 : f32
          %418 = arith.cmpf ult, %417, %cst_6 : f32
          %419 = arith.select %418, %cst_6, %417 : f32
          %420 = arith.cmpf ugt, %419, %cst_7 : f32
          %421 = arith.select %420, %cst_7, %419 : f32
          %422 = arith.fptosi %421 : f32 to i8
          linalg.yield %422 : i8
        } -> tensor<4x?xi8>
        %336 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%335 : tensor<4x?xi8>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %404 = arith.sitofp %in : i8 to f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %337 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%335 : tensor<4x?xi8>) outs(%278 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %404 = arith.extsi %in : i8 to i32
          linalg.yield %404 : i32
        } -> tensor<4x?xi32>
        %338 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%337, %279 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%281 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_89: i32, %out: i32):
          %404 = arith.muli %in, %in_89 : i32
          %405 = arith.addi %404, %out : i32
          linalg.yield %405 : i32
        } -> tensor<4x16x16xi32>
        %339 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%338, %336 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%274 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_89: f32, %out: f32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %404, %cst_7 : f32
          %406 = arith.sitofp %in : i32 to f32
          %407 = arith.mulf %406, %405 : f32
          %408 = arith.mulf %407, %36 : f32
          linalg.yield %408 : f32
        } -> tensor<4x16x16xf32>
        %expanded_65 = tensor.expand_shape %198 [[0, 1], [2]] output_shape [1, 4, 256] : tensor<4x256xi32> into tensor<1x4x256xi32>
        %expanded_66 = tensor.expand_shape %197 [[0, 1]] output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
        %340 = linalg.batch_matmul ins(%expanded_65, %267 : tensor<1x4x256xi32>, tensor<1x256x?xi32>) outs(%266 : tensor<1x4x?xi64>) -> tensor<1x4x?xi64>
        %341 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%340, %expanded_66 : tensor<1x4x?xi64>, tensor<1x4xf32>) outs(%262 : tensor<1x4x?xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = arith.trunci %in : i64 to i32
          %405 = arith.sitofp %404 : i32 to f32
          %406 = arith.mulf %405, %in_89 : f32
          %407 = arith.mulf %406, %cst : f32
          linalg.yield %407 : f32
        } -> tensor<1x4x?xf32>
        %extracted_slice_67 = tensor.extract_slice %341[0, 0, 0] [1, 4, %59] [1, 1, 1] : tensor<1x4x?xf32> to tensor<4x?xf32>
        %342 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%193, %extracted_slice_67 : tensor<i64>, tensor<4x?xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = linalg.index 1 : index
          %405 = arith.index_cast %404 : index to i64
          %406 = arith.cmpi sle, %405, %in : i64
          %407 = arith.select %406, %in_89, %cst_4 : f32
          %408 = arith.maximumf %407, %out : f32
          linalg.yield %408 : f32
        } -> tensor<4xf32>
        %343 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%193, %extracted_slice_67, %342 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%270 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_89: f32, %in_90: f32, %out: i8):
          %404 = linalg.index 1 : index
          %405 = arith.subf %in_89, %in_90 : f32
          %406 = math.exp %405 : f32
          %407 = arith.index_cast %404 : index to i64
          %408 = arith.cmpi sle, %407, %in : i64
          %409 = arith.select %408, %406, %cst_8 : f32
          %410 = arith.mulf %409, %cst_7 : f32
          %411 = arith.cmpf une, %410, %410 : f32
          %412 = arith.select %411, %cst_8, %410 : f32
          %413 = arith.cmpf oeq, %412, %cst_2 : f32
          %414 = arith.select %413, %cst_3, %412 : f32
          %415 = arith.cmpf oeq, %414, %cst_4 : f32
          %416 = arith.select %415, %cst_5, %414 : f32
          %417 = math.roundeven %416 : f32
          %418 = arith.cmpf ult, %417, %cst_6 : f32
          %419 = arith.select %418, %cst_6, %417 : f32
          %420 = arith.cmpf ugt, %419, %cst_7 : f32
          %421 = arith.select %420, %cst_7, %419 : f32
          %422 = arith.fptosi %421 : f32 to i8
          linalg.yield %422 : i8
        } -> tensor<4x?xi8>
        %344 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%343 : tensor<4x?xi8>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %404 = arith.sitofp %in : i8 to f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %345 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%343 : tensor<4x?xi8>) outs(%278 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %404 = arith.extsi %in : i8 to i32
          linalg.yield %404 : i32
        } -> tensor<4x?xi32>
        %346 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%345, %279 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%281 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_89: i32, %out: i32):
          %404 = arith.muli %in, %in_89 : i32
          %405 = arith.addi %404, %out : i32
          linalg.yield %405 : i32
        } -> tensor<4x16x16xi32>
        %347 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%346, %344 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%274 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_89: f32, %out: f32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %404, %cst_7 : f32
          %406 = arith.sitofp %in : i32 to f32
          %407 = arith.mulf %406, %405 : f32
          %408 = arith.mulf %407, %36 : f32
          linalg.yield %408 : f32
        } -> tensor<4x16x16xf32>
        %expanded_68 = tensor.expand_shape %207 [[0, 1], [2]] output_shape [1, 4, 256] : tensor<4x256xi32> into tensor<1x4x256xi32>
        %expanded_69 = tensor.expand_shape %206 [[0, 1]] output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
        %348 = linalg.batch_matmul ins(%expanded_68, %267 : tensor<1x4x256xi32>, tensor<1x256x?xi32>) outs(%266 : tensor<1x4x?xi64>) -> tensor<1x4x?xi64>
        %349 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%348, %expanded_69 : tensor<1x4x?xi64>, tensor<1x4xf32>) outs(%262 : tensor<1x4x?xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = arith.trunci %in : i64 to i32
          %405 = arith.sitofp %404 : i32 to f32
          %406 = arith.mulf %405, %in_89 : f32
          %407 = arith.mulf %406, %cst : f32
          linalg.yield %407 : f32
        } -> tensor<1x4x?xf32>
        %extracted_slice_70 = tensor.extract_slice %349[0, 0, 0] [1, 4, %59] [1, 1, 1] : tensor<1x4x?xf32> to tensor<4x?xf32>
        %350 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%202, %extracted_slice_70 : tensor<i64>, tensor<4x?xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = linalg.index 1 : index
          %405 = arith.index_cast %404 : index to i64
          %406 = arith.cmpi sle, %405, %in : i64
          %407 = arith.select %406, %in_89, %cst_4 : f32
          %408 = arith.maximumf %407, %out : f32
          linalg.yield %408 : f32
        } -> tensor<4xf32>
        %351 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%202, %extracted_slice_70, %350 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%270 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_89: f32, %in_90: f32, %out: i8):
          %404 = linalg.index 1 : index
          %405 = arith.subf %in_89, %in_90 : f32
          %406 = math.exp %405 : f32
          %407 = arith.index_cast %404 : index to i64
          %408 = arith.cmpi sle, %407, %in : i64
          %409 = arith.select %408, %406, %cst_8 : f32
          %410 = arith.mulf %409, %cst_7 : f32
          %411 = arith.cmpf une, %410, %410 : f32
          %412 = arith.select %411, %cst_8, %410 : f32
          %413 = arith.cmpf oeq, %412, %cst_2 : f32
          %414 = arith.select %413, %cst_3, %412 : f32
          %415 = arith.cmpf oeq, %414, %cst_4 : f32
          %416 = arith.select %415, %cst_5, %414 : f32
          %417 = math.roundeven %416 : f32
          %418 = arith.cmpf ult, %417, %cst_6 : f32
          %419 = arith.select %418, %cst_6, %417 : f32
          %420 = arith.cmpf ugt, %419, %cst_7 : f32
          %421 = arith.select %420, %cst_7, %419 : f32
          %422 = arith.fptosi %421 : f32 to i8
          linalg.yield %422 : i8
        } -> tensor<4x?xi8>
        %352 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%351 : tensor<4x?xi8>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %404 = arith.sitofp %in : i8 to f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %353 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%351 : tensor<4x?xi8>) outs(%278 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %404 = arith.extsi %in : i8 to i32
          linalg.yield %404 : i32
        } -> tensor<4x?xi32>
        %354 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%353, %279 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%281 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_89: i32, %out: i32):
          %404 = arith.muli %in, %in_89 : i32
          %405 = arith.addi %404, %out : i32
          linalg.yield %405 : i32
        } -> tensor<4x16x16xi32>
        %355 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%354, %352 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%274 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_89: f32, %out: f32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %404, %cst_7 : f32
          %406 = arith.sitofp %in : i32 to f32
          %407 = arith.mulf %406, %405 : f32
          %408 = arith.mulf %407, %36 : f32
          linalg.yield %408 : f32
        } -> tensor<4x16x16xf32>
        %expanded_71 = tensor.expand_shape %216 [[0, 1], [2]] output_shape [1, 4, 256] : tensor<4x256xi32> into tensor<1x4x256xi32>
        %expanded_72 = tensor.expand_shape %215 [[0, 1]] output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
        %356 = linalg.batch_matmul ins(%expanded_71, %267 : tensor<1x4x256xi32>, tensor<1x256x?xi32>) outs(%266 : tensor<1x4x?xi64>) -> tensor<1x4x?xi64>
        %357 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%356, %expanded_72 : tensor<1x4x?xi64>, tensor<1x4xf32>) outs(%262 : tensor<1x4x?xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = arith.trunci %in : i64 to i32
          %405 = arith.sitofp %404 : i32 to f32
          %406 = arith.mulf %405, %in_89 : f32
          %407 = arith.mulf %406, %cst : f32
          linalg.yield %407 : f32
        } -> tensor<1x4x?xf32>
        %extracted_slice_73 = tensor.extract_slice %357[0, 0, 0] [1, 4, %59] [1, 1, 1] : tensor<1x4x?xf32> to tensor<4x?xf32>
        %358 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%211, %extracted_slice_73 : tensor<i64>, tensor<4x?xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = linalg.index 1 : index
          %405 = arith.index_cast %404 : index to i64
          %406 = arith.cmpi sle, %405, %in : i64
          %407 = arith.select %406, %in_89, %cst_4 : f32
          %408 = arith.maximumf %407, %out : f32
          linalg.yield %408 : f32
        } -> tensor<4xf32>
        %359 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%211, %extracted_slice_73, %358 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%270 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_89: f32, %in_90: f32, %out: i8):
          %404 = linalg.index 1 : index
          %405 = arith.subf %in_89, %in_90 : f32
          %406 = math.exp %405 : f32
          %407 = arith.index_cast %404 : index to i64
          %408 = arith.cmpi sle, %407, %in : i64
          %409 = arith.select %408, %406, %cst_8 : f32
          %410 = arith.mulf %409, %cst_7 : f32
          %411 = arith.cmpf une, %410, %410 : f32
          %412 = arith.select %411, %cst_8, %410 : f32
          %413 = arith.cmpf oeq, %412, %cst_2 : f32
          %414 = arith.select %413, %cst_3, %412 : f32
          %415 = arith.cmpf oeq, %414, %cst_4 : f32
          %416 = arith.select %415, %cst_5, %414 : f32
          %417 = math.roundeven %416 : f32
          %418 = arith.cmpf ult, %417, %cst_6 : f32
          %419 = arith.select %418, %cst_6, %417 : f32
          %420 = arith.cmpf ugt, %419, %cst_7 : f32
          %421 = arith.select %420, %cst_7, %419 : f32
          %422 = arith.fptosi %421 : f32 to i8
          linalg.yield %422 : i8
        } -> tensor<4x?xi8>
        %360 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%359 : tensor<4x?xi8>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %404 = arith.sitofp %in : i8 to f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %361 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%359 : tensor<4x?xi8>) outs(%278 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %404 = arith.extsi %in : i8 to i32
          linalg.yield %404 : i32
        } -> tensor<4x?xi32>
        %362 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%361, %279 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%281 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_89: i32, %out: i32):
          %404 = arith.muli %in, %in_89 : i32
          %405 = arith.addi %404, %out : i32
          linalg.yield %405 : i32
        } -> tensor<4x16x16xi32>
        %363 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%362, %360 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%274 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_89: f32, %out: f32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %404, %cst_7 : f32
          %406 = arith.sitofp %in : i32 to f32
          %407 = arith.mulf %406, %405 : f32
          %408 = arith.mulf %407, %36 : f32
          linalg.yield %408 : f32
        } -> tensor<4x16x16xf32>
        %expanded_74 = tensor.expand_shape %225 [[0, 1], [2]] output_shape [1, 4, 256] : tensor<4x256xi32> into tensor<1x4x256xi32>
        %expanded_75 = tensor.expand_shape %224 [[0, 1]] output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
        %364 = linalg.batch_matmul ins(%expanded_74, %267 : tensor<1x4x256xi32>, tensor<1x256x?xi32>) outs(%266 : tensor<1x4x?xi64>) -> tensor<1x4x?xi64>
        %365 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%364, %expanded_75 : tensor<1x4x?xi64>, tensor<1x4xf32>) outs(%262 : tensor<1x4x?xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = arith.trunci %in : i64 to i32
          %405 = arith.sitofp %404 : i32 to f32
          %406 = arith.mulf %405, %in_89 : f32
          %407 = arith.mulf %406, %cst : f32
          linalg.yield %407 : f32
        } -> tensor<1x4x?xf32>
        %extracted_slice_76 = tensor.extract_slice %365[0, 0, 0] [1, 4, %59] [1, 1, 1] : tensor<1x4x?xf32> to tensor<4x?xf32>
        %366 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%220, %extracted_slice_76 : tensor<i64>, tensor<4x?xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = linalg.index 1 : index
          %405 = arith.index_cast %404 : index to i64
          %406 = arith.cmpi sle, %405, %in : i64
          %407 = arith.select %406, %in_89, %cst_4 : f32
          %408 = arith.maximumf %407, %out : f32
          linalg.yield %408 : f32
        } -> tensor<4xf32>
        %367 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%220, %extracted_slice_76, %366 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%270 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_89: f32, %in_90: f32, %out: i8):
          %404 = linalg.index 1 : index
          %405 = arith.subf %in_89, %in_90 : f32
          %406 = math.exp %405 : f32
          %407 = arith.index_cast %404 : index to i64
          %408 = arith.cmpi sle, %407, %in : i64
          %409 = arith.select %408, %406, %cst_8 : f32
          %410 = arith.mulf %409, %cst_7 : f32
          %411 = arith.cmpf une, %410, %410 : f32
          %412 = arith.select %411, %cst_8, %410 : f32
          %413 = arith.cmpf oeq, %412, %cst_2 : f32
          %414 = arith.select %413, %cst_3, %412 : f32
          %415 = arith.cmpf oeq, %414, %cst_4 : f32
          %416 = arith.select %415, %cst_5, %414 : f32
          %417 = math.roundeven %416 : f32
          %418 = arith.cmpf ult, %417, %cst_6 : f32
          %419 = arith.select %418, %cst_6, %417 : f32
          %420 = arith.cmpf ugt, %419, %cst_7 : f32
          %421 = arith.select %420, %cst_7, %419 : f32
          %422 = arith.fptosi %421 : f32 to i8
          linalg.yield %422 : i8
        } -> tensor<4x?xi8>
        %368 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%367 : tensor<4x?xi8>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %404 = arith.sitofp %in : i8 to f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %369 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%367 : tensor<4x?xi8>) outs(%278 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %404 = arith.extsi %in : i8 to i32
          linalg.yield %404 : i32
        } -> tensor<4x?xi32>
        %370 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%369, %279 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%281 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_89: i32, %out: i32):
          %404 = arith.muli %in, %in_89 : i32
          %405 = arith.addi %404, %out : i32
          linalg.yield %405 : i32
        } -> tensor<4x16x16xi32>
        %371 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%370, %368 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%274 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_89: f32, %out: f32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %404, %cst_7 : f32
          %406 = arith.sitofp %in : i32 to f32
          %407 = arith.mulf %406, %405 : f32
          %408 = arith.mulf %407, %36 : f32
          linalg.yield %408 : f32
        } -> tensor<4x16x16xf32>
        %expanded_77 = tensor.expand_shape %234 [[0, 1], [2]] output_shape [1, 4, 256] : tensor<4x256xi32> into tensor<1x4x256xi32>
        %expanded_78 = tensor.expand_shape %233 [[0, 1]] output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
        %372 = linalg.batch_matmul ins(%expanded_77, %267 : tensor<1x4x256xi32>, tensor<1x256x?xi32>) outs(%266 : tensor<1x4x?xi64>) -> tensor<1x4x?xi64>
        %373 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%372, %expanded_78 : tensor<1x4x?xi64>, tensor<1x4xf32>) outs(%262 : tensor<1x4x?xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = arith.trunci %in : i64 to i32
          %405 = arith.sitofp %404 : i32 to f32
          %406 = arith.mulf %405, %in_89 : f32
          %407 = arith.mulf %406, %cst : f32
          linalg.yield %407 : f32
        } -> tensor<1x4x?xf32>
        %extracted_slice_79 = tensor.extract_slice %373[0, 0, 0] [1, 4, %59] [1, 1, 1] : tensor<1x4x?xf32> to tensor<4x?xf32>
        %374 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%229, %extracted_slice_79 : tensor<i64>, tensor<4x?xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = linalg.index 1 : index
          %405 = arith.index_cast %404 : index to i64
          %406 = arith.cmpi sle, %405, %in : i64
          %407 = arith.select %406, %in_89, %cst_4 : f32
          %408 = arith.maximumf %407, %out : f32
          linalg.yield %408 : f32
        } -> tensor<4xf32>
        %375 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%229, %extracted_slice_79, %374 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%270 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_89: f32, %in_90: f32, %out: i8):
          %404 = linalg.index 1 : index
          %405 = arith.subf %in_89, %in_90 : f32
          %406 = math.exp %405 : f32
          %407 = arith.index_cast %404 : index to i64
          %408 = arith.cmpi sle, %407, %in : i64
          %409 = arith.select %408, %406, %cst_8 : f32
          %410 = arith.mulf %409, %cst_7 : f32
          %411 = arith.cmpf une, %410, %410 : f32
          %412 = arith.select %411, %cst_8, %410 : f32
          %413 = arith.cmpf oeq, %412, %cst_2 : f32
          %414 = arith.select %413, %cst_3, %412 : f32
          %415 = arith.cmpf oeq, %414, %cst_4 : f32
          %416 = arith.select %415, %cst_5, %414 : f32
          %417 = math.roundeven %416 : f32
          %418 = arith.cmpf ult, %417, %cst_6 : f32
          %419 = arith.select %418, %cst_6, %417 : f32
          %420 = arith.cmpf ugt, %419, %cst_7 : f32
          %421 = arith.select %420, %cst_7, %419 : f32
          %422 = arith.fptosi %421 : f32 to i8
          linalg.yield %422 : i8
        } -> tensor<4x?xi8>
        %376 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%375 : tensor<4x?xi8>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %404 = arith.sitofp %in : i8 to f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %377 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%375 : tensor<4x?xi8>) outs(%278 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %404 = arith.extsi %in : i8 to i32
          linalg.yield %404 : i32
        } -> tensor<4x?xi32>
        %378 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%377, %279 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%281 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_89: i32, %out: i32):
          %404 = arith.muli %in, %in_89 : i32
          %405 = arith.addi %404, %out : i32
          linalg.yield %405 : i32
        } -> tensor<4x16x16xi32>
        %379 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%378, %376 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%274 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_89: f32, %out: f32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %404, %cst_7 : f32
          %406 = arith.sitofp %in : i32 to f32
          %407 = arith.mulf %406, %405 : f32
          %408 = arith.mulf %407, %36 : f32
          linalg.yield %408 : f32
        } -> tensor<4x16x16xf32>
        %expanded_80 = tensor.expand_shape %243 [[0, 1], [2]] output_shape [1, 4, 256] : tensor<4x256xi32> into tensor<1x4x256xi32>
        %expanded_81 = tensor.expand_shape %242 [[0, 1]] output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
        %380 = linalg.batch_matmul ins(%expanded_80, %267 : tensor<1x4x256xi32>, tensor<1x256x?xi32>) outs(%266 : tensor<1x4x?xi64>) -> tensor<1x4x?xi64>
        %381 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%380, %expanded_81 : tensor<1x4x?xi64>, tensor<1x4xf32>) outs(%262 : tensor<1x4x?xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = arith.trunci %in : i64 to i32
          %405 = arith.sitofp %404 : i32 to f32
          %406 = arith.mulf %405, %in_89 : f32
          %407 = arith.mulf %406, %cst : f32
          linalg.yield %407 : f32
        } -> tensor<1x4x?xf32>
        %extracted_slice_82 = tensor.extract_slice %381[0, 0, 0] [1, 4, %59] [1, 1, 1] : tensor<1x4x?xf32> to tensor<4x?xf32>
        %382 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%238, %extracted_slice_82 : tensor<i64>, tensor<4x?xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = linalg.index 1 : index
          %405 = arith.index_cast %404 : index to i64
          %406 = arith.cmpi sle, %405, %in : i64
          %407 = arith.select %406, %in_89, %cst_4 : f32
          %408 = arith.maximumf %407, %out : f32
          linalg.yield %408 : f32
        } -> tensor<4xf32>
        %383 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%238, %extracted_slice_82, %382 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%270 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_89: f32, %in_90: f32, %out: i8):
          %404 = linalg.index 1 : index
          %405 = arith.subf %in_89, %in_90 : f32
          %406 = math.exp %405 : f32
          %407 = arith.index_cast %404 : index to i64
          %408 = arith.cmpi sle, %407, %in : i64
          %409 = arith.select %408, %406, %cst_8 : f32
          %410 = arith.mulf %409, %cst_7 : f32
          %411 = arith.cmpf une, %410, %410 : f32
          %412 = arith.select %411, %cst_8, %410 : f32
          %413 = arith.cmpf oeq, %412, %cst_2 : f32
          %414 = arith.select %413, %cst_3, %412 : f32
          %415 = arith.cmpf oeq, %414, %cst_4 : f32
          %416 = arith.select %415, %cst_5, %414 : f32
          %417 = math.roundeven %416 : f32
          %418 = arith.cmpf ult, %417, %cst_6 : f32
          %419 = arith.select %418, %cst_6, %417 : f32
          %420 = arith.cmpf ugt, %419, %cst_7 : f32
          %421 = arith.select %420, %cst_7, %419 : f32
          %422 = arith.fptosi %421 : f32 to i8
          linalg.yield %422 : i8
        } -> tensor<4x?xi8>
        %384 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%383 : tensor<4x?xi8>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %404 = arith.sitofp %in : i8 to f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %385 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%383 : tensor<4x?xi8>) outs(%278 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %404 = arith.extsi %in : i8 to i32
          linalg.yield %404 : i32
        } -> tensor<4x?xi32>
        %386 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%385, %279 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%281 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_89: i32, %out: i32):
          %404 = arith.muli %in, %in_89 : i32
          %405 = arith.addi %404, %out : i32
          linalg.yield %405 : i32
        } -> tensor<4x16x16xi32>
        %387 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%386, %384 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%274 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_89: f32, %out: f32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %404, %cst_7 : f32
          %406 = arith.sitofp %in : i32 to f32
          %407 = arith.mulf %406, %405 : f32
          %408 = arith.mulf %407, %36 : f32
          linalg.yield %408 : f32
        } -> tensor<4x16x16xf32>
        %expanded_83 = tensor.expand_shape %252 [[0, 1], [2]] output_shape [1, 4, 256] : tensor<4x256xi32> into tensor<1x4x256xi32>
        %expanded_84 = tensor.expand_shape %251 [[0, 1]] output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
        %388 = linalg.batch_matmul ins(%expanded_83, %267 : tensor<1x4x256xi32>, tensor<1x256x?xi32>) outs(%266 : tensor<1x4x?xi64>) -> tensor<1x4x?xi64>
        %389 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%388, %expanded_84 : tensor<1x4x?xi64>, tensor<1x4xf32>) outs(%262 : tensor<1x4x?xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = arith.trunci %in : i64 to i32
          %405 = arith.sitofp %404 : i32 to f32
          %406 = arith.mulf %405, %in_89 : f32
          %407 = arith.mulf %406, %cst : f32
          linalg.yield %407 : f32
        } -> tensor<1x4x?xf32>
        %extracted_slice_85 = tensor.extract_slice %389[0, 0, 0] [1, 4, %59] [1, 1, 1] : tensor<1x4x?xf32> to tensor<4x?xf32>
        %390 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%247, %extracted_slice_85 : tensor<i64>, tensor<4x?xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = linalg.index 1 : index
          %405 = arith.index_cast %404 : index to i64
          %406 = arith.cmpi sle, %405, %in : i64
          %407 = arith.select %406, %in_89, %cst_4 : f32
          %408 = arith.maximumf %407, %out : f32
          linalg.yield %408 : f32
        } -> tensor<4xf32>
        %391 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%247, %extracted_slice_85, %390 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%270 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_89: f32, %in_90: f32, %out: i8):
          %404 = linalg.index 1 : index
          %405 = arith.subf %in_89, %in_90 : f32
          %406 = math.exp %405 : f32
          %407 = arith.index_cast %404 : index to i64
          %408 = arith.cmpi sle, %407, %in : i64
          %409 = arith.select %408, %406, %cst_8 : f32
          %410 = arith.mulf %409, %cst_7 : f32
          %411 = arith.cmpf une, %410, %410 : f32
          %412 = arith.select %411, %cst_8, %410 : f32
          %413 = arith.cmpf oeq, %412, %cst_2 : f32
          %414 = arith.select %413, %cst_3, %412 : f32
          %415 = arith.cmpf oeq, %414, %cst_4 : f32
          %416 = arith.select %415, %cst_5, %414 : f32
          %417 = math.roundeven %416 : f32
          %418 = arith.cmpf ult, %417, %cst_6 : f32
          %419 = arith.select %418, %cst_6, %417 : f32
          %420 = arith.cmpf ugt, %419, %cst_7 : f32
          %421 = arith.select %420, %cst_7, %419 : f32
          %422 = arith.fptosi %421 : f32 to i8
          linalg.yield %422 : i8
        } -> tensor<4x?xi8>
        %392 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%391 : tensor<4x?xi8>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %404 = arith.sitofp %in : i8 to f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %393 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%391 : tensor<4x?xi8>) outs(%278 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %404 = arith.extsi %in : i8 to i32
          linalg.yield %404 : i32
        } -> tensor<4x?xi32>
        %394 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%393, %279 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%281 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_89: i32, %out: i32):
          %404 = arith.muli %in, %in_89 : i32
          %405 = arith.addi %404, %out : i32
          linalg.yield %405 : i32
        } -> tensor<4x16x16xi32>
        %395 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%394, %392 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%274 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_89: f32, %out: f32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %404, %cst_7 : f32
          %406 = arith.sitofp %in : i32 to f32
          %407 = arith.mulf %406, %405 : f32
          %408 = arith.mulf %407, %36 : f32
          linalg.yield %408 : f32
        } -> tensor<4x16x16xf32>
        %expanded_86 = tensor.expand_shape %261 [[0, 1], [2]] output_shape [1, 4, 256] : tensor<4x256xi32> into tensor<1x4x256xi32>
        %expanded_87 = tensor.expand_shape %260 [[0, 1]] output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
        %396 = linalg.batch_matmul ins(%expanded_86, %267 : tensor<1x4x256xi32>, tensor<1x256x?xi32>) outs(%266 : tensor<1x4x?xi64>) -> tensor<1x4x?xi64>
        %397 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%396, %expanded_87 : tensor<1x4x?xi64>, tensor<1x4xf32>) outs(%262 : tensor<1x4x?xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = arith.trunci %in : i64 to i32
          %405 = arith.sitofp %404 : i32 to f32
          %406 = arith.mulf %405, %in_89 : f32
          %407 = arith.mulf %406, %cst : f32
          linalg.yield %407 : f32
        } -> tensor<1x4x?xf32>
        %extracted_slice_88 = tensor.extract_slice %397[0, 0, 0] [1, 4, %59] [1, 1, 1] : tensor<1x4x?xf32> to tensor<4x?xf32>
        %398 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%256, %extracted_slice_88 : tensor<i64>, tensor<4x?xf32>) outs(%122 : tensor<4xf32>) {
        ^bb0(%in: i64, %in_89: f32, %out: f32):
          %404 = linalg.index 1 : index
          %405 = arith.index_cast %404 : index to i64
          %406 = arith.cmpi sle, %405, %in : i64
          %407 = arith.select %406, %in_89, %cst_4 : f32
          %408 = arith.maximumf %407, %out : f32
          linalg.yield %408 : f32
        } -> tensor<4xf32>
        %399 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%256, %extracted_slice_88, %398 : tensor<i64>, tensor<4x?xf32>, tensor<4xf32>) outs(%270 : tensor<4x?xi8>) {
        ^bb0(%in: i64, %in_89: f32, %in_90: f32, %out: i8):
          %404 = linalg.index 1 : index
          %405 = arith.subf %in_89, %in_90 : f32
          %406 = math.exp %405 : f32
          %407 = arith.index_cast %404 : index to i64
          %408 = arith.cmpi sle, %407, %in : i64
          %409 = arith.select %408, %406, %cst_8 : f32
          %410 = arith.mulf %409, %cst_7 : f32
          %411 = arith.cmpf une, %410, %410 : f32
          %412 = arith.select %411, %cst_8, %410 : f32
          %413 = arith.cmpf oeq, %412, %cst_2 : f32
          %414 = arith.select %413, %cst_3, %412 : f32
          %415 = arith.cmpf oeq, %414, %cst_4 : f32
          %416 = arith.select %415, %cst_5, %414 : f32
          %417 = math.roundeven %416 : f32
          %418 = arith.cmpf ult, %417, %cst_6 : f32
          %419 = arith.select %418, %cst_6, %417 : f32
          %420 = arith.cmpf ugt, %419, %cst_7 : f32
          %421 = arith.select %420, %cst_7, %419 : f32
          %422 = arith.fptosi %421 : f32 to i8
          linalg.yield %422 : i8
        } -> tensor<4x?xi8>
        %400 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%399 : tensor<4x?xi8>) outs(%64 : tensor<4xf32>) {
        ^bb0(%in: i8, %out: f32):
          %404 = arith.sitofp %in : i8 to f32
          %405 = arith.addf %404, %out : f32
          linalg.yield %405 : f32
        } -> tensor<4xf32>
        %401 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%399 : tensor<4x?xi8>) outs(%278 : tensor<4x?xi32>) {
        ^bb0(%in: i8, %out: i32):
          %404 = arith.extsi %in : i8 to i32
          linalg.yield %404 : i32
        } -> tensor<4x?xi32>
        %402 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%401, %279 : tensor<4x?xi32>, tensor<16x?x16xi32>) outs(%281 : tensor<4x16x16xi32>) {
        ^bb0(%in: i32, %in_89: i32, %out: i32):
          %404 = arith.muli %in, %in_89 : i32
          %405 = arith.addi %404, %out : i32
          linalg.yield %405 : i32
        } -> tensor<4x16x16xi32>
        %403 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%402, %400 : tensor<4x16x16xi32>, tensor<4xf32>) outs(%274 : tensor<4x16x16xf32>) {
        ^bb0(%in: i32, %in_89: f32, %out: f32):
          %404 = arith.divf %cst_1, %in_89 : f32
          %405 = arith.mulf %404, %cst_7 : f32
          %406 = arith.sitofp %in : i32 to f32
          %407 = arith.mulf %406, %405 : f32
          %408 = arith.mulf %407, %36 : f32
          linalg.yield %408 : f32
        } -> tensor<4x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %283, %50, offsets = [0, 0, 0, 0], sizes = [1, 4, 16, 16], strides = [1, 1, 1, 1] : tensor<4x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x16x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %291, %50, offsets = [1, 0, 0, 0], sizes = [1, 4, 16, 16], strides = [1, 1, 1, 1] : tensor<4x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x16x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %299, %50, offsets = [2, 0, 0, 0], sizes = [1, 4, 16, 16], strides = [1, 1, 1, 1] : tensor<4x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x16x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %307, %50, offsets = [3, 0, 0, 0], sizes = [1, 4, 16, 16], strides = [1, 1, 1, 1] : tensor<4x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x16x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %315, %50, offsets = [4, 0, 0, 0], sizes = [1, 4, 16, 16], strides = [1, 1, 1, 1] : tensor<4x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x16x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %323, %50, offsets = [5, 0, 0, 0], sizes = [1, 4, 16, 16], strides = [1, 1, 1, 1] : tensor<4x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x16x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %331, %50, offsets = [6, 0, 0, 0], sizes = [1, 4, 16, 16], strides = [1, 1, 1, 1] : tensor<4x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x16x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %339, %50, offsets = [7, 0, 0, 0], sizes = [1, 4, 16, 16], strides = [1, 1, 1, 1] : tensor<4x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x16x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %347, %50, offsets = [8, 0, 0, 0], sizes = [1, 4, 16, 16], strides = [1, 1, 1, 1] : tensor<4x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x16x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %355, %50, offsets = [9, 0, 0, 0], sizes = [1, 4, 16, 16], strides = [1, 1, 1, 1] : tensor<4x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x16x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %363, %50, offsets = [10, 0, 0, 0], sizes = [1, 4, 16, 16], strides = [1, 1, 1, 1] : tensor<4x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x16x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %371, %50, offsets = [11, 0, 0, 0], sizes = [1, 4, 16, 16], strides = [1, 1, 1, 1] : tensor<4x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x16x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %379, %50, offsets = [12, 0, 0, 0], sizes = [1, 4, 16, 16], strides = [1, 1, 1, 1] : tensor<4x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x16x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %387, %50, offsets = [13, 0, 0, 0], sizes = [1, 4, 16, 16], strides = [1, 1, 1, 1] : tensor<4x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x16x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %395, %50, offsets = [14, 0, 0, 0], sizes = [1, 4, 16, 16], strides = [1, 1, 1, 1] : tensor<4x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x16x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %403, %50, offsets = [15, 0, 0, 0], sizes = [1, 4, 16, 16], strides = [1, 1, 1, 1] : tensor<4x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x16x16xf32>>
        return
      }
    }
  }
}
