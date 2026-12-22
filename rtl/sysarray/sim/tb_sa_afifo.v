// sa_afifo (R2 = 0) or sa_afifo2 (R2 = 1) on its own: a writer on wclk and a
// reader on rclk with random valid / ready (and, R2, random take-two),
// through a reset in the middle of the stream.
//
//   make sim TB=tb_sa_afifo GEN="R2=1 WNS=4.0 RNS=10.0"
//
// Checks:
// - scoreboard: entries are a sequence number; every entry read is the next
//   one (no loss, no duplicate, the order kept), r_data1 the one after it;
// - occupancy: written - read never above the capacity (no overwrite);
// - r_valid1 implies r_valid; r_valid low after a reset;
// - the stream's end at an odd count drains completely (no wait for a second
//   entry that does not come);
// - every Gray pointer (each FIFO's wgray and rgray) changes in at most one
//   bit per clock of its domain: the condition for its synchronizer to see
//   either the old or the new value.
`timescale 1ns / 1ps

module tb_sa_afifo;
    parameter integer R2  = 1;
    parameter real    WNS = 4.0;                    // wclk period (ns)
    parameter real    RNS = 10.0;                   // rclk period
    parameter integer WP  = 70;                     // % of write cycles with w_valid
    parameter integer RP  = 70;                     // % of read cycles with r_ready
    parameter integer T2  = 70;                     // % of reads with r_take2 (R2)
    parameter integer N   = 4001;                   // entries after the reset (odd)
    localparam integer DW = 16;
    localparam integer AW = 5;
    localparam integer CAP = (1 << AW) + (R2 ? 2 : 1);

    reg wclk = 0, rclk = 0, rrst_n = 0;
    always #(WNS / 2.0) wclk = ~wclk;
    always #(RNS / 2.0) rclk = ~rclk;
    wire wrst_n;
    sa_rst_sync rs (.clk(wclk), .rst_n(rrst_n), .q_n(wrst_n));

    integer seed = 11;
    function integer rnd(input integer n); begin rnd = $unsigned($random(seed)) % n; end endfunction
    function integer ones(input [AW:0] v);
        integer i; begin ones = 0; for (i = 0; i <= AW; i = i + 1) ones = ones + v[i]; end
    endfunction

    reg           w_valid = 0, r_ready = 0, r_take2 = 0;
    reg  [DW-1:0] w_data = 0;
    wire          w_ready, r_valid, r_valid1;
    wire [DW-1:0] r_data, r_data1;

    integer errors = 0, wseq = 0, rseq = 0, nlimit = 0, twos = 0, fulls = 0, maxocc = 0;
    task err(input [8*64-1:0] what);
        begin errors = errors + 1; if (errors <= 10) $display("TB ERROR at %0t: %0s (rseq %0d)", $time, what, rseq); end
    endtask

    wire [AW:0] wg0, rg0, wg1, rg1;                  // the Gray pointers (zero-extended)
    generate if (R2) begin : d2
        sa_afifo2 #(.DW(DW), .AW(AW)) dut (
            .wclk(wclk), .wrst_n(wrst_n), .w_valid(w_valid), .w_ready(w_ready), .w_data(w_data),
            .rclk(rclk), .rrst_n(rrst_n), .r_valid(r_valid), .r_ready(r_ready), .r_data(r_data),
            .r_valid1(r_valid1), .r_data1(r_data1), .r_take2(r_take2));
`ifdef OLD
        // the earlier single FIFO with two-entry reads (shim of the old sa_afifo)
        assign wg0 = dut.q.wgray, rg0 = dut.q.rgray, wg1 = 0, rg1 = 0;
`else
        assign wg0 = dut.f[0].q.wgray, rg0 = dut.f[0].q.rgray,
               wg1 = dut.f[1].q.wgray, rg1 = dut.f[1].q.rgray;
`endif
    end else begin : d1
        sa_afifo #(.DW(DW), .AW(AW)) dut (
            .wclk(wclk), .wrst_n(wrst_n), .w_valid(w_valid), .w_ready(w_ready), .w_data(w_data),
            .rclk(rclk), .rrst_n(rrst_n), .r_valid(r_valid), .r_ready(r_ready), .r_data(r_data));
        assign r_valid1 = 0, r_data1 = 0;
        assign wg0 = dut.wgray, rg0 = dut.rgray, wg1 = 0, rg1 = 0;
    end endgenerate

    // Gray pointers: one bit per clock at most
    reg [AW:0] wg0_q = 0, wg1_q = 0, rg0_q = 0, rg1_q = 0;
    integer gray_bad = 0;
    always @(posedge wclk) begin
        if (wrst_n && (ones(wg0_q ^ wg0) > 1 || ones(wg1_q ^ wg1) > 1)) gray_bad = gray_bad + 1;
        wg0_q <= wg0; wg1_q <= wg1;               // (a reset clears them: both sides held)
    end
    always @(posedge rclk) begin
        if (rrst_n && (ones(rg0_q ^ rg0) > 1 || ones(rg1_q ^ rg1) > 1)) gray_bad = gray_bad + 1;
        rg0_q <= rg0; rg1_q <= rg1;
    end

    // writer
    always @(posedge wclk) begin
        if (!wrst_n) begin
            wseq <= 0; w_valid <= 0;
        end else begin
            if (w_valid && w_ready) wseq = wseq + 1;
            if (w_valid && !w_ready) fulls = fulls + 1;
            if (!w_valid || w_ready) begin
                w_valid <= wseq < nlimit && rnd(100) < WP;
                w_data  <= wseq;
            end
        end
    end

    // reader
    integer n;
    always @(posedge rclk) begin
        if (!rrst_n) begin
            rseq <= 0; r_ready <= 0; r_take2 <= 0;
        end else begin
            if (r_valid1 && !r_valid) err("r_valid1 without r_valid");
            if (r_valid1 && r_data1 !== r_data + 1'b1) err("r_data1 not the entry after r_data");
            if (r_ready && r_valid) begin
                if (r_data !== rseq[DW-1:0]) err("head out of sequence");
                n = (r_take2 && r_valid1) ? 2 : 1;
                if (n == 2) twos = twos + 1;
                rseq = rseq + n;
            end
            if (wseq - rseq > CAP) err("more entries than the capacity");
            if (wseq - rseq > maxocc) maxocc = wseq - rseq;
            r_ready <= rnd(100) < RP;
            r_take2 <= rnd(100) < T2;
        end
    end

    integer t;
    initial begin
        // phase 1: a stream cut by a reset while the FIFO holds entries
        nlimit = 1 << 30;
        repeat (4) @(posedge rclk); rrst_n = 1;
        repeat (500) @(posedge rclk);
        @(negedge rclk); rrst_n = 0;
        repeat (3) @(posedge rclk);
        @(negedge rclk); rrst_n = 1;
        @(posedge rclk); #1 if (r_valid) err("r_valid after the reset");
        if (rseq != 0) err("reader not reset");
        // phase 2: N entries from 0, then the end (N odd)
        nlimit = N;
        t = 0;
        while (rseq < N && t < 40 * N) begin @(posedge rclk); t = t + 1; end
        repeat (50) @(posedge rclk);
        if (rseq != N) err("the stream did not drain");
        if (gray_bad) err("a Gray pointer changed in more than one bit");
        if (errors == 0)
            $display("TB PASS: 0 errors | R2=%0d wclk %.1f ns rclk %.1f ns, WP %0d RP %0d T2 %0d | %0d entries after a reset, %0d two-entry reads, max occupancy %0d / %0d, %0d write cycles full",
                     R2, WNS, RNS, WP, RP, T2, rseq, twos, maxocc, CAP, fulls);
        else
            $display("TB FAIL: %0d errors (Gray steps over one bit: %0d)", errors, gray_bad);
        $finish;
    end
endmodule
