// Asynchronous FIFO (future_work.md §1.5 stage 3): 2^AW entries of DW bits
// in distributed RAM, Gray-coded pointers through two-flop synchronizers.
//
// Write side: w_valid / w_ready (= not full). Read side: first-word
// fall-through with a registered output (r_valid / r_data are flops: they
// may drive the PS port pins directly); one entry per cycle while not empty.
// Capacity 2^AW + 1 (the output register).
//
// sa_afifo2 (future_work.md §1.5 stage 4) shows the first two entries
// (r_valid / r_data, r_valid1 / r_data1; r_valid1 implies r_valid) and takes
// one (r_ready) or both (r_ready && r_take2) per cycle. It is two sa_afifo of
// half the depth, entries alternating between them (even, odd): each one's
// pointers still move by at most one per cycle, so their Gray codes change in
// one bit at a time. (A single FIFO whose read pointer moved by two changed
// two bits at once; the write side could see the pointer one entry past its
// true value, the FIFO one entry less full than it was, and overwrite an
// unread entry.)
//
// Each side has its own synchronous reset. Both must be held at the same
// time (sa_axi_cdc derives the read-side reset from the write side's), so
// that both pointers and both synchronizers restart from zero together.
//
// Timing: every path from one clock to the other ends at a synchronizer
// flop (ASYNC_REG) or at r_data (the RAM's read, stable two read-clock
// cycles before its pointer is seen). The build constrains them with
// set_max_delay -datapath_only and set_bus_skew (build_bitstream.tcl, -hp_mhz).
`timescale 1ns / 1ps

module sa_afifo #(
    parameter integer DW = 8,
    parameter integer AW = 4                          // log2 entries, >= 2
) (
    input  wire          wclk,
    input  wire          wrst_n,
    input  wire          w_valid,
    output wire          w_ready,
    input  wire [DW-1:0] w_data,

    input  wire          rclk,
    input  wire          rrst_n,
    output reg           r_valid,
    input  wire          r_ready,
    // (DONT_TOUCH: the first flops of the read clock after the RAM stay fabric
    // flops; a consumer's DSP would otherwise absorb them as input registers)
    (* DONT_TOUCH = "true" *) output reg [DW-1:0] r_data
);
    localparam integer N = 1 << AW;

    (* ram_style = "distributed" *) reg [DW-1:0] mem [0:N-1];

    function [AW:0] gray(input [AW:0] b);
        gray = b ^ (b >> 1);
    endfunction

    // ---------------------------------------------------------- write side
    reg  [AW:0] wbin = 0, wgray = 0;
    (* ASYNC_REG = "TRUE" *) reg [AW:0] wq1_rgray = 0, wq2_rgray = 0;
    reg  [AW:0] rgray = 0;
    wire        full = wgray == {~wq2_rgray[AW:AW-1], wq2_rgray[AW-2:0]};
    assign w_ready = !full && wrst_n;
    wire        wr  = w_valid && w_ready;

    always @(posedge wclk) begin
        if (wr) mem[wbin[AW-1:0]] <= w_data;
        if (!wrst_n) begin
            wbin <= 0; wgray <= 0; wq1_rgray <= 0; wq2_rgray <= 0;
        end else begin
            wq1_rgray <= rgray; wq2_rgray <= wq1_rgray;
            if (wr) begin
                wbin  <= wbin + 1'b1;
                wgray <= gray(wbin + 1'b1);
            end
        end
    end

    // ----------------------------------------------------------- read side
    // (the build constrains wgray, rgray and their synchronizers by name)
    reg  [AW:0] rbin = 0;
    (* ASYNC_REG = "TRUE" *) reg [AW:0] rq1_wgray = 0, rq2_wgray = 0;
    wire        empty = rgray == rq2_wgray;
    wire        load  = !empty && (!r_valid || r_ready);
    wire [AW:0] rbin_nx = rbin + load;                 // steps by 0 or 1
    always @(posedge rclk) begin
        if (!rrst_n) begin
            rbin <= 0; rgray <= 0; rq1_wgray <= 0; rq2_wgray <= 0;
        end else begin
            rq1_wgray <= wgray; rq2_wgray <= rq1_wgray;
            rbin  <= rbin_nx;
            rgray <= gray(rbin_nx);
        end
    end

    initial r_valid = 0;
    always @(posedge rclk) begin
        if (load) r_data <= mem[rbin[AW-1:0]];
        if (!rrst_n)      r_valid <= 0;
        else if (load)    r_valid <= 1;
        else if (r_ready) r_valid <= 0;
    end
endmodule

// Two entries per read: two sa_afifo of 2^(AW-1) entries, entry i in FIFO i % 2.
// The write side writes to wsel's FIFO and waits while that one is full (the
// order stays); the read side's head is in rsel's FIFO, the second entry in
// the other. Capacity 2^AW + 2. r_data / r_data1 are a multiplexer of the two
// FIFOs' output flops.
module sa_afifo2 #(
    parameter integer DW = 8,
    parameter integer AW = 5                          // log2 entries (both FIFOs), >= 3
) (
    input  wire          wclk,
    input  wire          wrst_n,
    input  wire          w_valid,
    output wire          w_ready,
    input  wire [DW-1:0] w_data,

    input  wire          rclk,
    input  wire          rrst_n,
    output wire          r_valid,
    input  wire          r_ready,
    output wire [DW-1:0] r_data,
    output wire          r_valid1,
    output wire [DW-1:0] r_data1,
    input  wire          r_take2                      // with r_ready: take both
);
    reg  wsel = 0, rsel = 0;
    wire [1:0] f_wready, f_rvalid, f_rready;
    wire [DW-1:0] f_rdata [0:1];

    genvar k;
    generate for (k = 0; k < 2; k = k + 1) begin : f
        sa_afifo #(.DW(DW), .AW(AW - 1)) q (
            .wclk(wclk), .wrst_n(wrst_n), .w_valid(w_valid && wsel == k),
            .w_ready(f_wready[k]), .w_data(w_data),
            .rclk(rclk), .rrst_n(rrst_n), .r_valid(f_rvalid[k]),
            .r_ready(f_rready[k]), .r_data(f_rdata[k]));
    end endgenerate

    assign w_ready = f_wready[wsel];
    always @(posedge wclk)
        if (!wrst_n)                 wsel <= 0;
        else if (w_valid && w_ready) wsel <= !wsel;

    assign r_valid  = f_rvalid[rsel];
    assign r_data   = f_rdata[rsel];
    assign r_valid1 = r_valid && f_rvalid[!rsel];
    assign r_data1  = f_rdata[!rsel];
    wire   pop0 = r_ready && r_valid;                  // the head
    wire   pop1 = pop0 && r_take2 && r_valid1;         // and the second entry
    assign f_rready[0] = rsel ? pop1 : pop0;
    assign f_rready[1] = rsel ? pop0 : pop1;
    always @(posedge rclk)
        if (!rrst_n)              rsel <= 0;
        else if (pop0 && !pop1)   rsel <= !rsel;       // one taken: the head moves over
endmodule
