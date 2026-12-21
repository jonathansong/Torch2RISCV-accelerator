// Asynchronous FIFO (future_work.md §1.5 stage 3): 2^AW entries of DW bits
// in distributed RAM, Gray-coded pointers through two-flop synchronizers.
//
// Write side: w_valid / w_ready (= not full). Read side: first-word
// fall-through with a registered output (r_valid / r_data are flops: they
// may drive the PS port pins directly); one entry per cycle while not empty.
// Capacity 2^AW + 1 (the output register).
//
// R2 = 1 (future_work.md §1.5 stage 4): the read side shows the first two
// entries (r_valid / r_data, r_valid1 / r_data1; r_valid1 implies r_valid)
// and takes one (r_ready) or both (r_ready && r_take2) per cycle. Two output
// registers, refilled from the RAM by up to two entries per cycle.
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
    parameter integer AW = 4,                         // log2 entries, >= 2
    parameter integer R2 = 0                          // 1: two entries per read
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
    (* DONT_TOUCH = "true" *) output reg [DW-1:0] r_data,
    output reg           r_valid1,                    // R2: the second entry
    (* DONT_TOUCH = "true" *) output reg [DW-1:0] r_data1,
    input  wire          r_take2                      // R2: with r_ready, take both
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
    // (the pointers and synchronizers at module level, so that their names
    // are the same in both modes: the build constrains them by name)
    reg  [AW:0] rbin = 0;
    (* ASYNC_REG = "TRUE" *) reg [AW:0] rq1_wgray = 0, rq2_wgray = 0;
    wire [AW:0] rbin_nx;                              // the read pointer after this cycle
    always @(posedge rclk) begin
        if (!rrst_n) begin
            rbin <= 0; rgray <= 0; rq1_wgray <= 0; rq2_wgray <= 0;
        end else begin
            rq1_wgray <= wgray; rq2_wgray <= rq1_wgray;
            rbin  <= rbin_nx;
            rgray <= gray(rbin_nx);
        end
    end

    initial begin r_valid = 0; r_valid1 = 0; end
    generate if (R2 == 0) begin : rd1
        wire empty = rgray == rq2_wgray;
        wire load  = !empty && (!r_valid || r_ready);
        assign rbin_nx = rbin + load;
        always @(posedge rclk) begin
            if (load) r_data <= mem[rbin[AW-1:0]];
            if (!rrst_n)     r_valid <= 0;
            else if (load)   r_valid <= 1;
            else if (r_ready) r_valid <= 0;
            r_valid1 <= 0;
        end
    end else begin : rd2
        // entries in the RAM: the synchronized write pointer, back to binary
        reg [AW:0] wb_s;
        integer    i;
        always @* begin
            wb_s[AW] = rq2_wgray[AW];
            for (i = AW - 1; i >= 0; i = i - 1) wb_s[i] = wb_s[i + 1] ^ rq2_wgray[i];
        end
        wire [AW:0] avail = wb_s - rbin;
        wire [1:0]  n_o   = r_valid + r_valid1;                         // held now
        wire [1:0]  pop   = !r_ready ? 2'd0 : (r_take2 && r_valid1) ? 2'd2 : {1'b0, r_valid};
        wire [1:0]  keep  = n_o - pop;
        wire [1:0]  room  = 2'd2 - keep;
        wire [1:0]  fill  = avail >= room ? room : avail[1:0];
        wire [DW-1:0] m0 = mem[rbin[AW-1:0]];
        wire [DW-1:0] m1 = mem[rbin[AW-1:0] + 1'b1];
        wire [DW-1:0] k0 = pop == 0 ? r_data : r_data1;                 // the kept head (keep >= 1)
        assign rbin_nx = rbin + fill;
        // the RAM is read into a register only for an entry it holds (fill):
        // never while the write side may be writing that entry
        always @(posedge rclk) begin
            if (keep != 0)       r_data <= k0;
            else if (fill != 0)  r_data <= m0;
            if (keep == 1) begin
                if (fill != 0)   r_data1 <= m0;
            end else if (keep == 0 && fill == 2)
                                 r_data1 <= m1;
            if (!rrst_n) begin
                r_valid <= 0; r_valid1 <= 0;
            end else begin
                r_valid  <= keep + fill >= 1;
                r_valid1 <= keep + fill == 2;
            end
        end
    end endgenerate
endmodule
