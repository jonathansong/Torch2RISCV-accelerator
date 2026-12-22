// AXI4 master clock bridge (future_work.md §1.5 stage 3): one DMA port of
// sa_unit (s_*, the accelerator's clock) onto a PS HP port running on its
// own clock (m_*, pl_clk1, 250 MHz).
//
// A PS slave port has one clock for all its channels, so all five cross:
//   AR  s -> m  {arlen, araddr}            16 entries (sa_ld queues <= 8
//                                          bursts per port; m0 also fetches)
//   R   m -> s  {rlast, rresp, rdata}      32 entries (two 16-beat bursts)
//   AW  s -> m  {awlen, awaddr}            16 entries
//   W   s -> m  {wlast, wstrb, wdata}      32 entries
//   B   m -> s  bresp                      16 entries
// Every channel keeps AXI's order, so the port's transactions are those of
// the s side, delayed by a few cycles of each clock. The constant AR / AW
// attributes (size, burst, cache, prot) do not cross: sa_unit drives them.
//
// R2 = 1 (stage 4, GEMV = 2): the R FIFO (sa_afifo2) also shows its second beat
// (s_rvalid1 / s_rdata1 / s_rlast1 / s_rresp1); s_rready with s_rtake2 takes
// both, so the accelerator's side can drain two beats per s_clk cycle.
//
// Reset: m_resetn is s_resetn synchronized to m_clk (sa_rst_sync below:
// asserted at once, released two m_clk cycles after), one synchronizer for
// all the ports (sa_unit). While it is held the m side
// issues nothing and accepts R and B beats, so a read or a write answered
// after a reset does not hold the PS port (the beats are dropped).
`timescale 1ns / 1ps

module sa_axi_cdc #(
    parameter integer DW = 128,
    parameter integer R2 = 0
) (
    input  wire            s_clk,
    input  wire            s_resetn,
    input  wire [31:0]     s_araddr,
    input  wire [7:0]      s_arlen,
    input  wire            s_arvalid,
    output wire            s_arready,
    output wire [DW-1:0]   s_rdata,
    output wire [1:0]      s_rresp,
    output wire            s_rlast,
    output wire            s_rvalid,
    input  wire            s_rready,
    output wire [DW-1:0]   s_rdata1,                // R2: the second beat
    output wire [1:0]      s_rresp1,
    output wire            s_rlast1,
    output wire            s_rvalid1,
    input  wire            s_rtake2,
    input  wire [31:0]     s_awaddr,
    input  wire [7:0]      s_awlen,
    input  wire            s_awvalid,
    output wire            s_awready,
    input  wire [DW-1:0]   s_wdata,
    input  wire [DW/8-1:0] s_wstrb,
    input  wire            s_wlast,
    input  wire            s_wvalid,
    output wire            s_wready,
    output wire [1:0]      s_bresp,
    output wire            s_bvalid,
    input  wire            s_bready,

    input  wire            m_clk,
    input  wire            m_resetn,                // s_resetn through sa_rst_sync on m_clk
    output wire [31:0]     m_araddr,
    output wire [7:0]      m_arlen,
    output wire            m_arvalid,
    input  wire            m_arready,
    input  wire [DW-1:0]   m_rdata,
    input  wire [1:0]      m_rresp,
    input  wire            m_rlast,
    input  wire            m_rvalid,
    output wire            m_rready,
    output wire [31:0]     m_awaddr,
    output wire [7:0]      m_awlen,
    output wire            m_awvalid,
    input  wire            m_awready,
    output wire [DW-1:0]   m_wdata,
    output wire [DW/8-1:0] m_wstrb,
    output wire            m_wlast,
    output wire            m_wvalid,
    input  wire            m_wready,
    input  wire [1:0]      m_bresp,
    input  wire            m_bvalid,
    output wire            m_bready
);
    wire r_wready, b_wready;

    sa_afifo #(.DW(40), .AW(4)) ar (
        .wclk(s_clk), .wrst_n(s_resetn), .w_valid(s_arvalid), .w_ready(s_arready),
        .w_data({s_arlen, s_araddr}),
        .rclk(m_clk), .rrst_n(m_resetn), .r_valid(m_arvalid), .r_ready(m_arready),
        .r_data({m_arlen, m_araddr}));

    generate if (R2) begin : r2
        sa_afifo2 #(.DW(DW + 3), .AW(5)) r (
            .wclk(m_clk), .wrst_n(m_resetn), .w_valid(m_rvalid), .w_ready(r_wready),
            .w_data({m_rlast, m_rresp, m_rdata}),
            .rclk(s_clk), .rrst_n(s_resetn), .r_valid(s_rvalid), .r_ready(s_rready),
            .r_data({s_rlast, s_rresp, s_rdata}),
            .r_valid1(s_rvalid1), .r_data1({s_rlast1, s_rresp1, s_rdata1}), .r_take2(s_rtake2));
    end else begin : r1
        sa_afifo #(.DW(DW + 3), .AW(5)) r (
            .wclk(m_clk), .wrst_n(m_resetn), .w_valid(m_rvalid), .w_ready(r_wready),
            .w_data({m_rlast, m_rresp, m_rdata}),
            .rclk(s_clk), .rrst_n(s_resetn), .r_valid(s_rvalid), .r_ready(s_rready),
            .r_data({s_rlast, s_rresp, s_rdata}));
        assign s_rvalid1 = 1'b0;
        assign {s_rlast1, s_rresp1, s_rdata1} = 0;
    end endgenerate
    assign m_rready = r_wready || !m_resetn;

    sa_afifo #(.DW(40), .AW(4)) aw (
        .wclk(s_clk), .wrst_n(s_resetn), .w_valid(s_awvalid), .w_ready(s_awready),
        .w_data({s_awlen, s_awaddr}),
        .rclk(m_clk), .rrst_n(m_resetn), .r_valid(m_awvalid), .r_ready(m_awready),
        .r_data({m_awlen, m_awaddr}));

    sa_afifo #(.DW(DW + DW / 8 + 1), .AW(5)) w (
        .wclk(s_clk), .wrst_n(s_resetn), .w_valid(s_wvalid), .w_ready(s_wready),
        .w_data({s_wlast, s_wstrb, s_wdata}),
        .rclk(m_clk), .rrst_n(m_resetn), .r_valid(m_wvalid), .r_ready(m_wready),
        .r_data({m_wlast, m_wstrb, m_wdata}));

    sa_afifo #(.DW(2), .AW(4)) b (
        .wclk(m_clk), .wrst_n(m_resetn), .w_valid(m_bvalid), .w_ready(b_wready),
        .w_data(m_bresp),
        .rclk(s_clk), .rrst_n(s_resetn), .r_valid(s_bvalid), .r_ready(s_bready),
        .r_data(s_bresp));
    assign m_bready = b_wready || !m_resetn;
endmodule

// A reset into another clock: asserted with rst_n (asynchronously), released
// two clk cycles after it.
module sa_rst_sync (
    input  wire clk,
    input  wire rst_n,
    output wire q_n
);
    (* ASYNC_REG = "TRUE" *) reg [1:0] q = 0;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) q <= 0;
        else        q <= {q[0], 1'b1};
    assign q_n = q[1];
endmodule
