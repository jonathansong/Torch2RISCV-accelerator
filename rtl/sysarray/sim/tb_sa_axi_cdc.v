// sa_axi_cdc on its own (future_work.md §1.5 stage 3): a master on s_clk
// (100 MHz) streams read bursts (up to QD outstanding) and write bursts
// through the bridge to a slave on m_clk with a fixed read latency.
//
//   make sim TB=tb_sa_axi_cdc                      random back-pressure on every channel
//   make sim TB=tb_sa_axi_cdc GEN="MNS=4.0 BP=0"   250 MHz, no back-pressure: throughput
//
// Checks: every R beat's data (a function of its burst's address and beat),
// RLAST, RRESP; every W beat at the slave against its AW, WLAST; one B per AW,
// in order. Reports R beats per s_clk cycle over the stream (1.0 = the full
// rate of one port at the accelerator's clock).
`timescale 1ns / 1ps

module tb_sa_axi_cdc;
    parameter real    SNS  = 10.0;                 // s_clk period (ns)
    parameter real    MNS  = 3.7;                  // m_clk period
    parameter integer BP   = 1;                    // 1: random back-pressure everywhere
    parameter integer LAT  = 36;                   // slave read latency, m_clk cycles (board: 146 ns)
    parameter integer QD   = 8;                    // master: read bursts outstanding
    parameter integer NRB  = 400;                  // read bursts
    parameter integer NWB  = 200;                  // write bursts
    localparam integer DW = 128;

    reg s_clk = 0, m_clk = 0, s_resetn = 0;
    always #(SNS / 2.0) s_clk = ~s_clk;
    always #(MNS / 2.0) m_clk = ~m_clk;

    integer seed = 7;
    function integer rnd(input integer n); begin rnd = $unsigned($random(seed)) % n; end endfunction
    function [DW-1:0] pat(input [31:0] a, input [7:0] k);
        pat = {a ^ 32'h5a5a0000, {24'd0, k}, ~a, a + k};
    endfunction

    // ----------------------------------------------------------------- DUT
    reg  [31:0] s_araddr = 0, s_awaddr = 0;
    reg  [7:0]  s_arlen = 0, s_awlen = 0;
    reg         s_arvalid = 0, s_awvalid = 0, s_wvalid = 0, s_wlast = 0;
    reg         s_rready = 0, s_bready = 0;
    reg  [DW-1:0] s_wdata = 0;
    wire        s_arready, s_awready, s_wready, s_rvalid, s_rlast, s_bvalid;
    wire [DW-1:0] s_rdata;
    wire [1:0]  s_rresp, s_bresp;

    wire [31:0] m_araddr, m_awaddr;
    wire [7:0]  m_arlen, m_awlen;
    wire        m_arvalid, m_awvalid, m_wvalid, m_wlast, m_rready, m_bready;
    wire [DW-1:0] m_wdata;
    wire [DW/8-1:0] m_wstrb;
    reg         m_arready = 0, m_awready = 0, m_wready = 0, m_rvalid = 0, m_rlast = 0, m_bvalid = 0;
    reg  [DW-1:0] m_rdata = 0;

    wire m_resetn;
    sa_rst_sync rs (.clk(m_clk), .rst_n(s_resetn), .q_n(m_resetn));
    sa_axi_cdc #(.DW(DW)) dut (
        .s_clk(s_clk), .s_resetn(s_resetn),
        .s_araddr(s_araddr), .s_arlen(s_arlen), .s_arvalid(s_arvalid), .s_arready(s_arready),
        .s_rdata(s_rdata), .s_rresp(s_rresp), .s_rlast(s_rlast), .s_rvalid(s_rvalid), .s_rready(s_rready),
        .s_awaddr(s_awaddr), .s_awlen(s_awlen), .s_awvalid(s_awvalid), .s_awready(s_awready),
        .s_wdata(s_wdata), .s_wstrb({DW/8{1'b1}}), .s_wlast(s_wlast), .s_wvalid(s_wvalid), .s_wready(s_wready),
        .s_bresp(s_bresp), .s_bvalid(s_bvalid), .s_bready(s_bready),
        .m_clk(m_clk), .m_resetn(m_resetn),
        .m_araddr(m_araddr), .m_arlen(m_arlen), .m_arvalid(m_arvalid), .m_arready(m_arready),
        .m_rdata(m_rdata), .m_rresp(2'b00), .m_rlast(m_rlast), .m_rvalid(m_rvalid), .m_rready(m_rready),
        .m_awaddr(m_awaddr), .m_awlen(m_awlen), .m_awvalid(m_awvalid), .m_awready(m_awready),
        .m_wdata(m_wdata), .m_wstrb(m_wstrb), .m_wlast(m_wlast), .m_wvalid(m_wvalid), .m_wready(m_wready),
        .m_bresp(2'b00), .m_bvalid(m_bvalid), .m_bready(m_bready)
    );

    integer errors = 0;
    task fail(input [8*64-1:0] msg);
        begin errors = errors + 1; if (errors < 10) $display("ERROR %0t: %0s", $time, msg); end
    endtask

    // burst i: address and length (the same sequence on both sides)
    function [31:0] raddr(input integer i); raddr = 32'h1000_0000 + i * 32'h400; endfunction
    function [7:0]  rlen(input integer i);  rlen  = BP ? (i * 7) % 16 : 8'd15;   endfunction
    function [31:0] waddr(input integer i); waddr = 32'h2000_0000 + i * 32'h200; endfunction
    function [7:0]  wlen(input integer i);  wlen  = (i * 5) % 16;                endfunction

    // ------------------------------------------------- m side: the slave
    // AR: accepted into a queue with the cycle it may start; R: one beat per
    // cycle in order (BP: random gaps)
    reg  [31:0] q_addr [0:255];
    reg  [7:0]  q_len  [0:255];
    integer     q_t    [0:255];
    integer     q_w = 0, q_r = 0, mcyc = 0, rbeat = 0;
    always @(posedge m_clk) begin
        mcyc <= mcyc + 1;
        if (m_arvalid && m_arready) begin
            q_addr[q_w % 256] = m_araddr; q_len[q_w % 256] = m_arlen; q_t[q_w % 256] = mcyc + LAT;
            if (m_araddr !== raddr(q_w) || m_arlen !== rlen(q_w)) fail("AR at the slave");
            q_w = q_w + 1;
        end
        m_arready <= BP ? rnd(4) != 0 : 1'b1;
        if (m_rvalid && m_rready) begin
            if (m_rlast) begin rbeat = 0; q_r = q_r + 1; end else rbeat = rbeat + 1;
        end
        if (!(m_rvalid && !m_rready)) begin
            if (q_r < q_w && q_t[q_r % 256] <= mcyc && (!BP || rnd(5) != 0)) begin
                m_rvalid <= 1;
                m_rdata  <= pat(q_addr[q_r % 256], rbeat);
                m_rlast  <= rbeat == q_len[q_r % 256];
            end else
                m_rvalid <= 0;
        end
    end

    // AW / W / B
    integer aw_n = 0, w_burst = 0, w_beat = 0, b_pend = 0, b_n = 0;
    always @(posedge m_clk) begin
        if (m_awvalid && m_awready) begin
            if (m_awaddr !== waddr(aw_n) || m_awlen !== wlen(aw_n)) fail("AW at the slave");
            aw_n = aw_n + 1;
        end
        if (m_wvalid && m_wready) begin
            if (m_wdata !== pat(waddr(w_burst), w_beat) || m_wstrb !== {DW/8{1'b1}}) fail("W data");
            if (m_wlast !== (w_beat == wlen(w_burst))) fail("WLAST");
            if (m_wlast) begin w_beat = 0; w_burst = w_burst + 1; b_pend = b_pend + 1; end
            else w_beat = w_beat + 1;
        end
        m_awready <= BP ? rnd(3) != 0 : 1'b1;
        // the slave waits for a burst's AW before taking its W (AXI allows either;
        // waiting is the case that could deadlock)
        m_wready  <= (BP ? rnd(3) != 0 : 1'b1) && w_burst + (m_wvalid && m_wready && m_wlast) < aw_n;
        if (m_bvalid && m_bready) begin m_bvalid = 0; b_n = b_n + 1; end
        if (!m_bvalid && b_n < w_burst && (!BP || rnd(3) == 0)) m_bvalid <= 1;
    end

    // ------------------------------------------------ s side: the master
    integer ar_n = 0, r_burst = 0, r_beat = 0, scyc = 0, t0 = -1, t1 = 0, rbeats = 0;
    always @(posedge s_clk) begin
        scyc <= scyc + 1;
        if (s_resetn) begin
            if (s_arvalid && s_arready) ar_n = ar_n + 1;
            if (!(s_arvalid && !s_arready)) begin
                s_arvalid <= ar_n < NRB && ar_n - r_burst < QD;
                s_araddr  <= raddr(ar_n);
                s_arlen   <= rlen(ar_n);
            end
            if (s_rvalid && s_rready) begin
                if (t0 < 0) t0 = scyc;
                t1 = scyc; rbeats = rbeats + 1;
                if (s_rdata !== pat(raddr(r_burst), r_beat)) fail("R data");
                if (s_rresp !== 2'b00) fail("RRESP");
                if (s_rlast !== (r_beat == rlen(r_burst))) fail("RLAST");
                if (s_rlast) begin r_beat = 0; r_burst = r_burst + 1; end else r_beat = r_beat + 1;
            end
            s_rready <= BP ? rnd(4) != 0 : 1'b1;
        end
    end

    // writes: AW and W independent (W may run ahead of AW, as AXI allows)
    integer saw = 0, swb = 0, swk = 0, sb = 0;
    always @(posedge s_clk) begin
        if (s_resetn) begin
            if (s_awvalid && s_awready) saw = saw + 1;
            if (!(s_awvalid && !s_awready)) begin
                s_awvalid <= saw < NWB && (!BP || rnd(3) != 0);
                s_awaddr  <= waddr(saw); s_awlen <= wlen(saw);
            end
            if (s_wvalid && s_wready) begin
                if (s_wlast) begin swk = 0; swb = swb + 1; end else swk = swk + 1;
            end
            if (!(s_wvalid && !s_wready)) begin
                s_wvalid <= swb < NWB && (!BP || rnd(3) != 0);
                s_wdata  <= pat(waddr(swb), swk);
                s_wlast  <= swk == wlen(swb);
            end
            if (s_bvalid && s_bready) begin
                sb = sb + 1;
                if (s_bresp !== 2'b00) fail("BRESP");
            end
            s_bready <= BP ? rnd(3) != 0 : 1'b1;
        end
    end

    integer timeout;
    initial begin
        repeat (5) @(posedge s_clk);
        s_resetn <= 1;
        timeout = 0;
        while ((r_burst < NRB || sb < NWB) && timeout < 200000) begin @(posedge s_clk); timeout = timeout + 1; end
        if (timeout >= 200000) fail("timeout");
        if (sb > aw_n || b_n != NWB) fail("B count");
        $display("TB %0s: %0d errors | %0d read bursts, %0d write bursts | m_clk %.1f ns, latency %0d, QD %0d, back-pressure %0d | R %.3f beats per s_clk cycle",
                 errors == 0 ? "PASS" : "FAIL", errors, r_burst, sb, MNS, LAT, QD, BP,
                 1.0 * rbeats / (t1 - t0 + 1));
        $finish;
    end
endmodule
