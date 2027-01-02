// Full-unit test of sa_unit (double-buffered accelerator, M1).
//  1. Phase 2-4 compatibility: the former tb_matmul_unit tests (NumPy golden vectors
//     through the CSR and mat_trigger paths, errors, irq, busy writes,
//     PCPI legacy instructions), ported to the new top level.
//  2. New ISA (funct7 = 1): double-buffered tiled GEMMs incl. bias preload,
//     checked against a behavioral golden model.
//  3. Scoreboard: a random command stream with frequent bank conflicts; the
//     final local memories and DDR must equal a sequential reference model.
//  4. New-ISA errors (sticky error, dropped commands, mat_reset), CAPS/EXT.
`timescale 1ns / 1ps

`include "sa_macros.vh"
module tb_sa_unit;
    `include "n_cases.vh"
    parameter  integer D  = 8;                    // make sim TB=tb_sa_unit GEN=D=16
    parameter  integer PERF = 1;                  // GEN="PERF=0": build without counters
    parameter  integer DMA_W = 64;                // GEN="D=16 DMA_W=128" (K2a)
    parameter  integer GEMV = 0;                  // GEN="D=16 DMA_W=128 GEMV=1" (K2b): LD mode GEMV
    parameter  integer NP = 1;                    // DMA ports (m0..m3): GEN="... NP=2" (K2b G3), NP=4 (G5)
    parameter  integer HPA = 0;                   // GEN="... HPA=1": DMA ports on their own clock (sa_axi_cdc)
    parameter  real    HPNS = 3.7;                // its period (ns): 3.7 is not a ratio of 10
    parameter  integer FAST = 0;                  // 1: memory slaves without gaps (GEMV throughput)
    parameter  integer MR = 1;                    // GEN="... MR=2": GEMV two rows of x per command
    parameter  integer MAW = 32;                  // GEN="... MAW=40": 40-bit DMA addresses (M2a)
    parameter  integer ARGMAX = 0;                // GEN="... ARGMAX=1": fp VE REDUCE ARGMAX (CAPS bit 31)
    parameter  integer HI = 0;                    // GEN="... MAW=40 HI=1": the test memory at device
                                                  // address 0x9000_0000 (the high DDR, PA 0x8_1000_0000)
    localparam integer BB = DMA_W / 8;            // bytes per beat
    localparam integer AW = 32 * D;               // widest local word (ACC)

    localparam [31:0] MEM_BASE  = HI ? 32'h9000_0000 : 32'h1000_0000;
    localparam integer MEM_BYTES = 262144;
    localparam [31:0] DIM_888   = {2'b0, 10'd8, 10'd8, 10'd8};

    localparam [7:0] CTRL = 8'h00, STATUS = 8'h04, SRC_A = 8'h08, SRC_B = 8'h0C,
                     DST = 8'h10, DIM = 8'h14, IRQ_STATUS = 8'h18, CYCLES = 8'h1C,
                     ID = 8'h20;

    reg aclk = 0, aresetn = 0;
    always #5 aclk = ~aclk;   // 100 MHz
    // the DMA ports' clock (HPA = 1; the memory slaves run on it): HPNS ns
    reg hclk = 0;
    always #(HPNS / 2.0) hclk = ~hclk;
    wire mclk = HPA ? hclk : aclk;

    // ------------------------------------------------------------- DUT
    reg  [7:0]  s_awaddr = 0, s_araddr = 0;
    reg         s_awvalid = 0, s_wvalid = 0, s_bready = 0, s_arvalid = 0, s_rready = 0;
    reg  [31:0] s_wdata = 0;
    wire        s_awready, s_wready, s_bvalid, s_arready, s_rvalid;
    wire [1:0]  s_bresp, s_rresp;
    wire [31:0] s_rdata;

    // DMA ports m0..m3 (index p; the first NP used), each with its own memory slave
    wire [4*MAW-1:0] m_araddr, m_awaddr;
    wire [4*8-1:0]  m_arlen, m_awlen;
    wire [4*BB-1:0] m_wstrb;
    wire [4*3-1:0]  m_arsize, m_awsize, m_arprot, m_awprot;
    wire [4*2-1:0]  m_arburst, m_awburst;
    wire [4*4-1:0]  m_arcache, m_awcache;
    wire [3:0]      m_arvalid, m_rready, m_awvalid, m_wvalid, m_wlast, m_bready;
    wire [4*DMA_W-1:0] m_wdata;
    reg  [3:0]      m_arready = 0, m_rvalid = 0, m_rlast = 0, m_awready = 0, m_wready = 0, m_bvalid = 0;
    reg  [4*DMA_W-1:0] m_rdata = 0;
    reg  [4*2-1:0]  m_rresp = 0, m_bresp = 0;
    wire        irq, nirq;
    integer     nirq_edges = 0, nirq_high = 0;
    reg         nirq_d = 0;
    always @(posedge aclk) begin
        nirq_d <= nirq;
        if (nirq && !nirq_d) nirq_edges = nirq_edges + 1;
        if (nirq) nirq_high = nirq_high + 1;
    end

    reg         pcpi_valid = 0;
    reg  [31:0] pcpi_insn = 0, pcpi_rs1 = 0, pcpi_rs2 = 0;
    wire        pcpi_wr, pcpi_wait, pcpi_ready;
    wire [31:0] pcpi_rd;

    sa_unit #(.D(D), .NPORTS(NP), .PERF(PERF), .DMA_W(DMA_W), .GEMV(GEMV), .HP_ASYNC(HPA), .GEMV_MR(MR), .MAW(MAW), .ARGMAX(ARGMAX)) dut (
        .aclk(aclk), .aresetn(aresetn), .hp_aclk(mclk),
        .s_axi_awaddr(s_awaddr), .s_axi_awvalid(s_awvalid), .s_axi_awready(s_awready),
        .s_axi_wdata(s_wdata), .s_axi_wstrb(4'hF), .s_axi_wvalid(s_wvalid), .s_axi_wready(s_wready),
        .s_axi_bresp(s_bresp), .s_axi_bvalid(s_bvalid), .s_axi_bready(s_bready),
        .s_axi_araddr(s_araddr), .s_axi_arvalid(s_arvalid), .s_axi_arready(s_arready),
        .s_axi_rdata(s_rdata), .s_axi_rresp(s_rresp), .s_axi_rvalid(s_rvalid), .s_axi_rready(s_rready),
        .m0_axi_araddr(m_araddr[MAW*0 +: MAW]), .m0_axi_arlen(m_arlen[8*0 +: 8]), .m0_axi_arsize(m_arsize[3*0 +: 3]),
        .m0_axi_arburst(m_arburst[2*0 +: 2]), .m0_axi_arcache(m_arcache[4*0 +: 4]), .m0_axi_arprot(m_arprot[3*0 +: 3]),
        .m0_axi_arvalid(m_arvalid[0]), .m0_axi_arready(m_arready[0]),
        .m0_axi_rdata(m_rdata[DMA_W*0 +: DMA_W]), .m0_axi_rresp(m_rresp[2*0 +: 2]), .m0_axi_rlast(m_rlast[0]),
        .m0_axi_rvalid(m_rvalid[0]), .m0_axi_rready(m_rready[0]),
        .m0_axi_awaddr(m_awaddr[MAW*0 +: MAW]), .m0_axi_awlen(m_awlen[8*0 +: 8]), .m0_axi_awsize(m_awsize[3*0 +: 3]),
        .m0_axi_awburst(m_awburst[2*0 +: 2]), .m0_axi_awcache(m_awcache[4*0 +: 4]), .m0_axi_awprot(m_awprot[3*0 +: 3]),
        .m0_axi_awvalid(m_awvalid[0]), .m0_axi_awready(m_awready[0]),
        .m0_axi_wdata(m_wdata[DMA_W*0 +: DMA_W]), .m0_axi_wstrb(m_wstrb[BB*0 +: BB]), .m0_axi_wlast(m_wlast[0]),
        .m0_axi_wvalid(m_wvalid[0]), .m0_axi_wready(m_wready[0]),
        .m0_axi_bresp(m_bresp[2*0 +: 2]), .m0_axi_bvalid(m_bvalid[0]), .m0_axi_bready(m_bready[0]),
        .m1_axi_araddr(m_araddr[MAW*1 +: MAW]), .m1_axi_arlen(m_arlen[8*1 +: 8]), .m1_axi_arsize(m_arsize[3*1 +: 3]),
        .m1_axi_arburst(m_arburst[2*1 +: 2]), .m1_axi_arcache(m_arcache[4*1 +: 4]), .m1_axi_arprot(m_arprot[3*1 +: 3]),
        .m1_axi_arvalid(m_arvalid[1]), .m1_axi_arready(m_arready[1]),
        .m1_axi_rdata(m_rdata[DMA_W*1 +: DMA_W]), .m1_axi_rresp(m_rresp[2*1 +: 2]), .m1_axi_rlast(m_rlast[1]),
        .m1_axi_rvalid(m_rvalid[1]), .m1_axi_rready(m_rready[1]),
        .m1_axi_awaddr(m_awaddr[MAW*1 +: MAW]), .m1_axi_awlen(m_awlen[8*1 +: 8]), .m1_axi_awsize(m_awsize[3*1 +: 3]),
        .m1_axi_awburst(m_awburst[2*1 +: 2]), .m1_axi_awcache(m_awcache[4*1 +: 4]), .m1_axi_awprot(m_awprot[3*1 +: 3]),
        .m1_axi_awvalid(m_awvalid[1]), .m1_axi_awready(m_awready[1]),
        .m1_axi_wdata(m_wdata[DMA_W*1 +: DMA_W]), .m1_axi_wstrb(m_wstrb[BB*1 +: BB]), .m1_axi_wlast(m_wlast[1]),
        .m1_axi_wvalid(m_wvalid[1]), .m1_axi_wready(m_wready[1]),
        .m1_axi_bresp(m_bresp[2*1 +: 2]), .m1_axi_bvalid(m_bvalid[1]), .m1_axi_bready(m_bready[1]),
        .m2_axi_araddr(m_araddr[MAW*2 +: MAW]), .m2_axi_arlen(m_arlen[8*2 +: 8]), .m2_axi_arsize(m_arsize[3*2 +: 3]),
        .m2_axi_arburst(m_arburst[2*2 +: 2]), .m2_axi_arcache(m_arcache[4*2 +: 4]), .m2_axi_arprot(m_arprot[3*2 +: 3]),
        .m2_axi_arvalid(m_arvalid[2]), .m2_axi_arready(m_arready[2]),
        .m2_axi_rdata(m_rdata[DMA_W*2 +: DMA_W]), .m2_axi_rresp(m_rresp[2*2 +: 2]), .m2_axi_rlast(m_rlast[2]),
        .m2_axi_rvalid(m_rvalid[2]), .m2_axi_rready(m_rready[2]),
        .m2_axi_awaddr(m_awaddr[MAW*2 +: MAW]), .m2_axi_awlen(m_awlen[8*2 +: 8]), .m2_axi_awsize(m_awsize[3*2 +: 3]),
        .m2_axi_awburst(m_awburst[2*2 +: 2]), .m2_axi_awcache(m_awcache[4*2 +: 4]), .m2_axi_awprot(m_awprot[3*2 +: 3]),
        .m2_axi_awvalid(m_awvalid[2]), .m2_axi_awready(m_awready[2]),
        .m2_axi_wdata(m_wdata[DMA_W*2 +: DMA_W]), .m2_axi_wstrb(m_wstrb[BB*2 +: BB]), .m2_axi_wlast(m_wlast[2]),
        .m2_axi_wvalid(m_wvalid[2]), .m2_axi_wready(m_wready[2]),
        .m2_axi_bresp(m_bresp[2*2 +: 2]), .m2_axi_bvalid(m_bvalid[2]), .m2_axi_bready(m_bready[2]),
        .m3_axi_araddr(m_araddr[MAW*3 +: MAW]), .m3_axi_arlen(m_arlen[8*3 +: 8]), .m3_axi_arsize(m_arsize[3*3 +: 3]),
        .m3_axi_arburst(m_arburst[2*3 +: 2]), .m3_axi_arcache(m_arcache[4*3 +: 4]), .m3_axi_arprot(m_arprot[3*3 +: 3]),
        .m3_axi_arvalid(m_arvalid[3]), .m3_axi_arready(m_arready[3]),
        .m3_axi_rdata(m_rdata[DMA_W*3 +: DMA_W]), .m3_axi_rresp(m_rresp[2*3 +: 2]), .m3_axi_rlast(m_rlast[3]),
        .m3_axi_rvalid(m_rvalid[3]), .m3_axi_rready(m_rready[3]),
        .m3_axi_awaddr(m_awaddr[MAW*3 +: MAW]), .m3_axi_awlen(m_awlen[8*3 +: 8]), .m3_axi_awsize(m_awsize[3*3 +: 3]),
        .m3_axi_awburst(m_awburst[2*3 +: 2]), .m3_axi_awcache(m_awcache[4*3 +: 4]), .m3_axi_awprot(m_awprot[3*3 +: 3]),
        .m3_axi_awvalid(m_awvalid[3]), .m3_axi_awready(m_awready[3]),
        .m3_axi_wdata(m_wdata[DMA_W*3 +: DMA_W]), .m3_axi_wstrb(m_wstrb[BB*3 +: BB]), .m3_axi_wlast(m_wlast[3]),
        .m3_axi_wvalid(m_wvalid[3]), .m3_axi_wready(m_wready[3]),
        .m3_axi_bresp(m_bresp[2*3 +: 2]), .m3_axi_bvalid(m_bvalid[3]), .m3_axi_bready(m_bready[3]),
        .pcpi_valid(pcpi_valid), .pcpi_insn(pcpi_insn), .pcpi_rs1(pcpi_rs1), .pcpi_rs2(pcpi_rs2),
        .pcpi_wr(pcpi_wr), .pcpi_rd(pcpi_rd), .pcpi_wait(pcpi_wait), .pcpi_ready(pcpi_ready),
        .irq(irq), .notify_irq(nirq)
    );

    // ------------------------------------------------------ bookkeeping
    integer errors = 0;
    integer seed = 12345;
    integer rd_bursts = 0, wr_bursts = 0;
    reg     inject_rresp = 0, inject_bresp = 0;

    task fail(input [8*96-1:0] msg);
        begin
            errors = errors + 1;
            if (errors <= 20) $display("TB ERROR @%0t: %0s", $time, msg);
        end
    endtask

    function integer rnd(input integer max);   // 0..max
        begin
            rnd = $unsigned($random(seed)) % (max + 1);
        end
    endfunction

    // --------------------------------------------------- memory model
    reg [7:0] mem [0:MEM_BYTES-1];

    // a port's physical address back to the device address (M2a: PA 0x8_0000_0000 + [30:0]
    // for device bit 31); any other high bit set, or a low PA at or above 2 GB, fails
    integer seg_bad = 0;
    function [31:0] to_dva(input [MAW-1:0] pa);
        reg [39:0] p;
        begin
            p = pa;
            if (MAW == 32) to_dva = pa;
            else if (p[35]) begin
                to_dva = {1'b1, p[30:0]};
                if (p[39:36] != 0 || p[34:31] != 0) seg_bad = seg_bad + 1;
            end else begin
                to_dva = p[31:0];
                if (p[39:31] != 0) seg_bad = seg_bad + 1;
            end
        end
    endfunction

    function in_mem(input [31:0] a, input integer len);
        in_mem = a >= MEM_BASE && a + len <= MEM_BASE + MEM_BYTES;
    endfunction

    task check_burst(input [31:0] addr, input [7:0] len, input [2:0] size, input [1:0] burst,
                     input is_write);
        begin
            if (size != $clog2(BB)) fail("burst size is not the bus width");
            if (burst != 2'b01) fail("burst type is not INCR");
            if (len > 8'd15)   fail("burst longer than 16 beats (not AXI3-safe)");
            if (addr % BB != 0) fail("unaligned burst address");
            if ((addr & 32'hFFF) + (len + 1) * BB > 32'h1000) fail("burst crosses 4 KB boundary");
            if (!in_mem(addr, (len + 1) * BB)) fail("burst outside memory model");
        end
    endtask

    // one slave per port (bursts one at a time, random gaps); m0 also
    // carries the descriptor fetches
    genvar gp;
    generate
        for (gp = 0; gp < NP; gp = gp + 1) begin : port
            integer    rb, wb, k;
            reg [31:0] r_addr, w_addr;
            reg [7:0]  r_len, w_len;
            // read channel
            initial begin : rd_slave
                forever begin
                    @(posedge mclk);
                    if (m_arvalid[gp] && m_arready[gp]) begin
                        r_addr = to_dva(m_araddr[MAW*gp +: MAW]);
                        r_len  = m_arlen[8*gp +: 8];
                        check_burst(r_addr, r_len, m_arsize[3*gp +: 3], m_arburst[2*gp +: 2], 0);
                        rd_bursts = rd_bursts + 1;
                        #1 m_arready[gp] = 0;
                        for (rb = 0; rb <= r_len; rb = rb + 1) begin
                            if (!FAST) repeat (rnd(3)) @(posedge mclk);
                            #1;
                            for (k = 0; k < BB; k = k + 1)
                                m_rdata[DMA_W*gp + 8*k +: 8] = in_mem(r_addr + BB*rb + k, 1) ? mem[r_addr + BB*rb + k - MEM_BASE] : 8'hXX;
                            // beat 3, or the last beat of a shorter burst (D = 16: 1-beat rows)
                            m_rresp[2*gp +: 2]  = (inject_rresp && rb == (r_len < 3 ? r_len : 3)) ? 2'b10 : 2'b00;
                            m_rlast[gp]  = rb == r_len;
                            m_rvalid[gp] = 1;
                            @(posedge mclk);
                            while (!m_rready[gp]) @(posedge mclk);
                            #1 m_rvalid[gp] = 0;
                            m_rlast[gp] = 0;
                        end
                    end else begin
                        #1 m_arready[gp] = FAST || rnd(3) != 0;
                    end
                end
            end

            // write channels
            initial begin : wr_slave
                forever begin
                    @(posedge mclk);
                    if (m_wvalid[gp] && !m_awvalid[gp] && w_len === 8'hxx)
                        fail("W beat before any AW");
                    if (m_awvalid[gp] && m_awready[gp]) begin
                        w_addr = to_dva(m_awaddr[MAW*gp +: MAW]);
                        w_len  = m_awlen[8*gp +: 8];
                        check_burst(w_addr, w_len, m_awsize[3*gp +: 3], m_awburst[2*gp +: 2], 1);
                        wr_bursts = wr_bursts + 1;
                        #1 m_awready[gp] = 0;
                        for (wb = 0; wb <= w_len; wb = wb + 1) begin
                            repeat (rnd(3)) @(posedge mclk);
                            #1 m_wready[gp] = 1;
                            @(posedge mclk);
                            while (!m_wvalid[gp]) @(posedge mclk);
                            // 64-bit bus: every beat full; 128-bit: a first / last beat may be half
                            if (DMA_W == 64 ? m_wstrb[BB*gp +: BB] != 8'hFF : m_wstrb[BB*gp +: BB] == 0) fail("bad WSTRB");
                            if (m_wlast[gp] != (wb == w_len))    fail("WLAST on wrong beat");
                            for (k = 0; k < BB; k = k + 1)
                                if (m_wstrb[BB*gp + k]) mem[w_addr + BB*wb + k - MEM_BASE] = m_wdata[DMA_W*gp + 8*k +: 8];
                            #1 m_wready[gp] = 0;
                        end
                        repeat (rnd(4)) @(posedge mclk);
                        #1 m_bresp[2*gp +: 2] = inject_bresp ? 2'b10 : 2'b00;
                        m_bvalid[gp] = 1;
                        @(posedge mclk);
                        while (!m_bready[gp]) @(posedge mclk);
                        #1 m_bvalid[gp] = 0;
                    end else begin
                        #1 m_awready[gp] = rnd(3) != 0;
                    end
                end
            end
        end
    endgenerate

    // ------------------------------------------------ AXI4-Lite master
    reg aw_done, w_done;
    task csr_write(input [7:0] addr, input [31:0] data);
        begin
            @(posedge aclk);
            #1 s_awaddr = addr; s_awvalid = 1; s_wdata = data; s_wvalid = 1;
            aw_done = 0; w_done = 0;
            while (!(aw_done && w_done)) begin
                @(posedge aclk);
                if (s_awvalid && s_awready) aw_done = 1;
                if (s_wvalid && s_wready)   w_done  = 1;
                #1;
                if (aw_done) s_awvalid = 0;
                if (w_done)  s_wvalid  = 0;
            end
            s_bready = 1;
            @(posedge aclk);
            while (!s_bvalid) @(posedge aclk);
            if (s_bresp != 2'b00) fail("CSR write BRESP != OKAY");
            #1 s_bready = 0;
        end
    endtask

    task csr_read(input [7:0] addr, output [31:0] data);
        begin
            @(posedge aclk);
            #1 s_araddr = addr; s_arvalid = 1;
            @(posedge aclk);
            while (!s_arready) @(posedge aclk);
            #1 s_arvalid = 0; s_rready = 1;
            @(posedge aclk);
            while (!s_rvalid) @(posedge aclk);
            data = s_rdata;
            #1 s_rready = 0;
        end
    endtask

    task expect_csr(input [7:0] addr, input [31:0] want, input [8*48-1:0] what);
        reg [31:0] got;
        begin
            csr_read(addr, got);
            if (got !== want) begin
                errors = errors + 1;
                if (errors <= 20)
                    $display("TB ERROR @%0t: %0s = %08x, expected %08x", $time, what, got, want);
            end
        end
    endtask

    // ------------------------------------------------ test helpers
    reg [63:0] a_vec [0:NC*8-1];
    reg [63:0] b_vec [0:NC*8-1];
    reg [31:0] c_vec [0:NC*64-1];

    task load_matrix(input [31:0] addr, input integer vec_base, input is_b);
        integer r, j;
        reg [63:0] w;
        begin
            for (r = 0; r < 8; r = r + 1) begin
                w = is_b ? b_vec[vec_base + r] : a_vec[vec_base + r];
                for (j = 0; j < 8; j = j + 1)
                    mem[addr - MEM_BASE + 8*r + j] = w[8*j +: 8];
            end
        end
    endtask

    task poison(input [31:0] addr, input integer len);
        integer j;
        for (j = 0; j < len; j = j + 1) mem[addr - MEM_BASE + j] = 8'hA5;
    endtask

    function [31:0] mem32(input [31:0] addr);
        mem32 = {mem[addr - MEM_BASE + 3], mem[addr - MEM_BASE + 2],
                 mem[addr - MEM_BASE + 1], mem[addr - MEM_BASE]};
    endfunction

    reg [31:0] status;
    integer    timeout;
    task wait_done(input use_irq);
        begin
            timeout = 0;
            if (use_irq) begin
                while (!irq && timeout < 20000) begin @(posedge aclk); timeout = timeout + 1; end
                csr_read(STATUS, status);
            end else begin
                status = 0;
                while (!status[0] && timeout < 2000) begin
                    csr_read(STATUS, status);
                    timeout = timeout + 1;
                end
            end
            if (!status[0]) fail("timeout waiting for done");
        end
    endtask

    task run(input [31:0] a, input [31:0] b, input [31:0] c, input [2:0] ctrl_extra);
        begin
            csr_write(SRC_A, a);
            csr_write(SRC_B, b);
            csr_write(DST, c);
            csr_write(CTRL, {29'd0, ctrl_extra} | 32'h1);
        end
    endtask

    // check C of case `cs` at address c; guard bytes after it must be untouched
    integer e;
    task check_c(input integer cs, input [31:0] c);
        begin
            for (e = 0; e < 64; e = e + 1)
                if (mem32(c + 4*e) !== c_vec[64*cs + e]) begin
                    errors = errors + 1;
                    if (errors <= 20)
                        $display("TB ERROR case %0d: C[%0d][%0d] = %0d, expected %0d", cs,
                                 e / 8, e % 8, $signed(mem32(c + 4*e)), $signed(c_vec[64*cs + e]));
                end
            for (e = 256; e < 272; e = e + 1)
                if (mem[c - MEM_BASE + e] !== 8'hA5) fail("guard byte after C overwritten");
        end
    endtask

    // ------------------------------------------ PCPI master (PicoRV32 model)
    localparam [2:0] F_TRIGGER = 0, F_STATUS = 1, F_RESET = 2, F_WAIT = 3, F_CYCLES = 4;

    function [31:0] custom0(input [2:0] f3, input [6:0] f7);
        custom0 = {f7, 5'd11, 5'd10, f3, 5'd5, 7'b0001011};   // rd=x5 rs1=x10 rs2=x11
    endfunction

    // Issue one instruction like picorv32 does: hold valid/insn/rs until
    // ready; the core would trap if pcpi_wait were low for 16 cycles.
    integer    pc_cycles, pc_nowait;
    reg [31:0] pc_rd;
    reg        pc_wr;
    task pcpi_exec(input [31:0] insn, input [31:0] rs1, input [31:0] rs2);
        begin
            @(posedge aclk);
            #1 pcpi_valid = 1; pcpi_insn = insn; pcpi_rs1 = rs1; pcpi_rs2 = rs2;
            pc_cycles = 0; pc_nowait = 0;
            @(posedge aclk);
            while (!pcpi_ready && pc_nowait < 16) begin
                pc_nowait = pcpi_wait ? 0 : pc_nowait + 1;
                pc_cycles = pc_cycles + 1;
                @(posedge aclk);
            end
            pc_rd = pcpi_rd;
            pc_wr = pcpi_wr;
            if (!pcpi_ready) pc_cycles = -1;       // would have trapped
            #1 pcpi_valid = 0; pcpi_insn = 0;
        end
    endtask

    task mat_op(input [2:0] f3, input [31:0] rs1, input [31:0] rs2);
        begin
            pcpi_exec(custom0(f3, 7'd0), rs1, rs2);
            if (pc_cycles < 0) fail("PCPI instruction timed out (would trap)");
        end
    endtask

    // descriptor {A, B, DIM, 0} at d
    task put_desc(input [31:0] d, input [31:0] a, input [31:0] b, input [31:0] dimv);
        integer j;
        reg [127:0] w;
        begin
            w = {32'd0, dimv, b, a};
            for (j = 0; j < 16; j = j + 1) mem[d - MEM_BASE + j] = w[8*j +: 8];
        end
    endtask


    // ==================================================== new ISA helpers
    localparam [7:0] V_OP = 0, V_LEN = 1, V_DST = 2, V_TYPES = 3, V_MOD = 4, V_SCALE = 5,
                     V_SHIFT = 6, V_ZP = 7, V_LO = 8, V_HI = 9;
    localparam [2:0] VADD = 0, VSUB = 1, VMUL = 2, VMAX = 3, VMIN = 4, VCOPY = 5;
    localparam [1:0] T8 = 0, T16 = 1, T32 = 2;
    localparam [7:0] K_LD_ROWS = 0, K_LD_RB = 1, K_LD_PITCH = 2, K_LD_MODE = 3,
                     K_ST_ROWS = 4, K_ST_RB = 5, K_ST_PITCH = 6,
                     K_EX_REP = 7, K_EX_BSTEP = 8, K_EX_CSTEP = 9, K_EX_CROW = 10;
    localparam [3:0] M_A = 1, M_B = 2, M_C = 3;
    localparam integer SW = 131072 / D, CW = 262144 / (4 * D);   // SPAD / ACC words

    task n_op(input [2:0] f3, input [31:0] rs1, input [31:0] rs2);
        begin
            pcpi_exec(custom0(f3, 7'd1), rs1, rs2);
            if (pc_cycles < 0) fail("new-ISA instruction timed out (would trap)");
        end
    endtask
    task cfg(input [7:0] key, input [31:0] v); n_op(3'd0, key, v); endtask
    task ld(input [31:0] ddr, input [3:0] m, input [15:0] w); n_op(3'd1, ddr, {m, 12'd0, w}); endtask
    task st(input [31:0] ddr, input [3:0] m, input [15:0] w); n_op(3'd2, ddr, {m, 12'd0, w}); endtask
    task ex(input [15:0] a, input [15:0] b, input [15:0] c, input [11:0] kt, input acc);
        n_op(3'd3, {b, a}, {3'd0, acc, kt, c});
    endtask
    reg [31:0] xst;
    task fence(input [3:0] mask); begin n_op(3'd4, mask, 0); xst = pc_rd; end endtask
    task cfg_ld(input integer rows, input integer rb, input integer pitch, input integer mode);
        begin cfg(K_LD_ROWS, rows); cfg(K_LD_RB, rb); cfg(K_LD_PITCH, pitch); cfg(K_LD_MODE, mode); end
    endtask
    task cfg_st(input integer rows, input integer rb, input integer pitch);
        begin cfg(K_ST_ROWS, rows); cfg(K_ST_RB, rb); cfg(K_ST_PITCH, pitch); end
    endtask
    task cfg_ex(input integer r, input integer bstep, input integer cstep, input integer crow);
        begin cfg(K_EX_REP, r); cfg(K_EX_BSTEP, bstep); cfg(K_EX_CSTEP, cstep); cfg(K_EX_CROW, crow); end
    endtask

    // direct views of the unit's memories (bank = upper half)
    reg [AW-1:0] cmp_h, cmp_r;
    task hw_a_set(input integer w, input [8*D-1:0] v);
        if (w < SW/2) dut.spad_a.bank[0].ram.ram_block[w] = v; else dut.spad_a.bank[1].ram.ram_block[w - SW/2] = v;
    endtask
    function [8*D-1:0] hw_a(input integer w); hw_a = w < SW/2 ? dut.spad_a.bank[0].ram.ram_block[w] : dut.spad_a.bank[1].ram.ram_block[w - SW/2]; endfunction
    function [8*D-1:0] hw_b(input integer w); hw_b = w < SW/2 ? dut.spad_b.bank[0].ram.ram_block[w] : dut.spad_b.bank[1].ram.ram_block[w - SW/2]; endfunction
    function [AW-1:0]  hw_c(input integer w); hw_c = w < CW/2 ? dut.accm.bank[0].ram.ram_block[w]   : dut.accm.bank[1].ram.ram_block[w - CW/2];   endfunction

    // ================================================ descriptor lists (D2)
    // 64-byte descriptors (sa_defs.vh DESC_*, docs/double_buffer_design.md §8.6)
    // written into the memory model; submitted with mat_submit (funct3 = 6)
    localparam [31:0] DL = MEM_BASE + 32'h19000;           // list area 0x19000 .. 0x1FFFF
    localparam [7:0]  DS_LD = 8'h01, DS_ST = 8'h02, DS_EX = 8'h03, DS_VE = 8'h04,
                      DS_FENCE = 8'h10, DS_JUMP = 8'h11, DS_END = 8'h12;
    reg        gemm_via_list = 0, rs_via_list = 0;
    reg [31:0] dl_base;
    integer    dl_n, desc_checks = 0;
    function [31:0] la(input [3:0] m, input integer w); la = {m, 12'd0, w[15:0]}; endfunction
    task put64(input [31:0] a, input [63:0] v);
        integer j;
        for (j = 0; j < 8; j = j + 1) mem[a - MEM_BASE + j] = v[8*j +: 8];
    endtask
    task dl_begin(input [31:0] base); begin dl_base = base; dl_n = 0; end endtask
    // append a descriptor: header {tag, flags, opcode}, words 1..5 (6, 7 = 0)
    task d_put(input [7:0] op, input [7:0] fl, input [63:0] w1, input [63:0] w2, input [63:0] w3,
               input [63:0] w4, input [63:0] w5);
        begin
            put64(dl_base + 64 * dl_n,      {dl_n[31:0], 16'd0, fl, op});
            put64(dl_base + 64 * dl_n + 8,  w1);
            put64(dl_base + 64 * dl_n + 16, w2);
            put64(dl_base + 64 * dl_n + 24, w3);
            put64(dl_base + 64 * dl_n + 32, w4);
            put64(dl_base + 64 * dl_n + 40, w5);
            put64(dl_base + 64 * dl_n + 48, 0);
            put64(dl_base + 64 * dl_n + 56, 0);
            dl_n = dl_n + 1;
        end
    endtask
    // fl: [0] RELOC, [2:1] BASESEL, [3] FENCE_BEFORE
    task d_ld(input [31:0] ddr, input [31:0] laddr, input [15:0] rows, input [15:0] rb,
              input [31:0] pitch, input [1:0] mode, input [7:0] fl);
        d_put(DS_LD, fl, {32'd0, ddr}, {rb, rows, laddr}, {30'd0, mode, pitch}, 0, 0);
    endtask
    task d_st(input [31:0] ddr, input [31:0] laddr, input [15:0] rows, input [15:0] rb,
              input [31:0] pitch, input [7:0] fl);
        d_put(DS_ST, fl, {32'd0, ddr}, {rb, rows, laddr}, {32'd0, pitch}, 0, 0);
    endtask
    task d_ex(input [15:0] a, input [15:0] b, input [15:0] c, input [11:0] kt, input acc,
              input [11:0] rep, input [15:0] bstep, input [15:0] cstep, input [15:0] crow);
        d_put(DS_EX, 8'd0, {3'd0, acc, kt, c, b, a}, {crow, cstep, bstep, 4'd0, rep}, 0, 0, 0);
    endtask
    task d_ve(input [31:0] src1, input [31:0] src2, input [31:0] dst, input [31:0] len,
              input [7:0] op, input [5:0] types, input [15:0] period, input [15:0] scale,
              input [4:0] shift, input [31:0] zp, input [31:0] lo, input [31:0] hi);
        d_put(DS_VE, 8'd0, {src2, src1}, {len, dst},
              {11'd0, shift, scale, period, 2'd0, types, op}, {lo, zp}, {32'd0, hi});
    endtask
    task d_fence(input [3:0] mask);      d_put(DS_FENCE, 8'd0, {60'd0, mask}, 0, 0, 0, 0); endtask
    task d_jump(input [31:0] target);    d_put(DS_JUMP, 8'd0, {32'd0, target}, 0, 0, 0, 0); endtask
    task d_end(input [31:0] status);     d_put(DS_END, 8'd0, {32'd0, status}, 0, 0, 0, 0); endtask
    task submit(input [31:0] list, input [31:0] count);
        begin
            n_op(3'd6, list, count);
        end
    endtask
    task desc_true(input cond, input [8*56-1:0] what);
        begin
            desc_checks = desc_checks + 1;
            if (!cond) fail(what);
        end
    endtask

    // --------------------------------------------------- tiled GEMM test
    reg signed [7:0]  GA [0:127][0:127];
    reg signed [7:0]  GB [0:127][0:127];
    reg signed [31:0] GBIAS [0:127][0:127];
    integer gi, gj, gk, gt, gbk, gti, gtj;
    reg signed [31:0] gsum, ggot;
    integer gemm_cycles, gemm_cycles_main, gemm_cycles_list;
    task gemm(input integer M, input integer N, input integer K, input [31:0] aa, input [31:0] ba,
              input [31:0] ca, input integer use_bias, input [31:0] biasa);
        integer t0;
        begin
            for (gi = 0; gi < M; gi = gi + 1) for (gk = 0; gk < K; gk = gk + 1) begin
                GA[gi][gk] = $random(seed); mem[aa - MEM_BASE + gi*K + gk] = GA[gi][gk];
            end
            for (gk = 0; gk < K; gk = gk + 1) for (gj = 0; gj < N; gj = gj + 1) begin
                GB[gk][gj] = $random(seed); mem[ba - MEM_BASE + gk*N + gj] = GB[gk][gj];
            end
            for (gi = 0; gi < M; gi = gi + 1) for (gj = 0; gj < N; gj = gj + 1) begin
                GBIAS[gi][gj] = use_bias ? $random(seed) >>> 8 : 0;
                {mem[biasa - MEM_BASE + 4*(gi*N + gj) + 3], mem[biasa - MEM_BASE + 4*(gi*N + gj) + 2],
                 mem[biasa - MEM_BASE + 4*(gi*N + gj) + 1], mem[biasa - MEM_BASE + 4*(gi*N + gj)]} = GBIAS[gi][gj];
            end
            poison(ca, 4*M*N + 16);
            t0 = $time;
            // B resident: one INTERLEAVE load of the whole K x N matrix puts
            // column strip jt at SPAD_B word jt*K (word k = B[k][D*jt .. D*jt+D-1])
            if (gemm_via_list) begin                                       // the same commands as a list
                dl_begin(DL);
                d_ld(ba, la(M_B, 0), K, N, N, 1, 0);
                for (gti = 0; gti < M/D; gti = gti + 1) begin
                    gbk = gti % 2;
                    d_ld(aa + gti*D*K, la(M_A, gbk * SW/2), D, K, K, 1, 0);
                    if (use_bias) d_ld(biasa + gti*D*4*N, la(M_C, gbk * CW/2), D, 4*N, 4*N, 0, 0);
                    d_ex(gbk * SW/2, 0, gbk * CW/2, K/D, use_bias, N/D, K, 1, N/D);
                    d_st(ca + gti*D*4*N, la(M_C, gbk * CW/2), D, 4*N, 4*N, 0);
                end
                d_end(32'h600D_0000 + M);
                submit(DL, 0);
            end else begin
            cfg_ld(K, N, N, 1);
            ld(ba, M_B, 0);
            // M2: one mat_exec per A strip computes its N/D C tiles, laid out
            // row-major in ACC (tile j row i at word j + i*N/D), so one store
            // writes the whole D x N strip of C
            cfg_ex(N/D, K, 1, N/D);
            cfg_st(D, 4*N, 4*N);
            for (gti = 0; gti < M/D; gti = gti + 1) begin
                gbk = gti % 2;                                             // strips alternate banks
                cfg_ld(D, K, K, 1);
                ld(aa + gti*D*K, M_A, gbk * SW/2);
                if (use_bias) begin
                    cfg_ld(D, 4*N, 4*N, 0);                                // bias strip, same layout as C
                    ld(biasa + gti*D*4*N, M_C, gbk * CW/2);
                end
                ex(gbk * SW/2, 0, gbk * CW/2, K/D, use_bias);
                st(ca + gti*D*4*N, M_C, gbk * CW/2);
            end
            end
            fence(0);
            gemm_cycles = ($time - t0) / 10;
            cfg_ex(1, 0, 0, 1);                                            // back to single tiles
            if (xst[1]) fail("GEMM: sticky error");
            for (gi = 0; gi < M; gi = gi + 1) for (gj = 0; gj < N; gj = gj + 1) begin
                gsum = GBIAS[gi][gj];
                for (gk = 0; gk < K; gk = gk + 1) gsum = gsum + GA[gi][gk] * GB[gk][gj];
                ggot = mem32(ca + 4*(gi*N + gj));
                if (ggot !== gsum) begin
                    errors = errors + 1;
                    if (errors <= 20) $display("TB ERROR GEMM %0dx%0dx%0d C[%0d][%0d] = %0d, expected %0d",
                                               M, N, K, gi, gj, ggot, gsum);
                end
            end
            for (gi = 4*M*N; gi < 4*M*N + 16; gi = gi + 1)
                if (mem[ca - MEM_BASE + gi] !== 8'hA5) fail("GEMM: guard after C overwritten");
        end
    endtask

    // ------------------------------------------ random stream vs reference
    reg [8*D-1:0] sh_a [0:SW-1];
    reg [8*D-1:0] sh_b [0:SW-1];
    reg [AW-1:0]  sh_c [0:CW-1];
    localparam [31:0] RS = MEM_BASE + 32'h30000, RD = MEM_BASE + 32'h38000;   // 32 KB each
    reg [7:0] rd_sh [0:32767];
    integer   ri, rj;
    reg [8*D-1:0] rk;
    reg [31:0] ext_rd;

    task ref_ld(input [31:0] d, input [3:0] m, input integer w, input integer rows, input integer rb,
                input integer pitch, input integer mode);
        integer rr, bb, wd, byt, wb_, wpr;
        begin
            wb_ = m == M_C ? 4*D : D;
            wpr = (rb + wb_ - 1) / wb_;
            for (rr = 0; rr < rows; rr = rr + 1)
                for (bb = 0; bb < rb; bb = bb + 1) begin
                    wd  = mode ? w + (bb / wb_) * rows + rr : w + rr * wpr + bb / wb_;
                    byt = bb % wb_;
                    if (m == M_A) sh_a[wd][8*byt +: 8] = mem[d - MEM_BASE + rr*pitch + bb];
                    if (m == M_B) sh_b[wd][8*byt +: 8] = mem[d - MEM_BASE + rr*pitch + bb];
                    if (m == M_C) sh_c[wd][8*byt +: 8] = mem[d - MEM_BASE + rr*pitch + bb];
                end
        end
    endtask
    task ref_st(input [31:0] d, input [3:0] m, input integer w, input integer rows, input integer rb,
                input integer pitch);
        integer rr, bb, wd, byt, wb_, wpr;
        begin
            wb_ = m == M_C ? 4*D : D;
            wpr = (rb + wb_ - 1) / wb_;
            for (rr = 0; rr < rows; rr = rr + 1)
                for (bb = 0; bb < rb; bb = bb + 1) begin
                    wd  = w + rr * wpr + bb / wb_;
                    byt = bb % wb_;
                    rd_sh[d - RD + rr*pitch + bb] = m == M_A ? sh_a[wd][8*byt +: 8] :
                                                    m == M_B ? sh_b[wd][8*byt +: 8] : sh_c[wd][8*byt +: 8];
                end
        end
    endtask
    task ref_ex(input integer a, input integer b, input integer c, input integer kt, input integer acc,
                input integer R, input integer bstep, input integer cstep, input integer crow);
        reg signed [31:0] res [0:D-1][0:D-1];
        integer i, j, k, r, bb, cc;
        begin
            for (r = 0; r < R; r = r + 1) begin                 // tiles run in order
                bb = b + r * bstep;
                cc = c + r * cstep;
                for (i = 0; i < D; i = i + 1) for (j = 0; j < D; j = j + 1) begin
                    res[i][j] = acc ? $signed(sh_c[cc + i*crow][32*j +: 32]) : 0;
                    for (k = 0; k < kt*D; k = k + 1)
                        res[i][j] = res[i][j] + $signed(sh_a[a + (k/D)*D + i][8*(k%D) +: 8]) *
                                                $signed(sh_b[bb + k][8*j +: 8]);
                end
                for (i = 0; i < D; i = i + 1) for (j = 0; j < D; j = j + 1) sh_c[cc + i*crow][32*j +: 32] = res[i][j];
            end
        end
    endtask

    // words near the start, the bank boundary and the end: frequent bank conflicts
    function integer pick(input integer depth, input integer span);
        integer v;
        begin
            case (rnd(2))
                0: v = rnd(48);
                1: v = depth/2 - 24 + rnd(48);
                default: v = depth - span - rnd(24);
            endcase
            if (v > depth - span) v = depth - span;
            if (v < 0) v = 0;
            pick = v;
        end
    endfunction

    integer n_ld, n_ex, n_st, n_ve;
    task random_stream(input integer ncmd);
        integer c, typ, m, mode, rows, rb, pitch, w, span, d, kt, a, b, cc, acc, er, ebs, ecs, ecr;
        integer vit, vot, vgr, vop, vm1, vm2, vmd, vw1, vw2, vwd, vper;
        integer vrelu, vrq, vsc, vsh, vzp;
        begin
            n_ld = 0; n_ex = 0; n_st = 0; n_ve = 0;
            for (ri = 0; ri < SW; ri = ri + 1) begin
                for (rj = 0; rj < D/4; rj = rj + 1) begin
                    sh_a[ri][32*rj +: 32] = $random(seed);
                    sh_b[ri][32*rj +: 32] = $random(seed);
                end
                if (ri < SW/2) begin dut.spad_a.bank[0].ram.ram_block[ri] = sh_a[ri]; dut.spad_b.bank[0].ram.ram_block[ri] = sh_b[ri]; end
                else begin dut.spad_a.bank[1].ram.ram_block[ri - SW/2] = sh_a[ri]; dut.spad_b.bank[1].ram.ram_block[ri - SW/2] = sh_b[ri]; end
            end
            for (ri = 0; ri < CW; ri = ri + 1) begin
                for (rj = 0; rj < D; rj = rj + 1) sh_c[ri][32*rj +: 32] = $random(seed) >>> 6;
                if (ri < CW/2) dut.accm.bank[0].ram.ram_block[ri] = sh_c[ri]; else dut.accm.bank[1].ram.ram_block[ri - CW/2] = sh_c[ri];
            end
            for (ri = 0; ri < 32768; ri = ri + 1) begin
                mem[RS - MEM_BASE + ri] = $random(seed);
                mem[RD - MEM_BASE + ri] = $random(seed);
                rd_sh[ri] = mem[RD - MEM_BASE + ri];
            end
            if (rs_via_list) dl_begin(DL);
            for (c = 0; c < ncmd; c = c + 1) begin
                typ = rnd(12);
                if (typ <= 3) begin                                   // LD
                    m = 1 + rnd(2);
                    mode = m != M_C && rnd(2) == 0;
                    rows = 1 + rnd(7); rb = 8 * (1 + rnd(7)); pitch = rb + 8 * rnd(3);
                    if (mode && rb % D) begin                      // INTERLEAVE rows: whole D-byte chunks
                        pitch = pitch + D - rb % D; rb = rb + D - rb % D;
                    end
                    span = mode ? ((rb + D - 1) / D) * rows : rows * ((rb + (m == M_C ? 4*D : D) - 1) / (m == M_C ? 4*D : D));
                    w = pick(m == M_C ? CW : SW, span);
                    d = RS + 8 * rnd((32768 - rows * pitch) / 8 - 1);
                    if (rs_via_list) d_ld(d, la(m, w), rows, rb, pitch, mode, 0);
                    else begin cfg_ld(rows, rb, pitch, mode); ld(d, m, w); end
                    ref_ld(d, m, w, rows, rb, pitch, mode);
                    n_ld = n_ld + 1;
                end else if (typ <= 6) begin                          // EX (M2: 1-4 tiles, random strides)
                    kt = 1 + rnd(3);
                    er = 1 + rnd(3); ebs = rnd(40); ecs = 1 + rnd(9); ecr = 1 + rnd(9);
                    a = pick(SW, kt*D); b = pick(SW, (er - 1)*ebs + kt*D);
                    cc = pick(CW, (er - 1)*ecs + (D-1)*ecr + 1); acc = rnd(1);
                    if (rs_via_list) d_ex(a, b, cc, kt, acc, er, ebs, ecs, ecr);
                    else begin cfg_ex(er, ebs, ecs, ecr); ex(a, b, cc, kt, acc); end
                    ref_ex(a, b, cc, kt, acc, er, ebs, ecs, ecr);
                    n_ex = n_ex + 1;
                end else if (typ >= 10) begin                         // VE (M3)
                    vit = rnd(2); vot = rnd(2); vgr = 1 + rnd(12); vop = rnd(5);
                    if (vop == VMUL && vit == T32) vop = VADD;
                    vm1 = vit == T32 ? M_C : 1 + rnd(1);
                    vm2 = vit == T32 ? M_C : 1 + rnd(1);
                    vmd = vot == T32 ? M_C : 1 + rnd(1);
                    vw1 = pick(vm1 == M_C ? CW : SW, vgr * vwpg(vit));
                    vw2 = pick(vm2 == M_C ? CW : SW, vgr * vwpg(vit));
                    // destination away from the sources (partial overlap is undefined)
                    vwd = (vmd == M_C ? CW : SW) / 4 + rnd(200);
                    vper = rnd(3);
                    vrelu = rnd(1); vrq = rnd(1);
                    vsc = $signed(rnd(4000)) - 2000; vsh = rnd(20); vzp = $signed(rnd(200)) - 100;
                    if (rs_via_list)
                        d_ve(la(vm1, vw1), la(vm2, vw2), la(vmd, vwd), vgr * D, {2'b00, vrq[0], vrelu[0], 1'b0, vop[2:0]},
                             {vot[1:0], vit[1:0]}, vper, vsc, vsh, vzp, 32'h8000_0000, 32'h7FFF_FFFF);
                    else
                        vrun(vm1, vw1, vm2, vw2, vmd, vwd, vgr, vop, vrelu, vrq, vit, vot, vper,
                             vsc, vsh, vzp, -32'sd2147483648, 32'sd2147483647);
                    ref_ve(vm1, vw1, vm2, vw2, vmd, vwd, vgr, vop, vrelu[0], vrq[0], vit, vot,
                           vper, vsc, vsh, vzp, -32'sd2147483648, 32'sd2147483647);
                    n_ve = n_ve + 1;
                end else begin                                        // ST
                    m = 1 + rnd(2);
                    rows = 1 + rnd(3); rb = 8 * (1 + rnd(7)); pitch = rb + 8 * rnd(2);
                    span = rows * ((rb + (m == M_C ? 4*D : D) - 1) / (m == M_C ? 4*D : D));
                    w = pick(m == M_C ? CW : SW, span);
                    d = RD + 8 * rnd((32768 - rows * pitch) / 8 - 1);
                    if (rs_via_list) d_st(d, la(m, w), rows, rb, pitch, 0);
                    else begin cfg_st(rows, rb, pitch); st(d, m, w); end
                    ref_st(d, m, w, rows, rb, pitch);
                    n_st = n_st + 1;
                end
            end
            if (rs_via_list) begin                                 // the whole stream as one list
                d_end(32'h5EED);
                submit(DL, 0);
            end
            fence(0);
            cfg_ex(1, 0, 0, 1);
            if (xst[1]) fail("random stream: sticky error");
            for (ri = 0; ri < SW; ri = ri + 1) begin
                // function results go through regs first: xsim can report a
                // false mismatch when `!==` compares a function result directly
                cmp_h = hw_a(ri); cmp_r = sh_a[ri];
                if (cmp_h !== cmp_r) begin errors = errors + 1; if (errors <= 20) $display("TB ERROR random: SPAD_A[%0d] = %h, expected %h", ri, cmp_h, cmp_r); end
                cmp_h = hw_b(ri); cmp_r = sh_b[ri];
                if (cmp_h !== cmp_r) begin errors = errors + 1; if (errors <= 20) $display("TB ERROR random: SPAD_B[%0d] = %h, expected %h", ri, cmp_h, cmp_r); end
            end
            for (ri = 0; ri < CW; ri = ri + 1) begin
                cmp_h = hw_c(ri); cmp_r = sh_c[ri];
                if (cmp_h !== cmp_r) begin errors = errors + 1; if (errors <= 20) $display("TB ERROR random: ACC[%0d] = %h, expected %h", ri, cmp_h, cmp_r); end
            end
            for (ri = 0; ri < 32768; ri = ri + 1)
                if (mem[RD - MEM_BASE + ri] !== rd_sh[ri]) begin
                    errors = errors + 1; if (errors <= 20) $display("TB ERROR random: DDR RD+%0d", ri);
                end
        end
    endtask


    // ============================================== vector engine (M3)
    task v_op(input [2:0] f3, input [31:0] rs1, input [31:0] rs2);
        begin
            pcpi_exec(custom0(f3, 7'd2), rs1, rs2);
            if (pc_cycles < 0) fail("vector instruction timed out (would trap)");
        end
    endtask
    task vcfg(input [7:0] key, input [31:0] v); v_op(3'd0, key, v); endtask
    // full vector command: all parameters, then vec_run
    task vrun(input [3:0] m1, input integer w1, input [3:0] m2, input integer w2, input [3:0] md, input integer wd,
              input integer groups, input [2:0] op, input relu, input requant, input [1:0] it, input [1:0] ot,
              input integer period, input integer scale, input integer shift, input integer zp,
              input integer lo, input integer hi);
        begin
            vcfg(V_OP, {requant, relu, 1'b0, op}); vcfg(V_LEN, groups * D); vcfg(V_DST, {md, 12'd0, wd[15:0]});
            vcfg(V_TYPES, {ot, it}); vcfg(V_MOD, period); vcfg(V_SCALE, scale); vcfg(V_SHIFT, shift);
            vcfg(V_ZP, zp); vcfg(V_LO, lo); vcfg(V_HI, hi);
            v_op(3'd1, {m1, 12'd0, w1[15:0]}, {m2, 12'd0, w2[15:0]});
        end
    endtask

    function integer vwpg(input [1:0] t); vwpg = t == T16 ? 2 : 1; endfunction
    function [AW-1:0] shg(input [3:0] m, input integer w);
        shg = m == M_A ? {{AW-8*D{1'b0}}, sh_a[w]} : m == M_B ? {{AW-8*D{1'b0}}, sh_b[w]} : sh_c[w];
    endfunction
    function signed [31:0] relem(input [3:0] m, input integer base, input [1:0] t, input integer e);
        reg [AW-1:0] w0, w1;
        begin
            w0 = shg(m, base); w1 = shg(m, base + 1);
            if (t == T8)       relem = $signed(w0[8*e +: 8]);
            else if (t == T16) relem = e < D/2 ? $signed(w0[16*e +: 16]) : $signed(w1[16*(e - D/2) +: 16]);
            else               relem = $signed(w0[32*e +: 32]);
        end
    endfunction
    function signed [63:0] clampv(input signed [63:0] x, input signed [63:0] lo_, input signed [63:0] hi_);
        clampv = x < lo_ ? lo_ : x > hi_ ? hi_ : x;
    endfunction
    // the arithmetic of one element (also the golden model of the quantized GEMM)
    function signed [31:0] vcalc(input signed [31:0] a, input signed [31:0] b, input [2:0] op, input relu,
                                 input requant, input [1:0] ot, input integer scale, input integer shift,
                                 input integer zp, input integer lo, input integer hi);
        reg signed [63:0] r, q;
        begin
            case (op)
                VADD: r = clampv(a + b, -64'sd2147483648, 64'sd2147483647);
                VSUB: r = clampv(a - b, -64'sd2147483648, 64'sd2147483647);
                VMUL: r = $signed(a[15:0]) * $signed(b[15:0]);
                VMAX: r = a > b ? a : b;
                VMIN: r = a < b ? a : b;
                default: r = a;
            endcase
            if (relu && r < 0) r = 0;
            q = requant ? ((r * $signed(scale[15:0]) + (shift == 0 ? 0 : (64'sd1 <<< (shift - 1)))) >>> shift) + zp : r;
            q = clampv(q, lo, hi);
            vcalc = clampv(q, ot == T8 ? -128 : ot == T16 ? -32768 : -64'sd2147483648,
                              ot == T8 ?  127 : ot == T16 ?  32767 :  64'sd2147483647);
        end
    endfunction
    reg signed [31:0] vres [0:4095][0:D-1];
    task ref_ve(input [3:0] m1, input integer w1, input [3:0] m2, input integer w2, input [3:0] md, input integer wd,
                input integer groups, input [2:0] op, input relu, input requant, input [1:0] it, input [1:0] ot,
                input integer period, input integer scale, input integer shift, input integer zp,
                input integer lo, input integer hi);
        integer g, g2, e;
        reg signed [31:0] ea, eb;
        reg [AW-1:0] x0, x1;
        begin
            for (g = 0; g < groups; g = g + 1) begin
                g2 = period == 0 ? g : period == 1 ? 0 : g % period;
                for (e = 0; e < D; e = e + 1) begin
                    // one relem call per statement: xsim returns the last call's
                    // value for every call of a static function in one expression
                    ea = relem(m1, w1 + g * vwpg(it), it, e);
                    eb = op == VCOPY ? 0 : relem(m2, w2 + g2 * vwpg(it), it, e);
                    vres[g][e] = vcalc(ea, eb, op, relu, requant, ot, scale, shift, zp, lo, hi);
                end
            end
            for (g = 0; g < groups; g = g + 1) begin
                x0 = 0; x1 = 0;
                for (e = 0; e < D; e = e + 1)
                    if (ot == T8)       x0[8*e +: 8] = vres[g][e][7:0];
                    else if (ot == T16) begin if (e < D/2) x0[16*e +: 16] = vres[g][e][15:0]; else x1[16*(e - D/2) +: 16] = vres[g][e][15:0]; end
                    else                x0[32*e +: 32] = vres[g][e];
                if (md == M_A) begin sh_a[wd + g * vwpg(ot)] = x0[8*D-1:0]; if (ot == T16) sh_a[wd + 2*g + 1] = x1[8*D-1:0]; end
                if (md == M_B) begin sh_b[wd + g * vwpg(ot)] = x0[8*D-1:0]; if (ot == T16) sh_b[wd + 2*g + 1] = x1[8*D-1:0]; end
                if (md == M_C) sh_c[wd + g] = x0;
            end
        end
    endtask

    // ---- quantized GEMM: int8 C = requant(relu(A x B + bias)), fused on the chip
    //      mode 0: VE adds the bias vector (period N/8) + RELU + REQUANT
    //      mode 1: bias rows preloaded into ACC, EX accumulates, VE does RELU + REQUANT (COPY)
    integer qgemm_cycles, qgemm_cycles_first;
    task qgemm(input integer M, input integer N, input integer K, input integer mode,
               input integer scale, input integer shift, input integer zp);
        localparam [31:0] QA = MEM_BASE + 32'h20000, QB = MEM_BASE + 32'h22000,
                          QC = MEM_BASE + 32'h24000, QBIAS = MEM_BASE + 32'h28000;
        integer t0, i, j, k, bk, vb;
        reg signed [31:0] acc32;
        reg signed [31:0] qexp;
        begin
            for (i = 0; i < M; i = i + 1) for (k = 0; k < K; k = k + 1) begin
                GA[i][k] = $random(seed); mem[QA - MEM_BASE + i*K + k] = GA[i][k];
            end
            for (k = 0; k < K; k = k + 1) for (j = 0; j < N; j = j + 1) begin
                GB[k][j] = $random(seed); mem[QB - MEM_BASE + k*N + j] = GB[k][j];
            end
            for (j = 0; j < N; j = j + 1) begin                  // bias vector (and its M replicated rows)
                GBIAS[0][j] = $random(seed) >>> 14;
                for (i = 0; i < M; i = i + 1) begin
                    GBIAS[i][j] = GBIAS[0][j];
                    {mem[QBIAS - MEM_BASE + 4*(i*N + j) + 3], mem[QBIAS - MEM_BASE + 4*(i*N + j) + 2],
                     mem[QBIAS - MEM_BASE + 4*(i*N + j) + 1], mem[QBIAS - MEM_BASE + 4*(i*N + j)]} = GBIAS[0][j];
                end
            end
            poison(QC, M*N + 16);
            t0 = $time;
            vb = CW/2 - N/D;                                     // bias vector: end of ACC bank 0
            cfg_ld(K, N, N, 1); ld(QB, M_B, 0);                  // resident B
            if (mode == 0) begin cfg_ld(1, 4*N, 4*N, 0); ld(QBIAS, M_C, vb); end
            cfg_ex(N/D, K, 1, N/D);
            cfg_st(D, N, N);                                     // int8 strip: D rows of N bytes
            for (i = 0; i < M/D; i = i + 1) begin
                bk = i % 2;
                cfg_ld(D, K, K, 1);
                ld(QA + i*D*K, M_A, bk * SW/2);
                if (mode == 1) begin cfg_ld(D, 4*N, 4*N, 0); ld(QBIAS + i*D*4*N, M_C, bk * CW/2); end
                ex(bk * SW/2, 0, bk * CW/2, K/D, mode == 1);
                if (mode == 0)
                    vrun(M_C, bk * CW/2, M_C, vb, M_A, bk * SW/2 + SW/4, N, VADD, 1, 1, T32, T8,
                         N/D, scale, shift, zp, -32'sd2147483648, 32'sd2147483647);
                else
                    vrun(M_C, bk * CW/2, M_C, 0, M_A, bk * SW/2 + SW/4, N, VCOPY, 1, 1, T32, T8,
                         0, scale, shift, zp, -32'sd2147483648, 32'sd2147483647);
                st(QC + i*D*N, M_A, bk * SW/2 + SW/4);
            end
            fence(0);
            qgemm_cycles = ($time - t0) / 10;
            cfg_ex(1, 0, 0, 1);
            if (xst[1]) fail("quantized GEMM: sticky error");
            for (i = 0; i < M; i = i + 1) for (j = 0; j < N; j = j + 1) begin
                acc32 = GBIAS[i][j];
                for (k = 0; k < K; k = k + 1) acc32 = acc32 + GA[i][k] * GB[k][j];
                qexp = vcalc(acc32, 0, VCOPY, 1, 1, T8, scale, shift, zp, -32'sd2147483648, 32'sd2147483647);
                if ($signed(mem[QC - MEM_BASE + i*N + j]) !== qexp[7:0] && mem[QC - MEM_BASE + i*N + j] !== qexp[7:0]) begin
                    errors = errors + 1;
                    if (errors <= 20) $display("TB ERROR qGEMM mode %0d C[%0d][%0d] = %0d, expected %0d",
                                               mode, i, j, $signed(mem[QC - MEM_BASE + i*N + j]), qexp);
                end
            end
            for (i = M*N; i < M*N + 16; i = i + 1)
                if (mem[QC - MEM_BASE + i] !== 8'hA5) fail("quantized GEMM: guard overwritten");
        end
    endtask

    // ============================================ performance counters (P1)
    // docs/perf_counters_and_desc_dma_plan.md §1.6: exact invariants after
    // GEMMs with known command / tile / byte counts
    localparam integer NPC = 32;
    localparam integer PC_CYCLES = 0, PC_CMD_LD = 1, PC_CMD_ST = 2, PC_CMD_EX = 3, PC_CMD_VE = 4,
                       PC_HAZ_LD = 7, PC_HAZ_ST = 8, PC_HAZ_EX = 9, PC_HAZ_VE = 10,
                       PC_STARVE = 12, PC_ALL_IDLE = 13,
                       PC_EX_STEP = 14, PC_EX_USEFUL = 15, PC_EX_TILES = 17,
                       PC_LD_BUSY = 18, PC_LD_BEATS = 19, PC_ST_BUSY = 21, PC_ST_BEATS = 22,
                       PC_VE_ACTIVE = 24, PC_VE_GROUPS = 27;
    reg  [31:0] pc_a [0:NPC-1];
    reg  [31:0] pc_b [0:NPC-1];
    reg  [31:0] pc_csr;
    integer     perf_t0, perf_win, pi, perf_checks = 0;

    task perf_ctl(input [1:0] f);                    // mat_perf control: [0] clear, [1] enable
        begin
            pcpi_exec(custom0(3'd5, 7'd1), 32'h8000_0000, {30'd0, f});
            if (pc_cycles < 0) fail("mat_perf control timed out (would trap)");
            if (pc_rd !== (PERF != 0 ? NPC : 0)) fail("mat_perf control: wrong counter count");
        end
    endtask
    task perf_snap;                                   // all counters through mat_perf
        for (pi = 0; pi < NPC; pi = pi + 1) begin
            pcpi_exec(custom0(3'd5, 7'd1), pi, 0);
            if (pc_cycles < 0) fail("mat_perf read timed out (would trap)");
            pc_a[pi] = pc_rd;
        end
    endtask
    task perf_expect(input integer idx, input [31:0] want, input [8*24-1:0] what);
        begin
            perf_checks = perf_checks + 1;
            if (pc_a[idx] !== want) begin
                errors = errors + 1;
                if (errors <= 20) $display("TB ERROR perf %0s = %0d, expected %0d", what, pc_a[idx], want);
            end
        end
    endtask
    task perf_true(input cond, input [8*48-1:0] what);
        begin
            perf_checks = perf_checks + 1;
            if (!cond) fail(what);
        end
    endtask
    // checks common to every measured window: counters frozen, mirror == PCPI,
    // reserved slots zero, sane relations, CYCLES == the window seen by the testbench
    task perf_common;
        begin
            for (pi = 0; pi < NPC; pi = pi + 1) pc_b[pi] = pc_a[pi];
            repeat (50) @(posedge aclk);
            perf_snap;                                            // frozen: unchanged
            for (pi = 0; pi < NPC; pi = pi + 1)
                perf_true(pc_a[pi] === pc_b[pi], "perf: counter changed while frozen");
            for (pi = 0; pi < NPC; pi = pi + 1) begin              // CSR mirror
                csr_read(8'h40 + 4 * pi, pc_csr);
                perf_true(pc_csr === pc_a[pi], "perf: CSR mirror differs from mat_perf");
            end
            if (PERF == 0) begin
                for (pi = 0; pi < NPC; pi = pi + 1) perf_true(pc_a[pi] === 0, "perf: PERF=0 counter not zero");
            end else begin
                for (pi = 28; pi < NPC; pi = pi + 1) perf_true(pc_a[pi] === 0, "perf: fetch counter not zero without a list");
                perf_true(pc_a[PC_CYCLES] + 12 >= perf_win && pc_a[PC_CYCLES] <= perf_win + 12,
                          "perf: CYCLES differs from the measured window");
                // at most BB / 8 lanes per port and cycle
                perf_true(pc_a[PC_LD_BUSY] * (BB / 8) * NP >= pc_a[PC_LD_BEATS], "perf: LD_BUSY < LD_BEATS");
                perf_true(pc_a[PC_ST_BUSY] * (BB / 8) * NP >= pc_a[PC_ST_BEATS], "perf: ST_BUSY < ST_BEATS");
                perf_true(pc_a[PC_CYCLES] >= pc_a[PC_EX_STEP], "perf: CYCLES < EX_STEP");
                perf_true(pc_a[PC_HAZ_LD] + pc_a[PC_HAZ_ST] + pc_a[PC_HAZ_EX] + pc_a[PC_HAZ_VE] +
                          pc_a[PC_STARVE] + pc_a[PC_ALL_IDLE] <= pc_a[PC_CYCLES],
                          "perf: head states exceed CYCLES");
            end
        end
    endtask

    // int32 GEMM: LD B + per strip {LD A, [LD bias], EX (N/D tiles), ST}
    task perf_gemm(input integer M, input integer N, input integer K, input integer use_bias);
        integer strips, tiles;
        begin
            strips = M / D; tiles = strips * (N / D);
            perf_ctl(2'b11);                                      // clear + enable
            perf_t0 = $time;
            gemm(M, N, K, MEM_BASE + 32'h20000, MEM_BASE + 32'h22000, MEM_BASE + 32'h24000,
                 use_bias, MEM_BASE + 32'h28000);
            perf_win = ($time - perf_t0) / 10;
            perf_ctl(2'b00);                                      // freeze
            perf_snap;
            if (PERF != 0) begin
                perf_expect(PC_EX_TILES,  tiles,                       "EX_TILES");
                perf_expect(PC_EX_USEFUL, tiles * K,                   "EX_USEFUL");
                perf_expect(PC_EX_STEP,   tiles * (K + 2 * (D - 1)),   "EX_STEP");
                perf_expect(PC_LD_BEATS,  (K * N + M * K + (use_bias ? 4 * M * N : 0)) / 8, "LD_BEATS");
                perf_expect(PC_ST_BEATS,  4 * M * N / 8,               "ST_BEATS");
                perf_expect(PC_CMD_LD,    1 + strips * (use_bias ? 2 : 1), "CMD_LD");
                perf_expect(PC_CMD_EX,    strips,                      "CMD_EX");
                perf_expect(PC_CMD_ST,    strips,                      "CMD_ST");
                perf_expect(PC_CMD_VE,    0,                           "CMD_VE");
                perf_expect(PC_VE_ACTIVE, 0,                           "VE_ACTIVE");
                perf_true(pc_a[PC_EX_USEFUL] * D * D == M * N * K, "perf: EX_USEFUL x D^2 != M*N*K");
            end
            perf_common;
        end
    endtask

    // int8 GEMM, mode 0: LD B, LD bias vector, per strip {LD A, EX, VE (N groups), ST (int8)}
    task perf_qgemm(input integer M, input integer N, input integer K);
        integer strips, tiles;
        begin
            strips = M / D; tiles = strips * (N / D);
            perf_ctl(2'b11);
            perf_t0 = $time;
            qgemm(M, N, K, 0, 181, 15, -3);
            perf_win = ($time - perf_t0) / 10;
            perf_ctl(2'b00);
            perf_snap;
            if (PERF != 0) begin
                perf_expect(PC_EX_TILES,  tiles,                       "EX_TILES");
                perf_expect(PC_EX_USEFUL, tiles * K,                   "EX_USEFUL");
                perf_expect(PC_CMD_VE,    strips,                      "CMD_VE");
                perf_expect(PC_VE_GROUPS, strips * N,                  "VE_GROUPS");
                perf_expect(PC_CMD_LD,    2 + strips,                  "CMD_LD");
                perf_expect(PC_LD_BEATS,  (K * N + 4 * N + M * K) / 8, "LD_BEATS");
                perf_expect(PC_ST_BEATS,  M * N / 8,                   "ST_BEATS");
                perf_true(pc_a[PC_VE_ACTIVE] >= pc_a[PC_VE_GROUPS], "perf: VE_ACTIVE < VE_GROUPS");
            end
            perf_common;
        end
    endtask

    // directed hazard: an EX that reads the bank a preceding LD writes waits
    // at the head (RAW) - only HAZ_EX may count; one LD and one EX dispatched
    task perf_hazard;
        begin
            fence(0);
            cfg_ex(1, 0, 0, 1);
            perf_ctl(2'b11);
            perf_t0 = $time;
            cfg_ld(D, 64 * D, 64 * D, 1);                          // A strip, K = 64 D
            ld(RS, M_A, 0);
            ex(0, 0, 0, 64, 0);                                    // reads SPAD_A bank 0
            fence(0);
            perf_win = ($time - perf_t0) / 10;
            perf_ctl(2'b00);
            perf_snap;
            if (PERF != 0) begin
                perf_true(pc_a[PC_HAZ_EX] > 0, "perf: HAZ_EX not counted for a RAW on SPAD_A");
                perf_expect(PC_HAZ_LD, 0, "HAZ_LD");
                perf_expect(PC_HAZ_ST, 0, "HAZ_ST");
                perf_expect(PC_HAZ_VE, 0, "HAZ_VE");
                perf_expect(PC_CMD_LD, 1, "CMD_LD");
                perf_expect(PC_CMD_EX, 1, "CMD_EX");
                perf_expect(PC_EX_TILES, 1, "EX_TILES");
                perf_expect(PC_LD_BEATS, 64 * D * D / 8, "LD_BEATS");
            end
            perf_common;
        end
    endtask

    // control paths: mat_perf clear, CSR PERF_CTRL enable / clear / readback
    task perf_ctl_tests;
        begin
            perf_ctl(2'b01);                                      // clear only
            perf_snap;
            for (pi = 0; pi < NPC; pi = pi + 1) perf_true(pc_a[pi] === 0, "perf: clear left a counter non-zero");
            csr_write(8'h3C, 32'd2);                              // CSR: enable
            csr_read(8'h3C, pc_csr);
            perf_true(pc_csr === (PERF != 0 ? 32'd2 : 32'd0), "perf: PERF_CTRL readback (enabled)");
            repeat (100) @(posedge aclk);
            csr_write(8'h3C, 32'd0);                              // CSR: freeze
            csr_read(8'h40, pc_csr);
            if (PERF != 0) perf_true(pc_csr >= 100 && pc_csr < 200, "perf: CSR-enabled CYCLES out of range");
            else           perf_true(pc_csr === 0, "perf: PERF=0 CYCLES not zero");
            csr_write(8'h3C, 32'd1);                              // CSR: clear
            csr_read(8'h40, pc_csr);
            perf_true(pc_csr === 0, "perf: CSR clear did not clear CYCLES");
        end
    endtask

    // ------------------------------------------ descriptor-specific tests
    reg [31:0] dcsr, done0;
    reg [63:0] dv0, dv1;
    task desc_status(output [31:0] addr_, output [31:0] done_, output [31:0] stat_,
                     output [31:0] err_idx_, output [31:0] exec_);
        begin
            csr_read(8'hC0, addr_); csr_read(8'hC4, done_); csr_read(8'hC8, stat_);
            csr_read(8'hCC, err_idx_); csr_read(8'hD0, exec_);
        end
    endtask
    reg [31:0] ds_addr, ds_done, ds_stat, ds_err, ds_exec;
    function [63:0] mem64(input [31:0] a);
        integer j;
        for (j = 0; j < 8; j = j + 1) mem64[8*j +: 8] = mem[a - MEM_BASE + j];
    endfunction
    function [63:0] spad_a64(input integer w); reg [8*D-1:0] x; begin x = hw_a(w); spad_a64 = x[63:0]; end endfunction
    function [63:0] spad_b64(input integer w); reg [8*D-1:0] x; begin x = hw_b(w); spad_b64 = x[63:0]; end endfunction
    // expect a sticky error (code, engine) after a list, then recover with mat_reset
    task desc_expect_err(input [3:0] code, input [3:0] eng, input [8*40-1:0] what);
        begin
            fence(0);
            desc_true(xst[1] === 1'b1 && xst[11:8] === code && xst[15:12] === eng, what);
            if (!(xst[1] === 1'b1 && xst[11:8] === code && xst[15:12] === eng))
                $display("TB   (%0s: ext status %08x)", what, xst);
            mat_op(F_RESET, 0, 0);
            fence(0);
            desc_true(xst[1] === 1'b0 && xst[24] === 1'b0, "desc: mat_reset did not recover");
        end
    endtask

    // ============================ L1 command extensions + mat_notify
    // (docs/llm_inference_plan.md §5.3; same cases as llm/test_funcsim.py)
    localparam [7:0] DS_LOOP_END = 8'h13, DS_SETREG = 8'h14, DS_CALL = 8'h15, DS_RET = 8'h16,
                     DS_LDPARAM = 8'h17;
    integer l1_checks = 0;
    // header {tag, dyn slot 1, dyn slot 0, flags, opcode}; flags: [0] RELOC, [2:1] BASESEL[1:0],
    // [3] FENCE_BEFORE, [6:5] BASESEL[3:2]
    task d_put8(input [7:0] op, input [15:0] dyn, input [7:0] fl, input [63:0] w1, input [63:0] w2,
                input [63:0] w3, input [63:0] w4, input [63:0] w5);
        begin
            d_put(op, fl, w1, w2, w3, w4, w5);
            put64(dl_base + 64 * (dl_n - 1), {dl_n[31:0] - 32'd1, dyn, fl, op});
        end
    endtask
    function [7:0] dyn(input [3:0] field, input [2:0] prm, input add); dyn = {add, prm, field}; endfunction
    function [7:0] rfl(input [3:0] b); rfl = {1'b0, b[3:2], 2'b00, b[1:0], 1'b1}; endfunction   // RELOC, BASE b
    // SETREG of up to three registers (sel: {valid, 5-bit reg} x 3), add bits
    task d_setreg(input [5:0] r0, input [31:0] v0, input [5:0] r1, input [31:0] v1,
                  input [5:0] r2, input [31:0] v2, input [2:0] addb);
        d_put8(DS_SETREG, 0, 0, {40'd0, 1'b0, r2 == 6'h3F ? 7'd0 : {1'b1, r2}, 1'b0,
                                 r1 == 6'h3F ? 7'd0 : {1'b1, r1}, 1'b0, {1'b1, r0}},
               {32'd0, v0}, {32'd0, v1}, {32'd0, v2}, {61'd0, addb});
    endtask
    localparam [5:0] NOREG = 6'h3F, PR = 6'd16;              // PARAM n = register 16 + n
    task d_loop(input [31:0] off, input [15:0] cnt, input [2:0] k1, input [31:0] s1,
                input [2:0] k2, input [31:0] s2);
        d_put8(DS_LOOP_END, 0, 0, {32'd0, off}, {42'd0, k2, k1, cnt}, {32'd0, s1}, {32'd0, s2}, 0);
    endtask
    task l1_true(input cond, input [8*56-1:0] what);
        begin
            l1_checks = l1_checks + 1;
            if (!cond) fail(what);
        end
    endtask
    function mem_eq(input [31:0] a, input [31:0] b, input integer n);
        integer j;
        begin
            mem_eq = 1;
            for (j = 0; j < n; j = j + 1)
                if (mem[a - MEM_BASE + j] !== mem[b - MEM_BASE + j]) mem_eq = 0;
        end
    endfunction
    function [31:0] prm(input integer k); prm = dut.fetch.param[k]; endfunction

    task l1_tests;
        integer i;
        reg [31:0] v, c0;
        begin
            // ---- mat_cfg keys 11..34 reach BASE0..15 / PARAM0..7; BASE13 / BASE15 relocation
            cfg(8'd24, RS + 64 * 13);                           // key 11 + 13
            cfg(8'd26, RD + 32'h1000);                          // key 11 + 15
            cfg(8'd32, 32'd3);                                  // key 27 + 5
            l1_true(dut.fetch.base[13] === RS + 64 * 13 && dut.fetch.base[15] === RD + 32'h1000 &&
                    prm(5) === 3, "L1: mat_cfg keys 24 / 26 / 32");
            dl_begin(DL);
            d_put8(DS_LD, 0, rfl(13), 0, {16'd64, 16'd1, la(M_A, 300)}, {32'd0, 32'd64}, 0, 0);
            d_put8(DS_ST, 0, rfl(15), 0, {16'd64, 16'd1, la(M_A, 300)}, {32'd0, 32'd64}, 0, 0);
            d_end(0);
            submit(DL, 0); fence(0);
            l1_true(!xst[1] && mem_eq(RD + 32'h1000, RS + 64 * 13, 64), "L1: BASE13 / BASE15 relocation");

            // ---- dynamic fields: rows <- PARAM3 (replace), DDR address += PARAM1
            for (i = 0; i < 448; i = i + 1) mem[RD + 32'h2000 - MEM_BASE + i] = 8'hA5;
            cfg(8'd30, 32'd5); cfg(8'd28, 32'd128);
            dl_begin(DL);
            d_put8(DS_LD, {dyn(1, 1, 1), dyn(3, 3, 0)}, 0, {32'd0, RS}, {16'd64, 16'd1, la(M_A, 400)}, {32'd0, 32'd64}, 0, 0);
            d_put8(DS_ST, {8'd0, dyn(3, 3, 0)}, 0, {32'd0, RD + 32'h2000}, {16'd64, 16'd1, la(M_A, 400)}, {32'd0, 32'd64}, 0, 0);
            d_end(0);
            submit(DL, 0); fence(0);
            l1_true(!xst[1] && mem_eq(RD + 32'h2000, RS + 128, 320) && mem[RD + 32'h2000 + 320 - MEM_BASE] === 8'hA5 &&
                    mem[RD + 32'h2000 + 383 - MEM_BASE] === 8'hA5, "L1: dynamic rows (replace) / DDR address (add)");

            // ---- SETREG: replace, add, BASE through SETREG
            dl_begin(DL);
            d_setreg(PR + 0, 5, PR + 1, 7, 6'd6, RS + 256, 3'b000);
            d_setreg(PR + 0, 3, NOREG, 0, NOREG, 0, 3'b001);
            d_put8(DS_LD, 0, rfl(6), 0, {16'd64, 16'd1, la(M_A, 310)}, {32'd0, 32'd64}, 0, 0);
            d_st(RD + 32'h3000, la(M_A, 310), 1, 64, 64, 0);
            d_end(0);
            submit(DL, 0); fence(0);
            l1_true(!xst[1] && prm(0) === 8 && prm(1) === 7 && mem_eq(RD + 32'h3000, RS + 256, 64),
                    "L1: SETREG replace / add / BASE");

            // ---- LOOP_END x8: a 2-descriptor body with PARAM address strides
            dl_begin(DL);
            d_setreg(PR + 0, 0, PR + 1, 0, NOREG, 0, 3'b000);
            d_put8(DS_LD, {8'd0, dyn(1, 0, 1)}, 0, {32'd0, RS}, {16'd256, 16'd1, la(M_A, 0)}, {32'd0, 32'd256}, 0, 0);
            d_put8(DS_ST, {8'd0, dyn(1, 1, 1)}, 0, {32'd0, RD + 32'h4000}, {16'd256, 16'd1, la(M_A, 0)}, {32'd0, 32'd256}, 0, 0);
            d_loop(-2, 8, 0, 256, 1, 256);
            d_end(32'h77);
            submit(DL, 0); fence(0);
            desc_status(ds_addr, ds_done, ds_stat, ds_err, ds_exec);
            l1_true(!xst[1] && mem_eq(RD + 32'h4000, RS, 2048) && prm(0) === 2048 && prm(1) === 2048 &&
                    ds_stat === 32'h77 && ds_exec === 1 + 8 * 3 + 1, "L1: LOOP_END x8 with PARAM strides");

            // ---- nested loops (3 x 4), count 1, relative JUMP over a descriptor
            dl_begin(DL);
            d_setreg(PR + 2, 0, PR + 3, 0, PR + 4, 0, 3'b000);
            d_setreg(PR + 5, 0, PR + 6, 0, NOREG, 0, 3'b000);
            d_setreg(PR + 4, 1, NOREG, 0, NOREG, 0, 3'b001);
            d_loop(-1, 4, 2, 1, 2, 0);
            d_loop(-2, 3, 3, 1, 3, 0);
            d_loop(-1, 1, 5, 10, 5, 0);
            d_put8(DS_JUMP, 0, 0, {32'd0, 32'd2}, 64'd1, 0, 0, 0);   // relative +2
            d_setreg(PR + 6, 99, NOREG, 0, NOREG, 0, 3'b000);
            d_end(0);
            submit(DL, 0); fence(0);
            l1_true(!xst[1] && prm(4) === 12 && prm(2) === 12 && prm(3) === 3 && prm(5) === 10 && prm(6) === 0,
                    "L1: nested loops 3x4, count 1, relative JUMP");

            // ---- CALL / RET: a subroutine twice, then nesting to depth 4
            dl_begin(DL + 32'h1000);
            d_setreg(PR + 0, 1, NOREG, 0, NOREG, 0, 3'b001);
            d_put8(DS_RET, 0, 0, 0, 0, 0, 0, 0);
            dl_begin(DL + 32'h1400);
            for (i = 0; i < 3; i = i + 1) begin
                d_put8(DS_CALL, 0, 0, {32'd0, 32'd2}, 64'd1, 0, 0, 0);
                d_put8(DS_RET, 0, 0, 0, 0, 0, 0, 0);
            end
            d_setreg(PR + 1, 1, NOREG, 0, NOREG, 0, 3'b001);
            d_put8(DS_RET, 0, 0, 0, 0, 0, 0, 0);
            dl_begin(DL);
            d_setreg(PR + 0, 0, PR + 1, 0, NOREG, 0, 3'b000);
            d_put8(DS_CALL, 0, 0, {32'd0, DL + 32'h1000}, 0, 0, 0, 0);
            d_put8(DS_CALL, 0, 0, {32'd0, DL + 32'h1000}, 0, 0, 0, 0);
            d_put8(DS_CALL, 0, 0, {32'd0, DL + 32'h1400}, 0, 0, 0, 0);
            d_end(0);
            submit(DL, 0); fence(0);
            l1_true(!xst[1] && prm(0) === 2 && prm(1) === 1, "L1: CALL / RET (twice, depth 4)");

            // ---- LDPARAM: a gather index from DDR (relocated, x mul + add)
            put64(RD + 32'h6000, {32'd37, 32'd0});              // word at +4 = 37
            dl_begin(DL);
            d_setreg(6'd0, RD + 32'h6000, NOREG, 0, NOREG, 0, 3'b000);
            d_put8(DS_LDPARAM, 0, rfl(0), {32'd0, 32'd4}, 64'd2, 64'd64, {32'd0, RS}, 0);
            d_put8(DS_LD, {8'd0, dyn(1, 2, 1)}, 0, 0, {16'd64, 16'd1, la(M_B, 320)}, {32'd0, 32'd64}, 0, 0);
            d_st(RD + 32'h7000, la(M_B, 320), 1, 64, 64, 0);
            d_end(0);
            submit(DL, 0); fence(0);
            l1_true(!xst[1] && prm(2) === RS + 37 * 64 && mem_eq(RD + 32'h7000, RS + 37 * 64, 64),
                    "L1: LDPARAM gather index");
            //      ST then LDPARAM of the stored word: FENCE_BEFORE orders them
            put64(RD + 32'h6100, 64'd21);
            put64(RD + 32'h6200, 64'd0);
            dl_begin(DL);
            d_ld(RD + 32'h6100, la(M_B, 330), 1, 8, 8, 0, 0);
            d_st(RD + 32'h6200, la(M_B, 330), 1, 8, 8, 0);
            d_put8(DS_LDPARAM, 0, 8'h08, {32'd0, RD + 32'h6200}, 64'd3, 64'd1, 0, 0);
            d_end(0);
            submit(DL, 0); fence(0);
            l1_true(!xst[1] && prm(3) === 21, "L1: LDPARAM after ST with FENCE_BEFORE");

            // ---- count limit inside a loop
            dl_begin(DL);
            d_setreg(PR + 0, 0, NOREG, 0, NOREG, 0, 3'b000);
            d_setreg(PR + 0, 1, NOREG, 0, NOREG, 0, 3'b001);
            d_loop(-1, 10, 7, 0, 7, 0);
            d_end(0);
            submit(DL, 7); fence(0);
            desc_status(ds_addr, ds_done, ds_stat, ds_err, ds_exec);
            l1_true(!xst[1] && prm(0) === 3 && ds_exec === 7, "L1: count limit inside a loop");

            // ---- errors (ENG_FETCH, XERR_SHAPE) and recovery
            dl_begin(DL); d_put8(DS_FENCE, {8'd0, dyn(1, 0, 0)}, 0, 0, 0, 0, 0, 0); d_end(0);
            submit(DL, 0); desc_expect_err(4'd1, 4'd4, "L1 err: dynamic field on FENCE");
            dl_begin(DL); d_loop(-1, 0, 0, 0, 0, 0); d_end(0);
            submit(DL, 0); desc_expect_err(4'd1, 4'd4, "L1 err: LOOP_END count 0");
            dl_begin(DL); d_setreg(PR, 1, NOREG, 0, NOREG, 0, 0); d_loop(-1, 2, 0, 0, 0, 0);
            d_loop(-2, 2, 0, 0, 0, 0); d_loop(-3, 2, 0, 0, 0, 0); d_end(0);
            submit(DL, 0); desc_expect_err(4'd1, 4'd4, "L1 err: loop stack overflow");
            dl_begin(DL); d_put8(DS_CALL, 0, 0, 0, 64'd1, 0, 0, 0); d_end(0);
            submit(DL, 0); desc_expect_err(4'd1, 4'd4, "L1 err: call stack overflow");
            dl_begin(DL); d_put8(DS_RET, 0, 0, 0, 0, 0, 0, 0); d_end(0);
            submit(DL, 0); desc_expect_err(4'd1, 4'd4, "L1 err: RET without CALL");
            dl_begin(DL); d_setreg(6'd24, 1, NOREG, 0, NOREG, 0, 0); d_end(0);
            submit(DL, 0); desc_expect_err(4'd1, 4'd4, "L1 err: SETREG register 24");
            dl_begin(DL); d_put8(DS_LDPARAM, 0, 0, {32'd0, RD + 32'h6002}, 0, 64'd1, 0, 0); d_end(0);
            submit(DL, 0); desc_expect_err(4'd1, 4'd4, "L1 err: LDPARAM misaligned");
            dl_begin(DL); d_end(0); put64(DL, {32'd0, 16'd0, 8'h80, DS_END});      // header bit 15
            submit(DL, 0); desc_expect_err(4'd1, 4'd4, "L1 err: reserved header bit 15");
            inject_rresp = 1;
            dl_begin(DL + 32'h40); d_end(0);                    // the fetch of this list gets SLVERR
            submit(DL + 32'h40, 0); desc_expect_err(4'd3, 4'd4, "L1 err: read error on fetch");
            inject_rresp = 0;
            dl_begin(DL); d_setreg(PR + 0, 5, NOREG, 0, NOREG, 0, 0); d_end(0);
            submit(DL, 0); fence(0);
            l1_true(!xst[1] && prm(0) === 5, "L1: list runs after the error cases");

            // ---- mat_notify: an edge on notify_irq (4-cycle pulse) and NOTIFY_COUNT (0xD4)
            csr_read(8'hD4, c0);
            v = nirq_edges; i = nirq_high;
            n_op(3'd7, 0, 0);
            repeat (8) @(posedge aclk);
            l1_true(nirq_edges === v + 1 && nirq_high === i + 4, "notify: one 4-cycle pulse");
            n_op(3'd7, 0, 0);
            n_op(3'd7, 0, 0);                                   // back to back: separate edges
            repeat (8) @(posedge aclk);
            l1_true(nirq_edges === v + 3, "notify: back-to-back notifies give separate edges");
            csr_read(8'hD4, v);
            l1_true(v === c0 + 3, "notify: NOTIFY_COUNT");
            l1_true(irq === 1'b0, "notify: legacy irq not affected");
        end
    endtask

    // ============================ L2 through PCPI: vec_cfg keys 10..15, TRANSPOSE
    integer l2_checks = 0;
    function [31:0] i2f_exact(input integer v);                 // |v| < 2^24
        integer a, pp, q;
        reg [31:0] mm;
        reg [22:0] m23;
        begin
            a = v < 0 ? -v : v;
            pp = 0;
            for (q = 0; q < 24; q = q + 1) if (a >= (1 << q)) pp = q;
            mm = a << (23 - pp);
            m23 = mm[22:0];
            i2f_exact = v == 0 ? 32'd0 : {v < 0, 8'd127 + pp[7:0], m23};
        end
    endfunction
    task l2_pcpi_tests;
        integer w, ln, bad;
        reg [AW-1:0] word;
        reg [31:0] want;
        begin
            // fp32: (int32 x + IMM 0.5) * A 2.0 + B 0 -> F32 = 2x + 1 (exact)
            for (w = 0; w < 4; w = w + 1) begin
                word = 0;
                for (ln = 0; ln < D; ln = ln + 1) word[32*ln +: 32] = ln * 3 - 7 + w * 100;
                dut.accm.bank[0].ram.ram_block[200 + w] = word;
            end
            vcfg(V_OP, 0); vcfg(V_LEN, 4 * D); vcfg(V_DST, {M_C, 12'd0, 16'd400});
            vcfg(V_TYPES, {2'd3, 2'd2}); vcfg(8'd10, 11'h0C1);           // FP, src2 IMM
            vcfg(8'd11, 32'h3F00_0000); vcfg(8'd12, 32'h4000_0000); vcfg(8'd13, 0);
            vcfg(8'd14, 0); vcfg(8'd15, 0);
            v_op(3'd1, {M_C, 12'd0, 16'd200}, 0);
            fence(0);
            bad = xst[1];
            for (w = 0; w < 4; w = w + 1) begin
                word = hw_c(400 + w);
                for (ln = 0; ln < D; ln = ln + 1) begin
                    want = i2f_exact(2 * (ln * 3 - 7 + w * 100) + 1);
                    if (word[32*ln +: 32] !== want) bad = bad + 1;
                end
            end
            l2_checks = l2_checks + 1;
            if (bad) fail("L2 PCPI: fp32 (x + IMM) * A through vec_cfg keys 10..13");
            // TRANSPOSE of one D x D byte block (S = 1) through vec_cfg key 15
            for (w = 0; w < D; w = w + 1) begin
                word = 0;
                for (ln = 0; ln < D; ln = ln + 1) word[8*ln +: 8] = w * 16 + ln;
                hw_a_set(700 + w, word[8*D-1:0]);
            end
            vcfg(8'd10, 0);
            vcfg(V_OP, 6); vcfg(V_LEN, D * D); vcfg(V_DST, {M_B, 12'd0, 16'd700}); vcfg(V_TYPES, 0);
            vcfg(8'd15, 32'h0001_0000);
            v_op(3'd1, {M_A, 12'd0, 16'd700}, 0);
            fence(0);
            bad = xst[1];
            for (w = 0; w < D; w = w + 1) begin
                word = hw_b(700 + w);
                for (ln = 0; ln < D; ln = ln + 1) if (word[8*ln +: 8] !== ln * 16 + w) bad = bad + 1;
            end
            l2_checks = l2_checks + 1;
            if (bad) fail("L2 PCPI: TRANSPOSE (op 6, S from key 15)");
            vcfg(8'd15, 0);
            // an integer VE command right after: the L2 registers do not leak into it
            vrun(M_C, 400, M_C, 400, M_C, 600, 2, 3'd5, 1'b0, 1'b0, 2'd2, 2'd2,
                 0, 1, 0, 0, 32'h80000000, 32'h7FFFFFFF);
            fence(0);
            l2_checks = l2_checks + 1;
            if (xst[1] || hw_c(600) !== hw_c(400)) fail("L2 PCPI: integer COPY after fp commands");
        end
    endtask

    // ============================== K2b: LD mode GEMV through a descriptor list
    // (docs/k2b_gemv_design.md §4). Without the unit, mode 2 is a SHAPE error.
    integer gemv_checks = 0, gx_reads = 0;
    always @(posedge aclk) if (dut.gx_en) gx_reads = gx_reads + 1;
    // GEMV streaming: cycles the LD engine runs a GEMV, beats taken, two-beat takes (GEMV = 2)
    integer g_cyc = 0, g_beats = 0, g_twos = 0, gb;
    always @(posedge aclk) if (GEMV != 0 && dut.ld.gmode && dut.ld.active) begin
        g_cyc = g_cyc + 1;
        for (gb = 0; gb < NP; gb = gb + 1) begin
            g_beats = g_beats + dut.ld.g_take[gb] + dut.ld.g_two[gb];
            g_twos  = g_twos + dut.ld.g_two[gb];
        end
    end
    localparam [31:0] GW = MEM_BASE + 32'h34000, GX = MEM_BASE + 32'h3A000;
    task d_gemv(input [31:0] ddr, input integer c, input integer strips, input integer k,
                input [31:0] pitch, input integer xw, input integer cs, input acc);
        d_put(DS_LD, 8'd0, {32'd0, ddr}, {k[11:0] * 16'd16, strips[15:0], la(M_C, c)},
              {5'd0, acc, cs[7:0], xw[15:0], 2'd2, pitch}, 0, 0);
    endtask
    // expected ACC words: c + s * cs = (acc ? old : 0) + x . W_s (x at GX + xo)
    reg [AW-1:0] g_exp [0:15];
    task gemv_ref(input [31:0] w, input integer xo, input integer strips, input integer k,
                  input [31:0] pitch, input acc);
        integer ss, jj, kk, sum;
        reg signed [7:0] xv, wv;
        for (ss = 0; ss < strips; ss = ss + 1)
            for (jj = 0; jj < D; jj = jj + 1) begin
                sum = acc ? g_exp[ss][32*jj +: 32] : 0;
                for (kk = 0; kk < k; kk = kk + 1) begin
                    xv = mem[GX - MEM_BASE + xo + kk];
                    wv = mem[w - MEM_BASE + ss * pitch + kk * D + jj];
                    sum = sum + xv * wv;
                end
                g_exp[ss][32*jj +: 32] = sum;
            end
    endtask
    // MR = 2: rows of x at DDR x + m * k (one LD puts them at SPAD_A x word + m * k / D);
    // expected ACC word c + (m * strips + s) * cs in g_exp[m * strips + s]
    task d_gemv_m(input [31:0] ddr, input integer c, input integer strips, input integer k,
                  input [31:0] pitch, input integer xw, input integer cs, input acc, input integer rows);
        d_put(DS_LD, 8'd0, {32'd0, ddr}, {k[11:0] * 16'd16, strips[15:0], la(M_C, c)},
              {3'd0, rows[1:0] - 2'd1, acc, cs[7:0], xw[15:0], 2'd2, pitch}, 0, 0);
    endtask
    // with a row pitch rp (descriptor w4[15:0], CAPS bit 29): row 1's results at c + rp + s * cs
    task d_gemv_p(input [31:0] ddr, input integer c, input integer strips, input integer k,
                  input [31:0] pitch, input integer xw, input integer cs, input acc, input integer rp);
        d_put(DS_LD, 8'd0, {32'd0, ddr}, {k[11:0] * 16'd16, strips[15:0], la(M_C, c)},
              {3'd0, 2'd1, acc, cs[7:0], xw[15:0], 2'd2, pitch}, {48'd0, rp[15:0]}, 0);
    endtask
    task gemv_check_p(input integer c, input integer strips, input integer cs, input integer rp,
                      input [8*48-1:0] what);
        integer mm, ss, bad;
        begin
            bad = xst[1];
            for (mm = 0; mm < 2; mm = mm + 1)
                for (ss = 0; ss < strips; ss = ss + 1)
                    if (hw_c(c + mm * rp + ss * cs) !== g_exp[mm * strips + ss]) bad = bad + 1;
            gemv_checks = gemv_checks + 1;
            if (bad) fail(what);
        end
    endtask
    task gemv_ref_m(input [31:0] w, input [31:0] x, input integer strips, input integer k,
                    input [31:0] pitch, input acc, input integer rows);
        integer mm, ss, jj, kk, sum;
        reg signed [7:0] xv, wv;
        for (mm = 0; mm < rows; mm = mm + 1)
            for (ss = 0; ss < strips; ss = ss + 1)
                for (jj = 0; jj < D; jj = jj + 1) begin
                    sum = acc ? g_exp[mm * strips + ss][32*jj +: 32] : 0;
                    for (kk = 0; kk < k; kk = kk + 1) begin
                        xv = mem[x - MEM_BASE + mm * k + kk];
                        wv = mem[w - MEM_BASE + ss * pitch + kk * D + jj];
                        sum = sum + xv * wv;
                    end
                    g_exp[mm * strips + ss][32*jj +: 32] = sum;
                end
    endtask
    task gemv_check_m(input integer c, input integer strips, input integer cs, input integer rows,
                      input [8*48-1:0] what);
        integer ss, bad;
        begin
            bad = xst[1];
            for (ss = 0; ss < rows * strips; ss = ss + 1) if (hw_c(c + ss * cs) !== g_exp[ss]) bad = bad + 1;
            gemv_checks = gemv_checks + 1;
            if (bad) fail(what);
        end
    endtask
    task gemv_check(input integer c, input integer strips, input integer cs, input [8*48-1:0] what);
        integer ss, bad;
        begin
            bad = xst[1];
            for (ss = 0; ss < strips; ss = ss + 1) if (hw_c(c + ss * cs) !== g_exp[ss]) bad = bad + 1;
            gemv_checks = gemv_checks + 1;
            if (bad) fail(what);
        end
    endtask

    // GEMV over PCPI (funct7 = 3, docs/riscv_backend_design.md §4.1): gemv_cfg keys, gemv_run
    localparam [7:0] G_KBYTES = 0, G_PITCH = 1, G_XWORD = 2, G_CSTEP = 3;
    task g_op(input [2:0] f3, input [31:0] rs1, input [31:0] rs2);
        begin
            pcpi_exec(custom0(f3, 7'd3), rs1, rs2);
            if (pc_cycles < 0) fail("GEMV PCPI instruction timed out (would trap)");
        end
    endtask
    task gemv_cfg(input integer k, input [31:0] pitch, input integer xw, input integer cs);
        begin g_op(3'd0, G_KBYTES, k * 16); g_op(3'd0, G_PITCH, pitch); g_op(3'd0, G_XWORD, xw); g_op(3'd0, G_CSTEP, cs); end
    endtask
    task gemv_run(input [31:0] ddr, input integer c, input integer strips, input acc);
        g_op(3'd1, ddr, {3'd0, acc, 9'd0, strips[2:0] - 3'd1, c[15:0]});
    endtask

    // MR = 2 (docs/multirow_gemv_design.md §4): two rows of x per command
    localparam [31:0] GX2 = GW - 32'h2000;
    task gemv_mr_tests;
        integer i, r0, r1, r2;
        begin
            for (i = 0; i < 8192; i = i + 1) mem[GX2 - MEM_BASE + i] = $random(seed);
            // two rows of K = 64 (one LD, 8 words), 3 strips, C step 2; then accumulate
            // with x resident; then one row from the same x word (another layout: reloaded)
            dl_begin(DL);
            d_ld(GX2, la(M_A, 500), 1, 128, 128, 0, 0);
            d_gemv_m(GW, 40, 3, 64, 1040, 500, 2, 0, 2);
            d_end(0);
            r0 = gx_reads;
            submit(DL, 0); fence(0);
            r1 = gx_reads;
            gemv_ref_m(GW, GX2, 3, 64, 1040, 0, 2);
            gemv_check_m(40, 3, 2, 2, "GEMV MR: two rows, 3 strips, C step 2");
            gemv_checks = gemv_checks + 1;
            if (r1 - r0 != 8) fail("GEMV MR: x words read (two rows: 8)");
            dl_begin(DL); d_gemv_m(GW + 16, 40, 3, 64, 1040, 500, 2, 1, 2); d_end(0);
            submit(DL, 0); fence(0);
            r2 = gx_reads;
            gemv_ref_m(GW + 16, GX2, 3, 64, 1040, 1, 2);
            gemv_check_m(40, 3, 2, 2, "GEMV MR: accumulate, x resident");
            gemv_checks = gemv_checks + 1;
            if (r2 != r1) fail("GEMV MR: x reloaded while resident");
            dl_begin(DL); d_gemv(GW, 80, 2, 64, 1040, 500, 1, 0); d_end(0);
            submit(DL, 0); fence(0);
            gemv_ref_m(GW, GX2, 2, 64, 1040, 0, 1);
            gemv_check_m(80, 2, 1, 1, "GEMV MR: one row after two (x reloaded)");
            gemv_checks = gemv_checks + 1;
            if (gx_reads - r2 != 4) fail("GEMV MR: one row after two read 4 x words");
            // two rows again after one (reloaded), 8 strips of K = 256 across the banks
            dl_begin(DL);
            d_ld(GX2, la(M_A, SW/2 - 16), 1, 512, 512, 0, 0);
            d_gemv_m(GW, CW/2 - 8, 8, 256, 4096 + 16, SW/2 - 16, 1, 0, 2);
            d_end(0);
            r1 = g_cyc; r2 = g_beats;
            submit(DL, 0); fence(0);
            $display("TB   GEMV MR 2 rows x 8 strips x K = 256: %0d cycles, %.1f B/cycle",
                     g_cyc - r1, 16.0 * (g_beats - r2) / (g_cyc - r1));
            gemv_ref_m(GW, GX2, 8, 256, 4096 + 16, 0, 2);
            gemv_check_m(CW/2 - 8, 8, 1, 2, "GEMV MR: two rows, 8 strips, K = 256");
            // K = 2560: 320 x words (more than a one-row buffer's 256), 2 strips
            for (i = 0; i < 2 * 40976; i = i + 1)
                if (GW - MEM_BASE + i < MEM_BYTES) mem[GW - MEM_BASE + i] = $random(seed);
            dl_begin(DL);
            d_ld(GX2, la(M_A, 1000), 1, 5120, 5120, 0, 0);
            d_gemv_m(GW, 200, 1, 2560, 40960, 1000, 3, 0, 2);
            d_end(0);
            r0 = gx_reads;
            submit(DL, 0); fence(0);
            gemv_ref_m(GW, GX2, 1, 2560, 40960, 0, 2);
            gemv_check_m(200, 1, 3, 2, "GEMV MR: two rows, K = 2560");
            gemv_checks = gemv_checks + 1;
            if (gx_reads - r0 != 320) fail("GEMV MR: K = 2560 read 320 x words");
            // over PCPI: gemv_run rs2[20:19] = rows - 1
            cfg_ld(1, 128, 128, 0);
            ld(GX2, M_A, 700);
            gemv_cfg(64, 1040, 700, 2);
            g_op(3'd1, GW, {3'd0, 1'b0, 7'd0, 2'd1, 3'd2, 16'd40});
            fence(0);
            gemv_ref_m(GW, GX2, 3, 64, 1040, 0, 2);
            gemv_check_m(40, 3, 2, 2, "PCPI GEMV MR: two rows, 3 strips");
            // a row pitch: two commands of 3 strips put each row's 6 results contiguous
            // (row 0 at 40..45, row 1 at 46..51); then the second accumulates
            dl_begin(DL);
            d_ld(GX2, la(M_A, 500), 1, 128, 128, 0, 0);
            d_gemv_p(GW, 40, 3, 64, 1040, 500, 1, 0, 6);
            d_gemv_p(GW + 3 * 1040, 43, 3, 64, 1040, 500, 1, 0, 6);
            d_end(0);
            submit(DL, 0); fence(0);
            gemv_ref_m(GW, GX2, 3, 64, 1040, 0, 2);
            gemv_check_p(40, 3, 1, 6, "GEMV MR: row pitch, first command");
            gemv_ref_m(GW + 3 * 1040, GX2, 3, 64, 1040, 0, 2);
            gemv_check_p(43, 3, 1, 6, "GEMV MR: row pitch, second command");
            dl_begin(DL); d_gemv_p(GW + 16, 43, 3, 64, 1040, 500, 1, 1, 6); d_end(0);
            submit(DL, 0); fence(0);
            gemv_ref_m(GW + 16, GX2, 3, 64, 1040, 1, 2);
            gemv_check_p(43, 3, 1, 6, "GEMV MR: row pitch, accumulate");
            // C step 2, a pitch below the strips' span (rows interleaved: 60, 62 / 61, 63)
            dl_begin(DL); d_gemv_p(GW, 60, 2, 64, 1040, 500, 2, 0, 1); d_end(0);
            submit(DL, 0); fence(0);
            gemv_ref_m(GW, GX2, 2, 64, 1040, 0, 2);
            gemv_check_p(60, 2, 2, 1, "GEMV MR: row pitch 1, C step 2");
            // row 1 past ACC through the pitch: a range error
            dl_begin(DL); d_gemv_p(GW, CW - 4, 1, 64, 1040, 500, 1, 0, 8); d_end(0);
            submit(DL, 0); desc_expect_err(4'd2, 4'd0, "GEMV MR err: row pitch past ACC");
            // errors: rows - 1 = 2 (three rows); two rows past the end of SPAD_A
            dl_begin(DL); d_gemv_m(GW, 40, 3, 64, 1040, 500, 2, 0, 3); d_end(0);
            submit(DL, 0); desc_expect_err(4'd1, 4'd0, "GEMV MR err: three rows");
            dl_begin(DL); d_gemv_m(GW, 40, 1, 64, 1040, SW - 6, 1, 0, 2); d_end(0);
            submit(DL, 0); desc_expect_err(4'd2, 4'd0, "GEMV MR err: row 1 past SPAD_A");
        end
    endtask

    task gemv_tests;
        integer i, r0, r1, r2;
        begin
            for (i = 0; i < 8 * 1040; i = i + 1) mem[GW - MEM_BASE + i] = $random(seed);
            for (i = 0; i < 512; i = i + 1)       mem[GX - MEM_BASE + i] = $random(seed);
            if (GEMV) begin
                // x (K = 64: 4 words) by LD; GEMV 3 strips, C step 2; again with acc
                // (x resident: no SPAD_A reads); a VE COPY of the results (waits for it)
                dl_begin(DL);
                d_ld(GX, la(M_A, 500), 1, 64, 64, 0, 0);
                d_gemv(GW, 40, 3, 64, 1040, 500, 2, 0);
                d_end(0);
                r0 = gx_reads;
                submit(DL, 0); fence(0);
                r1 = gx_reads;
                gemv_ref(GW, 0, 3, 64, 1040, 0);
                gemv_check(40, 3, 2, "GEMV: 3 strips, C step 2");
                dl_begin(DL);
                d_gemv(GW + 16, 40, 3, 64, 1040, 500, 2, 1);
                d_ve(la(M_C, 40), la(M_C, 40), la(M_C, 60), 5 * D, 8'd5, {2'd0, 2'd2, 2'd2}, 0, 1, 0, 0,
                     32'h80000000, 32'h7FFFFFFF);
                d_end(0);
                submit(DL, 0); fence(0);
                r2 = gx_reads;
                gemv_ref(GW + 16, 0, 3, 64, 1040, 1);
                gemv_check(40, 3, 2, "GEMV: accumulate, x resident");
                gemv_checks = gemv_checks + 1;
                if (r1 - r0 != 4 || r2 != r1) fail("GEMV: x words read (4, then resident)");
                gemv_checks = gemv_checks + 1;
                if (hw_c(60) !== g_exp[0] || hw_c(64) !== g_exp[2]) fail("GEMV: VE after GEMV saw stale ACC");
                // new x (LD to SPAD_A invalidates); 8 strips, K = 256 across the SPAD_A banks
                dl_begin(DL);
                d_ld(GX + 64, la(M_A, SW/2 - 8), 1, 256, 256, 0, 0);
                d_gemv(GW, CW/2 - 4, 8, 256, 4096 + 16, SW/2 - 8, 1, 0);
                d_end(0);
                for (i = 0; i < 8 * 4112; i = i + 1)
                    if (i >= 8 * 1040) mem[GW - MEM_BASE + i] = $random(seed);
                r0 = gx_reads; r1 = g_cyc; r2 = g_beats;
                submit(DL, 0); fence(0);
                $display("TB   GEMV 8 strips x K = 256 (32 KB): %0d cycles, %.1f B/cycle (%0d two-beat takes so far)",
                         g_cyc - r1, 16.0 * (g_beats - r2) / (g_cyc - r1), g_twos);
                gemv_ref(GW, 64, 8, 256, 4096 + 16, 0);
                gemv_check(CW/2 - 4, 8, 1, "GEMV: 8 strips, K = 256, across banks");
                gemv_checks = gemv_checks + 1;
                if (gx_reads - r0 != 16) fail("GEMV: x reloaded after an LD to SPAD_A");
                // errors: 9 strips, result not in ACC, mode 3, unaligned DDR
                dl_begin(DL); d_gemv(GW, 40, 9, 64, 1024, 500, 1, 0); d_end(0);
                submit(DL, 0); desc_expect_err(4'd1, 4'd0, "GEMV err: 9 strips");
                dl_begin(DL);
                d_put(DS_LD, 8'd0, {32'd0, GW}, {16'd1024, 16'd1, la(M_B, 40)}, {5'd0, 1'b0, 8'd1, 16'd500, 2'd2, 32'd1024}, 0, 0);
                d_end(0);
                submit(DL, 0); desc_expect_err(4'd2, 4'd0, "GEMV err: result in SPAD_B");
                dl_begin(DL); d_ld(GW, la(M_A, 40), 1, 64, 64, 2'd3, 0); d_end(0);
                submit(DL, 0); desc_expect_err(4'd1, 4'd0, "GEMV err: LD mode 3");
                dl_begin(DL); d_gemv(GW + 8, 40, 1, 64, 1024, 500, 1, 0); d_end(0);
                submit(DL, 0); desc_expect_err(4'd1, 4'd0, "GEMV err: DDR not 16-byte aligned");
                // ---- the same GEMVs over PCPI (gemv_cfg / gemv_run): x by a PCPI LD,
                //      3 strips C step 2, then accumulate with x resident
                cfg_ld(1, 64, 64, 0);
                ld(GX, M_A, 500);
                gemv_cfg(64, 1040, 500, 2);
                r0 = gx_reads;
                gemv_run(GW, 40, 3, 0);
                fence(0);
                r1 = gx_reads;
                gemv_ref(GW, 0, 3, 64, 1040, 0);
                gemv_check(40, 3, 2, "PCPI GEMV: 3 strips, C step 2");
                gemv_run(GW + 16, 40, 3, 1);
                fence(0);
                r2 = gx_reads;
                gemv_ref(GW + 16, 0, 3, 64, 1040, 1);
                gemv_check(40, 3, 2, "PCPI GEMV: accumulate, x resident");
                gemv_checks = gemv_checks + 1;
                if (r1 - r0 != 4 || r2 != r1) fail("PCPI GEMV: x words read (4, then resident)");
                // 8 strips, K = 256 across the SPAD_A banks; the configuration is sticky
                cfg_ld(1, 256, 256, 0);
                ld(GX + 64, M_A, SW/2 - 8);
                gemv_cfg(256, 4096 + 16, SW/2 - 8, 1);
                gemv_run(GW, CW/2 - 4, 8, 0);
                fence(0);
                gemv_ref(GW, 64, 8, 256, 4096 + 16, 0);
                gemv_check(CW/2 - 4, 8, 1, "PCPI GEMV: 8 strips, K = 256, across banks");
                gemv_run(GW, CW/2 - 4, 8, 1);                     // (no gemv_cfg: kept)
                fence(0);
                gemv_ref(GW, 64, 8, 256, 4096 + 16, 1);
                gemv_check(CW/2 - 4, 8, 1, "PCPI GEMV: configuration kept between runs");
                // errors as the descriptor's: unaligned DDR; K bytes not a multiple of 256
                gemv_cfg(64, 1040, 500, 2);
                gemv_run(GW + 8, 40, 1, 0);
                desc_expect_err(4'd1, 4'd0, "PCPI GEMV err: DDR not 16-byte aligned");
                g_op(3'd0, G_KBYTES, 1000);
                gemv_run(GW, 40, 1, 0);
                desc_expect_err(4'd1, 4'd0, "PCPI GEMV err: K bytes not a multiple of 256");
                // funct7 = 3 funct3 = 2 stays unclaimed (the core traps)
                pcpi_exec(custom0(3'd2, 7'd3), 0, 0);
                gemv_checks = gemv_checks + 1;
                if (pc_cycles >= 0) fail("PCPI GEMV: funct3 = 2 answered");
                if (MR > 1) gemv_mr_tests;
                else begin
                    // two rows of x on a one-row unit: a shape error, not run as one row
                    dl_begin(DL); d_gemv_m(GW, 40, 3, 64, 1040, 500, 2, 0, 2); d_end(0);
                    submit(DL, 0); desc_expect_err(4'd1, 4'd0, "GEMV err: two rows on MR = 1");
                end
                cfg_ld(1, 8, 8, 0);
            end else begin
                dl_begin(DL); d_gemv(GW, 40, 3, 64, 1040, 500, 2, 0); d_end(0);
                submit(DL, 0); desc_expect_err(4'd1, 4'd0, "GEMV err: no GEMV unit");
                // without the unit gemv_run is unclaimed (the core traps)
                pcpi_exec(custom0(3'd1, 7'd3), GW, 32'h0002_0028);
                gemv_checks = gemv_checks + 1;
                if (pc_cycles >= 0) fail("PCPI GEMV answered without a GEMV unit");
            end
        end
    endtask

    task desc_tests;
        integer i;
        begin
            cfg_ex(1, 0, 0, 1);
            // ---- ordering: PCPI commands after a submit wait for the list
            //      list: LD RS -> SPAD_A 100, ST SPAD_A 100 -> RD; then PCPI LD
            //      RS+0x100 -> SPAD_A 100 must not overtake the list's ST
            dl_begin(DL);
            d_ld(RS, la(M_A, 100), 1, 8, 8, 0, 0);
            d_st(RD, la(M_A, 100), 1, 8, 8, 0);
            d_end(32'hA11);
            desc_status(ds_addr, done0, ds_stat, ds_err, ds_exec);
            submit(DL, 0);
            cfg_ld(1, 8, 8, 0);
            ld(RS + 32'h100, M_A, 100);
            fence(0);
            desc_true(!xst[1], "desc order: sticky error");
            desc_true(mem64(RD) === mem64(RS), "desc order: PCPI LD overtook the list's ST");
            desc_true(spad_a64(100) === mem64(RS + 32'h100), "desc order: PCPI LD lost");
            desc_status(ds_addr, ds_done, ds_stat, ds_err, ds_exec);
            desc_true(ds_done === done0 + 1 && ds_stat === 32'hA11 && ds_exec === 3 && ds_addr === DL + 128,
                      "desc: END status / counters");

            // ---- DDR dependency: ST 4 KB then LD of its last 8 bytes, with and without FENCE
            for (i = 0; i < 4104; i = i + 1) mem[RD + 32'h1000 - MEM_BASE + i] = 8'hA5;
            dl_begin(DL);
            d_st(RD + 32'h1000, la(M_A, 0), 1, 4096, 4096, 0);
            d_fence(0);
            d_ld(RD + 32'h1000 + 4088, la(M_B, 200), 1, 8, 8, 0, 0);
            d_end(0);
            submit(DL, 0);
            fence(0);
            desc_true(spad_b64(200) === mem64(RD + 32'h1000 + 4088) &&
                      mem64(RD + 32'h1000 + 4088) !== 64'hA5A5A5A5A5A5A5A5, "desc FENCE: LD saw stale DDR");
            for (i = 0; i < 4104; i = i + 1) mem[RD + 32'h1000 - MEM_BASE + i] = 8'hA5;
            dl_begin(DL);
            d_st(RD + 32'h1000, la(M_A, 0), 1, 4096, 4096, 0);
            d_ld(RD + 32'h1000 + 4088, la(M_B, 201), 1, 8, 8, 0, 0);   // no FENCE: DDR is not tracked
            d_end(0);
            submit(DL, 0);
            fence(0);
            desc_true(spad_b64(201) === 64'hA5A5A5A5A5A5A5A5,
                      "desc no-FENCE: expected the stale DDR value (test would not detect a missing FENCE)");
            // the same with FENCE_BEFORE on the LD
            for (i = 0; i < 4104; i = i + 1) mem[RD + 32'h1000 - MEM_BASE + i] = 8'hA5;
            dl_begin(DL);
            d_st(RD + 32'h1000, la(M_A, 0), 1, 4096, 4096, 0);
            d_ld(RD + 32'h1000 + 4088, la(M_B, 202), 1, 8, 8, 0, 8'h08);
            d_end(0);
            submit(DL, 0);
            fence(0);
            desc_true(spad_b64(202) === mem64(RD + 32'h1000 + 4088), "desc FENCE_BEFORE: LD saw stale DDR");

            // ---- JUMP across three segments, END status
            dl_begin(DL);             d_ld(RS + 8,  la(M_A, 300), 1, 8, 8, 0, 0); d_jump(DL + 32'h2000);
            dl_begin(DL + 32'h2000);  d_ld(RS + 16, la(M_A, 301), 1, 8, 8, 0, 0); d_jump(DL + 32'h4000);
            dl_begin(DL + 32'h4000);  d_ld(RS + 24, la(M_A, 302), 1, 8, 8, 0, 0); d_end(32'h1234);
            desc_status(ds_addr, done0, ds_stat, ds_err, ds_exec);
            submit(DL, 0);
            fence(0);
            desc_status(ds_addr, ds_done, ds_stat, ds_err, ds_exec);
            desc_true(spad_a64(300) === mem64(RS + 8) && spad_a64(301) === mem64(RS + 16) &&
                      spad_a64(302) === mem64(RS + 24), "desc JUMP: a segment was not executed");
            desc_true(ds_done === done0 + 1 && ds_stat === 32'h1234 && ds_exec === 6 &&
                      ds_addr === DL + 32'h4000 + 64, "desc JUMP: status / counters");

            // ---- count: 2 of 3 commands, no END reached
            hw_a_set(310, 0); hw_a_set(311, 0); hw_a_set(312, 0);
            dl_begin(DL);
            d_ld(RS + 32, la(M_A, 310), 1, 8, 8, 0, 0);
            d_ld(RS + 40, la(M_A, 311), 1, 8, 8, 0, 0);
            d_ld(RS + 48, la(M_A, 312), 1, 8, 8, 0, 0);
            d_end(32'hBAD);
            desc_status(ds_addr, done0, ds_stat, ds_err, ds_exec);
            submit(DL, 2);
            fence(0);
            desc_status(ds_addr, ds_done, ds_stat, ds_err, ds_exec);
            desc_true(spad_a64(310) === mem64(RS + 32) && spad_a64(311) === mem64(RS + 40) &&
                      spad_a64(312) === 64'd0, "desc count: wrong commands executed");
            desc_true(ds_exec === 2 && ds_done === done0, "desc count: status");

            // ---- RELOC: DDR address = BASE1 + offset
            cfg(8'd12, RS + 32'h800);                              // BASE1
            dl_begin(DL);
            d_ld(32'h40, la(M_A, 320), 1, 8, 8, 0, 8'h03);         // RELOC, BASESEL = 1
            d_end(0);
            submit(DL, 0);
            fence(0);
            desc_true(spad_a64(320) === mem64(RS + 32'h840), "desc RELOC: wrong address");

            // ---- errors
            dl_begin(DL);
            d_ld(RS, la(M_A, 330), 1, 8, 8, 0, 0);
            put64(DL + 64, 0);                                     // an all-zero descriptor (opcode 0)
            submit(DL, 0);
            desc_expect_err(4'd1, 4'd4, "desc error: zero descriptor");
            desc_status(ds_addr, ds_done, ds_stat, ds_err, ds_exec);
            desc_true(ds_err === 1, "desc error: DESC_ERR_IDX");
            dl_begin(DL);
            d_put(DS_LD, 8'h00, {32'd0, RS}, {16'd8, 16'd1, la(M_A, 331)}, 64'd8, 0, 0);
            put64(DL, {32'd0, 12'h001, 4'd0, 8'h00, DS_LD});          // header reserved bit 20 set
            submit(DL, 0);
            desc_expect_err(4'd1, 4'd4, "desc error: reserved header bit");
            submit(DL + 8, 0);                                     // misaligned list
            desc_expect_err(4'd1, 4'd4, "desc error: misaligned list address");
            dl_begin(DL);
            d_ld(RS, la(M_A, 332), 1, 12, 16, 0, 0);               // row_bytes 12: rejected by the scheduler
            d_end(0);
            submit(DL, 0);
            desc_expect_err(4'd1, 4'd0, "desc error: invalid LD shape (scheduler)");
            dl_begin(DL);
            d_end(0);
            inject_rresp = 1;                                      // SLVERR on the descriptor fetch
            submit(DL, 0);
            fence(0);
            inject_rresp = 0;
            desc_true(xst[1] === 1'b1 && xst[11:8] === 4'd3 && xst[15:12] === 4'd4, "desc error: fetch SLVERR");
            mat_op(F_RESET, 0, 0);
            fence(0);
            desc_true(!xst[1], "desc error: no recovery after SLVERR");
            // recovery: a good list runs
            dl_begin(DL);
            d_ld(RS + 56, la(M_A, 333), 1, 8, 8, 0, 0);
            d_end(32'h600D);
            submit(DL, 0);
            fence(0);
            desc_true(!xst[1] && spad_a64(333) === mem64(RS + 56), "desc: list after recovery");

            // ---- performance counter FETCH_DESC (28) counts decoded descriptors
            if (PERF != 0) begin
                dl_begin(DL);
                for (i = 0; i < 9; i = i + 1) d_ld(RS + 8 * i, la(M_A, 340 + i), 1, 8, 8, 0, 0);
                d_end(0);
                perf_ctl(2'b11);
                submit(DL, 0);
                fence(0);
                perf_ctl(2'b00);
                perf_snap;
                desc_true(pc_a[28] === 10, "desc perf: FETCH_DESC != decoded descriptors");
                desc_true(pc_a[PC_CMD_LD] === 9, "desc perf: CMD_LD");
            end
        end
    endtask

    // ---------------------------------------------------------- tests
    integer    cs, total_cycles, min_cycles, max_cycles, bursts_before;
    reg [31:0] a_addr, b_addr, c_addr, cyc;
    reg        use_irq;

    initial begin
        $readmemh("a.hex", a_vec);
        $readmemh("b.hex", b_vec);
        $readmemh("c.hex", c_vec);
        for (e = 0; e < MEM_BYTES; e = e + 1) mem[e] = 8'hA5;

        repeat (10) @(posedge aclk);
        #1 aresetn = 1;
        repeat (5) @(posedge aclk);

        // reset values
        expect_csr(ID, 32'h4D4D3038, "ID");
        expect_csr(DIM, DIM_888, "DIM reset value");
        expect_csr(STATUS, 32'h0, "STATUS after reset");
        expect_csr(IRQ_STATUS, 32'h0, "IRQ_STATUS after reset");

        // --- golden vectors
        total_cycles = 0; min_cycles = 32'h7FFFFFFF; max_cycles = 0;
        for (cs = 0; cs < NC; cs = cs + 1) begin
            // each case in its own 1 KB block, operands at varying 8-byte offsets
            a_addr = MEM_BASE + cs * 32'h400 + (cs % 8) * 8;
            b_addr = MEM_BASE + cs * 32'h400 + 32'h100 + ((cs * 3) % 8) * 8;
            c_addr = MEM_BASE + cs * 32'h400 + 32'h200 + ((cs * 5) % 8) * 8;
            load_matrix(a_addr, 8 * cs, 0);
            load_matrix(b_addr, 8 * cs, 1);
            poison(c_addr, 272);
            use_irq = cs % 2;
            run(a_addr, b_addr, c_addr, use_irq ? 3'b100 : 3'b000);
            wait_done(use_irq);
            if (status[2:1] != 2'b00) fail("error/busy set after a good run");
            check_c(cs, c_addr);
            csr_read(CYCLES, cyc);
            total_cycles = total_cycles + cyc;
            if (cyc < min_cycles) min_cycles = cyc;
            if (cyc > max_cycles) max_cycles = cyc;
            if (use_irq) begin
                if (!irq) fail("irq not asserted with irq_enable");
                csr_write(IRQ_STATUS, 1);                          // W1C
                @(posedge aclk);
                if (irq) fail("irq still asserted after IRQ_STATUS W1C");
                expect_csr(IRQ_STATUS, 0, "IRQ_STATUS after W1C");
                csr_write(CTRL, 0);                                 // irq_enable off
            end else begin
                if (irq) fail("irq asserted without irq_enable");
                expect_csr(IRQ_STATUS, 1, "IRQ_STATUS latched without irq_enable");
                csr_write(IRQ_STATUS, 1);   // else irq fires as soon as it is enabled
            end
        end

        // --- config writes are ignored while busy; start while busy is ignored
        cs = 5;
        a_addr = MEM_BASE + 32'h8000; b_addr = MEM_BASE + 32'h8100; c_addr = MEM_BASE + 32'h8200;
        load_matrix(a_addr, 8 * cs, 0);
        load_matrix(b_addr, 8 * cs, 1);
        poison(c_addr, 272);
        run(a_addr, b_addr, c_addr, 3'b000);
        csr_write(SRC_A, MEM_BASE + 32'h9000);
        csr_write(DST, MEM_BASE + 32'h9200);
        csr_write(CTRL, 1);
        wait_done(0);
        check_c(cs, c_addr);
        expect_csr(SRC_A, a_addr, "SRC_A written while busy");

        // --- soft reset clears status and IRQ_STATUS
        csr_write(CTRL, 32'h2);
        expect_csr(STATUS, 0, "STATUS after soft reset");
        expect_csr(IRQ_STATUS, 0, "IRQ_STATUS after soft reset");

        // --- error: DIM not 8x8x8 (no bus traffic)
        bursts_before = rd_bursts + wr_bursts;
        csr_write(DIM, {2'b0, 10'd4, 10'd4, 10'd4});
        csr_write(CTRL, 1);
        wait_done(0);
        if (status !== {20'd0, 4'd1, 5'd0, 3'b101}) fail("DIM error: wrong STATUS");
        if (rd_bursts + wr_bursts != bursts_before) fail("DIM error: unit touched memory");
        csr_write(DIM, DIM_888);

        // --- error: misaligned A
        run(MEM_BASE + 32'h8004, b_addr, c_addr, 3'b000);
        wait_done(0);
        if (status !== {20'd0, 4'd2, 5'd0, 3'b101}) fail("misaligned A: wrong STATUS");

        // --- error: C would cross a 4 KB page
        run(a_addr, b_addr, MEM_BASE + 32'hAF08, 3'b000);
        wait_done(0);
        if (status !== {20'd0, 4'd2, 5'd0, 3'b101}) fail("4 KB crossing: wrong STATUS");
        if (rd_bursts + wr_bursts != bursts_before) fail("address error: unit touched memory");

        // --- error: SLVERR while reading; C must not be written
        poison(c_addr, 272);
        inject_rresp = 1;
        run(a_addr, b_addr, c_addr, 3'b000);
        wait_done(0);
        inject_rresp = 0;
        if (status !== {20'd0, 4'd3, 5'd0, 3'b101}) begin fail("read SLVERR: wrong STATUS"); $display("   STATUS = %08x, timeout %0d", status, timeout); end
        if (mem32(c_addr) !== 32'hA5A5A5A5) fail("read SLVERR: C was written anyway");

        // --- error: SLVERR on write response
        inject_bresp = 1;
        run(a_addr, b_addr, c_addr, 3'b000);
        wait_done(0);
        inject_bresp = 0;
        if (status !== {20'd0, 4'd4, 5'd0, 3'b101}) begin fail("write SLVERR: wrong STATUS"); $display("   STATUS = %08x, timeout %0d", status, timeout); end

        // --- recovery after errors
        poison(c_addr, 272);
        run(a_addr, b_addr, c_addr, 3'b000);
        wait_done(0);
        if (status !== 32'h1) begin fail("recovery run: wrong STATUS"); $display("   STATUS = %08x, timeout %0d", status, timeout); end
        check_c(cs, c_addr);

        // ================= custom-instruction (PCPI) path =================
        // --- all golden vectors via mat_trigger / mat_wait, no CSR access
        for (cs = 0; cs < NC; cs = cs + 1) begin
            // own 1 KB block per case: A +0x000, B +0x080, C +0x100 (+ small offsets)
            a_addr = MEM_BASE + 32'h10000 + cs * 32'h400 + (cs % 8) * 8;
            b_addr = MEM_BASE + 32'h10000 + cs * 32'h400 + 32'h80 + (cs % 4) * 8;
            c_addr = MEM_BASE + 32'h10000 + cs * 32'h400 + 32'h100 + (cs % 3) * 8;
            load_matrix(a_addr, 8 * cs, 0);
            load_matrix(b_addr, 8 * cs, 1);
            poison(c_addr, 272);
            put_desc(MEM_BASE + 32'h18000 + 16 * cs, a_addr, b_addr, DIM_888);
            mat_op(F_TRIGGER, MEM_BASE + 32'h18000 + 16 * cs, c_addr);
            if (pc_wr) fail("mat_trigger wrote rd");
            mat_op(F_WAIT, 0, 0);
            if (!pc_wr || pc_rd !== 32'h1) fail("mat_wait: status not done/ok");
            check_c(cs, c_addr);
            mat_op(F_CYCLES, 0, 0);
            if (!pc_wr || pc_rd == 0) fail("mat_cycles returned 0");
        end
        expect_csr(SRC_A, a_addr, "SRC_A after mat_trigger (from descriptor)");
        expect_csr(DST, c_addr, "DST after mat_trigger");

        // --- mat_status while busy, then trigger-while-busy stalls until idle
        cs = 3;
        a_addr = MEM_BASE + 32'hC000; b_addr = MEM_BASE + 32'hC100; c_addr = MEM_BASE + 32'hC200;
        load_matrix(a_addr, 8 * cs, 0);
        load_matrix(b_addr, 8 * cs, 1);
        poison(c_addr, 272);
        poison(MEM_BASE + 32'hC400, 272);
        put_desc(MEM_BASE + 32'hF000, a_addr, b_addr, DIM_888);
        mat_op(F_TRIGGER, MEM_BASE + 32'hF000, c_addr);
        mat_op(F_STATUS, 0, 0);
        if (pc_rd[1] !== 1'b1 || pc_cycles > 2) fail("mat_status: not immediate / busy not set");
        mat_op(F_TRIGGER, MEM_BASE + 32'hF000, MEM_BASE + 32'hC400);   // same A/B, second C
        if (pc_cycles < 40) fail("mat_trigger while busy did not stall");
        mat_op(F_WAIT, 0, 0);
        if (pc_rd !== 32'h1) fail("second job status");
        check_c(cs, c_addr);
        check_c(cs, MEM_BASE + 32'hC400);

        // --- errors: misaligned descriptor, bad DIM in descriptor
        mat_op(F_TRIGGER, MEM_BASE + 32'hF008, c_addr);
        mat_op(F_WAIT, 0, 0);
        if (pc_rd !== {20'd0, 4'd2, 5'd0, 3'b101}) fail("misaligned descriptor: wrong status");
        put_desc(MEM_BASE + 32'hF010, a_addr, b_addr, {2'b0, 10'd16, 10'd8, 10'd8});
        mat_op(F_TRIGGER, MEM_BASE + 32'hF010, c_addr);
        mat_op(F_WAIT, 0, 0);
        if (pc_rd !== {20'd0, 4'd1, 5'd0, 3'b101}) fail("descriptor DIM error: wrong status");
        csr_write(DIM, DIM_888);   // the descriptor also loaded DIM into the CSR

        // --- mat_reset clears status
        mat_op(F_RESET, 0, 0);
        mat_op(F_STATUS, 0, 0);
        if (pc_rd !== 32'h0) fail("mat_reset did not clear status");

        // --- unknown encodings are not claimed (core must trap)
        pcpi_exec(custom0(3'd5, 7'd0), 0, 0);
        if (pc_cycles >= 0) fail("funct3=5 was answered");
        pcpi_exec(custom0(3'd0, 7'd4), 0, 0);
        if (pc_cycles >= 0) fail("funct7=4 was answered");
        if (!GEMV) begin                          // (funct7 = 3: GEMV over PCPI when the unit has it)
            pcpi_exec(custom0(3'd0, 7'd3), 0, 0);
            if (pc_cycles >= 0) fail("funct7=3 was answered without a GEMV unit");
        end
        pcpi_exec(custom0(3'd2, 7'd2), 0, 0);
        if (pc_cycles >= 0) fail("funct7=2 funct3=2 was answered");
        pcpi_exec(32'h02B50533, 0, 0);            // mul a0,a0,a1 (not custom-0)
        if (pc_cycles >= 0) fail("standard MUL claimed by matmul_pcpi");

        // --- CSR start, then mat_trigger while the CSR job runs
        poison(c_addr, 272);
        poison(MEM_BASE + 32'hC400, 272);
        run(a_addr, b_addr, c_addr, 3'b000);
        mat_op(F_TRIGGER, MEM_BASE + 32'hF000, MEM_BASE + 32'hC400);
        mat_op(F_WAIT, 0, 0);
        if (pc_rd !== 32'h1) fail("CSR + PCPI mix: status");
        check_c(cs, c_addr);
        check_c(cs, MEM_BASE + 32'hC400);

        // =============================================== new ISA: GEMM
        // shapes in units of D (D = 8: 24x16x40, 16x32x128, 8x8x8, 32x32x64)
        gemm(3*D, 2*D, 5*D, MEM_BASE + 32'h20000, MEM_BASE + 32'h22000, MEM_BASE + 32'h24000, 0, 0);
        gemm(2*D, 4*D, 128, MEM_BASE + 32'h20000, MEM_BASE + 32'h22000, MEM_BASE + 32'h24000, 1, MEM_BASE + 32'h28000);
        gemm(D, D, D,       MEM_BASE + 32'h20000, MEM_BASE + 32'h22000, MEM_BASE + 32'h24000, 1, MEM_BASE + 32'h28000);
        gemm(4*D, 4*D, 8*D, MEM_BASE + 32'h20000, MEM_BASE + 32'h22000, MEM_BASE + 32'h24000, 0, 0);
        gemm_cycles_main = gemm_cycles;                     // (the perf tests run more GEMMs)

        // ======================================= M3: quantized GEMMs
        // D = 8: 32x32x64, 16x48x40, 24x16x128
        qgemm(4*D, 4*D, 8*D, 0, 181, 15, -3);
        qgemm_cycles_first = qgemm_cycles;
        qgemm(2*D, 6*D, 5*D, 1, -97, 12, 7);
        qgemm(3*D, 2*D, 128, 0, 1, 0, 0);

        // ===================================== scoreboard: random stream
        // ============================= performance counters (P1)
        perf_gemm(4*D, 4*D, 8*D, 0);
        perf_gemm(3*D, 2*D, 5*D, 1);
        perf_qgemm(4*D, 4*D, 8*D);
        perf_hazard;
        perf_ctl_tests;

        random_stream(120);

        // ============================= descriptor lists (D2)
        gemm_via_list = 1;
        gemm(4*D, 4*D, 8*D, MEM_BASE + 32'h20000, MEM_BASE + 32'h22000, MEM_BASE + 32'h24000, 0, 0);
        gemm_cycles_list = gemm_cycles;
        gemm(3*D, 2*D, 5*D, MEM_BASE + 32'h20000, MEM_BASE + 32'h22000, MEM_BASE + 32'h24000, 1, MEM_BASE + 32'h28000);
        gemm_via_list = 0;
        rs_via_list = 1;
        random_stream(120);
        rs_via_list = 0;
        desc_tests;
        l1_tests;
        l2_pcpi_tests;
        if (D == 16) gemv_tests;

        // ================================================ new-ISA errors
        cfg_ld(2, 12, 16, 0);                                 // row_bytes not a multiple of 8
        ld(MEM_BASE + 32'h30000, M_A, 100);
        fence(0);
        if (xst[1] !== 1'b1 || xst[11:8] !== 4'd1 || xst[15:12] !== 4'd0) fail("bad LD shape: wrong ext status");
        rk = hw_a(200);
        cfg_ld(1, 8, 8, 0);
        ld(MEM_BASE + 32'h30000, M_A, 200);                   // dropped while the error is set
        fence(0);
        cmp_h = hw_a(200);
        if (cmp_h[8*D-1:0] !== rk) fail("command executed after a sticky error");
        mat_op(F_RESET, 0, 0);
        fence(0);
        if (xst[1]) fail("mat_reset did not clear the sticky error");
        ld(MEM_BASE + 32'h30000, M_A, 200);
        fence(0);
        cmp_h = hw_a(200);                                    // 8 bytes: lane 0 of the word
        if (xst[1] || cmp_h[63:0] !== {mem[32'h30007], mem[32'h30006], mem[32'h30005], mem[32'h30004],
                                       mem[32'h30003], mem[32'h30002], mem[32'h30001], mem[32'h30000]})
            fail("LD after mat_reset");
        ex(SW - 8, 0, 0, 2, 0);                               // A strip past the end of SPAD_A
        fence(0);
        if (xst[11:8] !== 4'd2 || xst[15:12] !== 4'd2) fail("EX range: wrong ext status");
        mat_op(F_RESET, 0, 0);
        ld(MEM_BASE + 32'h30000, 4'd0, 0);                    // no such memory
        fence(0);
        if (xst[11:8] !== 4'd2) fail("bad memory id: wrong ext status");
        mat_op(F_RESET, 0, 0);
        // (funct7 = 1 uses all funct3 values: 5 mat_perf, 6 mat_submit, 7 mat_notify)
        expect_csr(8'h24, 32'h01E0_0000 + (PERF != 0 ? 32'h0010_0000 : 32'd0) + (GEMV ? 32'h0600_0000 : 32'd0) +
                   (GEMV == 2 ? 32'h0800_0000 : 32'd0) + (GEMV != 0 && MR >= 2 ? 32'h3000_0000 : 32'd0) + (MAW > 32 ? 32'h4000_0000 : 32'd0) + (ARGMAX ? 32'h8000_0000 : 32'd0) +
                   NP * 32'h0001_0000 + D * 256 + D,
                   "CAPS");     // [27] GEMV two beats per port, [26] GEMV over PCPI, [25] GEMV, [24] command ext., [23] fp32 VE, [22] notify, [21] desc, [20] perf, 1 port, VL = D, D
        csr_read(8'h28, ext_rd);
        if (ext_rd[0] !== 1'b1 || ext_rd[1] !== 1'b0) fail("EXT_STATUS not idle/ok at the end");
        if (seg_bad) begin
            $display("ERROR: %0d bursts with a wrong segment mapping (MAW = %0d, HI = %0d)", seg_bad, MAW, HI);
            errors = errors + 1;
        end

        repeat (20) @(posedge aclk);
        $display("TB %s: %0d errors | legacy: %0d golden cases x (CSR + PCPI), %0d cycles/job avg | D=%0d | new ISA: 4 GEMMs (%0dx%0dx%0d in %0d cycles = %0d MAC/cycle) | random stream %0d LD / %0d EX / %0d ST / %0d VE | 3 quantized GEMMs (%0dx%0dx%0d in %0d cycles) | perf counters: %0d checks | descriptors: list GEMM %0d cycles, %0d checks | L1: %0d checks | L2 PCPI: %0d checks | GEMV: %0d checks | error paths",
                 errors ? "FAIL" : "PASS", errors, NC, total_cycles / NC, D, 4*D, 4*D, 8*D, gemm_cycles_main, 4*D*4*D*8*D / gemm_cycles_main,
                 n_ld, n_ex, n_st, n_ve, 4*D, 4*D, 8*D, qgemm_cycles_first, perf_checks,
                 gemm_cycles_list, desc_checks, l1_checks, l2_checks, gemv_checks);
        $finish;
    end

    initial begin
        #5_000_000;
        $display("TB FAIL: global timeout");
        $finish;
    end
endmodule
