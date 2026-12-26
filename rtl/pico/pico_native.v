// PicoRV32 on its native memory interface with an address router
// (docs/local_memory_t0b.md; the ITCM plan's step T0b).
//
// Replaces the picorv32_axi IP in the pico_processor hierarchy. The core is
// the same picorv32 (rtl/picorv32/picorv32.v) with the overlay's parameters;
// its native memory interface goes to a router:
//   0xC000_0000 .. LOCAL_BYTES-1   the program BRAM's port A directly (bram_*),
//                                  one cycle per access, no AXI
//   0xC000_8000 .. +0x1F           the router's counters (read; any write clears)
//   everything else                picorv32_axi_adapter -> mem_axi (AXI4-Lite):
//                                  DDR and the accelerator's CSRs, as before
// The ARM side of the BRAM (port B, psBramController) is unchanged, so rt_fw,
// the mailbox and the performance counter area keep their addresses.
//
// One transaction at a time: PicoRV32 holds mem_valid, mem_addr, mem_wdata
// and mem_wstrb stable until mem_ready, and drops mem_valid for at least one
// cycle after it. A local access is issued once (bram_en for one cycle) and
// answered the next cycle; the adapter sees mem_valid only for addresses
// outside the local windows.
//
// Counters (32 bits, wrap; read at COUNT_BASE + 4 * i):
//   0  local accesses           1  local instruction fetches
//   2  AXI accesses             3  AXI instruction fetches
//   4  cycles waiting on AXI    5  of which instruction fetches
//   6  cycles (free-running)    7  ID 0x7C0B_0001 (the router present, version 1)
`timescale 1ns / 1ps

module pico_native #(
    parameter [31:0] PROGADDR_RESET = 32'hC000_0000,
    parameter [31:0] STACKADDR      = 32'hC000_2000,
    parameter [31:0] LOCAL_BASE     = 32'hC000_0000,
    parameter integer LOCAL_BYTES   = 8192,
    parameter [31:0] COUNT_BASE     = 32'hC000_8000
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK",
       X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF mem_axi:pcpi:bram, ASSOCIATED_RESET resetn" *)
    input  wire        clk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 resetn RST",
       X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire        resetn,
    output wire        trap,

    // AXI4-Lite master: DDR and the accelerator's CSRs
    (* X_INTERFACE_PARAMETER = "PROTOCOL AXI4LITE, DATA_WIDTH 32, ADDR_WIDTH 32" *)
    output wire        mem_axi_awvalid,
    input  wire        mem_axi_awready,
    output wire [31:0] mem_axi_awaddr,
    output wire [ 2:0] mem_axi_awprot,
    output wire        mem_axi_wvalid,
    input  wire        mem_axi_wready,
    output wire [31:0] mem_axi_wdata,
    output wire [ 3:0] mem_axi_wstrb,
    input  wire        mem_axi_bvalid,
    output wire        mem_axi_bready,
    input  wire [ 1:0] mem_axi_bresp,
    output wire        mem_axi_arvalid,
    input  wire        mem_axi_arready,
    output wire [31:0] mem_axi_araddr,
    output wire [ 2:0] mem_axi_arprot,
    input  wire        mem_axi_rvalid,
    output wire        mem_axi_rready,
    input  wire [31:0] mem_axi_rdata,
    input  wire [ 1:0] mem_axi_rresp,

    // the program BRAM's port A (blk_mem_gen in BRAM controller mode: byte
    // addresses, byte write enables, read latency 1)
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 bram CLK",
       X_INTERFACE_MODE = "master",
       X_INTERFACE_PARAMETER = "MASTER_TYPE BRAM_CTRL, MEM_SIZE 8192, MEM_WIDTH 32, MEM_ECC NONE, READ_LATENCY 1" *)
    output wire        bram_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 bram RST" *)
    output wire        bram_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 bram EN" *)
    output wire        bram_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 bram WE" *)
    output wire [ 3:0] bram_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 bram ADDR" *)
    output wire [31:0] bram_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 bram DIN" *)
    output wire [31:0] bram_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 bram DOUT" *)
    input  wire [31:0] bram_dout,

    // PicoRV32 co-processor interface (bus definition in rtl/ip/pcpi_v1_0)
    (* X_INTERFACE_INFO = "cliffordwolf:ip:pcpi:1.0 pcpi pcpi_valid", X_INTERFACE_MODE = "master" *)
    output wire        pcpi_valid,
    (* X_INTERFACE_INFO = "cliffordwolf:ip:pcpi:1.0 pcpi pcpi_insn" *)
    output wire [31:0] pcpi_insn,
    (* X_INTERFACE_INFO = "cliffordwolf:ip:pcpi:1.0 pcpi pcpi_rs1" *)
    output wire [31:0] pcpi_rs1,
    (* X_INTERFACE_INFO = "cliffordwolf:ip:pcpi:1.0 pcpi pcpi_rs2" *)
    output wire [31:0] pcpi_rs2,
    (* X_INTERFACE_INFO = "cliffordwolf:ip:pcpi:1.0 pcpi pcpi_wr" *)
    input  wire        pcpi_wr,
    (* X_INTERFACE_INFO = "cliffordwolf:ip:pcpi:1.0 pcpi pcpi_rd" *)
    input  wire [31:0] pcpi_rd,
    (* X_INTERFACE_INFO = "cliffordwolf:ip:pcpi:1.0 pcpi pcpi_wait" *)
    input  wire        pcpi_wait,
    (* X_INTERFACE_INFO = "cliffordwolf:ip:pcpi:1.0 pcpi pcpi_ready" *)
    input  wire        pcpi_ready
);
    wire        mem_valid, mem_instr, mem_ready;
    wire [31:0] mem_addr, mem_wdata, mem_rdata;
    wire [ 3:0] mem_wstrb;

    picorv32 #(
        .COMPRESSED_ISA (1), .ENABLE_MUL (1), .ENABLE_DIV (1), .ENABLE_PCPI (1),
        .PROGADDR_RESET (PROGADDR_RESET), .STACKADDR (STACKADDR)
    ) core (
        .clk(clk), .resetn(resetn), .trap(trap),
        .mem_valid(mem_valid), .mem_instr(mem_instr), .mem_ready(mem_ready),
        .mem_addr(mem_addr), .mem_wdata(mem_wdata), .mem_wstrb(mem_wstrb), .mem_rdata(mem_rdata),
        .mem_la_read(), .mem_la_write(), .mem_la_addr(), .mem_la_wdata(), .mem_la_wstrb(),
        .pcpi_valid(pcpi_valid), .pcpi_insn(pcpi_insn), .pcpi_rs1(pcpi_rs1), .pcpi_rs2(pcpi_rs2),
        .pcpi_wr(pcpi_wr), .pcpi_rd(pcpi_rd), .pcpi_wait(pcpi_wait), .pcpi_ready(pcpi_ready),
        .irq(32'b0), .eoi(),
        .trace_valid(), .trace_data()
    );

    // ------------------------------------------------------------ decode
    wire sel_local = mem_addr - LOCAL_BASE < LOCAL_BYTES;
    wire sel_count = mem_addr[31:5] == COUNT_BASE[31:5];
    wire sel_axi   = !sel_local && !sel_count;

    // ---------------------------------------------- local: BRAM, counters
    reg         pend;                   // a local access issued last cycle: answer now
    reg         pend_count;             // ... and it was a counter read
    reg  [31:0] count_q;
    wire        issue = mem_valid && !sel_axi && !pend;

    assign bram_clk  = clk;
    assign bram_rst  = !resetn;
    assign bram_en   = issue && sel_local;
    assign bram_we   = issue && sel_local ? mem_wstrb : 4'b0;
    assign bram_addr = mem_addr - LOCAL_BASE;
    assign bram_din  = mem_wdata;

    // ------------------------------------------------------------- AXI
    wire        axi_ready;
    wire [31:0] axi_rdata;
    picorv32_axi_adapter adapter (
        .clk(clk), .resetn(resetn),
        .mem_axi_awvalid(mem_axi_awvalid), .mem_axi_awready(mem_axi_awready),
        .mem_axi_awaddr(mem_axi_awaddr),   .mem_axi_awprot(mem_axi_awprot),
        .mem_axi_wvalid(mem_axi_wvalid),   .mem_axi_wready(mem_axi_wready),
        .mem_axi_wdata(mem_axi_wdata),     .mem_axi_wstrb(mem_axi_wstrb),
        .mem_axi_bvalid(mem_axi_bvalid),   .mem_axi_bready(mem_axi_bready),
        .mem_axi_arvalid(mem_axi_arvalid), .mem_axi_arready(mem_axi_arready),
        .mem_axi_araddr(mem_axi_araddr),   .mem_axi_arprot(mem_axi_arprot),
        .mem_axi_rvalid(mem_axi_rvalid),   .mem_axi_rready(mem_axi_rready),
        .mem_axi_rdata(mem_axi_rdata),
        .mem_valid(mem_valid && sel_axi), .mem_instr(mem_instr), .mem_ready(axi_ready),
        .mem_addr(mem_addr), .mem_wdata(mem_wdata), .mem_wstrb(mem_wstrb), .mem_rdata(axi_rdata)
    );

    assign mem_ready = pend || (sel_axi && axi_ready);
    assign mem_rdata = pend ? (pend_count ? count_q : bram_dout) : axi_rdata;

    // -------------------------------------------------------- counters
    reg [31:0] c_local, c_local_i, c_axi, c_axi_i, c_wait, c_wait_i, c_cyc;
    wire count_clear = issue && sel_count && |mem_wstrb;
    wire axi_done    = mem_valid && sel_axi && axi_ready;

    always @(posedge clk) begin
        if (!resetn) begin
            pend <= 0; pend_count <= 0;
            c_local <= 0; c_local_i <= 0; c_axi <= 0; c_axi_i <= 0; c_wait <= 0; c_wait_i <= 0; c_cyc <= 0;
        end else begin
            pend       <= issue;
            pend_count <= issue && sel_count;
            if (issue && sel_count)
                case (mem_addr[4:2])
                    3'd0: count_q <= c_local;   3'd1: count_q <= c_local_i;
                    3'd2: count_q <= c_axi;     3'd3: count_q <= c_axi_i;
                    3'd4: count_q <= c_wait;    3'd5: count_q <= c_wait_i;
                    3'd6: count_q <= c_cyc;     default: count_q <= 32'h7C0B_0001;
                endcase
            c_cyc <= c_cyc + 1;
            if (count_clear) begin
                c_local <= 0; c_local_i <= 0; c_axi <= 0; c_axi_i <= 0; c_wait <= 0; c_wait_i <= 0;
            end else begin
                if (issue && sel_local) begin
                    c_local   <= c_local + 1;
                    c_local_i <= c_local_i + mem_instr;
                end
                if (axi_done) begin
                    c_axi   <= c_axi + 1;
                    c_axi_i <= c_axi_i + mem_instr;
                end
                if (mem_valid && sel_axi && !axi_ready) begin
                    c_wait   <= c_wait + 1;
                    c_wait_i <= c_wait_i + mem_instr;
                end
            end
        end
    end
endmodule
