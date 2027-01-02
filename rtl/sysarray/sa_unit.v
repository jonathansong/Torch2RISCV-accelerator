// sa_unit: double-buffered matrix accelerator, top level
// (docs/double_buffer_design.md). M1 configuration: D = 8, one DMA port.
//
//   s_axi       legacy CSRs (Phase 2 map + CAPS / EXT_STATUS)
//   m0..3_axi   DMA masters (NPORTS used, the rest tied off) -> the PS's HP / HPC ports;
//               HP_ASYNC: on their own clock hp_aclk, through sa_axi_cdc
//   pcpi        custom-0 instructions: funct7 = 0 legacy, funct7 = 1 new ISA
//
// Engines: LD (DDR -> SPAD/ACC), ST (SPAD/ACC -> DDR), EX (array),
// VE (vector ops on SPAD/ACC, VL = D; M3).
// Memories: SPAD_A / SPAD_B (D-byte words) and ACC (D x int32 words), each
// double-banked; sa_sched orders commands with a bank scoreboard.
`timescale 1ns / 1ps
`include "sa_macros.vh"

module sa_unit #(
    parameter integer D          = 8,
    parameter integer DSP_COLS   = 8,
    parameter integer NPORTS     = 1,
    parameter integer SPAD_WORDS = 131072 / D,        // 128 KB per SPAD
    parameter integer ACC_WORDS  = 262144 / (4 * D),  // 256 KB
    parameter integer PERF       = 1,                 // performance counters (0: removed)
    parameter integer DMA_W      = 64,                // DMA masters' data width: 64 or 128 (K2a)
    parameter integer VEFP_NB    = 8,                 // fp VE: batched special functions (P6; 0: off)
    parameter integer GEMV       = 0,                 // LD mode GEMV, sa_gemv (K2b; D = 16, DMA_W = 128);
                                                      // 2: two beats per port and cycle (needs HP_ASYNC)
    parameter integer HP_ASYNC   = 0,                 // 1: m0..m3 on hp_aclk through sa_axi_cdc (future_work.md §1.5)
    parameter integer GEMV_MR    = 1,                 // rows of x per GEMV command: 2 (MR = 2,
                                                      // docs/multirow_gemv_design.md §4)
    parameter integer MAW        = 32,                // the DMA masters' address width; 40: device address
                                                      // bit 31 selects the high DDR (M2a, docs/ddr_addressing_d0.md)
    parameter integer ARGMAX     = 0                  // fp VE REDUCE ARGMAX (index-carrying max, CAPS bit 31)
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK", X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi, ASSOCIATED_RESET aresetn" *)
    input  wire        aclk,
    // the DMA ports' clock: aclk itself (HP_ASYNC = 0) or the PS HP ports' own (pl_clk1)
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 hp_aclk CLK", X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF m0_axi:m1_axi:m2_axi:m3_axi" *)
    input  wire        hp_aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST", X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire        aresetn,

    // AXI4-Lite CSR slave (legacy map, docs/double_buffer_design.md §8.5)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi AWADDR", X_INTERFACE_PARAMETER = "PROTOCOL AXI4LITE, DATA_WIDTH 32, ADDR_WIDTH 8" *)
    input  wire [7:0]   s_axi_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi AWVALID" *)
    input  wire         s_axi_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi AWREADY" *)
    output wire         s_axi_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi WDATA" *)
    input  wire [31:0]  s_axi_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi WSTRB" *)
    input  wire [3:0]   s_axi_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi WVALID" *)
    input  wire         s_axi_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi WREADY" *)
    output wire         s_axi_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi BRESP" *)
    output wire [1:0]   s_axi_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi BVALID" *)
    output wire         s_axi_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi BREADY" *)
    input  wire         s_axi_bready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi ARADDR" *)
    input  wire [7:0]   s_axi_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi ARVALID" *)
    input  wire         s_axi_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi ARREADY" *)
    output wire         s_axi_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi RDATA" *)
    output wire [31:0]  s_axi_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi RRESP" *)
    output wire [1:0]   s_axi_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi RVALID" *)
    output wire         s_axi_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi RREADY" *)
    input  wire         s_axi_rready,

    // AXI4 master 0 (DMA_W bits): KV260 HP1 (Z1: HP2 via a protocol converter); also the descriptor fetches
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi ARADDR", X_INTERFACE_PARAMETER = "PROTOCOL AXI4, ID_WIDTH 0, MAX_BURST_LENGTH 16, NUM_READ_OUTSTANDING 4, NUM_WRITE_OUTSTANDING 4" *)
    output wire [MAW-1:0] m0_axi_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi ARLEN" *)
    output wire [7:0]   m0_axi_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi ARSIZE" *)
    output wire [2:0]   m0_axi_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi ARBURST" *)
    output wire [1:0]   m0_axi_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi ARCACHE" *)
    output wire [3:0]   m0_axi_arcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi ARPROT" *)
    output wire [2:0]   m0_axi_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi ARVALID" *)
    output wire         m0_axi_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi ARREADY" *)
    input  wire         m0_axi_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi RDATA" *)
    input  wire [DMA_W-1:0] m0_axi_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi RRESP" *)
    input  wire [1:0]   m0_axi_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi RLAST" *)
    input  wire         m0_axi_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi RVALID" *)
    input  wire         m0_axi_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi RREADY" *)
    output wire         m0_axi_rready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi AWADDR" *)
    output wire [MAW-1:0] m0_axi_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi AWLEN" *)
    output wire [7:0]   m0_axi_awlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi AWSIZE" *)
    output wire [2:0]   m0_axi_awsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi AWBURST" *)
    output wire [1:0]   m0_axi_awburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi AWCACHE" *)
    output wire [3:0]   m0_axi_awcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi AWPROT" *)
    output wire [2:0]   m0_axi_awprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi AWVALID" *)
    output wire         m0_axi_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi AWREADY" *)
    input  wire         m0_axi_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi WDATA" *)
    output wire [DMA_W-1:0] m0_axi_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi WSTRB" *)
    output wire [DMA_W/8-1:0] m0_axi_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi WLAST" *)
    output wire         m0_axi_wlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi WVALID" *)
    output wire         m0_axi_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi WREADY" *)
    input  wire         m0_axi_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi BRESP" *)
    input  wire [1:0]   m0_axi_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi BVALID" *)
    input  wire         m0_axi_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m0_axi BREADY" *)
    output wire         m0_axi_bready,

    // AXI4 master 1 (DMA_W bits): KV260 HP3 (-m1_hp 2: HP2); unused when NPORTS <= 1
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi ARADDR", X_INTERFACE_PARAMETER = "PROTOCOL AXI4, ID_WIDTH 0, MAX_BURST_LENGTH 16, NUM_READ_OUTSTANDING 4, NUM_WRITE_OUTSTANDING 4" *)
    output wire [MAW-1:0] m1_axi_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi ARLEN" *)
    output wire [7:0]   m1_axi_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi ARSIZE" *)
    output wire [2:0]   m1_axi_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi ARBURST" *)
    output wire [1:0]   m1_axi_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi ARCACHE" *)
    output wire [3:0]   m1_axi_arcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi ARPROT" *)
    output wire [2:0]   m1_axi_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi ARVALID" *)
    output wire         m1_axi_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi ARREADY" *)
    input  wire         m1_axi_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi RDATA" *)
    input  wire [DMA_W-1:0] m1_axi_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi RRESP" *)
    input  wire [1:0]   m1_axi_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi RLAST" *)
    input  wire         m1_axi_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi RVALID" *)
    input  wire         m1_axi_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi RREADY" *)
    output wire         m1_axi_rready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi AWADDR" *)
    output wire [MAW-1:0] m1_axi_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi AWLEN" *)
    output wire [7:0]   m1_axi_awlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi AWSIZE" *)
    output wire [2:0]   m1_axi_awsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi AWBURST" *)
    output wire [1:0]   m1_axi_awburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi AWCACHE" *)
    output wire [3:0]   m1_axi_awcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi AWPROT" *)
    output wire [2:0]   m1_axi_awprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi AWVALID" *)
    output wire         m1_axi_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi AWREADY" *)
    input  wire         m1_axi_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi WDATA" *)
    output wire [DMA_W-1:0] m1_axi_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi WSTRB" *)
    output wire [DMA_W/8-1:0] m1_axi_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi WLAST" *)
    output wire         m1_axi_wlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi WVALID" *)
    output wire         m1_axi_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi WREADY" *)
    input  wire         m1_axi_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi BRESP" *)
    input  wire [1:0]   m1_axi_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi BVALID" *)
    input  wire         m1_axi_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m1_axi BREADY" *)
    output wire         m1_axi_bready,

    // AXI4 master 2 (DMA_W bits): KV260 HP2 (G5); unused when NPORTS <= 2
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi ARADDR", X_INTERFACE_PARAMETER = "PROTOCOL AXI4, ID_WIDTH 0, MAX_BURST_LENGTH 16, NUM_READ_OUTSTANDING 4, NUM_WRITE_OUTSTANDING 4" *)
    output wire [MAW-1:0] m2_axi_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi ARLEN" *)
    output wire [7:0]   m2_axi_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi ARSIZE" *)
    output wire [2:0]   m2_axi_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi ARBURST" *)
    output wire [1:0]   m2_axi_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi ARCACHE" *)
    output wire [3:0]   m2_axi_arcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi ARPROT" *)
    output wire [2:0]   m2_axi_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi ARVALID" *)
    output wire         m2_axi_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi ARREADY" *)
    input  wire         m2_axi_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi RDATA" *)
    input  wire [DMA_W-1:0] m2_axi_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi RRESP" *)
    input  wire [1:0]   m2_axi_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi RLAST" *)
    input  wire         m2_axi_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi RVALID" *)
    input  wire         m2_axi_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi RREADY" *)
    output wire         m2_axi_rready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi AWADDR" *)
    output wire [MAW-1:0] m2_axi_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi AWLEN" *)
    output wire [7:0]   m2_axi_awlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi AWSIZE" *)
    output wire [2:0]   m2_axi_awsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi AWBURST" *)
    output wire [1:0]   m2_axi_awburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi AWCACHE" *)
    output wire [3:0]   m2_axi_awcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi AWPROT" *)
    output wire [2:0]   m2_axi_awprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi AWVALID" *)
    output wire         m2_axi_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi AWREADY" *)
    input  wire         m2_axi_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi WDATA" *)
    output wire [DMA_W-1:0] m2_axi_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi WSTRB" *)
    output wire [DMA_W/8-1:0] m2_axi_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi WLAST" *)
    output wire         m2_axi_wlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi WVALID" *)
    output wire         m2_axi_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi WREADY" *)
    input  wire         m2_axi_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi BRESP" *)
    input  wire [1:0]   m2_axi_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi BVALID" *)
    input  wire         m2_axi_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m2_axi BREADY" *)
    output wire         m2_axi_bready,

    // AXI4 master 3 (DMA_W bits): KV260 HPC0 or HP0 (G5); unused when NPORTS <= 3
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi ARADDR", X_INTERFACE_PARAMETER = "PROTOCOL AXI4, ID_WIDTH 0, MAX_BURST_LENGTH 16, NUM_READ_OUTSTANDING 4, NUM_WRITE_OUTSTANDING 4" *)
    output wire [MAW-1:0] m3_axi_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi ARLEN" *)
    output wire [7:0]   m3_axi_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi ARSIZE" *)
    output wire [2:0]   m3_axi_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi ARBURST" *)
    output wire [1:0]   m3_axi_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi ARCACHE" *)
    output wire [3:0]   m3_axi_arcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi ARPROT" *)
    output wire [2:0]   m3_axi_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi ARVALID" *)
    output wire         m3_axi_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi ARREADY" *)
    input  wire         m3_axi_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi RDATA" *)
    input  wire [DMA_W-1:0] m3_axi_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi RRESP" *)
    input  wire [1:0]   m3_axi_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi RLAST" *)
    input  wire         m3_axi_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi RVALID" *)
    input  wire         m3_axi_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi RREADY" *)
    output wire         m3_axi_rready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi AWADDR" *)
    output wire [MAW-1:0] m3_axi_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi AWLEN" *)
    output wire [7:0]   m3_axi_awlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi AWSIZE" *)
    output wire [2:0]   m3_axi_awsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi AWBURST" *)
    output wire [1:0]   m3_axi_awburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi AWCACHE" *)
    output wire [3:0]   m3_axi_awcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi AWPROT" *)
    output wire [2:0]   m3_axi_awprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi AWVALID" *)
    output wire         m3_axi_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi AWREADY" *)
    input  wire         m3_axi_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi WDATA" *)
    output wire [DMA_W-1:0] m3_axi_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi WSTRB" *)
    output wire [DMA_W/8-1:0] m3_axi_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi WLAST" *)
    output wire         m3_axi_wlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi WVALID" *)
    output wire         m3_axi_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi WREADY" *)
    input  wire         m3_axi_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi BRESP" *)
    input  wire [1:0]   m3_axi_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi BVALID" *)
    input  wire         m3_axi_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m3_axi BREADY" *)
    output wire         m3_axi_bready,

    // PicoRV32 co-processor interface (bus definition in rtl/ip/pcpi_v1_0)
    (* X_INTERFACE_INFO = "cliffordwolf:ip:pcpi:1.0 pcpi pcpi_valid", X_INTERFACE_MODE = "slave" *)
    input  wire         pcpi_valid,
    (* X_INTERFACE_INFO = "cliffordwolf:ip:pcpi:1.0 pcpi pcpi_insn" *)
    input  wire [31:0]  pcpi_insn,
    (* X_INTERFACE_INFO = "cliffordwolf:ip:pcpi:1.0 pcpi pcpi_rs1" *)
    input  wire [31:0]  pcpi_rs1,
    (* X_INTERFACE_INFO = "cliffordwolf:ip:pcpi:1.0 pcpi pcpi_rs2" *)
    input  wire [31:0]  pcpi_rs2,
    (* X_INTERFACE_INFO = "cliffordwolf:ip:pcpi:1.0 pcpi pcpi_wr" *)
    output wire         pcpi_wr,
    (* X_INTERFACE_INFO = "cliffordwolf:ip:pcpi:1.0 pcpi pcpi_rd" *)
    output wire [31:0]  pcpi_rd,
    (* X_INTERFACE_INFO = "cliffordwolf:ip:pcpi:1.0 pcpi pcpi_wait" *)
    output wire         pcpi_wait,
    (* X_INTERFACE_INFO = "cliffordwolf:ip:pcpi:1.0 pcpi pcpi_ready" *)
    output wire         pcpi_ready,

    (* X_INTERFACE_INFO = "xilinx.com:signal:interrupt:1.0 irq INTERRUPT", X_INTERFACE_PARAMETER = "SENSITIVITY LEVEL_HIGH" *)
    output wire         irq,
    // L1: mat_notify (edge; the ARM acknowledges at its interrupt controller)
    (* X_INTERFACE_INFO = "xilinx.com:signal:interrupt:1.0 notify_irq INTERRUPT", X_INTERFACE_PARAMETER = "SENSITIVITY EDGE_RISING" *)
    output wire         notify_irq
);
    `include "sa_defs.vh"
    localparam integer SAW = $clog2(SPAD_WORDS);
    localparam integer CAW = $clog2(ACC_WORDS);
    wire resetn = aresetn;

    // DMA port i as the engines see it (aclk); the m<i>_axi pins are these
    // directly or, HP_ASYNC, through sa_axi_cdc on hp_aclk (end of the module)
    wire [31:0] c0_araddr, c0_awaddr;  wire [7:0] c0_arlen, c0_awlen;
    wire c0_arvalid, c0_arready, c0_rlast, c0_rvalid, c0_rready, c0_awvalid, c0_awready;
    wire c0_wlast, c0_wvalid, c0_wready, c0_bvalid, c0_bready;  wire [1:0] c0_rresp, c0_bresp;
    wire [DMA_W-1:0] c0_rdata, c0_wdata;  wire [DMA_W/8-1:0] c0_wstrb;
    wire [31:0] c1_araddr, c1_awaddr;  wire [7:0] c1_arlen, c1_awlen;
    wire c1_arvalid, c1_arready, c1_rlast, c1_rvalid, c1_rready, c1_awvalid, c1_awready;
    wire c1_wlast, c1_wvalid, c1_wready, c1_bvalid, c1_bready;  wire [1:0] c1_rresp, c1_bresp;
    wire [DMA_W-1:0] c1_rdata, c1_wdata;  wire [DMA_W/8-1:0] c1_wstrb;
    wire [31:0] c2_araddr, c2_awaddr;  wire [7:0] c2_arlen, c2_awlen;
    wire c2_arvalid, c2_arready, c2_rlast, c2_rvalid, c2_rready, c2_awvalid, c2_awready;
    wire c2_wlast, c2_wvalid, c2_wready, c2_bvalid, c2_bready;  wire [1:0] c2_rresp, c2_bresp;
    wire [DMA_W-1:0] c2_rdata, c2_wdata;  wire [DMA_W/8-1:0] c2_wstrb;
    wire [31:0] c3_araddr, c3_awaddr;  wire [7:0] c3_arlen, c3_awlen;
    wire c3_arvalid, c3_arready, c3_rlast, c3_rvalid, c3_rready, c3_awvalid, c3_awready;
    wire c3_wlast, c3_wvalid, c3_wready, c3_bvalid, c3_bready;  wire [1:0] c3_rresp, c3_bresp;
    wire [DMA_W-1:0] c3_rdata, c3_wdata;  wire [DMA_W/8-1:0] c3_wstrb;
    // GEMV = 2: each port's second R beat (sa_axi_cdc R2)
    wire [DMA_W-1:0] c0_rdata1;  wire [1:0] c0_rresp1;  wire c0_rlast1, c0_rvalid1, c0_rtake2;
    wire [DMA_W-1:0] c1_rdata1;  wire [1:0] c1_rresp1;  wire c1_rlast1, c1_rvalid1, c1_rtake2;
    wire [DMA_W-1:0] c2_rdata1;  wire [1:0] c2_rresp1;  wire c2_rlast1, c2_rvalid1, c2_rtake2;
    wire [DMA_W-1:0] c3_rdata1;  wire [1:0] c3_rresp1;  wire c3_rlast1, c3_rvalid1, c3_rtake2;
    localparam integer G2 = GEMV == 2;

    // --------------------------------------------------- command sources
    wire                 p_valid, p_ready, l_valid, f_valid, f_ready;
    wire [PKT_W-1:0]     p_pkt, l_pkt, f_pkt;
    wire                 in_valid, in_ready;
    wire [PKT_W-1:0]     in_pkt;
    // priority: legacy sequencer > descriptor fetch unit > PCPI (the PCPI
    // decoder also holds its queued commands back while a list runs)
    assign in_valid = l_valid || f_valid || p_valid;
    assign in_pkt   = l_valid ? l_pkt : f_valid ? f_pkt : p_pkt;
    assign f_ready  = in_ready && !l_valid;
    assign p_ready  = in_ready && !l_valid && !f_valid;

    // descriptor fetch unit
    wire         fetch_busy, fetch_submit, fetch_err;
    wire [3:0]   fetch_err_code;
    wire [31:0]  fetch_addr, fetch_count;
    wire         fetch_reg_we, notify;
    wire [4:0]   fetch_reg_idx;
    wire [31:0]  fetch_reg_val;
    wire [31:0]  desc_addr, desc_done, desc_status, desc_err_idx, desc_exec;
    wire [31:0]  f_araddr;
    wire         f_arvalid, f_arready, f_rvalid, f_rready;
    wire [3:0]   fetch_ev;

    wire        sched_idle, fence_ok, clear_error;
    // performance counter events (numbering: PC_* in sa_defs.vh)
    wire [10:0] sched_ev;
    wire [1:0]  pcpi_ev;
    wire [3:0]  ex_ev, ve_ev;
    wire [2:0]  ld_ev, st_ev;
    wire [4:0]  ld_lanes;                      // (up to 16: GEMV = 2)
    wire [3:0]  st_lanes;            // 8-byte lanes moved per cycle (128-bit beats, ports)
    wire        perf_pctl_we, perf_cctl_we, perf_en;
    wire [1:0]  perf_pctl, perf_cctl;
    wire [4:0]  perf_prsel, perf_crsel;
    wire [31:0] perf_prdata, perf_crdata;
    wire [3:0]  fence_mask;
    wire [31:0] ext_status_s;                              // from the scheduler
    // + [24] a descriptor list is running
    wire [31:0] ext_status = ext_status_s | {7'd0, fetch_busy, 24'd0};

    wire        ld_v, ld_r, st_v, st_r, ex_v, ex_r, ve_v, ve_r;
    wire [PKT_W-1:0] ld_pkt, st_pkt, ex_pkt, ve_pkt;
    wire        ld_done, ld_err, st_done, st_err, ex_done, ve_done;

    sa_sched #(.D(D), .SPAD_WORDS(SPAD_WORDS), .ACC_WORDS(ACC_WORDS), .GEMV(GEMV), .GEMV_MR(GEMV_MR), .ARGMAX(ARGMAX)) sched (
        .clk(aclk), .resetn(resetn),
        .in_valid(in_valid), .in_ready(in_ready), .in_pkt(in_pkt),
        .ld_valid(ld_v), .ld_ready(ld_r), .ld_pkt(ld_pkt),
        .st_valid(st_v), .st_ready(st_r), .st_pkt(st_pkt),
        .ex_valid(ex_v), .ex_ready(ex_r), .ex_pkt(ex_pkt),
        .ve_valid(ve_v), .ve_ready(ve_r), .ve_pkt(ve_pkt),
        .ld_done(ld_done), .ld_err(ld_err), .st_done(st_done), .st_err(st_err), .ex_done(ex_done),
        .ve_done(ve_done),
        .clear_error(clear_error), .fetch_err(fetch_err), .fetch_err_code(fetch_err_code),
        .fence_mask(fence_mask), .fence_ok(fence_ok),
        .idle(sched_idle), .ext_status(ext_status_s), .perf_ev(sched_ev));

    // ------------------------------------------------------------ PCPI
    wire        leg_trigger, leg_accept, leg_busy, leg_reset, leg_reset_done;
    wire [31:0] leg_desc, leg_dst, leg_status, leg_cycles;

    sa_pcpi #(.D(D), .NCNT(PERF != 0 ? PERF_NCNT : 0), .GEMV(GEMV)) pcpi (
        .clk(aclk), .resetn(resetn),
        .pcpi_valid(pcpi_valid), .pcpi_insn(pcpi_insn), .pcpi_rs1(pcpi_rs1), .pcpi_rs2(pcpi_rs2),
        .pcpi_wr(pcpi_wr), .pcpi_rd(pcpi_rd), .pcpi_wait(pcpi_wait), .pcpi_ready(pcpi_ready),
        .q_valid(p_valid), .q_ready(p_ready), .q_pkt(p_pkt),
        .sched_err(ext_status[1]), .fence_mask(fence_mask), .fence_ok(fence_ok), .ext_status(ext_status),
        .leg_trigger(leg_trigger), .leg_desc(leg_desc), .leg_dst(leg_dst), .leg_accept(leg_accept),
        .leg_busy(leg_busy), .leg_status(leg_status), .leg_cycles(leg_cycles),
        .leg_reset(leg_reset), .leg_reset_done(leg_reset_done),
        .perf_ctl_we(perf_pctl_we), .perf_ctl(perf_pctl), .perf_rsel(perf_prsel),
        .perf_rdata(perf_prdata), .perf_ev(pcpi_ev),
        .fetch_busy(fetch_busy), .submit(fetch_submit), .submit_addr(fetch_addr),
        .submit_count(fetch_count), .reg_we(fetch_reg_we), .reg_idx(fetch_reg_idx),
        .reg_val(fetch_reg_val), .notify(notify));

    // ------------------------------------------------ descriptor fetch unit
    sa_cmdfetch #(.D(D), .DMA_W(DMA_W)) fetch (
        .clk(aclk), .resetn(resetn),
        .submit(fetch_submit), .submit_addr(fetch_addr), .submit_count(fetch_count),
        .busy(fetch_busy), .reg_we(fetch_reg_we), .reg_idx(fetch_reg_idx), .reg_val(fetch_reg_val),
        .out_valid(f_valid), .out_ready(f_ready), .out_pkt(f_pkt),
        .sched_err(ext_status_s[1]), .clear_error(clear_error),
        .q_empty(ext_status_s[20:16] == 5'd0), .eng_busy(ext_status_s[7:4]),
        .err_set(fetch_err), .err_code(fetch_err_code),
        .st_addr(desc_addr), .st_done(desc_done), .st_status(desc_status),
        .st_err_idx(desc_err_idx), .st_exec(desc_exec),
        .ar_addr(f_araddr), .ar_valid(f_arvalid), .ar_ready(f_arready),
        .r_data(c0_rdata), .r_resp(c0_rresp), .r_last(c0_rlast),
        .r_valid(f_rvalid), .r_ready(f_rready),
        .perf_ev(fetch_ev));

    // ---------------------------------------------------------- legacy
    wire        lw_en;
    wire [3:0]  lw_mem;
    wire [15:0] lw_word;
    wire [7:0]  lw_lane;
    wire        lw_two;
    wire [DMA_W-1:0] lw_data;

    sa_legacy #(.D(D), .NPORTS(NPORTS), .MAW(MAW), .ARGMAX(ARGMAX), .VL(D), .SPAD_WORDS(SPAD_WORDS), .ACC_WORDS(ACC_WORDS),
                .PERF(PERF), .GEMV(GEMV), .GEMV_MR(GEMV_MR)) legacy (
        .clk(aclk), .resetn(resetn),
        .s_axi_awaddr(s_axi_awaddr), .s_axi_awvalid(s_axi_awvalid), .s_axi_awready(s_axi_awready),
        .s_axi_wdata(s_axi_wdata), .s_axi_wvalid(s_axi_wvalid), .s_axi_wready(s_axi_wready),
        .s_axi_bresp(s_axi_bresp), .s_axi_bvalid(s_axi_bvalid), .s_axi_bready(s_axi_bready),
        .s_axi_araddr(s_axi_araddr), .s_axi_arvalid(s_axi_arvalid), .s_axi_arready(s_axi_arready),
        .s_axi_rdata(s_axi_rdata), .s_axi_rresp(s_axi_rresp), .s_axi_rvalid(s_axi_rvalid),
        .s_axi_rready(s_axi_rready),
        .q_valid(l_valid), .q_ready(in_ready), .q_pkt(l_pkt),
        .sched_idle(sched_idle), .ext_status(ext_status), .clear_error(clear_error),
        .desc_we(lw_en && lw_mem == MEM_DESC), .desc_word(lw_word), .desc_data(lw_data[63:0]),
        .leg_trigger(leg_trigger), .leg_desc(leg_desc), .leg_dst(leg_dst), .leg_accept(leg_accept),
        .leg_busy(leg_busy), .leg_status(leg_status), .leg_cycles(leg_cycles),
        .leg_reset(leg_reset), .leg_reset_done(leg_reset_done), .irq(irq),
        .perf_ctl_we(perf_cctl_we), .perf_ctl(perf_cctl), .perf_en(perf_en),
        .perf_rsel(perf_crsel), .perf_rdata(perf_crdata),
        .fst_addr(desc_addr), .fst_done(desc_done), .fst_status(desc_status),
        .fst_err_idx(desc_err_idx), .fst_exec(desc_exec), .notify(notify), .notify_irq(notify_irq));

    // ------------------------------------------------ performance counters
    sa_perf #(.NCNT(PERF_NCNT), .PERF(PERF)) perf (
        .clk(aclk), .resetn(resetn),
        .ev({fetch_ev,                           // 28..31 FETCH_DESC / WAIT / EMPTY / ARSTALL
             ve_ev, st_ev, ld_ev, ex_ev,         // 24..27, 21..23, 18..20, 14..17
             sched_ev[10:8],                     // 13 ALL_IDLE, 12 STARVE, 11 DISP_FULL
             sched_ev[7:4],                      // 7..10 HAZ_LD/ST/EX/VE
             pcpi_ev,                            // 6 PCPI_FENCE, 5 PCPI_QFULL
             sched_ev[3:0],                      // 1..4 CMD_LD/ST/EX/VE
             1'b1}),                             // 0 CYCLES
        // LD_BEATS (19) / ST_BEATS (22) count 8-byte lanes (two per 128-bit beat, all ports)
        .evx({{4*(PERF_NCNT-23){1'b0}}, st_lanes - 4'd1, 8'd0, ld_lanes[3:0] - 4'd1, {4*19{1'b0}}}),
        .ctl_we_a(perf_pctl_we), .ctl_a(perf_pctl), .ctl_we_b(perf_cctl_we), .ctl_b(perf_cctl),
        .en(perf_en),
        .rsel_a(perf_prsel), .rdata_a(perf_prdata), .rsel_b(perf_crsel), .rdata_b(perf_crdata));

    // ---------------------------------------------------------- engines
    wire [NPORTS*32-1:0] araddr, awaddr;
    wire [NPORTS*8-1:0]  arlen, awlen;
    wire [NPORTS-1:0]    arvalid, arready, rlast, rvalid, rready;
    wire [NPORTS-1:0]    awvalid, awready, wlast, wvalid, wready, bvalid, bready;
    wire [NPORTS*DMA_W-1:0] rdata, wdata;
    wire [NPORTS*DMA_W/8-1:0] wstrb;
    wire [NPORTS*2-1:0]  rresp, bresp;
    wire [NPORTS*DMA_W-1:0] rdata1;                  // GEMV = 2: the second beat of each port
    wire [NPORTS*2-1:0]  rresp1;
    wire [NPORTS-1:0]    rlast1, rvalid1, rtake2;

    // LD mode GEMV: the weight beats go to sa_gemv (below)
    wire                 g_xready, g_busy;
    wire [NPORTS-1:0]    g_valid;
    wire [NPORTS*DMA_W-1:0] g_data;
    wire [NPORTS*3-1:0]  g_s;
    wire [NPORTS*12-1:0] g_k;
    wire [NPORTS-1:0]    g_two;
    wire [NPORTS*DMA_W-1:0] g_data1;

    sa_ld #(.D(D), .NPORTS(NPORTS), .DMA_W(DMA_W), .RB(G2 ? 2 : 1), .QD(G2 ? 16 : 8)) ld (
        .clk(aclk), .resetn(resetn), .cmd_valid(ld_v), .cmd_ready(ld_r),
        .cmd_ddr(ld_pkt[33:2]), .cmd_mem(ld_pkt[65:62]), .cmd_word(ld_pkt[49:34]),
        .cmd_rows(ld_pkt[81:66]), .cmd_row_bytes(ld_pkt[97:82]), .cmd_pitch(ld_pkt[129:98]),
        .cmd_mode(ld_pkt[131:130]), .cmd_gxm1(ld_pkt[158]), .done(ld_done), .err(ld_err), .busy(),
        .lw_en(lw_en), .lw_mem(lw_mem), .lw_word(lw_word), .lw_lane(lw_lane), .lw_two(lw_two), .lw_data(lw_data),
        .g_xready(g_xready), .g_busy(g_busy), .g_valid(g_valid), .g_data(g_data), .g_s(g_s), .g_k(g_k),
        .g_two(g_two), .g_data1(g_data1),
        .m_rdata1(rdata1), .m_rresp1(rresp1), .m_rlast1(rlast1), .m_rvalid1(rvalid1), .m_rtake2(rtake2),
        .m_araddr(araddr), .m_arlen(arlen), .m_arvalid(arvalid), .m_arready(arready),
        .m_rdata(rdata), .m_rresp(rresp), .m_rlast(rlast), .m_rvalid(rvalid), .m_rready(rready),
        .perf_ev(ld_ev), .perf_lanes(ld_lanes));

    wire        lr_en;
    wire [3:0]  lr_mem;
    wire [15:0] lr_word;
    wire [8*D-1:0]  lr_a, lr_b;
    wire [32*D-1:0] lr_c;

    sa_st #(.D(D), .NPORTS(NPORTS), .DMA_W(DMA_W)) st (
        .clk(aclk), .resetn(resetn), .cmd_valid(st_v), .cmd_ready(st_r),
        .cmd_ddr(st_pkt[33:2]), .cmd_mem(st_pkt[65:62]), .cmd_word(st_pkt[49:34]),
        .cmd_rows(st_pkt[81:66]), .cmd_row_bytes(st_pkt[97:82]), .cmd_pitch(st_pkt[129:98]),
        .done(st_done), .err(st_err), .busy(),
        .lr_en(lr_en), .lr_mem(lr_mem), .lr_word(lr_word),
        .lr_spad_a(lr_a), .lr_spad_b(lr_b), .lr_acc(lr_c),
        .m_awaddr(awaddr), .m_awlen(awlen), .m_awvalid(awvalid), .m_awready(awready),
        .m_wdata(wdata), .m_wstrb(wstrb), .m_wlast(wlast), .m_wvalid(wvalid), .m_wready(wready),
        .m_bresp(bresp), .m_bvalid(bvalid), .m_bready(bready),
        .perf_ev(st_ev), .perf_lanes(st_lanes));

    wire               sa_en, sb_en, acc_en;
    wire [SAW-1:0]     sa_addr, sb_addr;
    wire [CAW-1:0]     acc_addr;
    wire [8*D-1:0]     sa_dout, sb_dout;
    wire [4*D-1:0]     acc_we;
    wire [32*D-1:0]    acc_din, acc_dout;

    sa_ex #(.D(D), .DSP_COLS(DSP_COLS), .SPAD_AW(SAW), .ACC_AW(CAW)) ex (
        .clk(aclk), .resetn(resetn),
        .cmd_valid(ex_v), .cmd_ready(ex_r), .cmd_a(ex_pkt[17:2]), .cmd_b(ex_pkt[33:18]),
        .cmd_c(ex_pkt[49:34]), .cmd_kt(ex_pkt[61:50]), .cmd_acc(ex_pkt[62]),
        .cmd_rep(ex_pkt[74:63]), .cmd_bstep(ex_pkt[90:75]), .cmd_cstep(ex_pkt[106:91]),
        .cmd_crow(ex_pkt[122:107]),
        .done(ex_done), .busy(),
        .sa_en(sa_en), .sa_addr(sa_addr), .sa_dout(sa_dout),
        .sb_en(sb_en), .sb_addr(sb_addr), .sb_dout(sb_dout),
        .acc_en(acc_en), .acc_we(acc_we), .acc_addr(acc_addr), .acc_din(acc_din), .acc_dout(acc_dout),
        .perf_ev(ex_ev));

    wire               vsa_en, vsb_en, vac_en;
    wire [D-1:0]       vsa_we, vsb_we;
    wire [4*D-1:0]     vac_we;
    wire [SAW-1:0]     vsa_addr, vsb_addr;
    wire [CAW-1:0]     vac_addr;
    wire [8*D-1:0]     vsa_din, vsb_din, vsa_dout, vsb_dout;
    wire [32*D-1:0]    vac_din, vac_dout;

    // VE: the integer engine (sa_ve, M3) and the fp32 / TRANSPOSE engine (sa_vefp, L2)
    // share the VE command queue and memory ports; a command goes to one of
    // them (FP flag or op TRANSPOSE) and only when both are idle, so VE
    // commands still run one at a time in order.
    wire ve_to_fp = ve_pkt[261] || ve_pkt[116:114] == VOP_TRANSPOSE;
    wire vi_ready, vf_ready, vi_busy, vf_busy, vi_done, vf_done;
    wire [3:0] vi_ev, vf_ev;
    assign ve_r    = !vi_busy && !vf_busy && (ve_to_fp ? vf_ready : vi_ready);
    assign ve_done = vi_done | vf_done;
    assign ve_ev   = vi_ev | vf_ev;
    wire               isa_en, isb_en, iac_en, fsa_en, fsb_en, fac_en;
    wire [D-1:0]       isa_we, isb_we, fsa_we, fsb_we;
    wire [4*D-1:0]     iac_we, fac_we;
    wire [SAW-1:0]     isa_addr, isb_addr, fsa_addr, fsb_addr;
    wire [CAW-1:0]     iac_addr, fac_addr;
    wire [8*D-1:0]     isa_din, isb_din, fsa_din, fsb_din;
    wire [32*D-1:0]    iac_din, fac_din;
    assign vsa_en = isa_en | fsa_en;  assign vsa_we = isa_we | fsa_we;
    assign vsa_addr = isa_addr | fsa_addr;  assign vsa_din = isa_din | fsa_din;
    assign vsb_en = isb_en | fsb_en;  assign vsb_we = isb_we | fsb_we;
    assign vsb_addr = isb_addr | fsb_addr;  assign vsb_din = isb_din | fsb_din;
    assign vac_en = iac_en | fac_en;  assign vac_we = iac_we | fac_we;
    assign vac_addr = iac_addr | fac_addr;  assign vac_din = iac_din | fac_din;

    sa_ve #(.D(D), .SPAD_AW(SAW), .ACC_AW(CAW)) ve (
        .clk(aclk), .resetn(resetn),
        .cmd_valid(ve_v && !ve_to_fp && !vf_busy), .cmd_ready(vi_ready),
        .cmd_src1(ve_pkt[33:2]), .cmd_src2(ve_pkt[65:34]), .cmd_dst(ve_pkt[97:66]),
        .cmd_groups(ve_pkt[113:98]), .cmd_op(ve_pkt[121:114]), .cmd_types(ve_pkt[127:122]),
        .cmd_mod(ve_pkt[143:128]), .cmd_scale(ve_pkt[159:144]), .cmd_shift(ve_pkt[164:160]),
        .cmd_zp(ve_pkt[196:165]), .cmd_lo(ve_pkt[228:197]), .cmd_hi(ve_pkt[260:229]),
        .done(vi_done), .busy(vi_busy),
        .sa_en(isa_en), .sa_we(isa_we), .sa_addr(isa_addr), .sa_din(isa_din), .sa_dout(vsa_dout),
        .sb_en(isb_en), .sb_we(isb_we), .sb_addr(isb_addr), .sb_din(isb_din), .sb_dout(vsb_dout),
        .ac_en(iac_en), .ac_we(iac_we), .ac_addr(iac_addr), .ac_din(iac_din), .ac_dout(vac_dout),
        .perf_ev(vi_ev));

    sa_vefp #(.D(D), .NB(VEFP_NB), .SPAD_AW(SAW), .ACC_AW(CAW), .ARGMAX(ARGMAX)) vefp (
        .clk(aclk), .resetn(resetn),
        .cmd_valid(ve_v && ve_to_fp && !vi_busy), .cmd_ready(vf_ready),
        .cmd_src1(ve_pkt[33:2]), .cmd_src2(ve_pkt[65:34]), .cmd_dst(ve_pkt[97:66]),
        .cmd_groups(ve_pkt[113:98]), .cmd_op(ve_pkt[121:114]), .cmd_types(ve_pkt[127:122]),
        .cmd_mod(ve_pkt[143:128]), .cmd_flags(ve_pkt[271:261]), .cmd_imm(ve_pkt[303:272]),
        .cmd_a(ve_pkt[335:304]), .cmd_b(ve_pkt[367:336]), .cmd_rowlen(ve_pkt[383:368]),
        .cmd_vld(ve_pkt[399:384]), .cmd_p1(ve_pkt[415:400]), .cmd_s(ve_pkt[431:416]),
        .done(vf_done), .busy(vf_busy),
        .sa_en(fsa_en), .sa_we(fsa_we), .sa_addr(fsa_addr), .sa_din(fsa_din), .sa_dout(vsa_dout),
        .sb_en(fsb_en), .sb_we(fsb_we), .sb_addr(fsb_addr), .sb_din(fsb_din), .sb_dout(vsb_dout),
        .ac_en(fac_en), .ac_we(fac_we), .ac_addr(fac_addr), .ac_din(fac_din), .ac_dout(vac_dout),
        .perf_ev(vf_ev));

    // -------------------------------------------------------------- GEMV
    // x from SPAD_A side A requester 0 and results to ACC side B requester 0:
    // both are the LD engine's write ports, idle while it runs a GEMV
    wire            gx_en, gc_en, gc_we;
    wire [SAW-1:0]  gx_addr;
    wire [CAW-1:0]  gc_addr;
    wire [32*D-1:0] gc_din;
    wire [8*D-1:0]  spad_a_r0;
    wire [32*D-1:0] acc_r0;
    wire            g_xinval;                    // a write to SPAD_A (x residency)
    generate if (GEMV != 0) begin : gemv_u
        if (D != 16 || DMA_W != 128) begin : bad
            initial $fatal(1, "sa_unit: GEMV needs D = 16 and DMA_W = 128");
        end
        if (G2 && !HP_ASYNC) begin : bad2
            initial $fatal(1, "sa_unit: GEMV = 2 needs HP_ASYNC = 1");
        end
        sa_gemv #(.D(D), .NL(NPORTS), .SAW(SAW), .CAW(CAW), .TWO(G2), .MR(GEMV_MR)) gemv (
            .clk(aclk), .resetn(resetn),
            .start(ld_v && ld_r && ld_pkt[131:130] == MODE_GEMV),
            .cmd_xword(ld_pkt[148:133]), .cmd_c(ld_pkt[49:34]), .cmd_strips(ld_pkt[81:66]),
            .cmd_rb(ld_pkt[97:82]), .cmd_cstep(ld_pkt[156:149]), .cmd_acc(ld_pkt[157]), .cmd_xm1(ld_pkt[158]),
            .cmd_rpitch(ld_pkt[175:160]),
            .busy(g_busy), .xready(g_xready),
            .b_valid(g_valid), .b_data(g_data), .b_s(g_s), .b_k(g_k), .b_two(g_two), .b_data1(g_data1),
            .x_inval(g_xinval),
            .xr_en(gx_en), .xr_addr(gx_addr), .xr_data(spad_a_r0),
            .c_en(gc_en), .c_we(gc_we), .c_addr(gc_addr), .c_din(gc_din), .c_dout(acc_r0));
    end else begin : no_gemv
        assign g_xready = 1; assign g_busy = 0;
        assign gx_en = 0; assign gx_addr = 0;
        assign gc_en = 0; assign gc_we = 0; assign gc_addr = 0; assign gc_din = 0;
    end endgenerate

    // ---------------------------------------------------------- memories
    // SPAD side A: [0] LD write, [1] ST read; side B: [0] EX read, [1] VE.
    // ACC  side A: [0] EX drain / accumulate, [1] VE;  side B: [0] LD write, [1] ST read.
    // LD writes one lane (its data in every 64-bit piece of lw_data) or two (lw_two)
    wire [15:0]    lw_bytes = lw_two ? 16'hFFFF : 16'h00FF;
    wire [D-1:0]   spad_we = {D{1'b0}} | (lw_bytes << (8 * lw_lane));
    wire [4*D-1:0] acc_lwe = {4*D{1'b0}} | (lw_bytes << (8 * lw_lane));
    wire [8*D-1:0]  spad_lwd;
    wire [32*D-1:0] acc_lwd = {(32*D/DMA_W){lw_data}};
    generate if (8*D >= DMA_W) begin : spadw
        assign spad_lwd = {(8*D/DMA_W){lw_data}};
    end else begin : spadn                                  // D = 8, 128-bit DMA: one lane per word
        assign spad_lwd = lw_data[8*D-1:0];
    end endgenerate
    wire ld_a = lw_en && lw_mem == MEM_SPAD_A, ld_b = lw_en && lw_mem == MEM_SPAD_B, ld_c = lw_en && lw_mem == MEM_ACC;
    assign g_xinval = ld_a || (vsa_en && |vsa_we);
    wire st_a = lr_en && lr_mem == MEM_SPAD_A, st_b = lr_en && lr_mem == MEM_SPAD_B, st_c = lr_en && lr_mem == MEM_ACC;
    wire [8*D-1:0]  unused_b;

    sa_bankmem #(.W(8*D), .DEPTH(SPAD_WORDS), .NA(2), .NB(2)) spad_a (
        .clk(aclk),
        .a_en({st_a, ld_a || gx_en}), .a_we({{D{1'b0}}, ld_a ? spad_we : {D{1'b0}}}),
        .a_addr({lr_word[SAW-1:0], gx_en ? gx_addr : lw_word[SAW-1:0]}), .a_din({{8*D{1'b0}}, spad_lwd}),
        .a_dout({lr_a, spad_a_r0}),
        .b_en({vsa_en, sa_en}), .b_we({vsa_we, {D{1'b0}}}), .b_addr({vsa_addr, sa_addr}),
        .b_din({vsa_din, {8*D{1'b0}}}), .b_dout({vsa_dout, sa_dout}));
    sa_bankmem #(.W(8*D), .DEPTH(SPAD_WORDS), .NA(2), .NB(2)) spad_b (
        .clk(aclk),
        .a_en({st_b, ld_b}), .a_we({{D{1'b0}}, spad_we}),
        .a_addr({lr_word[SAW-1:0], lw_word[SAW-1:0]}), .a_din({{8*D{1'b0}}, spad_lwd}),
        .a_dout({lr_b, unused_b}),
        .b_en({vsb_en, sb_en}), .b_we({vsb_we, {D{1'b0}}}), .b_addr({vsb_addr, sb_addr}),
        .b_din({vsb_din, {8*D{1'b0}}}), .b_dout({vsb_dout, sb_dout}));
    sa_bankmem #(.W(32*D), .DEPTH(ACC_WORDS), .NA(2), .NB(2)) accm (
        .clk(aclk),
        .a_en({vac_en, acc_en}), .a_we({vac_we, acc_we}), .a_addr({vac_addr, acc_addr}),
        .a_din({vac_din, acc_din}), .a_dout({vac_dout, acc_dout}),
        .b_en({st_c, ld_c || gc_en}), .b_we({{4*D{1'b0}}, gc_en ? {4*D{gc_we}} : acc_lwe}),
        .b_addr({lr_word[CAW-1:0], gc_en ? gc_addr : lw_word[CAW-1:0]}),
        .b_din({{32*D{1'b0}}, gc_en ? gc_din : acc_lwd}),
        .b_dout({lr_c, acc_r0}));

    // ------------------------------------------------------ AXI masters
    // Port p of the engines -> m<p>_axi; ports >= NPORTS are tied off.
    // Port 0 read channel is shared by the LD engine and the descriptor fetch
    // unit: an AR grant is held until its handshake (the fetch unit wins a
    // new grant), and an owner FIFO in AR order routes the returning R beats
    // (no AXI IDs, so bursts return in order).
    reg        ar_lock, ar_lock_f;
    wire       ar_f = ar_lock ? ar_lock_f : f_arvalid;     // grant to the fetch unit
    // (32 entries: up to QD = 16 LD bursts (GEMV = 2) and 4 of the fetch unit in flight)
    reg  [31:0] own;                                       // owner of each burst in flight (1 = fetch)
    reg  [5:0]  own_wp, own_rp;
    wire        own_f = own[own_rp[4:0]];
    always @(posedge aclk) begin
        if (!resetn) begin
            ar_lock <= 0; own_wp <= 0; own_rp <= 0;
        end else begin
            if (c0_arvalid && !c0_arready) begin ar_lock <= 1; ar_lock_f <= ar_f; end
            else                                         ar_lock <= 0;
            if (c0_arvalid && c0_arready) begin
                own[own_wp[4:0]] <= ar_f;
                own_wp <= own_wp + 1;
            end
            if (c0_rvalid && c0_rready && (c0_rtake2 ? c0_rlast1 : c0_rlast)) own_rp <= own_rp + 1;
        end
    end
    assign f_arready = ar_f && c0_arready;
    assign f_rvalid  = c0_rvalid && own_f;

    generate if (NPORTS > 0) begin : port0
        assign c0_araddr  = ar_f ? f_araddr : araddr[32*0 +: 32];
        assign c0_arlen   = ar_f ? 512 / DMA_W - 1 : arlen[8*0 +: 8];   // a descriptor: 64 bytes
        assign c0_arvalid = ar_f ? f_arvalid : arvalid[0];
        assign arready[0]     = !ar_f && c0_arready;
        assign rdata[DMA_W*0 +: DMA_W] = c0_rdata;
        assign rresp[2*0 +: 2]   = c0_rresp;
        assign rlast[0]       = c0_rlast;
        assign rvalid[0]      = c0_rvalid && !own_f;
        assign c0_rready  = own_f ? f_rready : rready[0];
        assign rdata1[DMA_W*0 +: DMA_W] = c0_rdata1;  assign rresp1[2*0 +: 2] = c0_rresp1;
        assign rlast1[0] = c0_rlast1;  assign rvalid1[0] = c0_rvalid1 && !own_f;
        assign c0_rtake2 = !own_f && rtake2[0];
        assign c0_awaddr  = awaddr[32*0 +: 32];
        assign c0_awlen   = awlen[8*0 +: 8];
        assign c0_awvalid = awvalid[0];
        assign awready[0]     = c0_awready;
        assign c0_wdata   = wdata[DMA_W*0 +: DMA_W];
        assign c0_wstrb   = wstrb[DMA_W/8*0 +: DMA_W/8];
        assign c0_wlast   = wlast[0];
        assign c0_wvalid  = wvalid[0];
        assign wready[0]      = c0_wready;
        assign bresp[2*0 +: 2]   = c0_bresp;
        assign bvalid[0]      = c0_bvalid;
        assign c0_bready  = bready[0];
    end else begin : tie0
        assign c0_araddr = 0; assign c0_arlen = 0; assign c0_arvalid = 0;
        assign c0_rready = 0; assign c0_awaddr = 0; assign c0_awlen = 0;
        assign c0_awvalid = 0; assign c0_wdata = 0; assign c0_wlast = 0; assign c0_wstrb = 0;
        assign c0_wvalid = 0; assign c0_bready = 0; assign c0_rtake2 = 0;
    end endgenerate
    assign m0_axi_arsize  = DMA_W == 128 ? 3'd4 : 3'd3;                  // DMA_W-bit beats
    assign m0_axi_awsize  = DMA_W == 128 ? 3'd4 : 3'd3;
    assign m0_axi_arburst = 2'b01;   assign m0_axi_awburst = 2'b01;     // INCR
    assign m0_axi_arcache = 4'b0011; assign m0_axi_awcache = 4'b0011;
    assign m0_axi_arprot  = 3'b000;  assign m0_axi_awprot  = 3'b000;

    generate if (NPORTS > 1) begin : port1
        assign c1_araddr  = araddr[32*1 +: 32];
        assign c1_arlen   = arlen[8*1 +: 8];
        assign c1_arvalid = arvalid[1];
        assign arready[1]     = c1_arready;
        assign rdata[DMA_W*1 +: DMA_W] = c1_rdata;
        assign rresp[2*1 +: 2]   = c1_rresp;
        assign rlast[1]       = c1_rlast;
        assign rvalid[1]      = c1_rvalid;
        assign c1_rready  = rready[1];
        assign rdata1[DMA_W*1 +: DMA_W] = c1_rdata1;  assign rresp1[2*1 +: 2] = c1_rresp1;
        assign rlast1[1] = c1_rlast1;  assign rvalid1[1] = c1_rvalid1;
        assign c1_rtake2 = rtake2[1];
        assign c1_awaddr  = awaddr[32*1 +: 32];
        assign c1_awlen   = awlen[8*1 +: 8];
        assign c1_awvalid = awvalid[1];
        assign awready[1]     = c1_awready;
        assign c1_wdata   = wdata[DMA_W*1 +: DMA_W];
        assign c1_wstrb   = wstrb[DMA_W/8*1 +: DMA_W/8];
        assign c1_wlast   = wlast[1];
        assign c1_wvalid  = wvalid[1];
        assign wready[1]      = c1_wready;
        assign bresp[2*1 +: 2]   = c1_bresp;
        assign bvalid[1]      = c1_bvalid;
        assign c1_bready  = bready[1];
    end else begin : tie1
        assign c1_araddr = 0; assign c1_arlen = 0; assign c1_arvalid = 0;
        assign c1_rready = 0; assign c1_awaddr = 0; assign c1_awlen = 0;
        assign c1_awvalid = 0; assign c1_wdata = 0; assign c1_wlast = 0; assign c1_wstrb = 0;
        assign c1_wvalid = 0; assign c1_bready = 0; assign c1_rtake2 = 0;
    end endgenerate
    assign m1_axi_arsize  = DMA_W == 128 ? 3'd4 : 3'd3;                  // DMA_W-bit beats
    assign m1_axi_awsize  = DMA_W == 128 ? 3'd4 : 3'd3;
    assign m1_axi_arburst = 2'b01;   assign m1_axi_awburst = 2'b01;     // INCR
    assign m1_axi_arcache = 4'b0011; assign m1_axi_awcache = 4'b0011;
    assign m1_axi_arprot  = 3'b000;  assign m1_axi_awprot  = 3'b000;

    generate if (NPORTS > 2) begin : port2
        assign c2_araddr  = araddr[32*2 +: 32];
        assign c2_arlen   = arlen[8*2 +: 8];
        assign c2_arvalid = arvalid[2];
        assign arready[2]     = c2_arready;
        assign rdata[DMA_W*2 +: DMA_W] = c2_rdata;
        assign rresp[2*2 +: 2]   = c2_rresp;
        assign rlast[2]       = c2_rlast;
        assign rvalid[2]      = c2_rvalid;
        assign c2_rready  = rready[2];
        assign rdata1[DMA_W*2 +: DMA_W] = c2_rdata1;  assign rresp1[2*2 +: 2] = c2_rresp1;
        assign rlast1[2] = c2_rlast1;  assign rvalid1[2] = c2_rvalid1;
        assign c2_rtake2 = rtake2[2];
        assign c2_awaddr  = awaddr[32*2 +: 32];
        assign c2_awlen   = awlen[8*2 +: 8];
        assign c2_awvalid = awvalid[2];
        assign awready[2]     = c2_awready;
        assign c2_wdata   = wdata[DMA_W*2 +: DMA_W];
        assign c2_wstrb   = wstrb[DMA_W/8*2 +: DMA_W/8];
        assign c2_wlast   = wlast[2];
        assign c2_wvalid  = wvalid[2];
        assign wready[2]      = c2_wready;
        assign bresp[2*2 +: 2]   = c2_bresp;
        assign bvalid[2]      = c2_bvalid;
        assign c2_bready  = bready[2];
    end else begin : tie2
        assign c2_araddr = 0; assign c2_arlen = 0; assign c2_arvalid = 0;
        assign c2_rready = 0; assign c2_awaddr = 0; assign c2_awlen = 0;
        assign c2_awvalid = 0; assign c2_wdata = 0; assign c2_wlast = 0; assign c2_wstrb = 0;
        assign c2_wvalid = 0; assign c2_bready = 0; assign c2_rtake2 = 0;
    end endgenerate
    assign m2_axi_arsize  = DMA_W == 128 ? 3'd4 : 3'd3;                  // DMA_W-bit beats
    assign m2_axi_awsize  = DMA_W == 128 ? 3'd4 : 3'd3;
    assign m2_axi_arburst = 2'b01;   assign m2_axi_awburst = 2'b01;     // INCR
    assign m2_axi_arcache = 4'b0011; assign m2_axi_awcache = 4'b0011;
    assign m2_axi_arprot  = 3'b000;  assign m2_axi_awprot  = 3'b000;

    generate if (NPORTS > 3) begin : port3
        assign c3_araddr  = araddr[32*3 +: 32];
        assign c3_arlen   = arlen[8*3 +: 8];
        assign c3_arvalid = arvalid[3];
        assign arready[3]     = c3_arready;
        assign rdata[DMA_W*3 +: DMA_W] = c3_rdata;
        assign rresp[2*3 +: 2]   = c3_rresp;
        assign rlast[3]       = c3_rlast;
        assign rvalid[3]      = c3_rvalid;
        assign c3_rready  = rready[3];
        assign rdata1[DMA_W*3 +: DMA_W] = c3_rdata1;  assign rresp1[2*3 +: 2] = c3_rresp1;
        assign rlast1[3] = c3_rlast1;  assign rvalid1[3] = c3_rvalid1;
        assign c3_rtake2 = rtake2[3];
        assign c3_awaddr  = awaddr[32*3 +: 32];
        assign c3_awlen   = awlen[8*3 +: 8];
        assign c3_awvalid = awvalid[3];
        assign awready[3]     = c3_awready;
        assign c3_wdata   = wdata[DMA_W*3 +: DMA_W];
        assign c3_wstrb   = wstrb[DMA_W/8*3 +: DMA_W/8];
        assign c3_wlast   = wlast[3];
        assign c3_wvalid  = wvalid[3];
        assign wready[3]      = c3_wready;
        assign bresp[2*3 +: 2]   = c3_bresp;
        assign bvalid[3]      = c3_bvalid;
        assign c3_bready  = bready[3];
    end else begin : tie3
        assign c3_araddr = 0; assign c3_arlen = 0; assign c3_arvalid = 0;
        assign c3_rready = 0; assign c3_awaddr = 0; assign c3_awlen = 0;
        assign c3_awvalid = 0; assign c3_wdata = 0; assign c3_wlast = 0; assign c3_wstrb = 0;
        assign c3_wvalid = 0; assign c3_bready = 0; assign c3_rtake2 = 0;
    end endgenerate
    assign m3_axi_arsize  = DMA_W == 128 ? 3'd4 : 3'd3;                  // DMA_W-bit beats
    assign m3_axi_awsize  = DMA_W == 128 ? 3'd4 : 3'd3;
    assign m3_axi_arburst = 2'b01;   assign m3_axi_awburst = 2'b01;     // INCR
    assign m3_axi_arcache = 4'b0011; assign m3_axi_awcache = 4'b0011;
    assign m3_axi_arprot  = 3'b000;  assign m3_axi_awprot  = 3'b000;

    // ------------------------------------------------- DMA ports to the pins
    // hp_aclk's reset: one synchronizer for all the ports' bridges
    wire hp_resetn;
    generate if (HP_ASYNC) begin : hp_rst
        sa_rst_sync sync (.clk(hp_aclk), .rst_n(resetn), .q_n(hp_resetn));
    end else begin : no_hp_rst
        assign hp_resetn = resetn;
    end endgenerate
    // the ports' 32-bit device addresses (after the crossing), mapped at the pins:
    // MAW = 40 (M2a): bit 31 set -> 0x8_0000_0000 + [30:0] (the high DDR), else the
    // address itself (the low DDR). Wiring only; a burst never crosses 4 KiB, so
    // never bit 31.
    wire [31:0] x0_araddr, x0_awaddr, x1_araddr, x1_awaddr, x2_araddr, x2_awaddr, x3_araddr, x3_awaddr;
    function [MAW-1:0] seg(input [31:0] a);
        reg [39:0] pa;
        begin
            pa = MAW > 32 && a[31] ? {4'b0, 1'b1, 4'b0, a[30:0]} : {8'b0, a};
            seg = pa[MAW-1:0];
        end
    endfunction
    assign m0_axi_araddr = seg(x0_araddr);  assign m0_axi_awaddr = seg(x0_awaddr);
    assign m1_axi_araddr = seg(x1_araddr);  assign m1_axi_awaddr = seg(x1_awaddr);
    assign m2_axi_araddr = seg(x2_araddr);  assign m2_axi_awaddr = seg(x2_awaddr);
    assign m3_axi_araddr = seg(x3_araddr);  assign m3_axi_awaddr = seg(x3_awaddr);
    // HP_ASYNC = 0: the pins are the engines' signals (hp_aclk unused, the
    // block design ties it to aclk); 1: each used port crosses to hp_aclk
    // through sa_axi_cdc (future_work.md §1.5 stage 3)
    generate if (HP_ASYNC && NPORTS > 0) begin : cdc0
        sa_axi_cdc #(.DW(DMA_W), .R2(G2)) x (.s_clk(aclk), .s_resetn(resetn), .m_clk(hp_aclk), .m_resetn(hp_resetn),
            .s_rdata1(c0_rdata1), .s_rresp1(c0_rresp1), .s_rlast1(c0_rlast1), .s_rvalid1(c0_rvalid1), .s_rtake2(c0_rtake2),
            .s_araddr(c0_araddr), .s_arlen(c0_arlen), .s_arvalid(c0_arvalid), .s_rready(c0_rready),
            .s_awaddr(c0_awaddr), .s_awlen(c0_awlen), .s_awvalid(c0_awvalid), .s_wdata(c0_wdata),
            .s_wstrb(c0_wstrb), .s_wlast(c0_wlast), .s_wvalid(c0_wvalid), .s_bready(c0_bready),
            .s_arready(c0_arready), .s_rdata(c0_rdata), .s_rresp(c0_rresp), .s_rlast(c0_rlast),
            .s_rvalid(c0_rvalid), .s_awready(c0_awready), .s_wready(c0_wready), .s_bresp(c0_bresp),
            .s_bvalid(c0_bvalid), .m_araddr(x0_araddr), .m_arlen(m0_axi_arlen),
            .m_arvalid(m0_axi_arvalid), .m_rready(m0_axi_rready), .m_awaddr(x0_awaddr),
            .m_awlen(m0_axi_awlen), .m_awvalid(m0_axi_awvalid), .m_wdata(m0_axi_wdata),
            .m_wstrb(m0_axi_wstrb), .m_wlast(m0_axi_wlast), .m_wvalid(m0_axi_wvalid),
            .m_bready(m0_axi_bready), .m_arready(m0_axi_arready), .m_rdata(m0_axi_rdata),
            .m_rresp(m0_axi_rresp), .m_rlast(m0_axi_rlast), .m_rvalid(m0_axi_rvalid),
            .m_awready(m0_axi_awready), .m_wready(m0_axi_wready), .m_bresp(m0_axi_bresp),
            .m_bvalid(m0_axi_bvalid));
    end else begin : pin0
        assign c0_rdata1 = 0; assign c0_rresp1 = 0; assign c0_rlast1 = 0; assign c0_rvalid1 = 0;
        assign x0_araddr = c0_araddr;
        assign m0_axi_arlen = c0_arlen;
        assign m0_axi_arvalid = c0_arvalid;
        assign m0_axi_rready = c0_rready;
        assign x0_awaddr = c0_awaddr;
        assign m0_axi_awlen = c0_awlen;
        assign m0_axi_awvalid = c0_awvalid;
        assign m0_axi_wdata = c0_wdata;
        assign m0_axi_wstrb = c0_wstrb;
        assign m0_axi_wlast = c0_wlast;
        assign m0_axi_wvalid = c0_wvalid;
        assign m0_axi_bready = c0_bready;
        assign c0_arready = m0_axi_arready;
        assign c0_rdata = m0_axi_rdata;
        assign c0_rresp = m0_axi_rresp;
        assign c0_rlast = m0_axi_rlast;
        assign c0_rvalid = m0_axi_rvalid;
        assign c0_awready = m0_axi_awready;
        assign c0_wready = m0_axi_wready;
        assign c0_bresp = m0_axi_bresp;
        assign c0_bvalid = m0_axi_bvalid;
    end endgenerate
    generate if (HP_ASYNC && NPORTS > 1) begin : cdc1
        sa_axi_cdc #(.DW(DMA_W), .R2(G2)) x (.s_clk(aclk), .s_resetn(resetn), .m_clk(hp_aclk), .m_resetn(hp_resetn),
            .s_rdata1(c1_rdata1), .s_rresp1(c1_rresp1), .s_rlast1(c1_rlast1), .s_rvalid1(c1_rvalid1), .s_rtake2(c1_rtake2),
            .s_araddr(c1_araddr), .s_arlen(c1_arlen), .s_arvalid(c1_arvalid), .s_rready(c1_rready),
            .s_awaddr(c1_awaddr), .s_awlen(c1_awlen), .s_awvalid(c1_awvalid), .s_wdata(c1_wdata),
            .s_wstrb(c1_wstrb), .s_wlast(c1_wlast), .s_wvalid(c1_wvalid), .s_bready(c1_bready),
            .s_arready(c1_arready), .s_rdata(c1_rdata), .s_rresp(c1_rresp), .s_rlast(c1_rlast),
            .s_rvalid(c1_rvalid), .s_awready(c1_awready), .s_wready(c1_wready), .s_bresp(c1_bresp),
            .s_bvalid(c1_bvalid), .m_araddr(x1_araddr), .m_arlen(m1_axi_arlen),
            .m_arvalid(m1_axi_arvalid), .m_rready(m1_axi_rready), .m_awaddr(x1_awaddr),
            .m_awlen(m1_axi_awlen), .m_awvalid(m1_axi_awvalid), .m_wdata(m1_axi_wdata),
            .m_wstrb(m1_axi_wstrb), .m_wlast(m1_axi_wlast), .m_wvalid(m1_axi_wvalid),
            .m_bready(m1_axi_bready), .m_arready(m1_axi_arready), .m_rdata(m1_axi_rdata),
            .m_rresp(m1_axi_rresp), .m_rlast(m1_axi_rlast), .m_rvalid(m1_axi_rvalid),
            .m_awready(m1_axi_awready), .m_wready(m1_axi_wready), .m_bresp(m1_axi_bresp),
            .m_bvalid(m1_axi_bvalid));
    end else begin : pin1
        assign c1_rdata1 = 0; assign c1_rresp1 = 0; assign c1_rlast1 = 0; assign c1_rvalid1 = 0;
        assign x1_araddr = c1_araddr;
        assign m1_axi_arlen = c1_arlen;
        assign m1_axi_arvalid = c1_arvalid;
        assign m1_axi_rready = c1_rready;
        assign x1_awaddr = c1_awaddr;
        assign m1_axi_awlen = c1_awlen;
        assign m1_axi_awvalid = c1_awvalid;
        assign m1_axi_wdata = c1_wdata;
        assign m1_axi_wstrb = c1_wstrb;
        assign m1_axi_wlast = c1_wlast;
        assign m1_axi_wvalid = c1_wvalid;
        assign m1_axi_bready = c1_bready;
        assign c1_arready = m1_axi_arready;
        assign c1_rdata = m1_axi_rdata;
        assign c1_rresp = m1_axi_rresp;
        assign c1_rlast = m1_axi_rlast;
        assign c1_rvalid = m1_axi_rvalid;
        assign c1_awready = m1_axi_awready;
        assign c1_wready = m1_axi_wready;
        assign c1_bresp = m1_axi_bresp;
        assign c1_bvalid = m1_axi_bvalid;
    end endgenerate
    generate if (HP_ASYNC && NPORTS > 2) begin : cdc2
        sa_axi_cdc #(.DW(DMA_W), .R2(G2)) x (.s_clk(aclk), .s_resetn(resetn), .m_clk(hp_aclk), .m_resetn(hp_resetn),
            .s_rdata1(c2_rdata1), .s_rresp1(c2_rresp1), .s_rlast1(c2_rlast1), .s_rvalid1(c2_rvalid1), .s_rtake2(c2_rtake2),
            .s_araddr(c2_araddr), .s_arlen(c2_arlen), .s_arvalid(c2_arvalid), .s_rready(c2_rready),
            .s_awaddr(c2_awaddr), .s_awlen(c2_awlen), .s_awvalid(c2_awvalid), .s_wdata(c2_wdata),
            .s_wstrb(c2_wstrb), .s_wlast(c2_wlast), .s_wvalid(c2_wvalid), .s_bready(c2_bready),
            .s_arready(c2_arready), .s_rdata(c2_rdata), .s_rresp(c2_rresp), .s_rlast(c2_rlast),
            .s_rvalid(c2_rvalid), .s_awready(c2_awready), .s_wready(c2_wready), .s_bresp(c2_bresp),
            .s_bvalid(c2_bvalid), .m_araddr(x2_araddr), .m_arlen(m2_axi_arlen),
            .m_arvalid(m2_axi_arvalid), .m_rready(m2_axi_rready), .m_awaddr(x2_awaddr),
            .m_awlen(m2_axi_awlen), .m_awvalid(m2_axi_awvalid), .m_wdata(m2_axi_wdata),
            .m_wstrb(m2_axi_wstrb), .m_wlast(m2_axi_wlast), .m_wvalid(m2_axi_wvalid),
            .m_bready(m2_axi_bready), .m_arready(m2_axi_arready), .m_rdata(m2_axi_rdata),
            .m_rresp(m2_axi_rresp), .m_rlast(m2_axi_rlast), .m_rvalid(m2_axi_rvalid),
            .m_awready(m2_axi_awready), .m_wready(m2_axi_wready), .m_bresp(m2_axi_bresp),
            .m_bvalid(m2_axi_bvalid));
    end else begin : pin2
        assign c2_rdata1 = 0; assign c2_rresp1 = 0; assign c2_rlast1 = 0; assign c2_rvalid1 = 0;
        assign x2_araddr = c2_araddr;
        assign m2_axi_arlen = c2_arlen;
        assign m2_axi_arvalid = c2_arvalid;
        assign m2_axi_rready = c2_rready;
        assign x2_awaddr = c2_awaddr;
        assign m2_axi_awlen = c2_awlen;
        assign m2_axi_awvalid = c2_awvalid;
        assign m2_axi_wdata = c2_wdata;
        assign m2_axi_wstrb = c2_wstrb;
        assign m2_axi_wlast = c2_wlast;
        assign m2_axi_wvalid = c2_wvalid;
        assign m2_axi_bready = c2_bready;
        assign c2_arready = m2_axi_arready;
        assign c2_rdata = m2_axi_rdata;
        assign c2_rresp = m2_axi_rresp;
        assign c2_rlast = m2_axi_rlast;
        assign c2_rvalid = m2_axi_rvalid;
        assign c2_awready = m2_axi_awready;
        assign c2_wready = m2_axi_wready;
        assign c2_bresp = m2_axi_bresp;
        assign c2_bvalid = m2_axi_bvalid;
    end endgenerate
    generate if (HP_ASYNC && NPORTS > 3) begin : cdc3
        sa_axi_cdc #(.DW(DMA_W), .R2(G2)) x (.s_clk(aclk), .s_resetn(resetn), .m_clk(hp_aclk), .m_resetn(hp_resetn),
            .s_rdata1(c3_rdata1), .s_rresp1(c3_rresp1), .s_rlast1(c3_rlast1), .s_rvalid1(c3_rvalid1), .s_rtake2(c3_rtake2),
            .s_araddr(c3_araddr), .s_arlen(c3_arlen), .s_arvalid(c3_arvalid), .s_rready(c3_rready),
            .s_awaddr(c3_awaddr), .s_awlen(c3_awlen), .s_awvalid(c3_awvalid), .s_wdata(c3_wdata),
            .s_wstrb(c3_wstrb), .s_wlast(c3_wlast), .s_wvalid(c3_wvalid), .s_bready(c3_bready),
            .s_arready(c3_arready), .s_rdata(c3_rdata), .s_rresp(c3_rresp), .s_rlast(c3_rlast),
            .s_rvalid(c3_rvalid), .s_awready(c3_awready), .s_wready(c3_wready), .s_bresp(c3_bresp),
            .s_bvalid(c3_bvalid), .m_araddr(x3_araddr), .m_arlen(m3_axi_arlen),
            .m_arvalid(m3_axi_arvalid), .m_rready(m3_axi_rready), .m_awaddr(x3_awaddr),
            .m_awlen(m3_axi_awlen), .m_awvalid(m3_axi_awvalid), .m_wdata(m3_axi_wdata),
            .m_wstrb(m3_axi_wstrb), .m_wlast(m3_axi_wlast), .m_wvalid(m3_axi_wvalid),
            .m_bready(m3_axi_bready), .m_arready(m3_axi_arready), .m_rdata(m3_axi_rdata),
            .m_rresp(m3_axi_rresp), .m_rlast(m3_axi_rlast), .m_rvalid(m3_axi_rvalid),
            .m_awready(m3_axi_awready), .m_wready(m3_axi_wready), .m_bresp(m3_axi_bresp),
            .m_bvalid(m3_axi_bvalid));
    end else begin : pin3
        assign c3_rdata1 = 0; assign c3_rresp1 = 0; assign c3_rlast1 = 0; assign c3_rvalid1 = 0;
        assign x3_araddr = c3_araddr;
        assign m3_axi_arlen = c3_arlen;
        assign m3_axi_arvalid = c3_arvalid;
        assign m3_axi_rready = c3_rready;
        assign x3_awaddr = c3_awaddr;
        assign m3_axi_awlen = c3_awlen;
        assign m3_axi_awvalid = c3_awvalid;
        assign m3_axi_wdata = c3_wdata;
        assign m3_axi_wstrb = c3_wstrb;
        assign m3_axi_wlast = c3_wlast;
        assign m3_axi_wvalid = c3_wvalid;
        assign m3_axi_bready = c3_bready;
        assign c3_arready = m3_axi_arready;
        assign c3_rdata = m3_axi_rdata;
        assign c3_rresp = m3_axi_rresp;
        assign c3_rlast = m3_axi_rlast;
        assign c3_rvalid = m3_axi_rvalid;
        assign c3_awready = m3_axi_awready;
        assign c3_wready = m3_axi_wready;
        assign c3_bresp = m3_axi_bresp;
        assign c3_bvalid = m3_axi_bvalid;
    end endgenerate
endmodule
