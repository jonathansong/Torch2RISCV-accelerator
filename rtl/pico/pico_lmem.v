// The control core's local memory (docs/local_memory_t1.md; the ITCM plan's
// step T1): BYTES of UltraRAM, true dual port on one clock.
//   port A  the core, through pico_native's router (byte write enables,
//           read latency LAT_A)
//   port B  the ARM, through an axi_bram_ctrl (byte addresses, byte write
//           enables, read latency 1)
// Both ports must run on the same clock (UltraRAM has one clock; in the
// overlay riscv_clk and the ARM side's s_axi_aclk are the same pl_clk0).
// UltraRAM keeps no initial contents: the loader writes it before use.
// Simultaneous accesses to one word from both ports are not ordered.
`timescale 1ns / 1ps

module pico_lmem #(
    parameter integer BYTES = 131072,
    parameter integer LAT_A = 1
) (
    input  wire        clk,
    input  wire        a_en,
    input  wire [ 3:0] a_we,
    input  wire [31:0] a_addr,    // byte address within the memory
    input  wire [31:0] a_din,
    output wire [31:0] a_dout,
    input  wire        b_en,
    input  wire [ 3:0] b_we,
    input  wire [31:0] b_addr,    // byte address within the memory
    input  wire [31:0] b_din,
    output wire [31:0] b_dout
);
    localparam integer WORDS = BYTES / 4;
    localparam integer AW    = $clog2(WORDS);

`ifdef PICO_LMEM_BEHAV
    // simulation without the XPM library: the same ports and latencies
    reg [31:0] mem [0:WORDS-1];
    reg [31:0] qa [0:LAT_A-1];
    reg [31:0] qb;
    integer i;
    always @(posedge clk) begin
        if (a_en) begin
            if (a_we == 0) qa[0] <= mem[a_addr[AW+1:2]];
            for (i = 0; i < 4; i = i + 1) if (a_we[i]) mem[a_addr[AW+1:2]][8*i +: 8] <= a_din[8*i +: 8];
        end
        for (i = 1; i < LAT_A; i = i + 1) qa[i] <= qa[i-1];
        if (b_en) begin
            if (b_we == 0) qb <= mem[b_addr[AW+1:2]];
            for (i = 0; i < 4; i = i + 1) if (b_we[i]) mem[b_addr[AW+1:2]][8*i +: 8] <= b_din[8*i +: 8];
        end
    end
    assign a_dout = qa[LAT_A-1];
    assign b_dout = qb;
`else
    xpm_memory_tdpram #(
        .MEMORY_SIZE        (BYTES * 8),
        .MEMORY_PRIMITIVE   ("ultra"),
        .CLOCKING_MODE      ("common_clock"),
        .MEMORY_INIT_FILE   ("none"),
        .USE_MEM_INIT       (0),
        .WAKEUP_TIME        ("disable_sleep"),
        .AUTO_SLEEP_TIME    (0),
        .ECC_MODE           ("no_ecc"),
        .WRITE_PROTECT      (1),
        .ADDR_WIDTH_A       (AW),
        .BYTE_WRITE_WIDTH_A (8),
        .WRITE_DATA_WIDTH_A (32),
        .READ_DATA_WIDTH_A  (32),
        .READ_LATENCY_A     (LAT_A),
        .READ_RESET_VALUE_A ("0"),
        .WRITE_MODE_A       ("no_change"),
        .ADDR_WIDTH_B       (AW),
        .BYTE_WRITE_WIDTH_B (8),
        .WRITE_DATA_WIDTH_B (32),
        .READ_DATA_WIDTH_B  (32),
        .READ_LATENCY_B     (1),
        .READ_RESET_VALUE_B ("0"),
        .WRITE_MODE_B       ("no_change")
    ) mem (
        .clka(clk), .rsta(1'b0), .ena(a_en), .regcea(1'b1), .wea(a_we),
        .addra(a_addr[AW+1:2]), .dina(a_din), .douta(a_dout),
        .clkb(clk), .rstb(1'b0), .enb(b_en), .regceb(1'b1), .web(b_we),
        .addrb(b_addr[AW+1:2]), .dinb(b_din), .doutb(b_dout),
        .sleep(1'b0),
        .injectsbiterra(1'b0), .injectdbiterra(1'b0), .injectsbiterrb(1'b0), .injectdbiterrb(1'b0),
        .sbiterra(), .dbiterra(), .sbiterrb(), .dbiterrb()
    );
`endif
endmodule
