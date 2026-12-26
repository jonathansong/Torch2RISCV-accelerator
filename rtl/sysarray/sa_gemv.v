// GEMV unit: the LD engine's mode GEMV (K2b, docs/k2b_gemv_design.md §4, §6).
//
// A command computes, for strips s < S (<= 8) and columns j < D,
//   ACC[C + s*cstep][j] = (acc ? ACC[C + s*cstep][j] : 0) + sum_k x[k] * W_s[k][j]
// (int8 x int8, int32 wrap-around); x = K int8 at SPAD_A word xword on, W_s
// streamed by sa_ld: one beat = one k row of D int8 weights of one strip,
// delivered on lane l (one lane per AXI read port) with its (s, k).
//
//   x buffer   per lane, K_MAX = 4096 bytes (256 words of D bytes). Loaded from
//              SPAD_A (one word per cycle) when a command starts, unless the
//              residency flag says it already holds [xword, xword + K/D): the
//              flag is cleared by any write to SPAD_A (x_inval), conservative.
//              Beats are held off (xready = 0) while it loads.
//   lanes      beat -> x word read (1) -> 16 products (2) -> accumulate (3);
//              TWO = 1 (GEMV = 2, future_work.md §1.5 stage 4): a lane also takes
//              the beat of k + 1 of the same strip (b_two, b_data1; k % 16 != 15,
//              so x[k + 1] is in the same x word): 32 products, the pairs summed
//              (2b), one accumulation per cycle as before; int32 sums, exact in
//              any order, so the results are those of one beat at a time;
//              per lane acc[s] (S_MAX x D x int32); a strip's first beat on a
//              lane overwrites instead of adding (touched mask), so no clear.
//   writeback  after all S * K beats: per strip, the lanes' acc[s] summed
//              (+ the ACC word, read first, when acc) and written to ACC.
//              NL > 2 (G5): the lane sum is registered first, so a strip
//              takes two cycles (read / sum, then add + write) either way.
//
// MR = 2 (docs/multirow_gemv_design.md §4): a command may take two rows of x
// (cmd_xm1), x_m at SPAD_A words xword + m * K/D, and computes
//   ACC[C + (m*S + s)*cstep][j] = (acc ? ... : 0) + sum_k x_m[k] * W_s[k][j]
// for m < 2: each weight beat multiplies both rows (a second set of products
// and of acc[s] per lane), so the weights stream once for both.
//   x buffer   512 words; each holds 8 k of both rows, {x1[k..k+7], x0[k..k+7]}
//              (one read gives both rows' x); loaded by reading row 0's and
//              row 1's SPAD_A words in turn, each pair written as two buffer
//              words (the second a cycle later), 2Q cycles. The residency tag
//              holds the row count (the layouts differ) and, at two rows, K
//              exactly (row 1's words follow row 0's).
//   TWO        the pair of beats k, k + 1 must share an x word: k % 8 != 7 at
//              two rows (sa_ld).
//   writeback  2 x S strips: row 0's, then row 1's (C + (S + s) * cstep), or,
//              with a row pitch P != 0 (cmd_rpitch, CAPS bit 29), row 1's at
//              C + P + s * cstep: each row's results contiguous over several
//              commands (docs/multirow_gemv_design.md §4.7).
// A one-row command runs as at MR = 1.
//
// D = 16 only (a beat of the 128-bit DMA is one k row). The ACC port is the
// LD engine's (side B, requester 0), SPAD_A read is the LD write port (side
// A, requester 0); the LD engine runs one command at a time, so both are free.
`timescale 1ns / 1ps

module sa_gemv #(
    parameter integer D   = 16,
    parameter integer NL  = 1,                       // lanes (= AXI read ports)
    parameter integer SAW = 13,
    parameter integer CAW = 12,
    parameter integer TWO = 0,                       // 1: up to two beats per lane and cycle
    parameter integer MR  = 1                        // rows of x per command: 1 or 2
) (
    input  wire                 clk,
    input  wire                 resetn,

    // command: start pulses when the LD engine accepts a GEMV
    input  wire                 start,
    input  wire [15:0]          cmd_xword,
    input  wire [15:0]          cmd_c,
    input  wire [15:0]          cmd_strips,
    input  wire [15:0]          cmd_rb,              // K * D
    input  wire [7:0]           cmd_cstep,
    input  wire                 cmd_acc,
    input  wire                 cmd_xm1,             // MR = 2: two rows of x
    input  wire [15:0]          cmd_rpitch,          // MR = 2: ACC words from row 0's results to row 1's (0: S * cstep)
    output reg                  busy,                // start .. results written
    output wire                 xready,              // beats may be taken

    // weight beats (taken whenever valid: no back-pressure but xready)
    input  wire [NL-1:0]        b_valid,
    input  wire [NL*8*D-1:0]    b_data,
    input  wire [NL*3-1:0]      b_s,
    input  wire [NL*12-1:0]     b_k,
    input  wire [NL-1:0]        b_two,               // TWO: b_data1 is the beat of k + 1
    input  wire [NL*8*D-1:0]    b_data1,

    input  wire                 x_inval,             // a write to SPAD_A this cycle

    // SPAD_A read (x), one cycle latency
    output wire                 xr_en,
    output wire [SAW-1:0]       xr_addr,
    input  wire [8*D-1:0]       xr_data,

    // ACC (results): read (acc) or write, one cycle read latency
    output wire                 c_en,
    output wire                 c_we,
    output wire [CAW-1:0]       c_addr,
    output wire [32*D-1:0]      c_din,
    input  wire [32*D-1:0]      c_dout
);
    localparam integer LOGD = $clog2(D);
    localparam integer SMAX = 8;
    localparam integer XD   = MR > 1 ? 512 : 256;   // x buffer words

    // ---------------------------------------------------------- command
    reg  [15:0] xword, c_word;
    reg  [2:0]  s_last;
    reg  [7:0]  cstep;
    reg         acc;
    reg  [15:0] beats_left;                         // beats not yet accumulated
    reg         m2;                                 // the command has two rows of x
    reg  [15:0] rpitch;                             // row 1's results at c_word + rpitch (0: after row 0's)
    wire        c_m2 = MR > 1 && cmd_xm1;
    wire [15:0] c_nb = (cmd_rb >> LOGD) * cmd_strips;   // K beats per strip
    wire [7:0]  c_q  = cmd_rb >> (2 * LOGD);            // a row's x words (K / D <= 255)
    wire [8:0]  c_nw = {1'b0, c_q} << c_m2;             // x words read (<= 510)

    // ---------------------------------------------------------- x buffer
    reg         xv;                                 // residency flag
    reg  [15:0] xv_word;
    reg  [8:0]  xv_nw;
    reg         xv_m2;                              // the layout: two rows
    reg  [7:0]  xv_q;
    reg         loading, dirty;
    reg  [8:0]  ld_i;                               // next word to read
    reg         ld_rv;                              // a read issued last cycle
    reg  [8:0]  ld_wi;                              // its index
    // (two rows: their words in turn, row 0's word i, then row 1's)
    reg  [8*D-1:0] x0h;                             // row 0's word i, until row 1's
    reg            pv;                              // the pair's second buffer word pending
    reg  [8:0]     pw;
    reg  [8*D-1:0] pd;
    wire        hit = xv && !x_inval && xv_word == cmd_xword && xv_m2 == c_m2 &&
                      (c_m2 ? xv_q == c_q : xv_nw >= c_nw);

    assign xready  = !loading;
    assign xr_en   = loading && ld_i != xv_nw;
    assign xr_addr = xv_m2 ? xword + ld_i[8:1] + (ld_i[0] ? {8'd0, xv_q} : 16'd0) : xword + ld_i;

    // the buffer's write port (every lane's copy): a word read (one row), or the
    // pair's two words (two rows: the first when row 1's word arrives, the
    // second the cycle after; no read arrives then that writes)
    wire           xw_pair = ld_rv && xv_m2 && ld_wi[0];
    wire           xw_en   = ld_rv && (!xv_m2 || ld_wi[0]) || pv;
    wire [8:0]     xw_addr = pv ? pw : xv_m2 ? {ld_wi[8:1], 1'b0} : ld_wi;
    wire [8*D-1:0] xw_data = pv ? pd : xv_m2 ? {xr_data[0 +: 4*D], x0h[0 +: 4*D]} : xr_data;

    always @(posedge clk) begin
        if (ld_rv && xv_m2 && !ld_wi[0]) x0h <= xr_data;
        pw <= {ld_wi[8:1], 1'b1};
        pd <= {xr_data[4*D +: 4*D], x0h[4*D +: 4*D]};
    end
    always @(posedge clk) begin
        if (!resetn) begin
            xv <= 0; loading <= 0; ld_rv <= 0; pv <= 0;
        end else begin
            ld_rv <= xr_en;
            ld_wi <= ld_i;
            pv    <= xw_pair;
            if (start) begin
                if (!hit) begin
                    loading <= 1; dirty <= 0; ld_i <= 0;
                    xv <= 0; xv_word <= cmd_xword; xv_nw <= c_nw; xv_m2 <= c_m2; xv_q <= c_q;
                end
            end else if (loading) begin
                if (xr_en) ld_i <= ld_i + 1;
                if (x_inval) dirty <= 1;
                if (!xr_en && !ld_rv && !pv) begin      // last word written
                    loading <= 0;
                    xv      <= !dirty && !x_inval;
                end
            end else if (x_inval)
                xv <= 0;
        end
    end

    // ------------------------------------------------------------- lanes
    wire [NL-1:0]   l_done;                         // a beat accumulated this cycle
    wire [NL-1:0]   l_done2;                        // ... and a second (TWO)
    wire [32*D-1:0] l_acc [0:NL-1];                 // acc[wb_s] of each lane (writeback)
    wire [32*D-1:0] l_acc1 [0:NL-1];                // ... of row 1 (MR = 2)
    wire [NL-1:0]   l_tch;
    reg  [2:0]      wb_s;
    reg             wb_m;                           // the row written back
    reg             wb;                             // writing back

    genvar l, j;
    generate
        for (l = 0; l < NL; l = l + 1) begin : lane
            reg [8*D-1:0] xb [0:XD-1];
            always @(posedge clk) if (xw_en) xb[xw_addr] <= xw_data;

            // stage 1: x word read (two rows: the word of 8 k of both, k / 8; the byte k % 8)
            reg           s1_v, s1_two;
            reg [2:0]     s1_s;
            reg [3:0]     s1_b;
            reg [8*D-1:0] s1_w, s1_w1, s1_x;
            wire [8:0]    xi = m2 ? b_k[12*l + 3 +: 9] : {1'b0, b_k[12*l + 4 +: 8]};
            always @(posedge clk) begin
                s1_v   <= resetn && b_valid[l] && xready;
                s1_two <= TWO != 0 && b_two[l];
                s1_s   <= b_s[3*l +: 3];
                s1_b   <= m2 ? {1'b0, b_k[12*l +: 3]} : b_k[12*l +: 4];
                s1_w   <= b_data[8*D*l +: 8*D];
                s1_w1  <= TWO != 0 ? b_data1[8*D*l +: 8*D] : {8*D{1'b0}};
                s1_x   <= xb[xi[$clog2(XD)-1:0]];
            end
            // stage 2: products (row 1's x: the high half of the word, MR = 2)
            wire signed [7:0] xk = s1_x[8*s1_b +: 8];
            wire signed [7:0] xkr1 = MR > 1 ? s1_x[4*D + 8*s1_b[2:0] +: 8] : 8'sd0;
            reg           s2_v, s2_two;
            reg [2:0]     s2_s;
            wire [17*D-1:0] s2_p;                     // products (TWO: sums of two), 17 bits
            wire [17*D-1:0] s2_p1;                    // ... of row 1 (MR = 2)
            // the products in DSP48E2s (sa_gemv_mul), not LUTs
            if (TWO == 0) begin : one
                for (j = 0; j < D; j = j + 1) begin : mul
                    sa_gemv_mul #(.TWO(0)) m (.clk(clk), .x0(xk), .w0(s1_w[8*j +: 8]),
                        .x1(8'sd0), .w1(8'sd0), .p(s2_p[17*j +: 17]));
                    if (MR > 1) begin : r1
                        sa_gemv_mul #(.TWO(0)) m (.clk(clk), .x0(xkr1), .w0(s1_w[8*j +: 8]),
                            .x1(8'sd0), .w1(8'sd0), .p(s2_p1[17*j +: 17]));
                    end else begin : r0
                        assign s2_p1[17*j +: 17] = 17'd0;
                    end
                end
                always @(posedge clk) begin
                    s2_v <= resetn && s1_v;
                    s2_s <= s1_s;
                    s2_two <= 0;
                end
            end else begin : two
                // x[k + 1]: the next byte of the same word (zero when not two)
                wire signed [7:0] xk1 = s1_two ? s1_x[8*(s1_b + 4'd1) +: 8] : 8'sd0;
                wire signed [7:0] xkr11 = MR > 1 && s1_two ? s1_x[4*D + 8*(s1_b[2:0] + 3'd1) +: 8] : 8'sd0;
                reg           s2a_v, s2a_two;
                reg [2:0]     s2a_s;
                // stage 2a: the two products, 2b: their sum (inside sa_gemv_mul)
                for (j = 0; j < D; j = j + 1) begin : mul
                    sa_gemv_mul #(.TWO(1)) m (.clk(clk), .x0(xk), .w0(s1_w[8*j +: 8]),
                        .x1(xk1), .w1(s1_w1[8*j +: 8]), .p(s2_p[17*j +: 17]));
                    if (MR > 1) begin : r1
                        sa_gemv_mul #(.TWO(1)) m (.clk(clk), .x0(xkr1), .w0(s1_w[8*j +: 8]),
                            .x1(xkr11), .w1(s1_w1[8*j +: 8]), .p(s2_p1[17*j +: 17]));
                    end else begin : r0
                        assign s2_p1[17*j +: 17] = 17'd0;
                    end
                end
                always @(posedge clk) begin
                    s2a_v <= resetn && s1_v;  s2a_two <= s1_two;  s2a_s <= s1_s;
                    s2_v  <= resetn && s2a_v; s2_two  <= s2a_two; s2_s  <= s2a_s;
                end
            end
            // stage 3: accumulate (first beat of a strip on this lane: overwrite)
            reg [32*D-1:0] am [0:SMAX-1];
            reg [SMAX-1:0] tch;
            wire [2:0]     ra = wb ? wb_s : s2_s;
            wire [32*D-1:0] cur = am[ra];
            wire [32*D-1:0] nxt;
            for (j = 0; j < D; j = j + 1) begin : add
                assign nxt[32*j +: 32] = (tch[s2_s] ? cur[32*j +: 32] : 32'd0) +
                                         {{15{s2_p[17*j + 16]}}, s2_p[17*j +: 17]};
            end
            always @(posedge clk) begin
                if (s2_v) am[s2_s] <= nxt;
                if (start) tch <= 0;
                else if (s2_v) tch[s2_s] <= 1;
            end
            // row 1 (MR = 2): its own acc[s], the same strips and touched mask
            if (MR > 1) begin : acc1
                reg [32*D-1:0] am1 [0:SMAX-1];
                wire [32*D-1:0] cur1 = am1[ra];
                wire [32*D-1:0] nxt1;
                for (j = 0; j < D; j = j + 1) begin : add1
                    assign nxt1[32*j +: 32] = (tch[s2_s] ? cur1[32*j +: 32] : 32'd0) +
                                              {{15{s2_p1[17*j + 16]}}, s2_p1[17*j +: 17]};
                end
                always @(posedge clk) if (s2_v) am1[s2_s] <= nxt1;
                assign l_acc1[l] = cur1;
            end else begin : acc0
                assign l_acc1[l] = {32*D{1'b0}};
            end
            assign l_done[l]  = s2_v;
            assign l_done2[l] = s2_v && s2_two;
            assign l_acc[l]  = cur;
            assign l_tch[l]  = tch[wb_s];
        end
    endgenerate

    // --------------------------------------------------------- writeback
    // per strip: (acc) read the ACC word, then write; else write only.
    // WBP: first cycle reads (acc) and registers the lane sum, second writes
    localparam integer WBP = NL > 2;
    reg         wb_rd;                              // the ACC word was read last cycle
    reg  [15:0] wb_word;
    reg  [32*D-1:0] lsum, lsum_r, sum;
    integer q, n;
    always @* begin
        lsum = 0;
        for (q = 0; q < D; q = q + 1)
            for (n = 0; n < NL; n = n + 1)
                if (l_tch[n]) lsum[32*q +: 32] = lsum[32*q +: 32] + (wb_m ? l_acc1[n][32*q +: 32] : l_acc[n][32*q +: 32]);
    end
    always @(posedge clk) lsum_r <= lsum;
    always @* begin
        for (q = 0; q < D; q = q + 1)
            sum[32*q +: 32] = (acc ? c_dout[32*q +: 32] : 32'd0) +
                              (WBP ? lsum_r[32*q +: 32] : lsum[32*q +: 32]);
    end
    wire wb_write = wb && (WBP ? wb_rd : !acc || wb_rd);
    assign c_en   = WBP ? wb && (acc || wb_rd) : wb;
    assign c_we   = wb_write;
    assign c_addr = wb_word[CAW-1:0];
    assign c_din  = sum;

    integer cnt;
    always @* begin
        cnt = 0;
        for (n = 0; n < NL; n = n + 1) cnt = cnt + l_done[n] + l_done2[n];
    end

    always @(posedge clk) begin
        if (!resetn) begin
            busy <= 0; wb <= 0; wb_rd <= 0;
        end else begin
            if (start) begin
                busy       <= 1;
                xword      <= cmd_xword;
                c_word     <= cmd_c;
                s_last     <= cmd_strips[2:0] - 3'd1;
                cstep      <= cmd_cstep;
                acc        <= cmd_acc;
                m2         <= c_m2;
                rpitch     <= MR > 1 ? cmd_rpitch : 16'd0;
                beats_left <= c_nb;
            end else if (busy && !wb) begin
                beats_left <= beats_left - cnt;
                if (beats_left == cnt) begin            // the last beats accumulate now
                    wb      <= 1;
                    wb_s    <= 0;
                    wb_m    <= 0;
                    wb_rd   <= 0;
                    wb_word <= c_word;
                end
            end else if (wb) begin
                wb_rd <= WBP ? !wb_rd : acc && !wb_rd;
                if (wb_write) begin
                    if (wb_s == s_last && wb_m == m2) begin
                        wb   <= 0;
                        busy <= 0;
                    end
                    if (wb_s == s_last) wb_m <= 1;          // (two rows: row 1's strips next)
                    wb_s    <= wb_s == s_last ? 3'd0 : wb_s + 1;
                    wb_word <= MR > 1 && wb_s == s_last && !wb_m && rpitch != 0 ? c_word + rpitch : wb_word + cstep;
                end
            end
        end
    end
endmodule

// One output column of a GEMV lane: p = x0 * w0 (TWO = 0, one register) or
// x0 * w0 + x1 * w1 (TWO = 1: the products registered, then their sum), int8
// operands, 17-bit result. In DSP48E2s (USE_DSP): synthesis puts 8 x 8
// multipliers in LUTs by default, about 6k LUTs for the 128 of GEMV = 2.
(* use_dsp = "yes" *)
module sa_gemv_mul #(
    parameter integer TWO = 0
) (
    input  wire               clk,
    input  wire signed [7:0]  x0,
    input  wire signed [7:0]  w0,
    input  wire signed [7:0]  x1,
    input  wire signed [7:0]  w1,
    output reg  signed [16:0] p
);
    generate if (TWO == 0) begin : one
        always @(posedge clk) p <= x0 * w0;
    end else begin : two
        reg signed [15:0] m0, m1;
        always @(posedge clk) begin
            m0 <= x0 * w0;
            m1 <= x1 * w1;
            p  <= m0 + m1;
        end
    end endgenerate
endmodule
