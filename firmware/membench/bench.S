/* Kernels of the core microbenchmark (membench_fw.c; the ITCM plan's T0b).
 * Each is  void k(uint32_t n, volatile uint32_t *p): n iterations of 8 work
 * instructions plus the loop's addi and bnez (10 instructions per iteration).
 * Position independent (relative branches only, no data, no calls), so
 * membench_fw.c can copy them to DDR and run them there unchanged. */
    .text
    .global bench_start, bench_end
    .global k_alu32, k_alu16, k_load, k_store, k_pcpi
    .balign 4
bench_start:

/* 8 ALU instructions, 32-bit encodings */
k_alu32:
    .option push
    .option norvc
1:  addi t0, t0, 1
    addi t1, t1, 1
    addi t2, t2, 1
    addi a2, a2, 1
    addi a3, a3, 1
    addi a4, a4, 1
    addi a5, a5, 1
    addi a6, a6, 1
    addi a0, a0, -1
    bnez a0, 1b
    ret
    .option pop

/* the same with 16-bit (RVC) encodings, as most of the generated code */
    .balign 4
k_alu16:
    .option push
    .option rvc
1:  c.addi t0, 1
    c.addi t1, 1
    c.addi t2, 1
    c.addi a2, 1
    c.addi a3, 1
    c.addi a4, 1
    c.addi a5, 1
    c.addi a6, 1
    c.addi a0, -1
    c.bnez a0, 1b
    ret
    .option pop

/* 8 word loads from p */
    .balign 4
k_load:
    .option push
    .option norvc
1:  lw t0, 0(a1)
    lw t1, 4(a1)
    lw t2, 8(a1)
    lw a2, 12(a1)
    lw a3, 16(a1)
    lw a4, 20(a1)
    lw a5, 24(a1)
    lw a6, 28(a1)
    addi a0, a0, -1
    bnez a0, 1b
    ret
    .option pop

/* 8 word stores to p */
    .balign 4
k_store:
    .option push
    .option norvc
1:  sw a0, 0(a1)
    sw a0, 4(a1)
    sw a0, 8(a1)
    sw a0, 12(a1)
    sw a0, 16(a1)
    sw a0, 20(a1)
    sw a0, 24(a1)
    sw a0, 28(a1)
    addi a0, a0, -1
    bnez a0, 1b
    ret
    .option pop

/* 8 PCPI instructions (mat_status: answered by sa_pcpi, no side effects) */
    .balign 4
k_pcpi:
    .option push
    .option norvc
1:  .insn r 0x0B, 1, 0, t0, x0, x0
    .insn r 0x0B, 1, 0, t1, x0, x0
    .insn r 0x0B, 1, 0, t2, x0, x0
    .insn r 0x0B, 1, 0, a2, x0, x0
    .insn r 0x0B, 1, 0, a3, x0, x0
    .insn r 0x0B, 1, 0, a4, x0, x0
    .insn r 0x0B, 1, 0, a5, x0, x0
    .insn r 0x0B, 1, 0, a6, x0, x0
    addi a0, a0, -1
    bnez a0, 1b
    ret
    .option pop

    .balign 4
bench_end:
