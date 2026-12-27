/*
 * ARM <-> PicoRV32 mailbox for the matmul batch firmware, in the last
 * 256 bytes of the program BRAM (RISC-V 0xC0001F00, ARM 0x40010000+0x1F00).
 * Shared by all firmware directories (matmul/, matmul_insn/, gemm/,
 * bwtest/, vector/). Keep in sync with driver/pynq_matmul.py and sim/tb_system.v.
 *
 * Job i uses A = A_BASE + 64*i, B = B_BASE + 64*i, C = C_BASE + 256*i and
 * descriptor D = DESC_BASE + 16*i = {A, B, DIM, 0} (DDR physical addresses;
 * buffers must not straddle 4 KB pages, which holds for page-aligned bases).
 */
#ifndef MAILBOX_H
#define MAILBOX_H

#define MBOX_BASE          0xC0001F00u
#define MBOX_OFFSET        0x1F00u

#define MBOX_STATUS        0x00  /* fw: STATUS_*                               */
#define MBOX_N_JOBS        0x04  /* in                                          */
#define MBOX_A_BASE        0x08  /* in                                          */
#define MBOX_B_BASE        0x0C  /* in                                          */
#define MBOX_C_BASE        0x10  /* in                                          */
#define MBOX_JOBS_DONE     0x14  /* out: jobs finished (progress)               */
#define MBOX_ERRORS        0x18  /* out: jobs that ended with STATUS.error      */
#define MBOX_FIRST_ERR     0x1C  /* out: STATUS of the first failing job        */
#define MBOX_TOTAL_CYCLES  0x20  /* out: RISC-V cycles for the whole batch      */
#define MBOX_ACCEL_CYCLES  0x24  /* out: sum of matmul CYCLES over all jobs     */
#define MBOX_UNIT_ID       0x28  /* out: matmul ID register as read by the core */
#define MBOX_DESC_BASE     0x2C  /* in:  descriptor table (mat_trigger path)    */
#define MBOX_GEMM_M        0x30  /* in:  GEMM firmware: C (M x N) = A (M x K) B  */
#define MBOX_GEMM_N        0x34  /*      (+ bias), all multiples of 8, row-major  */
#define MBOX_GEMM_K        0x38
#define MBOX_BIAS_BASE     0x3C  /* in:  int32 M x N bias, 0 = none              */
#define MBOX_EXT_STATUS    0x40  /* out: mat_fence extended status at the end    */
#define MBOX_BW_SRC        0x08  /* bwtest firmware: source buffer (= A_BASE)     */
#define MBOX_BW_DST        0x10  /*                  destination (= C_BASE)       */
#define MBOX_BW_CYCLES     0x44  /* out: bwtest cycles per test, 8 words (0x44..0x60:
                                  *      6, 7 = GEMV, 0 without the unit)            */
/* M3 vector engine (firmware/vector: standalone op; firmware/gemm: epilogue).
 * VE parameters, same meaning as the vec_cfg keys (sysarray_intrinsics.h): */
#define MBOX_V_LEN         0x60  /* in:  vector firmware: elements, multiple of 8 */
#define MBOX_V_OP          0x64  /* in:  op | RELU << 4 | REQUANT << 5            */
#define MBOX_V_TYPES       0x68  /* in:  vector firmware: in | out << 2           */
#define MBOX_V_PERIOD      0x6C  /* in:  vector firmware: src2 period in groups   */
#define MBOX_V_SCALE       0x70  /* in:  REQUANT: y = ((x*scale + rnd) >> shift)  */
#define MBOX_V_SHIFT       0x74  /*      + zp, clamped to [lo, hi]                */
#define MBOX_V_ZP          0x78
#define MBOX_V_LO          0x7C
#define MBOX_V_HI          0x80
#define MBOX_GEMM_Q        0x84  /* in:  GEMM firmware: 1 = int8 output through the
                                  *      VE epilogue (+ bias vector, V_OP RELU,
                                  *      REQUANT with V_SCALE..V_HI); BIAS_BASE is
                                  *      then an int32 vector of N (0 = none)      */
#define MBOX_GEMM_FLAGS    0x88  /* in:  GEMM firmware schedule switches (0 = tuned
                                  *      default): bit 0 no A prefetch, bit 1 no B
                                  *      split, bit 2 B split even for B < 16 KB */
#define MBOX_PERF_COUNT    0x8C  /* out: counters copied to the perf area (0 = none:
                                  *      overlay without counters, CAPS bit 20)      */
#define MBOX_DL_ADDR       0x90  /* in:  desc_run firmware: descriptor list (DDR, 64-B aligned) */
#define MBOX_DL_COUNT      0x94  /* in:  descriptors to run (0 = until END)          */
#define MBOX_DL_BASE0      0x98  /* in:  relocation bases BASE0..BASE3 (0x98..0xA4)   */
#define MBOX_DL_STATUS     0xA8  /* out: value of the last END descriptor            */
#define MBOX_DL_EXEC       0xAC  /* out: descriptors decoded                         */
/* L1 resident runtime firmware (firmware/rt, docs/llm_inference_plan.md §5.1) */
#define MBOX_RING_BASE     0xB0  /* in:  submission ring (DDR, 64-B entries)             */
#define MBOX_RING_SIZE     0xB4  /* in:  entries, a power of 2                           */
#define MBOX_RING_TAIL     0xB8  /* in:  doorbell: entries submitted (free-running)      */
#define MBOX_RING_HEAD     0xBC  /* out: entries completed (free-running)                */
#define MBOX_CPL_BASE      0xC0  /* in:  completion ring (DDR, 32-B records, same index) */
#define MBOX_FW_STATE      0xC4  /* out: RT_READY, or ERR_* when it cannot run            */
#define MBOX_FW_VERSION    0xC8  /* out: RT_VERSION                                       */
#define MBOX_HEARTBEAT     0xCC  /* out: idle-loop counter                                */
#define MBOX_FW_CAPS       0xD0  /* out: the unit's CAPS register (RT_VERSION >= 2)       */
#define RT_READY           0x52554E00u   /* "RUN\0"                                     */
#define RT_VERSION         8u    /* 2: MBOX_FW_CAPS; 3: RT_RUN_SCHED; 4: RT_CALL; 5: RVS2; 6: RVS_T_ARGMAX (R5);
                                    7: completion w5 = instructions retired, PERF on RT_CALL / RT_RUN_SCHED;
                                    8: RVS_T_ROWS (decodeS schedules) */
#define RT_RUN_LIST        0x01u /* ring entry types (w0[7:0])                           */
#define RT_NOP             0x02u
#define RT_RESET           0x03u /* mat_reset, then go on                                */
#define RT_EXIT            0x04u /* complete it, then leave (the core halts)             */
#define RT_RUN_SCHED       0x05u /* w1: a decode schedule (rvsched.h), run to its end    */
#define RT_CALL            0x06u /* w1: a function f(args, args + 16 words), w2: args    */
#define RT_F_IRQ           (1u << 8)     /* entry flags: mat_notify after completion      */
#define RT_F_PERF          (1u << 9)     /*              counters into the perf area      */
#define GEMM_NO_PREFETCH   (1u << 0)
#define GEMM_NO_BSPLIT     (1u << 1)
#define GEMM_FORCE_BSPLIT  (1u << 2)

/* Performance counter area: the 256 bytes below the mailbox (program BRAM
 * 0x1E00-0x1EFF; RISC-V 0xC0001E00, ARM 0x40010000 + 0x1E00). Firmware copies
 * the counters here after its measurement window (sa_perf_end); firmware
 * images must stay below 0x1E00 (common/link.ld). */
#define PERF_AREA_BASE     0xC0001E00u
#define PERF_AREA_OFFSET   0x1E00u
#define PERF_AREA_WORDS    64u
#define PERF_AREA          ((volatile uint32_t *)PERF_AREA_BASE)

#define STATUS_RUNNING     0x00000001u
#define STATUS_DONE        0x600D600Du

#define ERR_NO_UNIT        0xDEAD0001u   /* FIRST_ERR: ID register mismatch  */
#define ERR_NO_DESC        0xDEAD0003u   /* FIRST_ERR: overlay without descriptor unit */
#define ERR_NO_L1          0xDEAD0004u   /* FW_STATE: no mat_notify / command extensions */
#define ERR_BAD_RING       0xDEAD0005u   /* FW_STATE: ring size not a power of 2         */
#define ERR_TIMEOUT        0xDEAD0002u   /* FIRST_ERR: job never set done    */

#endif
