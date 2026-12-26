/*
 * Core microbenchmark (docs/local_memory_t0b.md; the ITCM plan's T0b):
 * what an instruction fetch, a load, a store and a PCPI instruction cost the
 * PicoRV32 from the program BRAM and from DDR, on the AXI core (picorv32_axi:
 * the BRAM behind the AXI interconnect) and on the native core
 * (rtl/pico/pico_native.v: the BRAM on the router's port).
 *
 * Mailbox (MB_* below, at 0xC0001F00): the ARM puts a 64 KB DDR buffer's
 * physical address in MB_DDR and the iterations in MB_ITERS, then releases
 * the core. The kernels (bench.S) are copied to MB_DDR + 0; DDR data is at
 * MB_DDR + 32 KB. Each test runs one kernel for MB_ITERS iterations (10
 * instructions each) and writes 5 words at MB_RES + 20 * test (program BRAM
 * offset 0x1000): cycles, instructions retired, and the router's local
 * accesses, AXI accesses and cycles waiting on AXI over the run (0 without
 * the router). MB_ROUTER: the router's ID (0x7C0B000v) or what the AXI core
 * reads there.
 *
 * With a local memory (the router's version 2 and LMEM_BYTES != 0; ITCM plan
 * T1, docs/local_memory_t1.md) five more tests run the kernels from it
 * (copied to LMEM + 0) and load / store its data (LMEM + 32 KB). Before the
 * run the ARM wrote 64 words at LMEM + 64 KB through its port: their sum goes
 * to MB_LM_SUM; the core writes the complement of each to LMEM + 64 KB +
 * 256, for the ARM to read back. MB_LMEM: the memory's base, MB_LMEM_BYTES
 * its size. MB_STATUS = 0x600D600D at the end.
 */
#include <stdint.h>

#define MB(off)       (*(volatile uint32_t *)(0xC0001F00u + (off)))
#define MB_STATUS     0x00
#define MB_DDR        0x04
#define MB_ITERS      0x08
#define MB_ROUTER     0x0C
#define MB_NTESTS     0x10
#define MB_LM_SUM     0x14
#define MB_LMEM       0x18
#define MB_LMEM_BYTES 0x1C
#define MB_RES        0xC0001000u   /* 5 words per test, up to 16 tests */

#define RT(i)         (*(volatile uint32_t *)(0xC0008000u + 4u * (i)))
#define ROUTER_ID     0x7C0B0000u   /* | version */

typedef void (*kernel_t)(uint32_t n, volatile uint32_t *p);
extern char bench_start[], bench_end[];
void k_alu32(uint32_t, volatile uint32_t *);
void k_alu16(uint32_t, volatile uint32_t *);
void k_load(uint32_t, volatile uint32_t *);
void k_store(uint32_t, volatile uint32_t *);
void k_pcpi(uint32_t, volatile uint32_t *);

static volatile uint32_t local_data[8];

static inline uint32_t rdcycle(void) { uint32_t c; __asm__ volatile ("rdcycle %0" : "=r"(c)); return c; }
static inline uint32_t rdinstret(void) { uint32_t c; __asm__ volatile ("rdinstret %0" : "=r"(c)); return c; }

static int has_router;
static uint32_t ntests;

static void run(kernel_t k, volatile uint32_t *p, uint32_t n)
{
    uint32_t r0 = 0, r2 = 0, r4 = 0;
    if (has_router) { r0 = RT(0); r2 = RT(2); r4 = RT(4); }
    uint32_t c0 = rdcycle(), i0 = rdinstret();
    k(n, p);
    uint32_t c1 = rdcycle(), i1 = rdinstret();
    volatile uint32_t *o = (volatile uint32_t *)(MB_RES + 20u * ntests);
    o[0] = c1 - c0;
    o[1] = i1 - i0;
    o[2] = has_router ? RT(0) - r0 : 0;
    o[3] = has_router ? RT(2) - r2 : 0;
    o[4] = has_router ? RT(4) - r4 : 0;
    ntests++;
}

int main(void)
{
    uint32_t ddr = MB(MB_DDR), n = MB(MB_ITERS);
    uint32_t id = RT(7);
    MB(MB_ROUTER) = id;
    has_router = (id & 0xFFFFFFF0u) == ROUTER_ID;
    uint32_t lmem = has_router && (id & 15u) >= 2u ? RT(8) : 0, lbytes = lmem ? RT(9) : 0;
    MB(MB_LMEM) = lmem;
    MB(MB_LMEM_BYTES) = lbytes;
    ntests = 0;

    /* the kernels' copy in DDR (position independent; the core has no cache) */
    uint32_t size = (uint32_t)(bench_end - bench_start);
    volatile uint32_t *dst = (volatile uint32_t *)ddr;
    const uint32_t *src = (const uint32_t *)bench_start;
    for (uint32_t i = 0; i < size / 4u; i++) dst[i] = src[i];
#define IN_DDR(f) ((kernel_t)(ddr + (uint32_t)((char *)(f) - bench_start)))
#define IN_LMEM(f) ((kernel_t)(lmem + (uint32_t)((char *)(f) - bench_start)))
    volatile uint32_t *ddr_data = (volatile uint32_t *)(ddr + 32768u);

    run(k_alu32, 0, n);                     /* 0  ALU, 32-bit, code in BRAM  */
    run(IN_DDR(k_alu32), 0, n);             /* 1  ALU, 32-bit, code in DDR   */
    run(k_alu16, 0, n);                     /* 2  ALU, 16-bit, code in BRAM  */
    run(IN_DDR(k_alu16), 0, n);             /* 3  ALU, 16-bit, code in DDR   */
    run(k_load, local_data, n);             /* 4  loads from BRAM            */
    run(k_load, ddr_data, n);               /* 5  loads from DDR             */
    run(k_store, local_data, n);            /* 6  stores to BRAM             */
    run(k_store, ddr_data, n);              /* 7  stores to DDR              */
    run(k_pcpi, 0, n);                      /* 8  PCPI, code in BRAM         */
    run(IN_DDR(k_pcpi), 0, n);              /* 9  PCPI, code in DDR          */
    run(IN_DDR(k_load), ddr_data, n);       /* 10 loads from DDR, code in DDR */
    if (lbytes >= 0x10200u) {
        volatile uint32_t *ld = (volatile uint32_t *)lmem;
        for (uint32_t i = 0; i < size / 4u; i++) ld[i] = src[i];
        volatile uint32_t *lm_data = (volatile uint32_t *)(lmem + 32768u);
        run(IN_LMEM(k_alu32), 0, n);        /* 11 ALU, 32-bit, code in LMEM  */
        run(IN_LMEM(k_alu16), 0, n);        /* 12 ALU, 16-bit, code in LMEM  */
        run(IN_LMEM(k_pcpi), 0, n);         /* 13 PCPI, code in LMEM         */
        run(k_load, lm_data, n);            /* 14 loads from LMEM            */
        run(k_store, lm_data, n);           /* 15 stores to LMEM             */
        volatile uint32_t *arm = (volatile uint32_t *)(lmem + 0x10000u);
        uint32_t sum = 0;
        for (uint32_t i = 0; i < 64u; i++) { sum += arm[i]; arm[64u + i] = ~arm[i]; }
        MB(MB_LM_SUM) = sum;
    }
    MB(MB_NTESTS) = ntests;
    MB(MB_STATUS) = 0x600D600Du;
    return 0;
}
