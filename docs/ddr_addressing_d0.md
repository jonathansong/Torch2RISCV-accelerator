# High DDR addressing: stage D0

Status (2027-01-02): D3 done (§10: Qwen3-1.7B W8A8, 1821 MB over both pools, on the board bit-exact at 169.1 ms per decode step). D2 done (§9: the runtime's two pools; on the board the D1 overlay
reads and writes the 768 MiB high pool bit-exact, Llama with 768 MB of weights high).
D1 built (§8: the M2a segment and REDUCE ARGMAX, simulated,
an overlay with no more area; on the board bit-exact and as fast as v3.1's with five
bundles, §8.5). D0-B done on the sim (§2–§4). It gives a Go: no parameter
splitting is needed. The address audit is in §5. D0-C done (§6). D0-A (a second
u-dma-buf pool in the high DDR, §7) passes on the board at 256 and 768 MiB; the
768 MiB pool stays installed.

This file records the measurements behind stage D0 of the high DDR plan.
The plan itself (v1.2, 2026-12-30) is not in the repository. In short:
- it keeps the 32-bit device address (DVA) of descriptors, BASE / PARAM and the
  core's code;
- it maps DVA bit 31 to the high DDR segment (`0x8_0000_0000`) at the DMA masters'
  outputs (M2a);
- it adds a second memory pool there, next to today's 1536 MiB low pool;
- it targets Qwen3-1.7B W8A8.

D0 has three parts:
- **D0-A**: can Linux give a contiguous high pool?
- **D0-B**: what do the runtime's allocations look like? Can each one be placed in
  one pool, and does any allocation the core reads directly have to stay low?
- **D0-C**: compiler metadata for the bindings the core reads directly, and a loader
  check on them.

## 1. Method

The runtime writes an allocation trace when `SA_ALLOC_TRACE=<file>` is set
(`sa_context.c`, off by default). Each record is one line:

| Line | Written when |
|---|---|
| `w` | the window's physical base and the heap's size |
| `a` / `f` | an arena allocation or free: block offset, size asked, block size, owner |
| `r` | a file read lands in device memory (`sa_device_queue_read`): the parameters |
| `u` | an export's binding lands in an allocation, once per (export, binding, allocation); `rv` when the export's RISC-V code runs on the core, `desc` for a descriptor list |

The runtime tags its own allocations with an owner (`SA_TAGGED`, `ctl:*`): lists,
templates, RISC-V code, scratch and rvsched tables. IREE's allocations carry the tag
`iree`.

`compiler/tests/alloc_trace.py` replays a trace. It classifies each allocation, using
the bundle's `sa_packed.irpa` index for the parameters:

| Class | What it holds |
|---|---|
| weight | an irpa weight entry |
| kv | the KV cache's initial value (`kc`, `vcN`) |
| const | a file read that is not an irpa entry (the module's own constants) |
| ctl | the runtime's own allocations |
| iree | the module's transients |

From the replay it reports:
- the peak and the peak by class;
- the largest allocations;
- fragmentation at the peak;
- the allocations handed to code on the core;
- bindings that fall outside their allocation.

Each run is 17 tokens on the sim (a 16-token prefill chunk, one decode step, one
generated token) with the bundles of record. The board's runtime allocates the same
way: the same code, the window's base aside. The board was not reachable that day.

```
SA_ALLOC_TRACE=build/d0b/<bundle>.trace sa-llm-run --device=sa --module=<bundle>/sa.vmfb \
    --parameters=model=<bundle>/sa_packed.irpa $(cat <bundle>/sa_args.txt) --tokens=<17> --generate=1
compiler/tests/alloc_trace.py build/d0b/*.trace --json build/d0b/summary.json
```

Granite also needs `SA_RV=build/moe/granite/g5_p16/rv SA_RV_ONLY=rv_only`.

## 2. Results

All sizes are in MiB.

| Bundle | Peak | Weights | Largest weight | KV | Transients at the peak | const | ctl |
|---|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M (`hfgen_smollm2c_v31`, T 2048) | 155.6 | 128.3 in 211 | 27.0 (lm_head) | 22.6 | 0.5 | 2.6 | 1.6 |
| Gemma-3-270M (`gemmac_v31`, T 512) | 270.1 | 255.6 in 127 | 160.0 (lm_head) | 4.6 | 1.5 | 5.1 | 3.2 |
| Qwen3-0.6B (`qwen3c_v31`, T 2048) | 689.9 | 568.4 in 197 | 148.4 (lm_head) | 112.4 | 1.3 | 6.0 | 1.8 |
| Llama-3.2-1B (`llamac_v31`, T 2048) | 1219.5 | 1178.5 in 113 | 250.5 (lm_head) | 32.1 | 1.8 | 5.0 | 2.0 |
| Granite-3.1-1B-A400M (`moe_g5_p16`, T 2048, prefill) | 1359.2 | 1272.8 in 193 | 48.0 (lm_head) | 72.6 | 1.2 | 8.1 | 4.6 |

Each peak equals the device memory peak of the release record
(`docs/results_v3.1.md`: 155.6, 270.1, 689.9, 1219.5) and of Granite's
prefill bundle (1359.2, §16 of `moe_prefill_design.md`).

## 3. What the trace shows

1. **One allocation per parameter.**
   - IREE's parameter load gives each irpa entry its own device allocation.
   - The largest allocation is the shared embedding / classifier table (lm_head).
     Every layer matrix is at most 16 MiB (Llama's MLP, Granite's experts).
   - No allocation packs the weights together. The plan's D0-B risk (one large
     parameter allocation, to be split in the export or the parameter load:
     1–2 weeks) does not occur.
2. **The KV cache is one allocation.**
   - `kc` and all the `vcN` globals share a single buffer: the module's mutable
     globals, packed by IREE.
   - It is 112.4 MiB for Qwen3-0.6B at T = 2048. The cache holds two copies (the
     packed K and V), not the plan's three.
3. **The transients are small.**
   - IREE suballocates every dispatch's buffers from 15 slabs of at most 1.3 MiB,
     shared by hundreds of exports.
   - At the peak they hold 0.5–1.8 MiB.
4. **No fragmentation.**
   - The parameters are allocated once at load, before any dispatch.
   - At the peak there is no free run below the high-water mark. Granite has one of
     0.8 MiB.
5. **Every binding stays inside its allocation.**
   - 0 bindings fall outside the arena or past their allocation's end, in all five
     runs.
   - A range check per binding (the plan's `sa_context_translate_range`) can hold
     without exceptions for the bundles of record.
6. **What the core reads directly.**
   - With the board's defaults (plan A off), only the MoE `rv_only` exports hand
     bindings to code on the core: the decode Top-k, and the prefill router's Top-k
     and grouping.
   - Their bindings are 3 of the transient slabs (0.013, 0.97 and 0.97 MiB). The
     same slabs are bound by 42–880 list exports.
   - So the low-pool rule applies to whole transient slabs, not to single buffers.
   - Plan A (`SA_RV`) hands every binding of an export to its code. Only its
     LDPARAM / `ldword` loads read DDR from the core; the rest goes to the DMA
     through PCPI. Which bindings those loads read is known only to the compiler
     (D0-C).
   - The descriptor path's LDPARAM is not a core read: `sa_cmdfetch` fetches the
     64-byte block through m0 (§5).

## 4. Placement for the target models

The size rule can carry the placement: weights of several MiB and the KV cache go
high first, everything under the threshold stays low. The transients, constants and
the runtime's own buffers are all under 10 MiB, so they stay low. D0-C's check keeps
this rule from being a correctness condition.

**Qwen3-1.7B** (28 layers, hidden 2048, FFN 6144, 8 KV heads of 128, tied
embedding). The sizes follow from Qwen3-0.6B's trace with the 1.7B shapes:

| Allocation | MiB | Count |
|---|---:|---:|
| q / o | 4 each | 56 |
| k / v | 2 each | 56 |
| gate / up / down | 12 each | 84 |
| layers in all | 1344 | 196 |
| lm_head (the shared table) | 296.8 | 1 |
| KV cache, one slot, T = 2048 | 112.4 | 1 (same shapes as 0.6B) |
| const, ctl, transients | about 15 | |
| total | about 1769 | |

- **One layout.** lm_head, the KV cache, the small allocations and 22 layers fill
  1481 MiB of the low pool. The other 6 layers (288 MiB) go high.
- **High pool.** A high pool of 384 MiB holds one slot with margin. A second slot
  adds 112.4 MiB of KV: that needs a 512 MiB high pool.
- **Largest allocation.** It is 296.8 MiB, so it fits either pool.

**Qwen2.5-1.5B** (28 layers, hidden 1536, FFN 8960, 2 KV heads, tied):
- 44.6 MiB a layer, 1249 MiB of layers;
- lm_head 222.6 MiB, KV 28 MiB;
- about 1515 MiB in all, which fills the 1536 MiB low pool almost alone. It needs
  the high pool to run with margin.

## 5. Address audit

### 5.1 The DMA masters (RTL and the block design)

| Master | PS port (v3.1 overlay, `.hwh`) | Carries | Address |
|---|---|---|---|
| `m0_axi` | S_AXI_HP1_FPD, HP1_DDR_LOW | LD / GEMV port 0 reads; writes of port 0; the descriptor fetch and LDPARAM (`sa_cmdfetch`, muxed on its read channel) | 32 bits |
| `m1_axi` | S_AXI_HP3_FPD, HP3_DDR_LOW | LD / GEMV / ST port 1 | 32 bits |
| `m2_axi` | S_AXI_HP2_FPD, HP2_DDR_LOW | port 2 | 32 bits |
| `m3_axi` | S_AXI_HP0_FPD, HP0_DDR_LOW | port 3 | 32 bits |
| PicoRV32 `mem_axi` (`pico_native`) | S_AXI_HPC1_FPD, HPC1_DDR_LOW; `0x8000_0000` is the unit's registers | the ring, completions, the core's own loads | 32 bits |

- **Address sources.** Every DMA address comes from one of these:
  - the 32-bit DDR field of a command packet (`sa_defs.vh` `[33:2]`);
  - the descriptor fetch's `w1 + BASE[sel]` (`sa_cmdfetch.v`), a 32-bit add;
  - `row_ddr + off` in `sa_ld.v` / `sa_st.v`, 32-bit adds.
- **Bursts.** LD and ST split bursts at 4 KiB (`lanes_4k`), so no burst crosses
  `0x8000_0000` unless an allocation does.
- **The read bridge.** `sa_axi_cdc` passes 32-bit addresses.
- **The block design.** `kv260_bd.tcl` assigns each `m<i>_axi` only
  `[0, 0x8000_0000)` → `HPx_DDR_LOW` (`ddr_low_seg`).
- **M2a's RTL change.** One translation per master output, after the CDC or before
  it, with the 40-bit address going to the PS ports. The PS ports take 49 bits. The
  BD also has to assign `HPx_DDR_HIGH` to m0–m3.
- **The core stays as it is.** PicoRV32 keeps its map: `0x8000_0000` and up are the
  unit's registers, its local memory and its CSR window.

### 5.2 The runtime

- **Window check.** `sa_transport_board.c` checks that the window ends at or below
  `SA_BOARD_DDR_LIMIT` (2 GiB). It keeps one window, `mem` / `mem_phys` /
  `mem_size`.
- **`sa_context_phys`.** It returns a 32-bit address for any pointer in the window,
  without a length. Its callers:
  - the bindings (`sa_export_regs`, the RISC-V call);
  - the lists, the batch and the templates;
  - the RISC-V code and scratch (`sa_rv.c`), and the rvsched tables.
- **`sa_export_regs`.** It forms BASE as `phys + (uint32_t)add`, a 32-bit add
  without a range check. `sa_context_batch_copy` checks its source and destination
  with `sa_context_phys` only.
- **The arena.** It is one first-fit list over the window. A second pool needs a
  second list and the placement rule of §4. The IREE side can stay as it is: its
  allocations already arrive one per parameter.

## 6. D0-C: the bindings the core accesses

The compiler now records, per export, the bindings that its RISC-V code loads or
stores from the core itself. The loader checks them before it calls the code.

**The mask.** `coreAccessMask` (`SahwToRiscv.cpp`) computes a bit per binding:
- the raw Top-k's buffers, from `sa.moe.addresses`: the decode Top-k, and the
  prefill router with its grouping table;
- for every other export, the binding each `sahw.ldparam` reads. The base operand of
  a `sahw.ldparam` is defined only by a `sahw.base` op, which names the binding. An
  LDPARAM without a base counts as all the bindings.

**The file format.** `SATarget` writes the mask into word 28 of the export's
extension. It was 0 before, so older files read as "not known" and get no check.
`sadesc.py` reads it as `core_mask`.

**The check.** `sa_loader.c` runs it when the export's RISC-V code is called: an
`rv_only` export, or plan A with `SA_RV`. Each binding in the mask has to lie inside
the window and below the core's limit, `0x8000_0000`; otherwise the run stops
before the call with `FAILED_PRECONDITION`. The error names the export and the
binding. The check uses `sa_context_core_reachable`, which takes the binding's
length.

**The test hook.** `SA_CORE_LIMIT=<address>` lowers the limit. It stands in for a
high pool until there is one.

The descriptor path's LDPARAM goes through `sa_cmdfetch` on m0, not through the
core, so its bindings are not checked: a descriptor list reaches wherever the DMA
reaches. In the golden corpus:

| Exports | Count |
|---|---:|
| mask 0 | 1021 |
| mask `0b1` (the position binding) | 4304 |
| other non-zero masks | 364 |
| Top-k (all `0b111`) | 9 |

The recorded corpus changed in 4677 files, and only in the new word. Every other
byte is equal (the check compared each file with its copy from before the change).

**Verification**

| Check | Result |
|---|---|
| lit | 45 / 45 |
| golden | re-recorded; byte-equal outside the mask word |
| The 2-layer Granite (MR = 2), recompiled (`build/moe/granite/l2_d0c`), `test_moe_sim.py` with the 32-token prompt | A (decode), B (prefill) and C (plan A) byte-equal with the same bundle from the compiler before the change; B = A, C = A |
| The same with `SA_CORE_LIMIT=0x10001000` (4 KiB above the sim window's base) | refused before the first call, rv_only and plan A alike. For example: `sa: [0x19975ac0, +13312) is out of the core's reach ...; binding 0 of 'main$async_dispatch_22_topk_1x32xf32', which its RISC-V code accesses from the core` |

The test reported FAIL on the host model's correlation (below 0.99 with this
prompt). That check is report-only for Granite (`--host-reported`,
`moe_native_lowering_design.md` §24), and the device logits are byte-equal with the
earlier build's.

**The runtime's own buffers.** The rvsched tables, the RISC-V code and scratch, and
the lists carry the `ctl:*` owner tag (§1). The two-pool arena keeps them in the low
pool, so they need no check of their own.

## 7. D0-A: a pool in the high DDR

### 7.1 The board before the change (2027-01-02)

Measured with a read-only inspection (`build/d0a/d0a_inspect.sh`):

| Item | Measured |
|---|---|
| High DDR | `0x8_0000_0000`–`0x8_7FFF_FFFF`, System RAM. The kernel's early reservations sit at its top (`0x8_7B00_0000` and up); its start is free |
| Low pool | `accel@10000000`, reusable, 1536 MiB, held by `udmabuf0` from boot (dma-mask 32, sync-mode 2) |
| u-dma-buf | 5.5.0: `dma-mask`, `memory-region`, up to 8 devices |
| Global CMA | 128 MiB at `0x07c0_0000` (`cma=128M` after the boot script's `cma=1000M`) |
| IOMMU | the SMMU is on, but the u-dma-buf nodes have no `iommus`: a bus address is the physical one |
| MemAvailable | 1781 MB idle |
| Granite's prefill bundle run (`board_llm.py`, drop_caches first) | MemAvailable min 1620 MB; RSS of `python3` and `sa-llm-run` at most 158 MB. MemFree falls to 76 MB, but that is the irpa's page cache, which can be reclaimed |

### 7.2 The DTB

`boards/kv260/scripts/accel_mem_high_dtb.sh BASE SIZE` starts from the installed
`/boot/firmware/user-override.dtb` (or from `DTB_SRC`) and adds two nodes:
- a reusable `shared-dma-pool`, `accel_hi@<BASE>`;
- a u-dma-buf node `udmabuf-accel-hi` with `device-name = "udmabuf1"`,
  `dma-mask = <40>` and `sync-mode = <2>`, as the low pool's.

The installed DTB differs from the running tree only in `bootargs`, which U-Boot
rewrites at each boot. The previous DTB stays on the board as
`user-override.dtb.pre-d0a`, with a copy on the host in `build/d0a/`. The launcher
keeps `/dev/udmabuf0` (`SA_UDMABUF`), so the existing bundles do not see the new
pool.

### 7.3 256 MiB at `0x8_0000_0000`

- **Boot.** The kernel creates the pool ("created CMA memory pool at
  0x0000000800000000, size 256 MiB"), and `udmabuf1` takes it at the module's load:
  phys `0x8_0000_0000`, 268435456 bytes. The low pool is unchanged.
- **Memory.** MemAvailable falls by the pool's size, to 1523 MB idle.
- **CPU check** (`boards/kv260/scripts/accel_mem_high_check.py`, root): two patterns
  over all 256 MiB written through `/dev/udmabuf1` and read back, with 0 words
  different. A signature in three places of `udmabuf0` is unchanged after each
  pattern, so the high writes are not aliased onto the low pool from the ARM.
- **Regression.** Granite's prefill bundle (`llm`) passes, logits bit-exact in 5 / 5
  steps. MemAvailable min 1378 MB during the run, about 240 MB below the run without
  the pool. Logs: `build/d0a/256/`.

### 7.4 768 MiB at `0x8_0000_0000` (installed)

| Check | Result |
|---|---|
| Boot | pool and `udmabuf1` at `0x8_0000_0000`, 805306368 bytes; the low pool unchanged |
| MemAvailable, idle | 971 MB (1781 without the pool) |
| CPU check | both patterns over all 768 MiB, 0 words different; the low pool's signature unchanged. The script now works 64 MiB at a time: a whole-pool pattern would not fit in the memory left |
| Granite's prefill bundle (`llm`) | PASS, bit-exact in 5 / 5 steps; MemAvailable min 860 MB |
| llama.cpp on the board, Llama-3.2-1B (`board_llama_sa.sh llama`, `BUNDLE_TAG=v31`) | the L tests PASS (699 s); MemAvailable min 759 MB, RSS of `llama-server`, `sa-llm-run` and `python3` at most 273 MB |

vLLM runs on the host; the board then runs only `sa-llm-server`, which is smaller
than llama.cpp's server. So 768 MiB leaves Linux at least about 750 MB in every
use measured. Logs: `build/d0a/768/`.

D0-A is a Go at 768 MiB, the plan's first target. With §4's layout, Qwen3-1.7B
needs about 288 MiB high for one slot and 400 MiB for two, so 768 MiB leaves room
for a larger KV cache or for Qwen2.5-1.5B's margin. 1024 MiB would leave Linux
about 500 MB and is not needed.

The PL does not reach the new pool until the M2a overlay (D1 / D2). These checks
are the CPU side only.

## 8. D1: the M2a RTL and an index-carrying max

The next overlay carries two small RTL items, chosen by an area estimate against
the v3.1 overlay (105,597 LUTs, 90.2%; 99.86% of the CLBs; about 108k LUTs is where
this device stops placing): M2a, and an index-carrying max reduction in the fp VE
(the core's argmax scan, `riscv_backend_design.md` §7.1 and §7.3). H2, pipelined LD
and a page table did not fit beside them or are not needed yet.

### 8.1 M2a

- **RTL** (`sa_unit` parameter `MAW`, 32 by default). With `MAW = 40` the four
  DMA ports' addresses are mapped at the pins, after the clock crossing:
  DVA bit 31 set → `0x8_0000_0000 + DVA[30:0]`, else the DVA itself. This is
  wiring only. LD and ST split bursts at 4 KiB, so no burst crosses bit 31. The
  descriptor fetch and LDPARAM go out on m0 and are mapped the same way.
- **CAPS bit 30** says the unit has the segment.
- **Block design** (`build_bitstream.sh -hi_ddr 1`, suffix `_hi`): m0–m3 also get
  `HPx_DDR_HIGH` at `0x8_0000_0000` (2 GiB). PicoRV32 keeps only the low 2 GB.
  `-bd_only` shows the map: `HP1/HP3/HP2/HP0_DDR_LOW` at 0 and `_DDR_HIGH` at
  `0x08_0000_0000`, each 2 GiB.
- **Simulation** (`tb_sa_unit` `MAW` / `HI`, `make testd1`):
  - the memory slave maps every burst's PA back to a DVA and counts any wrong
    high bit;
  - with `HI = 1` the whole test memory sits at DVA `0x9000_0000` (PA
    `0x8_1000_0000`), so all the unit's tests (LD, ST, GEMV over four ports,
    descriptors, PCPI) run on the high path;
  - the board's configuration (D = 16, GEMV = 2, four ports behind `sa_axi_cdc`,
    MR = 2) passes at `MAW = 40`, low and high;
  - a wrong mapping (bit 34 for bit 35) fails, as a check of the check.

### 8.2 REDUCE ARGMAX

- **The operation** (`sa_vefp` / `sa_sched` parameter `ARGMAX`, CAPS bit 31,
  `-argmax 1`, suffix `_am`): REDUCE = 3, the MAX reduction with each value
  carrying its element number in the row. The number is `(g mod ROWLEN) * D + l`,
  as the VALID mask counts.
- **The row's output word**: lane 0 holds the maximum (the same bits as MAX);
  lanes 1.. hold the number of its first occurrence (uint32). The order is
  numpy's argmax over the masked row: a NaN above every number, and ties (+-0, two
  NaNs) go to the lower number.
- **Hardware.** Each reduction accumulator gets a 20-bit number (ROWLEN < 2^16
  groups), plus a counter of the row's groups. Along a lane the accumulator's
  number is always the lower one, so a strictly larger value replaces it. The
  lane tree also compares the numbers on ties. Both the sequenced and the batched
  modes have it.
- **Functional simulator**: `llm/sa_funcsim.py` `RED_ARGMAX`. It matches numpy's
  argmax in 200 random rows with NaN and +-0.
- **Simulation** (`gen_vefp_cases.py --argmax`: nine cases, among them I8 inputs
  with many ties across lanes, VALID and one-group rows): it passes at D = 8 / 16,
  NB = 0 / 6 / 16 and FL = D. A reversed tie rule fails 4 of them.
- **Use.** Plan B's block-max dispatch plus the core's scan (1.3–2.5 ms per step
  and row, §7.1 of the RISC-V backend) becomes one reduction and one word read.
  The compiler and `rt_fw` do not use it yet.

### 8.3 Area

Out of context, `sa_unit` with the board's parameters (synth + opt, no place):

| | LUTs | FFs | BRAM | DSP |
|---|---:|---:|---:|---:|
| v3.1 RTL | 103,885 | 66,431 | 136 | 606 |
| `MAW = 40`, `ARGMAX = 1` | 103,622 | 66,783 | 136 | 606 |

The LUT difference (−263) is synthesis noise. ARGMAX adds about 350 flip-flops:
the 16 numbers and the counter. The selection reuses the comparisons fmax already
makes. The estimate had been 0.6–1.1k LUTs.

### 8.4 The overlay

`build_bitstream.sh ... -pico_native 1 -pico_lmem 128 -hi_ddr 1 -argmax 1 -tag pcpi_rp`
(commit `b62bc90`): `d16_100mhz_w128_p6_gemv2_mr2_np4_m3hp0_rvhpc1_hp250_pn_lm128_hi_am_pcpi_rp`,
`picorv32.bit` `94e326e7fcbc2627`.

| | v3.1 (`..._lm128_pcpi_rp`) | D1 (`..._lm128_hi_am_pcpi_rp`) |
|---|---:|---:|
| LUTs | 105,597 (90.2%) | 105,425 (90.0%) |
| Flip-flops | 70,394 | 70,837 |
| CLBs | 99.86% | 99.59% |
| BRAM / URAM / DSP | 138 / 8 / 606 | 138 / 8 / 606 |
| Setup WNS / hold WHS | +0.123 / +0.010 ns | +0.289 / +0.010 ns |

- `report_cdc` has no critical.
- The `.hwh` maps `m0`–`m3` to both `HPx_DDR_LOW` and `HPx_DDR_HIGH`
  (`0x8_0000_0000`–`0x8_7FFF_FFFF`), with 40-bit addresses.
- The overlay takes no more area and closes with more slack.
- With both parameters off, the RTL is the v3.1 one: the segment and the index
  only change what the new DVAs (bit 31) and REDUCE 3 do.

### 8.5 On the board (2027-01-02)

Each v3.1 bundle was run on its own overlay, then a copy `<bundle>_d1` with only
`picorv32.bit` / `.hwh` replaced, one after the other. The copies hard-link the
large files. Modes `llm` (prefill and decode against the functional simulator)
and `rvsched` (plan B, the core's decode loop with the block-max dispatch):

| Bundle | Mode | v3.1 overlay | D1 overlay |
|---|---|---|---|
| SmolLM2 (`smollm2c_v31`) | llm | PASS, 17/17 bit-exact; prefill 721.9 ms, decode 28.0 ms | PASS, 17/17; 721.6 / 28.1 ms |
| | rvsched | PASS; 24.0 / 26.9 ms per step | PASS; 24.1 / 26.9 ms |
| Qwen3-0.6B (`qwen3c_v31`) | llm | PASS, 17/17; 1933.9 / 80.5 ms | PASS, 17/17; 1933.2 / 80.5 ms |
| | rvsched | PASS; 78.4 / 87.1 ms | PASS; 78.4 / 87.1 ms |
| Llama-3.2-1B (`llamac_v31`) | llm | PASS, 17/17; 2918.1 / 120.2 ms | PASS, 17/17; 2917.8 / 120.1 ms |
| | rvsched | PASS; 119.2 / 123.9 ms | PASS; 119.1 / 123.9 ms |
| Gemma-3-270M (`gemmac_v31`) | llm | PASS, 17/17; 654.4 / 37.3 ms | PASS, 17/17; 654.1 / 37.3 ms |
| | rvsched | PASS; 36.6 / 38.0 ms | PASS; 36.6 / 38.0 ms |
| Granite MoE prefill (`moe_g5_p16`) | llm | PASS, 5/5; 1212.9 / 56.5 ms | PASS, 5/5; 1212.4 / 56.6 ms |

- **rvsched columns**: 16 steps after a 40-token prompt / 256 tokens, the core's
  loop.
- **Result.** Every run is bit-exact against the simulator, so the two overlays
  give the same logits. Times agree within 0.1 ms. The new overlay can replace
  v3.1's.
- **Not covered yet.** The high pool (D2) and REDUCE 3 (the compiler and `rt_fw`)
  are still unused here.
- **Logs**: each bundle's `results/` (overlay `..._hi_am_pcpi_rp`), the summary
  `build/d1/regress.txt`.

## 9. D2: the runtime's two pools

### 9.1 Design

- **One span.** The transport maps the low window and the high window into one
  reserved range of the process: the high window at `mem + (DVA - mem_phys)`, the
  gap between them not mapped. So every `mem + (phys - mem_phys)` in the runtime
  (the rvsched emulation, R5, the sim's core calls) serves both pools unchanged.
  The transport gains `hi_phys` / `hi_size`. `sa_context_phys` accepts either
  window, and `sa_context_core_reachable` bounds the length by the window.
- **The arena.** It has two first-fit lists, with used and peak bytes for each.
  The placement follows §4:
  - an untagged (IREE) allocation of at least `SA_HIGH_MIN` bytes (default 4 MiB:
    the weights, the KV cache) goes high first;
  - everything else goes low first;
  - the runtime's own buffers (tagged `ctl:*`, templates, the core's code) only
    ever go low;
  - an untagged small allocation spills high only when the low pool is full. D0-C's
    check then refuses a binding the core's code reads.
- **Refusal.** The context refuses a high pool when the unit lacks CAPS bit 30
  (`SA_HIGH_POOL=0` ignores the pool).
- **The board** (`sa_transport_board.c`): `SA_BOARD_MEM_HI=<phys>:<bytes>` and
  `SA_BOARD_MEM_HI_DEV=/dev/udmabuf1`, physical `[0x8_0000_0000, 0x8_8000_0000)`,
  DVA `0x8000_0000 + offset`. It needs `SA_BOARD_MEM_DEV` for the low window.
  `board_launcher.py` passes the whole `udmabuf1` with `SA_BOARD_HIGH=1`.
- **The sim.** `sa_sim_server.py --hi-mb N` uses one sparse file for the low window,
  the gap and N MB at `0x8000_0000`. HELLO carries the second window, and the
  functional simulator refuses an access in the gap. The sim transport reports CAPS
  bits 30 and 31.
- `sa-llm-run` prints both pools' peaks.

### 9.2 On the sim

| Run | Result |
|---|---|
| SmolLM2 (`smollm2c_v31`), `--hi-mb 512` | high pool peak 49.6 MB (the allocations of 4 MiB and more); logits byte-equal with the low-only run (983,040 bytes) |
| the same, `SA_HIGH_MIN=1` (every IREE allocation high first) | high pool peak 153.9 of 155.6 MB; logits byte-equal |
| 2-layer Granite recompiled after D0-C (`build/moe/granite/l2_d0c`, the Top-k as the core's code, rv_only), `--hi-mb 256` | high pool peak 144.0 MB; logits byte-equal with the low-only run |
| the same, `SA_HIGH_MIN=1` | refused by the loader: a binding of the core's code at `0x89754c00` is out of the core's reach |

### 9.3 On the board (2027-01-02, the D1 overlay, the 768 MiB `udmabuf1`)

- **Setup.** The `_d1` bundle copies of §8.5 got the new aarch64 `sa-llm-run` and
  `board_launcher.py`. Each ran `llm` three times: without the pool, with
  `SA_BOARD_HIGH=1`, and with `SA_BOARD_HIGH=1 SA_HIGH_MIN=1`.
- **Results**, all bit-exact against the simulator:

| Bundle | no pool | high pool | everything high first |
|---|---|---|---|
| SmolLM2 | PASS 17/17; 721.5 / 28.1 ms | PASS 17/17; 721.7 / 28.0 ms | PASS 17/17; 714.3 / 27.3 ms |
| Qwen3-0.6B | PASS 17/17; 1935.8 / 80.5 ms | PASS 17/17; 1933.5 / 80.6 ms | PASS 17/17; 1927.1 / 79.9 ms |
| Llama-3.2-1B | PASS 17/17; 2919.0 / 120.1 ms | PASS 17/17; 2918.1 / 120.1 ms | PASS 17/17; 2914.6 / 119.7 ms |
| Gemma-3-270M | PASS 17/17; 655.2 / 37.2 ms | PASS 17/17; 655.1 / 37.2 ms | PASS 17/17; 650.8 / 36.8 ms |
| Granite MoE prefill (`moe_g5_p16`) | PASS 5/5; 1216.2 / 56.5 ms | PASS 5/5; 1214.1 / 56.6 ms | fails: LD shape error in decode (below) |

- **The high pool's share.** Llama's allocation trace on the board: with the pool
  the high pool is full (peak 767.5 MB, the low one 452 MB). So the GEMV reads
  768 MB of weights over the four ports from the high DDR, bit-exact and at the same
  speed.
- **Everything high.** This puts the KV cache and the transients high too, so the
  STs write the high DDR. It runs up to 1% faster; the reason was not looked into.
- **Refused without CAPS bit 30.** A SmolLM2 copy on v3.1's overlay with
  `SA_BOARD_HIGH=1` is refused at open: the unit does not map DVA bit 31
  (CAPS bit 30).
- **Granite, everything high.** The bundle was compiled at `bdc440b`, before D0-C,
  so its exports carry no core-access mask (0: unknown, not checked). With
  `SA_HIGH_MIN=1` a decode transient that the Top-k code on the core reads landed
  high (DVA `0xAFFD9E40`). There the core's loads reach its own register window
  instead, the expert numbers come out wrong, and a later LD fails its shape check.
  The sim shows the same model recompiled with masks being refused cleanly (§9.2).
  With the default threshold the transients stay low, and the old bundle passes.
  Bundles compiled before D0-C should keep the default.
- **Logs**: `build/d2/board/`, the bundles' `results/`, and the traces in
  `build/d2/`.

## 10. D3: Qwen3-1.7B on the board

### 10.1 The model

- **Checkpoint.** `Qwen/Qwen3-1.7B` at revision `70d244cc86cc`
  (`build/llm_cache/Qwen3-1.7B/REVISION`).
- **Quantization.** `compiler/frontend/llmc_w8a8.py` with 0.6B's recipe (SmoothQuant
  0.8 + GPTQ W8A8, lm_head not quantized by it, 256 WikiText-2 samples of 512
  tokens), in 1653 s on the host.
- **Export and compile.** `test_hf_generic.py --quant --rope --attn --prefill 16
  --max-len 2048 --kv-channel k --kv-calib ...:2048`, the compile defaults
  (fusions, generalization, packed K), `--mb 1536 --hi-mb 768`. The export took
  314 s. `sa_packed.irpa` is 1810 MiB: the model does not fit the 1536 MiB low pool.
- **The bundle tools.**
  - `test_hf_generic.py --hi-mb N` runs the sim with the second pool.
  - A bundle above 1536 MiB gets a low window of 1536 MB and `board_env.txt`
    (`SA_BOARD_HIGH=1`), which `board_llm.py` applies before the launch.
  - `check_bundle_aarch64.sh` gives its sim the 768 MiB high pool.

### 10.2 On the sim

| Check | Result |
|---|---|
| 9 decode steps vs the torch W8A8 model | argmax 9/9, min corr 0.9956, every dispatch on the accelerator |
| teacher forcing, 40 positions | top-1 agreement with HF fp32 36/40, mean corr 0.9815 (torch W8A8: 34/40, 0.9819) |
| prefill M = 16, 40-token prompt | bit-exact with decode only in 5/5 rows, tokens identical |
| aarch64 `sa-llm-run` under qemu | 3/3 rows bit-exact |

### 10.3 On the board (2027-01-02, the D1 overlay, bundle `build/deploy_hfgen_qwen17bc_d3`)

| Run | Result |
|---|---|
| `board_run.py llm` (40-token prompt, 16 decode steps) | PASS, 17/17 steps bit-exact with the sim; prefill 4306.7 ms (3 chunks, the first includes loading), decode 169.1 ms per step (5.91 tok/s) |
| device memory | peak 1821.3 MB: low 1056.7 MB, high 764.5 of 768 MB (55 weight tensors high, 88 low) |
| `board_profile.py 48 --prompt 16` | 164.5 ms of device time per decode step (568 dispatches); gate/up 60.0 ms, down 30.4 ms, lm_head 26.7 ms |
| `board_generate.py --prompt "The capital of France is"` | "Paris. The capital of Italy is Rome. The capital of Spain is Madrid. ..."; 168.6 ms per step; first token after 123.9 s (loading 1.9 GB from the SD card) |

- **Teacher forcing** (`board_quality.py prep --tokens 4096 --window 2048 --k 64`,
  `board_teacher.py` through decode, the module has no prefill_all). Two windows of
  2048 WikiText-2 test tokens took 1256 s, 198.3 ms per step on average over
  T = 1..2048:

| | Qwen3-1.7B (board) | Qwen3-0.6B (board, §8.22 of the compiler plan) |
|---|---:|---:|
| PPL, device | 14.302 | 18.58 |
| PPL, fp32 reference | 15.120 | 18.77 |
| top-1 agreement with fp32 | 90.4% | 88.4% |
| KL(fp32 ‖ device), top 64 | 0.0600 (97.2% of the mass) | 0.055 |

  The device's PPL is below fp32's, as with 0.6B. The W8A8 calibration (SmoothQuant,
  GPTQ) and the KV scales both use WikiText-2 train, so the quantized model is fitted
  a little to the evaluation's domain. It is not better than fp32 in general. Top-1
  and KL measure the distance to fp32: 1.7B is as close to its fp32 as 0.6B is.
- **Bandwidth.** The decode streams 1810 MiB per step in 164.5 ms of device time,
  about 11 GB/s, with 765 MB of the weights in the high DDR. Qwen3-0.6B does
  8.5 GiB/s (681 MiB, 80.5 ms) and Llama-3.2-1B 10.1. The 1.7B decode costs 2.1×
  the 0.6B's for 2.66× the bytes.
- **`SA_ALLOC_TRACE` slows the runtime.** The trace writes one line per binding per
  dispatch. With it on, the same run took 370 ms per step. Do not time runs with
  the trace on.
- **Capacity.** The board now runs a model of 1821 MB of device memory, beyond the
  1536 MiB pool of v3.1. With T = 2048 one slot's KV cache is 112 MiB of that.
  About 480 MB of the two pools stay free.

### 10.4 Serving (2027-01-02)

- **Setup.**
  - The bundle is renamed `deploy_hfgen_qwen17bc_d3`, so the serving scripts find
    it with `BUNDLE_TAG=d3` and the model name `qwen17b`.
  - `board_launcher.py` applies the bundle's `board_env.txt` itself. So every
    launch through the bundle's launcher (the tests, `sa-llm-server`, llama-server)
    gets the high pool. This replaces the copy in `board_llm.py`.
  - `stage_manifest.py write` adds the manifest, with window 1536 MB.
  - `convert_hf_to_gguf.py --vocab-only` makes `build/gguf_vocab/Qwen3-1.7B-W8A8.gguf`.
    `check_vocab.py` finds 6/6 probes equal and a vocab of 151936, equal to the
    logits' width.
  - The board's `remote/` and `llama_sa/` directories get the aarch64 `sa-llm-server`,
    `libsa_llm_remote.so` and `libsa_llm.so` with D2. The old copies are in
    `prev_0102/`.

| Test (board) | Result |
|---|---|
| `board_remote.sh qwen17b`: R1 (the E group through `sa-llm-server`) | PASS, 448 s (prefill chunks, truncation, two sequences in turn, beyond n_ctx, cancellation, an injected device error and reset, no leak over 8 cycles) |
| the same: R2–R8 (timeouts, cancellation, cut connections, a second client, protocol versions, a hung list → DEVICE_LOST and a new server) | PASS, 372 s |
| `board_llama_sa.sh qwen17b` (llama-server on the engine): L1–L9 | 12/12 PASS; greedy tokens equal to `sa-llm-run`, KV reuse over turns, two requests queued, grammar / JSON schema, the context limit, a device error survived, streamed chat |
| llama-server decode | 176.4 ms per token (5.67 tok/s) |
| `board_vllm_sa.sh qwen17b` (vLLM on the host, `sa-llm-server` on the board behind an SSH tunnel): V1–V9 | 15/15 PASS; greedy equal to the engine, logprobs within 4.1e-7 of the engine's logits, two requests queued, cancellation, streaming, stop strings, EOS, seeds, JSON schema, refusals; after a device error the request is computed again; after a hung device the server is launched again and vLLM reconnects (150 s, most of it reloading 1.9 GB) |

Logs: `build/d3/serving/`, `build/vllm_sa/board_qwen17b_d3`.

## 11. Next

- Loading: 124 s for 1.9 GB of parameters from the SD card.
- The Granite bundle recompiled with the current compiler (masks), to see the
  refusal on the board as on the sim.
- REDUCE ARGMAX in the compiler and `rt_fw` (plan B's argmax).
- A board run of the same traces (`SA_ALLOC_TRACE` with the aarch64 `sa-llm-run`)
  once the board is reachable. It should match §2.
