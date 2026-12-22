# Kria KV260 overlay (docs/kv260_upgrade_plan.md)

The PicoRV32 + systolic-array overlay on the Kria KV260 (K26 SOM,
`xck26-sfvc784-2LV-c`, Vivado 2024.1). K1a: the PYNQ-Z1 L2 accelerator
unchanged (D = 8, 128 KB per SPAD, 256 KB ACC, one 64-bit DMA port, 50 MHz);
the plan's later stages change one thing at a time (K1b 100 MHz, K1c D = 16).
K1a and K1b are accepted on the board (2026-10-08, tokens identical to the
PYNQ-Z1 baselines; results below).

```sh
boards/kv260/scripts/build_bitstream.sh -jobs 2 -vefp_nb 0     # K1a: D = 8, 50 MHz (~25 min)
boards/kv260/scripts/build_bitstream.sh -jobs 2 -vefp_nb 0 -sa_mhz 100     # K1b
boards/kv260/scripts/build_bitstream.sh -jobs 2 -vefp_nb 0 -sa_d 16 -sa_mhz 100   # K1c
boards/kv260/scripts/build_bitstream.sh -jobs 2 -vefp_nb 0 -sa_d 16 -sa_mhz 100 -dma_w 128   # K2a-1: 128-bit DMA (d16_100mhz_w128)
boards/kv260/scripts/build_bitstream.sh -jobs 2 -sa_d 16 -sa_mhz 100 -dma_w 128   # + P6 batched SFU (d16_100mhz_w128_p6)
boards/kv260/scripts/build_bitstream.sh -jobs 2 -sa_d 16 -sa_mhz 100 -dma_w 128 -tag red   # + batched REDUCE (d16_100mhz_w128_p6_red; -tag only renames the config)
boards/kv260/scripts/build_bitstream.sh -jobs 1 -sa_d 16 -sa_mhz 100 -dma_w 128 -gemv 1   # + K2b GEMV unit, one port (d16_100mhz_w128_p6_gemv)
boards/kv260/scripts/build_bitstream.sh -jobs 1 -sa_d 16 -sa_mhz 100 -dma_w 128 -gemv 1 -nports 2   # K2b: two DMA ports, m1 on HP3 (d16_100mhz_w128_p6_gemv_np2; -m1_hp 2: HP2, suffix _hp2)
boards/kv260/scripts/build_bitstream.sh -jobs 1 -sa_d 16 -sa_mhz 100 -dma_w 128 -gemv 1 -nports 4   # G5: four DMA ports, m2 HP2, m3 HPC0 (d16_100mhz_w128_p6_gemv_np4; -m3_port hp0: m3 on HP0, PicoRV32 on HPC0, suffix _m3hp0)
boards/kv260/scripts/build_bitstream.sh -bd_only                # block design + address map only (minutes)
boards/kv260/scripts/build_bitstream.sh -jobs 2 -synth_only     # stop after synthesis (~9 min)
```

Outputs per configuration in `boards/kv260/build/output/d<D>_<MHz>mhz/` (K1a
`d8_50mhz`, K1b `d8_100mhz`, K1c `d16_100mhz`; the Vivado project in
`build/picorv32_kv260_<config>`, the log `build/vivado_<config>.log`):
`picorv32.bit` / `picorv32.hwh` (same basename for PYNQ), `build_info.txt`
(configuration, commit, date, WNS / WHS), `timing_summary.rpt`,
`utilization.rpt`, `clocks.rpt`, `check_timing.rpt`, `address_map.txt`,
`post_synth.dcp`, `post_route.dcp`.

## Board (K0, 2026-10-07)

| | |
|---|---|
| Image | Ubuntu 22.04.4 LTS (Ubuntu for Kria), kernel 5.15.0-1027-xilinx-zynqmp |
| Boot firmware | K26-BootFW-01.02 (XilinxSom_QspiImage-k26-v2.1), U-Boot 2023.01; image A / B identical |
| DDR | low `0x0000_0000`-`0x7FEF_FFFF`, high `0x8_0000_0000`-`0x8_7FFF_FFFF` |
| CMA | 1000 MiB at `0x3780_0000` (`cma=1000M`), entirely in the low 2 GB: the accelerator's windows are allocated there (the runtime checks the window ends at or below 2 GB) |
| PL at boot | the `k26-starter-kits` app is loaded; it must be unloaded (`xmutil unloadapp`) before an overlay: the driver (`kria_unload_app`) and `ddr_test.py` do it |
| Network | MAC 00:0a:35:2a:df:b8, 192.168.0.121 (DHCP) |

PYNQ (Kria-PYNQ, which installs the PYNQ venv and XRT setup under
`/etc/profile.d/`) is needed by the driver; Vivado 2024.1 builds the overlay.

## Builds

| Build | Date | LUT | FF | DSP | BRAM36 | URAM | Setup WNS / hold WHS | Notes |
|---|---|---|---|---|---|---|---|---|
| K1a, first build: D = 8, 50 MHz (`-jobs 2`) | 2026-10-04 | 40,351 (34.5%) | 31,576 (13.5%) | 115 (9.2%) | 130 / 144 (90.3%) | 0 / 64 | +9.050 / +0.010 ns | before the LDPARAM register stage; no unclocked or unconstrained endpoints (`check_timing`); one clock `clk_pl_0` (20 ns) |
| **K1a: D = 8, 50 MHz** (`output/d8_50mhz`, commit `0b9c414`) | 2026-10-04 | 40,257 (34.4%) | | 115 | 130 / 144 | 0 / 64 | +7.800 / +0.010 ns | with the LDPARAM stage; the overlay for K1a's board tests |
| **K1b: D = 8, 100 MHz** (`output/d8_100mhz`, LDPARAM fix `b4bd8a6`) | 2026-10-04 | 40,275 (34.4%) | 31,550 (13.5%) | 115 | 130 / 144 | 0 / 64 | +1.171 / +0.010 ns | `clk_pl_0` 10 ns; worst path LD `q_lane` -> DSP -> ACC BRAM write enable (7.8 ns, 13 levels): about 113 MHz |
| **K1c: D = 16, 100 MHz** (`output/d16_100mhz`, commit `4bd8389`) | 2026-10-08 | 74,951 (64.0%) | 59,944 (25.6%) | 347 (27.8%) | 130 / 144 | 0 / 64 | +0.630 / +0.011 ns | every PE column on DSPs (`DSP_COLS = D`: 256 for the array); the fp VE at FL = 8; worst path LD `q_rp` -> DSP -> ACC BRAM write enable (8.4 ns, 12 levels) |
| **K2a-1: 128-bit DMA** (`output/d16_100mhz_w128`, commit `094d535`) | 2026-10-08 | 75,503 (64.5%) | 60,270 | 347 | 130 / 144 | 0 / 64 | +0.311 / +0.010 ns | |
| **P6: batched SFU** (`output/d16_100mhz_w128_p6`, commit `2f13840`) | 2026-10-09 | 84,468 (72.1%) | 61,283 | 347 | 130 / 144 | 0 / 64 | +0.113 / +0.011 ns | `sa_vefp` LUTRAM register file, `VEFP_NB = 8` |
| **+ batched REDUCE** (`output/d16_100mhz_w128_p6_red`, commit `b10da84`) | 2026-10-09 | 88,250 (75.4%) | 60,823 | 347 | 130 / 144 | 0 / 64 | +0.123 / +0.010 ns | the EX-path overlay the GEMV ones are compared with |
| **K2b: GEMV, one port** (`output/d16_100mhz_w128_p6_gemv`, commit `17efed9`) | 2026-10-09 | 92,329 (78.8%) | 61,566 | 349 | 132 / 144 | 0 / 64 | +0.274 / +0.010 ns | `sa_gemv` (16 int8 MACs per port, x buffer) |
| **K2b: GEMV, two ports** (`output/d16_100mhz_w128_p6_gemv_np2`, commit `3127e6a`) | 2026-10-10 | 96,294 (82.2%) | 63,675 | 349 | 134 / 144 | 0 / 64 | +0.138 / +0.010 ns | m1 on HP3; the first build failed (-0.576 ns: PS RVALID -> R-side port arbitration -> `lw_word` DSP -> ACC address), fixed by a per-port R skid buffer in `sa_ld` |
| **G5: GEMV, four ports** (`output/d16_100mhz_w128_p6_gemv_np4`, RTL `8855c70`) | 2026-10-10 | 101,878 (87.0%) | 67,688 | 349 | 138 / 144 | 0 / 64 | +0.168 / +0.010 ns | m2 on HP2, m3 on HPC0; the local write and the GEMV lane sum registered (more than 2 ports); worst path the RISC-V reset fanout into the array; bwtest GEMV 57.95 B/cycle |
| **§1.5 stage 2: PicoRV32 on HPC1** (`output/d16_100mhz_w128_p6_gemv_np4_m3hp0_rvhpc1_pcpi`, commit `f9e205f`) | 2026-12-21 | 102,008 (87.1%) | 67,771 | 349 | 138 / 144 | 0 / 64 | +0.021 / +0.010 ns | `-m3_port hp0 -pico_port hpc1`: the DMA on HP0-3; dense decode unchanged, Granite's Top-k +3.9% (code fetch through the CCI); `docs/future_work.md` §1.5 |
| **§1.5 stage 3: 250 MHz read bridge** (`output/d16_100mhz_w128_p6_gemv_np4_m3hp0_rvhpc1_hp250_pcpi`) | 2026-12-22 | 103,153 (88.1%) | 70,120 | 349 | 138 / 144 | 0 / 64 | +0.714 / +0.010 ns | `-hp_mhz 250`: m0-m3 on `pl_clk1` through `sa_axi_cdc`; bwtest GEMV 57.84 B/cycle, decode unchanged |
| **§1.5 stage 4: GEMV 128 B/cycle** (`output/d16_100mhz_w128_p6_gemv2_np4_m3hp0_rvhpc1_hp250_pcpi`) | 2026-12-22 | 109,986 (93.9%) | 73,486 | 349 | 138 / 144 | 0 / 64 | +0.142 / +0.010 ns | `-gemv 2`: two beats per port and cycle; bwtest GEMV 103.86 B/cycle; decode ×1.36 (SmolLM2) to ×1.80 (Llama), bit-exact; the GEMV multipliers are in LUTs |
| **§1.5 stage 4, multipliers in DSPs** (`output/d16_100mhz_w128_p6_gemv2_np4_m3hp0_rvhpc1_hp250_pcpi_dsp`) | 2026-12-22 | 101,593 (86.7%) | 69,173 | 477 | 138 / 144 | 0 / 64 | +0.011 / +0.010 ns | `sa_gemv_mul` (USE_DSP); the bridge's CDC findings fixed (`report_cdc` no critical); decode and logits the same as the LUT version |
| **§1.5 stage 4, the two-beat R FIFO as two FIFOs** (`output/d16_100mhz_w128_p6_gemv2_np4_m3hp0_rvhpc1_hp250_pcpi_fifo2`) | 2026-12-22 | 100,415 (85.7%) | 69,290 | 477 | 138 / 144 | 0 / 64 | +0.474 / +0.011 ns | `sa_afifo2` (each Gray pointer one step per cycle); `report_cdc` no critical; logits bit-exact, decode the same; the stage-4 overlay of record |

K1a: the worst setup path (10.5 ns data path, 14 levels including a DSP
multiplier) runs from the DMA port's read data (`PS8_i/SAXIGP3RCLK`, HP1)
to the descriptor fetch unit's `fetch/param_reg`, so about 90-95 MHz is the
limit as built: K1b (100 MHz) needs a register stage on that path - done
(`sa_cmdfetch.v`: the word is registered on the last beat, multiplied the
cycle after; `tb_sa_unit` passes at D = 8 / 16). The next paths of the K1a
routing (20 ns target, so not pushed): VE TRANSPOSE address (`tr_word0`, a
DSP) -> ACC BRAM address / write enable (9.5-10.1 ns, 11 levels), LD
`q_rp` -> ACC BRAM address (~10.1 ns, 13 levels), the RISC-V reset -> EX
`bsr_reg` synchronous resets (~10.2 ns, high fanout); K1b's 100 MHz build
will show whether the tool closes them, K2a's 200-250 MHz needs stages there. BRAM is
at 90%: SPAD / ACC growth (K3, D = 32's wider words) goes to URAM.

Memory: the build runs in one Vivado process (global IP synthesis, in-process
synth / place / route) inside a systemd scope with MemoryMax = 12G; the
project-mode out-of-context runs reloaded the UltraScale+ device data per IP
run and systemd-oomd killed the terminal / the build on this 15 GB machine.
`-synth_only -jobs 2`: peak RSS 11.9 GB (with the mapped device data), at
least 3.1 GB left.

## Block design (`scripts/kv260_bd.tcl`)

The PL of the Z1 design (`RISCV-on-PYNQ-Z1/scripts/pico_bit.tcl` on the
`pynq-z1` branch): the same PicoRV32 hierarchy (`scripts/pico_processor.tcl`,
IP `rtl/ip`) and
`sa_unit` (`rtl/sysarray`) on the Zynq UltraScale+ PS (board preset of
`kv260_som` for DDR4 and MIO).

| | KV260 | PYNQ-Z1 |
|---|---|---|
| ARM -> PL | `M_AXI_HPM0_FPD` (32-bit) | `M_AXI_GP0` |
| PicoRV32 -> DDR (rings) | `S_AXI_HP0_FPD` (64-bit, AXI4) | `S_AXI_HP0` |
| accelerator DMA | `S_AXI_HP1_FPD` (`-dma_w` bits, AXI4, direct) | `S_AXI_HP2` via an AXI4 -> AXI3 converter |
| second DMA port (`-nports 2`, K2b) | `S_AXI_HP3_FPD` (`-m1_hp 2`: HP2; HP1 and HP2 share the DDR controller's S4 port, HP3 has S5) | - |
| DMA ports 2, 3 (`-nports 4`, G5) | m2 `S_AXI_HP2_FPD`, m3 `S_AXI_HPC0_FPD` (through the CCI, used non-coherently); `-m3_port hp0`: m3 on `S_AXI_HP0_FPD`, PicoRV32 on `S_AXI_HPC0_FPD` | - |
| PL clock | `pl_clk0` = `-sa_mhz`, the only clock | FCLK0 50 MHz + clk_wiz 50 MHz |
| RISC-V reset | EMIO GPIO[0] (1 = hold) | EMIO GPIO[0] |
| interrupts | axi_intc -> `pl_ps_irq0` (In0 PicoRV32 trap, In1 `matmul_0/notify_irq`) | axi_intc -> IRQ_F2P |
| PL I/O | none | unused LED / button / Arduino / PMOD ports |

## Address map (`build/output/<config>/address_map.txt`)

| Master | Slave | Address | Range |
|---|---|---|---|
| ARM (`zynq_ultra_ps_e_0/Data`) | program BRAM (`psBramController`), mailbox at +0x1F00, perf area at +0x1E00 | `0xA001_0000` | 8 KB |
| ARM | interrupt controller | `0xA002_0000` | 64 KB |
| PicoRV32 | DDR (HP0, low 2 GB, identity-mapped) | `0x0000_0000` | 2 GB |
| PicoRV32 | accelerator CSRs | `0x8000_0000` | 4 KB |
| PicoRV32 | program BRAM (reset vector) | `0xC000_0000` | 8 KB |
| accelerator DMA | DDR (HP1, low 2 GB, identity-mapped) | `0x0000_0000` | 2 GB |
| accelerator DMA port 1 (`-nports 2`) | DDR (HP3 / HP2, low 2 GB, identity-mapped) | `0x0000_0000` | 2 GB |

The RISC-V / accelerator side is the Z1's (firmware unchanged); on the ARM
side only the window moves (Z1: BRAM at `0x4001_0000`, so the driver's
`BRAM_ARM_BASE` becomes `0xA001_0000`, `SA_BOARD_MBOX` `0xA001_1F00`).
DDR buffers for the accelerator must be in the low 2 GB
(docs/kv260_upgrade_plan.md §2.4; the runtime checks it).

## Board tests

The driver (`driver/pynq_matmul.py` `overlay_info`) reads the board, D, the
ARM-side BRAM address and the accelerator clock from the `.hwh`, so the
launcher, `bwtest` and the LLM tests need no board switch. The deploy
scripts default to `SA_BOARD=kv260` (`compiler/scripts/board_env.sh`: the aarch64
runtime and the overlay of `build/output/$SA_KV260_CONFIG`, default
`d8_100mhz`, or `SA_BIT_DIR`; the frozen Z1's bundles: `pynq-z1` branch); the whole
regression of the Z1 freeze:

```sh
compiler/scripts/deploy_z1_freeze.sh                     # K1b (d8_100mhz) -> build/deploy_kv260_d8_100mhz
SA_KV260_CONFIG=d8_50mhz compiler/scripts/deploy_z1_freeze.sh    # K1a -> build/deploy_kv260_d8_50mhz
SA_KV260_CONFIG=d16_100mhz compiler/scripts/deploy_z1_freeze.sh  # K1c (D = 16: compiled with --iree-sa-d=16)
scp -r build/deploy_kv260_d8_100mhz <user>@<kv260>:~/kv260_d8_100mhz
# on the board: cd ~/kv260_d8_100mhz && sudo ./run_board.sh
# back: results/ -> build/deploy_kv260_d8_100mhz/results
$SA_PY compiler/tests/compare_z1_baselines.py build/deploy_kv260_d8_100mhz/results
```

and compare `results/` with `tests/baselines/pynq-z1/` (K1a: the token files
must match). Checked without the board: the aarch64 `sa-llm-run` of a KV260
bundle under qemu with the ring emulator at the KV260's addresses
(`sa_board_emu.py --mbox 0xA0011F00 --base 0x7C000000`): stories15M 22/22
logits rows bit-exact.

## K1a on the board (2026-10-08): passed

All K1a steps pass on the board with the `d8_50mhz` overlay (`REGRESSION
PASS`), and `compiler/tests/compare_z1_baselines.py` finds every run's tokens
identical to the PYNQ-Z1 baselines. Device cycles within 0.03% of the Z1
(same accelerator, clock and DMA width); wall time 1-4% faster (the A53
host): stories15M 18.27 tok/s (Z1 17.62), SmolLM2 qhf 2.27 tok/s (Z1 2.22),
generic 1.88 tok/s (Z1 1.87); DMA 397 MB/s.

Board setup the tests need (each boot, until K5-M M1 below made the window a
device-tree pool loaded at boot; since then only `run_board.sh`):

```sh
# u-dma-buf (https://github.com/ikwzm/udmabuf, built on the board with the kernel headers):
# the runtime's window, since /dev/mem refuses RAM (CONFIG_STRICT_DEVMEM=y)
sudo insmod ~/udmabuf/u-dma-buf.ko udmabuf0=536870912     # 512 MB in CMA (0x37f00000 here)
cd ~/kv260 && sudo ./run_board.sh                          # the PYNQ venv; xmutil unloadapp by the driver
```

## K1b on the board (2026-10-08): passed

The same regression with the `d8_100mhz` overlay: `REGRESSION PASS`, every
run's tokens identical to the PYNQ-Z1 baselines. Wall time per decode step
halves (the device time dominates; the A53 host adds little):

| Run | Z1 (50 MHz) | K1a (50 MHz) | **K1b (100 MHz)** | K1b device cycles / Z1 |
|---|---|---|---|---|
| stories15M decode (c3) | 17.62 tok/s | 18.27 | **35.44** | |
| stories15M prefill + decode | 17.41 | 18.06 | **34.84** | 2,719,808 / 2,709,281 (+0.39%) |
| SmolLM2 qhf decode (c55) | 2.22 | 2.27 | **4.43** | |
| SmolLM2 qhf prefill + decode | 2.17 | 2.22 | **4.30** | 22,272,216 / 22,220,320 (+0.23%) |
| SmolLM2 generic (hfgen) | 1.87 | 1.88 | **3.73** | 26,729,622 / 26,671,269 (+0.22%) |

DMA (`bwtest`): contiguous LD / ST 794 MB/s (99.2% of 8 B/cycle), LD + ST
concurrently 1574 MB/s. The DDR latency is fixed in ns, so it costs twice
the cycles at 100 MHz: 1-beat bursts drop from 47.7% to 38.0% of 8 B/cycle,
and the LLM runs take 0.2-0.4% more cycles than at 50 MHz.

## K1c on the board (2026-10-08): passed

The regression with the `d16_100mhz` overlay (D = 16): every LLM test
(`c1`, `c3`, `c55`, `c6p_stories`, `c6p_smollm2`, `hfgen`) is bit-exact with
the D = 16 sim; `ddr`, `bwtest` and `desc` pass. Tokens vs the Z1 baselines:
`c3` and `hfgen` identical, the others differ from token 16-22 on (the fp32
reductions group by D lanes; expected). The `gemm` and `vector` demos failed
on D = 8-only shapes (fixed in `6658deb`, which skips them); rerun on the
board, `fwdemo` passes. GEMM 256x256x256: 202.6 MAC/cycle (79% of the 256
peak; K1b 58.9).

| Run | K1b (D = 8) | **K1c (D = 16)** |
|---|---|---|
| stories15M decode (c3) | 35.44 tok/s | **39.36** |
| SmolLM2 qhf decode (c55) | 4.43 | **4.77** |
| SmolLM2 qhf prefill (M = D) | 14.04 | **22.22** |
| SmolLM2 generic decode (hfgen) | 3.73 | **4.39** |
| SmolLM2 generic prefill | 6.84 (M = 8) | **10.04** (M = 16; 4.17 with M = 8) |

Decode gains are small: the array consumes D bytes of weights per cycle but
the read path is still 8 B/cycle (K2a). The generic path's prefill first ran
slower (4.17): its M = 8 export missed the prefill micro-kernel (rows must be
a multiple of D) and fell back to one GEMV per row (8x the EX steps);
`564a0de` exports M = D (10.04 on the board, bit-exact). The rest is its
gate / up matmul's fused SwiGLU epilogue on the fp VE / SFU (30% of the
prefill), which the qhf path does not have (22.2).

## K2a-1: 128-bit DMA (passed)

`d16_100mhz_w128` (D = 16, 100 MHz, `-dma_w 128`): setup WNS +0.311 ns,
LUT 64.5% (+552 vs K1c). The regression passes, every LLM test bit-exact with
the sim and the same tokens as K1c. `bwtest`: contiguous LD / ST 15.6-15.8
B/cycle (1.57 GB/s, 98% of the 128-bit limit; K1c 7.9), LD + ST concurrently
31.0.

| Run (tok/s) | K1c | **K2a-1** |
|---|---|---|
| stories15M decode (c3) | 39.36 | **61.72** |
| SmolLM2 qhf decode (c55) | 4.77 | **7.98** |
| SmolLM2 qhf prefill (M = D) | 22.22 | **27.17** |
| SmolLM2 generic decode (hfgen) | 4.38 | **6.89** |
| SmolLM2 generic prefill | 10.04 | **11.21** |
| GEMM 256³ (MAC/cycle) | 202.6 | **216.0** |

## K2b: streaming GEMV, two DMA ports (passed)

Decode matvecs stream their weights from DMA straight into a GEMV unit (LD
mode GEMV, `rtl/sysarray/sa_gemv.v`, docs/k2b_gemv_design.md): 16 int8 MACs
per read port, no SPAD. The staging picks the compiler's
`--iree-sa-gemv-ports` from the configuration's name (`_gemv` -> 1,
`_gemv_np2` -> 2, `_gemv_np4` -> 4; build directories `_gemv` / `_gemv2` / `_gemv4`); the runtime refuses a
GEMV executable on an overlay without the unit (CAPS bit 25, reported by
rt_fw at mailbox `0xD0`). Prefill and attention stay on the array.

`bwtest` GEMV 64 KB: one port 15.64 B/cycle, two ports **30.55 B/cycle**
(95.5% of 32). Regression passes on both overlays; every LLM test is
bit-exact with the sim and gives the EX path's tokens.

| Decode (tok/s, board) | EX path (`p6_red`) | GEMV, two ports | GEMV, four ports |
|---|---|---|---|
| Qwen3-0.6B (c6p_qwen3) | 2.22 | 3.98 (x1.80) | **6.28** (x2.83) |
| SmolLM2-135M (c6p) | 7.71 | 12.58 (x1.63) | **17.04** (x2.21) |
| SmolLM2 generic (hfgen) | 7.62 | 12.73 (x1.67) | **17.19** (x2.25) |
| stories15M (c6p) | 61.9 | 100.8 (x1.63) | **131.65** (x2.13) |

Prefill is unchanged (Qwen3 15.45 -> 15.76 -> 15.90 tok/s).

G5, four ports (`d16_100mhz_w128_p6_gemv_np4`, m2 on HP2, m3 on HPC0): the
regression passes with the EX-path executables (tokens of `p6_red`); `bwtest`
GEMV 64 KB **57.95 B/cycle** (90.5% of 64: the same ~100-cycle command overhead
on half the transfer time, so close to 64 B/cycle in the steady state; no
bottleneck from HPC0 through the CCI or from HP1 / HP2 sharing S4). With the
four-port GEMV executables (table above) the regression passes, logits are
bit-exact with the sim and tokens match. Below the model (Qwen3 x3.15): per
decode step a fixed part that does not scale with the ports (attention on EX,
VE / SFU, LD command latency, dispatch and host overhead; about 67 ms for Qwen3,
38 ms for SmolLM2) is now 42% / 65% of the step.

Measured per dispatch (2026-10-12, Qwen3 generic path, `compiler/tests/dispatch_stats.py`;
`docs/generality_implementation_plan.md` §13.1): a batched decode step is 175.0 ms on the
device and 3.4 ms in the rest of the runtime, so the fixed part is on the device:
GEMV linear layers 111 ms (53.7 B/cycle, 93% of the four-port peak), attention over the
static T = 256 cache 46.5 ms, norms / RoPE / softmax / quantization 18.7 ms. With the V
projection on the GEMV unit (`14f5612`; it went through EX before) decode is 178.4 ms/step,
5.60 tok/s; with the attention over the positions attended instead of the whole 256-row
cache (`1860823`) 145.4 ms/step, **6.88 tok/s** (attention 46.5 -> 11.8 ms), and a prefill
chunk of 16 tokens 1428 -> 773 ms (20.5 tok/s), logits unchanged bit for bit.
With the attention probabilities quantized unnormalized and renormalized by their int8
sum (qsum, `1a0ba3d`, 2026-10-13; one more reduction dispatch per layer and row) Qwen3
decodes at 143.6 ms/step (6.96 tok/s) and prefills a chunk in 769.7 ms (20.8 tok/s), with
board teacher-forced KL 0.053 -> 0.038; the four-model table is in
`docs/generality_implementation_plan.md` §13.2.

Bundles staged since 2026-10-13 carry a `VERSION` file (commit, bitstream hash and
overlay build info, compiler settings, run parameters). On the board,
`python3 board_run.py llm|teacher|profile|generate [args]` runs a test and files its
log, outputs and a snapshot of the board (kernel, device tree, u-dma-buf, PYNQ) under
`results/<commit>/<test>/<overlay>/<mode>/`; `rsync -a ubuntu@<board>:<bundle>/results/
build/results/` brings them back (generality plan §4).

## Accelerator memory pool (K5-M step M1, installed 2026-10-10)

The runtime's window is `/dev/udmabuf0`, today allocated from the global CMA
(`cma=1000M` from the Kria boot script, at `0x3740_0000`) by `insmod
u-dma-buf.ko udmabuf0=<bytes>` right after boot (later the CMA is taken by
zocl / PYNQ buffers and movable pages). M1 gives the accelerator a dedicated
pool in the device tree (docs/kv260_upgrade_plan.md K5-M): a reusable
`shared-dma-pool` of **1280 MiB at `0x1000_0000`-`0x5FFF_FFFF`** with a
u-dma-buf node on it, and the global CMA cut to 256 MiB.

What `board_mem_inspect.sh` found (2026-10-10, kernel 5.15.0-1080): kernel at
`0x0021_0000`-`0x0319_FFFF`, a reserved range at `0x0FFF_2000`, the initrd at
`0x75DA_E000`-`0x78FF_FFFF` during boot, U-Boot's area (with the DTB) at
`0x7BF0_0000`-, PMU firmware at `0x7FF0_0000`; no `linux,cma` node (the CMA
size comes from the command line); the boot script (flash-kernel
`bootscr.zynqmp.kria`) loads `/boot/firmware/user-override.dtb` in place of the
FIT's DTB when it exists.

```sh
# on the board (scripts from boards/kv260/scripts, u-dma-buf built in ~/udmabuf)
sudo sh board_mem_inspect.sh                     # read-only: memory map, boot setup -> mem_inspect.txt
sh accel_mem_dtb.sh 0x10000000 0x50000000        # accel.dtb from the running tree (+ .dts, .diff); installs nothing
sudo sh accel_mem_install.sh install             # user-override.dtb, cma=256M (flash-kernel), u-dma-buf at boot
sudo reboot
sudo sh accel_mem_install.sh check               # udmabuf0 at 0x10000000, 1280 MiB; CMA areas
# no insmod any more; rollback: sudo sh accel_mem_install.sh uninstall && sudo reboot
# (or delete user-override.dtb from the SD card's boot partition on a PC)
```

Installed on the board 2026-10-10 (`check` after the reboot): command line
`... cma=1000M cma=256M`; `Reserved memory: created CMA memory pool at
0x0000000010000000, size 1280 MiB`; the global CMA (256 MiB) at
`0x65C0_0000`; u-dma-buf loaded at boot, `udmabuf0` at `0x10000000`, 1280 MiB,
`sync_mode` 2; `CmaTotal` 1536 MiB.
The dual-port GEMV regression on it (`results_m1`): every test passes, the
windows (16-640 MB, Qwen3 without the insmod right after boot) at
`0x10000000`, tokens and speed identical to the run before (Qwen3 decode 3.98
tok/s, GEMV 30.55 B/cycle).

A pool that overlaps a region in use at boot is rejected by the kernel (the
system boots without it). A kernel update keeps `user-override.dtb` (the tree
stays this kernel's) and needs u-dma-buf rebuilt for the new kernel.

## To confirm on the board

- The carrier's fan is controlled from the PL in AMD's reference designs;
  this design drives no PL pin. Check the fan's behaviour (speed, noise,
  temperature) with this overlay loaded before long runs.

Confirmed by K1a / K1b: the overlay loads on Ubuntu 22.04 for Kria with
Kria-PYNQ (after `xmutil unloadapp`, done by the driver), and the RISC-V
reset through EMIO GPIO[0] (`GPIO.get_gpio_pin(0)`) works.
