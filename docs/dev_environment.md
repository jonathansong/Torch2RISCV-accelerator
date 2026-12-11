# Development environment, and moving it to a new machine

Reference machine: Ubuntu 24.04, 12 threads, 15 GB of RAM. Target: a laptop with
native Ubuntu 24.04, 32 GB of RAM, an RTX 5070 and a 1 TB SSD.

**Keep the user name and the absolute path.** The venvs, the CMake caches and
links under `build/` hold absolute paths.

## 1. Software

| What | Version here | Needed for |
|---|---|---|
| apt: `clang lld llvm cmake ninja-build ccache gcc-aarch64-linux-gnu g++ git git-lfs gh rsync` | clang 18.1.3, cmake 3.28.3, gcc-aarch64 13.3.0 | IREE, firmware (rv32imc), the aarch64 runtime |
| Miniconda in `~/miniconda3` | base Python 3.13.12; env `py311` with Python 3.11.15 | the interpreters of the two venvs |
| `build/iree-v3.14.0/venv` (`$SA_VENV`; `build/iree/venv` for the 3.11 pin) | `compiler/requirements-main.txt` (iree-base-compiler / runtime 3.14.0 since 2026-12) | frontend, oracle, quality evaluation |
| `build/llmc_venv` | `compiler/requirements-llmc.txt` | llm-compressor |
| Vivado 2024.1 (reinstalled) | `~/Projects/Vivado/Vivado/2024.1` | xsim, bitstreams |
| NVIDIA driver | recent enough for CUDA 12.8 builds of PyTorch | GPU quantization |

**Python.** Install Miniconda at the same path, with `conda install python=3.13.12`
and `conda create -n py311 python=3.11.15`, before the copied venvs are used. If a
venv does not start, rebuild it from its requirements file.

**Vivado.** Install 2024.1 with the Zynq UltraScale+ MPSoC devices, then add the
"Kria KV260" board files from the XHub board store: `build_bitstream.tcl` needs part
`xck26-sfvc784-2LV-c` and board part `xilinx.com:kv260_som:part0:1.4`. Installed at
another path, set `VIVADO_SETTINGS=<path>/settings64.sh`, which the Makefiles and
`build_bitstream.sh` read. Vivado 2024.1 may ask for `libtinfo.so.5`, which Ubuntu
24.04 does not package.

**GPU.** Use a separate venv with a CUDA build of PyTorch (`cu128` or newer) for
quantization and quality evaluation. Keep the CPU venvs as they are: the bit-exact
checks use them. Keep the fp32 reference logits and the quantized weights on disk, so
that a comparison does not mix CPU and GPU results.

## 2. Copy

A clone is not enough: `build/` (bundles of record, board results, the golden
corpus), untracked files and local docs are not in git.

```bash
git push                                             # (the user's decision)
compiler/scripts/migrate_to_host.sh user@newhost     # dry run
compiler/scripts/migrate_to_host.sh user@newhost --go /path/to/other/tree
```

Also copy `~/.cache/huggingface` and Claude Code's `~/.claude/projects` with rsync.
Log in to `gh` and Claude Code again on the new machine, and make a new ssh key
there for the board.

`build/deploy_*/results` cannot be rebuilt. Check that it arrived.

## 3. Board

Set the Ethernet port to shared, which gives the board an address in 10.42.0.0/24
(it can differ from the one in CLAUDE.md):

```bash
nmcli con add type ethernet ifname IFACE con-name kv260 ipv4.method shared
```

## 4. Acceptance, in this order

1. `git status`, `git log -1`, `git stash list` equal on both machines.
2. `compiler/scripts/run_tests.sh golden`: the corpus byte-identical.
3. `dispatch_check.py` on one model; a sim end-to-end run, logits byte-identical
   with the old machine's.
4. An incremental compiler build, then the golden guard again.
5. One recorded bundle on the board, logits bit-exact.
6. `make sim` in `firmware/rt` (xsim).
7. `torch.cuda.is_available()` in the GPU venv.

Then raise the memory limits in CLAUDE.md (10G of 15 GB becomes about 22G of 32 GB).
Keep the old machine for a week or two.
