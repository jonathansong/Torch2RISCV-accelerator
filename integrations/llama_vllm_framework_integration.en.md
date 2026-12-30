# Integrating Torch2RISCV-accelerator with llama.cpp and vLLM

| Item | Content |
|---|---|
| Status | Design draft v1.9. **S0 done**; **S1 implemented, verified on the simulator and on the board** (2026-12-18, results in §11; every E test except E4 was run on its own, E4 is covered indirectly by the others); **S2 implemented, the L group passes on the simulator and on the board (4 models)** (2026-12-19, §7.6, §11; multi-turn chat in the browser confirmed by the user); **S3 implemented, the R group passes on the simulator and on the board** (2026-12-19, §8.2, §11); **S4 implemented, the V group passes on the simulator and on the board (4 models)** (2026-12-19, §6.8, §11); **S5 will not be done** (decided 2026-12-19, §8.3); S6 (optional) not started |
| Date | 2026-12-19 |
| Goal | LLM inference in llama.cpp and vLLM through this project's runtime |
| Scope | One board, one sequence; the framework runs on the board's ARM or on an x86 host; functional correctness is the goal, there is no performance target |
| This project's baseline | `81ba666` (2026-12-11, IREE v3.14.0) |
| llama.cpp baseline | `87a9305f0` (2026-12-18, master, 3 commits after `b13465`); sources in `integrations/llama.cpp` |
| vLLM baseline | `9d96fcd576` (2026-12-18, main, 379 commits after `v0.36.0rc0`); sources in `integrations/vllm` |
| Changes in v1.9 | S5 (vLLM on the board) will not be done, reasons in §8.3; vLLM's deployment is mode R |
| Changes in v1.8 | S4: the vLLM plugin `integrations/vllm_sa` (§6.8), the V group's results (§11), the answers to items 2 and 3 of §13 |
| Changes in v1.7 | S3: `sa-llm-server`, `libsa_llm_remote`, the protocol (implementation in §8.2), llama.cpp's `--sa-endpoint`, the R group's results (§11) |
| Changes in v1.6 | S2: the implementation of the llama.cpp patch (§7.6), the driver's `SA_FAULT_FILE` (§4.9), the L group's results (§11) |
| Changes in v1.5 | S1: the engine (`compiler/runtime/llm/`) and the rework of `sa-llm-run` (§4.1, §4.8); the E group's results on the simulator (§11) |
| Changes in v1.4 | S0 done: the actual format and checks of `manifest.json` (§5, E9 passes); the results of the vocabulary GGUF (§13, item 1) and shared library (§13, item 6) experiments, and the resulting changes to the llama.cpp patch (§7.1) and the build (§4.8, §4.9) |
| Changes in v1.3 | The baselines are now the sources downloaded under `integrations/`, and the whole text was checked against them: llama.cpp's entry is now `llama_process` / `llama_batch_ext` (§7.1, §7.2), the full `llama_memory_i` interface (§7.3); the functions of the vLLM worker that are really called (§6.4); added the board measurements on IREE v3.14 (§2.1, §4.6, §4.9) and the board's system, Python, memory and CPU (§8.3); the directory is now `integrations/` |
| Changes in v1.2 | New §4.9, the list of changes to the existing runtime; §4.5 distinguishes recovery from a failed command and from a timeout; API, tests, plan and risks updated accordingly |
| Changes in v1.1 | A step is "a whole prefill" or "one decode"; running on the host is a goal in its own right, with a new remote engine; the order is llama.cpp first (board → host), then vLLM; a later option of running steps on the RV32 |
| Location | `integrations/llama_vllm_framework_integration.en.md`, the English version of `llama_vllm_framework_integration.md` (Chinese). The section numbers are the same; code comments that cite a section apply to both |

Markers: **[exists]** means already in the repository, **[proposed]** means added by this design. What the text says about the frameworks comes from reading the baselines' sources (v1.3 checked every function, field and command line option cited); anything not marked "measured" was not verified by running it.

## 1. Conclusions

1. **Both frameworks connect at the prefill / decode level** and share a new C library, `libsa_llm` (the "engine" below).
2. **vLLM connects through a platform plugin**; its sources are not modified.
3. **llama.cpp connects through a patch** that diverts `llama_decode` to the engine. It has no plugin mechanism at the model level, so the baseline is pinned and the patch maintained.
4. **The first version changes neither the RTL, the firmware nor the compiler**, and the execution path of the existing runtime stays as it is; only the little that a long-running process needs is added (§4.9). The main work is to turn the inference loop of `sa-llm-run` into a library that stays resident and can be called repeatedly, offering a step interface.
5. **A step is "a whole prefill" or "one decode"**. Splitting the prompt into chunks happens inside the engine, invisible to the framework.
6. **The framework can run on the board or on the host**. The engine is always on the board; a framework on the host reaches it through a remote client with the same interface.
7. **llama.cpp first, then vLLM**: llama.cpp on the board → llama.cpp on the host → vLLM on the host. vLLM on the board (S5) will not be done (§8.3).
8. **A ggml backend at the operator level is not on the main line**; it is an optional research experiment (§9).

This level was chosen because IREE compiles the whole model ahead of time. The FFN / attention fusions, prefetching and memory planning all depend on the whole graph; connecting operator by operator would lose the optimizations across operators, while connecting at the level of a whole generation would leave the framework unable to sample token by token, stream, or stop in time.

## 2. Where things stand, and the gaps

### 2.1 What already exists

| The framework needs | Today | Evidence |
|---|---|---|
| Single-step decode | `main(token, pos[, valid])` returns logits | `sa_llm_run.c` |
| Chunked prefill | `prefill_kv` (writes the KV only) and `prefill` (returns the last position's logits), with a fixed chunk length M | `hf_generic.py` |
| KV kept across calls | The KV is a mutable global of the module, valid as long as the process lives | `sa_llm_run.c` |
| Continue from any position | The caller passes the position; the module does not count | `PositionedCache` / `SaCache` |
| Full logits | Every step returns the fp32 logits of the whole vocabulary | `sa_llm_run.c` |
| Truncation | Attention uses positions `t <= pos` only, so old KV is not read after going back | the `mask` of `sa_attention` |
| Prefill and decode write the same KV | **Measured on the board** (2026-12-10, IREE v3.14): for prompts of 2032 tokens (smollm2 / qwen3 / llama) and 496 tokens (gemma), the logits of prefill and of pure decode agree bit for bit in 17/17 rows | `board_longctx.py`, `build/deploy_hfgen_*c_v314/results` |
| Integration testing on a PC | The `sim` transport and `sa_sim_server.py`, bit-exact with the hardware | `sa_transport_sim.c` |

So neither a new single-step protocol on the device nor returning a top-k is needed.

### 2.2 What is missing

| Gap | Today | Solution |
|---|---|---|
| Cannot be called from outside | All the logic is in a command line program that exits after one generation | Extract the engine (§4) |
| Every turn of a conversation is recomputed | `board_generate.py` restarts `sa-llm-run` for every message and prefills again | The engine stays resident and keeps the history |
| Sampling is hard-wired | Greedy argmax inside the loop | The engine only returns logits; the framework samples |
| Parameters are scattered | `sa_args.txt`, `model.json`, `board.txt`, `build_info.txt` | One `manifest.json` (§5) |
| Prompt length | A fixed array, at most 4096 tokens | Dynamic allocation, limited by the compiled context |
| Framework adapters | None | The vLLM plugin, the llama.cpp patch |

### 2.3 Limits per model

| Model | Compiled context | Chunked prefill | Notes |
|---|---:|---|---|
| SmolLM2-135M | 2048 | yes | Suggested as the first model to integrate: the smallest |
| Qwen3-0.6B | 2048 | yes | Its chat template removes the thinking content from the history: useful to test truncation |
| Llama-3.2-1B | 2048 | yes | |
| Gemma-3-270M | 512 | yes | Limited by the sliding window |
| Granite-3.1-1B-A400M | as in the bundle | **no** | The prompt can only be fed token by token |

The "compiled context" is the configuration of the existing bundles. The engine cannot exceed it at run time.

The vocabularies, from the bundles of the 4 dense models in S0 (`build/deploy_hfgen_*c_v314`):

| Model | Width of the logits | HF tokenizer | Vocabulary GGUF | Chat template in the GGUF | llama.cpp's end tokens |
|---|---:|---:|---:|---|---|
| SmolLM2-135M | 49152 | 49152 | 49152 | no | 0, 2, 4 |
| Qwen3-0.6B | 151936 | 151669 | 151936 | no | 151643, 151645, 151662–151664, 128247 |
| Llama-3.2-1B | 128256 | 128256 | 128256 | yes | 128001, 128008, 128009 |
| Gemma-3-270M | 262144 | **262145** | 262144 | no | 1, 106, 212 |

- Three of the local checkpoints have no chat template, so neither do their GGUFs; `llama-server --jinja` needs one through `--chat-template-file` (`CHAT` in `stage_model_json.py` is the existing answer to the same problem).
- Gemma's HF tokenizer has one id more than the logits (262144); the GGUF conversion already drops it. vLLM uses the HF tokenizer, but samples within the width of the logits only, so it is not affected.
- Qwen3's 128247 is an ordinary vocabulary token `</s>` that llama.cpp takes for an end token by its name. The model does not normally generate it; acceptable.

## 3. Architecture

![llama.cpp and vLLM on an x86 host connect over TCP to a KV260 board; on the board, llama.cpp or a small server calls one engine, which runs the model through the IREE runtime on the PicoRV32 and the systolic array](figures/architecture.png)

The two modes side by side:

```text
   Mode L: framework on the board         Mode R: framework on the host

┌──────── KV260 ARM ────────┐      ┌──────── x86 host ─────────┐
│ llama.cpp or vLLM         │      │ llama.cpp or vLLM         │
│   └ adapter (patch/plugin)│      │   └ adapter (same code)   │
│        │ sa_llm.h         │      │        │ sa_llm.h         │
│        │                  │      │   remote client libsa_llm │
│        │                  │      └────────┼──────────────────┘
│        │                  │               │ TCP
│        │                  │      ┌────────▼──── KV260 ARM ───┐
│        │                  │      │ sa-llm-server             │
│        ▼                  │      │        ▼                  │
│ engine (libsa_llm, local) │      │ engine (libsa_llm, local) │
│        ▼                  │      │        ▼                  │
│ IREE + sa HAL driver      │      │ IREE + sa HAL driver      │
└────────┼──────────────────┘      └────────┼──────────────────┘
         ▼ shared DDR                       ▼ shared DDR
   rt_fw (RV32) + FPGA                rt_fw (RV32) + FPGA
```

The board and the host are two places to run the framework; one or the other. Either way **the board's ARM runs the engine**, because only it can access the FPGA directly.

| Layer | Responsible for | Not responsible for |
|---|---|---|
| Framework | Tokenizer, chat template, request queue, stop conditions, public API | Weights, the physical storage of the KV |
| Adapter (patch / plugin) | Conversion between the framework's data structures and `sa_llm.h`, error mapping | Chunking, correctness of the KV, where the board is |
| Remote client / server | Forwarding the `sa_llm.h` calls to the board | Session semantics |
| Engine | Checking the bundle, session state, chunking, truncation, serialized access | Sampling, request scheduling |
| HAL driver / firmware | Running dispatches | Session semantics |

The adapters depend on `sa_llm.h` only. Moving the framework changes configuration, not code.

## 4. The engine: `libsa_llm`

### 4.1 C API

```c
typedef struct sa_llm_engine  sa_llm_engine_t;
typedef struct sa_llm_session sa_llm_session_t;

typedef enum {
    SA_LLM_OK = 0,
    SA_LLM_INVALID_ARG,
    SA_LLM_CONTEXT_FULL,      /* beyond the compiled context; the session is unchanged */
    SA_LLM_INCOMPATIBLE,      /* the bundle, overlay or ABI does not match */
    SA_LLM_DEVICE_ERROR,      /* a command failed; the session is invalid, usable again after reset */
    SA_LLM_DEVICE_LOST,       /* a timeout, the firmware may hang; restart firmware and process */
    SA_LLM_DISCONNECTED,      /* remote only: the connection broke, the session is invalid */
    SA_LLM_CANCELLED,         /* cancelled; n_past unchanged, the session still usable */
    SA_LLM_BUSY,              /* the device is held by another engine */
} sa_llm_status_t;

typedef struct {
    uint32_t struct_size;
    const char *endpoint;     /* "local" or "tcp://host:port" */
    const char *bundle_dir;   /* local only; a remote server chooses its own */
    int  (*should_cancel)(void *user);  /* may be NULL; asked between chunks */
    void  *user;
} sa_llm_config_t;

typedef struct {
    uint32_t struct_size;
    uint32_t n_vocab;         /* the length of the logits */
    uint32_t n_ctx;           /* the compiled context */
    uint32_t prefill_chunk;   /* M; 0: no prefill */
    uint32_t attention_pad;   /* the attention length is rounded up to a multiple of it; 0: n_ctx */
} sa_llm_info_t;

uint32_t        sa_llm_abi_version(void);
sa_llm_status_t sa_llm_open(const sa_llm_config_t *cfg, sa_llm_engine_t **out);
sa_llm_status_t sa_llm_get_info(const sa_llm_engine_t *e, sa_llm_info_t *info);
void            sa_llm_close(sa_llm_engine_t *e);

/* first version: one engine per process, one active session */
sa_llm_status_t sa_llm_session_create(sa_llm_engine_t *e, sa_llm_session_t **out);
void            sa_llm_session_destroy(sa_llm_session_t *s);

/* one step: appends n tokens at n_past (a whole prefill, or a decode with n = 1).
   logits may be NULL;
   otherwise it gets the n_vocab fp32 logits of the last token */
sa_llm_status_t sa_llm_eval(sa_llm_session_t *s, const int32_t *tokens,
                            uint32_t n, float *logits);

sa_llm_status_t sa_llm_truncate(sa_llm_session_t *s, uint32_t n_past);
sa_llm_status_t sa_llm_reset(sa_llm_session_t *s);
uint32_t        sa_llm_n_past(const sa_llm_session_t *s);
const char     *sa_llm_last_error(const sa_llm_engine_t *e);
const char     *sa_llm_status_name(sa_llm_status_t status);
```

S1's implementation is in `compiler/runtime/llm/`: `sa_llm.h` (the interface above), `sa_llm.c` (the `arm` backend) and `sa_llm_internal.h` (for `sa-llm-run` only). Compared with the original draft, the implementation added `SA_LLM_BUSY`, `attention_pad` and `sa_llm_status_name`.

One `sa_llm_eval` is one step:

| Step | Input | Output |
|---|---|---|
| **prefill** | The whole prompt; in a conversation, all the new tokens | The logits of the last position |
| **decode** | 1 token | The logits of that position |

The framework need not know the module's chunk length M. Even if it passes the prompt in several pieces, the result must be the same (test E3).

### 4.2 Session state

| Field | Meaning |
|---|---|
| `history[0..n_past)` | The tokens written to the KV. Needed for overlapping chunks and to recompute after an error |
| `n_past` | The valid length of the KV, also the position of the next token |
| `valid` | Whether the session is usable. False after a device error |

Invariant: the length of `history` always equals `n_past`; both are updated only after the whole `eval` succeeded.

### 4.3 Chunking

The module's prefill takes exactly M tokens at a time. `sa-llm-run` lets the last chunk overlap the previous ones; the engine extends this to start from any `n_past`:

```text
eval(new[0..n)):
  end = n_past + n
  if end > n_ctx: return CONTEXT_FULL, the session unchanged
  seq = history + new

  if there is no prefill, or end < M, or n is small:
      call main for each position from n_past to end-1
  else:
      p = n_past
      while p + M < end:
          prefill_kv(seq[p .. p+M)); p += M
      s = end - M                      # may overlap positions already there
      prefill(seq[s .. end)) → logits  # prefill_kv if the logits are not wanted

  history = seq; n_past = end
```

Notes:

- **Overlapping is safe** provided prefill and decode write the same KV for the same position. The compiler's documents record that the two are bit-exact on the simulator; test E4 confirms it again at the level of the engine.
- **Short appends**: for a few tokens, decoding one by one may be faster than recomputing a whole chunk. The first version uses a fixed threshold, to be tuned by measurement; both paths must give the same result.
- **Attention length**: `T = min(roundup(last position + 1, pad), n_ctx)`.
- **The `valid` array** is rebuilt for the current positions at every call; nothing is carried over from the previous request.

### 4.4 Truncation

```text
truncate(n): requires n <= n_past; history is cut to n; n_past = n
```

No device access is needed. The attention mask excludes everything after the current position, and later writes overwrite the old KV. This follows from the model definition in the frontend and has to be verified with E5 and E6, including the packed layout of the V cache and Gemma.

If a model failed that verification, the engine would instead "reset and eval the kept history again", with the same interface.

### 4.5 Errors, concurrency and processes

- **Device errors** come in two kinds, handled differently:

  | Case | State of the device | What the engine does |
  |---|---|---|
  | A command failed | The firmware has reset the accelerator unit and still accepts commands | Returns `DEVICE_ERROR`, the session is invalid; prefill again after `reset` |
  | A command timed out | The firmware may hang. `RT_RESET` is handled by the firmware too, so it has no effect then | Returns `DEVICE_LOST` and refuses every later call; something outside resets the RV32 and restarts the process |

  Neither is retried automatically, so as not to hide hardware problems. A completion record with the wrong sequence number is also treated as `DEVICE_LOST`.
- **Restart**: `board_launcher.py` reloads the overlay and starts the firmware (E11 verified on the board that this recovers it). In the first version an outer service manager (such as systemd) runs the whole start command again after the process ended with the agreed exit code. The engine itself does not reset the RV32.
- **Thread safety**: the engine serializes all operations with one lock. `sa_context` is a process singleton and has no release function at present. **A process opens the engine only once**; changing the model needs a new process.
- **Processes**: open the engine only in the process that really runs inference. vLLM's API process and engine core process are different; do not open it in the parent and fork.
- **Exclusive device**: one engine at a time per board. Opening takes a file lock; a conflict gives a clear error.

### 4.6 Consequences of a whole prefill being one step

- **It takes long**: the time per chunk grows with the context. Measured on the board (IREE v3.14) with Llama-3.2-1B: about 0.97 s per chunk at 40 tokens; a prompt of 2032 tokens takes 182.9 s, about 3 minutes, 1.44 s per chunk on average. The framework's thread waits during the call.
- **Timeouts**: a fixed timeout on the whole step does not work. The driver's existing timeout of 10 s per command list still applies, since the ARM submits chunk by chunk.
- **Cancelling**: `should_cancel` is called between chunks, so the wait is at most one chunk. `n_past` is unchanged afterwards; the KV already written lies beyond the valid length and does not affect later results.
- **Progress**: the engine logs each finished chunk; in remote mode a progress frame is sent as well (§8.2).

### 4.7 Execution backends of a step

Inside the engine, "run one chunk or step" is an abstract interface, so that it can be replaced later:

| Backend | How | Stage |
|---|---|---|
| **`arm`** | The ARM calls `main` / `prefill_kv` / `prefill` through IREE | First version, all capabilities exist |
| **`rv32`** | The ARM sends one `STEP` command, the PicoRV32 submits all commands from a step table | S6, optional |

The `rv32` backend builds on the existing `--rvsched` (firmware command `RT_RUN_SCHED`). That covers decode only; still needed:

1. **Three step tables**: `decode`, `prefill_kv` and `prefill`, recorded once at initialization.
2. **One command for a whole prefill**: its inputs are the start position, the number of tokens and the address of the token array. The firmware picks tables and loops as in §4.3, updating the progress and checking a cancel flag between chunks.
3. **Keeping the current length step across commands**: today every start patches the addresses again (about 2700 words for Qwen3). With one start per token, the estimate is about 10 ms more per step.
4. **Skipping the argmax**: not needed when the framework samples.
5. **Memory fixed after recording**: the tables hold physical addresses, so the buffers used while recording must be kept; after that the model cannot be run freely through IREE any more.
6. **Timeouts from the length**: a whole prefill is one command, so its timeout must grow with the number of tokens.

The precondition is that **within one length step the command list does not depend on the exact position and contains nothing the ARM has to do**. This is verified for decode but not for prefill, in particular not for the last chunk with its unaligned start. The logits of the two backends must agree byte for byte.

### 4.8 Reworking `sa-llm-run`

`sa-llm-run` now calls the engine, with the same command line options and output format, so the existing board tests and profiling scripts keep working. `--rvsched` and `--prefill_all_out` stay in the program for now.

How S1 did it:

- `sa-llm-run` opens the engine through the internal entry `sa_llm_open_from_flags`: module, parameters and device still come from IREE's command line flags, the chunking parameters from its own `--abi`, `--valid_len`, `--pad` and `--prefill`. The prompt is one `sa_llm_eval_ex`, decode one per step; the results stay in the engine's scratch buffer, from which the program writes the logits file and takes the argmax.
- `--prefill_all_out` and `--rvsched` use the engine's IREE context and functions directly through `sa_llm_internal.h`, then bring the session up to date with `sa_llm_session_assume`.
- The prompt is no longer limited to 4096 tokens.
- The public entry `sa_llm_open` opens a bundle directory: it reads `sa_args.txt`, checks it against `manifest.json` (format version, `n_vocab`, the three chunking parameters, the sizes of `sa.vmfb` and `sa_packed.irpa`), then calls IREE's tooling functions with synthesized command line flags (`--device=sa --module=... --parameters=model=...`). IREE's flags are global to the process, which is another reason why "a process opens the engine only once"; a second open returns `INCOMPATIBLE`.
- The device lock: when the board might be opened (`SA_TRANSPORT` is not `sim` and `SA_SIM_SOCKET` is not set), `/tmp/sa_llm_device.lock` is taken with `flock` before the device is created; failure returns `BUSY`.
- `prefill_min`, the threshold for short appends, defaults to M/4 (4 for M = 16) and can be changed with the environment variable `SA_LLM_PREFILL_MIN`; a single token always uses decode. Starting from `n_past = 0`, the chunks are exactly those of the original `sa-llm-run`.

The build gained a shared library target. The experiment in S0 (§13, item 6) showed:

- IREE compiles with PIC by default (`IREE_ENABLE_POSITION_INDEPENDENT_CODE`, so in `build-sa-host` and `build-sa-aarch64`); the existing static libraries link directly into a shared library, with hidden symbols by default. The API functions are marked `visibility("default")` explicitly; the other symbols cannot clash with the framework's own libraries.
- **The glibc version on aarch64**: the cross toolchain has glibc 2.38, the board 2.35 (Ubuntu 22.04). The linked library referred to `fmod@GLIBC_2.38`, `fmodf@GLIBC_2.38` and `__isoc23_strtoul@GLIBC_2.38`, and `dlopen` failed on the board. The existing `sa-llm-run` is linked statically and so not affected. With local definitions of these three symbols in the library (the first two forward to `@GLIBC_2.17`, the last to `strtoul`) the required version drops to 2.34, and Python 3.10 on the board can `dlopen` and call it. S1 uses this shim (`compiler/runtime/llm/glibc_compat.c`) and checks at build time that no version above 2.35 appears; the long-term solution is to cross-compile against the board's sysroot.

### 4.9 Changes to the existing runtime

The step interface lives in the engine, not in the HAL driver. The driver handles dispatches and memory only, and knows nothing of tokens, positions and KV.

The engine is based on the runtime on IREE v3.14 (ported in 2026-12: HAL module v7, proactor semaphores, `iree_hal_device_list_t`; `sa_llm_run.c` was changed accordingly). A decode step is 0.3–0.6 ms slower there than on 3.11, for a reason not yet confirmed (presumably a fixed cost per submission); the engine's timing should list it separately.

| Layer | First version | S6 (the `rv32` backend) |
|---|---|---|
| Engine | **New** | One more backend |
| IREE runtime | Unchanged | Unchanged |
| sa HAL driver | Small changes, see the table below | The transport gains a function to submit STEP; recording extends to three tables |
| `rt_fw` | Unchanged | A new STEP command |
| RTL, compiler | Unchanged | Expected unchanged, depending on the prefill recording experiment (§4.7) |

What the first version adds:

| Item | Today | Change |
|---|---|---|
| Build | The aarch64 version is a statically linked executable | Library targets: llama.cpp can link statically or dynamically, vLLM needs a shared library. The aarch64 shared library needs the glibc shim (§4.8) |
| Fault injection (for tests) | `SA_FAULT=error` or `hang` (S1); `SA_FAULT_FILE=<path>` (S2): the file is checked before a list is submitted; if it exists, the kind of fault is read from it, the file deleted and the fault injected, for use with a running server | Active only when the environment variable is set |
| Error classification | A timeout returns `DEADLINE_EXCEEDED`, a wrong sequence number `DATA_LOSS`, a failed command an error with its status | The engine maps them to `DEVICE_LOST` or `DEVICE_ERROR`; the driver only has to keep the codes distinguishable |
| Capacity check | D and CAPS are checked at load time, the SPAD / ACC capacity apparently not; the CAPS register has no capacity information | The engine checks with `manifest.json` and the overlay's `.hwh` (§5) |
| Closing and reopening | The device context is not released | Avoided in the first version by "a process opens the engine only once"; release to be implemented when models must be changed on line |

The code moved out of `sa_llm_run.c`:

| Existing code | Now in |
|---|---|
| Loading the module, looking up the exports | `sa_llm_open` |
| The prefill chunk loop | `sa_llm_eval` (n > 1) |
| One step of the decode loop | `sa_llm_eval` (n = 1) |
| Argmax, printing, writing logits to a file | Stays in the command line program |

## 5. The model bundle

The existing bundle directory stays as it is; a new `manifest.json` gathers the scattered information. `compiler/tests/stage_manifest.py` both generates and checks it (implemented in S0):

```text
<bundle>/
├── manifest.json        [exists] stage_manifest.py write
├── sa.vmfb              [exists]
├── sa_packed.irpa       [exists]
├── tokenizer.json       [exists]
├── picorv32.hwh         [exists] the overlay's hardware description, for the capacity check
├── sa_args.txt etc.     [exists, kept for the existing scripts]
└── vocab.gguf           [proposed] for llama.cpp only
```

```bash
stage_manifest.py write <bundle> [--model <HF directory>]
stage_manifest.py check <bundle> [--hwh <the overlay's .hwh>] [--full]
```

`write` only reads files already in the bundle, so existing bundles need no rebuild. The actual content for the SmolLM2 bundle (`tokenizer_probes` and `files` abridged):

```json
{
 "format_version": 1,
 "model_id": "SmolLM2-135M-W8A8",
 "source_commit": "5d1a8b557ef7de7bffc463114cef45b00dbfea8b",
 "abi": "hfv", "n_ctx": 2048, "prefill_chunk": 16, "attention_pad": 16,
 "n_vocab": 49152,
 "exports": ["main", "prefill", "prefill_kv"],
 "target": {"d": 16, "gemv_ports": 4, "spad_bytes": 131072, "acc_bytes": 262144,
            "max_dynamic": 2048, "params": 8, "bases": 16, "dyn_fields": 2,
            "caps_required": 60817408, "desc_version": 3, "executables": 1070},
 "bos_token_id": null, "eos_token_ids": [0],
 "window_mb": 190,
 "tokenizer_vocab": 49152,
 "tokenizer_probes": [{"text": "Hello, world!", "ids": [19556, 28, 905, 17]}, ...],
 "files": {"sa.vmfb": {"bytes": 10083507, "sha256": "..."}, ...}
}
```

Where the fields come from:

| Field | Source |
|---|---|
| `abi`, `n_ctx`, `prefill_chunk`, `attention_pad` | `sa_args.txt` (`--abi`, `--valid_len`, `--prefill`, `--pad`) |
| `n_vocab` | The width of `expected_logits.npy`; with `--model`, checked against `vocab_size` in `config.json` |
| `exports` | The exported functions of `sa.vmfb`, read with `iree.runtime` (needed only when generating, on the host) |
| `target` | The attributes of the `sa-desc-v1` target in `sa.vmfb`; `caps_required` is the union of the CAPS bits in the executables' headers (DESC, NOTIFY, FPVE, CMDX, GEMV) |
| `bos_token_id`, `eos_token_ids` | `model.json` |
| `window_mb` | `board.txt` |
| `tokenizer_probes` | 6 fixed texts (Chinese and English, white space, emoji, code) encoded by HF `tokenizers`, as the reference encoding |
| `files` | Size and SHA-256 of three files |

The checks at load time (`check`; exit code 0 means it can be loaded):

| Check | Notes |
|---|---|
| File sizes and hashes | Sizes are always compared; the hash of `sa_packed.irpa` is computed only with `--full` (about 87 s for Llama's 1.27 GB on the board) |
| `sa_args.txt` agrees with the manifest | Catches a changed context or chunk length |
| The target attributes of `sa.vmfb` agree with the manifest | Catches a module from another build |
| The overlay's D, GEMV ports, SPAD / ACC capacity | Read from the parameters of `sa_unit` in the `.hwh`: `spad_bytes = SPAD_WORDS × D`, `acc_bytes = ACC_WORDS × 4D`. The CAPS register has no capacity information, so the `.hwh` is the only source; the CAPS bits are checked at run time by the existing loader |
| Tokenizer probes | With `tokenizers` where available, else with `compiler/frontend/hf_tokenizer.py` (the board has no `tokenizers`). A GGUF and a `tokenizer.json` have different formats: **file hashes cannot be compared**, the encodings are |
| BOS and end tokens in `model.json` | Agree with the manifest |

`check` needs only Python's standard library and runs on the board (Python 3.10; 1.5–11 s per bundle with a warm cache, mostly loading the tokenizer and hashing `sa.vmfb`). The engine in S1 implements the same checks in C, or they are called from the start script.

## 6. vLLM

### 6.1 Components

A separate Python package, `vllm-sa` [proposed], registered through the `vllm.platform_plugins` entry point:

```text
integrations/vllm_sa/
├── pyproject.toml
└── vllm_sa/
    ├── __init__.py      # register(): enabled only when SA_BUNDLE or SA_ENDPOINT is set
    ├── platform.py      # SaPlatform
    ├── worker.py        # SaWorker
    ├── sampling.py      # sampling
    └── engine.py        # ctypes wrapper of libsa_llm
```

`--model` points to the HuggingFace directory and is used only for the tokenizer, the chat template and the configuration. The real weights come from the bundle on the board. The environment variable `SA_ENDPOINT` says where the engine is, `local` by default.

### 6.2 Platform configuration

`SaPlatform` derives from `CpuPlatform` and enforces in `check_and_update_config`:

| Setting | Value | Reason |
|---|---|---|
| `worker_cls` | `vllm_sa.worker.SaWorker` | The connection point |
| `max_num_seqs` | the bundle's KV cache slots (1 unless exported with `--slots`) | One KV a slot (two sequences: `docs/two_sequence_serving_design.md` §6.1) |
| `max_model_len` | ≤ `n_ctx` | Fixed at compile time |
| Prefix caching | Off | vLLM does not hold the actual KV |
| `max_num_batched_tokens` | ≥ `max_model_len` | So that the whole prompt arrives in one step |
| Async scheduling, speculative decoding, LoRA | Off | Not supported in the first version |
| TP / PP / DP | 1 | One device |

Requests that cannot be served are refused in `validate_request`, for example prompt logprobs, embeddings and multimodal inputs. `n > 1` is split into requests that run one after the other.

### 6.3 KV accounting

The worker reports one **virtual attention layer** with just enough blocks for one sequence of `max_model_len`, plus the null block vLLM uses internally. vLLM bases admission and length management on it; the real KV is always in the IREE module, and the worker ignores the block numbers it is given.

The alternative is to report "no KV layers". According to the sources (`EngineCore` calls `resolve_unchunked_prefill(no_kv_cache=True)`), vLLM then turns off chunked prefill and prefix caching and requires the whole prompt to fit in one step. That path is meant for models without a KV cache and is only a fallback.

### 6.4 Functions the worker implements

`SaWorker` derives from `WorkerBase` (`vllm/v1/worker/worker_base.py`). The table lists the functions the executor really calls (`vllm/v1/executor/abstract.py`, `vllm/v1/engine/core.py`); `determine_available_memory`, `initialize_from_config` and `get_supported_tasks` are not in `WorkerBase` (the GPU `Worker` provides them, and `CPUWorker` inherits from it), so `SaWorker` must implement them itself.

| Function | Behaviour |
|---|---|
| `init_device` | Sets the CPU device information; takes the device lock |
| `load_model` | `sa_llm_open` (local or remote), checks `n_vocab`, `n_ctx` and the tokenizer. No PyTorch model is built |
| `get_supported_tasks` | Returns `generate` only |
| `get_kv_cache_layer_configs` | Returns the virtual attention layer |
| `get_supported_kv_cache_layouts` | Returns a fixed layout; the base class asks the real attention backends and must be overridden |
| `determine_available_memory` | Returns the virtual size that holds exactly one sequence a slot |
| `initialize_from_config` | Only records the configuration, allocates no KV |
| `compile_or_warm_up_model` | Runs one short eval, then resets |
| `execute_model` / `sample_tokens` | See §6.5 |
| `shutdown` | Closes the engine, releases the device |

Defaults of `WorkerBase` kept in the first version: `check_health`, `notify_kv_cache_ready`, `synchronize_device`, `extensible_kv_cache_unsupported_reason` (no extensible KV). `probe_forward` answers "not implemented" by default, so `/health_generate` would report failure; where that endpoint is needed, implement it with a short eval. `update_max_model_len` is called only when vLLM adjusts `max_model_len` by itself; the platform configuration fixes it, so this does not normally happen.

### 6.5 Executing a step

```python
def execute_model(self, so):
    if so.finished_req_ids and self.req_id in so.finished_req_ids:
        self.release()

    if so.total_num_scheduled_tokens == 0:
        return EMPTY_OUTPUT

    for r in so.scheduled_new_reqs:              # at most one
        self.session.reset()
        self.req_id, self.params = r.req_id, r.sampling_params
        self.tokens = list(r.prefill_token_ids)  # a resumed request includes its generated tokens

    n = so.num_scheduled_tokens[self.req_id]
    start = self.session.n_past
    chunk = self.tokens[start:start + n]
    is_last = start + n == len(self.tokens)

    self.pending = self.session.eval(chunk, want_logits=is_last)
    return None                                  # sample_tokens is called next

def sample_tokens(self, grammar_output):
    if self.pending is None:                     # the prefill is not finished
        return output(self.req_id, [])
    token = sample(self.pending, self.params, self.tokens, grammar_output)
    self.tokens.append(token)
    return output(self.req_id, [token])
```

This sketches the flow; it is not code to run. The main points:

- **The worker keeps the tokens itself**. Without pipeline parallelism vLLM does not send back the token sampled in the previous step (`CachedRequestData.new_token_ids` is filled in for PP only, see the comment in `vllm/v1/core/sched/output.py`).
- **Normally the whole prompt arrives in one step**, which is one `eval`. The code still handles a prompt sent in pieces; only the last piece needs logits and sampling.
- Every step checks that vLLM's `num_computed_tokens` equals the engine's `n_past`, and fails at once if not.
- When a request is cancelled or preempted, its session is simply released. On resumption vLLM sends all the tokens again.

### 6.6 Sampling

Sampling happens in the worker, on the full logits:

1. **First**: greedy, temperature, top-k, top-p, seed, logprobs.
2. **Second**: repetition / frequency / presence penalties, `logit_bias`, the grammar mask of structured outputs.

With the full logits, structured outputs never run into "the legal tokens are not in the top-k". Before implementing, check whether vLLM's own sampler can be reused, to keep semantic differences small.

### 6.7 Versions

The interfaces above are internal to vLLM and not guaranteed to be stable. The plugin states the exact vLLM version; an upgrade reruns the V group. The baseline requires Python ≥ 3.11, < 3.15.

### 6.8 Implementation (S4)

The code is in `integrations/vllm_sa/`; vLLM's sources are unmodified. To install, `install_vllm_sa.sh` creates a separate environment, `build/vllm-venv` (Python 3.12, the CPU build of PyTorch 2.14.0), with vLLM installed with `VLLM_TARGET_DEVICE=empty`: pure Python, no kernels compiled, no CUDA.

```bash
# host: the SSH tunnel and sa-llm-server are described in §8.2
SA_ENDPOINT=tcp://127.0.0.1:7070 build/vllm-venv/bin/vllm serve <HF directory>
# the engine inside the process (on the host, with the simulator)
SA_BUNDLE=<bundle> build/vllm-venv/bin/vllm serve <HF directory>
```

Compared with the design in §6.1–§6.6:

| Topic | Implementation |
|---|---|
| When it is enabled | `SA_ENDPOINT` or `SA_BUNDLE` is set; otherwise `register()` returns `None` and vLLM chooses its platform as usual |
| Source of the configuration | The model's `manifest.json`, read at start: from the bundle when local, through one short `HELLO` when remote (`HELLO_OK` carries the whole manifest). The vocabulary size and `max_model_len` are checked against it; without `--max-model-len`, `n_ctx` is used. `load_model` checks the tokenizer with `tokenizer_probes` |
| `SaPlatform` | Derives from `CpuPlatform` but does not call its `check_and_update_config`, which requires Triton on x86 and switches to the multiprocess executor. The executor is always `uni`, so the engine is in the EngineCore process |
| `max_num_batched_tokens` | Not enforced. The default of 2048 is not below the `n_ctx` of any present model, so the whole prompt comes in one step; a smaller value gives several steps and the same result (V2) |
| KV accounting | One virtual layer, `sa.virtual`, with 16 tokens per block and ⌈`max_model_len` / 16⌉ + 1 blocks |
| Sampling | vLLM's own samplers need compiled kernels (Triton or `vllm._C`) and cannot be used on their own; `sampling.py` follows their order in its own implementation and reuses vLLM's pure PyTorch function for top-k / top-p. Both stages of §6.6 are done, plus min-p, `bad_words`, `min_tokens` and `allowed_token_ids`. The random noise depends only on the seed and the position: the same seed repeats, but gives other results than vLLM on a GPU |
| Device errors | An exception in the worker would end the whole EngineCore. So after `DEVICE_ERROR` (remote: also `DISCONNECTED` and `DEVICE_LOST`) the worker resets and computes the request once more from the beginning, from the tokens it keeps; the request then completes as usual. Only a second failure is raised. Reconnecting waits up to `SA_RECONNECT_S` (300 s by default) |
| Refused requests | `prompt_logprobs`, `thinking_token_budget`, `trace_decode_token_ids`, watermarking, multimodal and embedding inputs. The exception must be `VLLMValidationError`: this version maps a plain `ValueError` to HTTP 500 |
| Cancelling | vLLM handles cancellation between steps: a request dropped during its prefill waits for that prefill to finish |
| `/health_generate` | `probe_forward` evaluates one token when idle; while a request uses the session it reports success directly |

## 7. llama.cpp

### 7.1 Principle

The patch is enabled with the CMake option `LLAMA_SA_ENGINE=ON`; off by default, with unchanged behaviour.

| Place | Change |
|---|---|
| Options | New `--sa-bundle DIR` (local) and `--sa-endpoint URL` (remote), stored in `llama_model_params` |
| Loading the model | When set, loads with `llama_model_params.vocab_only = true`: only hyperparameters, vocabulary and chat template, **no weights** |
| Creating the memory | Returns `llama_sa_memory`; llama.cpp's own KV cache is not created |
| Creating the context | Adds `llama_sa_memory` and `output_reserve` (the logits buffer) in the `vocab_only` branch; backends, graph reservation and the scheduler are still skipped |
| `llama_context::decode(const llama_batch_ext &)` | Diverted to `decode_sa` at its entry |

The tokenizer, the samplers, grammars and the main code of `llama-cli` and `llama-server` are unchanged.

**The entry**: in the baseline `llama_decode(ctx, llama_batch)` is marked deprecated; the new entry is `llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, llama_batch_ext *)`, used by `llama-server` and by the startup probe. The old interface is converted by `llama_batch_compat` and also ends in `llama_context::decode(const llama_batch_ext &)` (`src/llama-context.cpp`), so the patch intercepts only this one place. The return values mean the same in both (`include/llama.h`).

The matching GGUF is made with `convert_hf_to_gguf.py --vocab-only` (measured in S0, §13, item 1):

- The file is only 1.8–7.8 MB, with the architecture's hyperparameters and the vocabulary but no tensors. Loading it without `vocab_only` fails for lack of tensors.
- Loaded with `vocab_only`, a context **can** be created with `llama_init_from_model`, but the context's constructor (`src/llama-context.cpp`) then skips the backends, the logits output buffer and the memory module. Without a memory, `decode` turns to `encode` and fails, and the startup probe concludes "removal not supported". The patch must therefore create `llama_sa_memory` and call `output_reserve` in that branch (it uses CPU buffers only and no backend).
- For the 6 probe texts on the 4 models, llama.cpp's encoding is identical to that of HF `tokenizers`; the vocabulary size equals the width of the logits; BOS and end tokens agree (§2.3).
- The conversion script needs `sentencepiece`, installed in a separate `build/integ-venv` that reuses the other packages of the IREE venv through a `.pth`.

### 7.2 `decode_sa`

1. Checks the batch (`llama_batch_ext`): token inputs only, `seq_id` 0, positions consecutive from `n_past`.
2. Splits the batch at the positions whose output is wanted, one `sa_llm_eval` per piece.
3. Writes the logits to llama.cpp's output buffer and updates the mapping of output rows.
4. Converts errors:

| Engine | Return value of `llama_decode` |
|---|---|
| `OK` | 0 |
| `CONTEXT_FULL` | 1 |
| `INVALID_ARG` | -1 |
| `CANCELLED` | 2 (llama.cpp's "aborted"); `n_past` unchanged |
| `DEVICE_ERROR` | Below -1, and the session is emptied |
| `DEVICE_LOST`, `DISCONNECTED` | Below -1; later calls keep failing until the service restarts or reconnects |

The callback set with llama.cpp's `llama_set_abort_callback` is connected to the engine's `should_cancel`.

When the logits of every position are wanted, each piece is a single token and the speed falls to that of token-by-token execution. The existing `prefill_all` could be connected later.

### 7.3 `llama_sa_memory`

Besides the table below, the pure virtual functions of `llama_memory_i` (`src/llama-memory.h`) include `init_batch`, `init_full`, `init_update` and `memory_breakdown`. The memory context returned by the first three only has to report success and computes nothing (the real execution is in `decode_sa`); `memory_breakdown` returns an empty table, since the KV uses none of llama.cpp's buffers.

| llama.cpp operation | Handling |
|---|---|
| `seq_rm(0, p0, -1)` | `truncate(p0)`, returns true |
| `seq_rm(0, -1, -1)`, `clear` | `reset` |
| `seq_rm` of a range in the middle | Returns false, not supported |
| `seq_pos_min` / `seq_pos_max` | Both -1 for an empty session; otherwise 0 and `n_past - 1` |
| `seq_cp` / `seq_keep` | With one sequence, only calls without effect are accepted. On a bundle of several slots (one session a sequence, `docs/two_sequence_serving_design.md` §6.2): `seq_cp` of a prefix computes it again in the destination's session; `seq_keep` resets the others |
| `seq_add` / `seq_div` | Not supported; `get_can_shift()` returns false |
| `state_write` / `state_read` | Saves the token history; restoring evaluates it again |

Two points need special care:

- **Truncation must not fail**. `common_context_seq_rm` (a static function in `common/common.cpp`) calls `GGML_ABORT` and ends the process when `seq_rm` returns false. Removing the tail must always succeed; if native truncation were unavailable, the kept history would be recomputed.
- **The startup probe runs inference**. `llama-server` calls `common_context_can_seq_rm` when loading (`tools/server/server-context.cpp`): after clearing, it evaluates two tokens (both id 0) with `llama_process`, then removes the second with `seq_rm(0, 1, -1)` to find out whether partial removal is supported, and clears again. The engine must support this sequence correctly; it is also a good smoke test. `llama_n_rs_seq` must return 0, or the probe is skipped and the model treated as one with recurrent state.

### 7.4 Run options

```bash
# mode L: on the board
llama-server -m vocab.gguf --sa-bundle <bundle> \
    -np 1 -c 2048 -b 2048 --no-context-shift --fit off --jinja

# mode R: on the host
llama-server -m vocab.gguf --sa-endpoint tcp://127.0.0.1:7070 \
    -np 1 -c 2048 -b 2048 --no-context-shift --fit off --jinja
```

- `-c` must not exceed the compiled context, or the context cannot be created. Going beyond the context returns an error; there is no automatic shift.
- `-b` is not below `-c`, so that the whole prompt comes in one `llama_decode` where possible.

### 7.5 Features

| Feature | First version |
|---|---|
| Interactive chat, OpenAI API, streaming, stop strings | Supported |
| All samplers based on logits, grammars, JSON schema, logprobs | Supported |
| KV reuse across turns, regenerating, editing the history | Supported, through truncation |
| Several slots at once | Not supported, requests queue |
| Speculative decoding | Not supported: no efficient output for several positions |
| Context shift, `--cache-reuse` | Not supported |
| Embeddings, LoRA, multimodal | Not supported |
| Arbitrary GGUF models | **Not supported**, only precompiled bundles |

### 7.6 Implementation (S2)

The patch is `integrations/llama.cpp-sa/llama.cpp-sa.patch` (against `BASE_COMMIT`, the baseline `87a9305f0`); `build_llama_sa.sh apply` applies it to the clone, on a branch `sa-engine`. The new files `src/llama-sa.{h,cpp}` have about 480 lines, the changes to existing code about 100:

| Place | Change |
|---|---|
| `include/llama.h` | `llama_model_params` gains `const char * sa_bundle` (before the booleans; `nullptr` by default). The field always exists; setting it without `LLAMA_SA_ENGINE` makes loading fail |
| `src/llama.cpp` | With `sa_bundle` set, forces `vocab_only`; after loading opens the engine (`llama_sa_open`), checks that the vocabulary size equals the width of the logits, and sets `n_ctx_train` to the compiled context |
| `src/llama-model.h` | `llama_model` gains `std::shared_ptr<llama_sa_engine> sa`: the engine belongs to the model, the session to the context's memory |
| `src/llama-context.cpp` | Constructor: checks that `n_ctx` does not exceed the compiled context, `n_seq_max == 1` (later: at most the bundle's slots, `n_ctx_seq` within the compiled context), no embeddings; under `vocab_only` adds the abort callback, `output_reserve` and `llama_sa_memory`. `decode` is diverted to `decode_sa` |
| `common/` | `--sa-bundle DIR` (environment variable `LLAMA_ARG_SA_BUNDLE`), stored in `llama_model_params` |
| CMake | `LLAMA_SA_ENGINE`, `LLAMA_SA_INCLUDE_DIR`, `LLAMA_SA_LIBRARY`; `llama` links `libsa_llm.so` |

Found while implementing:

- **`n_ctx_train`**: a GGUF converted with `--vocab-only` has no training context (0); `llama_init_from_model` then refuses `-c 0`, and `llama-server` cuts the slot's context to 0. So the compiled context replaces it once the bundle is open, and `-c` can be omitted.
- **`decode_sa`**: `llama_batch_allocr` checks the batch and infers the positions (from `llama_sa_memory::seq_pos_max`); then it checks for token inputs only, sequence 0 only, and consecutive positions from `n_past`. `sa_llm_eval` is called per piece ending at an output position, the logits go directly into llama.cpp's output buffer, and `output_ids` is rebuilt by batch index. Without a scheduler `synchronize()` records no time, so `decode_sa` accumulates `t_p_eval_us` / `t_eval_us` itself, which keeps `llama-server`'s timings valid.
- **`llama_sa_memory`**: records the same token history as the engine. `seq_rm` of the tail always succeeds (resetting the session if necessary, to avoid the `GGML_ABORT` in `common_context_seq_rm`); a range in the middle returns false. `state_write` writes the token history; `state_read` keeps the common prefix and evaluates the rest again.
- **The server on errors**: when decode returns a value below -1, `llama-server` answers "Compute error" and clears the slot's cache (`slot.prompt_clear()`), consistent with the engine resetting its session after `DEVICE_ERROR`.
- **Building for the board**: cross-compiled on the host with clang 18 + lld against a sysroot taken from the board itself (`/usr/include`, gcc 11's libraries, glibc 2.35's crt / libc / libm / libstdc++ etc., about 390 MB, `build/kv260-sysroot`; toolchain file `kv260-toolchain.cmake`). `llama-server` needs GLIBC_2.34 at most, its RUNPATH is `$ORIGIN`, and `libsa_llm.so` sits in the same directory. The board has no cmake, and not enough disk space to compile on it.
- **Web UI**: the build downloads a prebuilt frontend matching the build number from Hugging Face; none was published for the baseline (b13468). `build_llama_sa.sh` uses `HF_UI_VERSION=b13435` by default, the latest published version before the baseline.
- **Fault injection**: `SA_FAULT` is active from the start of the process and would hit the server's startup probe. To test a running server, the driver gained `SA_FAULT_FILE=<path>`: checked before each list is submitted; if the file exists, the kind of fault is read, the file deleted and the fault injected.

## 8. Deployment

| Mode | Framework | Engine | Device | Purpose |
|---|---|---|---|---|
| **S** | PC | PC | Functional simulator | Functional checks before the board, not a deployment |
| **L** | Board ARM | Board ARM | FPGA | The board serves on its own |
| **R** | x86 host | Board ARM | FPGA | The host runs the framework, the board is the accelerator |

### 8.1 Mode L: the framework on the board

`board_launcher.py` [exists] loads the overlay, allocates device memory, starts the firmware and passes the parameters to any child program through environment variables. The first version simply wraps the framework's process with it:

```bash
python3 board_launcher.py --bit picorv32.bit --fw rt_fw.bin --mb <window_mb> \
    -- llama-server -m vocab.gguf --sa-bundle <bundle> -np 1 -c 2048 -b 2048
```

Starting needs root. Before offering a service to others, separate the privileged start steps from the network service.

### 8.2 Mode R: the framework on the host

The board runs `sa-llm-server` [proposed], a mere network shell around the engine:

```bash
# board
python3 board_launcher.py ... -- sa-llm-server --bundle <bundle> --listen 127.0.0.1:7070
# host: through an SSH tunnel
ssh -L 7070:127.0.0.1:7070 <board>
```

The remote client on the host offers the same `sa_llm.h` as the local engine. An x86 build can consist of the remote part only, **without IREE**. The host needs just the tokenizer or `vocab.gguf`; weights and KV stay on the board.

**Protocol**: TCP, little-endian, length-prefixed binary frames.

| Request | Content | Answer |
|---|---|---|
| `HELLO` | Protocol version | Protocol version, model information, tokenizer probes |
| `EVAL` | Expected `n_past`, the token array, whether logits are wanted | Zero or more `PROGRESS`, then status, new `n_past`, logits |
| `TRUNCATE` | Target `n_past` | Status, new `n_past` |
| `RESET` | — | Status |

**Rules**:

- **One round trip per step**. A whole prefill sends the token array once and returns logits once.
- **Checking `n_past`**: a request carries the position the client believes in; if the server's differs, it refuses to run, so that the two ends cannot drift apart.
- **Long prefills**: the server sends `PROGRESS` after each chunk. The client's timeout counts the time since the last frame, not the total.
- **Cancelling**: while waiting, the client may send `CANCEL`; the server checks between chunks.
- **Broken connections**: the server drops the session; the client returns `SA_LLM_DISCONNECTED`. **An `EVAL` is never resent automatically**, because it is unknown whether it ran. After reconnecting, prefill again from an empty session.
- **One client**: new connections are refused while one exists.
- **Security**: the protocol has neither authentication nor encryption. It listens on the local address only by default and is reached through an SSH tunnel, never exposed to the network directly.

Every step returns the full logits: about 600 KB for a vocabulary of some 150,000, in theory about 5 ms over gigabit Ethernet; acceptable for functional verification.

**Implementation (S3)**:

| Part | File | Notes |
|---|---|---|
| Protocol | `compiler/runtime/llm/sa_llm_proto.h` | Frame header `{u32 length, u32 type}`; `HELLO` / `HELLO_OK` (protocol version, ABI, model information, the whole `manifest.json` of the bundle), `EVAL`, `PROGRESS`, `TRUNCATE`, `RESET`, `RESULT` (status, `n_past`, error message, logits), `CANCEL` |
| Server | `compiler/runtime/llm/sa_llm_server.c` (`sa-llm-server`) | Single-threaded; `poll` waits for the listening socket and the current client together. During an eval, the engine's `on_chunk` sends `PROGRESS` (one per prefill chunk and per decode step), and `should_cancel` reads `CANCEL` without blocking and checks for a broken connection, upon which the eval is cancelled and the session dropped (`reset`). A second client gets `BUSY` at once and is closed. After `DEVICE_LOST` it answers, then exits with status 3 |
| Client | `compiler/runtime/llm/sa_llm_remote.c` (`libsa_llm_remote.so`) | Exports the same 12 functions as `libsa_llm.so`; depends on libc only, no IREE. While waiting for an answer it asks `should_cancel` every 20 ms; no frame at all for `SA_LLM_REMOTE_TIMEOUT_MS` (120 s by default) counts as a broken connection. After that every call returns `DISCONNECTED`, and only `sa_llm_reset` connects again (an empty session); after `DEVICE_LOST`, `reset` likewise connects to the new server |
| Starting on the board | `compiler/scripts/board_sa_llm_server.sh` | Runs `sa-llm-server` under the launcher; `LOOP=1` starts it again after it exits (which reloads the overlay and the firmware) |
| llama.cpp | The patch | `--sa-endpoint tcp://HOST:PORT` goes into the same `sa_bundle` field; `build_llama_sa.sh remote` builds a host version linked with `libsa_llm_remote.so`. After `DISCONNECTED` / `DEVICE_LOST`, `llama_sa_memory` first calls `reset` before its next eval (remote: reconnects) instead of failing for good |

### 8.3 Deployment risks per framework

| | Board (mode L) | Host (mode R) |
|---|---|---|
| **llama.cpp** | Low: C/C++, few dependencies, loads no weights | Low: only the remote client is added |
| **vLLM** | **High**, see below | Low: a standard x86 environment |

The problems of vLLM on the board:

| Item | Situation |
|---|---|
| Memory | 4 GB in total, of which the device memory pool takes 1280–1536 MiB. **Measured** (2026-12-18, idle, no model running): `free -m` shows 3910 MB in total, 1801 MB available, for the framework, Python and PyTorch |
| Python | **Measured**: Ubuntu 22.04.5 LTS; the system Python and the PYNQ venv (`/usr/local/share/pynq-venv`) are both 3.10.12; the vLLM baseline needs ≥ 3.11, < 3.15, so another Python would have to be installed |
| CPU | **Measured**: 4 Cortex-A53 cores (CPU part `0xd03`). Whether vLLM's prebuilt aarch64 packages run on them is **not confirmed** |

**Decision (2026-12-19): vLLM does not go on the board; mode R is its deployment.** This weighs benefit against cost; it was not tried on the board and is no proof that it cannot work. The reasons:

- vLLM is normally deployed on a host, and S4 already does that.
- There is no clear gain in speed: with greedy sampling, vLLM on the host adds only 0.2–0.7 ms per token to calling the engine directly (§11). On the board it would save the few milliseconds of sending the logits over the network, but scheduling and sampling would then run on the A53.
- vLLM's main strength is continuous batching of many requests, while the engine has one KV and serves one request at a time.
- A board that serves on its own is already covered by llama.cpp on the board (S2), which offers an OpenAI-compatible API as well.

Should it be needed later, the plugin's mode with the engine inside the process (`SA_BUNDLE`) already passes V1 on the simulator; what remains is mostly the environment in the table above.

## 9. Optional experiment: a ggml backend at the operator level

The purpose is not a product feature but a research question: **how much does the range the compiler can see influence performance and the best hardware?**

| Level | What the device executes | Optimizations kept |
|---|---|---|
| G1 | A single `MUL_MAT` | Optimizations within an operator: tiling, GEMV, double buffering, etc. |
| G2 | A recognized FFN subgraph | Plus the FFN fusion |
| G3 | This design's main line (the whole model) | All |

A comparison must use the same weight quantization and account separately for ARM computation, submission overhead and device time. G1 needs the GGUF's block-quantized weights converted to one scale per channel, and a new matmul kernel interface. It is started only when the main line is complete and a paper really needs the data.

## 10. Tests

### 10.1 Engine (E)

The reference is the logits of the original `sa-llm-run` (before the rework) on the same bundle. Unless stated otherwise, results must agree **byte for byte**.

| No. | Content |
|---|---|
| E1 | One prompt + greedy generation, as the reference |
| E2 | Prompt lengths 1, M−1, M, M+1, 2M, 2M+1, and close to `n_ctx` |
| E3 | The same prompt split over several `eval`s gives the same as in one |
| E4 | Chunked prefill and token-by-token decode give the same |
| E5 | Truncating to n and continuing gives the same as prefilling the first n tokens anew and continuing; n covers the boundaries of chunks and of `attention_pad` |
| E6 | Requests A → B → A: both runs of A give the same, with B longer than A |
| E7 | Beyond `n_ctx` an error is returned and the session stays usable |
| E8 | An injected command error: `DEVICE_ERROR`; after reset the results are those of the reference |
| E9 | A bundle whose hashes, tokenizer or target configuration do not match is refused. **Passed in S0** (`compiler/tests/test_manifest.py`, see §11) |
| E10 | Creating sessions and generating over and over: memory does not keep growing |
| E11 | An injected timeout: `DEVICE_LOST`, later calls fail at once; recovers after restarting firmware and process |

E5 and E6 are the most important tests of this design: they show that old KV does not influence new results. They are run on every supported model.

### 10.2 Frameworks (V / L)

| No. | vLLM | llama.cpp |
|---|---|---|
| 1 | Greedy as the engine | Greedy as the engine |
| 2 | A long prompt sent in several steps | `n_batch` smaller than the prompt |
| 3 | Two concurrent requests queue, without influencing each other | Two concurrent requests queue |
| 4 | Cancelled while generating, the next request is right | Multi-turn chat reuses the KV, as if recomputed in full |
| 5 | Streaming, stop strings, EOS, `max_tokens` | Regenerating, editing earlier messages |
| 6 | Sampling with a fixed seed repeats | Grammar / JSON schema |
| 7 | Logprobs as computed directly from the logits | Context full: an error, the service does not exit |
| 8 | Unsupported parameters are refused explicitly | The startup probe, with and without `--no-warmup` |

V2 lowers `max_num_batched_tokens` and L2 lowers `n_batch`, to check specifically that splitting the prompt does not change the result.

### 10.3 Remote (R)

| No. | Content |
|---|---|
| R1 | E1–E7 through the remote client, byte for byte as local |
| R2 | `PROGRESS` keeps arriving during a long prefill; no false timeout |
| R3 | A prefill cancelled midway; later requests are right |
| R4 | The connection breaks in a prefill and in a decode: both ends recover, nothing runs twice |
| R5 | A different protocol version or `n_past` is refused |
| R6 | A second client is refused explicitly, without affecting the first |
| R7 | After `DEVICE_LOST` on the board the server exits and is started again; the host reconnects and recovers |

### 10.4 Order

Each stage is checked with a small model on the simulator first, then on the board. The board must agree with the simulator byte for byte, and mode R with mode L. Performance is no criterion for the framework tests, but device time, network time and framework overhead per token are recorded.

## 11. Plan

```text
S0 preparation → S1 engine → S2 llama.cpp on the board → S3 llama.cpp on the host
                                                                  ↓
                 S6 RV32 steps (optional) ← S4 vLLM on the host      (S5 vLLM on the board: not done)
```

| Stage | Content | Done when | Rough estimate |
|---|---|---|---|
| **S0** | `manifest.json` and its checks; the small experiments of §13 | E9 passes; the approaches for the vocabulary GGUF and the shared library are confirmed | 3–5 days |
| **S1** | The engine (`arm` backend) and the first-version changes of §4.9; `sa-llm-run` uses it | The E group passes on the simulator and on the board; no regression in the existing tests | 1–2 weeks |
| **S2** | The llama.cpp patch, **deployed on the board** | The L group passes on the board; multi-turn chat works in a browser | 2–3 weeks |
| **S3** | `sa-llm-server` and the remote client; **llama.cpp deployed on the host** | The R group passes; the L group's results are those of S2 | 1–2 weeks |
| **S4** | The vLLM plugin, **deployed on the host** | The V group passes | 1–2 weeks |
| ~~S5~~ | ~~vLLM deployed on the board~~ | **Not done** (§8.3) | — |
| **S6** (optional) | The `rv32` backend | Logits byte for byte as with the `arm` backend | A project of its own |

The times were estimates for one person, not based on measurements.

**S0 results** (2026-12-18, done):

| Item | Result |
|---|---|
| `manifest.json` | `compiler/tests/stage_manifest.py` (`write` / `check`). Generated for the 4 v3.14 bundles; the checks pass on the host and on the board |
| E9 | `compiler/tests/test_manifest.py`: starting from the SmolLM2 and Gemma bundles, each of these is refused: a changed tokenizer vocabulary, the `sa.vmfb` of another model, a changed context or chunk length in `sa_args.txt`, changed end tokens, an overlay with D = 8 / half the SPAD / 2 GEMV ports, a missing `.hwh`, a truncated parameter file, a parameter file with 1 byte changed (found with `--full` only), a missing manifest. The unchanged bundles pass; `hf_tokenizer.py` on the board agrees with the reference encoding |
| §13, item 1: vocabulary GGUF | Usable, but the patch has to add the memory and the logits buffer to a `vocab_only` context (§7.1). Experiment programs: `integrations/llama.cpp-sa/vocab_probe.cpp`, `check_vocab.py` |
| §13, item 6: shared library | Feasible. Links directly on the host; aarch64 needs the glibc shim, with which `dlopen` and calls succeed on the board (§4.8). No model had been run through the shared library on the board yet (that needs the overlay loaded; left to S1) |

**S1 results** (2026-12-18):

| Item | Result |
|---|---|
| Build | `sa_llm` (static, linked by `sa-llm-run`) and `libsa_llm.so` (exports only the 12 `sa_llm_*` functions; on aarch64 needs GLIBC_2.34 at most). `sa_llm_shared` added to the targets of `build_sa_runtime.sh` |
| `sa-llm-run` unchanged | SmolLM2: with a prompt of 20 tokens + 3 generated, tokens and logits byte for byte as before the rework. Gemma's `--prefill_all_out`: the logits of every row and the last row byte for byte. `run_tests.sh hfgen` passes |
| E group (`test_llm_engine.py`, SmolLM2, simulator, 712 s) | Reference: the logits of 40 positions from token-by-token decode in the original `sa-llm-run`. E1 (prompt + greedy generation), E2 (lengths 1, 15, 16, 17, 32, 33), E3 (4 evals), E5 (truncated to 16, 15, 17, 5, 33 and continued, with short and long appends), E6, E7 (beyond `n_ctx`, beyond the vocabulary), cancelling (after the first chunk, then done again), E10 (RSS unchanged over 8 cycles): **all byte for byte** |
| Board (KV260, `board_llm_engine.sh`, 4 v3.14 bundles) | `sa-llm-run` on the engine against the bundles' original version: prompt of 40 tokens + 8 generated, tokens and logits byte for byte (4/4). The E group as above **passes on all 4 models**; reference: token-by-token decode of the bundle's own `sa-llm-run`. 24–146 s per model |
| What is timed | On the first board run, the engine version reported decode steps 3–7 ms longer than before (smollm2 37.7 → 40.8, qwen3 126.7 → 131.9, llama 215.9 → 219.9, gemma 57.3 → 64.3), growing with the vocabulary. The reason was the range timed: originally only `iree_vm_invoke`, without preparing the input buffers or reading back the logits (1 MB per step for gemma, from uncached device memory), while one `eval` includes both. The engine now records `last_invoke_s` and `last_transfer_s` separately, and the step time of `sa-llm-run` uses the former only, as before (measured again on the board: smollm2 37.7 / 37.8, qwen3 126.8 / 126.7, llama 216.0 / 215.9, gemma 57.3 / 57.2 ms). For a framework, preparing inputs and reading back is a real cost of every token, about 1–7 ms, and should be counted |
| E2 close to `n_ctx` (`NEAR_CTX=1`) | Prompts of 2047 / 2048 tokens (smollm2) and 511 / 512 (gemma) complete normally; 1 more token then returns `CONTEXT_FULL`. This checks completion only, without a byte comparison against a reference |
| Fault injection | The driver checks the environment variable `SA_FAULT` before submitting a batch list (for tests only; cleared after it fired once): `error` turns the first descriptor into an invalid opcode, `hang` into a `JUMP` to itself |
| E8 (4 models on the board; SmolLM2 on the simulator too) | Returns `DEVICE_ERROR`, with the driver's `INTERNAL` status and "FETCH shape error" in the message; the session then refuses `eval` and `truncate`; after `reset`, prefill and decode agree with the reference byte for byte. **IREE v3.14 passes the driver's status through unchanged, and the HAL device stays usable after the error** (an open question of §4.9); after the firmware reset the accelerator unit, commands run as usual |
| E11 (SmolLM2, board) | `DEVICE_LOST` after 10.0 s (the driver's `DEADLINE_EXCEEDED`, "entry 8 not completed"); later `eval`, `reset` and `truncate` all return `DEVICE_LOST` within 0.1 ms; the process exits without waiting for the device (`sa_llm_close` does not release the IREE device after `DEVICE_LOST`, which would wait forever). After starting the launcher again (overlay reloaded, firmware restarted) the CLI comparison passes byte for byte: the board recovers without a reboot |

**S2 results** (2026-12-19): `test_llama_sa.py` (the L group) goes through `llama-server`'s HTTP API; the reference is prefill + greedy generation in `sa-llm-run` (shown by the E group to equal the engine byte for byte), and the generated tokens are compared. Prompts are pseudo-random token ids (sent as token arrays, without BOS). The server may stop early at an end token; its output then only has to be a prefix of the reference.

| No. | Content | Simulator (SmolLM2) | Board (4 models) |
|---|---|---|---|
| L1 | Prompt of 20 tokens + 4 generated greedily | Pass | Pass |
| L2 | `-b 16 -ub 16`: a prompt of 40 tokens in 3 decodes | Pass | Pass |
| L3 | Two requests at once (`-np 1`, queued) | Pass | Pass |
| L4 | The next turn: only the 7 new tokens of 30 are computed, the result as if all were recomputed | Pass | Pass |
| L5 | Regenerating (computes 1 token only); with the token at index 10 changed, truncated at the change, 10 computed | Pass | Pass |
| L6 | Grammar, JSON schema | Pass | Pass |
| L7 | A prompt beyond the context: HTTP 400, the server goes on, the next request is right | Pass | Pass |
| L8 | The startup probe finds partial removal supported; the first request under `--no-warmup` is right | Pass | Pass |
| L9 | A device error in a request (`SA_FAULT_FILE=error`): HTTP 500 "Compute error", the server goes on, the next request is right | Pass | Pass |
| — | `/v1/chat/completions` streamed | Pass | Pass |

- 44–252 s per model on the board (including 6 reference generations); the server starts in 2–5 s (opening the engine includes loading the weights).
- Decode time per token reported by `llama-server`: SmolLM2 42.0, Qwen3 135.1, Llama 222.7, Gemma 70.1 ms; `sa-llm-run`, which times the model call only, has 37.7, 126.8, 216.0 and 57.3 ms. The difference of 4–13 ms is reading back the logits and llama.cpp's sampling on the A53, growing with the vocabulary (262144 for Gemma).
- **Prompt cache**: `llama-server` keeps a prompt cache in memory by default and calls `state_read` when it switches to a cached conversation; this implementation then evaluates its tokens again, and that time is not in the request's timings. When the device fails during the restore, the server logs "failed to load prompt from cache", processes the prompt from the beginning, and the request still succeeds (seen on the simulator).
- **Interactive use**: `serve_llama_sa.sh <model>` (on the board, as root) starts `llama-server` under the launcher. Measured with Llama: up in 51 s (including loading the overlay and allocating the window of 1259 MB), the web UI returns 200, `/v1/chat/completions` answers "The capital of France is Paris." at 223 ms per token. A browser reaches it through `ssh -L 8080:127.0.0.1:8080`; multi-turn chat is confirmed (see below).
- The problems met while testing were all on the side of the tests: the `tokens:` line of `sa-llm-run` contains `generate + 1` generated tokens; `ignore_eos` masks the end tokens, which changes the greedy result, and conflicts with grammars, so it cannot be used for the comparison.

**S2, multi-turn chat in the browser** (2026-12-19, tried by the user): `llama-server` on the board (Llama-3.2-1B-Instruct, `serve_llama_sa.sh llama`) through an SSH tunnel, 6 turns of one conversation in its own web UI, the context growing to 430 tokens. No errors in the log; each turn computes only its 9–23 new tokens and reuses the KV for the rest; decode takes 223–238 ms per token. The log shows no regenerating, editing of the history or stopping midway; L5 covers regenerating and editing.

**S3 results** (2026-12-19):

| No. | Content | Simulator (SmolLM2) | Board (4 models) |
|---|---|---|---|
| R1 | `test_llm_engine.py --serve`: the E group (with E8) through the remote client, logits byte for byte as the local reference | Pass (24 checks) | Pass (client and server both on the board, over the loopback address) |
| R2 | With a timeout of 1/3 of the prefill's total time (SmolLM2 0.50 s, Qwen3 1.30 s, Llama 1.94 s, Gemma 0.45 s; a prefill of 6 chunks takes 1.3–5.8 s) only `PROGRESS` keeps it alive; a timeout shorter than a chunk returns `DISCONNECTED`, then it reconnects and the result is right | Pass | Pass |
| R3 | Cancelled midway in a prefill: `CANCELLED`, `n_past` unchanged, the next eval is right | Pass | Pass |
| R4 | Cut by a TCP proxy in the test, at the first `PROGRESS` of a prefill and after a decode step has run: `DISCONNECTED`, nothing resent; after `reset` reconnects the results are right; in the server's log every EVAL ran once only | Pass | Pass |
| R5 | Protocol version 99: `INCOMPATIBLE` and closed; `n_past` different from the server's: `INVALID_ARG`, not run | Pass | Pass |
| R6 | A second client: `BUSY`; the first goes on as usual | Pass | Pass |
| R7 | `SA_FAULT_FILE=hang`: `DEVICE_LOST` after 10.0 s, the server exits with status 3; after launcher and server were started again, the client's `reset` reconnects and the results are right | — (the simulator would hang) | Pass (SmolLM2) |
| L group (remote) | `llama-server --sa-endpoint` on the host runs L1–L9 and the chat through `sa-llm-server`; reference: greedy generation on the remote engine | Pass | Pass: `llama-server` on the host through an SSH tunnel to `sa-llm-server` on the board; in every test on all 4 models the tokens are exactly those of S2 (the framework on the board) |

- Decode time per token reported by `llama-server` in mode R: SmolLM2 44.5, Qwen3 141.2, Llama 227.7, Gemma 79.1 ms, which is 2.5–9 ms more than in mode L (42.0, 135.1, 222.7, 70.1 ms): the time to send the logits back through the tunnel (1 MB for Gemma), partly offset by sampling on the host.
- `sa-llm-server` starts in 29 s on the board (SmolLM2, including the launcher loading the overlay). Test scripts: `compiler/tests/test_remote.py` (R2–R7), `compiler/scripts/board_remote.sh` (R1–R7 on the board); the remote mode of the L group is `test_llama_sa.py --serve` (simulator) or `--endpoint ... --fault-cmd ...` (board).
- Before testing on the board, make sure no other process is using the device: every start of the launcher reloads the overlay, and a running server loses its device state (in one case a running `llama-server` hung and could only be ended with KILL).

**S4 results** (2026-12-19, vLLM on the host):

| No. | Content | Simulator (SmolLM2) | Board (4 models, through an SSH tunnel) |
|---|---|---|---|
| V1 | Greedy as calling the engine directly (the tokens are also those of S2 and S3) | Pass; also with the engine inside the process | Pass |
| V2 | `--max-num-batched-tokens 24`: a prompt of 40 tokens in two steps | Pass | Pass |
| V3 | Two concurrent requests, queued | Pass | Pass |
| V4 | The connection dropped while generating and during a prefill; the next request is right | Pass | Pass |
| V5 | Streaming, stop string, EOS, `max_tokens` (the EOS is forced with `logit_bias`) | Pass | Pass |
| V6 | A fixed seed repeats, another seed gives another result | Pass | Pass |
| V7 | Logprobs as computed directly from the engine's logits (error < 1e-5) | Pass | Pass |
| V8 | `prompt_logprobs`, a prompt beyond the context, a token outside the vocabulary: 4xx, the service goes on | Pass | Pass |
| V9 | An injected command error: computed again automatically, right; the server restarted (simulator), or started again after the device hung (board): reconnects, computes again, right | Pass | Pass |
| Others | JSON schema; chat (of the four models only Llama's tokenizer has a chat template) | JSON schema passes | Pass |

- The second disconnection of V4 comes 1 s after the request is sent: the simulator and the larger models are then still in the prefill, while SmolLM2 on the board is already decoding.
- Decode time per token on the board (median of 40 tokens, host through an SSH tunnel):

  | Model | Engine called directly | vLLM greedy | vLLM top-p 0.9 |
  |---|---|---|---|
  | SmolLM2 | 44.8 ms | 45.5 ms | 52.1 ms |
  | Qwen3 | 144.7 ms | 145.1 ms | 156.4 ms |
  | Llama | 227.9 ms | 228.1 ms | 242.0 ms |
  | Gemma | 79.9 ms | 80.2 ms | 115.2 ms |

  With greedy sampling vLLM's overhead is 0.2–0.7 ms; top-p sorts the whole vocabulary and generates noise for it, so it grows with the vocabulary (262144 for Gemma).
- Recovering from a hung device (`DEVICE_LOST` → started again by `LOOP=1` → reconnected and computed again) takes 23–53 s; with Llama and a cold file cache it took 125 s, which is why `SA_RECONNECT_S` defaults to 300 s.
- Unit tests of the sampling: `test_sampling.py` (9 tests, no device needed). The V group: `test_vllm_sa.py`; for the board, `board_vllm_sa.sh` starts the server, the tunnel and the tests.

Two things met while implementing: `iree_flags_parse` modifies the argument strings in place, so synthesized arguments must be in writable buffers; `sa_llm_close` does not release the device context (a process singleton), so the connection to the simulator closes only when the process exits.

**Why this order**:

- S2 has one board and one process, where errors are easiest to locate; it first shows that "framework → engine → FPGA" works.
- S3 adds only the network, with S2's results to compare against byte for byte.
- S4 reuses the remote channel verified in S3 and adds only the vLLM plugin.

**Stop conditions**:

- E5 or E6 fails in S1: first find the problem in the KV or the compiler; do not enter S2.
- S3 differs from S2: first fix the remote layer; do not enter S4.

### Where the code is

```text
compiler/runtime/llm/            # sa_llm.h, sa_llm.c, sa_llm_internal.h, CMakeLists.txt (S1); glibc_compat.c;
                                 #     S3: sa_llm_proto.h, sa_llm_server.c (sa-llm-server), sa_llm_remote.c (libsa_llm_remote.so)
compiler/tests/test_remote.py    # R2–R7 (S3); R1 is test_llm_engine.py --serve
compiler/scripts/board_remote.sh, board_sa_llm_server.sh   # S3 on the board
compiler/runtime/tools/sa_llm_run.c   # now calls the engine
compiler/tests/stage_manifest.py # generates and checks manifest.json (S0)
compiler/tests/test_manifest.py  # E9 (S0)
compiler/tests/test_llm_engine.py # E1–E7, E10 (S1)
compiler/scripts/board_llm_engine.sh # S1 on the board
integrations/vllm_sa/            # S4: the vLLM plugin vllm_sa/{platform,worker,sampling,engine}.py, BASE_COMMIT, install_vllm_sa.sh,
                                 #     test_vllm_sa.py (V group), test_sampling.py, board_vllm_sa.sh
integrations/llama.cpp-sa/       # S2: llama.cpp-sa.patch, BASE_COMMIT, build_llama_sa.sh, kv260-toolchain.cmake,
                                 #     test_llama_sa.py (L group), board_llama_sa.sh; S0's vocab_probe.cpp, check_vocab.py
integrations/llama.cpp/          # llama.cpp's sources (clone of the baseline, not committed)
integrations/vllm/               # vLLM's sources (clone of the baseline, not committed)
```

## 12. Risks

| Risk | Consequence | Answer |
|---|---|---|
| Old KV is read after a truncation or in a new request | Wrong results without an error | E5 and E6 on every model; recompute if they fail |
| The frameworks' internal interfaces change | The plugin or the patch breaks | Pinned baselines; thin adapters, with the logic in the engine |
| The firmware hangs | Service unavailable | Recognized as `DEVICE_LOST`, then exit; firmware and process are restarted from outside |
| A whole prefill takes long | False timeouts, or no timely cancelling | Timeouts based on progress; cancelling checked between chunks |
| The two remote ends disagree | Wrong results | Every request checks `n_past`; a broken connection drops the session |
| IREE's symbols or threads clash with the framework's | Crashes or deadlocks | Export `sa_llm_*` only; loading tests in a separate process |
| Different tokenizers | Wrong output from a program that seems fine | Compare the encodings of probe strings when loading |
| The GGUF's vocabulary size differs from the length of the logits | Out-of-bounds access or shifted tokens | Refuse to load when they differ |
| One sequence only, so requests queue | Later requests wait long | Limit `max_tokens`; document that concurrency is not supported |
| Granite has no chunked prefill | Long prompts are slow | Accepted in the first version, until there is an MoE prefill |

## 13. Open questions

1. ~~Is a GGUF made with `--vocab-only` enough to create a llama.cpp context?~~ Confirmed: it is, but without memory and logits buffer, which the patch adds (§7.1).
2. ~~Does vLLM fail on the quantization format before the worker starts when it reads a HuggingFace configuration with a `quantization_config`?~~ Confirmed: no; the three W8A8 models are recognized as `compressed-tensors` and start normally.
3. ~~Can vLLM's own sampler be used without its GPU model runner?~~ Confirmed: not in a pure Python installation, it needs compiled kernels; implemented separately instead (§6.8).
4. ~~Can vLLM be installed and started on the KV260? How much memory does it really use?~~ No longer needed, not verified: S5 will not be done (§8.3).
5. For a short append after a truncation, is decode or an overlapping prefill faster? What should the threshold be?
6. ~~Can the existing IREE static libraries be linked into a shared library with `-fPIC` as they are?~~ Confirmed: yes; aarch64 needs the glibc shim (§4.8).
7. Within one length step, is the command list of a prefill independent of the start position? (Needed for S6 only.)

Items 1 and 6 were settled in S0, items 2 and 3 in S4; item 4 was dropped with S5.

## References

**This project**

- [`sa_llm_run.c`](../compiler/runtime/tools/sa_llm_run.c): the original prefill / decode loop
- [`hf_generic.py`](../compiler/frontend/hf_generic.py): KV cache, attention mask and exported functions
- [`sa_context.h`](../compiler/runtime/sa/sa_context.h): the device context
- [`sa_sim_server.py`](../compiler/sim/sa_sim_server.py): the functional simulator's server
- [`board_launcher.py`](../compiler/runtime/test/board_launcher.py): starting on the board
- [`results_v2.3.md`](../docs/results_v2.3.md), [`results_v2.4.md`](../docs/results_v2.4.md), [`iree_compiler_plan.md`](../docs/iree_compiler_plan.md) §8.24 (board measurements on IREE v3.14)

**Frameworks**

Local sources (the baselines):

- vLLM's plugin documentation: [`vllm/docs/design/plugin_system.md`](vllm/docs/design/plugin_system.md)
- vLLM's `WorkerBase`: [`vllm/vllm/v1/worker/worker_base.py`](vllm/vllm/v1/worker/worker_base.py); the executor's calls: [`vllm/vllm/v1/executor/abstract.py`](vllm/vllm/v1/executor/abstract.py)
- vLLM's scheduler output: [`vllm/vllm/v1/core/sched/output.py`](vllm/vllm/v1/core/sched/output.py)
- llama.cpp's `llama_memory_i`: [`llama.cpp/src/llama-memory.h`](llama.cpp/src/llama-memory.h)
- llama.cpp's `llama_context`: [`llama.cpp/src/llama-context.cpp`](llama.cpp/src/llama-context.cpp); `llama_process`: [`llama.cpp/include/llama.h`](llama.cpp/include/llama.h)
- llama.cpp's startup probe: `common_context_can_seq_rm` in [`llama.cpp/common/common.cpp`](llama.cpp/common/common.cpp)

The commits on GitHub: [vLLM `9d96fcd576`](https://github.com/vllm-project/vllm/tree/9d96fcd5760a4a0074caddcc058838662ade2de9), [llama.cpp `87a9305f0`](https://github.com/ggml-org/llama.cpp/tree/87a9305f08205364d0b1c3fcee77ef72f6477501)
