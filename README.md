# Torch2RISCV-accelerator

**An MLIR/IREE compiler backend that runs unmodified HuggingFace LLMs on a custom FPGA accelerator: compiler, runtime, firmware and RTL in one repository.**

<p align="center">
  <img src="docs/images/demo.gif" width="720"
       alt="Chat in llama.cpp's web UI: Llama-3.2-1B, running on the KV260, answers what an FPGA is at about 4.4 tokens per second, shown in real time">
</p>

- **Whole models, no host fallback.** Four dense LLMs and one mixture-of-experts model compile from their HuggingFace code. Every executable of their prefill and decode graphs runs on the accelerator.
- **A real compiler, not a kernel library.** An out-of-tree IREE target backend with two custom MLIR dialects, tiling, local memory planning, scheduling and code generation.
- **Performance work driven by measurement.** Cross-operator fusion speeds up decode by 1.05–1.14× and prefill by 1.09–1.37× on identical hardware. Llama-3.2-1B decoded at about 91% of the peak weight-streaming bandwidth; a 250 MHz read bridge and a two-row GEMV, designed with the compiler, then raised decode by 1.36–1.81× (v3.1).
- **Serves through llama.cpp and vLLM.** Both connect to one engine on the board; their tokenizers, sampling and OpenAI-compatible APIs work as usual.
- **Bit-exact.** Board logits match a functional simulator bit for bit.
- **Fixes upstreamed to IREE.** [#25037](https://github.com/iree-org/iree/pull/25037) and [#25038](https://github.com/iree-org/iree/pull/25038) are merged; [#25059](https://github.com/iree-org/iree/pull/25059) (executable generalization) is under review.

## Results

AMD Kria KV260, 16×16 int8 array plus a 4-port streaming GEMV unit at 100 MHz, weights read through a 250 MHz bridge. W8A8 weights, int8 KV cache, one sequence (two sequences per step: 1.43–1.70× the tokens per second).

| Model | Decode (tok/s) | Prefill (tok/s) | PPL, board (fp32) |
|---|---:|---:|---:|
| SmolLM2-135M | 36.0 | 72.5 | 13.79 (13.48) |
| Gemma-3-270M | 26.9 | 79.7 | 43.59 (43.98) |
| Qwen3-0.6B | 12.5 | 25.7 | 18.58 (18.77) |
| Llama-3.2-1B | 8.35 | 16.7 | 13.56 (13.21) |
| Granite-3.1-1B-A400M (MoE) | 12.9 | – | 6.53 (6.39) |

Decode: wall time per step after a 32-token prompt. Prefill: device time of a 16-token chunk at attention length 64. PPL: teacher forcing on the board over two WikiText-2 windows of 2048 tokens (Gemma: 512). Numbers and logs: [v3.1](docs/results_v3.1.md); methodology: [v2.3](docs/results_v2.3.md) for the dense models' speed, [v2.4](docs/results_v2.4.md) for Granite and quality.

## How it works

```mermaid
flowchart TD
    A["HuggingFace model (PyTorch)"] --> B["Frontend: W8A8, int8 KV cache, torch.export"]
    B --> C["IREE: Linalg, dispatch formation"]
    C --> D["sahl dialect: kernel selection, tiling, local memory planning, scheduling"]
    D --> E["sahw dialect: accelerator commands"]
    E --> F["Executable: 64-byte descriptor templates"]
    F --> G["IREE HAL driver (C, on the ARM)"]
    G --> H["Firmware on a PicoRV32 control core"]
    H --> I["Accelerator: systolic array, streaming GEMV, vector engine, SFU, DMA"]
    F -. "same executable" .-> J["Functional simulator (bit-exact)"]
```

| Layer | What is here | Where |
|---|---|---|
| Frontend | generic rewrites of HuggingFace decoders, prefill / decode export | [`compiler/frontend`](compiler/frontend) |
| Compiler | the `sa` IREE target backend, `sahl` / `sahw` dialects | [`compiler/plugins/sa`](compiler/plugins/sa) |
| Runtime | IREE HAL driver with board and simulator transports | [`compiler/runtime/sa`](compiler/runtime/sa) |
| LLM engine | prefill / decode steps, KV cache reuse, local or over TCP | [`compiler/runtime/llm`](compiler/runtime/llm) |
| Integrations | llama.cpp patch, vLLM platform plugin | [`integrations`](integrations) |
| Firmware | command ring, on-device decode loop | [`firmware`](firmware) |
| Hardware | accelerator RTL, KV260 overlay | [`rtl/sysarray`](rtl/sysarray), [`boards/kv260`](boards/kv260/README.md) |

## llama.cpp and vLLM

The framework keeps the tokenizer, chat template, sampling and API. The engine on the board (`libsa_llm`) holds the weights and the KV cache and runs the prefill and decode steps.

- **llama.cpp**, with a small patch: on the board, with its web UI, or on an x86 host with the board behind it.
- **vLLM**, with an out-of-tree plugin and no change to its source: on an x86 host with the board behind it.

<p align="center">
  <img src="integrations/figures/architecture.png" width="640"
       alt="llama.cpp and vLLM on an x86 host connect over TCP to a KV260 board; on the board, llama.cpp or a small server calls one engine, which runs the model through the IREE runtime on the PicoRV32 and the systolic array">
</p>

Decode through the frameworks, greedy, in tok/s:

| Model | llama.cpp on the board | llama.cpp on a host | vLLM on a host |
|---|---:|---:|---:|
| SmolLM2-135M | 23.8 | 22.5 | 22.0 |
| Gemma-3-270M | 14.3 | 12.6 | 12.5 |
| Qwen3-0.6B | 7.4 | 7.1 | 6.9 |
| Llama-3.2-1B | 4.5 | 4.4 | 4.4 |

These are lower than in the results above because they include reading the logits back, sampling and, from a host, the network. In greedy tests the tokens are identical to calling the engine directly. → [Design, usage and test results](integrations/llama_vllm_framework_integration.en.md)

## Engineering highlights

**Finding the bottleneck, then changing both sides.** Decode was limited by weight bandwidth, not arithmetic. A streaming GEMV unit that bypasses local memory, with the compiler support to target it, took Qwen3-0.6B decode from 2.22 to 6.28 tok/s (2.8×). Later compiler work, including fusion, brought it to 7.94. → [GEMV design](docs/k2b_gemv_design.md)

**Fusion guided by a performance model.** A model calibrated on board counters estimated the upper bound of each candidate fusion first. Three were built. The remaining candidates are worth a few percent at most, so the work stopped there. → [Fusion design](docs/fusion_design.md)

**Tracking down a miscompile in IREE.** Prefill output was uncorrelated with decode although every dispatch checked out alone. Bisecting dispatches between accelerator and host led to the merging of `scf.index_switch` ops in IREE, now fixed upstream. → [Patches and history](compiler/patches/iree/README.md)

**Mixture of experts without host round trips.** Expert weights are selected by device-computed offsets, and the router's Top-8 runs as compiler-generated RISC-V code on the control core. → [MoE lowering](docs/moe_native_lowering_design.md)

## Verification

| Level | Check |
|---|---|
| Pass | lit tests |
| Code generation | a golden corpus of about 4,000 dispatches, compared byte for byte |
| Dispatch | source semantics executed independently, compared with the simulator |
| Model | simulator vs. board logits, prefill vs. decode, bit-exact |
| Frameworks | llama.cpp and vLLM vs. the engine called directly, same tokens; injected device faults |
| Quality | perplexity, top-1 agreement and KL against fp32 |

## Getting started

| Goal | Start here |
|---|---|
| Build the compiler and run on the simulator (no board needed) | [`compiler/README.md`](compiler/README.md) |
| Set up a KV260 | [`boards/kv260/README.md`](boards/kv260/README.md) |
| Serve a model through llama.cpp or vLLM | [Integration guide](integrations/llama_vllm_framework_integration.en.md) |
| Follow one operation through every pass | [Dispatch walkthrough](docs/dispatch_walkthrough.md) |

Building `iree-compile` from source takes 1–2 hours with 4 jobs.

## Limitations and next steps

- One sequence at a time, also through llama.cpp and vLLM, where further requests queue; contexts up to 2048 tokens (Gemma: 512).
- Granite has no chunked prefill yet, so its prompt is processed token by token.
- Only models compiled ahead of time; llama.cpp cannot run arbitrary GGUF files on the accelerator.
- Two sequences served through llama.cpp (`-np 2`) and vLLM on bundles exported with `--slots 2`
  (2026-12-30, [design and results](docs/two_sequence_serving_design.md)).
- Planned: CI. See [future work](docs/future_work.md).

## Documentation

- **Results**: [v3.1](docs/results_v3.1.md) · [v3.0](docs/results_v3.0.md) · [v2.4](docs/results_v2.4.md) · [v2.3](docs/results_v2.3.md) · [v2.2](docs/results_v2.2.md)
- **Compiler**: [dialects](docs/sahl_sahw_dialects.md) · [compiler design](docs/iree_compiler_plan.md) · [model generality](docs/generality_implementation_plan.md) · [local memory planning](docs/local_memory_planning.md) · [RISC-V backend](docs/riscv_backend_design.md)
- **Integrations**: [llama.cpp and vLLM](integrations/llama_vllm_framework_integration.en.md)
- **Hardware**: [accelerator design](docs/double_buffer_design.md) · [instruction encoding](docs/custom_isa_encoding.md) · [memory model](docs/memory_model.md)
- **Learning paths**: [compiler](docs/compiler_learning_path.md) · [LLM inference](docs/llm_learning_path.md) · [hardware](docs/hardware_learning_path.md) · [MoE](docs/moe_learning_path.md) · [multi-row GEMV and control-core local memory](docs/multirow_itcm_learning_path.md)
- **History**: [project phases, the PYNQ-Z1 version and earlier results](docs/project_history.md)

## Acknowledgements

Built on [IREE](https://github.com/iree-org/iree), [MLIR](https://mlir.llvm.org/), [torch-mlir](https://github.com/llvm/torch-mlir) and [PicoRV32](https://github.com/YosysHQ/picorv32). The first PYNQ bring-up started from [RISC-V-On-PYNQ](https://github.com/drichmond/RISC-V-On-PYNQ) and [RISCV-on-PYNQ-Z2](https://github.com/JacoboJin/RISCV-on-PYNQ-Z2).

## License

This project is licensed under the [Apache License 2.0 with LLVM Exceptions](LICENSE) (`Apache-2.0 WITH LLVM-exception`), the same license as LLVM and IREE.

Some parts are third-party work, or derived from it, and keep their own licenses:

| Part | Origin | License |
|---|---|---|
| [`rtl/picorv32`](rtl/picorv32) | PicoRV32 | ISC |
| [`rtl/ip`](rtl/ip), PicoRV32 subsystem script | RISCV-on-PYNQ-Z2 | MIT (`nobuild.mk`: BSD 3-Clause) |
| HAL driver skeleton, [IREE patches](compiler/patches/iree) | IREE | Apache-2.0 WITH LLVM-exception |
| [llama.cpp patch](integrations/llama.cpp-sa) | llama.cpp | MIT |
| Tokenizer, checkpoint and reference model in [`llm`](llm) | llama2.c | MIT |

[NOTICE](NOTICE) has the exact files and copyright holders. Model weights, llama.cpp and vLLM are not included in this repository; they are downloaded separately under their own licenses.
