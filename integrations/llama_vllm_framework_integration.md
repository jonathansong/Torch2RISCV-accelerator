# Torch2RISCV-accelerator 与 llama.cpp / vLLM 集成方案

| 项目 | 内容 |
|---|---|
| 状态 | 设计草案 v1.9。**S0 已完成**；**S1 已实现，模拟器和板上验证通过**（2026-12-18，结果见 11 节；E 组除 E4 外均已逐项测试，E4 由其他测试间接覆盖）；**S2 已实现，L 组在模拟器和板上（4 个模型）通过**（2026-12-19，7.6、11 节；浏览器多轮对话已由用户试用确认）；**S3 已实现，R 组在模拟器和板上通过**（2026-12-19，8.2、11 节）；**S4 已实现，V 组在模拟器和板上（4 个模型）通过**（2026-12-19，6.8、11 节）；**S5 不做**（2026-12-19 决定，8.3）；S6（可选）尚未立项 |
| 日期 | 2026-12-19 |
| 目标 | 让 llama.cpp 与 vLLM 通过本项目的 Runtime 完成 LLM 推理 |
| 范围 | 单板、单序列；框架可运行在板子 ARM 或 x86 HOST；以功能正确为目标，不设性能目标 |
| 本项目基线 | `81ba666`（2026-12-11，IREE v3.14.0） |
| llama.cpp 基线 | `87a9305f0`（2026-12-18，master，`b13465` 之后 3 个提交）；源码在 `integrations/llama.cpp` |
| vLLM 基线 | `9d96fcd576`（2026-12-18，main，`v0.36.0rc0` 之后 379 个提交）；源码在 `integrations/vllm` |
| v1.9 变更 | S5（vLLM 上板）决定不做，理由见 8.3；vLLM 的正式部署方式为方式 R |
| v1.8 变更 | S4：vLLM 插件 `integrations/vllm_sa`（6.8）、V 组结果（11 节），13 节第 2、3 项的结论 |
| v1.7 变更 | S3：`sa-llm-server`、`libsa_llm_remote`、协议（8.2 实现）、llama.cpp 的 `--sa-endpoint`，R 组结果（11 节） |
| v1.6 变更 | S2：llama.cpp 补丁的实现（7.6）、驱动的 `SA_FAULT_FILE`（4.9）、L 组结果（11 节） |
| v1.5 变更 | S1：Engine（`compiler/runtime/llm/`）与 `sa-llm-run` 的改造（4.1、4.8）；模拟器上的 E 组结果（11 节） |
| v1.4 变更 | S0 完成：`manifest.json` 的实际格式与检查（5 节，E9 通过）；词表 GGUF 实验（13.1）和共享库实验（13.6）的结果，以及由此对 llama.cpp 补丁（7.1）和构建（4.8、4.9）的修改 |
| v1.3 变更 | 基线改为 `integrations/` 下已下载的源码，并按其核对全文：llama.cpp 的入口改为 `llama_process` / `llama_batch_ext`（7.1、7.2），`llama_memory_i` 的完整接口（7.3）；vLLM Worker 实际被调用的函数（6.4）；补充 IREE v3.14 上的板上实测（2.1、4.6、4.9）及板子的系统、Python、内存与 CPU（8.3）；目录改为 `integrations/` |
| v1.2 变更 | 新增 4.9 现有 runtime 的修改清单；4.5 区分命令出错与超时两种恢复方式；相应更新 API、测试、计划与风险 |
| v1.1 变更 | step 定义为“整个 prefill”或“一次 decode”；HOST 部署改为正式目标，新增远程 Engine；实施顺序改为先 llama.cpp（板子 → HOST），再 vLLM；新增 RV32 执行 step 的后续方案 |
| 存放位置 | `integrations/llama_vllm_framework_integration.md`（中文）；英文版为 `llama_vllm_framework_integration.en.md`，章节编号相同，内容修改时两份一起更新 |

标注说明：**[已有]** 表示仓库中已存在；**[拟议]** 表示本方案新增。文中的框架行为来自阅读上述基线的源码（v1.3 逐项核对过文中引用的函数、字段和命令行参数），未注明“实测”的均未运行验证。

## 1. 结论

1. **两个框架都在 prefill / decode 级接入**，共用一个新的 C 库 `libsa_llm`（下称 Engine）。
2. **vLLM 用平台插件接入**，不修改 vLLM 源码。
3. **llama.cpp 用补丁接入**，在 `llama_decode` 处转到 Engine。它没有模型级的插件机制，因此要固定基线并维护补丁。
4. **首版不修改 RTL、firmware 和编译器**，现有 runtime 的执行路径也不变，只补少量常驻运行所需的内容（4.9）。主要工作是把 `sa-llm-run` 中的推理循环拆成可常驻、可重复调用的库，由它提供 step 接口。
5. **一个 step 是“整个 prefill”或“一次 decode”**。prompt 的分块在 Engine 内部完成，框架看不到。
6. **框架可以部署在板子或 HOST**。Engine 始终在板子上；HOST 上的框架通过接口相同的远程客户端访问它。
7. **先完成 llama.cpp，再做 vLLM**：llama.cpp 上板 → llama.cpp 在 HOST → vLLM 在 HOST。vLLM 上板（S5）不做（8.3）。
8. **ggml 算子级后端不在主线**，作为可选的研究实验（第 9 节）。

选择这一层级，是因为本项目由 IREE 离线编译整个模型。FFN / attention 融合、prefetch 和内存规划都依赖整图，按算子接入会失去跨算子优化；在整段生成的层级接入，框架又无法逐 token 采样、流式输出和及时停止。

## 2. 现状与差距

### 2.1 已经具备的能力

| 框架需要 | 现状 | 依据 |
|---|---|---|
| 单步 decode | `main(token, pos[, valid])` 返回 logits | `sa_llm_run.c` |
| 分块 prefill | `prefill_kv`（只写 KV）、`prefill`（返回最后位置的 logits），分块长度 M 固定 | `hf_generic.py` |
| KV 跨调用保留 | KV 是模块的可变全局变量，进程不退出就一直有效 | `sa_llm_run.c` |
| 从任意位置继续 | 位置由调用方传入，不由模块内部计数 | `PositionedCache` / `SaCache` |
| 完整 logits | 每步返回整个词表的 fp32 logits | `sa_llm_run.c` |
| 截断 | attention 只使用 `t <= pos` 的位置，回退后旧 KV 不会被读取 | `sa_attention` 的 `mask` |
| prefill 与 decode 写入相同 KV | **板上实测**（2026-12-10，IREE v3.14）：smollm2 / qwen3 / llama 2032 个 token、gemma 496 个 token 的 prompt，prefill 与纯 decode 的 logits 在 17/17 行逐位一致 | `board_longctx.py`，`build/deploy_hfgen_*c_v314/results` |
| PC 上联调 | `sim` transport 与 `sa_sim_server.py`，与硬件 bit-exact | `sa_transport_sim.c` |

因此不需要新增设备侧的单步执行协议，也不需要 top-k 回传。

### 2.2 需要补的部分

| 差距 | 现状 | 处理 |
|---|---|---|
| 无法被外部调用 | 逻辑都在命令行程序里，生成一次就退出 | 拆出 Engine（第 4 节） |
| 每轮对话全部重算 | `board_generate.py` 每条消息重启 `sa-llm-run` 并重新 prefill | Engine 常驻并保留历史 |
| 采样写死 | 循环内 greedy argmax | Engine 只返回 logits，由框架采样 |
| 参数分散 | `sa_args.txt`、`model.json`、`board.txt`、`build_info.txt` | 统一为 `manifest.json`（第 5 节） |
| prompt 长度 | 固定数组，最多 4096 个 token | 改为动态分配，以编译上下文为上限 |
| 框架适配 | 无 | vLLM 插件、llama.cpp 补丁 |

### 2.3 各模型的限制

| 模型 | 编译上下文 | 分块 prefill | 备注 |
|---|---:|---|---|
| SmolLM2-135M | 2048 | 有 | 建议作为第一个联调模型，体积最小 |
| Qwen3-0.6B | 2048 | 有 | chat template 会删除历史中的思考内容，可用来测试截断 |
| Llama-3.2-1B | 2048 | 有 | |
| Gemma-3-270M | 512 | 有 | 受滑动窗口限制 |
| Granite-3.1-1B-A400M | 以模型包为准 | **无** | prompt 只能逐 token 输入 |

“编译上下文”是现有 bundle 的配置。Engine 不能在运行时超过它。

S0 中从 4 个稠密模型的 bundle 得到的词表情况（`build/deploy_hfgen_*c_v314`）：

| 模型 | logits 宽度 | HF tokenizer | 词表 GGUF | GGUF 中的 chat template | llama.cpp 的结束 token |
|---|---:|---:|---:|---|---|
| SmolLM2-135M | 49152 | 49152 | 49152 | 无 | 0, 2, 4 |
| Qwen3-0.6B | 151936 | 151669 | 151936 | 无 | 151643, 151645, 151662–151664, 128247 |
| Llama-3.2-1B | 128256 | 128256 | 128256 | 有 | 128001, 128008, 128009 |
| Gemma-3-270M | 262144 | **262145** | 262144 | 无 | 1, 106, 212 |

- 本地的三个 checkpoint 不带 chat template，生成的 GGUF 也没有；`llama-server --jinja` 需要用 `--chat-template-file` 指定模板（`stage_model_json.py` 的 `CHAT` 是同一个问题的现有对策）。
- Gemma 的 HF tokenizer 比 logits 多一个 id（262144）；GGUF 转换时已去掉。vLLM 使用 HF tokenizer，采样只在 logits 宽度内进行，不受影响。
- Qwen3 的 128247 是词表里的普通 token `</s>`，被 llama.cpp 按名字认作结束 token。模型正常不会生成它，可以接受。

## 3. 总体架构

![总体架构：x86 HOST 上的 llama.cpp 和 vLLM 经 TCP 连接 KV260；板上的 llama.cpp 或 sa-llm-server 调用同一个 Engine，经 IREE runtime 在 PicoRV32 和脉动阵列上执行模型](figures/architecture.png)

两种部署方式对照：

```text
        方式 L：框架在板子                    方式 R：框架在 HOST

┌──────── KV260 ARM ────────┐      ┌──────── x86 HOST ─────────┐
│ llama.cpp 或 vLLM          │      │ llama.cpp 或 vLLM          │
│   └ 适配层（补丁 / 插件）   │      │   └ 适配层（同一份代码）    │
│        │ sa_llm.h          │      │        │ sa_llm.h          │
│        │                   │      │   远程客户端 libsa_llm      │
│        │                   │      └────────┼──────────────────┘
│        │                   │               │ TCP
│        │                   │      ┌────────▼──── KV260 ARM ───┐
│        │                   │      │ sa-llm-server             │
│        ▼                   │      │        ▼                  │
│ Engine（libsa_llm，本地）   │      │ Engine（libsa_llm，本地）  │
│        ▼                   │      │        ▼                  │
│ IREE + sa HAL driver       │      │ IREE + sa HAL driver      │
└────────┼──────────────────┘      └────────┼──────────────────┘
         ▼ 共享 DDR                          ▼ 共享 DDR
   rt_fw（RV32）+ FPGA                  rt_fw（RV32）+ FPGA
```

板子和 HOST 是框架的两种运行位置，二选一。无论哪种方式，**板子 ARM 都要运行 Engine**，因为只有它能直接访问 FPGA。

| 层 | 负责 | 不负责 |
|---|---|---|
| 框架 | tokenizer、chat template、请求排队、停止条件、对外 API | 权重、KV 的物理存储 |
| 适配层（补丁 / 插件） | 框架数据结构与 `sa_llm.h` 之间的转换，错误映射 | 分块策略、KV 正确性、板子在哪里 |
| 远程客户端 / 服务 | 把 `sa_llm.h` 的调用转发到板子 | 会话语义 |
| Engine | 模型包校验、会话状态、分块、截断、串行化访问 | 采样、请求调度 |
| HAL driver / firmware | 执行 dispatch | 会话语义 |

适配层只依赖 `sa_llm.h`。切换部署位置只改配置，不改代码。

## 4. Engine：`libsa_llm`

### 4.1 C API

```c
typedef struct sa_llm_engine  sa_llm_engine_t;
typedef struct sa_llm_session sa_llm_session_t;

typedef enum {
    SA_LLM_OK = 0,
    SA_LLM_INVALID_ARG,
    SA_LLM_CONTEXT_FULL,      /* 超过编译上下文；会话不变 */
    SA_LLM_INCOMPATIBLE,      /* 模型包、overlay 或 ABI 不匹配 */
    SA_LLM_DEVICE_ERROR,      /* 命令出错；会话失效，reset 后可继续 */
    SA_LLM_DEVICE_LOST,       /* 超时，固件可能卡死；须重启固件和进程 */
    SA_LLM_DISCONNECTED,      /* 仅远程：连接中断，会话失效 */
    SA_LLM_CANCELLED,         /* 被取消；n_past 不变，会话仍可用 */
    SA_LLM_BUSY,              /* 设备已被另一个 Engine 占用 */
} sa_llm_status_t;

typedef struct {
    uint32_t struct_size;
    const char *endpoint;     /* "local" 或 "tcp://host:port" */
    const char *bundle_dir;   /* 仅 local；远程时由服务端指定 */
    int  (*should_cancel)(void *user);  /* 可为 NULL；在分块之间检查 */
    void  *user;
} sa_llm_config_t;

typedef struct {
    uint32_t struct_size;
    uint32_t n_vocab;         /* logits 的长度 */
    uint32_t n_ctx;           /* 编译上下文 */
    uint32_t prefill_chunk;   /* M；0 表示没有 prefill */
    uint32_t attention_pad;   /* attention 长度按它向上取整；0 表示 n_ctx */
} sa_llm_info_t;

uint32_t        sa_llm_abi_version(void);
sa_llm_status_t sa_llm_open(const sa_llm_config_t *cfg, sa_llm_engine_t **out);
sa_llm_status_t sa_llm_get_info(const sa_llm_engine_t *e, sa_llm_info_t *info);
void            sa_llm_close(sa_llm_engine_t *e);

/* 首版每个进程一个 Engine、一个活动会话 */
sa_llm_status_t sa_llm_session_create(sa_llm_engine_t *e, sa_llm_session_t **out);
void            sa_llm_session_destroy(sa_llm_session_t *s);

/* 一个 step：从 n_past 追加 n 个 token（整个 prefill，或 n = 1 的 decode）。
   logits 可为 NULL；
   非 NULL 时写入最后一个 token 的 n_vocab 个 fp32 */
sa_llm_status_t sa_llm_eval(sa_llm_session_t *s, const int32_t *tokens,
                            uint32_t n, float *logits);

sa_llm_status_t sa_llm_truncate(sa_llm_session_t *s, uint32_t n_past);
sa_llm_status_t sa_llm_reset(sa_llm_session_t *s);
uint32_t        sa_llm_n_past(const sa_llm_session_t *s);
const char     *sa_llm_last_error(const sa_llm_engine_t *e);
const char     *sa_llm_status_name(sa_llm_status_t status);
```

S1 的实现在 `compiler/runtime/llm/`：`sa_llm.h`（即上面的接口）、`sa_llm.c`（`arm` 后端）、`sa_llm_internal.h`（只给 `sa-llm-run` 用）。与上面的草案相比，实现增加了 `SA_LLM_BUSY`、`attention_pad` 和 `sa_llm_status_name`。

一次 `sa_llm_eval` 就是一个 step：

| step | 输入 | 输出 |
|---|---|---|
| **prefill** | 整个 prompt；多轮对话时为新增的全部 token | 最后一个位置的 logits |
| **decode** | 1 个 token | 该位置的 logits |

框架不需要知道模块的分块长度 M。即使框架把 prompt 拆成几次传入，结果也必须相同（测试 E3）。

### 4.2 会话状态

| 字段 | 含义 |
|---|---|
| `history[0..n_past)` | 已写入 KV 的 token。重叠分块和出错后重算都要用到 |
| `n_past` | KV 中的有效长度，也是下一个 token 的位置 |
| `valid` | 会话是否可用。设备出错后置为 false |

不变量：`history` 的长度恒等于 `n_past`；只有整次 `eval` 成功后才更新两者。

### 4.3 分块算法

模块的 prefill 一次必须输入恰好 M 个 token。现有 `sa-llm-run` 的做法是让最后一块与前面重叠，Engine 把它推广到从任意 `n_past` 开始：

```text
eval(new[0..n))：
  end = n_past + n
  若 end > n_ctx：返回 CONTEXT_FULL，不改变会话
  seq = history + new

  若没有 prefill，或 end < M，或 n 较小：
      从 n_past 到 end-1 逐个调用 main
  否则：
      p = n_past
      当 p + M < end：
          prefill_kv(seq[p .. p+M))；p += M
      s = end - M                      # 可能与已有位置重叠
      prefill(seq[s .. end)) → logits  # 不需要 logits 时用 prefill_kv

  history = seq；n_past = end
```

说明：

- **重叠是安全的**：前提是 prefill 与 decode 对同一位置写入相同的 KV。编译器文档记录两者在模拟器上 bit-exact，测试 E4 会在 Engine 层再次确认。
- **短追加的取舍**：追加很少的 token 时，逐个 decode 可能比重算一整块更快。首版用固定阈值，之后按实测调整，两条路径的结果必须相同。
- **attention 长度**：`T = min(roundup(最后位置 + 1, pad), n_ctx)`。
- **`valid` 数组**：每次调用都按当前位置重建，不沿用上一个请求的内容。

### 4.4 截断

```text
truncate(n)：要求 n <= n_past；history 截到 n；n_past = n
```

不需要访问设备。attention 的 mask 会排除当前位置之后的内容，后续写入会覆盖旧 KV。这是从前端的模型定义得出的结论，必须用 E5、E6 验证，包括 V 缓存的打包布局和 Gemma。

若某个模型验证不通过，Engine 改为“重置 + 重新 eval 保留的历史”，对外接口不变。

### 4.5 错误、并发与进程

- **设备错误**分两种，处理方式不同：

  | 情况 | 设备状态 | Engine 的处理 |
  |---|---|---|
  | 命令执行出错 | 固件已复位加速单元，仍可接收命令 | 返回 `DEVICE_ERROR`，会话失效；`reset` 后重新 prefill |
  | 命令超时 | 固件可能卡死。`RT_RESET` 也要由固件处理，此时不起作用 | 返回 `DEVICE_LOST`，拒绝后续所有调用；由外部复位 RV32 并重启进程 |

  两种情况都不自动重试，避免掩盖硬件问题。完成记录的序号不匹配时，也按 `DEVICE_LOST` 处理。
- **重启**：`board_launcher.py` 启动时会重新加载 overlay 并启动固件（E11 已在板上验证这样可以恢复）。首版由外层的服务管理（如 systemd）在进程以约定的退出码结束后，重新执行整个启动命令。Engine 自身不复位 RV32。
- **线程安全**：Engine 用一把锁串行化所有操作。`sa_context` 本身是进程级单例，目前没有释放函数。**一个进程只打开一次 Engine**；更换模型需重启进程。
- **进程**：只能在实际执行推理的进程中打开。vLLM 的 API 进程和 engine core 进程不同，不能在父进程中提前打开再 fork。
- **独占设备**：一块板同一时刻只允许一个 Engine。打开时加文件锁，冲突时给出明确错误。

### 4.6 整个 prefill 作为一个 step 的影响

- **耗时长**：每块耗时随上下文增长。板上实测（IREE v3.14）Llama-3.2-1B：40 个 token 时每块约 0.97 s；2032 个 token 的 prompt 共 182.9 s，约 3 分钟，平均每块 1.44 s。调用期间框架线程会一直等待。
- **超时**：不能对整个 step 使用固定超时。现有驱动对每个命令列表的超时是 10 s，由 ARM 逐块提交时仍然适用。
- **取消**：在分块之间调用 `should_cancel`，最多多等一块。取消后 `n_past` 不变；已写入的 KV 位于有效长度之外，不影响后续结果。
- **进度**：Engine 每完成一块记录一次日志，远程方式还会发送进度帧（8.2）。

### 4.7 step 的执行后端

Engine 内部把“执行一块或一步”抽象为一个接口，便于以后替换：

| 后端 | 做法 | 阶段 |
|---|---|---|
| **`arm`** | ARM 通过 IREE 调用 `main` / `prefill_kv` / `prefill` | 首版，能力已有 |
| **`rv32`** | ARM 发一条 `STEP` 命令，PicoRV32 按步骤表提交全部命令 | S6，可选 |

`rv32` 后端以现有的 `--rvsched`（固件命令 `RT_RUN_SCHED`）为基础。它目前只覆盖 decode，需要补充：

1. **三张步骤表**：`decode`、`prefill_kv`、`prefill`，初始化时录制一次。
2. **整个 prefill 一条命令**：输入为起始位置、token 数和 token 数组地址。固件按 4.3 的规则选表并循环，在块之间更新进度、检查取消标志。
3. **跨命令保存当前长度档位**：现在每次启动都会重新修补地址（Qwen3 约 2700 个字）。若每个 token 启动一次，估算每步多约 10 ms。
4. **可跳过 argmax**：框架自己采样时不需要。
5. **固定录制后的内存**：表中是物理地址，录制用到的缓冲区必须一直保留；录制后不能再随意通过 IREE 直接执行模型。
6. **按长度计算超时**：整个 prefill 是一条命令，超时要随 token 数增加。

前提是**同一长度档位内，命令列表不随具体位置变化，且不含需要 ARM 执行的操作**。decode 已验证，prefill 尚未验证，尤其是起始位置不对齐的最后一块。两种后端的 logits 必须逐字节一致。

### 4.8 对 `sa-llm-run` 的改造

`sa-llm-run` 改为调用 Engine，保留现有的命令行参数和输出格式，现有的板上测试和 profile 脚本继续可用。`--rvsched` 和 `--prefill_all_out` 先留在原程序中。

S1 的做法：

- `sa-llm-run` 用内部入口 `sa_llm_open_from_flags` 打开 Engine：模块、参数和设备仍由 IREE 的命令行参数给出，分块等参数由它自己的 `--abi`、`--valid_len`、`--pad`、`--prefill` 给出。prompt 是一次 `sa_llm_eval_ex`，decode 每步一次；结果留在 Engine 的 scratch 中，供它写 logits 文件和取 argmax。
- `--prefill_all_out` 和 `--rvsched` 通过 `sa_llm_internal.h` 直接使用 Engine 的 IREE context 和函数，跑完后用 `sa_llm_session_assume` 同步会话。
- prompt 不再限制为 4096 个 token。
- 公共入口 `sa_llm_open` 从 bundle 目录打开：读取 `sa_args.txt`，核对 `manifest.json`（格式版本、`n_vocab`、三个分块参数、`sa.vmfb` 和 `sa_packed.irpa` 的大小），再以合成的命令行参数（`--device=sa --module=... --parameters=model=...`）调用 IREE 的 tooling 函数。IREE 的命令行参数是进程级的全局状态，这也是“一个进程只打开一次 Engine”的另一个原因；第二次打开返回 `INCOMPATIBLE`。
- 设备锁：可能打开板子时（`SA_TRANSPORT` 不是 `sim`，且没有 `SA_SIM_SOCKET`），在创建设备前对 `/tmp/sa_llm_device.lock` 加 `flock`，失败返回 `BUSY`。
- 短追加的阈值 `prefill_min` 默认取 M/4（M = 16 时为 4），可用环境变量 `SA_LLM_PREFILL_MIN` 修改；单个 token 总是走 decode。从 `n_past = 0` 开始时，分块与原来的 `sa-llm-run` 完全相同。

构建上新增共享库目标。S0 的实验（13.6）表明：

- IREE 默认以 PIC 编译（`IREE_ENABLE_POSITION_INDEPENDENT_CODE`，`build-sa-host`、`build-sa-aarch64` 均如此），现有静态库可以直接链接成共享库，且默认隐藏符号。API 函数要显式标为 `visibility("default")`，其余符号不会与框架自带的库冲突。
- **aarch64 的 glibc 版本**：交叉编译环境的 glibc 是 2.38，板子是 2.35（Ubuntu 22.04）。链接出的库引用了 `fmod@GLIBC_2.38`、`fmodf@GLIBC_2.38` 和 `__isoc23_strtoul@GLIBC_2.38`，在板上 `dlopen` 失败。现有 `sa-llm-run` 是静态链接的，所以不受影响。在库内为这三个符号提供本地定义（前两个转到 `@GLIBC_2.17`，后者转到 `strtoul`）后，所需版本降到 2.34，板上 Python 3.10 可以 `dlopen` 并调用。S1 采用这个垫片（`compiler/runtime/llm/glibc_compat.c`），并在构建时检查不出现高于 2.35 的版本；长期的做法是用板子的 sysroot 交叉编译。

### 4.9 现有 runtime 的修改清单

step 接口放在 Engine，不放进 HAL driver。driver 只处理 dispatch 和内存，不涉及 token、位置和 KV。

Engine 基于 IREE v3.14 上的 runtime（2026-12 移植：HAL module v7、proactor 信号量、`iree_hal_device_list_t`，`sa_llm_run.c` 已按此修改）。该版本每步 decode 比 3.11 慢 0.3–0.6 ms，原因尚未确认（推测是每次提交的固定开销），Engine 的计时应把它单独列出。

| 层 | 首版 | S6（`rv32` 后端） |
|---|---|---|
| Engine | **新增** | 增加后端 |
| IREE runtime | 不改 | 不改 |
| sa HAL driver | 小改，见下表 | transport 增加提交 STEP 的函数；录制扩展到三张表 |
| `rt_fw` | 不改 | 新增 STEP 命令 |
| RTL、编译器 | 不改 | 预计不改，取决于 prefill 的录制实验（4.7） |

首版需要补的内容：

| 项目 | 现状 | 修改 |
|---|---|---|
| 构建 | aarch64 版本是静态构建的可执行文件 | 增加库目标：llama.cpp 可静态或动态链接，vLLM 需要动态库。aarch64 的动态库需要 glibc 兼容垫片（4.8） |
| 故障注入（测试用） | `SA_FAULT=error` 或 `hang`（S1）；`SA_FAULT_FILE=<path>`（S2）：提交列表前检查该文件，存在则读出故障类型、删除文件并注入，供运行中的 server 使用 | 只在设置了环境变量时生效 |
| 错误分类 | 超时返回 `DEADLINE_EXCEEDED`，序号不匹配返回 `DATA_LOSS`，命令出错返回带状态的错误 | Engine 映射为 `DEVICE_LOST` 或 `DEVICE_ERROR`；driver 只需保证状态码可以区分 |
| 容量检查 | 加载时检查 D 和 CAPS，未见检查 SPAD / ACC 容量；CAPS 寄存器中没有容量信息 | Engine 根据 `manifest.json` 和 overlay 的 `.hwh` 检查（5 节） |
| 关闭和重开 | 设备上下文不释放 | 首版以“一个进程只打开一次”规避；需要在线换模型时再实现释放 |

从 `sa_llm_run.c` 迁移的代码：

| 现有代码 | 迁移后 |
|---|---|
| 加载模块、查找导出函数 | `sa_llm_open` |
| prefill 分块循环 | `sa_llm_eval`（n > 1） |
| decode 循环中的一步 | `sa_llm_eval`（n = 1） |
| argmax、打印、logits 写文件 | 留在命令行程序 |

## 5. 模型包

现有 bundle 目录保持不变，新增 `manifest.json` 汇总分散的信息。生成和检查都由 `compiler/tests/stage_manifest.py` 完成（S0 已实现）：

```text
<bundle>/
├── manifest.json        [已有] stage_manifest.py write
├── sa.vmfb              [已有]
├── sa_packed.irpa       [已有]
├── tokenizer.json       [已有]
├── picorv32.hwh         [已有] overlay 的硬件描述，用于容量检查
├── sa_args.txt 等       [已有，保留给现有脚本]
└── vocab.gguf           [拟议] 仅 llama.cpp 使用
```

```bash
stage_manifest.py write <bundle> [--model <HF 目录>]
stage_manifest.py check <bundle> [--hwh <overlay 的 .hwh>] [--full]
```

`write` 只读 bundle 中已有的文件，现有 bundle 无需重新构建。SmolLM2 bundle 的实际内容（`tokenizer_probes` 和 `files` 有省略）：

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

字段来源：

| 字段 | 来源 |
|---|---|
| `abi`、`n_ctx`、`prefill_chunk`、`attention_pad` | `sa_args.txt`（`--abi`、`--valid_len`、`--prefill`、`--pad`） |
| `n_vocab` | `expected_logits.npy` 的宽度；给出 `--model` 时与 `config.json` 的 `vocab_size` 核对 |
| `exports` | `iree.runtime` 读取 `sa.vmfb` 的导出函数（只在 HOST 生成时需要） |
| `target` | `sa.vmfb` 中 `sa-desc-v1` 目标的属性；`caps_required` 是各 executable 头部所需 CAPS 位（DESC、NOTIFY、FPVE、CMDX、GEMV）的并集 |
| `bos_token_id`、`eos_token_ids` | `model.json` |
| `window_mb` | `board.txt` |
| `tokenizer_probes` | 6 个固定文本（中英文、空白、emoji、代码）由 HF `tokenizers` 编码的结果，作为参考编码 |
| `files` | 三个文件的大小和 SHA-256 |

加载时的检查（`check`，退出码 0 表示可以加载）：

| 检查 | 说明 |
|---|---|
| 文件大小和 hash | 大小总是比较；hash 默认不算 `sa_packed.irpa`，`--full` 时也算（板上 Llama 的 1.27 GB 约 87 s） |
| `sa_args.txt` 与 manifest 一致 | 防止上下文或分块长度被改动 |
| `sa.vmfb` 的目标属性与 manifest 一致 | 防止混用其他构建的模块 |
| overlay 的 D、GEMV 端口、SPAD / ACC 容量 | 从 `.hwh` 中 `sa_unit` 的参数读取：`spad_bytes = SPAD_WORDS × D`，`acc_bytes = ACC_WORDS × 4D`。CAPS 寄存器没有容量信息，所以只能靠 `.hwh`；CAPS 位由现有加载器在运行时检查 |
| tokenizer 探测 | 有 `tokenizers` 时用它，否则用 `compiler/frontend/hf_tokenizer.py`（板上没有 `tokenizers`）。GGUF 与 `tokenizer.json` 格式不同，**不能比较文件 hash**，要比较编码结果 |
| `model.json` 的 BOS 和结束 token | 与 manifest 一致 |

`check` 只依赖 Python 标准库，可以在板上运行（Python 3.10，热缓存时每个 bundle 1.5–11 s，主要是 tokenizer 加载和 `sa.vmfb` 的 hash）。S1 的 Engine 在 C 中实现同样的检查，或在启动脚本中调用它。

## 6. vLLM 集成

### 6.1 组成

独立 Python 包 `vllm-sa` [拟议]，通过 `vllm.platform_plugins` entry point 注册：

```text
integrations/vllm_sa/
├── pyproject.toml
└── vllm_sa/
    ├── __init__.py      # register()：设置了 SA_BUNDLE 或 SA_ENDPOINT 时才启用
    ├── platform.py      # SaPlatform
    ├── worker.py        # SaWorker
    ├── sampling.py      # 采样
    └── engine.py        # libsa_llm 的 ctypes 封装
```

`--model` 指向 HuggingFace 目录，只用于 tokenizer、chat template 和配置。实际权重来自板子上的模型包。部署位置由环境变量 `SA_ENDPOINT` 指定，默认 `local`。

### 6.2 平台配置

`SaPlatform` 继承 `CpuPlatform`，在 `check_and_update_config` 中强制：

| 配置 | 值 | 原因 |
|---|---|---|
| `worker_cls` | `vllm_sa.worker.SaWorker` | 接入点 |
| `max_num_seqs` | 1 | 只有一份 KV |
| `max_model_len` | ≤ `n_ctx` | 编译时固定 |
| prefix caching | 关闭 | vLLM 不掌握实际 KV |
| `max_num_batched_tokens` | ≥ `max_model_len` | 让整个 prompt 在一个 step 内下发 |
| 异步调度、投机解码、LoRA | 关闭 | 首版不支持 |
| TP / PP / DP | 1 | 单设备 |

不支持的请求在 `validate_request` 中直接拒绝，例如 prompt logprobs、embedding 和多模态输入。`n > 1` 会被拆成多个请求依次执行。

### 6.3 KV 记账

Worker 上报一个**虚拟 attention 层**，block 数量恰好容纳一条 `max_model_len` 的序列，再加 vLLM 内部占用的一个空 block。vLLM 据此做准入和长度管理，真正的 KV 始终在 IREE 模块中，Worker 忽略它下发的 block 编号。

另一种方式是上报“没有 KV 层”。从源码看（`EngineCore` 调用 `resolve_unchunked_prefill(no_kv_cache=True)`），vLLM 会因此关闭分块 prefill 和 prefix caching，并要求一步装下整个 prompt。这条路径是为无 KV 的模型准备的，只作为备选。

### 6.4 Worker 需要实现的函数

`SaWorker` 继承 `WorkerBase`（`vllm/v1/worker/worker_base.py`）。下表按 executor 实际调用的函数列出（`vllm/v1/executor/abstract.py`、`vllm/v1/engine/core.py`）；其中 `determine_available_memory`、`initialize_from_config`、`get_supported_tasks` 不在 `WorkerBase` 中（由 GPU 的 `Worker` 提供，`CPUWorker` 继承它），`SaWorker` 必须自己实现。

| 函数 | 行为 |
|---|---|
| `init_device` | 设置 CPU 设备信息；获取设备锁 |
| `load_model` | `sa_llm_open`（本地或远程），核对 `n_vocab`、`n_ctx` 和 tokenizer。不构建 PyTorch 模型 |
| `get_supported_tasks` | 只返回 `generate` |
| `get_kv_cache_layer_configs` | 返回虚拟 attention 层 |
| `get_supported_kv_cache_layouts` | 返回固定布局；基类实现会查询真实的 attention 后端，必须覆盖 |
| `determine_available_memory` | 返回恰好容纳一条序列的虚拟大小 |
| `initialize_from_config` | 只记录配置，不分配 KV |
| `compile_or_warm_up_model` | 执行一次短 eval 后 reset |
| `execute_model` / `sample_tokens` | 见 6.5 |
| `shutdown` | 关闭 Engine，释放设备 |

`WorkerBase` 中有默认实现、首版沿用的：`check_health`、`notify_kv_cache_ready`、`synchronize_device`、`extensible_kv_cache_unsupported_reason`（不支持扩展 KV）。`probe_forward` 默认返回“未实现”，`/health_generate` 会因此报告失败；需要该接口时用一次短 eval 实现。`update_max_model_len` 只在 vLLM 自动调整 `max_model_len` 时调用，平台配置固定了它，正常不会触发。

### 6.5 每步执行

```python
def execute_model(self, so):
    if so.finished_req_ids and self.req_id in so.finished_req_ids:
        self.release()

    if so.total_num_scheduled_tokens == 0:
        return EMPTY_OUTPUT

    for r in so.scheduled_new_reqs:              # 最多一个
        self.session.reset()
        self.req_id, self.params = r.req_id, r.sampling_params
        self.tokens = list(r.prefill_token_ids)  # 恢复的请求包含已生成的 token

    n = so.num_scheduled_tokens[self.req_id]
    start = self.session.n_past
    chunk = self.tokens[start:start + n]
    is_last = start + n == len(self.tokens)

    self.pending = self.session.eval(chunk, want_logits=is_last)
    return None                                  # 随后调用 sample_tokens

def sample_tokens(self, grammar_output):
    if self.pending is None:                     # prefill 尚未结束
        return output(self.req_id, [])
    token = sample(self.pending, self.params, self.tokens, grammar_output)
    self.tokens.append(token)
    return output(self.req_id, [token])
```

这是流程示意，不是可直接运行的代码。要点：

- **Worker 自己保存 token**。非流水线并行时，vLLM 不会把上一步采样出的 token 再发下来（`CachedRequestData.new_token_ids` 只在 PP 时填写，见 `vllm/v1/core/sched/output.py` 的注释）。
- **正常情况下整个 prompt 在一个 step 内到达**，对应一次 `eval`。代码仍保留对分段下发的处理，只有最后一段需要 logits 和采样。
- 每步检查 vLLM 的 `num_computed_tokens` 与 Engine 的 `n_past` 一致，不一致立即报错。
- 请求被取消或抢占时，会话直接释放。恢复时 vLLM 会重新下发全部 token。

### 6.6 采样

采样在 Worker 中完成，输入是完整 logits：

1. **第一步**：greedy、temperature、top-k、top-p、seed、logprobs。
2. **第二步**：重复 / 频率 / 存在惩罚、`logit_bias`、结构化输出的语法掩码。

因为有完整 logits，结构化输出不会遇到“合法 token 不在 top-k 中”的问题。实现前先评估能否直接复用 vLLM 自带的采样器，以减少语义差异。

### 6.7 版本

上述接口是 vLLM 的内部接口，不保证稳定。插件声明精确的 vLLM 版本，升级时重跑 V 组测试。基线要求 Python ≥ 3.11、< 3.15。

### 6.8 实现（S4）

代码在 `integrations/vllm_sa/`，vLLM 源码没有修改。安装：`install_vllm_sa.sh` 建立独立环境 `build/vllm-venv`（Python 3.12、CPU 版 PyTorch 2.14.0），vLLM 以 `VLLM_TARGET_DEVICE=empty` 安装，即纯 Python，不编译内核，也不需要 CUDA。

```bash
# HOST：SSH 隧道和 sa-llm-server 见 8.2
SA_ENDPOINT=tcp://127.0.0.1:7070 build/vllm-venv/bin/vllm serve <HF 目录>
# 进程内的 Engine（HOST 上配合模拟器）
SA_BUNDLE=<bundle> build/vllm-venv/bin/vllm serve <HF 目录>
```

与 6.1–6.6 的设计相比，实际情况如下：

| 内容 | 实现 |
|---|---|
| 启用条件 | 设置了 `SA_ENDPOINT` 或 `SA_BUNDLE`；否则 `register()` 返回 `None`，vLLM 照常选择平台 |
| 配置来源 | 启动时读取模型的 `manifest.json`：本地读 bundle，远程做一次短的 `HELLO`（`HELLO_OK` 带有 manifest 全文）。据此检查词表大小、`max_model_len`；未指定 `--max-model-len` 时取 `n_ctx`。`load_model` 用 `tokenizer_probes` 检查 tokenizer |
| `SaPlatform` | 继承 `CpuPlatform`，但不调用它的 `check_and_update_config`：它在 x86 上要求 Triton，并改用多进程 executor。executor 固定为 `uni`，Engine 就在 EngineCore 进程中 |
| `max_num_batched_tokens` | 不强制。默认值 2048 不小于现有模型的 `n_ctx`，整个 prompt 一步下发；设得更小时分多步，结果不变（V2） |
| KV 记账 | 一个虚拟层 `sa.virtual`，每块 16 token，共 ⌈`max_model_len` / 16⌉ + 1 块 |
| 采样 | vLLM 自带的采样器需要编译的内核（Triton 或 `vllm._C`），不能单独使用；`sampling.py` 按它的顺序自行实现，top-k / top-p 复用它的纯 PyTorch 函数。6.6 的两步都已完成，另有 min-p、`bad_words`、`min_tokens`、`allowed_token_ids`。随机噪声只取决于 seed 和位置，同一 seed 可重复，但与 GPU 上的 vLLM 结果不同 |
| 设备错误 | Worker 抛出异常会使整个 EngineCore 退出。因此 `DEVICE_ERROR`（远程时还有 `DISCONNECTED`、`DEVICE_LOST`）之后先 `reset`，再用 Worker 保存的 token 从头重算一次，请求照常完成；第二次失败才抛出。远程重连最多等待 `SA_RECONNECT_S`（默认 300 s） |
| 拒绝的请求 | `prompt_logprobs`、`thinking_token_budget`、`trace_decode_token_ids`、水印、多模态和 embedding 输入。必须抛出 `VLLMValidationError`：该版本把普通 `ValueError` 映射为 HTTP 500 |
| 取消 | vLLM 在两步之间处理取消，prefill 中途断开的请求要等这次 prefill 结束 |
| `/health_generate` | `probe_forward` 在空闲时执行一次单 token 的 eval；有请求在用会话时直接返回正常 |

## 7. llama.cpp 集成

### 7.1 原理

补丁通过 CMake 选项 `LLAMA_SA_ENGINE=ON` 启用，默认关闭时行为不变。

| 位置 | 改动 |
|---|---|
| 参数 | 新增 `--sa-bundle DIR`（本地）和 `--sa-endpoint URL`（远程），写入 `llama_model_params` |
| 模型加载 | 设置后以 `llama_model_params.vocab_only = true` 加载，只读取超参数、词表和 chat template，**不加载权重** |
| 创建 memory | 返回 `llama_sa_memory`，不创建 llama.cpp 自己的 KV cache |
| 创建 context | `vocab_only` 分支中补上 `llama_sa_memory` 和 `output_reserve`（logits 缓冲）；仍跳过 backend、计算图预留和调度器 |
| `llama_context::decode(const llama_batch_ext &)` | 入口处转到 `decode_sa` |

tokenizer、采样器、grammar、`llama-cli` 和 `llama-server` 的主体代码不变。

**入口**：基线中 `llama_decode(ctx, llama_batch)` 已标为废弃，新的入口是 `llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, llama_batch_ext *)`，`llama-server` 和启动探测都用它。旧接口经 `llama_batch_compat` 转换后，同样进入 `llama_context::decode(const llama_batch_ext &)`（`src/llama-context.cpp`），因此补丁只拦截这一处。两者的返回值含义相同（`include/llama.h`）。

配套的 GGUF 由 `convert_hf_to_gguf.py --vocab-only` 生成（S0 实测，13.1）：

- 文件只有 1.8–7.8 MB，含架构超参数和词表，没有张量。不以 `vocab_only` 加载时会因缺少张量而失败。
- 以 `vocab_only` 加载后，**可以**用 `llama_init_from_model` 创建 context，但 context 构造函数（`src/llama-context.cpp`）在 `vocab_only` 时跳过了 backend、logits 输出缓冲和 memory 模块。没有 memory 时，`decode` 会转去调用 `encode` 并失败，启动探测也会判定为“不支持删除”。因此补丁必须在这个分支中创建 `llama_sa_memory` 并调用 `output_reserve`（它只用 CPU buffer，不依赖 backend）。
- 4 个模型的 6 个探测文本，llama.cpp 的编码结果与 HF `tokenizers` 完全一致；词表大小与 logits 宽度一致；BOS 与结束 token 一致（2.3）。
- 转换脚本需要 `sentencepiece`；它装在单独的 `build/integ-venv` 中，该 venv 通过 `.pth` 复用 IREE venv 的其他包。

### 7.2 `decode_sa`

1. 检查 batch（`llama_batch_ext`）：只接受 token 输入，`seq_id` 为 0，位置从 `n_past` 连续递增。
2. 按“需要输出的位置”切分 batch，每段调用一次 `sa_llm_eval`。
3. 把 logits 写入 llama.cpp 的输出缓冲，并更新输出行的映射。
4. 按下表转换错误：

| Engine | `llama_decode` 返回值 |
|---|---|
| `OK` | 0 |
| `CONTEXT_FULL` | 1 |
| `INVALID_ARG` | -1 |
| `CANCELLED` | 2（llama.cpp 定义的 aborted）；`n_past` 不变 |
| `DEVICE_ERROR` | 小于 -1，并清空会话 |
| `DEVICE_LOST`、`DISCONNECTED` | 小于 -1；后续调用持续失败，直到服务重启或重连 |

llama.cpp 通过 `llama_set_abort_callback` 设置的回调，接到 Engine 的 `should_cancel`。

要求输出每个位置的 logits 时，每段只剩一个 token，速度会退化为逐 token 执行。以后可以接入已有的 `prefill_all`。

### 7.3 `llama_sa_memory`

`llama_memory_i`（`src/llama-memory.h`）的纯虚函数除下表外，还有 `init_batch`、`init_full`、`init_update` 和 `memory_breakdown`。前三个返回的 memory context 只需报告成功、不做任何计算（真正的执行在 `decode_sa` 中）；`memory_breakdown` 返回空表，KV 不占用 llama.cpp 的 buffer。

| llama.cpp 操作 | 处理 |
|---|---|
| `seq_rm(0, p0, -1)` | `truncate(p0)`，返回 true |
| `seq_rm(0, -1, -1)`、`clear` | `reset` |
| `seq_rm` 删除中间一段 | 返回 false，不支持 |
| `seq_pos_min` / `seq_pos_max` | 空会话都返回 -1；否则返回 0 和 `n_past - 1` |
| `seq_cp` / `seq_keep` | 单序列下只接受无实际影响的调用 |
| `seq_add` / `seq_div` | 不支持；`get_can_shift()` 返回 false |
| `state_write` / `state_read` | 保存 token 历史，恢复时重新 eval |

两处需要特别注意：

- **截断不能失败**。`common_context_seq_rm`（`common/common.cpp` 中的静态函数）在 `seq_rm` 返回 false 时调用 `GGML_ABORT` 终止进程。删除尾部必须始终成功；如果原生截断不可用，就重算保留的历史。
- **启动探测会执行推理**。`llama-server` 加载时调用 `common_context_can_seq_rm`（`tools/server/server-context.cpp`）：清空后用 `llama_process` eval 两个 token（id 均为 0），再 `seq_rm(0, 1, -1)` 删除第二个，用来判断是否支持部分删除，随后清空。Engine 必须正确支持这组操作，它也是很好的冒烟测试。`llama_n_rs_seq` 须返回 0，否则探测被跳过并按循环状态模型处理。

### 7.4 运行参数

```bash
# 方式 L：在板子上
llama-server -m vocab.gguf --sa-bundle <bundle> \
    -np 1 -c 2048 -b 2048 --no-context-shift --fit off --jinja

# 方式 R：在 HOST 上
llama-server -m vocab.gguf --sa-endpoint tcp://127.0.0.1:7070 \
    -np 1 -c 2048 -b 2048 --no-context-shift --fit off --jinja
```

- `-c` 不得超过编译上下文，否则创建 context 失败。超出上下文时返回错误，不做自动平移。
- `-b` 不小于 `-c`，使整个 prompt 尽量在一次 `llama_decode` 中下发。

### 7.5 功能范围

| 功能 | 首版 |
|---|---|
| 交互对话、OpenAI 接口、流式输出、停止串 | 支持 |
| 全部基于 logits 的采样器、grammar、JSON schema、logprobs | 支持 |
| 多轮对话复用 KV、重新生成、编辑历史 | 支持，依赖截断 |
| 多 slot 并发 | 不支持，请求排队 |
| 投机解码 | 不支持；缺少高效的多位置输出 |
| context shift、`--cache-reuse` | 不支持 |
| embedding、LoRA、多模态 | 不支持 |
| 任意 GGUF 模型 | **不支持**，只能运行预编译的模型包 |

### 7.6 实现（S2）

补丁在 `integrations/llama.cpp-sa/llama.cpp-sa.patch`（相对 `BASE_COMMIT`，即基线 `87a9305f0`），`build_llama_sa.sh apply` 把它打到克隆的 `sa-engine` 分支上。新文件 `src/llama-sa.{h,cpp}` 约 480 行，对原有代码的改动约 100 行：

| 位置 | 改动 |
|---|---|
| `include/llama.h` | `llama_model_params` 增加 `const char * sa_bundle`（在布尔字段之前；默认 `nullptr`）。该字段总是存在，未启用 `LLAMA_SA_ENGINE` 时设置它会使加载失败 |
| `src/llama.cpp` | 设置 `sa_bundle` 时强制 `vocab_only`；加载成功后打开 Engine（`llama_sa_open`），核对词表大小等于 logits 宽度，并把 `n_ctx_train` 设为编译上下文 |
| `src/llama-model.h` | `llama_model` 增加 `std::shared_ptr<llama_sa_engine> sa`：Engine 属于模型，会话属于 context 的 memory |
| `src/llama-context.cpp` | 构造函数：检查 `n_ctx` 不超过编译上下文、`n_seq_max == 1`、不要求 embedding；在 `vocab_only` 时补上 abort 回调、`output_reserve` 和 `llama_sa_memory`。`decode` 入口转到 `decode_sa` |
| `common/` | `--sa-bundle DIR`（环境变量 `LLAMA_ARG_SA_BUNDLE`），写入 `llama_model_params` |
| CMake | `LLAMA_SA_ENGINE`、`LLAMA_SA_INCLUDE_DIR`、`LLAMA_SA_LIBRARY`；`llama` 链接 `libsa_llm.so` |

实现中确认的几点：

- **`n_ctx_train`**：`--vocab-only` 转换出的 GGUF 没有训练上下文（为 0），`llama_init_from_model` 会拒绝 `-c 0`，`llama-server` 还会把 slot 上下文截成 0。因此打开 bundle 后用编译上下文代替它，`-c` 可以省略。
- **`decode_sa`**：用 `llama_batch_allocr` 检查 batch 并推断位置（位置来自 `llama_sa_memory::seq_pos_max`），再检查只有 token 输入、只有序列 0、位置从 `n_past` 连续递增。按输出位置分段调用 `sa_llm_eval`，logits 直接写入 llama.cpp 的输出缓冲，按 batch 下标重建 `output_ids`。没有调度器时 `synchronize()` 不记录耗时，`decode_sa` 自己累计 `t_p_eval_us` / `t_eval_us`，`llama-server` 的计时输出因此有效。
- **`llama_sa_memory`**：记录与 Engine 一致的 token 历史。`seq_rm` 删除尾部总是成功（必要时重置会话，避免 `common_context_seq_rm` 的 `GGML_ABORT`），删除中间一段返回 false。`state_write` 写 token 历史，`state_read` 保留公共前缀后重新 eval 其余部分。
- **出错时的 server**：decode 返回小于 -1 时，`llama-server` 回复 “Compute error”，并清空该 slot 的缓存（`slot.prompt_clear()`），与 Engine 在 `DEVICE_ERROR` 后重置会话一致。
- **板上构建**：HOST 的 clang 18 + lld 交叉编译，sysroot 取自板子本身（`/usr/include`、gcc 11 的库、glibc 2.35 的 crt / libc / libm / libstdc++ 等，约 390 MB，`build/kv260-sysroot`；工具链 `kv260-toolchain.cmake`）。`llama-server` 最高需要 GLIBC_2.34，RUNPATH 为 `$ORIGIN`，`libsa_llm.so` 放在同一目录。板上没有 cmake，磁盘也不足以在板上编译。
- **web UI**：构建时从 Hugging Face 下载与 build number 对应的预编译前端，基线（b13468）没有发布。`build_llama_sa.sh` 默认用 `HF_UI_VERSION=b13435`，即基线之前最近一个已发布的版本。
- **故障注入**：`SA_FAULT` 在进程启动时就生效，会打在 server 的启动探测上。为测试运行中的 server，驱动增加 `SA_FAULT_FILE=<path>`：每次提交列表前检查该文件，存在则读出故障类型、删除文件并注入。

## 8. 部署

| 方式 | 框架 | Engine | 设备 | 用途 |
|---|---|---|---|---|
| **S** | PC | PC | 功能模拟器 | 上板前的功能检查，不是部署目标 |
| **L** | 板子 ARM | 板子 ARM | FPGA | 板子独立提供服务 |
| **R** | x86 HOST | 板子 ARM | FPGA | HOST 运行框架，板子作为加速设备 |

### 8.1 方式 L：框架在板子上

`board_launcher.py` [已有] 负责加载 overlay、分配设备内存、启动 firmware，并通过环境变量把参数传给任意子程序。首版直接用它包住框架进程：

```bash
python3 board_launcher.py --bit picorv32.bit --fw rt_fw.bin --mb <window_mb> \
    -- llama-server -m vocab.gguf --sa-bundle <bundle> -np 1 -c 2048 -b 2048
```

启动流程需要 root。对外提供服务前，应把需要特权的启动步骤与网络服务分开。

### 8.2 方式 R：框架在 HOST 上

板子运行 `sa-llm-server` [拟议]，它只是 Engine 的网络外壳：

```bash
# 板子
python3 board_launcher.py ... -- sa-llm-server --bundle <bundle> --listen 127.0.0.1:7070
# HOST：通过 SSH 隧道访问
ssh -L 7070:127.0.0.1:7070 <板子>
```

HOST 上的远程客户端提供与本地 Engine 相同的 `sa_llm.h`。x86 版本可以只编译远程部分，**不依赖 IREE**。HOST 只需要 tokenizer 或 `vocab.gguf`，权重与 KV 都留在板上。

**协议**：TCP，小端，长度前缀的二进制帧。

| 请求 | 内容 | 应答 |
|---|---|---|
| `HELLO` | 协议版本 | 协议版本、模型信息、tokenizer 探针 |
| `EVAL` | 期望的 `n_past`、token 数组、是否需要 logits | 零个或多个 `PROGRESS`，然后是状态、新的 `n_past`、logits |
| `TRUNCATE` | 目标 `n_past` | 状态、新的 `n_past` |
| `RESET` | — | 状态 |

**规则**：

- **每个 step 一次往返**。整个 prefill 只发送一次 token 数组，返回一次 logits。
- **核对 `n_past`**：请求携带客户端认为的位置，与服务端不同则拒绝执行，防止两端状态不一致。
- **长 prefill**：服务端每完成一块发送 `PROGRESS`。客户端按“多久没有收到任何帧”判断超时，而不是按总时间。
- **取消**：客户端在等待期间可发送 `CANCEL`，服务端在分块之间检查。
- **断线**：服务端丢弃会话；客户端返回 `SA_LLM_DISCONNECTED`。**不自动重发 `EVAL`**，因为无法判断它是否已执行。重连后从空会话重新 prefill。
- **单客户端**：已有连接时拒绝新连接。
- **安全**：协议没有认证和加密，默认只监听本机地址，通过 SSH 隧道访问，不直接暴露到网络。

每步返回完整 logits。词表约 15 万时为 600 KB 左右，千兆网理论上约 5 ms，对功能验证可以接受。

**实现（S3）**：

| 部分 | 文件 | 说明 |
|---|---|---|
| 协议 | `compiler/runtime/llm/sa_llm_proto.h` | 帧头为 `{u32 长度, u32 类型}`；`HELLO` / `HELLO_OK`（协议版本、ABI、模型信息、bundle 的 `manifest.json` 全文）、`EVAL`、`PROGRESS`、`TRUNCATE`、`RESET`、`RESULT`（状态、`n_past`、错误信息、logits）、`CANCEL` |
| 服务端 | `compiler/runtime/llm/sa_llm_server.c`（`sa-llm-server`） | 单线程，`poll` 同时等待监听套接字和当前客户端。eval 期间借 Engine 的 `on_chunk` 发送 `PROGRESS`（prefill 每块和每个 decode 步各一个），借 `should_cancel` 非阻塞地读取 `CANCEL` 并检查断线；断线时取消 eval、丢弃会话（`reset`）。第二个客户端立即得到 `BUSY` 并被关闭。`DEVICE_LOST` 后回复，然后以状态 3 退出 |
| 客户端 | `compiler/runtime/llm/sa_llm_remote.c`（`libsa_llm_remote.so`） | 与 `libsa_llm.so` 导出同样的 12 个函数，只依赖 libc，不含 IREE。等待应答时每 20 ms 询问一次 `should_cancel`；超过 `SA_LLM_REMOTE_TIMEOUT_MS`（默认 120 s）没有收到任何帧即判定断线。断线后所有调用返回 `DISCONNECTED`，只有 `sa_llm_reset` 会重新连接（空会话）；收到 `DEVICE_LOST` 后同样由 `reset` 重连新的 server |
| 板上启动 | `compiler/scripts/board_sa_llm_server.sh` | 在 launcher 下运行 `sa-llm-server`；`LOOP=1` 在退出后重新启动（即重新加载 overlay 和固件） |
| llama.cpp | 补丁 | `--sa-endpoint tcp://HOST:PORT` 写入同一个 `sa_bundle` 字段；`build_llama_sa.sh remote` 构建链接 `libsa_llm_remote.so` 的 HOST 版本。`llama_sa_memory` 在 `DISCONNECTED` / `DEVICE_LOST` 之后的下一次 eval 前先 `reset`（远程即重连），不再永久失败 |

### 8.3 各框架的部署风险

| | 板子（方式 L） | HOST（方式 R） |
|---|---|---|
| **llama.cpp** | 风险低：C/C++，依赖少，不加载权重 | 风险低：只增加远程客户端 |
| **vLLM** | **风险高**，见下 | 风险低：标准 x86 环境 |

vLLM 上板的问题：

| 项目 | 情况 |
|---|---|
| 内存 | 板上共 4 GB，设备内存池已占 1280–1536 MiB。**实测**（2026-12-18，空闲，未运行模型）：`free -m` 总计 3910 MB、可用（available）1801 MB，要容纳框架、Python 和 PyTorch |
| Python | **实测**：Ubuntu 22.04.5 LTS，系统 Python 与 PYNQ venv（`/usr/local/share/pynq-venv`）均为 3.10.12；基线 vLLM 要求 ≥ 3.11、< 3.15，需另装 Python |
| CPU | **实测**：4 核 Cortex-A53（CPU part `0xd03`）。能否运行 vLLM 的 aarch64 预编译包**尚未确认** |

**决定（2026-12-19）：vLLM 不上板，以方式 R 为正式部署方式。** 这是收益与代价的权衡，没有在板上试装，不代表已证明不可行。理由：

- vLLM 通常就部署在 HOST 上，S4 已经是这种形式。
- 速度上没有明显收益：greedy 时 vLLM 在 HOST 上每 token 只比直接调用 Engine 多 0.2–0.7 ms（11 节）。上板能省去经网络传回 logits 的几毫秒，但调度和采样要改由 A53 执行。
- vLLM 的主要优势是多请求的连续批处理，而 Engine 只有一份 KV，一次只处理一个请求。
- 板子独立运行的需求已由板上的 llama.cpp（S2）满足，它同样提供 OpenAI 兼容接口。

若以后需要，插件的进程内 Engine 模式（`SA_BUNDLE`）已在模拟器上通过 V1，剩下的主要是上表中的环境问题。

## 9. 可选实验：ggml 算子级后端

目的不是产品功能，而是回答研究问题：**编译器能看到的范围，对性能和最优硬件有多大影响？**

| 级别 | 设备执行的范围 | 保留的优化 |
|---|---|---|
| G1 | 单个 `MUL_MAT` | tiling、GEMV、双缓冲等算子内优化 |
| G2 | 识别出的 FFN 子图 | 加上 FFN 融合 |
| G3 | 本方案主线（整模型） | 全部优化 |

对比时必须使用相同的权重量化，并分开统计 ARM 计算、提交开销和设备时间。G1 需要把 GGUF 的分块量化权重转成每通道一个缩放系数，还需要新的 matmul 内核接口。只有主线完成，且论文确实需要这组数据时才启动。

## 10. 测试

### 10.1 Engine（E）

基准是改造前的 `sa-llm-run` 在同一模型包上的 logits。除特别说明外，要求**逐字节一致**。

| 编号 | 内容 |
|---|---|
| E1 | 单次 prompt + greedy 生成，与基准一致 |
| E2 | prompt 长度为 1、M−1、M、M+1、2M、2M+1，以及接近 `n_ctx` |
| E3 | 把同一 prompt 拆成多次 `eval`，结果与一次输入相同 |
| E4 | 分块 prefill 与逐 token decode 的结果相同 |
| E5 | 截断到 n 后继续，与重新 prefill 前 n 个 token 后继续的结果相同；n 覆盖分块边界和 `attention_pad` 边界 |
| E6 | 请求 A → B → A，两次 A 的结果相同，且 B 比 A 长 |
| E7 | 超出 `n_ctx` 时返回错误，会话保持可用 |
| E8 | 注入命令错误：返回 `DEVICE_ERROR`，reset 后结果与基准一致 |
| E9 | 模型包的 hash、tokenizer 或目标配置不匹配时拒绝加载。**S0 已通过**（`compiler/tests/test_manifest.py`，见 11 节） |
| E10 | 长时间反复创建会话和生成，内存不持续增长 |
| E11 | 注入超时：返回 `DEVICE_LOST`，后续调用立即失败；重启固件和进程后恢复 |

E5 和 E6 是本方案最关键的测试，用来证明旧 KV 不会影响新结果。它们要在每个支持的模型上运行。

### 10.2 框架（V / L）

| 编号 | vLLM | llama.cpp |
|---|---|---|
| 1 | greedy 与 Engine 一致 | greedy 与 Engine 一致 |
| 2 | 分多步下发的长 prompt | `n_batch` 小于 prompt 长度 |
| 3 | 两个并发请求排队执行，结果互不影响 | 两个并发请求排队执行 |
| 4 | 生成中途取消，下一个请求正常 | 多轮对话复用 KV，与全部重算一致 |
| 5 | 流式输出、停止串、EOS、`max_tokens` | 重新生成、编辑历史消息 |
| 6 | 固定 seed 的采样可重复 | grammar / JSON schema |
| 7 | logprobs 与直接由 logits 计算的结果一致 | 上下文满时返回错误，服务不退出 |
| 8 | 不支持的参数被明确拒绝 | 启动探测与 `--no-warmup` 开关两种情况 |

其中 V2 将 `max_num_batched_tokens` 调小，L2 将 `n_batch` 调小，专门检查 prompt 被拆开时结果不变。

### 10.3 远程（R）

| 编号 | 内容 |
|---|---|
| R1 | E1–E7 通过远程客户端运行，结果与本地逐字节一致 |
| R2 | 长 prefill 期间持续收到 `PROGRESS`，不误判超时 |
| R3 | prefill 中途取消，之后的请求结果正确 |
| R4 | 在 prefill 和 decode 中途断线，两端都能恢复，且不会重复执行 |
| R5 | 协议版本或 `n_past` 不一致时拒绝执行 |
| R6 | 第二个客户端被明确拒绝，不影响第一个 |
| R7 | 板端 `DEVICE_LOST` 后服务退出并被重新拉起，HOST 端重连后恢复 |

### 10.4 顺序

每个阶段先用小模型在模拟器上检查，再上板。板上结果应与模拟器逐字节一致，方式 R 的结果应与方式 L 逐字节一致。框架测试不以性能为门槛，但记录每 token 的设备时间、网络时间和框架开销。

## 11. 实施计划

```text
S0 准备 → S1 Engine → S2 llama.cpp 上板 → S3 llama.cpp 在 HOST
                                                  ↓
                S6 RV32 step（可选） ← S4 vLLM 在 HOST      （S5 vLLM 上板：不做）
```

| 阶段 | 内容 | 完成标准 | 粗估 |
|---|---|---|---|
| **S0** | `manifest.json` 与校验；第 13 节的小实验 | E9 通过；确认词表 GGUF 和共享库方案 | 3–5 天 |
| **S1** | Engine（`arm` 后端）与 4.9 的首版修改；`sa-llm-run` 改用它 | E 组在模拟器和板上通过；现有测试无回归 | 1–2 周 |
| **S2** | llama.cpp 补丁，**部署在板子** | L 组在板上通过；浏览器可以多轮对话 | 2–3 周 |
| **S3** | `sa-llm-server` 与远程客户端；**llama.cpp 部署在 HOST** | R 组通过；L 组结果与 S2 一致 | 1–2 周 |
| **S4** | vLLM 插件，**部署在 HOST** | V 组通过 | 1–2 周 |
| ~~S5~~ | ~~vLLM 部署在板子~~ | **不做**（8.3） | — |
| **S6**（可选） | `rv32` 后端 | 与 `arm` 后端的 logits 逐字节一致 | 单独立项 |

工期是单人估计，没有实测依据。

**S0 结果**（2026-12-18，完成）：

| 项目 | 结果 |
|---|---|
| `manifest.json` | `compiler/tests/stage_manifest.py`（`write` / `check`）。已为 4 个 v3.14 bundle 生成，HOST 与板上检查均通过 |
| E9 | `compiler/tests/test_manifest.py`：以 SmolLM2、Gemma 两个 bundle 为基础，分别改动 tokenizer 词表、换用其他模型的 `sa.vmfb`、改 `sa_args.txt` 的上下文和分块长度、改结束 token、overlay 的 D = 8 / SPAD 减半 / GEMV 端口为 2、缺少 `.hwh`、参数文件截断、参数文件改 1 字节（仅 `--full` 发现）、缺少 manifest，全部被拒绝；原样的 bundle 通过；板上的 `hf_tokenizer.py` 与参考编码一致 |
| 13.1 词表 GGUF | 可用，但补丁要在 `vocab_only` 的 context 中补上 memory 和 logits 缓冲（7.1）。实验程序：`integrations/llama.cpp-sa/vocab_probe.cpp`、`check_vocab.py` |
| 13.6 共享库 | 可行。HOST 直接链接成功；aarch64 需要 glibc 兼容垫片，加上后在板上 `dlopen` 并调用成功（4.8）。尚未在板上通过共享库跑模型（需要加载 overlay，放到 S1） |

**S1 结果**（2026-12-18，模拟器部分）：

| 项目 | 结果 |
|---|---|
| 构建 | `sa_llm`（静态，`sa-llm-run` 链接它）和 `libsa_llm.so`（只导出 12 个 `sa_llm_*` 函数；aarch64 最高依赖 GLIBC_2.34）。`build_sa_runtime.sh` 的目标中加入 `sa_llm_shared` |
| `sa-llm-run` 不变 | SmolLM2：20 个 token 的 prompt + 生成 3 个，token 与 logits 与改造前逐字节一致。Gemma 的 `--prefill_all_out`：逐行 logits 和最后一行逐字节一致。`run_tests.sh hfgen` 通过 |
| E 组（`test_llm_engine.py`，SmolLM2，模拟器，712 s） | 参考为改造前的 `sa-llm-run` 逐 token decode 的 40 个位置的 logits。E1（prompt + greedy 生成）、E2（长度 1、15、16、17、32、33）、E3（分 4 次 eval）、E5（截断到 16、15、17、5、33 后继续，长短追加都有）、E6、E7（超出 `n_ctx`、超出词表）、取消（第一块后取消，再重做）、E10（8 次循环 RSS 不变）**全部逐字节一致** |
| 板上（KV260，`board_llm_engine.sh`，4 个 v3.14 bundle） | 引擎版 `sa-llm-run` 与 bundle 自带的改造前版本：40 个 token 的 prompt + 生成 8 个，token 与 logits 逐字节一致（4/4）。E 组同上，4 个模型**全部通过**；参考为 bundle 自带 `sa-llm-run` 的逐 token decode。每个模型 24–146 s |
| 计时口径 | 第一次上板时，引擎版报告的每步 decode 时间比原来长 3–7 ms（smollm2 37.7 → 40.8，qwen3 126.7 → 131.9，llama 215.9 → 219.9，gemma 57.3 → 64.3），差值随词表增大。原因是计时范围：原来只计 `iree_vm_invoke`，输入 buffer 的准备和 logits 的读回（gemma 每步 1 MB，读的是非缓存的设备内存）都不计；一次 `eval` 则包含两者。Engine 现在分别记录 `last_invoke_s` 和 `last_transfer_s`，`sa-llm-run` 的每步时间只取前者，与原来一致（板上复测：smollm2 37.7 / 37.8，qwen3 126.8 / 126.7，llama 216.0 / 215.9，gemma 57.3 / 57.2 ms）。对框架来说，准备输入和读回是每个 token 实际要付的成本，约 1–7 ms，应计入 |
| E2 接近 `n_ctx`（`NEAR_CTX=1`） | smollm2 的 2047 / 2048、gemma 的 511 / 512 个 token 的 prompt 正常完成，之后再加 1 个 token 返回 `CONTEXT_FULL`。这一项只检查能完成，没有与参考逐字节比较 |
| 故障注入 | 驱动在提交批量列表前检查环境变量 `SA_FAULT`（只用于测试，触发一次后清除）：`error` 把第一个描述符改成无效 opcode，`hang` 改成跳回自身的 `JUMP` |
| E8（4 个模型，板上；SmolLM2 也在模拟器上） | 返回 `DEVICE_ERROR`，错误信息保留驱动的 `INTERNAL` 状态码和 “FETCH shape error”；之后会话拒绝 `eval` 和 `truncate`；`reset` 后重新 prefill 和 decode 的结果与参考逐字节一致。**IREE v3.14 原样传回了驱动的错误码，出错后 HAL 设备仍可继续使用**（4.9 中的待确认项），固件复位加速单元后命令照常执行 |
| E11（SmolLM2，板上） | 10.0 s 后返回 `DEVICE_LOST`（驱动的 `DEADLINE_EXCEEDED`，“entry 8 not completed”），之后的 `eval`、`reset`、`truncate` 在 0.1 ms 内都返回 `DEVICE_LOST`；进程不等待设备直接退出（`sa_llm_close` 在 `DEVICE_LOST` 后不释放 IREE 设备，否则会无限等待）。重新启动 launcher（重新加载 overlay、重启固件）后 CLI 对比逐字节通过：板子恢复，无需重启系统 |

**S2 结果**（2026-12-19）：`test_llama_sa.py`（L 组）以 `llama-server` 的 HTTP 接口运行，参考为 `sa-llm-run` 的 prefill + 贪心生成（E 组已证明它与 Engine 逐字节一致），比较生成的 token。prompt 为伪随机 token id（以 token 数组发送，不加 BOS）。server 遇到结束 token 可以提前停止，此时只要求是参考的前缀。

| 编号 | 内容 | 模拟器（SmolLM2） | 板上（4 个模型） |
|---|---|---|---|
| L1 | 20 个 token 的 prompt + 贪心生成 4 个 | 通过 | 通过 |
| L2 | `-b 16 -ub 16`，40 个 token 的 prompt 分 3 次 decode | 通过 | 通过 |
| L3 | 两个请求同时发出（`-np 1`，排队） | 通过 | 通过 |
| L4 | 下一轮对话：30 个 token 中只计算新增的 7 个，结果与整段重算一致 | 通过 | 通过 |
| L5 | 重新生成（只计算 1 个 token）；第 10 个 token 被改动后从改动处截断，计算 10 个 | 通过 | 通过 |
| L6 | grammar、JSON schema | 通过 | 通过 |
| L7 | prompt 超出上下文：HTTP 400，server 继续服务，下一个请求结果正确 | 通过 | 通过 |
| L8 | 启动探测判定支持部分删除；`--no-warmup` 下第一个请求正确 | 通过 | 通过 |
| L9 | 请求中设备出错（`SA_FAULT_FILE=error`）：HTTP 500 “Compute error”，server 继续服务，下一个请求结果正确 | 通过 | 通过 |
| — | `/v1/chat/completions` 流式输出 | 通过 | 通过 |

- 板上每个模型 44–252 s（含 6 次参考生成）；server 启动 2–5 s（打开 Engine 含加载权重）。
- `llama-server` 报告的每 token decode 时间：SmolLM2 42.0、Qwen3 135.1、Llama 222.7、Gemma 70.1 ms；`sa-llm-run` 只计模型调用，分别为 37.7、126.8、216.0、57.3 ms。差值 4–13 ms 是 logits 读回与 llama.cpp 在 A53 上的采样，随词表增大（Gemma 262144）。
- **prompt 缓存**：`llama-server` 默认开启内存中的 prompt 缓存，换用缓存中的会话时调用 `state_read`，本实现会重新 eval 其中的 token，这部分时间不计入请求的计时。恢复过程中设备出错时，server 记录 “failed to load prompt from cache” 后从头处理 prompt，请求仍然成功（模拟器上观察到）。
- **交互使用**：`serve_llama_sa.sh <model>`（板上，root）在 launcher 下启动 `llama-server`。Llama 上实测：启动 51 s（含加载 overlay 和分配 1259 MB 窗口），web UI 返回 200，`/v1/chat/completions` 回答 “The capital of France is Paris.”，每 token 223 ms。浏览器经 `ssh -L 8080:127.0.0.1:8080` 访问，多轮对话已确认（见下）。
- 测试中遇到的问题都在测试一侧：`sa-llm-run` 的 `tokens:` 行包含 `generate + 1` 个生成 token；`ignore_eos` 会屏蔽结束 token 而改变贪心结果，并且与 grammar 冲突，不能用于比较。

**S2 浏览器多轮对话**（2026-12-19，用户试用）：板上的 `llama-server`（Llama-3.2-1B-Instruct，`serve_llama_sa.sh llama`）经 SSH 隧道，用自带网页界面连续对话 6 轮，上下文增长到 430 个 token。日志没有错误；每轮只计算新增的 9–23 个 token，其余复用 KV；decode 每 token 223–238 ms。日志中没有看到重新生成、编辑历史和中途停止，重新生成与编辑历史由 L5 覆盖。

**S3 结果**（2026-12-19）：

| 编号 | 内容 | 模拟器（SmolLM2） | 板上（4 个模型） |
|---|---|---|---|
| R1 | `test_llm_engine.py --serve`：E 组（含 E8）经远程客户端，logits 与本地参考逐字节一致 | 通过（24 项） | 通过（客户端与服务端都在板上，经回环地址） |
| R2 | 超时设为 prefill 总时间的 1/3（SmolLM2 0.50 s、Qwen3 1.30 s、Llama 1.94 s、Gemma 0.45 s；6 块的 prefill 为 1.3–5.8 s）时只靠 `PROGRESS` 维持；超时短于一块时返回 `DISCONNECTED`，之后重连，结果正确 | 通过 | 通过 |
| R3 | prefill 中途取消：`CANCELLED`，`n_past` 不变，再次 eval 结果正确 | 通过 | 通过 |
| R4 | 经测试中的 TCP 代理，在 prefill 的第一个 `PROGRESS` 处、以及 decode 步执行完之后断开：`DISCONNECTED`，不重发；`reset` 重连后结果正确；server 日志中每个 EVAL 只执行一次 | 通过 | 通过 |
| R5 | 协议版本 99：`INCOMPATIBLE` 并关闭；`n_past` 与服务端不一致：`INVALID_ARG`，不执行 | 通过 | 通过 |
| R6 | 第二个客户端：`BUSY`；第一个继续正常 | 通过 | 通过 |
| R7 | `SA_FAULT_FILE=hang`：10.0 s 后 `DEVICE_LOST`，server 以状态 3 退出；重新启动 launcher 和 server 后客户端 `reset` 重连，结果正确 | —（模拟器会卡住） | 通过（SmolLM2） |
| L 组（远程） | HOST 上的 `llama-server --sa-endpoint` 经 `sa-llm-server` 运行 L1–L9 和 chat；参考为远程 Engine 的贪心生成 | 通过 | 通过：HOST 上的 `llama-server` 经 SSH 隧道连板上的 `sa-llm-server`，4 个模型每一项生成的 token 都与 S2（框架在板上）完全相同 |

- 方式 R 下 `llama-server` 报告的每 token decode 时间：SmolLM2 44.5、Qwen3 141.2、Llama 227.7、Gemma 79.1 ms，比方式 L（42.0、135.1、222.7、70.1 ms）多 2.5–9 ms，即经隧道传回 logits（Gemma 1 MB）的时间；采样改在 HOST 上做，抵消了一部分。
- 板上 `sa-llm-server` 启动 29 s（SmolLM2，含 launcher 加载 overlay）。测试脚本：`compiler/tests/test_remote.py`（R2–R7）、`compiler/scripts/board_remote.sh`（板上 R1–R7）；L 组远程模式为 `test_llama_sa.py --serve`（模拟器）或 `--endpoint ... --fault-cmd ...`（板子）。
- 板上测试之前须确认没有其他进程在使用设备：launcher 每次启动都会重新加载 overlay，正在运行的 server 会因此失去设备状态（一次实测中，一个正在运行的 `llama-server` 因此卡住，只能用 KILL 结束）。

**S4 结果**（2026-12-19，vLLM 在 HOST）：

| 编号 | 内容 | 模拟器（SmolLM2） | 板上（4 个模型，经 SSH 隧道） |
|---|---|---|---|
| V1 | greedy 与直接调用 Engine 一致（token 也与 S2、S3 相同） | 通过；进程内的 Engine 也通过 | 通过 |
| V2 | `--max-num-batched-tokens 24`，40 个 token 的 prompt 分两步 | 通过 | 通过 |
| V3 | 两个并发请求排队 | 通过 | 通过 |
| V4 | 生成中和 prefill 中断开连接，下一个请求正确 | 通过 | 通过 |
| V5 | 流式、停止串、EOS、`max_tokens`（EOS 由 `logit_bias` 强制产生） | 通过 | 通过 |
| V6 | 固定 seed 可重复，不同 seed 结果不同 | 通过 | 通过 |
| V7 | logprobs 与由 Engine 的 logits 直接计算的结果一致（误差 < 1e-5） | 通过 | 通过 |
| V8 | `prompt_logprobs`、超长 prompt、越界 token 返回 4xx，服务继续 | 通过 | 通过 |
| V9 | 注入命令错误：自动重算，结果正确；server 重启（模拟器）或设备卡死后重新启动（板上）：重连并重算，结果正确 | 通过 | 通过 |
| 其他 | JSON schema；chat（四个模型中只有 Llama 的 tokenizer 带 chat template） | JSON schema 通过 | 通过 |

- V4 的第二次断开在请求发出 1 s 后：模拟器和较大的模型上还在 prefill 中，板上的 SmolLM2 此时已进入 decode。
- 板上每 token 的 decode 时间（40 个 token 的中位数，HOST 经 SSH 隧道）：

  | 模型 | 直接调用 Engine | vLLM greedy | vLLM top-p 0.9 |
  |---|---|---|---|
  | SmolLM2 | 44.8 ms | 45.5 ms | 52.1 ms |
  | Qwen3 | 144.7 ms | 145.1 ms | 156.4 ms |
  | Llama | 227.9 ms | 228.1 ms | 242.0 ms |
  | Gemma | 79.9 ms | 80.2 ms | 115.2 ms |

  greedy 时 vLLM 的开销为 0.2–0.7 ms；top-p 要对整个词表排序并产生噪声，随词表大小增加（Gemma 词表 262144）。
- 设备卡死后的恢复（`DEVICE_LOST` → `LOOP=1` 重新启动 → 重连并重算）用时 23–53 s；Llama 在文件缓存冷时为 125 s，`SA_RECONNECT_S` 的默认值因此取 300 s。
- 采样的单元测试：`test_sampling.py`（9 项，不需要设备）。V 组：`test_vllm_sa.py`；板上由 `board_vllm_sa.sh` 启动 server、隧道和测试。

实现中遇到的两点：`iree_flags_parse` 会就地修改参数字符串，合成的参数必须放在可写缓冲区中；`sa_llm_close` 不释放设备上下文（进程级单例），与模拟器的连接要到进程退出才断开。

**为什么这样排序**：

- S2 只有一块板、一个进程，出错时最容易定位，先证明“框架 → Engine → FPGA”走得通。
- S3 只增加网络这一个变量，有 S2 的结果可以逐字节对照。
- S4 复用 S3 已验证的远程通道，只增加 vLLM 插件这一个变量。

**停止条件**：

- S1 中 E5 或 E6 不通过：先查清 KV 或编译器的问题，不进入 S2。
- S3 与 S2 的结果不一致：先修复远程层，不进入 S4。

### 拟议的代码位置

```text
compiler/runtime/llm/            # sa_llm.h、sa_llm.c、sa_llm_internal.h、CMakeLists.txt（S1）；glibc_compat.c；
                                 #     S3：sa_llm_proto.h、sa_llm_server.c（sa-llm-server）、sa_llm_remote.c（libsa_llm_remote.so）
compiler/tests/test_remote.py    # R2–R7（S3）；R1 为 test_llm_engine.py --serve
compiler/scripts/board_remote.sh、board_sa_llm_server.sh   # S3 上板
compiler/runtime/tools/sa_llm_run.c   # 改为调用 Engine
compiler/tests/stage_manifest.py # 生成和检查 manifest.json（S0 已实现）
compiler/tests/test_manifest.py  # E9（S0 已实现）
compiler/tests/test_llm_engine.py # E1–E7、E10（S1）
compiler/scripts/board_llm_engine.sh # S1 上板
integrations/vllm_sa/            # S4：vLLM 插件 vllm_sa/{platform,worker,sampling,engine}.py、BASE_COMMIT、install_vllm_sa.sh、
                                 #     test_vllm_sa.py（V 组）、test_sampling.py、board_vllm_sa.sh
integrations/llama.cpp-sa/       # S2：llama.cpp-sa.patch、BASE_COMMIT、build_llama_sa.sh、kv260-toolchain.cmake、
                                 #     test_llama_sa.py（L 组）、board_llama_sa.sh；S0 的 vocab_probe.cpp、check_vocab.py
integrations/llama.cpp/          # llama.cpp 源码（基线克隆，不提交）
integrations/vllm/               # vLLM 源码（基线克隆，不提交）
```

## 12. 风险

| 风险 | 影响 | 应对 |
|---|---|---|
| 旧 KV 在截断或新请求中被读取 | 结果错误且不报错 | E5、E6 逐模型验证；不通过则重算 |
| 框架内部接口变化 | 插件或补丁失效 | 固定基线；适配层保持很薄，逻辑放在 Engine |
| 固件卡死 | 服务不可用 | 识别为 `DEVICE_LOST` 并退出，由外部重启固件和进程 |
| 整个 prefill 耗时长 | 误判超时，或无法及时取消 | 按进度判断超时；在分块之间检查取消 |
| 远程两端状态不一致 | 结果错误 | 每次请求核对 `n_past`；断线即丢弃会话 |
| IREE 与框架的符号或线程冲突 | 崩溃或死锁 | 只导出 `sa_llm_*`；在独立进程中做加载测试 |
| tokenizer 不一致 | 输出错误但程序正常 | 加载时比较探针字符串的编码结果 |
| GGUF 词表大小与 logits 长度不同 | 越界或 token 错位 | 不相等时拒绝加载 |
| 单序列导致请求排队 | 后续请求等待时间长 | 限制 `max_tokens`；文档写明不支持并发 |
| Granite 没有分块 prefill | 长 prompt 很慢 | 首版接受，等待 MoE prefill |

## 13. 待确认

1. ~~`--vocab-only` 生成的 GGUF 是否足以创建 llama.cpp 的 context？~~ 已确认：可以创建，但没有 memory 和 logits 缓冲，由补丁补上（7.1）。
2. ~~vLLM 在读取带 `quantization_config` 的 HuggingFace 配置时，会不会在 Worker 启动前就因量化格式报错？~~ 已确认：不会，三个 W8A8 模型识别为 `compressed-tensors`，正常启动。
3. ~~vLLM 自带的采样器能否脱离它的 GPU model runner 单独使用？~~ 已确认：纯 Python 安装中不能，需要编译的内核；改为自行实现（6.8）。
4. ~~vLLM 能否在 KV260 上安装和启动？实际占用多少内存？~~ 不再需要：S5 不做（8.3），没有验证。
5. 截断后的短追加，用 decode 还是重叠 prefill 更快？阈值取多少？
6. ~~现有 IREE 静态库能否直接以 `-fPIC` 链接成共享库？~~ 已确认：可以；aarch64 需要 glibc 兼容垫片（4.8）。

7. prefill 的命令列表在同一长度档位内是否与起始位置无关？（仅 S6 需要）

第 1、6 项已在 S0 完成，第 2、3 项已在 S4 完成；第 4 项随 S5 取消。

## 参考

**本项目**

- [`sa_llm_run.c`](../compiler/runtime/tools/sa_llm_run.c)：现有的 prefill / decode 循环
- [`hf_generic.py`](../compiler/frontend/hf_generic.py)：KV cache、attention mask 与导出函数
- [`sa_context.h`](../compiler/runtime/sa/sa_context.h)：设备上下文
- [`sa_sim_server.py`](../compiler/sim/sa_sim_server.py)：功能模拟器服务
- [`board_launcher.py`](../compiler/runtime/test/board_launcher.py)：板上启动
- [`results_v2.3.md`](../docs/results_v2.3.md)、[`results_v2.4.md`](../docs/results_v2.4.md)、[`iree_compiler_plan.md`](../docs/iree_compiler_plan.md) §8.24（IREE v3.14 上板实测）

**框架**

本地源码（基线）：

- vLLM 插件文档：[`vllm/docs/design/plugin_system.md`](vllm/docs/design/plugin_system.md)
- vLLM `WorkerBase`：[`vllm/vllm/v1/worker/worker_base.py`](vllm/vllm/v1/worker/worker_base.py)；executor 的调用：[`vllm/vllm/v1/executor/abstract.py`](vllm/vllm/v1/executor/abstract.py)
- vLLM 调度输出：[`vllm/vllm/v1/core/sched/output.py`](vllm/vllm/v1/core/sched/output.py)
- llama.cpp `llama_memory_i`：[`llama.cpp/src/llama-memory.h`](llama.cpp/src/llama-memory.h)
- llama.cpp `llama_context`：[`llama.cpp/src/llama-context.cpp`](llama.cpp/src/llama-context.cpp)；`llama_process`：[`llama.cpp/include/llama.h`](llama.cpp/include/llama.h)
- llama.cpp 启动探测：[`llama.cpp/common/common.cpp`](llama.cpp/common/common.cpp) 的 `common_context_can_seq_rm`

GitHub 上对应的提交：[vLLM `9d96fcd576`](https://github.com/vllm-project/vllm/tree/9d96fcd5760a4a0074caddcc058838662ade2de9)、[llama.cpp `87a9305f0`](https://github.com/ggml-org/llama.cpp/tree/87a9305f08205364d0b1c3fcee77ef72f6477501)
