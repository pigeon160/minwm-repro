# Workspace Rules (`minwm_workspace`)

本文件是当前工作区的永久约束，适用于所有会话与所有阶段。开始任何任务前，必须先读取同级目录下的 `REPRO_SPEC.md` 以及 `repro_work/docs/` 中已有的阶段产出。

## 1. Directory Topology & Boundaries
```text
minwm_workspace/
├── AGENTS.md        # 本文件（永久规则）
├── REPRO_SPEC.md    # 5 阶段复现总规程（Source of Truth）
├── minWM/           # 上游仓库（shengshu-ai/minWM）—— 严格只读
└── repro_work/      # 我方全部新增产出（与 minWM 同级，非侵入式隔离）
    ├── docs/        # 架构图、张量流、Paper-vs-Code Diff、失效归因笔记
    ├── tests/       # 纯 CPU 缩微不变量测试（pytest）
    ├── colab/       # Colab 环境脚本、推理/Profiling/压力测试/Overfit 入口
    └── eval_harness/# Phase 5 锁死的只读评测脚手架
```
- **上游只读红线**：严禁修改、格式化或向 `./minWM/` 写入任何未追踪文件。所有代码、测试与文档一律落在 `./repro_work/` 下（通过 `PYTHONPATH` 引用 `./minWM/`）。
- **唯一聚焦支线**：仅针对 **`Wan2.1-1.3B`** 支线展开复现，除非明确要求，忽略其他大参数分支。

## 2. Dual-Compute & Colab Cost Guardrails
- **本地环境（纯 CPU）**：负责仓库克隆、源码考古、文档编写、缩微配置（Toy Config）不变量测试及 Colab 脚本开发。
- **Colab L4（24GB, Ada）**：仅用于 1.3B 真实权重推理验证、硬件级 Profiling 与批量压力测试。
- **Colab A100（40GB / 80GB）**：仅在本地 CPU 缩微测试全绿后用于 `1-Batch Overfit` 最小训练闭环。
- **Colab 铁律**：
  1. 权重必须下载到 Colab 临时磁盘（`/content/checkpoints`），**严禁**写入 Google Drive；Drive 仅保存轻量产出（`.mp4`、`.json`、`logs/`）。
  2. **严禁**在 Colab 源码编译 `flash-attn`；优先安装匹配 PyTorch/CUDA 的预编译 `.whl`，无匹配则显式回退至 PyTorch 原生 SDPA / `FlexAttention` 并记录日志。
  3. 所有 Colab 运行脚本必须包含产物同步至 Drive 的步骤，并提供 `--auto-unassign` 参数以调用 `from google.colab import runtime; runtime.unassign()`。

## 3. Non-Negotiable Engineering Guardrails
1. **基于真实代码，零猜测**：所有文件路径、类名、函数名、行号和配置键必须来自实际读取到的源码；不得凭印象补全 API。
2. **禁止静默降级与假通过**：
   - 算子回退（如 FlashAttention 退化为 Math SDPA、bf16 退化为 fp32）、出现 NaN/Inf 或指标缺失时，必须显式报错并写入日志，严禁吞异常或填占位值。
   - 编写不变量测试（Phase 2）时，必须直接调用 `./minWM/` 中的真实模块构造缩微配置；**严禁**用自写 Mock 替换核心模块，**严禁**为了跑绿而放宽断言容忍度。
3. **Human Gate 硬停顿**：严格按当前指令执行单个 Phase。完成后必须停下汇报，未经我明确发出“进入 Phase N+1”指令，严禁跨阶段执行。
4. **评测物理隔离**：`repro_work/eval_harness/` 一旦在 Phase 5 锁定，后续任何优化或实验严禁修改其中的代码、测试集、轨迹、随机种子或指标口径。

## 4. Gate Report Format（每次停顿汇报必须包含）
1. 本阶段创建/更新的文件路径清单；
2. 实际执行过的命令与运行结果摘要（标注本地已验 vs 待 Colab 验证）；
3. 尚未确认的假设、依赖风险或源码疑点；
4. 明确声明“已到达 Human Gate N，等待人工审阅确认”。
5. 如果是针对人工审阅意见的返工修改，汇报时仅列出本次修改的章节与新增结论摘要，禁止重复输出未改动内容。
6. 任何专业结论后面必须紧跟一句大白话：它影响什么结果、如果不修会出什么具体问题、是否需要我拍板。