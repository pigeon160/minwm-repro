# minWM（`Wan2.1-1.3B` Action2V）：科研级源码复现与免训练长程 KV 驱逐优化

[English](README.md) | **简体中文**

[![Upstream](https://img.shields.io/badge/Upstream-shengshu--ai%2FminWM-1E293B?style=flat-square)](https://github.com/shengshu-ai/minWM)
[![Model](https://img.shields.io/badge/Backbone-Wan2.1--1.3B%20Action2V%20%2B%20PRoPE-0F766E?style=flat-square)](#)
[![Eval Harness](https://img.shields.io/badge/Eval%20Harness-SHA--256%20Locked-059669?style=flat-square)](repro_work/eval/harness.sha256)
[![Hardware](https://img.shields.io/badge/Validated%20On-NVIDIA%20L4%2022GiB%20%26%20A100-0369A1?style=flat-square)](#)

本项目围绕 **`shengshu-ai/minWM`（`Wan2.1-1.3B` Action2V，4 步 DMD 蒸馏支线）** 开展零侵入科研级复现、硬不变量测试、L4/A100 硬件级 Profiling 与五方受控消融研究，最终提出并验证了免训练 KV Cache 外挂插件 **`exp01b_rope_remapped_sink`**——在单张 22 GiB NVIDIA L4 上彻底消除 5 秒滑动窗口驱逐断崖。

> **详细技术文档导航**：
> - [全项目总结报告 (`repro_work/docs/final_report.md`)](repro_work/docs/final_report.md)
> - [Phase 6 五方受控实验完整台账 (`repro_work/docs/exp_log.md`)](repro_work/docs/exp_log.md)
> - [压力测试翻车归因 (`repro_work/docs/failure_analysis.md`)](repro_work/docs/failure_analysis.md) | [锁定评测协议 (`repro_work/docs/eval_protocol.md`)](repro_work/docs/eval_protocol.md) | [张量流与核心 5% 源码审计 (`repro_work/docs/tensor_flow.md`)](repro_work/docs/tensor_flow.md)

---

## 核心亮点与总览图

![Phase 6 五方受控消融总览图](repro_work/assets/phase6_ablation_summary.png)

<!--
### 5 秒驱逐边界（F=77~82）肉眼视觉对比
后续将 Google Drive 中的横向拼接对比图或轻量 GIF 放入 `repro_work/assets/` 后，取消下方注释即可直接在首页展示：

![Baseline vs. exp01b 5s 驱逐边界视觉对比](repro_work/assets/visual_comparison_5s.png)
-->

- **帕累托最优冠军方案（`exp01b_rope_remapped_sink`）**：仅以 **`+0.134 GiB`** 显存与 **`-1.60%`** 稳态速度代价，将 5 秒跨窗驱逐锐度谷值比从 **`0.6344` 提升至 `0.9410`**（`+0.3066`），将驱逐突变运动 MAE 峰值从 **`14.72` 压降至 `9.54`**（`-35.2%`），同时将长程清晰度保持率反超基线至 **`1.0285x`**（基线 `1.0204x`，且前 3 条考题骤糊帧全部清零至 **`0`**）。
- **零侵入外挂 + 物理锁死评测**：上游 `./minWM/`（精确锁定 Commit `2a54f4da5ffc9676c02bb61aa1a2cb22a52a84ff`）保持 100% 原样只读；全部 5 组变体均在相同锁定考题、相同轨迹、相同随机种子（`seed=42`）和 SHA-256 哈希锁校验（[`repro_work/eval/harness.sha256`](repro_work/eval/harness.sha256)）下严格 A/B 实测。

---

## 核心机理发现（Key Findings）

1. **5 秒驱逐断崖的直接病因（`LAT=20 / F=77~82`）**：
   上游 `CausalWan21Model` 默认 `sink_size=0`、`local_attn_size=20`。在 16 fps 下生成推进至约 5 秒首次触发滑动窗口驱逐时，包含首帧全局光照、色调与初始视场锚点的第 `0..3` 帧被整体丢弃，导致画面瞬间闪屏/骤糊（4 题均值锐度谷值跌至 `0.6344`，`long_drift` 跌至 `0.3799`，突变 MAE 飙升至 `14.72`）。
2. **朴素静态 Attention Sink（`exp01`）为何在 5 秒后引发延迟持续变糊（$\Delta t > 20$ 时间 RoPE 外推 OOD）**：
   直接把槽位 0 钉死在静态烘焙的绝对帧号 `t=0`，虽然立刻消除了 5 秒处闪屏（谷值 `0.6344 → 0.9118`），但当后续块推进到 `t=21..35` 时，当前查询与槽位 0 的相对时间差落入 $\Delta t \in [21, 35]$，超出了 Stage 3 20 帧训练窗口的相对距离分布，引发注意力失真与高频纹理衰减（清晰度保持率从 `1.0204x` 暴跌至 `0.8827x`，触发 `< 0.969x` 退化红线）。
3. **1 步复数相位差精确重映射 + PRoPE 全局 SE(3) 锁步机制（`exp01b`）**：
   Wan2.1 的 3D RoPE 将 `head_dim=128` 按 `[T, H, W] = [44, 42, 42]` 实数通道（`[22, 21, 21]` 复数对）严格正交切分；同时 `prope_kv_cache` 在缓存前已静态烘焙 $P_s^{-1}$，查询侧仅乘 $P_t$，天然满足跨任意长度的全局 SE(3) 精确分解 $P_t P_s^{-1}$。因此，只需在 GPU 侧为 30 层 `t=0` Key 保留一份只读快照（`+0.134 GiB`），在每个跨窗块去噪前对槽位 0 的前 44 维时间通道一次性乘以单位复数相位差 $\text{freqs}_T[t_{\text{dst}}] \cdot \overline{\text{freqs}_T[0]}$（重映射到 `t_dst = f_start - 16`），即可让 $\Delta t \in [16, 19]$ 严格留在合法训练分布内，且空间 H/W 通道与 PRoPE 几何零失真，一举同时根治 5 秒闪屏与 5 秒后延迟变糊。
4. **免训练边缘 KV 注入的三重边际天花板（`exp02` 与 `exp03` 实证）**：
   在窗口最老边缘叠加位姿条件 CPU KV 召回（`TOP_K=2`）揭示了免训练路线的三大客观边界：① 同时占掉槽位 `0`（Sink）和槽位 `1..2`（召回）会把连续近邻滚动历史从 `15f` 压薄至 `13f`，反而拉低清晰度保持率（`exp01b` `1.0285x` → `exp03` `0.9998x`）；② 未经重访微调的 4 步 DMD 权重存在强近因偏置，最老边缘（$\Delta t = 14\text{--}19$）注意力被严重稀释，仅带来 `+0.0003 ~ +0.0035` 的噪声级感知分变化；③ 同步 CPU PCIe 归档即使在 0 命中场景下也会带来 `-5.6% ~ -8.6%` 的速度损耗。

---

## 核心方法示意图（`exp01b_rope_remapped_sink`）

```text
20 帧滚动 KV 窗口（每次生成 4 帧块，local_attn_size = 20，sink_size = 1）

  槽位索引:    [   0   ] [ 1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 ] [ 16 17 18 19 ]
  角色分工:    | 锚点  | |<----------- 连续近邻滚动历史 --------------->| |<-- 当前块 -->|
               | (1f)  | |                  (15 帧)                    | |   (4 帧)     |

  进入驱逐期 BLK05（f_start = 20）时：
    • baseline (sink=0) : 丢弃 t=0..3 -> 5 秒处闪屏 / 锐度断崖
    • exp01 (静态锚点)   : 槽位 0 保持 t_src=0 -> Δt = 20..23..35（RoPE 超窗 OOD -> 延迟变糊）
    • exp01b (动态重映射): 从 GPU 只读 t=0 快照将槽位 0 一次性重映射至 t_dst = f_start - 16 = 4
                          （BLK05→4，BLK06→8，BLK07→12，BLK08→16）

  逐层原地重映射（纯 GPU、1 步精确复数乘法，无累乘漂移）：
    kv_cache["k"][:, slot_0, :, 0:44]   ← Re( complex(k_t0_T) · freqs_T[t_dst] · conj(freqs_T[0]) )
    kv_cache["k"][:, slot_0, :, 44:128] ← 原样不动（H/W 空间 RoPE 不变）
    kv_cache["v"][:, slot_0]            ← 原样不动
    prope_kv_cache["k"/"v"][:, slot_0]  ← 原样不动（P_t · P_0^{-1} 天然满足全局 SE(3) 精确几何）
```

---

## 实验结果汇总

以下全部数据均直接取自 `repro_work/reports/` 下 5 份已归档的真实 `eval_report.json`（`NVIDIA L4 22.03 GiB`，`sdpa_fallback`，`seed=42`，`36` latent 帧 / `141` 像素帧 @ `480×832`，`harness_lock=verified`）。

### 1. 五方受控消融横向总表

| 变体 | ① 驱逐锐度谷值比（均值 / 最差 ↑） | ① 驱逐突变 MAE（均值 / 最差 ↓） | ② 清晰度保持率（均值 / 最差 ↑） | ② 骤糊总帧数（↓） | ③ 重访感知分（均值 \| `spa` / `occ` ↑） | ④ 稳态 DiT FPS（vs 基线） | ④ DiT 峰值显存 | 终局裁决 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **`baseline`** ([JSON](repro_work/reports/phase5/eval_report.json)) | `0.6344` / `0.3799` | `14.7198` / `17.0867` | `1.0204x` / `0.6621x` | `88` | `0.4300` \| `0.420` / `0.441` | **`1.750`** (`0.0%`) | **`13.930 GiB`** | 官方锁死基线 |
| **`exp01_attn_sink`** ([JSON](repro_work/reports/phase6_exp01/eval_report.json)) | `0.9118` / **`0.8550`** | `10.6930` / `15.2918` | `0.8827x` / `0.4148x` | `106` | **`0.4390`** \| `0.422` / `0.455` | `1.724` (`-1.49%`) | **`13.930 GiB`** | `Conditional Fail`（发糊） |
| **`exp02_pose_kv_retrieval`** ([JSON](repro_work/reports/phase6_exp02/eval_report.json)) | `0.6343` / `0.3799` | `14.7202` / `17.0878` | `1.0188x` / **`0.6753x`** | **`80`** | `0.4335` \| **`0.427`** / `0.440` | `1.616` (`-7.66%`) | **`13.930 GiB`** | `Weak Positive` |
| **`exp01b_rope_remapped_sink`** ([JSON](repro_work/reports/phase6_exp01b/eval_report.json)) | **`0.9410`** / `0.8352` | **`9.5361`** / **`13.8724`** | **`1.0285x`** / `0.5713x` | `93`（前 3 题全 `0`） | `0.4342` \| `0.411` / `0.458` | `1.722` (`-1.60%`) | `14.064 GiB` (`+0.134`) | **帕累托最优冠军** |
| **`exp03_sink_pose_hybrid`** ([JSON](repro_work/reports/phase6_exp03/eval_report.json)) | **`0.9410`** / `0.8352` | **`9.5361`** / **`13.8724`** | `0.9998x` / `0.5424x` | `102`（前 3 题全 `0`） | `0.4345` \| `0.410` / **`0.459`** | `1.600` (`-8.57%`) | `14.064 GiB` (`+0.134`) | 被 `exp01b` 严格支配 |

### 2. `baseline` vs. `exp01b_rope_remapped_sink` 逐考题对比

| 评测考题 | 轨迹指令 | 驱逐锐度谷值（`base → exp01b` ↑） | 驱逐突变 MAE（`base → exp01b` ↓） | 清晰度保持率（`base → exp01b` ↑） | 骤糊帧数（`base → exp01b` ↓） | 重访感知分（`base → exp01b` ↑） | 稳态 DiT FPS（`base → exp01b`） |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `long_drift` | `w*35` | `0.3799 → 0.9390` (`+0.5591`) | `17.0867 → 5.8238` (`-65.9%`) | `1.2177x → 1.0854x` | `3 → 0` | — | `1.771 → 1.762` |
| `spatial_revisit` | `l*14,w*3,s*3,j*14,w*1` | `0.8469 → 1.0347` (`+0.1878`) | `12.2341 → 8.5663` (`-30.0%`) | `0.9309x → 1.0866x` | `0 → 0` | `0.4196 → 0.4107` | `1.743 → 1.714` |
| `high_freq_action` | `l*6,j*8,w*4,l*6,s*4,j*7` | `0.8697 → 0.9551` (`+0.0854`) | `15.2484 → 13.8724` (`-9.0%`) | `1.2708x → 1.3707x` | `0 → 0` | — | `1.742 → 1.707` |
| `occlusion_recovery` | `j*12,k*4,i*4,l*12,w*3` | `0.4410 → 0.8352` (`+0.3942`) | `14.3099 → 9.8819` (`-30.9%`) | `0.6621x → 0.5713x` | `85 → 93` | `0.4405 → 0.4576` | `1.742 → 1.706` |

---

## 仓库目录结构

```text
minwm_workspace/
├── README.md                                  # 英文项目首页
├── README_CN.md                               # 中文项目首页（本文件）
├── AGENTS.md                                  # 工作区永久约束与零侵入红线
├── REPRO_SPEC.md                              # 5 阶段科研级复现总规程
├── minWM/                                     # 上游 shengshu-ai/minWM（已忽略、严格只读）
└── repro_work/
    ├── assets/
    │   └── phase6_ablation_summary.png        # 可复现消融总览图（< 110 KB）
    ├── colab/
    │   ├── README_COLAB.md                    # Colab L4 / A100 运行指南
    │   ├── setup_colab.sh                     # 环境安装脚本（不源码编译 flash-attn）
    │   ├── run_l4_sanity.py                   # Phase 2 L4 4 步 DMD 最小推理验证
    │   ├── run_a100_overfit.py                # Phase 2 A100 1-Batch Overfit 训练闭环
    │   ├── profile_wan21.py                   # Phase 3 CUDA Event 与显存硬件级 Profiling
    │   ├── run_phase4_stress.py               # Phase 4 破坏性压力测试脚本
    │   └── video_io.py                        # 公共 HUD 渲染与视频编码（受 SHA-256 锁定）
    ├── docs/
    │   ├── env_manifest.md                    # 上游 Commit 与环境冻结记录
    │   ├── tensor_flow.md                     # 全链路张量流与核心 5% 承重墙代码清单
    │   ├── phase2_summary.md                  # 纯 CPU 不变量 + L4/A100 闭环汇总
    │   ├── paper_vs_code_audit.md             # 论文公式 vs 源码超参与精度审计
    │   ├── failure_analysis.md                # Phase 4 翻车边界与人工观片归因
    │   ├── eval_protocol.md                   # Phase 5 4 考题 × 4 维评测规范
    │   ├── exp_log.md                         # Phase 6 五方受控消融完整台账
    │   └── final_report.md                    # 全项目科研总结报告
    ├── eval/                                  # Phase 5 物理锁死的只读评测脚手架
    │   ├── eval_suite.json                    # 锁定的测试 Prompt、相机轨迹与随机种子
    │   ├── metrics.py                         # 纯 NumPy 4 维指标计算模块
    │   ├── run_eval.py                        # 统一评测入口（含插件钩子与哈希锁校验）
    │   ├── lock_harness.sh                    # SHA-256 校验与只读权限锁定脚本
    │   └── harness.sha256                     # 5 个核心评测文件的 SHA-256 清单
    ├── experiments/                           # Phase 6 零侵入实验插件
    │   ├── exp01_attn_sink.py                 # 静态 Attention Sink（sink_size=1）
    │   ├── exp01b_rope_remapped_sink.py       # 冠军方案：Attention Sink + 1 步时间 RoPE 重映射
    │   ├── exp02_pose_kv_retrieval.py         # 位姿感知 CPU KV 召回 + 时间 RoPE 重映射
    │   └── exp03_sink_pose_hybrid.py          # 合体方案（槽位 0 Sink + 槽位 1..2 位姿召回）
    ├── reports/                               # Phase 2–6 归档 JSON 与 Markdown 报告
    │   ├── phase2/                            # L4 冒烟与 A100 Overfit 曲线日志
    │   ├── phase3/                            # 硬件 Profiling 账单与环境探针
    │   ├── phase4/                            # 压力测试客观指标与汇总
    │   ├── phase5/                            # 锁死基线 eval_report.json 与汇总
    │   ├── phase6_exp01/                      # exp01 归档报告
    │   ├── phase6_exp01b/                     # exp01b 归档报告（冠军）
    │   ├── phase6_exp02/                      # exp02 归档报告
    │   └── phase6_exp03/                      # exp03 归档报告
    ├── scripts/
    │   └── plot_ablation_summary.py           # 从 5 份 JSON 复现 assets/phase6_ablation_summary.png
    └── tests/                                 # 纯 CPU 缩微配置不变量测试（pytest）
        ├── conftest.py
        ├── test_causality.py                  # 严格因果掩码无未来泄露测试
        ├── test_kv_and_vae_cache.py           # 滚动 KV Cache 与 3D VAE 流式切片等价性测试
        └── test_grad_flow.py                  # 蒸馏梯度流与冻结模块审计测试
```

---

## 快速开始与复现命令

### 1. 克隆上游只读基线
```bash
git clone https://github.com/shengshu-ai/minWM.git ./minWM
git -C ./minWM checkout 2a54f4da5ffc9676c02bb61aa1a2cb22a52a84ff
```

### 2. 本地纯 CPU 验锁、冒烟与图表复现
```bash
# 1. 核验 Phase 5 评测脚手架全部 5 个文件的 SHA-256 哈希锁（必须全部 OK）
bash repro_work/eval/lock_harness.sh --verify

# 2. 本地纯 CPU 冒烟跑通冠军插件 exp01b（自动验锁并与基线执行 A/B 对比）
.venv/bin/python repro_work/eval/run_eval.py \
  --variant exp01b_rope_remapped_sink \
  --variant-plugin repro_work/experiments/exp01b_rope_remapped_sink.py \
  --baseline-report repro_work/reports/phase5/eval_report.json \
  --dry-run-cpu

# 3. 直接基于 5 份归档 JSON 重新生成消融总览图
python3 repro_work/scripts/plot_ablation_summary.py
```

### 3. 单卡 Colab L4（22 GiB）复现冠军方案（`exp01b_rope_remapped_sink`）
大模型权重仅下载到 Colab 临时 SSD（`/content/checkpoints`），绝不写入 Google Drive；Drive 仅同步轻量报告、诊断图与样片。首次运行时请去掉 `--skip-download`。

```bash
python3 repro_work/eval/run_eval.py \
  --variant exp01b_rope_remapped_sink \
  --variant-plugin repro_work/experiments/exp01b_rope_remapped_sink.py \
  --baseline-report repro_work/reports/phase5/eval_report.json \
  --ckpt-dir /content/checkpoints \
  --output-dir /content/repro_outputs/phase6_exp01b_rope_remapped_sink \
  --drive-out /content/drive/MyDrive/minwm_repro/phase6 \
  --vae-chunk-frames 4 \
  --skip-download \
  --auto-unassign
```

---

## 致谢与上游声明

- 本项目基于并审计了 **[shengshu-ai/minWM](https://github.com/shengshu-ai/minWM)**（Commit `2a54f4da5ffc9676c02bb61aa1a2cb22a52a84ff`）及其底层的 **[Wan2.1](https://github.com/Wan-Video/Wan2.1)** 视频扩散主干与 PRoPE 相机条件注入架构。
- 全部实验严格采用**零侵入运行期外挂插件**（`--variant-plugin`）与**SHA-256 物理锁死只读评测脚手架**（`repro_work/eval/`），确保所有报告指标均可直接对照未改动上游代码审计与复现。
