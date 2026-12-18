# Phase 2 实测验收汇总（Wan2.1-1.3B Action2V）

> 基于 `repro_work/reports/phase2/` 归档 JSON 自动汇总（不含二进制 `.mp4` / `.latents.pt`，大文件保留于 Google Drive）。上游基线：`minWM` commit `2a54f4da5ffc9676c02bb61aa1a2cb22a52a84ff`。

## 1. Colab 运行时基线（`l4_sanity/env_probe.json`）

| 项目 | 实测值 | 说明 |
| --- | --- | --- |
| Python / PyTorch / CUDA | `3.13.18` / `2.14.1+cu130` / `CUDA 13.0` | 原生支持 `bfloat16` |
| GPU（推理 / 训练） | `NVIDIA L4` (`22.03 GiB`, `sm_89`) / `NVIDIA A100-SXM4-40GB` | 双卡分工，权重仅落盘 `/content/checkpoints` |
| 注意力算子后端 | 推理 `sdpa_fallback`；训练 `flex_attention` 可用 | 无预编译 `flash-attn`（`flash_attn_2/3 = false`），严禁源码编译 |
| 视频编码后端 | `imageio(libx264)` | `torchvision.io.write_video` 已移除，由 `repro_work/colab/video_io.py` 接管 |

## 2. L4 4-Step DMD 推理 Sanity（`l4_sanity/sanity_report.json`）

- **配置**：`stage3_ar_dmd`，2 样本（`id=1: a*4,w*8,s*7`；`id=2: a*4,w*4,s*11`），`77` 像素帧（`20` latent 帧），`480×832 @ 16 fps`，`seed=42`，`offload_before_decode=true`。
- **总体结果**：`all_passed = true`，2 样本总耗时 `265.0 s`，峰值显存 `15.49 GiB`（未触及 L4 `22.03 GiB` 上限）。
- **权重与 PRoPE 审计**：
  - `stage3_ar_dmd/model.pt` 顶层键仅含 `["generator"]`（无 `ema` / `generator_ema` 键）；
  - `prope_o` 60/60 参数张量全部非零且有限（L2 范数范围 `[0.005022, 0.854302]`）。
- **显存账单（`bfloat16`）**：
  - `generator`（1489.82M）：`2.775 GiB`（`cuda:0`）
  - `vae`（126.89M）：`0.236 GiB`（`cuda:0`）
  - `text_encoder`（`umt5-xxl`，5680.91M）：`10.582 GiB`（**卸载至 CPU**，规避 L4 OOM）
  - 双套缓存（`kv_cache + prope_kv_cache`，30 层 × 12 头 × 128 维，`local_attn_size=20`，`frame_seqlen=1560`，`kv_size=31200`）：原始 `10.712 GiB` / 对齐 `10.781 GiB`（单张量 `91.406 MiB` / 对齐 `92.0 MiB`）。
- **样本质量检查**：
  - 样本 1：像素均值 `107.72` / 标准差 `57.79` / 帧间均值差 `4.10`，Latent `[1, 20, 16, 60, 104]` 有限（`[-3.11, 3.42]`，`std=0.7565`），无全黑/全白帧；
  - 样本 2：像素均值 `119.52` / 标准差 `54.17` / 帧间均值差 `4.25`，Latent `[1, 20, 16, 60, 104]` 有限（`[-3.48, 3.38]`，`std=0.7566`），无全黑/全白帧。

## 3. A100 1-Batch Overfit 训练闭环（`a100_overfit/loss_curve.json`）

- **配置**：`NVIDIA A100-SXM4-40GB`，`256×448`，`12` latent 帧，4 样本，`steps=150`，`lr=1e-4`，`fixed_noise=true`，`bf16` + `gradient_checkpointing=True`。
- **收敛结果**：`converged = true`
  - Loss：`0.355307`（Step 0）→ `0.000871`（末段均值；Step 149 为 `0.000858`），下降比 `loss_drop_ratio = 0.0025`；
  - 梯度范数：`total_grad_norm` `11.6003 → 0.0181`；`prope_o_grad_norm` `4.0769 → 0.0023`（相机分支梯度全程畅通）。
- **耗时与显存**：
  - Step 0：`30.73 s`（含约 `28.7 s` `flex_attention` Triton 首次编译）；
  - 稳态（Step 1–149）：约 `2.05 s/step`（`2046–2054 ms/step`）；
  - 峰值显存：`13.90 GB`。

## 4. Phase 2 暴露的关键工程事实（供 Phase 3 审计与 Profiling 衔接）

1. 官方 `stage3_ar_dmd/model.pt` 仅含 `["generator"]`，无 EMA 权重键；
2. 上游 `BaseInferencer` 默认将 `umt5-xxl`（`10.582 GiB`）常驻 GPU，叠加上双套 KV Cache（`10.781 GiB`）与 DiT（`2.775 GiB`）会直接击穿 L4 `22.03 GiB` 显存；
3. Colab PyTorch `2.14.1+cu130` 推理走 `sdpa_fallback`，训练走 `flex_attention`，视频写出需经 `imageio(libx264)`；
4. Colab 镜像中存在无害的 `huggingface-hub 0.34.0` 与 `gradio 6.33.0` 依赖冲突提示（勿升级以免破坏 `transformers`）；训练模式额外依赖 `lmdb`。
